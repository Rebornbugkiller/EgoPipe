"""原始视频质检工作台：只暴露批次中的文件，复核沿用现有准入规则。"""

from __future__ import annotations

import copy
import hmac
import json
import mimetypes
import os
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from . import ROUTES
from .policy import evaluate_policy, review_kind, reviewable
from .service import ReviewConflict, import_review_records, load_snapshot, reviews_history

UI = Path(__file__).with_name("ui")
STATES = ("pass", "exclude", "review", "error")
MODULE_NOT_CONFIGURED_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{module} · 尚未配置</title></head>
<body style="font-family:system-ui,sans-serif;color:#18312c;background:#f4f7f5;padding:32px">
<main style="max-width:720px;margin:auto"><h1>尚未配置 {module} 结果目录</h1>
<p>当前工作台没有加载 {module} 结果。</p>
<p>生成结果后，在启动工作台时使用 <code>{flag}</code> 指定结果目录。</p>
<p>例如：<code>ego-pipeline precheck-web {flag} /path/to/{result_dir}</code></p>
</main></body></html>
"""


class WebError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(message)


def media_state(report):
    path = Path(report["source"]["video_path"])
    try:
        if not path.is_file():
            return "missing"
        if report["source"].get("size_bytes") != path.stat().st_size:
            return "changed"
    except OSError:
        return "unreadable"
    return "available"


def workflow_state(report, mode):
    """流程待处理包含所有尚未获准标注的结论，原诊断状态单独保留。"""
    return {route: {"annotation_eligible": mode == "enforce" and report["routes"][route]["decision"] == "pass",
                    "workflow_status": "eligible" if mode == "enforce"
                    and report["routes"][route]["decision"] == "pass" else "pending"}
            for route in ROUTES}


class ReviewStore:
    def __init__(self, root):
        self.root = Path(root).resolve() if root is not None else None
        self.lock = threading.RLock()
        self.snapshot = None
        self.reports = {}
        self.config = {}
        self.summary = {}
        self.refresh()

    def refresh(self):
        with self.lock:
            if self.root is None:
                return
            latest = json.loads((self.root / "latest.json").read_text())
            if self.snapshot is not None and latest.get("snapshot") == str(self.snapshot):
                return
            snapshot, reports, config = load_snapshot(self.root)
            self.snapshot, self.config = snapshot, config
            self.reports = {r["source"]["source_id"]: r for r in reports}
            self.summary = json.loads((snapshot / "summary.json").read_text())

    def check_snapshot(self, expected):
        self.refresh()
        if self.snapshot is None:
            raise WebError(409, "尚未加载原始视频预检批次，请先运行 precheck 并指定其输出目录")
        if expected and expected != self.snapshot.name:
            raise WebError(409, "批次已更新，请刷新列表后继续")

    def report(self, source_id, expected=None):
        with self.lock:
            self.check_snapshot(expected)
            if source_id not in self.reports:
                raise WebError(404, "当前批次中没有这条视频")
            return copy.deepcopy(self.reports[source_id])

    def batch(self):
        with self.lock:
            self.refresh()
            if self.root is None:
                return {"snapshot": None, "name": "未加载原始视频预检", "mode": "report",
                        "rules_revision": "未配置", "calibrated": False, "summary": {}, "rows": [],
                        "notice": "尚未加载原始视频预检。可使用已配置的标注模块，或指定预检输出目录。"}
            rows = []
            for sid, r in self.reports.items():
                a = r["analysis"]
                source = r["source"]
                meta = a.get("metadata", {})
                rows.append(
                    {
                        "source_id": sid,
                        "name": Path(
                            source["input_path"] if source.get("input_path") else source["video_path"]
                        ).name,
                        "provenance": source.get("provenance", {}),
                        "duration_s": meta.get("duration_s"),
                        "width": meta.get("width"),
                        "height": meta.get("height"),
                        "fps": meta.get("fps"),
                        "routes": r["routes"],
                        "workflow": workflow_state(r, self.config["mode"]),
                        "created_at": r["created_at"],
                        "source_sha256": source.get("sha256"),
                        "has_evidence": bool(a.get("evidence")),
                        "sample_count": a.get("coverage", {}).get("uniform_frames", 0),
                        "media_state": media_state(r),
                        "duplicate_count": len(r.get("duplicate_group", [])),
                        "metrics": {
                            k: a.get("metrics", {}).get(k)
                            for k in ("hand_visible_ratio", "blur_ratio", "black_ratio")
                        },
                    }
                )
            return {
                "snapshot": self.snapshot.name,
                "name": self.root.name,
                "mode": self.config["mode"],
                "rules_revision": self.config["rules"]["revision"],
                "calibrated": self.config["rules"]["calibrated"],
                "summary": self.summary,
                "rows": rows,
            }

    def detail(self, source_id, expected=None):
        with self.lock:
            r = self.report(source_id, expected)
            source = r["source"]
            return {
                "snapshot": self.snapshot.name,
                "report": r,
                "workflow": workflow_state(r, self.config["mode"]),
                "media_state": media_state(r),
                "machine_routes": evaluate_policy(r["analysis"], self.config["rules"]),
                "can_pass": {route: reviewable(r, route) for route in ROUTES},
                "can_review": bool(source.get("sha256")) and media_state(r) == "available",
                "history": [
                    {**h, "review_kind": review_kind(h)}
                    for h in reviews_history(self.root) if h.get("source_sha256") == source.get("sha256")
                ],
                "mode": self.config["mode"],
                "rules": self.config["rules"],
            }

    def evidence(self, source_id, index, expected=None):
        report = self.report(source_id, expected)
        evidence = report["analysis"].get("evidence", [])
        if index < 0 or index >= len(evidence):
            raise WebError(404, "没有这张证据截图")
        directory = Path(report["analysis_dir"]).resolve()
        path = (directory / evidence[index]["path"]).resolve()
        if not directory.is_relative_to(self.root) or not path.is_relative_to(directory):
            raise WebError(403, "证据文件不在当前预检目录中")
        return path

    def review(self, body):
        fields = ("report_id", "source_sha256", "route", "rules_revision", "decision", "reviewer", "evidence")
        if not isinstance(body, dict) or not isinstance(body.get("snapshot"), str) or not body["snapshot"]:
            raise WebError(400, "复核必须绑定当前批次")
        if any(not isinstance(body.get(k), str) or not body[k].strip() for k in fields):
            raise WebError(400, "请填写复核人和理由，并重新加载完整报告")
        if len(body["reviewer"]) > 100 or len(body["evidence"]) > 4000:
            raise WebError(400, "复核人最长 100 字，理由最长 4000 字")
        incoming = {key: body[key].strip() for key in fields}
        try:
            incoming["review_kind"] = review_kind(body)
        except ValueError as exc:
            raise WebError(400, str(exc)) from exc
        with self.lock:
            self.check_snapshot(body["snapshot"])
            result = import_review_records(self.root, [incoming], expected_snapshot=body["snapshot"])
            self.refresh()
            return {"saved": True, "snapshot": self.snapshot.name, "summary": result}


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root=None, host="127.0.0.1", port=8766, hand_qc_root=None, caption_root=None):
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("质检工作台仅绑定本机；远程访问请使用 SSH 端口转发")
        self.store = ReviewStore(root)
        from ..hand_qc.web import make_handler

        self.hand_qc_handler = make_handler(hand_qc_root or Path(root) / "hand-qc") if (hand_qc_root or root) else None
        self.caption_handler = None
        if caption_root is not None:
            from ..caption.web import make_handler as make_caption_handler

            self.caption_handler = make_caption_handler(caption_root)
        self.caption_only = caption_root is not None and root is None and hand_qc_root is None
        self.default_module = "caption" if self.caption_only else (
            "hand-qc" if hand_qc_root is not None and root is None and caption_root is None else "precheck")
        self.csrf = secrets.token_urlsafe(32)
        super().__init__((host, port), ReviewHandler)


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, *unused):
        pass

    def send_headers(self, status, mime, length=None, extra=None, *, allow_same_origin_frame=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "media-src 'self'; connect-src 'self'; frame-ancestors "
            + ("'self'" if allow_same_origin_frame else "'none'"),
        )
        if length is not None:
            self.send_header("Content-Length", str(length))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def json(self, value, status=200):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_headers(status, "application/json; charset=utf-8", len(payload))
        if self.command != "HEAD":
            self.wfile.write(payload)

    def empty_module(self, module, flag, result_dir):
        payload = MODULE_NOT_CONFIGURED_PAGE.format(module=module, flag=flag, result_dir=result_dir).encode()
        self.send_headers(200, "text/html; charset=utf-8", len(payload), allow_same_origin_frame=True)
        if self.command != "HEAD":
            self.wfile.write(payload)

    def check_origin(self):
        host = self.headers.get("Host", "")
        try:
            hostname = urlsplit("http://" + host).hostname
        except ValueError:
            hostname = None
        if hostname not in {"127.0.0.1", "localhost"}:
            raise WebError(403, "仅允许通过本机地址访问工作台")
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + host:
            raise WebError(403, "不接受其他页面发起的请求")

    def dispatch(self):
        self.check_origin()
        url = urlsplit(self.path)
        if (url.path in {"/hand-qc/", "/hand-qc/review"} and self.command in {"GET", "HEAD"}
                and self.headers.get("Sec-Fetch-Dest") == "document"):
            # 旧书签进入统一外壳；同源 iframe 和旧 HTTP 客户端继续使用原接口。
            params = parse_qs(url.query)
            query = {"qc_view": "review" if url.path.endswith("/review") else "tasks"}
            if params.get("run"):
                query["run"] = params["run"][0]
            self.send_headers(302, "text/plain", 0, {"Location": "/?" + urlencode(query) + "#hand-qc"})
            return
        if url.path == "/hand-qc":
            self.send_headers(302, "text/plain", 0, {"Location": "/hand-qc/"})
            return
        if url.path.startswith("/hand-qc/"):
            if self.server.hand_qc_handler is None:
                if url.path in {"/hand-qc/", "/hand-qc/review"} and self.command in {"GET", "HEAD"}:
                    return self.empty_module("手部标注质检", "--hand-qc-dir", "hand-qc-results")
                raise WebError(404, "尚未配置手部标注质检目录")
            # 同一监听端口、同一 HTTP 请求；复用模块处理器，不创建第二个服务或转发端口。
            handler = self.server.hand_qc_handler.__new__(self.server.hand_qc_handler)
            handler.__dict__.update(self.__dict__)
            getattr(handler, "do_" + self.command)()
            return
        if url.path == "/caption":
            self.send_headers(302, "text/plain", 0, {"Location": "/caption/"})
            return
        if url.path.startswith("/caption/"):
            if self.server.caption_handler is None:
                if url.path == "/caption/" and self.command in {"GET", "HEAD"}:
                    return self.empty_module("Caption", "--caption-dir", "caption-results")
                raise WebError(404, "尚未配置 Caption 结果目录，请指定 --caption-dir")
            handler = self.server.caption_handler.__new__(self.server.caption_handler)
            handler.__dict__.update(self.__dict__)
            getattr(handler, "do_" + self.command)()
            return
        if url.path == "/review":
            query = (url.query + "&") if url.query else ""
            self.send_headers(302, "text/plain", 0, {"Location": "/?" + query + "qc_view=review#hand-qc"})
            return
        parts = unquote(url.path).strip("/").split("/")
        expected = parse_qs(url.query).get("snapshot", [None])[0]
        store = self.server.store
        if self.command == "POST":
            if parts != ["api", "review"]:
                raise WebError(404, "接口不存在")
            if not hmac.compare_digest(self.headers.get("X-Precheck-CSRF", ""), self.server.csrf):
                raise WebError(403, "页面校验已失效，请重新打开工作台")
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise WebError(415, "复核请求需要 JSON 格式")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise WebError(400, "请求长度无效") from exc
            if not 0 < length <= 16384:
                raise WebError(413, "复核请求过大或为空")
            body = json.loads(self.rfile.read(length))
            return self.json(store.review(body))
        if parts == ["api", "batch"]:
            return self.json({**store.batch(), "csrf_token": self.server.csrf})
        if len(parts) == 3 and parts[:2] == ["api", "report"]:
            return self.json(store.detail(parts[2], expected))
        if len(parts) == 2 and parts[0] == "media":
            r = store.report(parts[1], expected)
            if media_state(r) != "available":
                raise WebError(409, "原视频缺失或大小已变化，请核对源文件后重新预检")
            return self.file(Path(r["source"]["video_path"]), "video/mp4", ranges=True)
        if len(parts) == 3 and parts[0] == "evidence" and parts[2].isdigit():
            return self.file(store.evidence(parts[1], int(parts[2]), expected), "image/jpeg")
        if len(parts) == 3 and parts[:2] == ["api", "export"]:
            allowed = {"summary.csv", "reports.jsonl"} | {
                f"{kind}.{route}.jsonl"
                for kind in ("accepted", "candidates", "pending", "exclude", "review", "error")
                for route in ROUTES
            }
            if parts[2] not in allowed:
                raise WebError(404, "清单不存在")
            with store.lock:
                store.check_snapshot(expected)
                return self.file(
                    store.snapshot / parts[2],
                    "application/octet-stream",
                    extra={"Content-Disposition": f'attachment; filename="{parts[2]}"'},
                )
        assets = {"/": "index.html", "/app.js": "app.js", "/styles.css": "styles.css"}
        if url.path in ("/", "/app.js"):
            content = (UI / assets[url.path]).read_text()
            if url.path == "/":
                content = content.replace('<body>', f'<body data-default-module="{self.server.default_module}">', 1)
                content = content.replace('</nav>', '<a id="nav-caption" class="nav-item" href="#caption">'
                                          '<svg><use href="#i-film" /></svg><span>Caption 标注</span></a></nav>', 1)
                content = content.replace('<div id="precheck-view">',
                                          '<section id="caption-view" hidden><iframe id="caption-frame" '
                                          'title="Caption 标注与人工复核" '
                                          'style="width:100%;height:calc(100vh - 130px);border:0"></iframe></section>'
                                          '<div id="precheck-view">', 1)
                content = content.replace('<div class="module-tabs" role="group" aria-label="质检模块">',
                                          '<div class="module-tabs" role="group" aria-label="质检模块">'
                                          '<a id="module-caption" class="button" href="#caption">Caption 标注</a>', 1)
            else:
                content += "\n" + CAPTION_SHELL_SCRIPT.replace("CAPTION_ONLY_DEFAULT", str(self.server.caption_only).lower())
            payload = content.encode()
            self.send_headers(200, "text/html; charset=utf-8" if url.path == "/" else "text/javascript; charset=utf-8",
                              len(payload))
            if self.command != "HEAD":
                self.wfile.write(payload)
            return
        if url.path in assets:
            path = UI / assets[url.path]
            return self.file(path, (mimetypes.guess_type(path)[0] or "text/plain") + "; charset=utf-8")
        raise WebError(404, "页面不存在")

    def file(self, path, mime, *, ranges=False, extra=None):
        try:
            stream = path.open("rb")
        except OSError as exc:
            raise WebError(404, "文件暂不可读取") from exc
        with stream:
            size = os.fstat(stream.fileno()).st_size
            start, end, status = 0, size - 1, 200
            response = dict(extra or {})
            if ranges:
                response["Accept-Ranges"] = "bytes"
            requested = self.headers.get("Range") if ranges else None
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if not match or not any(match.groups()):
                    self.send_headers(416, mime, 0, {"Content-Range": f"bytes */{size}"})
                    return
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(size - 1, int(last)) if last else size - 1
                else:
                    start = max(0, size - int(last))
                if start > end or start >= size:
                    self.send_headers(416, mime, 0, {"Content-Range": f"bytes */{size}"})
                    return
                status = 206
                response["Content-Range"] = f"bytes {start}-{end}/{size}"
            count = max(0, end - start + 1)
            self.send_headers(status, mime, count, response)
            if self.command == "HEAD":
                return
            stream.seek(start)
            while count:
                block = stream.read(min(count, 1024 * 1024))
                if not block:
                    break
                self.wfile.write(block)
                count -= len(block)

    def handle_request(self):
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except WebError as exc:
            self.json({"error": exc.message}, exc.status)
        except (ReviewConflict, RuntimeError) as exc:
            self.json({"error": str(exc)}, 409)
        except (ValueError, KeyError, TypeError) as exc:
            self.json({"error": str(exc)}, 400)
        except OSError:
            self.json({"error": "文件读取失败，请核对源文件和预检目录"}, 409)

    do_GET = handle_request
    do_HEAD = handle_request
    do_POST = handle_request


CAPTION_SHELL_SCRIPT = """
const hasInitialCaptionRun = location.hash === '#caption' && !new URLSearchParams(location.search).has('qc_view');
function showCaptionModule() {
  const caption = location.hash === '#caption';
  document.getElementById('caption-view').hidden = !caption;
  document.getElementById('nav-caption').classList.toggle('active', caption);
  document.getElementById('module-caption').classList.toggle('active', caption);
  document.getElementById('module-caption').setAttribute('aria-pressed', String(caption));
  const frame = document.getElementById('caption-frame');
  if (caption) {
    document.getElementById('precheck-view').hidden = true;
    document.getElementById('hand-qc-view').hidden = true;
    document.getElementById('module-title').textContent = 'Caption 标注';
    for (const id of ['nav-all', 'nav-review', 'nav-hand-qc', 'module-precheck', 'module-hand-qc']) {
      document.getElementById(id).classList.remove('active');
    }
    document.getElementById('module-precheck').setAttribute('aria-pressed', 'false');
    document.getElementById('module-hand-qc').setAttribute('aria-pressed', 'false');
    document.querySelectorAll('#precheck-view video').forEach(v => v.pause());
    const handFrame = document.getElementById('hand-qc-frame');
    if (handFrame.contentWindow) handFrame.contentWindow.postMessage({type:'qc-pause'}, location.origin);
    if (!frame.getAttribute('src')) {
      const params = new URLSearchParams(location.search);
      const target = new URL('/caption/', location.origin);
      if (params.has('run') && hasInitialCaptionRun) target.searchParams.set('run', params.get('run'));
      frame.src = target.pathname + target.search;
    }
  } else if (frame.contentWindow) {
    frame.contentWindow.postMessage({type:'caption-pause'}, location.origin);
  }
}
const preCaptionRenderOverview = renderOverview;
renderOverview = function() { preCaptionRenderOverview(); showCaptionModule(); };
window.addEventListener('hashchange', showCaptionModule);
if (CAPTION_ONLY_DEFAULT && !location.hash) location.hash = 'caption';
showCaptionModule();
"""


def serve(root=None, host="127.0.0.1", port=8766, hand_qc_root=None, caption_root=None):
    with ReviewServer(root, host, port, hand_qc_root, caption_root) as server:
        print(f"质检工作台：http://{host}:{server.server_port}，按 Ctrl+C 停止", flush=True)
        server.serve_forever()
