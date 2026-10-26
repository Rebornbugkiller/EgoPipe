"""原始技术扫描与量化工作台；数值不产生质量结论。"""

from __future__ import annotations

import copy
import json
import mimetypes
import os
import re
import secrets
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from . import ROUTES
from .service import load_snapshot, verify_source_identity

UI = Path(__file__).with_name("ui")
MODULE_NOT_CONFIGURED_PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>{module}</title><body><h1>尚未配置 {module} 结果目录</h1><p>启动工作台时使用 <code>{flag}</code> 指定目录。</p></body></html>"""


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
    return {
        route: {
            "annotation_eligible": mode == "enforce"
            and any(row["decision"] == "pass" for row in report["routes"][route].get("intervals", [])),
            "technical_state": report["routes"][route]["decision"],
        }
        for route in ROUTES
    }


class ReviewStore:
    def __init__(self, root, *, analysis_root=None):
        self.root = Path(root).resolve() if root is not None else None
        if analysis_root is not None and not Path(analysis_root).is_dir():
            raise ValueError("分析证据根必须是已存在的目录")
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
            if not (self.root / "latest.json").is_file():
                if not self.root.is_dir():
                    raise ValueError("技术扫描目录不存在")
                return
            snapshot, reports, config = load_snapshot(self.root)
            self.snapshot, self.config = snapshot, config
            self.reports = {r["source"]["source_id"]: r for r in reports}
            self.summary = json.loads((snapshot / "summary.json").read_text())

    def check_snapshot(self, expected):
        self.refresh()
        if self.snapshot is None:
            raise WebError(409, "尚未加载新版技术扫描批次；旧结果已清理")
        if expected and expected != self.snapshot.name:
            raise WebError(409, "批次已更新，请刷新")

    def report(self, source_id, expected=None):
        with self.lock:
            self.check_snapshot(expected)
            if source_id not in self.reports:
                raise WebError(404, "当前批次没有这条视频")
            return copy.deepcopy(self.reports[source_id])

    def batch(self):
        with self.lock:
            self.refresh()
            return {
                "snapshot": self.snapshot.name if self.snapshot else None,
                "name": self.root.name if self.root else "未加载技术扫描",
                "mode": self.config.get("mode", "report"),
                "admission_policy": "technical_only",
                "summary": self.summary,
                "rows": [
                    {
                        "source_id": sid,
                        "name": Path(r["source"]["video_path"]).name,
                        "source_sha256": r["source"].get("sha256"),
                        "duration_s": r["analysis"].get("metadata", {}).get("duration_s"),
                        "routes": r["routes"],
                        "metrics": r["analysis"].get("metric_summary", {}),
                        "metric_computation_status": r["analysis"].get("metric_computation_status"),
                        "media_state": media_state(r),
                    }
                    for sid, r in self.reports.items()
                ],
            }

    def detail(self, source_id, expected=None):
        r = self.report(source_id, expected)
        return {
            "snapshot": self.snapshot.name,
            "report": r,
            "workflow": workflow_state(r, self.config["mode"]),
            "media_state": media_state(r),
            "mode": self.config["mode"],
        }


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        root=None,
        host="127.0.0.1",
        port=8766,
        hand_qc_root=None,
        caption_root=None,
        dispatch_dir=None,
        *,
        analysis_root=None,
    ):
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("质检工作台仅绑定本机；远程访问请使用 SSH 端口转发")
        self.store = ReviewStore(root, analysis_root=analysis_root)
        from .dispatch_view import DispatchView

        self.dispatch_view = DispatchView(dispatch_dir)
        self.dispatch_media_verified = set()
        from ..hand_qc.web import make_handler

        self.hand_qc_handler = make_handler(hand_qc_root) if hand_qc_root is not None else None
        self.caption_handler = None
        if caption_root is not None:
            from ..caption.web import make_handler as make_caption_handler

            self.caption_handler = make_caption_handler(caption_root)
        self.caption_only = caption_root is not None and root is None and hand_qc_root is None
        self.default_module = (
            "caption"
            if self.caption_only
            else (
                "hand-qc"
                if hand_qc_root is not None and root is None and caption_root is None
                else "precheck"
            )
        )
        from ..metric_selection import MetricSelectionStore

        self.metrics_store = MetricSelectionStore(raw_root=root, post_root=hand_qc_root)
        self.csrf = secrets.token_urlsafe(32)
        super().__init__((host, port), ReviewHandler)

    def server_close(self):
        self.metrics_store.close()
        super().server_close()


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, *unused):
        pass

    def send_headers(
        self,
        status,
        mime,
        length=None,
        extra=None,
        *,
        allow_same_origin_frame=False,
        content_security_policy=None,
    ):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            content_security_policy
            or "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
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
        if url.path.startswith("/api/metrics") or url.path in {
            "/metrics",
            "/metrics/",
            "/metrics-ui.js",
            "/metrics-ui.css",
        }:
            return self.metrics(url)
        if url.path.startswith("/api/dispatch/") or url.path.startswith("/dispatch/"):
            return self.dispatch_results(url)
        for prefix, attribute, module, flag in (
            ("/hand-qc/", "hand_qc_handler", "标注后量化", "--hand-qc-dir"),
            ("/caption/", "caption_handler", "Caption", "--caption-dir"),
        ):
            if url.path == prefix[:-1]:
                return self.send_headers(302, "text/plain", 0, {"Location": prefix})
            if url.path.startswith(prefix):
                handler_type = getattr(self.server, attribute)
                if handler_type is None:
                    if (attribute == "caption_handler" and self.server.dispatch_view.root is not None
                            and url.path in {prefix, prefix + "review"} and self.command in {"GET", "HEAD"}):
                        from .caption_index import render_caption_index

                        payload = render_caption_index(self.server.dispatch_view).encode()
                        self.send_headers(200, "text/html; charset=utf-8", len(payload), allow_same_origin_frame=True)
                        if self.command != "HEAD":
                            self.wfile.write(payload)
                        return
                    if url.path in {prefix, prefix + "review"} and self.command in {"GET", "HEAD"}:
                        return self.empty_module(module, flag, "results")
                    raise WebError(404, "尚未配置结果目录")
                handler = handler_type.__new__(handler_type)
                handler.__dict__.update(self.__dict__)
                return getattr(handler, "do_" + self.command)()
        if self.command not in {"GET", "HEAD"}:
            raise WebError(404, "接口不存在；内容审核已退役")
        parts = unquote(url.path).strip("/").split("/")
        expected = parse_qs(url.query).get("snapshot", [None])[0]
        store = self.server.store
        if parts == ["api", "batch"]:
            return self.json(store.batch())
        if len(parts) == 3 and parts[:2] == ["api", "report"]:
            return self.json(store.detail(parts[2], expected))
        if len(parts) == 2 and parts[0] == "media":
            report = store.report(parts[1], expected)
            try:
                verify_source_identity(report["source"]["video_path"], report["source"]["sha256"])
            except (ValueError, OSError) as exc:
                raise WebError(409, "原片身份已改变，请重新扫描") from exc
            return self.file(Path(report["source"]["video_path"]), "video/mp4", ranges=True)
        if len(parts) == 3 and parts[:2] == ["api", "export"]:
            allowed = {"summary.csv", "reports.jsonl", "technical.json", "cost.json"} | {
                f"{kind}.{route}.jsonl"
                for kind in ("accepted", "candidates", "pending", "error", "review", "exclude")
                for route in ROUTES
            }
            if parts[2] not in allowed:
                raise WebError(404, "清单不存在或旧结果已清理")
            store.check_snapshot(expected)
            return self.file(store.snapshot / parts[2], "application/octet-stream")
        assets = {"/": "index.html", "/app.js": "app.js", "/styles.css": "styles.css"}
        if url.path == "/":
            content = (
                (UI / "index.html")
                .read_text()
                .replace("<body>", f'<body data-default-module="{self.server.default_module}">', 1)
            )
            payload = content.encode()
            self.send_headers(200, "text/html; charset=utf-8", len(payload))
            if self.command != "HEAD":
                self.wfile.write(payload)
            return
        if url.path in assets:
            return self.file(
                UI / assets[url.path],
                (mimetypes.guess_type(assets[url.path])[0] or "text/plain") + "; charset=utf-8",
            )
        raise WebError(404, "页面不存在或旧结果已清理")

    def metrics(self, url):
        from ..metric_selection import handle_metrics

        if not handle_metrics(self, self.server.metrics_store):
            raise WebError(404, "选数接口不存在")

    def dispatch_results(self, url):
        """固定的只读结果接口；路径仅由账本登记和 job key 决定。"""
        if self.command not in {"GET", "HEAD"}:
            raise WebError(405, "派发结果回接仅供只读查看，不能提交修改或启动任务")
        view = self.server.dispatch_view
        try:
            if url.path == "/api/dispatch/jobs":
                query = parse_qs(url.query)
                return self.json(
                    view.listing(int(query.get("offset", ["0"])[0]), int(query.get("limit", ["100"])[0]))
                )
            match = re.fullmatch(r"/api/dispatch/jobs/([0-9a-f]{64})", url.path)
            if match:
                return self.json(view.detail(match.group(1)))
            match = re.fullmatch(r"/dispatch/jobs/([0-9a-f]{64})/caption(/.*)", url.path)
            if not match:
                raise WebError(404, "派发结果入口不存在")
            key, endpoint = match.groups()
            job = view.job(key)
            prefix = "/dispatch/jobs/" + key + "/caption"
            query = parse_qs(url.query)
            if any(name not in {"id", "run", "version", "quality", "mode"} for name in query):
                raise WebError(400, "只读结果接口不接受文件路径或额外参数")
            if endpoint == "/":
                view.caption(job)
                from ..caption.web import UI as caption_ui

                nonce = secrets.token_urlsafe(20)
                content = caption_ui.read_text().replace("/caption/", prefix + "/")
                content = content.replace("<script>", f'<script nonce="{nonce}">')
                content = content.replace("<h1>Caption 标注</h1>", "<h1>派发 Caption 结果 · 只读</h1>")
                content = content.replace(
                    "按动作看视频，核对英文描述和起止时间。",
                    "只读查看登记区间的动作与原始时间；编辑和保存已关闭，标注后质量尚未验收。",
                )
                content = content.replace(
                    "索引或源指纹未完成，报告仅供查看。",
                    "该结果的原片播放时钟尚未完成映射，当前仅查看动作与原始时间。",
                )
                payload = content.encode()
                self.send_headers(
                    200,
                    "text/html; charset=utf-8",
                    len(payload),
                    content_security_policy="default-src 'self'; script-src 'self' 'nonce-" + nonce + "'; "
                    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; "
                    "connect-src 'self'; frame-ancestors 'self'",
                    allow_same_origin_frame=True,
                )
                if self.command != "HEAD":
                    self.wfile.write(payload)
                return
            sid, run_id = query.get("id", [None])[0], query.get("run", [None])[0]
            if endpoint in {"/api/batch", "/api/progress"}:
                run, results = view.caption(job, run_id=run_id)
                return self.json(
                    {
                        "run_id": run.get("run_id"),
                        "status": run.get("status"),
                        "read_only": True,
                        "csrf_token": None,
                        "sessions": [
                            {
                                "session_id": identifier,
                                "status": result.get("status"),
                                "ready": True,
                                "completed_windows": len(result.get("windows", [])),
                                "total_windows": len(result.get("windows", [])),
                            }
                            for identifier, result in results.items()
                        ],
                    }
                )
            run, result = view.caption(job, sid, run_id)
            if not isinstance(result, dict) or "source" not in result:
                raise WebError(400, "请选择登记的 Caption 视频编号")
            if endpoint == "/api/source":
                # 原画的非零 PTS 在浏览器间不统一；只读回接不创建转封装缓存或猜测偏移。
                can_play = abs(result["source"].get("start_s", 1.0)) < 1e-9
                return self.json(
                    {
                        "run_id": run.get("run_id"),
                        "read_only": True,
                        "can_play": can_play,
                        "result": result,
                        "review": view.review(job, sid, result),
                        "playback_note": "非零原始起点需另行验证浏览器时钟映射；此处不创建播放缓存。",
                    }
                )
            if endpoint in {"/api/review", "/api/history"}:
                return self.json(view.review(job, sid, result, history=endpoint.endswith("history")))
            if endpoint == "/api/export":
                mode = query.get("mode", ["raw"])[0]
                if mode not in {"raw", "reviewed"}:
                    raise WebError(400, "只支持模型原始结果或已有人工修订导出")
                review = view.review(job, sid, result) if mode == "reviewed" else None
                if review is not None and not review["revision"]:
                    raise WebError(409, "当前结果没有已保存的人工修订，不能冒充已复核结果导出")
                return self.json(
                    {
                        **result,
                        "read_only": True,
                        "export_kind": mode,
                        "segments": review["segments"] if review is not None else result["segments"],
                        "review_revision": review["revision"] if review is not None else None,
                        "quality_accuracy_claim": False,
                    }
                )
            if endpoint == "/api/playback":
                return self.json(
                    {
                        "state": "failed",
                        "error": "只读回接使用原画，不创建预览或修改标注目录。",
                        "original_url": prefix
                        + "/api/media?"
                        + urlencode({"id": sid, "version": result["result_version"], "quality": "original"}),
                        "preview_url": None,
                    }
                )
            if endpoint == "/api/media":
                if query.get("version", [result["result_version"]])[0] != result["result_version"]:
                    raise WebError(409, "Caption 结果版本已变化，请刷新")
                from ..contracts import file_digest

                path = Path(result["source"]["video_path"]).resolve()
                stat = path.stat()
                signature = (
                    str(path),
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    job["entry"]["source_sha256"],
                )
                if signature not in self.server.dispatch_media_verified:
                    if file_digest(path) != job["entry"]["source_sha256"] or path.stat() != stat:
                        raise WebError(409, "登记原片已变化，拒绝播放")
                    self.server.dispatch_media_verified.add(signature)
                return self.file(path, "video/mp4", ranges=True)
            raise WebError(404, "没有这个只读 Caption 接口")
        except WebError:
            raise
        except (FileNotFoundError, KeyError) as exc:
            raise WebError(404, str(exc)) from exc
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            raise WebError(409, "派发结果暂不可用：" + str(exc)) from exc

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
        except (RuntimeError, OSError) as exc:
            self.json({"error": str(exc)}, 409)
        except (ValueError, KeyError, TypeError) as exc:
            self.json({"error": str(exc)}, 400)

    do_GET = handle_request
    do_HEAD = handle_request
    do_POST = handle_request


def serve(
    root=None,
    host="127.0.0.1",
    port=8766,
    hand_qc_root=None,
    caption_root=None,
    dispatch_dir=None,
    *,
    analysis_root=None,
):
    with ReviewServer(
        root, host, port, hand_qc_root, caption_root, dispatch_dir, analysis_root=analysis_root
    ) as server:
        print(f"量化工作台：http://{host}:{server.server_port}", flush=True)
        server.serve_forever()
