"""标注量化与只读回放；仅暴露当前批次列出的媒体和分片数值。"""

import gzip
import io
import json
import re
import secrets
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import av

from ..contracts import file_digest
from .metrics import LABELS
from .preview import AnnotationPreview
from .service import capabilities, exact_frame, frame_window, json_text
from .vision import projection_for_display
from .workbench import BusyError, Workbench

UI = Path(__file__).with_name("ui.html")
STATIC = UI.with_name("static")


def make_handler(root):
    workbench = Workbench(root)
    preview = AnnotationPreview(workbench.root)
    from ..metric_selection import MetricSelectionStore, handle_metrics

    metrics_store = MetricSelectionStore(
        post_root=workbench.root, output_root=workbench.root / "metric-selections"
    )
    token = secrets.token_urlsafe(32)
    verified = set()
    static_root = STATIC.resolve()
    static_assets = {
        path.relative_to(STATIC).as_posix(): path.resolve()
        for path in STATIC.rglob("*")
        if path.is_file()
        and path.resolve().is_relative_to(static_root)
        and (path.suffix in {".js", ".css", ".json", ".txt", ".md"} or path.name in {"LICENSE", "VERSION"})
    }

    def active_runs():
        rows = workbench.active_runs()
        for row in rows:
            snapshot, reports = workbench.snapshot(row["run_id"])
            merged = {**preview.reports(snapshot), **reports}
            row["progress"]["available_clips"] = sum(
                r.get("preview_only", False) or bool(r.get("coverage", {}).get("coordinate_frames"))
                for r in merged.values()
                if r.get("status") != "failed"
            )
        return rows

    def source(sid, reports, run_id):
        if sid not in reports:
            raise ValueError("未知视频")
        report = reports[sid]
        fingerprint = report["source_fingerprints"].get("video_path")
        if not fingerprint:
            raise ValueError("源视频未完成指纹检查")
        path = Path(fingerprint["path"])
        stat = path.stat()
        if stat.st_size != fingerprint["size_bytes"] or stat.st_mtime_ns != fingerprint["mtime_ns"]:
            raise ValueError("源视频已变化，请重新质检")
        if (run_id, sid) not in verified:
            if file_digest(path) != fingerprint["sha256"]:
                raise ValueError("源视频内容已变化")
            verified.add((run_id, sid))
        return path

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, content, mime="application/json; charset=utf-8", headers=None):
            if isinstance(content, (dict, list)):
                content = json_text(content).encode()
            elif isinstance(content, str):
                content = content.encode()
            headers = dict(headers or {})
            if mime.startswith("application/json") and len(content) >= 1024:
                headers["Vary"] = "Accept-Encoding"
                accepted = self.headers.get("Accept-Encoding", "")
                for encoding in accepted.lower().split(","):
                    parts = encoding.strip().split(";")
                    if parts[0].strip() != "gzip":
                        continue
                    quality = 1.0
                    for option in parts[1:]:
                        if option.strip().startswith("q="):
                            try:
                                quality = float(option.strip()[2:])
                            except ValueError:
                                quality = 0
                    if quality > 0:
                        content = gzip.compress(content, compresslevel=1, mtime=0)
                        headers["Content-Encoding"] = "gzip"
                    break
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(content)

        def allowed_host(self):
            # SSH 转发的本地端口可以不同于监听端口；仍只接受严格的本机地址。
            hosts = self.headers.get_all("Host", [])
            host = hosts[0] if len(hosts) == 1 else ""
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
                return False
            try:
                port = urlsplit("http://" + host).port
            except ValueError:
                return False
            if port is not None and not 1 <= port <= 65535:
                return False
            origins = self.headers.get_all("Origin", [])
            return not origins or (len(origins) == 1 and origins[0] == f"http://{host}")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if handle_metrics(self, metrics_store):
                return
            if not self.allowed_host():
                self.send(403, {"error": "仅允许本机访问"})
                return
            try:
                url = urlsplit(self.path[len("/hand-qc") :])
                query = parse_qs(url.query)
                sid = query.get("id", [""])[0]
                if url.path.startswith("/static/"):
                    asset = static_assets.get(unquote(url.path[len("/static/") :]))
                    if asset is None:
                        self.send(404, {"error": "没有这个静态资源"})
                        return
                    mime = {
                        ".js": "text/javascript; charset=utf-8",
                        ".css": "text/css; charset=utf-8",
                        ".json": "application/json; charset=utf-8",
                    }.get(asset.suffix, "text/plain; charset=utf-8")
                    self.send(200, asset.read_bytes(), mime)
                    return
                if url.path in ("/", "/review"):
                    page = UI if url.path == "/review" else UI.with_name("workbench.html")
                    content = page.read_text()
                    nonce = secrets.token_urlsafe(20)
                    content = content.replace("<script>", f'<script nonce="{nonce}">')
                    self.send(
                        200,
                        content,
                        "text/html; charset=utf-8",
                        headers={
                            "Content-Security-Policy": f"default-src 'self'; script-src 'self' 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'self'"
                        },
                    )
                    return
                if url.path == "/api/workbench":
                    self.send(
                        200,
                        {
                            "token": token,
                            "batches": workbench.batches(),
                            "jobs": workbench.jobs(),
                            "active_runs": active_runs(),
                            "defaults": workbench.defaults(),
                            "output_dir": str(workbench.root),
                            "labels": LABELS,
                            "metric_method_version": "coordinate-metrics-v4",
                        },
                    )
                    return
                if url.path in ("/api/statistics", "/api/distance-samples", "/api/export-geometry"):
                    self.send(
                        410,
                        {
                            "status": "retired",
                            "error": "旧整批几何统计和导出接口已退役，请提交 /api/metrics/selections 后台选数任务。",
                            "replacement": "/api/metrics/selections",
                        },
                    )
                    return
                snapshot, reports = workbench.snapshot(query.get("run", [None])[0])
                run_id = snapshot.name
                qc_reports = reports
                if not (snapshot / "summary.json").is_file():
                    # 已提交的后质检报告优先；其余只展示清单绑定的已有几何。
                    reports = {**preview.reports(snapshot), **qc_reports}
                if url.path == "/api/batch":
                    state = workbench.run_state(snapshot, qc_reports)
                    if state["progress"] is not None:
                        state["progress"]["available_clips"] = sum(
                            r.get("preview_only", False)
                            or bool(r.get("coverage", {}).get("coordinate_frames"))
                            for r in reports.values()
                            if r.get("status") != "failed"
                        )
                    self.send(
                        200,
                        {
                            "run_id": run_id,
                            "token": token,
                            "labels": LABELS,
                            "schema_version": json.loads((snapshot / "provenance.json").read_text())[
                                "schema_version"
                            ],
                            "metric_method_version": "coordinate-metrics-v4",
                            **state,
                            "sources": [
                                {
                                    "id": r["source_id"],
                                    "status": r["status"],
                                    "category": r.get("source", {}).get("category", []),
                                    "video_id": r.get("source", {}).get("video_id") or r.get("recording_id"),
                                    "clip": r.get("source", {}).get("clip"),
                                    "capabilities": capabilities(r),
                                }
                                for r in reports.values()
                            ],
                        },
                    )
                elif url.path == "/api/source":
                    report = preview.report(snapshot, sid) if reports[sid].get("preview_only") else reports[sid]
                    # 只改展示说明，不改已提交报告、摘要或来源证明。
                    presented = dict(report)
                    vision = report.get("vision")
                    if isinstance(vision, dict):
                        presented["vision"] = {
                            **vision,
                            "projection": projection_for_display(vision.get("projection")),
                        }
                    self.send(200, presented)
                elif url.path == "/api/frames":
                    if sid not in reports:
                        raise ValueError("未知视频")
                    detail = query.get("detail", ["full"])[0]
                    metric = query.get("metric", [None])[0]
                    start, end = float(query["start"][0]), float(query["end"][0])
                    if reports[sid].get("preview_only"):
                        if detail not in {"full", "playback"}:
                            raise ValueError("帧窗口 detail 必须为 full 或 playback")
                        data = preview.frame_window(snapshot, sid, start, end)
                        data["detail"] = detail
                    else:
                        data = frame_window(snapshot, sid, start, end, detail=detail, metric=metric)
                    self.send(200, data)
                elif url.path == "/api/frame":
                    if sid not in reports:
                        raise ValueError("未知视频")
                    reader = preview.exact_frame if reports[sid].get("preview_only") else exact_frame
                    row = (
                        reader(snapshot, sid, index=int(query["frame"][0]))
                        if "frame" in query
                        else reader(snapshot, sid, timestamp=float(query["time"][0]))
                    )
                    self.send(200, row)
                elif url.path == "/api/video":
                    if reports[sid].get("preview_only"):
                        reports = {**reports, sid: preview.report(snapshot, sid)}
                    self.media(source(sid, reports, run_id))
                elif url.path == "/api/still":
                    frame_index = int(query["frame"][0])
                    if frame_index < 0:
                        raise ValueError("帧号不能为负")
                    if reports[sid].get("preview_only"):
                        reports = {**reports, sid: preview.report(snapshot, sid)}
                    self.still(source(sid, reports, run_id), reports[sid], frame_index, snapshot)
                else:
                    self.send(404, {"error": "没有这个接口"})
            except (ValueError, KeyError, OSError, av.error.FFmpegError) as exc:
                self.send(400, {"error": str(exc)})

        def do_POST(self):
            if handle_metrics(self, metrics_store):
                return
            if not self.allowed_host() or not secrets.compare_digest(
                self.headers.get("X-QC-Token", ""), token
            ):
                self.send(403, {"error": "任务请求来源无效"})
                return
            try:
                url = urlsplit(self.path[len("/hand-qc") :])
                if url.path != "/api/jobs" or self.headers.get("Content-Type") != "application/json":
                    raise ValueError("仅接受 JSON 任务")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("请求大小无效")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("任务必须是对象")
                if url.path == "/api/jobs":
                    self.send(202, workbench.submit(body))
                    return
            except BusyError as exc:
                self.send(409, {"error": str(exc)})
            except (ValueError, KeyError, OSError) as exc:
                self.send(400, {"error": str(exc)})

        def media(self, path):
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if not match or not any(match.groups()):
                    self.send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    return
                a, b = match.groups()
                if a:
                    start, end = int(a), min(int(b), end) if b else end
                else:
                    start = max(0, size - int(b))
                if not 0 <= start <= end < size:
                    self.send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                try:
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def still(self, path, report, index, snapshot):
            if report.get("preview_only"):
                row = preview.exact_frame(snapshot, report["source_id"], index=index)
                timestamp = row.get("video_timestamp_s", row["timestamp_s"])
            else:
                row = exact_frame(snapshot, report["source_id"], index=index)
                if report.get("vision", {}).get("timeline_status") != "aligned":
                    raise ValueError("没有可精确对齐的帧")
                timestamp = row.get("video_timestamp_s", row["timestamp_s"])
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                container.seek(int(timestamp / stream.time_base), stream=stream, backward=True)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    t = float(frame.pts * frame.time_base)
                    if abs(t - timestamp) <= 1e-6:
                        image = io.BytesIO()
                        frame.to_image().save(image, format="JPEG", quality=90)
                        self.send(200, image.getvalue(), "image/jpeg")
                        return
                    if t > timestamp + 1e-6:
                        break
            raise ValueError("无法按 PTS 解码指定帧")

    return Handler
