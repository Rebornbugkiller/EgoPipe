"""本地复核服务：仅暴露当前批次列出的媒体，复核写入独立 SQLite。"""

import io
import json
import re
import secrets
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import av

from ..contracts import file_digest
from .evaluation import history, save_review
from .metrics import LABELS
from .review_policy import POLICY_VERSION
from .service import capabilities, exact_frame, frame_window, json_text
from .workbench import BusyError, Workbench

UI = Path(__file__).with_name("ui.html")
STATIC = UI.with_name("static")


def geometry_query(query):
    """几何接口仅接受批次内来源和固定筛选项，绝不接受文件路径。"""
    variant = query.get("variant", ["exported"])[0]
    if variant == "current":
        variant = "exported"
    population = query.get("population", ["observed"])[0]
    if variant not in ("exported", "raw") or population not in ("observed", "all"):
        raise ValueError("几何版本或统计人群无效")
    result = {"source_id": query.get("id", [None])[0], "variant": variant, "population": population}
    for name in ("min_value", "max_value"):
        if name in query:
            import math

            result[name] = float(query[name][0])
            if not math.isfinite(result[name]):
                raise ValueError("距离筛选范围必须为有限数值")
    if result.get("min_value", float("-inf")) > result.get("max_value", float("inf")):
        raise ValueError("距离筛选下限不能大于上限")
    if "group_id" in query:
        result["group_id"] = query["group_id"][0]
    return result


def make_handler(root):
    workbench = Workbench(root)
    token = secrets.token_urlsafe(32)
    verified = set()
    static_root = STATIC.resolve()
    static_assets = {
        path.relative_to(STATIC).as_posix(): path.resolve()
        for path in STATIC.rglob("*") if path.is_file() and path.resolve().is_relative_to(static_root)
        and (path.suffix in {".js", ".css", ".json", ".txt", ".md"} or path.name in {"LICENSE", "VERSION"})
    }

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
            if not self.allowed_host():
                self.send(403, {"error": "仅允许本机访问"})
                return
            try:
                url = urlsplit(self.path[len("/hand-qc"):])
                query = parse_qs(url.query)
                sid = query.get("id", [""])[0]
                if url.path.startswith("/static/"):
                    asset = static_assets.get(unquote(url.path[len("/static/"):]))
                    if asset is None:
                        self.send(404, {"error": "没有这个静态资源"})
                        return
                    mime = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                            ".json": "application/json; charset=utf-8"}.get(asset.suffix, "text/plain; charset=utf-8")
                    self.send(200, asset.read_bytes(), mime)
                    return
                if url.path in ("/", "/review"):
                    page = UI if url.path == "/review" else UI.with_name("workbench.html")
                    content = page.read_text()
                    nonce = secrets.token_urlsafe(20)
                    content = content.replace("<script>", f'<script nonce="{nonce}">')
                    self.send(200, content, "text/html; charset=utf-8", headers={
                        "Content-Security-Policy": f"default-src 'self'; script-src 'self' 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'self'"
                    })
                    return
                if url.path == "/api/workbench":
                    self.send(200, {"token": token, "batches": workbench.batches(), "jobs": workbench.jobs(),
                                    "defaults": workbench.defaults(), "output_dir": str(workbench.root), "labels": LABELS,
                                    "review_policy_version": POLICY_VERSION})
                    return
                if url.path == "/api/job-artifact":
                    path = workbench.artifact(query.get("job", [""])[0], query.get("name", [""])[0])
                    self.send(200, path.read_bytes(), headers={"Content-Disposition": f'attachment; filename="{path.name}"'})
                    return
                snapshot, reports = workbench.snapshot(query.get("run", [None])[0])
                run_id = snapshot.name
                if url.path == "/api/batch":
                    summary = json.loads((snapshot / "summary.json").read_text())
                    self.send(200, {"run_id": run_id, "token": token, "labels": LABELS,
                                    "schema_version": summary["schema_version"],
                                    "review_policy_version": POLICY_VERSION,
                                    "summary": summary,
                                    "sources": [{"id": r["source_id"], "status": r["status"],
                                                 "category": r.get("source", {}).get("category", []),
                                                 "events": len(r["events"]), "capabilities": capabilities(r)}
                                                for r in reports.values()]})
                elif url.path == "/api/source":
                    self.send(200, reports[sid])
                elif url.path in ("/api/statistics", "/api/distance-samples", "/api/export-geometry"):
                    from .geometry_view import geometry_csv, geometry_samples, geometry_statistics

                    options = geometry_query(query)
                    if options["source_id"] is not None and options["source_id"] not in reports:
                        raise ValueError("未知视频")
                    context = {"run_id": run_id, "filters": options,
                               "schema_version": json.loads((snapshot / "provenance.json").read_text())["schema_version"]}
                    if url.path == "/api/statistics":
                        self.send(200, {**geometry_statistics(snapshot, reports, **options), **context})
                    elif url.path == "/api/distance-samples":
                        self.send(200, {**geometry_samples(
                            snapshot, reports, **options, metric=query.get("metric", [None])[0],
                            offset=int(query.get("offset", ["0"])[0]), limit=int(query.get("limit", ["100"])[0])),
                                       **context})
                    else:
                        output_format = query.get("format", ["json"])[0]
                        if output_format == "csv":
                            content = geometry_csv(snapshot, reports, **options,
                                                   metric=query.get("metric", [None])[0])
                            self.send(200, content, "text/csv; charset=utf-8", {
                                "Content-Disposition": f'attachment; filename="geometry-{run_id}.csv"'})
                        elif output_format == "json":
                            self.send(200, {**geometry_statistics(snapshot, reports, **options), **context}, headers={
                                "Content-Disposition": f'attachment; filename="geometry-{run_id}.json"'})
                        else:
                            raise ValueError("下载格式必须为 json 或 csv")
                elif url.path == "/api/frames":
                    if sid not in reports:
                        raise ValueError("未知视频")
                    self.send(200, frame_window(snapshot, sid, float(query["start"][0]), float(query["end"][0])))
                elif url.path == "/api/frame":
                    if sid not in reports:
                        raise ValueError("未知视频")
                    row = exact_frame(snapshot, sid, index=int(query["frame"][0])) if "frame" in query else exact_frame(
                        snapshot, sid, timestamp=float(query["time"][0]))
                    self.send(200, row)
                elif url.path == "/api/reviews":
                    self.send(200, history(snapshot))
                elif url.path == "/api/export":
                    content = "".join(json_text(row) + "\n" for row in history(snapshot))
                    self.send(200, content, "application/x-ndjson", {"Content-Disposition": 'attachment; filename="hand-qc-reviews.jsonl"'})
                elif url.path == "/api/video":
                    self.media(source(sid, reports, run_id))
                elif url.path == "/api/still":
                    frame_index = int(query["frame"][0])
                    if frame_index < 0:
                        raise ValueError("帧号不能为负")
                    self.still(source(sid, reports, run_id), reports[sid], frame_index, snapshot)
                else:
                    self.send(404, {"error": "没有这个接口"})
            except (ValueError, KeyError, OSError, av.error.FFmpegError) as exc:
                self.send(400, {"error": str(exc)})

        def do_POST(self):
            if (not self.allowed_host() or
                    not secrets.compare_digest(self.headers.get("X-QC-Token", ""), token)):
                self.send(403, {"error": "复核请求来源无效"})
                return
            try:
                url = urlsplit(self.path[len("/hand-qc"):])
                if url.path not in ("/api/review", "/api/jobs") or self.headers.get("Content-Type") != "application/json":
                    raise ValueError("仅接受 JSON 任务或复核记录")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("请求大小无效")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("复核记录必须是对象")
                if url.path == "/api/jobs":
                    self.send(202, workbench.submit(body))
                    return
                snapshot, reports = workbench.snapshot(parse_qs(url.query).get("run", [body.get("run_id")])[0])
                source(body["source_id"], reports, snapshot.name)
                self.send(200, save_review(snapshot, reports, body))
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
            import sqlite3

            with sqlite3.connect(snapshot / "frames.sqlite") as db:
                row = db.execute("SELECT timestamp_s,payload FROM frames WHERE source_id=? AND frame_index=?",
                                 (report["source_id"], index)).fetchone()
            if row is None or report.get("vision", {}).get("timeline_status") != "aligned":
                raise ValueError("没有可精确对齐的帧")
            timestamp = json.loads(row[1]).get("video_timestamp_s", row[0])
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
