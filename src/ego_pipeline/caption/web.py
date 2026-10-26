"""Caption 本机复核页面：仅允许批次登记的媒体和版本化修订。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import uuid
from fractions import Fraction
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import av

from ..contracts import digest, file_digest
from ..store import TaskStore, write_json
from .playback import NOTICE, RECIPE, PlaybackCache
from .review import (
    ReviewConflict,
    annotation_bounds,
    export_result,
    get_review,
    history,
    load_result,
    load_run,
    save_review,
)

UI = Path(__file__).with_name("ui.html")


def make_handler(root):
    root = Path(root).resolve()
    ui_path = Path(os.environ.get("EGO_CAPTION_UI_PATH", UI))
    if not ui_path.is_absolute():
        raise ValueError("Caption 页面资源必须使用绝对路径")
    token = secrets.token_urlsafe(32)
    verified = set()
    preview_store = TaskStore(root / "playback-cache")
    playback_cache = PlaybackCache(root / "playback-cache" / "preview")

    def source(result):
        expected = result["source"].get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ReviewConflict("源视频尚未完成指纹检查，当前报告仅供查看")
        path = Path(result["source"]["video_path"]).resolve()
        stat = path.stat()
        identity = (str(path), expected, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if identity not in verified:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != expected or path.stat() != stat:
                raise ReviewConflict("源视频已变化，请重新标注后再复核")
            verified.add(identity)
        return path

    def playback_path(path, result):
        """非零 PTS 的浏览器媒体时钟不统一；无损重封装成从 0 开始的预览。"""
        start = result["source"].get("start_s")
        if not isinstance(start, (int, float)) or abs(start) < 1e-9:
            return path
        key = digest({"source_sha256": result["source"]["sha256"], "start_s": start,
                      "recipe": "caption-playback-zero-pts-v1"})
        directory = root / "playback-cache" / "media"
        destination, metadata = directory / (key + ".mp4"), directory / (key + ".json")
        directory.mkdir(parents=True, exist_ok=True)
        with preview_store.lock(key):
            try:
                saved = json.loads(metadata.read_text())
                if (saved["source_sha256"] == result["source"]["sha256"]
                        and saved["source_offset_s"] == start
                        and file_digest(destination) == saved["preview_sha256"]):
                    return destination
            except (OSError, ValueError, KeyError):
                pass
            temporary = directory / ("." + key + "." + uuid.uuid4().hex + ".mp4")
            try:
                with av.open(str(path)) as original, av.open(str(temporary), mode="w", format="mp4",
                                                            options={"movflags": "+faststart"}) as output:
                    stream = original.streams.video[0]
                    target = output.add_stream_from_template(stream)
                    target.metadata.update(stream.metadata)
                    for packet in original.demux(stream):
                        if packet.dts is None:
                            continue
                        offset = round(Fraction(str(start)) / packet.time_base)
                        if packet.pts is not None:
                            packet.pts -= offset
                        packet.dts -= offset
                        packet.stream = target
                        output.mux(packet)
                os.replace(temporary, destination)
                write_json(metadata, {"source_sha256": result["source"]["sha256"], "source_offset_s": start,
                                      "preview_sha256": file_digest(destination),
                                      "notice": "仅重封装视频轨道，保留帧间隔；源 PTS = 预览时间 + source_offset_s"})
            except (av.error.FFmpegError, ValueError, IndexError) as exc:
                raise ValueError("无法生成时间归零的回放预览，请核对视频容器与编解码格式") from exc
            finally:
                temporary.unlink(missing_ok=True)
        return destination

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, content, mime="application/json; charset=utf-8", headers=None):
            if isinstance(content, (dict, list)):
                content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
            elif isinstance(content, str):
                content = content.encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            response_headers = {"Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
                                **(headers or {})}
            for key, value in response_headers.items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(content)

        def check_origin(self):
            # SSH 本地端口可以与监听端口不同；只接受严格的 loopback authority。
            hosts = self.headers.get_all("Host", [])
            host = hosts[0] if len(hosts) == 1 else ""
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
                raise PermissionError("仅允许通过本机地址访问 Caption 工作台")
            try:
                port = urlsplit("http://" + host).port
            except ValueError as exc:
                raise PermissionError("本机地址端口无效") from exc
            if port is not None and not 1 <= port <= 65535:
                raise PermissionError("本机地址端口无效")
            origins = self.headers.get_all("Origin", [])
            if len(origins) > 1 or (origins and origins[0] != f"http://{host}"):
                raise PermissionError("不接受其他页面发起的请求")

        def dispatch(self):
            self.check_origin()
            url = urlsplit(self.path[len("/caption"):])
            query = parse_qs(url.query)
            sid = query.get("id", [""])[0]
            if self.command == "POST":
                if not secrets.compare_digest(self.headers.get("X-Caption-CSRF", ""), token):
                    raise PermissionError("页面校验失效，请重新打开工作台")
                if url.path != "/api/review":
                    return self.send(404, {"error": "没有这个接口"})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("复核请求必须使用 JSON")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    return self.send(413, {"error": "复核请求过大或为空"})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("复核记录必须为对象")
                if not isinstance(body.get("run_id"), str) or not body["run_id"]:
                    raise ValueError("复核必须绑定当前 run_id")
                result = load_result(root, body["session_id"])
                source(result)
                value = save_review(root, body["session_id"], result_version=body["result_version"],
                                    expected_revision=body["expected_revision"], segments=body["segments"],
                                    reviewer=body["reviewer"], expected_run_id=body["run_id"])
                return self.send(200, value)
            if url.path == "/":
                nonce = secrets.token_urlsafe(20)
                content = ui_path.read_text().replace("<script>", f'<script nonce="{nonce}">')
                return self.send(200, content, "text/html; charset=utf-8", {
                    "Content-Security-Policy": f"default-src 'self'; script-src 'self' 'nonce-{nonce}'; "
                    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; "
                    "connect-src 'self'; frame-ancestors 'self'"})
            if url.path in ("/api/batch", "/api/progress"):
                try:
                    run = load_run(root, query.get("run", [None])[0])
                except FileNotFoundError:
                    return self.send(200, {"run_id": None, "status": "empty", "sessions": [], "csrf_token": token})
                rows = [{"session_id": key, "status": row.get("status"), "ready": bool(row.get("report_path")),
                         "completed_windows": row.get("completed_windows"), "total_windows": row.get("total_windows")}
                        for key, row in run["sessions"].items()]
                return self.send(200, {"run_id": run.get("run_id"), "status": run.get("status"),
                                       "started_at": run.get("started_at"), "finished_at": run.get("finished_at"),
                                       "sessions": rows, "csrf_token": token})
            if url.path == "/api/source":
                run_id = query.get("run", [None])[0]
                run = load_run(root, run_id)
                result = load_result(root, sid, run_id)
                can_edit = all(key in result["source"] for key in ("start_s", "end_s", "sha256"))
                if can_edit:
                    annotation_bounds(result["source"])
                read_only = run.get("run_id") != load_run(root).get("run_id") or not can_edit
                return self.send(200, {"run_id": run.get("run_id"), "read_only": read_only,
                                       "can_play": can_edit, "result": result,
                                       "review": get_review(root, sid, result["result_version"], run_id=run_id)})
            if url.path == "/api/review":
                run_id = query.get("run", [None])[0]
                result = load_result(root, sid, run_id)
                return self.send(200, get_review(root, sid, query.get("version", [result["result_version"]])[0],
                                                 run_id=run_id))
            if url.path == "/api/history":
                load_result(root, sid)
                return self.send(200, history(root, sid))
            if url.path == "/api/export":
                run_id = query.get("run", [None])[0]
                source(load_result(root, sid, run_id))
                value = export_result(root, sid, mode=query.get("mode", ["reviewed"])[0], run_id=run_id)
                return self.send(200, value, headers={
                    "Content-Disposition": f'attachment; filename="captions-{sid}-{value["export_kind"]}.json"'})
            if url.path in ("/api/playback", "/api/media"):
                run_id = load_run(root, query.get("run", [None])[0])["run_id"]
                result = load_result(root, sid, run_id)
                if query.get("version", [result["result_version"]])[0] != result["result_version"]:
                    raise ReviewConflict("模型结果已更新，请刷新后播放")
                quality = query.get("quality", ["original"])[0]
                if quality not in ("original", "preview"):
                    raise ValueError("播放画质必须为 original 或 preview")
                if url.path == "/api/playback" or quality == "preview":
                    cached = playback_cache.request(result["source"], prepare=url.path == "/api/playback")
                    params = {"id": sid, "version": result["result_version"], "run": run_id}
                    playback = {"state": cached["state"], "queued": cached.get("queued", False),
                                "queue_full": cached.get("queue_full", False), "retry_after_s": 2,
                                "original_url": "/caption/api/media?" + urlencode({**params, "quality": "original"}),
                                "preview_url": None, "width": None, "height": None,
                                "max_bitrate_bps": RECIPE["max_bitrate_bps"],
                                "source_offset_s": result["source"]["start_s"],
                                "source_end_s": result["source"]["end_s"],
                                "time_basis": "source_pts_seconds", "notice": NOTICE,
                                "audio": False}
                    if cached.get("error"):
                        playback["error"] = cached["error"]
                    if cached["state"] == "ready":
                        playback.update({k: cached["metadata"][k] for k in (
                            "width", "height", "frame_count", "source_fps", "duration_s", "elapsed_s",
                            "size_bytes", "preview_sha256", "preserved_all_video_frames", "time_transform")})
                        playback["preview_url"] = "/caption/api/media?" + urlencode({**params, "quality": "preview"})
                    if url.path == "/api/playback":
                        return self.send(200, playback)
                    if cached["state"] != "ready":
                        return self.send(409 if cached["state"] == "failed" else 202, playback,
                                         headers={"Retry-After": "2"})
                    return self.media(cached["path"])
                return self.media(playback_path(source(result), result))
            return self.send(404, {"error": "没有这个接口"})

        def media(self, path):
            with path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                start, end, status = 0, size - 1, 200
                requested = self.headers.get("Range")
                if requested:
                    match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                    if not match or not any(match.groups()):
                        return self.send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    a, b = match.groups()
                    if a:
                        start = int(a)
                        end = min(end, int(b)) if b else end
                    else:
                        start = max(0, size - int(b))
                    if not 0 <= start <= end < size:
                        return self.send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(max(0, end - start + 1)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if self.command == "HEAD":
                    return
                stream.seek(start)
                remaining = max(0, end - start + 1)
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def handle_request(self):
            try:
                self.dispatch()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except PermissionError as exc:
                self.send(403, {"error": str(exc)})
            except ReviewConflict as exc:
                self.send(409, {"error": str(exc)})
            except FileNotFoundError:
                self.send(404, {"error": "结果或媒体文件尚不存在"})
            except KeyError as exc:
                self.send(400, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self.send(400, {"error": str(exc)})
            except OSError:
                self.send(409, {"error": "文件暂不可读取，请核对结果目录"})

        do_GET = handle_request
        do_HEAD = handle_request
        do_POST = handle_request

    return Handler
