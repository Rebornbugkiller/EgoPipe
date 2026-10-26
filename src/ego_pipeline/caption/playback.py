"""仅供浏览器播放的低码率缓存；保持源 PTS，不参与模型输入或质量放行。"""
from __future__ import annotations

import fcntl
import json
import math
import os
import queue
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from ..contracts import digest, file_digest
from ..store import write_json

RECIPE = {"version": "caption-browser-h264-v1", "codec": "libx264", "max_width": 1280,
          "max_height": 720, "bitrate_bps": 1_200_000, "max_bitrate_bps": 1_600_000,
          "decoder_threads": 2, "encoder_threads": 4, "preserve_all_frames": True,
          "preserve_display_rotation": True, "preserve_display_aspect": True,
          "preset": "veryfast", "b_frames": 0, "buffer_bps": 3_200_000, "gop_s": 2,
          "audio": False}
NOTICE = "轻量预览保留全部视频帧和原始时间间隔，仅降低画质，不含声音；原画与标注不变。"


def identity(path):
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


@dataclass(frozen=True)
class Source:
    path: Path
    sha256: str
    start_s: float
    end_s: float
    signature: tuple

    @classmethod
    def read(cls, source):
        sha = source.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("源视频尚未完成完整 SHA256 检查")
        start, end = source.get("start_s"), source.get("end_s")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end) or end <= start):
            raise ValueError("源视频缺少有效的原始 PTS 区间")
        path = Path(source["video_path"]).resolve()
        return cls(path, sha, float(start), float(end), identity(path))

    @property
    def key(self):
        return digest({"source_sha256": self.sha256, "source_start_s": self.start_s,
                       "source_end_s": self.end_s, "recipe": RECIPE})

    def check(self, *, full=False):
        if identity(self.path) != self.signature:
            raise ValueError("源视频在预览准备期间发生变化，请重新加载")
        if full and (file_digest(self.path) != self.sha256 or identity(self.path) != self.signature):
            raise ValueError("源视频内容与标注指纹不一致，禁止发布预览")


def _encode(source, destination):
    """每个源视频帧只编码一次；封装时逐包还原原始帧间隔。"""
    offset = Fraction(str(source.start_s))
    expected_pts, durations = [], {}
    width = height = 0
    final_source_end = None
    rotation, source_sar, preview_sar = 0, Fraction(1), Fraction(1)
    with av.open(str(source.path)) as original:
        stream = original.streams.video[0]
        stream.codec_context.thread_count = RECIPE["decoder_threads"]
        stream.codec_context.thread_type = "SLICE"
        time_base = stream.time_base
        if time_base is None or time_base <= 0:
            raise ValueError("源视频缺少有效时间基准")
        rate = stream.average_rate or Fraction(30)
        source_sar = stream.sample_aspect_ratio or Fraction(1)
        with av.open(str(destination), mode="w", format="mp4",
                     options={"movflags": "+faststart"}) as output:
            target = output.add_stream(RECIPE["codec"], rate=rate)
            target.time_base = target.codec_context.time_base = time_base
            target.codec_context.thread_count = RECIPE["encoder_threads"]
            target.bit_rate = RECIPE["bitrate_bps"]
            target.pix_fmt = "yuv420p"
            target.options = {"preset": RECIPE["preset"], "bf": str(RECIPE["b_frames"]),
                              "maxrate": str(RECIPE["max_bitrate_bps"]),
                              "bufsize": str(RECIPE["buffer_bps"]),
                              "threads": str(RECIPE["encoder_threads"])}
            target.gop_size = max(1, round(float(rate) * RECIPE["gop_s"]))

            def mux(packets):
                for packet in packets:
                    pts = round(Fraction(packet.pts) * packet.time_base / time_base)
                    packet.duration = max(1, round(durations[pts] * time_base / packet.time_base))
                    output.mux(packet)

            previous = None
            for frame in original.decode(stream):
                if frame.pts is None:
                    raise ValueError("源帧缺少 PTS，不能生成对齐预览")
                final_source_end = (frame.pts + frame.duration) * frame.time_base if frame.duration else None
                pts = round((frame.pts * frame.time_base - offset) / time_base)
                if (not expected_pts and pts != 0) or (expected_pts and pts <= expected_pts[-1]):
                    raise ValueError("源 PTS 起点或顺序与标注不一致")
                if float(pts * time_base) >= source.end_s - source.start_s + float(time_base):
                    raise ValueError("源视频帧超出标注登记的原始时间区间")
                if previous is None:
                    scale = min(1., RECIPE["max_width"] / frame.width,
                                RECIPE["max_height"] / frame.height)
                    width, height = max(2, int(frame.width * scale) // 2 * 2), max(2, int(frame.height * scale) // 2 * 2)
                    target.width, target.height = width, height
                    rotation = frame.rotation
                    if rotation:
                        if not hasattr(target, "set_display_rotation"):
                            raise ValueError("当前编码环境不能保留源旋转，请使用原画")
                        target.set_display_rotation(rotation)
                    preview_sar = source_sar * Fraction(frame.width * height, frame.height * width)
                    target.sample_aspect_ratio = preview_sar
                else:
                    if frame.rotation != rotation:
                        raise ValueError("源视频旋转在途中变化，请使用原画")
                    durations[previous.pts] = pts - previous.pts
                    mux(target.encode(previous))
                previous = frame.reformat(width=width, height=height, format="yuv420p")
                previous.pts, previous.time_base = pts, time_base
                expected_pts.append(pts)
            if previous is None:
                raise ValueError("源视频没有可解码帧")
            if final_source_end is not None and abs(float(final_source_end) - source.end_s) > max(1e-6, float(time_base) * 2):
                raise ValueError("源视频结束时刻与标注不一致，禁止拉长预览")
            durations[previous.pts] = max(1, round((Fraction(str(source.end_s)) - offset) / time_base) - previous.pts)
            mux(target.encode(previous))
            mux(target.encode(None))
    # 只检查封装包，不再次解码整片；一包一帧且无 B 帧，逐个核对原 PTS。
    actual = []
    with av.open(str(destination)) as preview:
        if (preview.streams.video[0].sample_aspect_ratio or Fraction(1)) != preview_sar:
            raise ValueError("预览像素比例未保留，请使用原画")
        for packet in preview.demux(video=0):
            if packet.pts is not None:
                actual.append(round(packet.pts * packet.time_base / time_base))
    if actual != expected_pts:
        raise ValueError("预览帧数或时间间隔不匹配，禁止发布")
    with av.open(str(destination)) as preview:
        if next(preview.decode(video=0)).rotation != rotation:
            raise ValueError("预览旋转未保留，请使用原画")
    return {"width": width, "height": height, "frame_count": len(expected_pts),
            "source_fps": float(rate), "preserved_all_video_frames": True,
            "rotation_degrees": rotation, "source_sample_aspect_ratio": str(source_sar),
            "preview_sample_aspect_ratio": str(preview_sar),
            "frame_pts_sha256": digest(expected_pts), "time_base": str(time_base)}


def build_preview(source, root):
    """跨进程按缓存键加锁；完整视频和元数据一起提交，绝不暴露临时文件。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock_root = root / "locks"
    lock_root.mkdir(exist_ok=True)
    destination = root / source.key
    with (lock_root / (source.key + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source.check(full=True)
        try:
            saved = json.loads((destination / "metadata.json").read_text())
            media = destination / "preview.mp4"
            if (saved["source_sha256"] == source.sha256 and saved["recipe"] == RECIPE
                    and saved["source_offset_s"] == source.start_s and saved["source_end_s"] == source.end_s
                    and media.stat().st_size == saved["size_bytes"]
                    and file_digest(media) == saved["preview_sha256"]):
                source.check()
                return media, saved
        except (OSError, ValueError, KeyError, TypeError):
            pass
        staging = root / ("." + source.key + "." + uuid.uuid4().hex + ".tmp")
        staging.mkdir()
        try:
            started = time.monotonic()
            media = staging / "preview.mp4"
            details = _encode(source, media)
            source.check(full=True)
            saved = {**details, "recipe": RECIPE, "source_sha256": source.sha256,
                     "source_offset_s": source.start_s, "source_end_s": source.end_s,
                     "duration_s": source.end_s - source.start_s, "time_basis": "source_pts_seconds",
                     "time_transform": {"scale": 1., "source_offset_s": source.start_s},
                     "preview_sha256": file_digest(media), "size_bytes": media.stat().st_size,
                     "elapsed_s": time.monotonic() - started,
                     "max_bitrate_bps": RECIPE["max_bitrate_bps"], "audio": False,
                     "notice": NOTICE, "is_annotation_input": False}
            write_json(staging / "metadata.json", saved)
            source.check()
            if destination.exists():
                os.replace(destination, root / ("." + source.key + ".invalid-" + uuid.uuid4().hex))
            os.replace(staging, destination)
            return destination / "preview.mp4", saved
        finally:
            if staging.exists():
                shutil.rmtree(staging)


class PlaybackCache:
    """每任务 2 解码加 4 编码线程，两个任务最多 12 个 codec 线程，最多四项等待。"""
    def __init__(self, root, *, workers=2, max_queued=4, builder=build_preview):
        if not 1 <= workers <= 2 or max_queued < 1:
            raise ValueError("预览任务并发或队列大小无效")
        self.root, self.builder = Path(root), builder
        self.queue = queue.Queue(maxsize=max_queued)
        self.lock, self.jobs = threading.RLock(), {}
        self.workers = workers
        self.started = False

    def _start(self):
        if not self.started:
            self.started = True
            for i in range(self.workers):
                threading.Thread(target=self._work, name=f"caption-playback-{i}", daemon=True).start()

    def request(self, source, *, prepare=True):
        source = Source.read(source)
        with self.lock:
            job = self.jobs.get(source.key)
            if job is not None:
                if job["source_identity"] != source.signature:
                    return {"state": "failed", "error": "源视频身份已变化，请重新加载标注", "queued": False}
                if job["state"] == "ready":
                    try:
                        if identity(job["path"]) != job["preview_identity"]:
                            raise ValueError("预览文件已变化，请重新生成")
                    except (OSError, ValueError):
                        return {"state": "failed", "error": "预览缓存已变化或不可读取", "queued": False}
                return {k: v for k, v in job.items() if k not in {"source_identity", "preview_identity"}}
            if not prepare:
                return {"state": "preparing", "queued": False, "retry_after_s": 2}
            job = {"state": "preparing", "queued": True, "retry_after_s": 2,
                   "source_identity": source.signature}
            try:
                self.queue.put_nowait((source, job))
            except queue.Full:
                return {"state": "preparing", "queued": False, "queue_full": True, "retry_after_s": 2}
            self.jobs[source.key] = job
            self._start()
            return {"state": "preparing", "queued": True, "retry_after_s": 2}

    def _work(self):
        while True:
            source, job = self.queue.get()
            try:
                with self.lock:
                    job["queued"] = False
                media, metadata = self.builder(source, self.root)
                source.check()
                with self.lock:
                    job.update(state="ready", path=media, metadata=metadata, preview_identity=identity(media))
            except Exception as exc:
                with self.lock:
                    job.update(state="failed", error=f"预览准备失败：{type(exc).__name__}: {exc}")
            finally:
                self.queue.task_done()
