"""DROID 请求内的预处理帧缓存；有界内存，超出部分写到指定本地目录。"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .common import BackendError

# 默认开启：DROID 每个视频要解码两遍，缓存首遍给 terminate 重放，实测省约 15%。
# 预算按请求实际占用自动定容；超过该上限时放弃缓存（两遍解码仍然正确，只是慢），
# 不让默认值把原本能跑的长视频变成失败。
DEFAULT_MAX_BYTES = 16 << 30


def _default_directory() -> str:
    """默认落在节点本地临时目录（跟随 TMPDIR），不写共享存储。"""
    path = Path(tempfile.gettempdir()) / "ego-prepared-frames"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def cache_settings(config, *, frames=None, frame_bytes=None):
    enabled = config.get("prepared_frame_cache", True)
    if type(enabled) is not bool:
        raise BackendError("prepared_frame_cache 必须为布尔值")
    if not enabled:
        return None
    memory = config.get("prepared_frame_cache_memory_bytes", 256 << 20)
    maximum = config.get("prepared_frame_cache_max_bytes")
    if maximum is None:
        if frames is not None and frame_bytes is not None:
            required = frames * frame_bytes
            if required > DEFAULT_MAX_BYTES:
                return None
            # 内存预算是缓存的最小可用上限；短视频也不能因为 required 小于
            # memory 而触发“memory > max”校验。
            maximum = max(required, memory)
        else:
            maximum = DEFAULT_MAX_BYTES
    if (type(memory) is not int or type(maximum) is not int
            or memory < 0 or maximum < 1 or memory > maximum):
        raise BackendError("预处理缓存须满足 0 <= memory_bytes <= max_bytes，max_bytes 必须为正整数")
    directory = config.get("prepared_frame_cache_dir")
    if directory is None:
        directory = _default_directory()
    elif (not isinstance(directory, str) or not Path(directory).is_absolute()
          or not Path(directory).is_dir()):
        raise BackendError("prepared_frame_cache_dir 必须是已有节点本地目录的绝对路径")
    return {"directory": directory, "memory_bytes": memory, "max_bytes": maximum}


class PreparedFrameCache:
    """只重放完整首遍；磁盘记录校验摘要，缓存和模型不共享可写数组。"""

    def __init__(self, timestamps, *, directory, memory_bytes, max_bytes):
        self.timestamps = np.array(timestamps, dtype=np.float64, copy=True)
        if (self.timestamps.ndim != 1 or not len(self.timestamps)
                or not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0)):
            raise BackendError("预处理缓存需要完整、严格递增的源 PTS")
        if (type(memory_bytes) is not int or type(max_bytes) is not int
                or memory_bytes < 0 or max_bytes < 1 or memory_bytes > max_bytes):
            raise BackendError("预处理缓存字节预算无效")
        self.memory_limit, self.max_bytes = memory_bytes, max_bytes
        self.directory = Path(tempfile.mkdtemp(prefix="droid-prepared-", dir=directory))
        self._records = []
        self._shape = None
        self._spool = None
        self._lock = threading.RLock()
        self._sealed = False
        self._closed = False
        self.metrics = {
            "prepared_cache_frames": 0, "prepared_cache_memory_frames": 0,
            "prepared_cache_spilled_frames": 0, "prepared_cache_replayed_frames": 0,
            "prepared_cache_memory_peak_bytes": 0, "prepared_cache_spill_bytes": 0,
            "prepared_cache_payload_bytes": 0, "prepared_cache_store_s": 0.0,
            "prepared_cache_replay_s": 0.0, "prepared_cache_cleanup_s": 0.0,
            "prepared_cache_complete": False, "prepared_cache_cleaned": False,
        }

    def append(self, index, timestamp, image, intrinsics):
        started = time.perf_counter()
        with self._lock:
            if self._closed or self._sealed:
                raise BackendError("预处理缓存已关闭或已封存")
            if (type(index) is not int or index != len(self._records)
                    or index >= len(self.timestamps) or timestamp != self.timestamps[index]):
                raise BackendError("预处理缓存帧序号或 PTS 与完整源时间轴不一致")
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.ndim != 3 or image.shape[2] != 3 or min(image.shape) < 1
                    or (self._shape is not None and image.shape != self._shape)):
                raise BackendError("预处理缓存只接受尺寸固定的三通道 uint8 帧")
            if (not isinstance(intrinsics, np.ndarray) or intrinsics.dtype != np.float32
                    or intrinsics.shape != (4,) or not np.isfinite(intrinsics).all()):
                raise BackendError("预处理缓存只接受 float32 的四项相机内参")
            size = image.nbytes + intrinsics.nbytes
            if self.metrics["prepared_cache_payload_bytes"] + size > self.max_bytes:
                raise BackendError("DROID 预处理缓存超过总字节预算；请增加节点本地预算或关闭缓存")
            self._shape = image.shape
            if self.metrics["prepared_cache_memory_peak_bytes"] + size <= self.memory_limit:
                pixels, matrix = image.copy(order="C"), intrinsics.copy()
                pixels.flags.writeable = matrix.flags.writeable = False
                record = (pixels, matrix)
                self.metrics["prepared_cache_memory_peak_bytes"] += size
                self.metrics["prepared_cache_memory_frames"] += 1
            else:
                if self._spool is None:
                    self._spool = (self.directory / "frames.bin").open("w+b", buffering=0)
                payload = image.tobytes(order="C") + intrinsics.tobytes()
                offset = self._spool.tell()
                if self._spool.write(payload) != size:
                    raise BackendError("DROID 预处理缓存写入不完整")
                record = (offset, hashlib.sha256(payload).digest())
                self.metrics["prepared_cache_spill_bytes"] += size
                self.metrics["prepared_cache_spilled_frames"] += 1
            self._records.append((index, float(timestamp), record))
            self.metrics["prepared_cache_frames"] += 1
            self.metrics["prepared_cache_payload_bytes"] += size
            self.metrics["prepared_cache_store_s"] += time.perf_counter() - started

    def seal(self):
        with self._lock:
            if self._closed or self._sealed or len(self._records) != len(self.timestamps):
                raise BackendError("预处理缓存首遍未完整完成，拒绝重放")
            self._sealed = True
            self.metrics["prepared_cache_complete"] = True

    def replay(self):
        for expected in range(len(self.timestamps)):
            started = time.perf_counter()
            with self._lock:
                if self._closed or not self._sealed:
                    raise BackendError("预处理缓存未封存或已关闭，拒绝重放")
                index, timestamp, record = self._records[expected]
                if index != expected or timestamp != self.timestamps[expected]:
                    raise BackendError("预处理缓存重放帧序号或 PTS 不一致")
                if isinstance(record[0], np.ndarray):
                    image, intrinsics = record[0].copy(), record[1].copy()
                else:
                    pixels = int(np.prod(self._shape))
                    self._spool.seek(record[0])
                    payload = self._spool.read(pixels + 16)
                    if len(payload) != pixels + 16 or hashlib.sha256(payload).digest() != record[1]:
                        raise BackendError("DROID 预处理缓存记录不完整或摘要不匹配")
                    image = np.frombuffer(payload, dtype=np.uint8, count=pixels).reshape(self._shape).copy()
                    intrinsics = np.frombuffer(payload, dtype=np.float32, count=4, offset=pixels).copy()
                self.metrics["prepared_cache_replayed_frames"] += 1
                self.metrics["prepared_cache_replay_s"] += time.perf_counter() - started
            yield index, image, intrinsics

    def close(self):
        started = time.perf_counter()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._spool is not None:
                    self._spool.close()
            finally:
                self._records.clear()
                shutil.rmtree(self.directory)
                self.metrics["prepared_cache_cleaned"] = True
                self.metrics["prepared_cache_cleanup_s"] = time.perf_counter() - started

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup_error:
            if error is None:
                raise
            error.prepared_cache_cleanup_error = str(cleanup_error)
            if hasattr(error, "add_note"):
                error.add_note(f"预处理缓存清理失败：{cleanup_error}")
