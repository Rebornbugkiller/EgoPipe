"""低频本地进度快照；后台落盘不参与模型执行或输出数组。"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any


def _start_ticks() -> int | None:
    try:
        stat = Path(f"/proc/{os.getpid()}/stat").read_text()
        return int(stat[stat.rfind(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _warn(message: str):
    # 用户把 warnings 配成 error 时，观测错误也不能改变模型的成功/失败结果。
    try:
        warnings.warn(message, RuntimeWarning)
    except Exception:
        pass


def _runtime_threads() -> dict[str, int | str]:
    result: dict[str, int | str] = {}
    for module_name, names in (
        ("torch", ("get_num_threads", "get_num_interop_threads")),
        ("cv2", ("getNumThreads",)),
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name in names:
            function = getattr(module, name, None)
            if not callable(function):
                continue
            try:
                result[f"{module_name}.{name}"] = int(function())
            except Exception as exc:
                result[f"{module_name}.{name}.error"] = type(exc).__name__
    return result


def _thread_cpu(native_id: int) -> dict[str, int] | None:
    try:
        stat = Path(f"/proc/self/task/{native_id}/stat").read_text()
        fields = stat[stat.rfind(")") + 2:].split()
        return {"user_ticks": int(fields[11]), "system_ticks": int(fields[12]),
                "ticks_per_second": os.sysconf("SC_CLK_TCK")}
    except (OSError, ValueError, IndexError):
        return None


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class ProgressRecorder:
    """仅复制计数器和阶段，不保留视频路径或图像。

    writer 与推理线程分离，CUDA/解码等待时仍刷新 elapsed 值。若原生调用持有
    Python GIL，Python writer 也可能延迟；不能把缺快照本身判为模型没有推进。
    进度写失败会出现在返回 metrics 和 stderr，推理结果不受影响。
    """

    def __init__(self, path: Path | None, interval_s: float = 0, *, stacks: bool = False):
        if (isinstance(interval_s, bool) or not isinstance(interval_s, (int, float))
                or not math.isfinite(interval_s) or interval_s < 0):
            raise ValueError("progress_interval_s 必须是非负有限秒数，0 表示关闭")
        self.path = path
        self.interval_s = float(interval_s)
        self.enabled = self.interval_s > 0
        if self.enabled and path is None:
            raise ValueError("开启进度快照需要输出路径")
        if type(stacks) is not bool:
            raise ValueError("progress_stacks 必须是布尔值")
        self.stacks = stacks
        self.started_at = time.time()
        self.started_monotonic = time.monotonic()
        self.start_ticks = _start_ticks() if self.enabled else None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.metrics: dict[str, Any] = {}
        self.channels: dict[str, dict[str, Any]] = {}
        self.status = "running"
        self.error_type: str | None = None
        self.failure: dict[str, Any] | None = None
        self.write_errors = 0
        self.last_write_error_type: str | None = None
        self.write_count = 0
        self.last_write_succeeded_at = None
        self.sequence = 0
        self.prefetch = None

    def __enter__(self):
        if self.enabled:
            self.phase("main", "starting")
            self.thread = threading.Thread(target=self._write_loop, name="wilor-progress", daemon=True)
            self.thread.start()
        return self

    def attach(self, metrics: dict[str, Any]):
        self.metrics = metrics

    def phase(self, channel: str, stage: str, frame: int | None = None):
        if not self.enabled:
            return
        now, monotonic = time.time(), time.monotonic()
        with self.lock:
            previous = self.channels.get(channel, {})
            self.channels[channel] = {
                "stage": stage, "started_at": now, "started_monotonic": monotonic,
                "last_frame": previous.get("last_frame") if frame is None else int(frame),
                "thread_native_id": threading.get_native_id(),
                "thread_ident": threading.get_ident(),
            }

    def capture_failure(self, exception: BaseException):
        """首次异常现场单独保留，随后 cleanup/idle 更新不能覆盖它。"""
        if not self.enabled:
            return
        with self.lock:
            if self.failure is not None:
                return
            monotonic = time.monotonic()
            self.failure = {
                "error_type": type(exception).__name__, "captured_at": time.time(),
                "channels": {
                    key: {**{k: v for k, v in value.items()
                             if k not in {"started_monotonic", "thread_ident"}},
                          "elapsed_s": monotonic - value["started_monotonic"]}
                    for key, value in self.channels.items()
                },
            }

    def snapshot(self) -> dict[str, Any]:
        now, monotonic = time.time(), time.monotonic()
        with self.lock:
            channels = {
                key: {**{k: v for k, v in value.items() if k != "started_monotonic"},
                      "elapsed_s": monotonic - value["started_monotonic"]}
                for key, value in self.channels.items()
            }
        if self.stacks:
            active_frames = sys._current_frames()
            for channel in list(channels.values())[:8]:
                if channel["elapsed_s"] < 5:
                    continue
                frame = active_frames.get(channel["thread_ident"])
                stack = []
                for _ in range(3):
                    if frame is None:
                        break
                    stack.append({"function": frame.f_code.co_name,
                                  "file": Path(frame.f_code.co_filename).name,
                                  "line": frame.f_lineno})
                    frame = frame.f_back
                channel["python_stack"] = stack
            del active_frames
        for channel in channels.values():
            del channel["thread_ident"]
            cpu = _thread_cpu(channel["thread_native_id"])
            if cpu is not None:
                channel["thread_cpu"] = cpu
        metrics = self.metrics.copy()
        if self.prefetch is not None:
            metrics["decode_wait_s"] = self.prefetch.wait_s
            metrics["peak_prefetch_frames"] = self.prefetch.peak_queued
        return {
            "schema_version": 1, "pid": os.getpid(), "start_ticks": self.start_ticks,
            "started_at": self.started_at, "updated_at": now,
            "elapsed_s": monotonic - self.started_monotonic,
            "sequence": self.sequence, "status": self.status, "error_type": self.error_type,
            "failure": self.failure,
            "channels": channels, "metrics": metrics,
            "detector_calls": metrics.get("detector_calls", 0),
            "reconstruction_batches": metrics.get("reconstruction_batches", 0),
            "write_errors": self.write_errors, "last_write_error_type": self.last_write_error_type,
            "last_write_succeeded_at": self.last_write_succeeded_at,
            "runtime_threads": _runtime_threads(),
            "note": "阶段 elapsed_s 含当前尚未完成的调用；累计指标只统计已返回调用。",
        }

    def _write_once(self):
        try:
            self.sequence += 1
            atomic_json(self.path, self.snapshot())
            self.write_count += 1
            self.last_write_succeeded_at = time.time()
        except Exception as exc:
            self.write_errors += 1
            self.last_write_error_type = type(exc).__name__
            if self.write_errors == 1:
                # 不把异常字符串中的源路径带入日志；失败类型和计数足以定位观测问题。
                _warn(f"WiLoR 进度快照写入失败：{type(exc).__name__}")

    def _write_loop(self):
        self._write_once()
        while not self.stop.wait(self.interval_s):
            self._write_once()
        self._write_once()

    def __exit__(self, kind, value, traceback):
        if not self.enabled:
            return
        self.status = "failed" if kind else "complete"
        self.error_type = kind.__name__ if kind else None
        if value is not None:
            self.capture_failure(value)
        self.stop.set()
        self.thread.join(timeout=1)
        self.metrics.update(
            progress_write_errors=self.write_errors,
            progress_last_write_error_type=self.last_write_error_type,
            progress_writer_stopped=not self.thread.is_alive(),
            progress_snapshot_count=self.write_count,
        )
        if self.thread.is_alive():
            _warn("WiLoR 进度 writer 未在 1 秒内退出")
