"""有界 CPU 预取；CUDA 模型仍只由调用者线程执行。"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any


class BoundedPrefetch:
    """最多保留 capacity 个排队项和 1 个正在准备的项。

    工作者自己创建、关闭迭代器，避免跨线程关闭正在执行的 PyAV generator。
    close 会取消排队并等待当前解码返回；外部模型进程超时负责异常底层 I/O。
    """

    def __init__(self, factory: Callable[[], Iterator[Any]], capacity: int):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("预取容量必须是正整数")
        self.factory = factory
        self.queue: queue.Queue = queue.Queue(maxsize=capacity)
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self._produce, name="wilor-decode-prefetch", daemon=True)
        self.prepare_s = 0.0
        self.wait_s = 0.0
        self.peak_queued = 0
        self.finished = False
        self.source_error: BaseException | None = None
        self.cleanup_error: BaseException | None = None
        self.error_delivered = False

    def _put(self, kind: str, value: Any) -> None:
        while not self.cancel.is_set():
            try:
                self.queue.put((kind, value), timeout=0.05)
                self.peak_queued = max(self.peak_queued, self.queue.qsize())
                return
            except queue.Full:
                pass

    def _produce(self) -> None:
        iterator = None
        try:
            iterator = iter(self.factory())
            while not self.cancel.is_set():
                started = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    self.prepare_s += time.perf_counter() - started
                    break
                self.prepare_s += time.perf_counter() - started
                self._put("item", item)
        except BaseException as exc:
            self.source_error = exc
        finally:
            try:
                if iterator is not None and hasattr(iterator, "close"):
                    iterator.close()
            except BaseException as exc:
                self.cleanup_error = exc
                if self.source_error is None:
                    self.source_error = exc
                elif self.source_error is not exc:
                    self.source_error.prefetch_cleanup_error = exc
                    if hasattr(self.source_error, "add_note"):
                        self.source_error.add_note(f"预取迭代器关闭也失败：{type(exc).__name__}: {exc}")
            # 清理成功前不能发布 end；取消后不往已无人消费的队列塞终态。
            # 错误保留在对象上，由 close() 核查，避免取消路径丢失线程异常。
            if not self.cancel.is_set():
                self._put("error", self.source_error) if self.source_error else self._put("end", None)

    def __enter__(self):
        self.thread.start()
        return self

    def __iter__(self):
        return self

    def __next__(self):
        if self.finished:
            raise StopIteration
        started = time.perf_counter()
        kind, value = self.queue.get()
        self.wait_s += time.perf_counter() - started
        if kind != "item":
            self.finished = True
            if kind == "error":
                self.error_delivered = True
                raise value
            raise StopIteration
        return value

    def close(self):
        self.cancel.set()
        self.finished = True
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError("预取解码未在 10 秒内退出；需要由本次模型进程的超时监督器清理")
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        if self.source_error is not None and not self.error_delivered:
            self.error_delivered = True
            raise self.source_error

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            if error is not cleanup_error:
                error.prefetch_cleanup_error = cleanup_error
                if hasattr(error, "add_note"):
                    error.add_note(f"预取收尾也失败（保留原异常）：{type(cleanup_error).__name__}: {cleanup_error}")
