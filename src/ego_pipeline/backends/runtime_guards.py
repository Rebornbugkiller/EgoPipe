"""节点本地跨进程 GPU 互斥与两路模型加载闸门。"""
from __future__ import annotations

import fcntl
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
_LOCAL = threading.local()


@contextmanager
def gpu_execution_lock(config=None):
    """只包 GPU 调用；相同线程可重入，CPU 解码和裁切在锁外执行。"""
    path = (config or {}).get("gpu_lock_path") or os.environ.get("EGO_GPU_LOCK_PATH")
    if not path:
        yield
        return
    path = str(Path(path).resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(path, threading.RLock())
    with lock:
        held = getattr(_LOCAL, "gpu_paths", set())
        if path in held:
            yield
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            _LOCAL.gpu_paths = held | {path}
            try:
                yield
            finally:
                try:
                    torch = sys.modules.get("torch")
                    cuda = getattr(torch, "cuda", None)
                    if cuda is not None and getattr(cuda, "is_initialized", lambda: False)():
                        cuda.synchronize()
                finally:
                    _LOCAL.gpu_paths = held
                    fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def model_load_gate(config=None):
    """每节点最多两路重模型加载；flock 随崩溃自动释放，不留伪锁。"""
    config = config or {}
    directory = config.get("load_gate_dir") or os.environ.get("EGO_MODEL_LOAD_GATE_DIR")
    if not directory:
        yield
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    timeout = float(config.get("startup_timeout_s", 900))
    deadline = time.monotonic() + timeout
    while True:
        for index in range(2):
            stream = (directory / f"load-{index}.lock").open("a+b")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
                stream.close()
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("等待节点模型加载名额超时")
        time.sleep(0.02)


@contextmanager
def prefetched(iterator, capacity=2):
    """最多提前解码 capacity 帧；消费者退出后生产者停止，异常按原顺序传回。"""
    import queue
    if type(capacity) is not int or not 1 <= capacity <= 4:
        raise ValueError("frame_prefetch 必须为 1 到 4")
    items = queue.Queue(maxsize=capacity)
    stopped = threading.Event()
    end = object()

    def put(value):
        while not stopped.is_set():
            try:
                items.put(value, timeout=0.05)
                return
            except queue.Full:
                pass

    def produce():
        try:
            for value in iterator:
                if stopped.is_set():
                    break
                put((True, value))
        except BaseException as exc:
            put((False, exc))
        finally:
            if hasattr(iterator, "close"):
                iterator.close()
            put((True, end))

    def consume():
        while True:
            good, value = items.get()
            if value is end:
                return
            if not good:
                raise value
            yield value

    worker = threading.Thread(target=produce, daemon=True, name="frame-prefetch")
    worker.start()
    try:
        yield consume()
    finally:
        stopped.set()
        worker.join(timeout=1)
