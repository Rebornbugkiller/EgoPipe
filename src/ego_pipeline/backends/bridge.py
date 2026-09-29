"""在模型专属 Python 环境中调用实际适配器；不生成占位预测。

python -m ego_pipeline.backends.bridge --backend wilor --config /abs/wilor.json \
    --request /abs/request.json --response /abs/response.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..store import write_json
from . import get_backend
from .command import validate_outputs
from .common import SampleRejected, sample_failure_fields
from .resident import PROTOCOL_VERSION, ControlReader, process_identity, send_message
from .runtime_guards import gpu_execution_lock, model_load_gate


class BackendProfiler:
    """记录实际权重加载，不把实例构造或请求次数当成加载次数。"""

    def __init__(self, backend: Any, *, release_idle_cuda_cache: bool = False):
        self.backend = backend
        self.release_idle_cuda_cache = release_idle_cuda_cache
        self.loads = 0
        self.load_seconds = 0.0
        self._load_lock = threading.RLock()
        original = getattr(backend, "_load", None)
        if original is not None:
            def measured_load(*args, **kwargs):
                with self._load_lock:
                    before = self._loaded_state()
                    started = time.monotonic()
                    if any(value is not None for value in before):
                        result = original(*args, **kwargs)
                    else:
                        with gpu_execution_lock(getattr(backend, "config", {})):
                            with model_load_gate(getattr(backend, "config", {})):
                                result = original(*args, **kwargs)
                    if self._loaded_state() != before:
                        self.loads += 1
                        self.load_seconds += time.monotonic() - started
                    return result
            backend._load = measured_load

    def _loaded_state(self) -> tuple[int | None, ...]:
        return tuple(id(value) if value is not None else None for value in (
            getattr(self.backend, "model", None), getattr(self.backend, "detector", None),
            getattr(self.backend, "network", None)))

    def preload(self) -> dict[str, Any]:
        loader = getattr(self.backend, "_load", None)
        if loader is None:
            raise ValueError("该后端没有可验证的真实模型预加载接口")
        started = time.monotonic()
        loader()
        cuda = self._cuda()
        if cuda is not None:
            cuda.synchronize()
        result = {"model_loads_total": self.loads, "model_load_seconds_total": self.load_seconds,
                  "preload_seconds": time.monotonic() - started, "model_ready": True}
        if cuda is not None:
            result["cuda_memory_reserved_bytes"] = cuda.memory_reserved()
        return result

    @staticmethod
    def _cuda():
        torch = sys.modules.get("torch")
        if torch is None or not hasattr(torch, "cuda"):
            return None
        cuda = torch.cuda
        if not getattr(cuda, "is_initialized", lambda: False)():
            return None
        return cuda

    def run(self, request: dict[str, Any], *, concurrent: bool = False) -> tuple[dict[str, str], dict[str, Any]]:
        cuda = self._cuda()
        if cuda is not None and not concurrent:
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
        loads, seconds = self.loads, self.load_seconds
        started, cpu_started = time.monotonic(), time.process_time()
        rejected = None
        try:
            if hasattr(self.backend, "run_with_metrics"):
                raw, request_metrics = self.backend.run_with_metrics(request)
            else:
                raw = self.backend.run(request)
                request_metrics = dict(getattr(self.backend, "last_metrics", {}))
            artifacts = validate_outputs(raw, request)
        except SampleRejected as exc:
            if concurrent or not self.release_idle_cuda_cache:
                raise  # 未验证的后端/并发状态一律不承诺服务可复用。
            rejected = exc
            request_metrics = dict(getattr(self.backend, 'last_metrics', {}))
            # 异常 traceback 会持有本视频张量；先清掉已退出的栈，再做GC/CUDA同步。
            traceback.clear_frames(exc.__traceback__)
            exc.__traceback__ = None
            artifacts = {}
        cuda = self._cuda()
        if cuda is not None and not concurrent:
            cuda.synchronize()
        idle_metrics = {}
        if cuda is not None and self.release_idle_cuda_cache:
            # DROID.run 已删除当前视频的轨迹对象。只回收不再引用的张量与 allocator 缓存；
            # backend.network 仍持有权重，empty_cache 不会释放任何活跃模型张量。
            cleanup_started = time.monotonic()
            before_reserved = cuda.memory_reserved()
            gc.collect()
            cuda.empty_cache()
            after_reserved = cuda.memory_reserved()
            idle_metrics = {
                "idle_cuda_cache_cleanup_applied": True,
                "idle_cuda_cache_cleanup_seconds": time.monotonic() - cleanup_started,
                "cuda_memory_reserved_before_idle_cleanup_bytes": before_reserved,
                "idle_cuda_cache_released_bytes": max(0, before_reserved - after_reserved),
            }
        metrics = {
            **request_metrics,
            **idle_metrics,
            "model_loads": self.loads - loads,
            "model_loads_total": self.loads,
            "model_load_seconds": self.load_seconds - seconds,
            "model_load_seconds_total": self.load_seconds,
            "backend_wall_seconds": time.monotonic() - started,
            "backend_cpu_seconds": time.process_time() - cpu_started,
            "process_metrics_shared": concurrent,
        }
        if cuda is not None:
            metrics.update({"cuda_memory_reserved_bytes": cuda.memory_reserved(),
                            "cuda_peak_reserved_bytes": cuda.max_memory_reserved(),
                            "cuda_peak_allocated_bytes": cuda.max_memory_allocated()})
        if rejected is not None:
            # 任何同步/释放失败会在到达这里前抛普通异常，客户端仍销毁服务。
            metrics['request_cleanup_completed'] = True
            rejected.metrics = metrics
            rejected.service_reusable = True
            raise rejected
        return artifacts, metrics


def _watch_owner(owner: dict[str, Any] | None, stop: threading.Event) -> None:
    """Actor 死亡后结束本服务的会话进程组；从不按程序名称查杀。"""
    if not owner:
        return
    while not stop.wait(0.5):
        if process_identity(int(owner["pid"])) != owner:
            # bridge 必须由 start_new_session 创建，不能杀父进程所在组。
            if os.name == "posix" and os.getpgrp() == os.getpid():
                os.killpg(os.getpid(), signal.SIGKILL)
            return


def serve(backend: Any, fd: int) -> None:
    channel = socket.socket(fileno=fd)
    service_id = os.environ.get("EGO_SERVICE_ID")
    if not service_id:
        raise ValueError("常驻服务必须由拥有者提供唯一 EGO_SERVICE_ID")
    owner = json.loads(os.environ.get("EGO_SERVICE_OWNER", "null"))
    if owner is None or process_identity(os.getppid()) != owner:
        raise ValueError("常驻服务父进程身份不匹配")
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_owner, args=(owner, stop), daemon=True)
    watcher.start()
    reader = ControlReader(channel)
    # DROID 每视频状态在 run 返回时已销毁；常驻网络不随 allocator 缓存释放。
    profiler = BackendProfiler(backend, release_idle_cuda_cache=(
        type(backend).__module__ == "ego_pipeline.backends.droid"
    ))
    configured = int(os.environ.get("EGO_MAX_CONCURRENT_REQUESTS", "1"))
    if configured not in (1, 2):
        raise ValueError("常驻请求并发必须是 1 或 2")
    concurrent = configured == 2 and hasattr(backend, "run_with_metrics")
    workers = 2 if concurrent else 1
    send_lock = threading.Lock()
    pending_ids: set[str] = set()
    pending_lock = threading.Lock()
    capacity = threading.BoundedSemaphore(workers)

    def respond(result):
        with send_lock:
            send_message(channel, result)

    def execute(message):
        request_id = message["request_id"]
        operation = message["op"]
        try:
            if operation == "preload":
                metrics = profiler.preload()
                result = {"version": PROTOCOL_VERSION, "op": "model_ready", "request_id": request_id,
                          "status": "succeeded", "metrics": metrics}
            else:
                request_path, response_path = Path(message["request"]), Path(message["response"])
                if not request_path.is_absolute() or not response_path.is_absolute():
                    raise ValueError("常驻请求和响应路径必须为绝对路径")
                request = json.loads(request_path.read_text(encoding="utf-8"))
                output = Path(request["output_dir"]).resolve()
                if request_path.resolve().parent != output or response_path.resolve().parent != output:
                    raise ValueError("常驻请求和响应文件必须位于本次 attempt 输出目录")
                artifacts, metrics = profiler.run(request, concurrent=concurrent)
                write_json(response_path, {"request_id": request_id, "service_id": service_id,
                                           "artifacts": artifacts, "metrics": metrics})
                result = {"version": PROTOCOL_VERSION, "op": "result", "request_id": request_id,
                          "status": "succeeded", "metrics": metrics}
        except Exception as exc:
            traceback.print_exc()
            result = {"version": PROTOCOL_VERSION,
                      "op": "model_ready" if operation == "preload" else "result", "request_id": request_id,
                      "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                      **sample_failure_fields(exc)}
        try:
            respond(result)
        finally:
            with pending_lock:
                pending_ids.discard(request_id)
            capacity.release()

    respond({"version": PROTOCOL_VERSION, "op": "process_ready", "service_id": service_id,
             "identity": process_identity(os.getpid()), "max_concurrent_requests": workers})
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="resident-request")
    try:
        while True:
            try:
                message = reader.receive()
            except EOFError:
                break
            if message.get("op") == "shutdown":
                break
            request_id = message.get("request_id")
            if message.get("op") not in {"run", "preload"} or not isinstance(request_id, str) or not request_id:
                raise ValueError("常驻请求缺少有效 op/request_id")
            with pending_lock:
                if request_id in pending_ids:
                    raise ValueError("拒绝重复的常驻 request_id")
                pending_ids.add(request_id)
            if not capacity.acquire(blocking=False):
                raise ValueError("常驻请求超过有界并发上限")
            executor.submit(execute, message)
    finally:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)
        channel.close()
        if hasattr(backend, "close"):
            backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="独立环境模型桥接")
    parser.add_argument("--backend", required=True, choices=["geocalib", "wilor", "droid", "orb_slam3"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--request")
    parser.add_argument("--response")
    parser.add_argument("--serve-fd", type=int)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    backend = get_backend(args.backend, config)
    if args.serve_fd is not None:
        if args.request or args.response:
            parser.error("--serve-fd 不得与 --request/--response 同时使用")
        serve(backend, args.serve_fd)
    else:
        if not args.request or not args.response:
            parser.error("单次模式需要 --request 和 --response")
        request = json.loads(Path(args.request).read_text(encoding="utf-8"))
        result, metrics = BackendProfiler(backend).run(request)
        write_json(Path(args.response), result)
        write_json(Path(request["output_dir"]) / "backend-metrics.json", metrics)


if __name__ == "__main__":
    main()
