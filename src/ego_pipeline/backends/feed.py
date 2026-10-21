"""WiLoR 的有界 CPU 供料和单 GPU 消费者；不改变模型或请求批次。"""

from __future__ import annotations

import math
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

from .common import BackendError
from .crop_pool import acquire_crop_pool, validate_crop_pool


class FeedCancelled(BackendError):
    pass


class ByteLease:
    def __init__(self, budget, size):
        self.budget, self.size = budget, size
        self.after_release = None
        self._lock = threading.Lock()

    def release(self):
        with self._lock:
            if self.size:
                with self.budget.condition:
                    self.budget.used -= self.size
                    self.budget.condition.notify_all()
                self.size = 0
                if self.after_release is not None:
                    self.after_release()


class ByteBudget:
    """所有准备队列共享字节背压；单项超限直接失败，不永久卡住。"""

    def __init__(self, limit: int, timeout_s: float = 30):
        if type(limit) is not int or limit < 1:
            raise BackendError("feed 字节上限必须是正整数")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise BackendError("feed 背压超时必须是有限正数")
        self.limit, self.timeout_s = limit, timeout_s
        self.used = self.peak = 0
        self.condition = threading.Condition()

    def acquire(self, size: int, cancel: threading.Event) -> ByteLease:
        if type(size) is not int or size < 0:
            raise BackendError("供料字节数必须是非负整数")
        if size > self.limit:
            raise BackendError(f"单项供料需要 {size} 字节，超过队列上限 {self.limit}")
        deadline = time.monotonic() + self.timeout_s
        with self.condition:
            while self.used + size > self.limit:
                if cancel.is_set():
                    raise FeedCancelled("供料已取消")
                if time.monotonic() >= deadline:
                    raise BackendError("供料字节背压超时；请增大预算或减少预取，不能无限等待")
                self.condition.wait(0.05)
            if cancel.is_set():
                raise FeedCancelled("供料已取消")
            self.used += size
            self.peak = max(self.peak, self.used)
        return ByteLease(self, size)


def byte_size(value: Any) -> int:
    if isinstance(value, dict):
        return sum(byte_size(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(byte_size(item) for item in value)
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel() * value.element_size())
    return int(getattr(value, "nbytes", 0))


@dataclass
class FeedContext:
    identity: int
    cancel: threading.Event = field(default_factory=threading.Event)
    futures: set = field(default_factory=set)
    future_lock: Any = field(default_factory=threading.Lock)
    metrics: dict = field(default_factory=lambda: {
        "gpu_queue_wait_s": 0.0, "gpu_execution_lock_wait_s": 0.0,
        "gpu_calls": 0, "h2d_enqueue_s": 0.0, "h2d_cuda_ms": 0.0,
        "model_cuda_ms": 0.0, "collate_wall_s": 0.0, "pinned_prepare_wall_s": 0.0,
    })

    def track(self, future):
        with self.future_lock:
            self.futures.add(future)
        def completed(done):
            with self.future_lock:
                self.futures.discard(done)
        future.add_done_callback(completed)
        return future

    def pending_futures(self):
        with self.future_lock:
            return list(self.futures)


class FeedRuntime:
    """每实例最多两个请求，所有 CUDA 调用在同一消费者线程执行。"""

    def __init__(self, config, gpu_guard: Callable | None = None):
        contexts = config.get("max_concurrent_requests", 2)
        ready = config.get("feed_ready_batches", 2)
        crop_batches = config.get("feed_crop_batches", 1)
        if type(contexts) is not int or not 1 <= contexts <= 2:
            raise BackendError("WiLoR max_concurrent_requests 必须是 1 或 2")
        if type(ready) is not int or not 1 <= ready <= 4:
            raise BackendError("feed_ready_batches 必须是 1–4")
        if type(crop_batches) is not int or crop_batches not in (1, 2):
            raise BackendError("feed_crop_batches 必须是 1 或 2")
        crop_workers = config.get("crop_workers", 4)
        try:
            shared_pool = validate_crop_pool(config)
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        if shared_pool is None and crop_workers != 4:
            raise BackendError("cooperative_feed 非 4 线程时必须声明 crop_pool 节点预算")
        self.max_contexts, self.ready_batches = contexts, ready
        self.crop_batches = crop_batches
        self.budget = ByteBudget(config.get("feed_queue_bytes", 1 << 30),
                                 float(config.get("feed_budget_timeout_s", 30)))
        self.gpu_guard = gpu_guard or nullcontext
        self.crop_pool = (acquire_crop_pool(config) if shared_pool is not None else
                          ThreadPoolExecutor(max_workers=4, thread_name_prefix="wilor-shared-crop"))
        self.post_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wilor-cpu-geometry")
        self.queue = queue.Queue(maxsize=contexts)
        self.admission = threading.BoundedSemaphore(contexts)
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.active: dict[int, FeedContext] = {}
        self.sequence = 0
        self.peak_contexts = self.peak_ready_calls = 0
        self.active_no_ready_s = self.busy_s = 0.0
        self.thread = threading.Thread(target=self._consume, name="wilor-gpu-consumer", daemon=True)
        self.thread.start()

    @contextmanager
    def context(self):
        while not self.admission.acquire(timeout=0.05):
            if self.stopping.is_set():
                raise FeedCancelled("供料运行时已关闭")
        if self.stopping.is_set():
            self.admission.release()
            raise FeedCancelled("供料运行时已关闭")
        with self.lock:
            self.sequence += 1
            context = FeedContext(self.sequence)
            self.active[context.identity] = context
            self.peak_contexts = max(self.peak_contexts, len(self.active))
        try:
            yield context
        finally:
            context.cancel.set()
            for future in context.pending_futures():
                future.cancel()
            # 已开始的 CPU 作业必须完成；不能让失败请求留下仍写入其数组的线程。
            for future in context.pending_futures():
                if not future.cancelled():
                    try:
                        future.result()
                    except BaseException:
                        pass
            with self.lock:
                self.active.pop(context.identity, None)
            self.admission.release()

    def call(self, context: FeedContext, stage: str, function: Callable):
        future = Future()
        enqueued = time.perf_counter()
        while not context.cancel.is_set() and not self.stopping.is_set():
            try:
                self.queue.put((context, stage, function, future, enqueued), timeout=0.05)
                self.peak_ready_calls = max(self.peak_ready_calls, self.queue.qsize())
                break
            except queue.Full:
                pass
        else:
            raise FeedCancelled("GPU 就绪请求已取消")
        return future.result()

    def _consume(self):
        while not self.stopping.is_set() or not self.queue.empty():
            idle = time.perf_counter()
            with self.lock:
                active = bool(self.active)
            try:
                context, stage, function, future, enqueued = self.queue.get(timeout=0.05)
            except queue.Empty:
                if active:
                    self.active_no_ready_s += time.perf_counter() - idle
                continue
            if active:
                self.active_no_ready_s += time.perf_counter() - idle
            if context.cancel.is_set() or self.stopping.is_set():
                future.set_exception(FeedCancelled("GPU 就绪请求已取消"))
                continue
            context.metrics["gpu_queue_wait_s"] += time.perf_counter() - enqueued
            started = time.perf_counter()
            try:
                waiting = time.perf_counter()
                with self.gpu_guard():
                    context.metrics["gpu_execution_lock_wait_s"] += time.perf_counter() - waiting
                    result = function()
                context.metrics["gpu_calls"] += 1
                error = None
            except BaseException as exc:
                error = exc
            elapsed = time.perf_counter() - started
            self.busy_s += elapsed
            key = f"{stage}_gpu_call_wall_s"
            context.metrics[key] = context.metrics.get(key, 0.0) + elapsed
            # 返回前写完计时；run_with_metrics 不能拿到未完成的最后一次 GPU 指标。
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

    def snapshot(self):
        return {"feed_peak_contexts": self.peak_contexts, "feed_peak_ready_calls": self.peak_ready_calls,
                "feed_peak_queue_bytes": self.budget.peak, "feed_queue_bytes_in_use": self.budget.used,
                "feed_queue_bytes_limit": self.budget.limit, "feed_crop_batches": self.crop_batches,
                "feed_active_no_ready_s": self.active_no_ready_s, "feed_consumer_call_wall_s": self.busy_s,
                "feed_metrics_scope": "runtime 累计；active_no_ready 包含 CPU 准备/后处理，并非 CUDA 空闲率"}

    def close(self):
        self.stopping.set()
        with self.lock:
            for context in self.active.values():
                context.cancel.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise BackendError("GPU 消费者 10 秒未退出，需要所属进程监督器清理")
        self.crop_pool.shutdown(wait=True, cancel_futures=True)
        self.post_pool.shutdown(wait=True, cancel_futures=True)


class BytePrefetch:
    """帧队列同时按项数和实际 RGB 字节背压，取消时释放尚未消费的帧。"""

    def __init__(self, factory, capacity, budget, cancel, reserve_bytes):
        self.factory, self.budget, self.cancel = factory, budget, cancel
        self.reserve_bytes = reserve_bytes
        self.queue = queue.Queue(maxsize=capacity)
        # 连正在使用的帧一起计数，不能额外藏一个已经解码但进不了 queue 的大帧。
        self.frame_slots = threading.BoundedSemaphore(capacity + 1)
        self.thread = threading.Thread(target=self._produce, name="wilor-feed-decode", daemon=True)
        self.wait_s = 0.0
        self.peak_queued = 0

    def _put(self, kind, value):
        while not self.cancel.is_set():
            try:
                self.queue.put((kind, value), timeout=0.05)
                self.peak_queued = max(self.peak_queued, self.queue.qsize())
                return True
            except queue.Full:
                pass
        return False

    def _produce(self):
        iterator = iter(self.factory())
        try:
            while not self.cancel.is_set():
                while not self.frame_slots.acquire(timeout=0.05):
                    if self.cancel.is_set():
                        return
                try:
                    lease = self.budget.acquire(self.reserve_bytes, self.cancel)
                except BaseException:
                    self.frame_slots.release()
                    raise
                lease.after_release = self.frame_slots.release
                try:
                    index, frame = next(iterator)
                except StopIteration:
                    lease.release()
                    self._put("end", None)
                    return
                except BaseException:
                    lease.release()
                    raise
                if byte_size(frame) > self.reserve_bytes:
                    lease.release()
                    raise BackendError("解码帧超过按标定尺寸预留的字节预算")
                if not self._put("item", (index, frame, lease)):
                    lease.release()
        except BaseException as exc:
            self._put("error", exc)
        finally:
            if hasattr(iterator, "close"):
                iterator.close()

    def __enter__(self):
        self.thread.start()
        return self

    def __iter__(self):
        return self

    def __next__(self):
        waiting = time.perf_counter()
        while not self.cancel.is_set():
            try:
                kind, value = self.queue.get(timeout=0.05)
                break
            except queue.Empty:
                pass
        else:
            raise FeedCancelled("解码供料已取消")
        self.wait_s += time.perf_counter() - waiting
        if kind == "error":
            raise value
        if kind == "end":
            raise StopIteration
        return value

    def __exit__(self, *_):
        self.cancel.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise BackendError("供料解码 10 秒未退出，需要所属进程监督器清理")
        while True:
            try:
                kind, value = self.queue.get_nowait()
                if kind == "item":
                    value[2].release()
            except queue.Empty:
                break


class PinnedBatchPool:
    """复用锁页输入；只迁移 forward 消费的 tensor，元数据留在 CPU。"""

    def __init__(self, torch, device, batch_size, slots, pinned_limit, budget, input_keys=("img",)):
        if type(pinned_limit) is not int or not 0 < pinned_limit <= 256 << 20:
            raise BackendError("feed_pinned_bytes 必须在 1–256MiB 内")
        self.torch, self.device, self.batch_size = torch, device, batch_size
        if type(slots) is not int or not 1 <= slots <= 4:
            raise BackendError("锁页输入槽数必须在 1–4 内")
        self.slots_count, self.pinned_limit, self.budget = slots, pinned_limit, budget
        self.input_keys = tuple(input_keys)
        self.condition = threading.Condition()
        self.slots: list[dict] = []
        self.signature = None
        self.lease = None
        self.transfer_stream = None
        self.cuda = str(device).startswith("cuda") and hasattr(torch, "cuda")
        self.peak_pinned_bytes = 0

    def prepare_items(self, items, cancel):
        """官方 img 已是定形 float32 numpy；直接填锁页槽，避免整批 collate 再复制。"""
        if not self.cuda or not hasattr(self.torch, "from_numpy"):
            batch = self.torch.utils.data.default_collate(items)
            return self.prepare(batch, cancel), batch
        first = items[0]
        tensors = {}
        for key in self.input_keys:
            if key not in first:
                continue
            value = first[key]
            if not self.torch.is_tensor(value):
                value = self.torch.from_numpy(value)
            tensors[key] = value
        if not tensors:
            batch = self.torch.utils.data.default_collate(items)
            return self.prepare(batch, cancel), batch
        # shape/dtype only；expand 不分配一个 batch 的临时输入。
        sample = {key: value.unsqueeze(0).expand(len(items), *value.shape) for key, value in tensors.items()}
        slot, result = self.prepare(sample, cancel, copy_values=False)
        try:
            for key in tensors:
                for index, item in enumerate(items):
                    value = item[key]
                    if not self.torch.is_tensor(value):
                        value = self.torch.from_numpy(value)
                    result[key][index].copy_(value)
            metadata = self.torch.utils.data.default_collate([
                {key: value for key, value in item.items() if key not in tensors} for item in items])
            result.update(metadata)
            return (slot, result), metadata
        except BaseException:
            self.release(slot)
            raise

    def prepare(self, batch, cancel, copy_values=True):
        keys = [key for key in self.input_keys if key in batch and
                getattr(self.torch, "is_tensor", lambda _: False)(batch[key])]
        if not self.cuda or not keys:
            return None, dict(batch)
        signature = tuple((key, tuple(batch[key].shape[1:]), batch[key].dtype) for key in keys)
        with self.condition:
            if self.signature is None:
                size = sum(self.batch_size * batch[key][0].numel() * batch[key].element_size()
                           for key in keys) * self.slots_count
                if size > self.pinned_limit:
                    raise BackendError("预分配 WiLoR 输入超过锁页缓冲上限")
                lease = self.budget.acquire(size, cancel)
                try:
                    slots = [{"busy": False, "buffers": {key: self.torch.empty(
                        (self.batch_size, *batch[key].shape[1:]), dtype=batch[key].dtype,
                        device="cpu", pin_memory=True) for key in keys}} for _ in range(self.slots_count)]
                except BaseException:
                    lease.release()
                    raise
                self.signature, self.slots, self.lease = signature, slots, lease
                self.peak_pinned_bytes = size
            elif self.signature != signature:
                raise BackendError("同一 WiLoR 常驻实例输入形状或 dtype 改变；必须独立重启验证")
            while True:
                if cancel.is_set():
                    raise FeedCancelled("锁页供料已取消")
                slot = next((slot for slot in self.slots if not slot["busy"]), None)
                if slot is not None:
                    slot["busy"] = True
                    break
                self.condition.wait(0.05)
        result = dict(batch)
        try:
            for key in keys:
                value = batch[key]
                result[key] = slot["buffers"][key][:len(value)]
                if copy_values:
                    result[key].copy_(value)
        except BaseException:
            self.release(slot)
            raise
        return slot, result

    def transfer(self, prepared, metrics):
        slot, batch = prepared
        if slot is None:
            return batch, None
        torch = self.torch
        if self.transfer_stream is None:
            self.transfer_stream = torch.cuda.Stream(device=self.device)
        begin, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before = time.perf_counter()
        try:
            with torch.cuda.stream(self.transfer_stream):
                begin.record(self.transfer_stream)
                result = dict(batch)
                for key in slot["buffers"]:
                    result[key] = batch[key].to(self.device, non_blocking=True)
                done.record(self.transfer_stream)
        except BaseException:
            # 部分 to 已排入 DMA 时也必须等完，不能在异常路径提前覆写锁页源。
            self.transfer_stream.synchronize()
            raise
        torch.cuda.current_stream(self.device).wait_event(done)
        metrics["h2d_enqueue_s"] += time.perf_counter() - before
        return result, (begin, done)

    def release(self, slot, events=None, metrics=None):
        if slot is None:
            return
        # 必须先等 DMA 完成，才能让下一批覆盖同一块锁页内存。
        if events is not None:
            events[1].synchronize()
            if metrics is not None:
                metrics["h2d_cuda_ms"] += events[0].elapsed_time(events[1])
        with self.condition:
            slot["busy"] = False
            self.condition.notify()

    def close(self):
        with self.condition:
            if any(slot["busy"] for slot in self.slots):
                raise BackendError("不能清理仍在 DMA 使用的锁页缓冲")
            self.slots.clear()
            if self.lease:
                self.lease.release()
                self.lease = None
