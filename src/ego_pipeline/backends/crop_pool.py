"""进程内共享、有界的裁剪池；请求关闭只回收自己的 future。"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures


class SharedCropPool:
    def __init__(self, workers, capacity):
        if type(workers) is not int or type(capacity) is not int or not 1 <= workers <= capacity:
            raise ValueError('裁剪池要求 1 <= workers <= capacity')
        self.workers, self.capacity = workers, capacity
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='wilor-shared-crop')
        self.room = threading.BoundedSemaphore(capacity)
        self.lock = threading.Lock()
        self.leases = 0
        self.closed = False

    def lease(self):
        with self.lock:
            if self.closed:
                raise RuntimeError('裁剪池已关闭')
            self.leases += 1
        return CropLease(self)

    def close(self):
        with self.lock:
            if self.leases:
                raise RuntimeError('不能关闭仍有请求的裁剪池')
            self.closed = True
        self.executor.shutdown(wait=True, cancel_futures=True)


class CropLease:
    def __init__(self, pool):
        self.pool = pool
        self.lock = threading.Lock()
        self.futures = set()
        self.closed = False

    def submit(self, function, *args, **kwargs):
        # 满时等待；不能另开私有池绕过节点预算。
        while not self.pool.room.acquire(timeout=.05):
            with self.lock:
                if self.closed:
                    raise RuntimeError('裁剪请求已关闭')
        try:
            with self.lock:
                if self.closed:
                    raise RuntimeError('裁剪请求已关闭')
                future = self.pool.executor.submit(function, *args, **kwargs)
                self.futures.add(future)
        except BaseException:
            self.pool.room.release()
            raise

        def finished(future):
            self.pool.room.release()
            with self.lock:
                self.futures.discard(future)

        future.add_done_callback(finished)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        # 必须等自己的在途任务退出，才能释放 lease；不能影响其他请求。
        if not wait:
            raise ValueError('共享裁剪请求关闭必须 wait=True')
        with self.lock:
            if self.closed:
                return
            self.closed = True
            pending = list(self.futures)
        if cancel_futures:
            for future in pending:
                future.cancel()
        wait_futures(pending)
        with self.pool.lock:
            self.pool.leases -= 1


_registry_lock = threading.Lock()
_registry = None


def validate_crop_pool(config):
    spec = config.get('crop_pool')
    if spec is None:
        return None
    required = {'workers', 'capacity', 'processes_per_node', 'cpu_budget', 'other_cpu_reserve'}
    if not isinstance(spec, dict) or set(spec) != required:
        raise ValueError('crop_pool 必须明确 workers/capacity/processes_per_node/cpu_budget/other_cpu_reserve')
    if any(type(v) is not int for v in spec.values()):
        raise ValueError('crop_pool 字段必须是整数')
    if not (1 <= spec['workers'] <= 16 and spec['capacity'] >= spec['workers']
            and spec['processes_per_node'] >= 1 and spec['cpu_budget'] >= 1 and spec['other_cpu_reserve'] >= 0):
        raise ValueError('crop_pool 线程数、容量或 CPU 预算无效')
    if spec['workers'] != config.get('crop_workers'):
        raise ValueError('crop_pool.workers 必须与 crop_workers 一致')
    if spec['workers'] * spec['processes_per_node'] + spec['other_cpu_reserve'] > spec['cpu_budget']:
        raise ValueError('各进程裁剪线程之和加其他 CPU 预留超过节点预算')
    return dict(spec)


def acquire_crop_pool(config):
    spec = validate_crop_pool(config)
    if spec is None:
        raise ValueError('未配置共享裁剪池')
    global _registry
    with _registry_lock:
        signature = (spec['workers'], spec['capacity'])
        if _registry is not None and (_registry.workers, _registry.capacity) != signature:
            _registry.close()  # 活跃请求存在时拒绝变更，不能同时建立两个预算池。
            _registry = None
        if _registry is None:
            _registry = SharedCropPool(*signature)
        return _registry.lease()
