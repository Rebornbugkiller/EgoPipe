import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from ego_pipeline.backends.runtime_guards import gpu_execution_lock, model_load_gate, prefetched


def test_load_gate_allows_exactly_two_threads_and_releases_after_failure(tmp_path):
    active = maximum = 0
    lock = threading.Lock()
    def load(index):
        nonlocal active, maximum
        with model_load_gate({"load_gate_dir": str(tmp_path)}):
            with lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.025)
            with lock:
                active -= 1
            if index == 0:
                raise ValueError("failed load")
    with ThreadPoolExecutor(6) as workers:
        futures = [workers.submit(load, i) for i in range(6)]
        with pytest.raises(ValueError):
            futures[0].result()
        for future in futures[1:]:
            future.result()
    assert maximum == 2 and active == 0


def test_gpu_lock_is_serial_and_reentrant(tmp_path):
    active = maximum = 0
    config = {"gpu_lock_path": str(tmp_path / "gpu.lock")}
    def execute(_):
        nonlocal active, maximum
        with gpu_execution_lock(config), gpu_execution_lock(config):
            active += 1
            maximum = max(maximum, active)
            time.sleep(.01)
            active -= 1
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(execute, range(6)))
    assert maximum == 1


def test_prefetch_retains_order_and_propagates_decode_failure():
    def frames():
        yield 3
        yield 5
        raise ValueError("bad frame")
    with prefetched(frames(), 2) as stream:
        assert next(stream) == 3 and next(stream) == 5
        with pytest.raises(ValueError, match="bad frame"):
            next(stream)


def test_prefetch_early_close_stops_producer():
    closed = threading.Event()
    def frames():
        try:
            yield from range(100000)
        finally:
            closed.set()
    with prefetched(frames(), 2) as stream:
        assert next(stream) == 0
    assert closed.wait(.2)
