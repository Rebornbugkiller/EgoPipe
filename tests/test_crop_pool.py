import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from ego_pipeline.backends.crop_pool import SharedCropPool, validate_crop_pool
from ego_pipeline.task_identity import semantic_config


def spec(workers=2):
    return {'crop_workers': workers, 'crop_pool': {'workers': workers, 'capacity': max(workers, 4),
            'processes_per_node': 8, 'cpu_budget': 64, 'other_cpu_reserve': 32}}


def test_two_leases_share_worker_limit_and_wait_instead_of_fallback():
    pool = SharedCropPool(1, 1)
    a, b = pool.lease(), pool.lease()
    release, entered, submitted = threading.Event(), threading.Event(), threading.Event()
    def work():
        entered.set()
        assert release.wait(3)
        return threading.get_ident()
    first = a.submit(work)
    assert entered.wait(1)
    with ThreadPoolExecutor(1) as submitter:
        def submit_second():
            value = b.submit(threading.get_ident)
            submitted.set()
            return value
        pending = submitter.submit(submit_second)
        try:
            assert not submitted.wait(.05), '满池不得创建额外 worker'
        finally:
            release.set()
        second = pending.result(2)
        assert first.result(2) == second.result(2)
    a.shutdown()
    assert b.submit(lambda: 42).result(2) == 42
    b.shutdown()
    pool.close()


def test_request_failure_does_not_poison_pool_or_other_request():
    pool = SharedCropPool(1, 2)
    a, b = pool.lease(), pool.lease()
    def fail():
        raise ValueError('crop failed')
    with pytest.raises(ValueError, match='crop failed'):
        a.submit(fail).result(2)
    a.shutdown(cancel_futures=True)
    assert b.submit(lambda: 7).result(2) == 7
    with pytest.raises(RuntimeError):
        a.submit(lambda: 1)
    with pytest.raises(RuntimeError):
        pool.close()
    b.shutdown()
    pool.close()


def test_node_budget_and_worker_count_are_checked():
    assert validate_crop_pool(spec())['workers'] == 2
    over = spec(8)
    with pytest.raises(ValueError, match='超过'):
        validate_crop_pool(over)
    mismatch = spec()
    mismatch['crop_workers'] = 1
    with pytest.raises(ValueError, match='一致'):
        validate_crop_pool(mismatch)
    assert validate_crop_pool({}) is None


def test_pool_configuration_is_execution_only():
    assert semantic_config(spec()) == semantic_config({'crop_workers': 2})
