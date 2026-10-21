from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_crop_inplace import gaussian

from ego_pipeline.backends import crop_identity, wilor
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.crop_memory import CropMemoryAuditError
from ego_pipeline.backends.crop_workspace import CropWorkspace


def dataset_for(pool, sigma):
    class Dataset:
        def __getitem__(self, value):
            image = np.random.default_rng(value).integers(0, 256, (17 + value % 2, 21, 3), dtype=np.uint8)
            result = crop_identity.identity_gaussian(
                image, sigma=sigma, channel_axis=2, preserve_range=True, gaussian=gaussian,
                statistics=pool.statistics, inplace=True, workspace=pool,
            )
            return result.copy()
    return pool.wrap(Dataset)()


@pytest.mark.parametrize('sigma', [0.0, 0.124999, 0.125, 0.375, 1.5])
def test_parallel_reuse_keeps_saved_results_and_filter_bytes(sigma):
    pool = CropWorkspace(crop_identity.IdentityStatistics())
    dataset = dataset_for(pool, sigma)
    with ThreadPoolExecutor(4) as workers:
        results = list(workers.map(dataset.__getitem__, range(40)))
    for index, actual in enumerate(results):
        image = np.random.default_rng(index).integers(0, 256, (17 + index % 2, 21, 3), dtype=np.uint8)
        expected = gaussian(image, sigma=sigma, channel_axis=2, preserve_range=True)
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()


def test_oversize_falls_back_and_releases_cached_buffer():
    pool = CropWorkspace(crop_identity.IdentityStatistics(), max_bytes=100)
    out = dataset_for(pool, 0.2)[1]
    assert out.shape == (18, 21, 3)
    assert pool.local.buffer is None
    assert pool.statistics.snapshot()['workspace_fallback_calls'] == 1


def test_reuse_does_not_alias_input_or_previous_output():
    pool = CropWorkspace(crop_identity.IdentityStatistics())
    dataset = dataset_for(pool, 0.2)
    first, second = dataset[2], dataset[4]
    assert first.tobytes() == gaussian(np.random.default_rng(2).integers(0, 256, (17, 21, 3), dtype=np.uint8), sigma=0.2, channel_axis=2, preserve_range=True).tobytes()
    assert not np.shares_memory(first, second)
    assert pool.statistics.snapshot()['workspace_reuses'] == 1


def test_alias_and_double_use_rejected_and_exception_releases_lease():
    pool = CropWorkspace(crop_identity.IdentityStatistics())
    class Invalid:
        def __getitem__(self, index):
            out = pool.cast(np.ones((2, 3, 3), np.uint8))
            if index:
                pool.cast(np.ones((2, 3, 3), np.uint8))
            return {'alias': out}
    dataset = pool.wrap(Invalid)()
    for index in [0, 1]:
        with pytest.raises(CropMemoryAuditError):
            dataset[index]
        assert not pool.local.active
    with pytest.raises(CropMemoryAuditError):
        pool.cast(np.ones((2, 3, 3), np.uint8))


@pytest.mark.parametrize('config', [
    {'crop_workspace_candidate': 1}, {'crop_workspace_candidate': None},
    {'crop_workspace_candidate': True},
    {'crop_workspace_candidate': True, 'crop_identity_candidate': True,
     'crop_inplace_candidate': True, 'cooperative_feed': True},
])
def test_bad_configuration_fails_before_model(config, monkeypatch):
    backend = wilor.WiLoRBackend(config)
    monkeypatch.setattr(backend, '_run', lambda *args: pytest.fail('不应运行模型'))
    with pytest.raises(BackendError, match='crop_workspace_candidate'):
        backend.run_with_metrics({})


def test_factory_and_metrics_are_wired_without_changing_default(tmp_path, monkeypatch):
    from test_wilor_prefetch import fake_backend, request
    calls = []
    def factory(dataset, sources, **kwargs):
        calls.append(kwargs)
        stats = crop_identity.IdentityStatistics()
        stats.record(workspace_reuses=7, workspace_allocations=4)
        return dataset, {'workspace_reuse': True}, stats
    monkeypatch.setattr(crop_identity, 'identity_dataset_candidate', factory)
    backend, _ = fake_backend(monkeypatch, {'crop_identity_candidate': True,
        'crop_inplace_candidate': True, 'crop_workspace_candidate': True})
    _, metrics = backend.run_with_metrics(request(tmp_path))
    assert calls == [{'inplace': True, 'workspace': True}]
    assert metrics['crop_workspace_candidate'] is True
    assert metrics['crop_workspace_reuses'] == 7
    assert metrics['crop_workspace_allocations'] == 4


def test_workspace_flag_does_not_change_semantic_identity():
    from ego_pipeline.task_identity import semantic_config
    assert semantic_config({'crop_workspace_candidate': True, 'threshold': 0.3}) == semantic_config({'threshold': 0.3})
