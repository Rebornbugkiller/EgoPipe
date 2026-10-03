import copy

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ego_pipeline.backends import crop_identity, wilor
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.crop_memory import CropMemoryAuditError


def gaussian(image, *, sigma, channel_axis, preserve_range, out=None):
    assert channel_axis == 2 and preserve_range is True
    working = image.astype(np.float64, copy=False)
    return gaussian_filter(working, (sigma, sigma, 0), output=out, mode="nearest", truncate=4.0)


@pytest.mark.parametrize("sigma", [0.0, 0.124999, 0.125, 0.374999, 0.375, 0.625, 1.5, 3.0])
@pytest.mark.parametrize("pattern", ["zero", "white", "random", "corners"])
def test_inplace_gaussian_is_byte_exact_and_does_not_modify_input(sigma, pattern):
    image = np.zeros((19, 27, 3), dtype=np.uint8)
    if pattern == "white":
        image[:] = 255
    elif pattern == "random":
        image = np.random.default_rng(123).integers(0, 256, image.shape, dtype=np.uint8)
    elif pattern == "corners":
        image[0, 0], image[-1, -1] = 255, 128
    original = image.copy()
    stats = crop_identity.IdentityStatistics()
    expected = gaussian(image, sigma=sigma, channel_axis=2, preserve_range=True)
    actual = crop_identity.identity_gaussian(
        image, sigma=sigma, channel_axis=2, preserve_range=True, gaussian=gaussian,
        statistics=stats, inplace=True,
    )
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    assert image.tobytes() == original.tobytes()
    assert not np.shares_memory(actual, image)
    measured = stats.snapshot()
    positive = int(4 * sigma + 0.5) > 0
    assert measured["inplace_calls"] == int(positive)
    assert measured["identity_calls"] == int(not positive)
    assert measured["fallback_calls"] == 0
    assert measured["gaussian_seconds"] == (measured["positive_conversion_seconds"]
                                             + measured["positive_filter_seconds"])


def test_inplace_unsupported_input_keeps_original_gaussian_call():
    image = np.ones((5, 8, 3), np.uint8)[:, ::-1]
    seen = []

    def original(value, **kwargs):
        assert value is image and "out" not in kwargs
        seen.append(1)
        return value.astype(np.float64)

    stats = crop_identity.IdentityStatistics()
    crop_identity.identity_gaussian(image, sigma=0.2, channel_axis=2, preserve_range=True,
                                     gaussian=original, statistics=stats, inplace=True)
    assert seen == [1]
    assert stats.snapshot()["fallback_calls"] == 1
    assert stats.snapshot()["inplace_calls"] == 0


def test_inplace_rejects_original_filter_not_honoring_output_buffer():
    def invalid(image, **kwargs):
        return image.copy()

    with pytest.raises(CropMemoryAuditError, match="out"):
        crop_identity.identity_gaussian(np.ones((5, 8, 3), np.uint8), sigma=0.2,
                                         channel_axis=2, preserve_range=True, gaussian=invalid,
                                         statistics=crop_identity.IdentityStatistics(), inplace=True)


@pytest.mark.parametrize("field", list(crop_identity.AUDITED_INPLACE_RUNTIME))
def test_inplace_runtime_lock_rejects_each_changed_dependency(monkeypatch, field):
    changed = copy.deepcopy(crop_identity.AUDITED_INPLACE_RUNTIME)
    changed[field] = "unknown"
    monkeypatch.setattr(crop_identity, "inplace_runtime_sources", lambda gaussian: changed)
    with pytest.raises(CropMemoryAuditError, match="审核"):
        crop_identity.audit_inplace_runtime(gaussian)


def test_dataset_clone_keeps_every_field_byte_exact(monkeypatch):
    import test_crop_identity as fixture

    monkeypatch.setattr(fixture, "gaussian", gaussian)
    monkeypatch.setattr(crop_identity, "readonly_dataset_candidate",
                        lambda cls: (cls, {"dataset_sha256": "locked", "utils_sha256": "locked"}))
    monkeypatch.setattr(crop_identity, "function_ast_sha256",
                        lambda fn: crop_identity.OFFICIAL_GETITEM_AST_SHA256)
    monkeypatch.setattr(crop_identity, "audit_filters", lambda *args: {"locked": True})
    monkeypatch.setattr(crop_identity, "audit_inplace_runtime", lambda fn: {"runtime": "locked"})
    candidate, audit, stats = crop_identity.identity_dataset_candidate(fixture.Dataset, {}, inplace=True)
    image = np.random.default_rng(4).integers(0, 256, (17, 21, 3), dtype=np.uint8)
    original = image.copy()
    for factor in (1.05, 1.2, 1.25, 1.8, 4.0):
        before, after = fixture.Dataset(image, factor)[0], candidate(image, factor)[0]
        assert before.keys() == after.keys()
        for field in before:
            left, right = np.asarray(before[field]), np.asarray(after[field])
            assert (left.dtype, left.shape, left.tobytes()) == (right.dtype, right.shape, right.tobytes())
    assert image.tobytes() == original.tobytes()
    assert audit["default_enabled"] is False
    assert audit["candidate"] == "certified-gaussian-inplace-v1"
    assert stats.snapshot()["inplace_calls"] == 3


@pytest.mark.parametrize("config", [
    {"crop_inplace_candidate": "true"},
    {"crop_inplace_candidate": 1},
    {"crop_inplace_candidate": True},
    {"crop_inplace_candidate": True, "crop_identity_candidate": False},
])
def test_wilor_inplace_configuration_rejected_before_model(config, monkeypatch):
    backend = wilor.WiLoRBackend(config)
    monkeypatch.setattr(backend, "_run", lambda *args: pytest.fail("不应进入模型"))
    with pytest.raises(BackendError, match="crop_inplace_candidate"):
        backend.run_with_metrics({})


def test_wilor_passes_inplace_flag_to_audited_factory_and_reports_metrics(tmp_path, monkeypatch):
    from test_wilor_prefetch import fake_backend, request

    calls = []

    def factory(dataset, sources, **kwargs):
        calls.append(kwargs)
        stats = crop_identity.IdentityStatistics()
        stats.record(inplace_calls=2, gaussian_calls=2, positive_conversion_seconds=0.5,
                     positive_filter_seconds=0.75, gaussian_seconds=1.25)
        return dataset, {"candidate": "test-only"}, stats

    monkeypatch.setattr(crop_identity, "identity_dataset_candidate", factory)
    backend, _ = fake_backend(monkeypatch, {"crop_identity_candidate": True, "crop_inplace_candidate": True})
    _, metrics = backend.run_with_metrics(request(tmp_path))
    assert calls == [{"inplace": True}]
    assert metrics["crop_inplace_candidate"] is True
    assert metrics["crop_inplace_calls"] == 2
    assert metrics["crop_gaussian_sum_s"] == 1.25
    assert metrics["crop_positive_conversion_sum_s"] == 0.5
    assert metrics["crop_positive_conversion_separately_measured"] is True
