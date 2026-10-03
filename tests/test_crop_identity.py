from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ego_pipeline.backends import crop_identity
from ego_pipeline.backends.crop_memory import CropMemoryAuditError, compare_crop_items


def gaussian(image, *, sigma, channel_axis, preserve_range):
    assert channel_axis == 2 and preserve_range is True
    return gaussian_filter(image.astype(np.float64), (sigma, sigma, 0), mode="nearest", truncate=4.0)


cv2 = SimpleNamespace(BORDER_CONSTANT=0)


def generate_image_patch_cv2(image, *args, **kwargs):
    return image, np.eye(2, 3)


def convert_cvimg_to_tensor(image):
    return np.transpose(image, (2, 0, 1))


class Dataset:
    def __init__(self, image, downsampling_factor):
        self.image = image
        self.downsampling_factor = downsampling_factor

    def __getitem__(self, index):
        cvimg = self.image.copy()
        downsampling_factor = self.downsampling_factor
        if downsampling_factor > 1.1:
            cvimg = gaussian(cvimg, sigma=(downsampling_factor-1)/2, channel_axis=2, preserve_range=True)
        cvimg, matrix = generate_image_patch_cv2(cvimg)
        img_patch = convert_cvimg_to_tensor(cvimg)
        return {"image": img_patch, "matrix": matrix, "index": index}


def test_radius_zero_is_float64_identity_without_gaussian_and_preserves_input():
    image = np.random.default_rng(7).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    snapshot = image.copy()
    stats = crop_identity.IdentityStatistics()

    def forbidden(*args, **kwargs):
        raise AssertionError("radius=0 不应调用 Gaussian")

    result = crop_identity.identity_gaussian(image, sigma=0.1249, channel_axis=2,
                                             preserve_range=True, gaussian=forbidden,
                                             statistics=stats)
    assert result.dtype == np.float64
    assert np.array_equal(result, image.astype(np.float64))
    assert not np.shares_memory(result, image)
    assert np.array_equal(image, snapshot)
    observed = stats.snapshot()
    assert observed["identity_calls"] == 1
    assert observed["gaussian_calls"] == observed["fallback_calls"] == 0
    assert observed["identity_conversion_seconds"] >= 0


@pytest.mark.parametrize("sigma", [0.125, 0.375, 1.4])
def test_nonzero_radius_uses_original_gaussian(sigma):
    image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
    stats = crop_identity.IdentityStatistics()
    expected = gaussian(image, sigma=sigma, channel_axis=2, preserve_range=True)
    result = crop_identity.identity_gaussian(image, sigma=sigma, channel_axis=2,
                                             preserve_range=True, gaussian=gaussian,
                                             statistics=stats)
    assert np.array_equal(result, expected)
    observed = stats.snapshot()
    assert observed["identity_calls"] == observed["fallback_calls"] == 0
    assert observed["gaussian_calls"] == 1
    assert observed["gaussian_seconds"] >= 0


def test_unsupported_input_falls_back_and_counts_it():
    image = np.zeros((8, 8, 3), dtype=np.uint8)[:, ::-1]
    stats = crop_identity.IdentityStatistics()
    seen = []

    def original(value, **kwargs):
        seen.append((value, kwargs))
        return value.astype(np.float64)

    result = crop_identity.identity_gaussian(image, sigma=0.05, channel_axis=2,
                                             preserve_range=True, gaussian=original,
                                             statistics=stats)
    assert result.dtype == np.float64
    assert seen[0][0] is image
    assert seen[0][1] == {"sigma": 0.05, "channel_axis": 2, "preserve_range": True}
    assert stats.snapshot()["fallback_calls"] == stats.snapshot()["gaussian_calls"] == 1


def test_extreme_sigma_uses_original_gaussian_without_overflow():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    stats = crop_identity.IdentityStatistics()

    def original(value, **kwargs):
        assert kwargs["sigma"] == 1e308
        return value.astype(np.float64)

    result = crop_identity.identity_gaussian(image, sigma=1e308, channel_axis=2,
                                             preserve_range=True, gaussian=original,
                                             statistics=stats)
    assert result.dtype == np.float64
    assert stats.snapshot()["fallback_calls"] == stats.snapshot()["gaussian_calls"] == 1


def test_statistics_are_thread_safe():
    image = np.ones((16, 16, 3), dtype=np.uint8)
    stats = crop_identity.IdentityStatistics()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: crop_identity.identity_gaussian(
            image, sigma=0.05, channel_axis=2, preserve_range=True,
            gaussian=gaussian, statistics=stats), range(64)))
    observed = stats.snapshot()
    assert observed["calls"] == observed["identity_calls"] == 64
    assert observed["gaussian_calls"] == observed["fallback_calls"] == 0


def test_cloned_dataset_replaces_only_gaussian_and_matches_full_item(monkeypatch):
    monkeypatch.setattr(crop_identity, "readonly_dataset_candidate",
                        lambda cls: (cls, {"dataset_sha256": "locked", "utils_sha256": "locked"}))
    monkeypatch.setattr(crop_identity, "function_ast_sha256",
                        lambda fn: crop_identity.OFFICIAL_GETITEM_AST_SHA256)
    monkeypatch.setattr(crop_identity, "audit_filters", lambda *args: {"locked": True})
    candidate, audit, stats = crop_identity.identity_dataset_candidate(Dataset, {})
    image = np.random.default_rng(8).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    snapshot = image.copy()
    for factor in (1.2, 1.25, 1.4):
        original = Dataset(image, factor)[0]
        actual = candidate(image, factor)[0]
        assert compare_crop_items(original, actual) == []
    assert np.array_equal(image, snapshot)
    assert stats.snapshot()["identity_calls"] == 1
    assert stats.snapshot()["gaussian_calls"] == 2
    assert stats.snapshot()["warp_seconds"] >= 0
    assert stats.snapshot()["tensor_seconds"] >= 0
    assert audit["default_enabled"] is False
    assert audit["official_source"]["dataset_sha256"] == "locked"
    assert "_ego_identity_gaussian" not in Dataset.__getitem__.__globals__


def test_unknown_official_dataset_is_rejected():
    with pytest.raises(CropMemoryAuditError, match="SHA256"):
        crop_identity.identity_dataset_candidate(Dataset, {})
