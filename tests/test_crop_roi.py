from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from ego_pipeline.backends import crop_roi
from ego_pipeline.backends.crop_memory import CropMemoryAuditError


def gaussian(image, sigma, *, channel_axis, preserve_range):
    assert channel_axis == 2 and preserve_range is True
    return gaussian_filter(image.astype(np.float64), (sigma, sigma, 0), mode="nearest", truncate=4.0)


def transform(cx, cy, bw, bh, pw, ph, scale, rotation):
    assert scale == 1 and rotation == 0
    return np.array([[pw / bw, 0, pw / 2 - cx * pw / bw],
                     [0, ph / bh, ph / 2 - cy * ph / bh]], dtype=np.float64)


def inverse(matrix):
    return np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]


def patcher(image, cx, cy, bw, bh, pw, ph, flip, scale, rotation, *, border_mode):
    """仅测试数学支持域/halo；真实OpenCV由节点独立CPU脚本核验。"""
    if flip:
        image = image[:, ::-1]
        cx = image.shape[1] - cx - 1
    matrix = transform(cx, cy, bw, bh, pw, ph, scale, rotation)
    y, x = np.indices((ph, pw))
    coords = inverse(matrix) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    output = np.stack([map_coordinates(image[..., c], [coords[1], coords[0]], order=1,
                                       mode="grid-constant", cval=0, prefilter=False).reshape(ph, pw)
                       for c in range(3)], axis=2)
    return output, matrix


@pytest.mark.parametrize("sigma", [.05, .125, .375, 1.4, 3.0])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("center", [(48, 32), (-3, 4), (96, 64), (3.2, 61.8), (140, 32)])
def test_halo_preserves_full_gaussian_warp_exactly_and_input(sigma, flip, center):
    image = np.random.default_rng(27).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    snapshot = image.copy()
    stats = crop_roi.RoiStatistics()
    kwargs = dict(sigma=sigma, channel_axis=2, preserve_range=True, center_x=center[0], center_y=center[1],
                  bbox_size=36, patch_width=16, patch_height=16, flip=flip)
    new = crop_roi.gaussian_for_patch(image, **kwargs, gaussian=gaussian, patcher=patcher,
                                     transform=transform, cv2=SimpleNamespace(invertAffineTransform=inverse,
                                     BORDER_CONSTANT=0), statistics=stats)
    old = gaussian(image, sigma, channel_axis=2, preserve_range=True)
    args = (*center, 36, 36, 16, 16, flip, 1., 0)
    expected, old_matrix = patcher(old, *args, border_mode=0)
    actual, new_matrix = patcher(new, *args, border_mode=0)
    assert np.array_equal(old_matrix, new_matrix)
    assert np.array_equal(expected, actual)
    assert np.array_equal(image, snapshot)
    assert new.shape == image.shape and new.dtype == np.float64
    assert stats.snapshot().get("roi_calls", 0) == int(sigma >= .125)
    assert stats.snapshot().get("identity_calls", 0) == int(sigma < .125)
    assert stats.snapshot().get("fallback_calls", 0) == 0
    assert stats.snapshot()["gaussian_radius_sum"] == int(4.0 * sigma + .5)


def test_radius_zero_returns_float64_identity_without_filter_or_support_warp():
    image = np.random.default_rng(7).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    snapshot = image.copy()
    stats = crop_roi.RoiStatistics()

    def forbidden(*args, **kwargs):
        raise AssertionError("radius=0 不应调用 Gaussian 或支持域 warp")

    result = crop_roi.gaussian_for_patch(
        image,
        sigma=0.05,
        channel_axis=2,
        preserve_range=True,
        center_x=48,
        center_y=32,
        bbox_size=36,
        patch_width=16,
        patch_height=16,
        flip=False,
        gaussian=forbidden,
        patcher=forbidden,
        transform=transform,
        cv2=SimpleNamespace(invertAffineTransform=inverse, BORDER_CONSTANT=0),
        statistics=stats,
    )

    assert result.dtype == np.float64
    assert np.array_equal(result, image.astype(np.float64))
    assert not np.shares_memory(result, image)
    assert np.array_equal(image, snapshot)
    observed = stats.snapshot()
    assert observed["gaussian_radius_sum"] == 0
    assert observed["identity_calls"] == 1
    assert observed.get("roi_calls", 0) == 0
    assert observed["identity_conversion_pixels"] == image.shape[0] * image.shape[1]
    assert observed.get("filtered_pixels", 0) == 0
    assert observed.get("fallback_calls", 0) == 0


def test_inadequate_proposed_rectangle_falls_back_and_is_counted(monkeypatch):
    image = np.random.default_rng(2).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    stats = crop_roi.RoiStatistics()
    monkeypatch.setattr(crop_roi, "proposed_rectangle", lambda *_: (47, 31, 48, 32))
    dtypes = []

    def observed(image, *args, **kwargs):
        dtypes.append(image.dtype)
        return patcher(image, *args, **kwargs)

    result = crop_roi.gaussian_for_patch(image, sigma=1.4, channel_axis=2, preserve_range=True,
        center_x=48, center_y=32, bbox_size=36, patch_width=16, patch_height=16, flip=False,
        gaussian=gaussian, patcher=observed, transform=transform,
        cv2=SimpleNamespace(invertAffineTransform=inverse, BORDER_CONSTANT=0), statistics=stats)
    assert np.array_equal(result, gaussian(image, 1.4, channel_axis=2, preserve_range=True))
    assert dtypes == [np.dtype("float64")]
    assert stats.snapshot()["fallback_outside_support"] == 1
    assert stats.snapshot().get("roi_calls", 0) == 0


def test_unknown_source_audit_rejected():
    with pytest.raises(CropMemoryAuditError, match="SHA256"):
        crop_roi.roi_dataset_candidate(type("Unknown", (), {"__getitem__": gaussian}), {})


def test_filter_audit_cannot_whitelist_unreviewed_library_hash():
    audited = dict(crop_roi.AUDITED_FILTER_SOURCES)
    assert crop_roi.normalized_filter_audit(audited) == audited
    with pytest.raises(CropMemoryAuditError, match="尚未审核"):
        crop_roi.normalized_filter_audit({**audited, "gaussian_wrapper_file_sha256": "0" * 64})
    node = {"skimage_gaussian": {"sha256": audited["gaussian_wrapper_file_sha256"]},
            "scipy_gaussian_filter1d": {"sha256": audited["scipy_filters_file_sha256"]},
            "opencv_version": audited["cv2_version"], "skimage_version": audited["skimage_version"],
            "scipy_version": audited["scipy_version"]}
    assert crop_roi.normalized_filter_audit(node) == audited


@pytest.mark.parametrize("field,value", [("sigma", float("nan")), ("sigma", 0),
    ("channel_axis", 0), ("preserve_range", False), ("patch_width", 1024)])
def test_unsupported_parameters_fail_closed(field, value):
    params = dict(sigma=1, channel_axis=2, preserve_range=True, center_x=4, center_y=4,
                  bbox_size=4, patch_width=4, patch_height=4, flip=False)
    params[field] = value
    with pytest.raises(CropMemoryAuditError):
        crop_roi.gaussian_for_patch(np.zeros((8, 8, 3), np.uint8), **params, gaussian=gaussian,
            patcher=patcher, transform=transform, cv2=SimpleNamespace(invertAffineTransform=inverse,
            BORDER_CONSTANT=0), statistics=crop_roi.RoiStatistics())
