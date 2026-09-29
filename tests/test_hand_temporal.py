"""时序滤波的物理/时间边界，不把视觉更平滑当成精度真值。"""

import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import GeometryError, HandTrack
from ego_pipeline.hand_temporal import PARENTS, VERSION, filter_hand_track, validate_temporal_config


def _track(times, *, angles=None, positions=None, articulation=None):
    times = np.asarray(times, dtype=float)
    n = len(times)
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3)).copy()
    if angles is not None:
        rotations[:, 0] = Rotation.from_rotvec(np.column_stack((np.zeros(n), np.zeros(n), angles))).as_matrix()
    roots = np.zeros((n, 2, 3))
    roots[:, :, 2] = 0.7
    if positions is not None:
        roots[:, 0] = positions
    local = np.zeros((n, 2, 21, 3))
    for joint in range(1, 21):
        finger = (joint - 1) // 4
        bone = np.array([0.003 * (finger - 2), 0.025, 0.004])
        local[:, :, joint] = local[:, :, PARENTS[joint]] + bone
    if articulation is not None:
        finger_rotation = Rotation.from_rotvec(np.column_stack((articulation, np.zeros(n), np.zeros(n)))).as_matrix()
        local[:, 0, 1:5] = np.einsum("nij,nkj->nki", finger_rotation, local[:, 0, 1:5])
    joints = np.einsum("nhij,nhkj->nhki", rotations, local) + roots[:, :, None]
    return HandTrack(
        times, joints, rotations, np.ones((n, 2), dtype=bool), np.zeros((n, 2), dtype=bool),
        extras={"raw_prediction": np.arange(n), "temporal_tracking_applied": np.array(False)},
    )


def _lengths(track):
    return np.linalg.norm(track.joints_camera[:, :, 1:] - track.joints_camera[:, :, PARENTS[1:]], axis=-1)


@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
def test_constant_track_is_unchanged_without_sharing_input_arrays(method):
    raw = _track(np.arange(40) / 60, angles=np.full(40, 3.1))
    before = copy.deepcopy(raw)
    filtered = filter_hand_track(raw, {"method": method})
    np.testing.assert_allclose(filtered.joints_camera, raw.joints_camera, atol=1e-12)
    np.testing.assert_allclose(filtered.wrist_rotations_camera, raw.wrist_rotations_camera, atol=1e-12)
    np.testing.assert_array_equal(raw.joints_camera, before.joints_camera)
    assert not np.shares_memory(filtered.joints_camera, raw.joints_camera)
    assert not np.shares_memory(filtered.valid, raw.valid)
    assert not np.shares_memory(filtered.timestamps_s, raw.timestamps_s)
    assert not np.shares_memory(filtered.extras["raw_prediction"], raw.extras["raw_prediction"])
    assert not bool(filtered.extras["temporal_tracking_applied"])
    assert str(filtered.extras["hand_temporal_version"]) == VERSION
    assert json.loads(str(filtered.extras["hand_temporal_config_json"]))["method"] == method


def test_local_polynomial_preserves_linear_motion_and_rotation_on_irregular_pts():
    times = np.cumsum(np.tile([0.011, 0.018, 0.024, 0.016], 20))
    positions = np.column_stack((0.2 * times + 0.1, -0.1 * times, 0.7 + 0.05 * times))
    raw = _track(times, angles=0.8 * times + 3.0, positions=positions)
    result = filter_hand_track(raw, {"window_s": 0.17})
    np.testing.assert_array_equal(result.timestamps_s, times)
    np.testing.assert_allclose(result.joints_camera, raw.joints_camera, atol=1e-11)
    np.testing.assert_allclose(result.wrist_rotations_camera, raw.wrist_rotations_camera, atol=1e-11)


@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
def test_so3_crossing_pi_does_not_flip_and_rotations_are_valid(method):
    n = 100
    times = np.arange(n) / 60
    # 179 -> -179 is a 2 degree movement, not a 358 degree movement.
    angles = np.pi + 0.2 * (times - times.mean()) + 0.01 * np.sin(np.arange(n) * np.pi / 2)
    raw = _track(times, angles=angles)
    result = filter_hand_track(raw, {"method": method})
    result.validate()
    relative = np.swapaxes(result.wrist_rotations_camera[:-1, 0], -1, -2)
    relative = relative @ result.wrist_rotations_camera[1:, 0]
    assert np.max(np.linalg.norm(Rotation.from_matrix(relative).as_rotvec(), axis=-1)) < 0.04
    np.testing.assert_allclose(np.linalg.det(result.wrist_rotations_camera), 1, atol=1e-12)
    # scipy 对同一个旋转的 q 与 -q 给出相同矩阵；不依赖原四元数的符号。
    q = Rotation.from_matrix(raw.wrist_rotations_camera[:, 0]).as_quat()
    q[::2] *= -1
    raw.wrist_rotations_camera[:, 0] = Rotation.from_quat(q).as_matrix()
    equivalent = filter_hand_track(raw, {"method": method})
    np.testing.assert_allclose(equivalent.joints_camera, result.joints_camera, atol=1e-12)


@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
def test_reconstruction_preserves_each_raw_bone_length_and_finite_wrist_coordinates(method):
    n = 90
    times = np.arange(n) / 60
    rng = np.random.default_rng(42)
    positions = np.column_stack((times * 0.1, times * 0.02, 0.7 + rng.normal(0, 0.01, n)))
    raw = _track(times, positions=positions, angles=rng.normal(0, 0.03, n),
                 articulation=0.2 * np.sin(times * 4) + rng.normal(0, 0.08, n))
    # 原来的逐帧骨长存在小变动，处理后也必须逐帧保持，而非仅平均长度相同。
    root = raw.joints_camera[:, 0, :1].copy()
    raw.joints_camera[:, 0] = root + (raw.joints_camera[:, 0] - root) * (1 + 0.002 * times[:, None, None])
    result = filter_hand_track(raw, {"method": method})
    np.testing.assert_allclose(_lengths(result), _lengths(raw), atol=1e-12)
    np.testing.assert_allclose(result.joints_camera[:, 1], raw.joints_camera[:, 1], atol=1e-12)
    assert np.isfinite(result.joints_camera).all()
    assert np.std(np.diff(result.joints_camera[:, 0, 0, 2], n=2)) < np.std(
        np.diff(raw.joints_camera[:, 0, 0, 2], n=2)
    ) * 0.6


@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
def test_invalid_frames_reset_left_hand_without_affecting_right(method):
    n = 40
    raw = _track(np.arange(n) / 60)
    raw.joints_camera[21:, 0] += [0.3, 0, 0]
    raw.valid[20, 0] = False
    raw.joints_camera[20, 0] = np.nan
    raw.wrist_rotations_camera[20, 0] = np.nan
    result = filter_hand_track(raw, {"method": method})
    np.testing.assert_array_equal(result.valid, raw.valid)
    np.testing.assert_array_equal(result.inferred, raw.inferred)
    assert np.isnan(result.joints_camera[20, 0]).all()
    np.testing.assert_allclose(result.joints_camera[21], raw.joints_camera[21], atol=1e-12)
    ids = result.extras["hand_temporal_segment_ids"]
    assert ids[20, 0] == -1 and ids[21, 0] == 1
    assert np.all(ids[:, 1] == 0)


@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
@pytest.mark.parametrize("reason", ["time_gap", "explicit", "inferred"])
def test_discontinuities_do_not_smear_across_segments(method, reason):
    n = 40
    times = np.arange(n) / 60
    if reason == "time_gap":
        times[20:] += 0.5
    raw = _track(times)
    raw.joints_camera[20:, 0] += [0.4, 0, 0]
    if reason == "explicit":
        raw.extras["hand_temporal_break_before"] = np.zeros(n, dtype=bool)
        raw.extras["hand_temporal_break_before"][20] = True
    if reason == "inferred":
        raw.inferred[20:, 0] = True
    result = filter_hand_track(raw, {"method": method})
    np.testing.assert_allclose(result.joints_camera, raw.joints_camera, atol=1e-12)
    np.testing.assert_array_equal(result.inferred, raw.inferred)
    assert result.extras["hand_temporal_segment_ids"][20, 0] == 1


@pytest.mark.parametrize("n", [0, 1, 2, 3])
@pytest.mark.parametrize("method", ["one_euro", "local_poly"])
def test_empty_and_short_tracks_are_supported(n, method):
    raw = _track(np.arange(n) / 60)
    result = filter_hand_track(raw, {"method": method})
    np.testing.assert_allclose(result.joints_camera, raw.joints_camera, atol=1e-12)
    np.testing.assert_array_equal(result.timestamps_s, raw.timestamps_s)


def test_local_poly_preserves_a_fast_motion_peak_time_with_reasonable_amplitude():
    times = np.arange(241) / 120
    pulse = 0.15 * np.exp(-0.5 * ((times - 1) / 0.10) ** 2)
    positions = np.column_stack((pulse, np.zeros(len(times)), np.full(len(times), 0.7)))
    raw = _track(times, positions=positions)
    result = filter_hand_track(raw, {"window_s": 0.12})
    root_x = result.joints_camera[:, 0, 0, 0]
    assert np.argmax(root_x) == np.argmax(pulse)
    assert np.max(root_x) / np.max(pulse) > 0.98


def test_one_euro_adaptation_reduces_fast_motion_lag_vs_fixed_cutoff():
    times = np.arange(180) / 60
    positions = np.column_stack((np.clip((times - 1) * 1.5, 0, 0.3),
                                 np.zeros(len(times)), np.full(len(times), 0.7)))
    raw = _track(times, positions=positions)
    adaptive = filter_hand_track(raw, {"method": "one_euro", "translation": {"beta": 20.0}})
    fixed = filter_hand_track(raw, {"method": "one_euro", "translation": {"beta": 0.0}})
    at = (times >= 1) & (times <= 1.3)
    adaptive_error = np.abs(adaptive.joints_camera[at, 0, 0, 0] - positions[at, 0]).sum()
    fixed_error = np.abs(fixed.joints_camera[at, 0, 0, 0] - positions[at, 0]).sum()
    assert adaptive_error < fixed_error * 0.5


def test_zero_length_bones_do_not_produce_nan_or_change_lengths():
    raw = _track(np.arange(10) / 60)
    raw.joints_camera[:, :, 4] = raw.joints_camera[:, :, 3]
    for method in ("local_poly", "one_euro"):
        result = filter_hand_track(raw, {"method": method})
        assert np.isfinite(result.joints_camera).all()
        np.testing.assert_allclose(_lengths(result), _lengths(raw), atol=1e-12)


def test_local_polynomial_depth_overshoot_falls_back_without_losing_visible_points():
    raw = _track(np.arange(120) / 60)
    raw.joints_camera[..., 2] = np.where(np.arange(120) < 60, 0.03, 1.0)[:, None, None]
    result = filter_hand_track(raw, {"window_s": 0.12})
    fallback = result.extras["hand_temporal_depth_fallback"]
    assert fallback.any()
    assert np.all(result.joints_camera[..., 2] > 0)
    np.testing.assert_array_equal(result.valid, raw.valid)
    np.testing.assert_array_equal(result.inferred, raw.inferred)
    np.testing.assert_array_equal(result.joints_camera[fallback], raw.joints_camera[fallback])
    np.testing.assert_array_equal(result.wrist_rotations_camera[fallback], raw.wrist_rotations_camera[fallback])
    np.testing.assert_allclose(_lengths(result), _lengths(raw), atol=1e-12)


@pytest.mark.parametrize("config", [
    {"method": "mean_57d"}, {"window_s": -1}, {"window_s": float("nan")},
    {"max_gap_s": 0}, {"derivative_cutoff": True}, {"unknown": 1},
    {"translation": {"beta": -1}}, {"rotation": {"alpha": 0.1}},
    {"articulation": "auto"}, {"polynomial_order": True}, {"polynomial_order": 5},
])
def test_invalid_config_is_rejected(config):
    with pytest.raises(GeometryError):
        validate_temporal_config(config)


def test_config_and_output_metadata_cannot_mutate_defaults_or_input():
    supplied = {"translation": {"beta": 1.0}}
    result = validate_temporal_config(supplied)
    result["translation"]["beta"] = 100
    assert supplied["translation"]["beta"] == 1
    assert validate_temporal_config()["translation"]["beta"] == 5
    raw = _track(np.arange(8) / 60)
    filtered = filter_hand_track(raw)
    assert "hand_temporal_applied" not in raw.extras
    with pytest.raises(GeometryError, match="重复滤波"):
        filter_hand_track(filtered)


def test_bad_explicit_reset_metadata_fails_instead_of_guessing():
    raw = _track(np.arange(8) / 60)
    raw.extras["hand_temporal_break_before"] = np.zeros((8, 2), dtype=int)
    with pytest.raises(GeometryError, match="布尔数组"):
        filter_hand_track(raw)
