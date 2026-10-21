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


CAMERA = {"fx": 700.0, "fy": 710.0, "cx": 640.0, "cy": 360.0}


def _with_observations(track, *, crops=False):
    points = track.joints_camera
    pixels = points[..., :2] / points[..., 2:] * [CAMERA["fx"], CAMERA["fy"]] + [CAMERA["cx"], CAMERA["cy"]]
    if crops:
        center = np.broadcast_to([600.0, 350.0], (*track.valid.shape, 2)).copy()
        size = np.full(track.valid.shape, 256.0)
        crop = (pixels - center[:, :, None]) / size[:, :, None, None]
        crop[:, 0, :, 0] *= -1
        track.extras.update(raw_keypoints_2d_crop=crop, crop_center=center, crop_size=size)
    else:
        track.extras["raw_keypoints_2d_full"] = pixels
    return track


@pytest.mark.parametrize("method", ["local_poly", "one_euro"])
def test_ray_filters_depth_separately_without_moving_a_constant_image_ray(method):
    times = np.arange(180) / 60
    noisy_depth = 0.7 + 0.012 * np.sin(np.arange(len(times)) * np.pi / 2)
    positions = np.column_stack((0.2 * noisy_depth, -0.1 * noisy_depth, noisy_depth))
    raw = _track(times, positions=positions)
    filtered = filter_hand_track(raw, {"method": method, "translation_space": "ray",
                                      "depth_window_s": 0.45, "depth": {"beta": 0}})
    root = filtered.joints_camera[:, 0, 0]
    np.testing.assert_allclose(root[:, :2] / root[:, 2:3], [[0.2, -0.1]] * len(times), atol=1e-12)
    assert np.std(np.diff(root[:, 2], n=2)) < np.std(np.diff(noisy_depth, n=2)) * 0.2
    np.testing.assert_allclose(_lengths(filtered), _lengths(raw), atol=1e-12)
    assert np.all(root[:, 2] > 0)


def test_ray_local_poly_preserves_linear_rays_and_log_depth_on_irregular_pts():
    times = np.cumsum(np.tile([0.011, 0.018, 0.024, 0.016], 20))
    z = np.exp(-0.4 + 0.1 * times)
    roots = np.column_stack(((0.1 + 0.04 * times) * z, -0.01 * times * z, z))
    raw = _track(times, positions=roots)
    output = filter_hand_track(raw, {"translation_space": "ray"})
    np.testing.assert_allclose(output.joints_camera, raw.joints_camera, atol=1e-12)


@pytest.mark.parametrize("crops", [False, True])
def test_joint_solve_preserves_linear_motion_on_irregular_pts_and_left_crop_mirroring(crops):
    times = np.cumsum(np.tile([0.018, 0.035, 0.047], 40))
    roots = np.column_stack((0.04 * times, 0.02 * times, 0.7 + 0.03 * times))
    raw = _with_observations(_track(times, positions=roots), crops=crops)
    output = filter_hand_track(raw, {"method": "joint_solve"}, {"camera": CAMERA})
    np.testing.assert_allclose(output.joints_camera, raw.joints_camera, atol=1e-11)
    np.testing.assert_allclose(_lengths(output), _lengths(raw), atol=1e-12)
    for key, value in raw.extras.items():
        np.testing.assert_array_equal(value, output.extras[key])
        assert not np.shares_memory(value, output.extras[key])


def test_joint_solve_defaults_reduce_depth_noise_and_reject_a_bad_2d_keypoint_with_huber():
    times = np.arange(180) / 30
    roots = np.column_stack((0.04 * times, 0.02 * times, 0.7 + 0.03 * times))
    noisy = roots.copy()
    noisy[:, 2] += np.random.default_rng(3).normal(0, 0.01, len(times))
    raw = _with_observations(_track(times, positions=noisy))
    output = filter_hand_track(raw, {"method": "joint_solve"}, CAMERA)
    assert np.std(output.joints_camera[:, 0, 0, 2] - roots[:, 2]) < np.std(noisy[:, 2] - roots[:, 2]) * 0.8
    bad = _with_observations(_track(times))
    bad.extras["raw_keypoints_2d_full"][90, 0, 8] += [200, -100]
    robust = filter_hand_track(bad, {"method": "joint_solve"}, CAMERA)
    plain = filter_hand_track(bad, {"method": "joint_solve", "joint_huber_delta_px": 1e6}, CAMERA)
    robust_error = np.max(np.linalg.norm(robust.joints_camera[:, 0, 0] - bad.joints_camera[:, 0, 0], axis=-1))
    plain_error = np.max(np.linalg.norm(plain.joints_camera[:, 0, 0] - bad.joints_camera[:, 0, 0], axis=-1))
    assert robust_error < plain_error * 0.2


def test_joint_huber_rejects_whole_frame_outlier_when_sequence_constraint_is_strong():
    bad = _with_observations(_track(np.arange(180) / 30))
    bad.extras["raw_keypoints_2d_full"][90, 0] += [200, -100]
    parameters = {"method": "joint_solve", "joint_acceleration_weight": 1e-4}
    robust = filter_hand_track(bad, parameters, CAMERA)
    plain = filter_hand_track(bad, {**parameters, "joint_huber_delta_px": 1e6}, CAMERA)
    root = bad.joints_camera[:, 0, 0]
    robust_error = np.max(np.linalg.norm(robust.joints_camera[:, 0, 0] - root, axis=-1))
    plain_error = np.max(np.linalg.norm(plain.joints_camera[:, 0, 0] - root, axis=-1))
    assert robust_error < plain_error * 0.2


@pytest.mark.parametrize("barrier", [None, "gap_break", "inferred", "long_gap"])
def test_joint_bridges_only_short_gaps_without_creating_observations(barrier):
    n = 60
    times = np.arange(n) / 30
    if barrier == "long_gap":
        times[31:] += 0.3
    raw = _with_observations(_track(times))
    raw.valid[29:31, 0] = False
    raw.joints_camera[29:31, 0] = np.nan
    raw.wrist_rotations_camera[29:31, 0] = np.nan
    if barrier == "gap_break":
        raw.extras["hand_temporal_break_before"] = np.zeros((n, 2), dtype=bool)
        raw.extras["hand_temporal_break_before"][30, 0] = True
    if barrier == "inferred":
        raw.inferred[31:, 0] = True
    output = filter_hand_track(raw, {"method": "joint_solve"}, CAMERA)
    ids = output.extras["hand_temporal_segment_ids"]
    assert (ids[28, 0] == ids[31, 0]) == (barrier is None)
    assert np.all(ids[29:31, 0] == -1)
    assert np.isnan(output.joints_camera[29:31, 0]).all()
    np.testing.assert_array_equal(output.valid, raw.valid)
    np.testing.assert_array_equal(output.inferred, raw.inferred)
    np.testing.assert_array_equal(output.timestamps_s, raw.timestamps_s)


def test_joint_requires_real_inputs_and_does_not_guess_calibration_or_observations():
    raw = _track(np.arange(20) / 30)
    with pytest.raises(GeometryError, match="内参"):
        filter_hand_track(raw, {"method": "joint_solve"})
    with pytest.raises(GeometryError, match="2D 观测"):
        filter_hand_track(raw, {"method": "joint_solve"}, CAMERA)
    _with_observations(raw)
    raw.extras["raw_keypoints_2d_full"][5, 0, 0] = np.nan
    with pytest.raises(GeometryError, match="完整有限"):
        filter_hand_track(raw, {"method": "joint_solve"}, CAMERA)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_joint_empty_and_short_tracks_with_explicit_inputs(n):
    raw = _with_observations(_track(np.arange(n) / 30))
    output = filter_hand_track(raw, {"method": "joint_solve"}, CAMERA)
    np.testing.assert_allclose(output.joints_camera, raw.joints_camera, atol=1e-12)


@pytest.mark.parametrize("parameters", [
    {"translation_space": "camera_ray"}, {"depth_window_s": 0}, {"depth": {"beta": -1}},
    {"bridge_gap_s": -1}, {"joint_acceleration_weight": float("inf")},
    {"joint_huber_delta_px": 0}, {"joint_irls_iterations": True}, {"joint_irls_iterations": 0},
    {"joint_irls_iterations": 21}, {"method": "joint_solve", "translation_space": "ray"},
])
def test_v2_invalid_parameters_are_rejected(parameters):
    with pytest.raises(GeometryError):
        validate_temporal_config(parameters)


def test_ray_single_frame_rejects_nonpositive_root_depth():
    raw = _track([0.0])
    raw.joints_camera[:, 0, :, 2] -= 1
    with pytest.raises(GeometryError, match="深度为正"):
        filter_hand_track(raw, {"translation_space": "ray"})


def test_fast_depth_motion_needs_amplitude_acceptance_even_when_peak_time_is_preserved():
    times = np.arange(181) / 60
    pulse = 0.12 * np.exp(-0.5 * ((times - 1.5) / 0.08) ** 2)
    z = 0.7 + pulse
    raw = _with_observations(_track(times, positions=np.column_stack((0.2 * z, -0.1 * z, z))))
    ray = filter_hand_track(raw, {"translation_space": "ray", "depth_window_s": 0.45})
    strong = filter_hand_track(raw, {"method": "joint_solve", "joint_acceleration_weight": 1e-4}, CAMERA)
    light = filter_hand_track(raw, {"method": "joint_solve", "joint_acceleration_weight": 1e-9}, CAMERA)
    for track in (ray, strong, light):
        assert np.argmax(track.joints_camera[:, 0, 0, 2]) == np.argmax(pulse)
    # “没有延迟”不代表没把真实动作滤掉：强正则会压掉大半峰值。
    strong_peak = np.max(strong.joints_camera[:, 0, 0, 2] - 0.7)
    light_peak = np.max(light.joints_camera[:, 0, 0, 2] - 0.7)
    assert strong_peak < light_peak * 0.5
    assert light_peak / pulse.max() > 0.9
    root = ray.joints_camera[:, 0, 0]
    np.testing.assert_allclose(root[:, :2] / root[:, 2:], [[0.2, -0.1]] * len(times), atol=1e-12)
    points = ray.joints_camera[:, 0]
    pixels = points[..., :2] / points[..., 2:] * [CAMERA["fx"], CAMERA["fy"]] + [CAMERA["cx"], CAMERA["cy"]]
    # ray 保的是腕方向，其他关节投影仍会随深度变化；必须另验收2D贴合。
    assert np.max(np.linalg.norm(pixels - raw.extras["raw_keypoints_2d_full"][:, 0], axis=-1)) > 1


@pytest.mark.parametrize("config, minimum_peak_ratio", [
    ({"translation_space": "ray"}, 0.90),
    ({"method": "joint_solve"}, 0.98),
])
def test_selected_defaults_preserve_fast_depth_peak_amplitude_and_timing(config, minimum_peak_ratio):
    parameters = validate_temporal_config(config)
    assert parameters["depth_window_s"] == 0.3
    assert parameters["joint_acceleration_weight"] == 1e-10
    times = np.arange(181) / 60
    pulse = 0.12 * np.exp(-0.5 * ((times - 1.5) / 0.08) ** 2)
    z = 0.7 + pulse
    raw = _with_observations(_track(times, positions=np.column_stack((0.2 * z, -0.1 * z, z))))
    output = filter_hand_track(raw, config, CAMERA)
    filtered_pulse = output.joints_camera[:, 0, 0, 2] - 0.7
    assert np.max(filtered_pulse) / np.max(pulse) >= minimum_peak_ratio
    assert abs(np.argmax(filtered_pulse) - np.argmax(pulse)) <= 1


def test_ray_local_polynomial_does_not_claim_exact_cartesian_linear_motion_invariance():
    times = np.arange(101) / 60
    roots = np.column_stack((0.1 + 0.3 * times, -0.1 * times, 0.2 + 0.5 * times))
    raw = _track(times, positions=roots)
    output = filter_hand_track(raw, {"translation_space": "ray", "depth_window_s": 0.6})
    # XYZ匀速对应的log Z和X/Z并非线性；短窗口只是近似，不能宣称逐点不变。
    assert np.max(np.abs(output.joints_camera[:, 0, 0] - roots)) > 1e-5


def test_joint_objective_scales_with_input_geometry_without_reinterpreting_the_scale():
    times = np.arange(100) / 30
    roots = np.column_stack((times * 0.03, np.zeros(len(times)),
                             0.7 + np.random.default_rng(91).normal(0, 0.01, len(times))))
    raw = _with_observations(_track(times, positions=roots))
    scaled = copy.deepcopy(raw)
    scaled.joints_camera *= 1000
    scaled.scale_status = "relative"
    parameters = {"method": "joint_solve", "joint_acceleration_weight": 1e-9}
    output = filter_hand_track(raw, parameters, CAMERA)
    scaled_output = filter_hand_track(scaled, parameters, CAMERA)
    np.testing.assert_allclose(scaled_output.joints_camera / 1000, output.joints_camera, atol=1e-11)
    assert scaled_output.scale_status == "relative"


@pytest.mark.parametrize("method", ["local_poly", "one_euro"])
def test_legacy_xyz_configuration_has_identical_geometry_with_explicit_v2_defaults(method):
    times = np.arange(80) / 60
    raw = _track(times, angles=3.0 + times * 0.2,
                 positions=np.column_stack((times, times * 0.1, 0.7 + 0.01 * np.sin(times * 100))))
    legacy = filter_hand_track(raw, {"method": method})
    explicit = filter_hand_track(raw, {"method": method, "translation_space": "xyz", "bridge_gap_s": 0,
                                       "depth_window_s": 0.9, "depth": {"min_cutoff": 0.1, "beta": 0}})
    np.testing.assert_array_equal(legacy.joints_camera, explicit.joints_camera)
    np.testing.assert_array_equal(legacy.wrist_rotations_camera, explicit.wrist_rotations_camera)
