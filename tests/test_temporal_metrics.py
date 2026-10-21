import numpy as np
import pytest

from ego_pipeline.temporal_metrics import motion_metrics


def test_irregular_pts_linear_motion_has_no_acceleration_and_no_noise_ratio():
    times = np.cumsum(np.tile([.01, .03, .02], 20))
    result = motion_metrics(times, np.column_stack([times, 2 * times]), np.ones(len(times), bool))
    np.testing.assert_allclose(result["velocity_rms"], [1, 2])
    np.testing.assert_allclose(result["acceleration_rms"], 0, atol=1e-11)
    assert result["second_over_first_difference_rms"] is None


def test_no_derivatives_across_invalid_frame_or_break():
    values = np.array([0., 0, 1000, 5, 5, 1000, 9, 9])[:, None]
    result = motion_metrics(np.arange(8) / 60, values, np.array([1, 1, 0, 1, 1, 0, 1, 1], bool))
    assert result["pairs"] == 3 and result["triples"] == 0
    assert result["velocity_rms"] == [0]
    result = motion_metrics(np.arange(4) / 60, np.array([0, 0, 1000, 1000.])[:, None],
                            np.ones(4, bool), breaks=[False, False, True, False])
    assert result["pairs"] == 2 and result["triples"] == 0


def test_white_position_noise_ratio_is_sqrt_three():
    rng = np.random.default_rng(73)
    values = rng.normal(size=(100000, 1))
    result = motion_metrics(np.arange(len(values)) / 60, values, np.ones(len(values), bool))
    np.testing.assert_allclose(result["second_over_first_difference_rms"], np.sqrt(3), rtol=.01)


def test_camera_metrics_keep_absolute_scale_and_respect_segments():
    from scipy.spatial.transform import Rotation

    from ego_pipeline.geometry import CameraTrack
    from ego_pipeline.temporal_metrics import camera_metrics

    n = 10
    times = np.arange(n) / 60
    positions = np.column_stack((times, np.zeros((n, 2))))
    # 独立段原点跳100个相对单位，不能当作运动。
    positions[5:, 0] += 100
    rotations = Rotation.from_rotvec(np.column_stack((np.zeros((n, 2)), 0.3 * times + 3.13))).as_matrix()
    track = CameraTrack(times, positions, rotations, np.ones(n, bool), np.repeat([0, 1], 5)).validate()
    result = camera_metrics(track)
    np.testing.assert_allclose(result["raw_positions"]["velocity_rms"], [1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(result["rotation"]["angular_velocity_rms_rad_s"], [0, 0, .3], atol=1e-10)
    assert result["position_unit"] == "relative_unit"
    assert result["rotation"]["second_over_first_difference_rms"][:2] == [None, None]
    assert result["raw_positions"]["pairs"] == 8
    assert len(result["segment_scale_rms"]) == 2


def test_projected_hand_metric_does_not_use_missing_frames_or_assume_metres():
    from ego_pipeline.geometry import HandTrack
    from ego_pipeline.temporal_metrics import hand_metrics

    n = 8
    times = np.arange(n) / 60
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = 2
    joints[..., 0] = times[:, None, None]
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    valid = np.ones((n, 2), bool)
    valid[3, 0] = False
    joints[3, 0] = np.nan
    track = HandTrack(times, joints, rotations, valid, np.zeros_like(valid), "relative", "unscaled").validate()
    result = hand_metrics(track, {"fx": 100, "fy": 150, "cx": 50, "cy": 50})
    assert result["left"]["position_unit"] == "relative_unit"
    assert result["left"]["projected_21_joints_px"]["triples"] == 3
    np.testing.assert_allclose(result["right"]["projected_21_joints_px"]["acceleration_rms"], 0, atol=1e-8)


def test_projection_comparison_keeps_depth_change_visible():
    from ego_pipeline.geometry import HandTrack
    from ego_pipeline.temporal_metrics import projection_comparison

    n = 4
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 0], joints[..., 2] = .1, 1
    valid = np.ones((n, 2), bool)
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    raw = HandTrack(np.arange(n) / 60, joints, rotations, valid, np.zeros_like(valid)).validate()
    changed = joints.copy()
    changed[..., 2] = 2
    candidate = HandTrack(raw.timestamps_s, changed, rotations, valid, np.zeros_like(valid)).validate()
    result = projection_comparison(raw, candidate, {"fx": 100, "fy": 100, "cx": 10, "cy": 10})
    assert result["displacement_from_raw_mean_px"] == 5
    assert result["displacement_from_raw_p95_px"] == 5
    assert result["valid_hands"] == n * 2


def test_vfr_ab_uses_same_raw_windows_when_filter_only_adds_segment_boundaries():
    from ego_pipeline.geometry import HandTrack
    from ego_pipeline.hand_temporal import filter_hand_track
    from ego_pipeline.temporal_metrics import hand_metrics

    n = 4
    times = np.array([0., .15, .30, .45])
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = .7
    joints[..., 0] = np.array([0, 1, 1, 0])[:, None, None]
    valid = np.ones((n, 2), bool)
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3)).copy()
    raw = HandTrack(times, joints, rotations, valid, np.zeros_like(valid)).validate()
    filtered = filter_hand_track(raw)
    np.testing.assert_array_equal(filtered.joints_camera, raw.joints_camera)
    assert np.unique(filtered.extras["hand_temporal_segment_ids"]).size == 4
    camera = {"fx": 100, "fy": 100, "cx": 50, "cy": 50}
    baseline = hand_metrics(raw, camera, reference=raw)
    candidate = hand_metrics(filtered, camera, reference=raw)
    assert baseline == candidate
    assert candidate["right"]["wrist_xyz"]["pairs"] == 3
    assert candidate["right"]["wrist_xyz"]["triples"] == 2
    assert candidate["right"]["projected_21_joints_px"]["triples"] == 2


def test_ab_projection_rejects_lost_visible_points_instead_of_dropping_hands():
    from ego_pipeline.geometry import HandTrack
    from ego_pipeline.temporal_metrics import hand_metrics, projection_comparison

    n = 4
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = .7
    valid = np.ones((n, 2), bool)
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    raw = HandTrack(np.arange(n) / 30, joints, rotations, valid, np.zeros_like(valid)).validate()
    changed = joints.copy()
    changed[1, 0, 4, 2] = -.1
    candidate = HandTrack(raw.timestamps_s, changed, rotations, valid, np.zeros_like(valid)).validate()
    camera = {"fx": 100, "fy": 100, "cx": 50, "cy": 50}
    with pytest.raises(ValueError, match="镜头后"):
        hand_metrics(candidate, camera, reference=raw)
    with pytest.raises(ValueError, match="镜头后"):
        projection_comparison(raw, candidate, camera)
    candidate.joints_camera[1, 0, 4] = np.nan
    with pytest.raises(ValueError, match="有限关节"):
        hand_metrics(candidate, camera, reference=raw)


def test_ab_measurement_rejects_changed_validity_or_inferred_status():
    from ego_pipeline.geometry import HandTrack
    from ego_pipeline.temporal_metrics import hand_metrics

    n = 3
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = 1
    valid = np.ones((n, 2), bool)
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    raw = HandTrack(np.arange(n) / 30, joints, rotations, valid, np.zeros_like(valid)).validate()
    candidate = HandTrack(raw.timestamps_s, joints.copy(), rotations, valid.copy(), raw.inferred.copy()).validate()
    candidate.valid[1, 0] = False
    with pytest.raises(ValueError, match="同一原始"):
        hand_metrics(candidate, reference=raw)
    candidate.valid[1, 0] = True
    candidate.inferred[1, 0] = True
    with pytest.raises(ValueError, match="同一原始"):
        hand_metrics(candidate, reference=raw)
