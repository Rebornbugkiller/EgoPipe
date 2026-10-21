"""验收脚本的单位、坐标、评分窗口；合成输入不冒充真值评测结果。"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

spec = importlib.util.spec_from_file_location(
    "eval_hand_temporal_gt", Path(__file__).parents[1] / "scripts/eval_hand_temporal_gt.py",
)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_dataset_specific_rot6d_tag_does_not_change_camera_convention():
    expected = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    row_encoding = np.concatenate([expected[0], expected[1]])[None]
    column_encoding = np.concatenate([expected[:, 0], expected[:, 1]])[None]
    np.testing.assert_allclose(evaluation.decode_cached_rotations(row_encoding)[0], expected, atol=1e-14)
    np.testing.assert_allclose(evaluation.decode_cached_rotations(column_encoding, "cols_v109")[0], expected, atol=1e-14)
    # 相机的编码由调用方明确指定，不能套手部的tag。
    np.testing.assert_allclose(evaluation.decode_cached_rotations(row_encoding, "rows")[0], expected, atol=1e-14)
    with pytest.raises(ValueError, match="unknown cached rotation"):
        evaluation.decode_cached_rotations(row_encoding, "unknown_revision")


def test_pa_removes_similarity_but_does_not_hide_reflection():
    rng = np.random.default_rng(5)
    truth = rng.normal(size=(4, 21, 3)) * 0.05
    rotation = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    pred = truth @ rotation * 2 + [0.2, 0.3, 0.4]
    np.testing.assert_allclose(evaluation.pa_errors(pred, truth), 0, atol=1e-14)
    pred[..., 0] *= -1
    assert np.min(evaluation.pa_errors(pred, truth)) > 0.01


def test_true_pts_acceleration_has_physical_units_on_variable_frame_rate():
    times = np.array([0, 0.02, 0.055, 0.08, 0.12, 0.15])
    truth = np.zeros((len(times), 21, 3))
    pred = truth.copy()
    # x=0.5*a*t^2，a=3 m/s^2。
    pred[..., 0] = (1.5 * times ** 2)[:, None]
    value, triples = evaluation.acceleration_errors(
        pred, truth, times, np.ones(len(times), bool), np.arange(len(times)),
    )
    assert value == pytest.approx(3)
    assert triples == len(times) - 2


def test_acceleration_does_not_compact_invalid_frames_or_bridge_missing_source_indices():
    times = np.arange(8) / 30
    truth = np.zeros((8, 21, 3))
    pred = truth.copy()
    pred[3] = 100
    valid = np.ones(8, bool)
    valid[3] = False
    value, triples = evaluation.acceleration_errors(pred, truth, times, valid, np.arange(8), fixed_fps=30)
    assert value == 0
    assert triples == 3
    indices = np.array([0, 2, 4, 6, 8, 10, 12, 14])
    assert evaluation.acceleration_errors(pred, truth, times, valid, indices) == (None, 0)


def test_cache_requires_units_and_camera_frame(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, metadata_json=np.array(json.dumps({"schema": evaluation.SCHEMA, "units": "mm", "frame": "camera"})))
    with pytest.raises(ValueError, match="metres"):
        evaluation.load_case(path)


def test_absolute_depth_and_wrist_error_remain_visible_after_pa():
    n = 5
    times = np.arange(n) / 30
    rng = np.random.default_rng(6)
    truth = rng.normal(size=(n, 21, 3)) * 0.02 + [0, 0, 0.6]
    pred = truth + [0, 0, 0.1]
    from ego_pipeline.geometry import HandTrack
    valid = np.ones((n, 2), bool)
    track = HandTrack(times, np.repeat(pred[:, None], 2, axis=1),
                      np.broadcast_to(np.eye(3), (n, 2, 3, 3)), valid, np.zeros_like(valid)).validate()
    arrays = {
        "gt_joints_camera": truth, "gt_joints_world": truth,
        "gt_valid": np.ones(n, bool), "frame_indices": np.arange(n),
        "camera_rotation_wc": np.broadcast_to(np.eye(3), (n, 3, 3)),
        "camera_position_wc": np.zeros((n, 3)),
    }
    metrics = evaluation.score_case(pred, track, arrays, 1)
    assert metrics["MPJPE_mm"] == pytest.approx(100)
    assert metrics["wrist_z_error_mm"] == pytest.approx(100)
    assert metrics["wrist_xy_error_mm"] == 0
    assert metrics["PA_MPJPE_mm"] == pytest.approx(0, abs=1e-10)


def test_kinematic_joint_selection_excludes_tips_and_contains_each_mano_joint_once():
    indices = evaluation.MANO16_IN_21
    assert len(set(indices.tolist())) == 16
    assert not set(indices) & {4, 8, 12, 16, 20}
    assert indices[0] == 0


def test_paired_bootstrap_uses_same_clips_and_reports_candidate_minus_raw():
    fields = ["MPJPE_mm", "AccErr_camera21_pts_m_s2", "AccErr_world16_30fps_m_s2"]
    clips = {f"hot3d/clip-{i}": {"methods": {
        "raw": {key: 10.0 for key in fields}, "ray": {key: 8.0 for key in fields},
    }} for i in range(4)}
    paired = evaluation.paired_deltas(clips, bootstrap_samples=100)
    for metric in paired["datasets"]["hot3d"]["ray"].values():
        assert metric["candidate_minus_raw"] == -2
        assert metric["bootstrap_95pct_ci"] == [-2, -2]
        assert metric["n_paired_clips"] == 4


def test_hot3d_rgb_roll_preserves_source_pixel_identity_with_documented_image_rotation():
    calibration = {"camera": {"fx": 400.0, "fy": 500.0, "cx": 320.0, "cy": 240.0,
                               "width": 640, "height": 480}}
    metadata = {"fx_native": 400.0, "fy_native": 500.0, "cx_native": 320.0, "cy_native": 240.0,
                "fx_stored": 500.0, "fy_stored": 400.0, "cx_stored": 239.0, "cy_stored": 320.0}
    rotation, corrected = evaluation.rolled_rgb_camera(calibration, metadata)
    point = rotation @ np.array([0.1, -0.05, 0.5])
    c = corrected["camera"]
    pixel = point[:2] / point[2] * [c["fx"], c["fy"]] + [c["cx"], c["cy"]]
    # 原始投影(400,190)，图像顺时针90°后的像素为(H-1-v,u)。
    np.testing.assert_allclose(pixel, [479 - 190, 400])
    assert calibration["camera"]["cx"] == 320
    metadata["cx_stored"] = 123
    with pytest.raises(ValueError, match="does not confirm"):
        evaluation.rolled_rgb_camera(calibration, metadata)
