"""用可手算的坐标变换保护 57D、尺度和评估语义。"""

import json

import numpy as np
import pytest

from ego_pipeline.geometry import (
    FINGERTIP_INDICES,
    CameraTrack,
    GeometryError,
    HandTrack,
    ScaleMismatchError,
    export_57d,
    fuse_world_hands,
    load_camera_track,
    load_hand_track,
    quality_summary,
    rebase_camera_track,
    rotation_6d,
    save_camera_track,
    save_hand_track,
    trajectory_errors,
    write_57d_parquet,
)

RZ = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def camera(n=3, scale_status="metric_estimated", scale_id="common"):
    return CameraTrack(
        np.arange(n, dtype=float),
        np.zeros((n, 3)),
        np.tile(np.eye(3), (n, 1, 1)),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=int),
        scale_status,
        scale_id,
    )


def hands(n=3, scale_status="metric_estimated", scale_id="common"):
    return HandTrack(
        np.arange(n, dtype=float),
        np.zeros((n, 2, 21, 3)),
        np.tile(np.eye(3), (n, 2, 1, 1)),
        np.ones((n, 2), dtype=bool),
        np.zeros((n, 2), dtype=bool),
        scale_status,
        scale_id,
    )


def test_57d_wrist_frame_and_column_order():
    cam, hand = camera(), hands()
    hand.wrist_rotations_camera[:, 0] = RZ
    wrist = np.array([10.0, 20.0, 30.0])
    local_tips = np.array(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    hand.joints_camera[:, 0, :] = wrist
    for joint, tip in zip(FINGERTIP_INDICES, local_tips):
        hand.joints_camera[:, 0, joint] = RZ @ tip + wrist
    # 模型平移故意与腕位置不同。导出必须使用真实关节的腕点。
    hand.extras["pred_cam_t"] = np.full((3, 2, 3), -999.0)
    output = export_57d(cam, hand)
    assert output["features_57d"].shape == (3, 57)
    np.testing.assert_allclose(output["features_57d"][0, 9:24], local_tips.reshape(-1))
    np.testing.assert_allclose(output["features_57d"][0, 24:27], wrist)
    np.testing.assert_allclose(output["features_57d"][0, 27:33], [0, 1, 0, -1, 0, 0])
    np.testing.assert_allclose(rotation_6d(RZ), [0, 1, 0, -1, 0, 0])


def test_camera_local_world_origin_and_segments():
    cam, hand = camera(4), hands(4)
    cam.segment_ids = np.array([0, 0, 1, 1])
    cam.positions = np.array([[10, 10, 0], [10, 11, 0], [50, 50, 0], [51, 50, 0]], dtype=float)
    cam.rotations[:2] = RZ
    output = export_57d(cam, hand)
    np.testing.assert_allclose(output["features_57d"][:, :3], [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(output["world_origin_frame_indices"], [0, 0, 2, 2])
    np.testing.assert_array_equal(cam.positions[0], [10, 10, 0])  # 没有原地修改输入。


def test_first_invalid_camera_frame_uses_explicit_first_valid_origin():
    cam = camera()
    cam.valid[0] = False
    cam.positions[0] = np.nan
    cam.rotations[0] = np.nan
    local = rebase_camera_track(cam)
    assert np.isnan(local.positions[0]).all()
    np.testing.assert_array_equal(local.extras["world_origin_frame_indices"], [1, 1, 1])


def test_missing_values_stay_nan_with_independent_masks():
    cam, hand = camera(), hands()
    cam.valid[1] = False
    hand.valid[0, 0] = False
    hand.inferred[2, 1] = True
    output = export_57d(cam, hand)
    assert np.isnan(output["features_57d"][1, :9]).all()
    assert np.isfinite(output["features_57d"][1, 9:]).all()
    assert np.isnan(output["features_57d"][0, 9:33]).all()
    assert output["hand_inferred"][2, 1]
    assert not output["world_valid"][1].any()
    assert np.isnan(output["world_joints"][1]).all()


@pytest.mark.parametrize(
    "status,scale_id",
    [
        ("relative", "common"),
        ("metric_calibrated", "common"),
        ("metric_estimated", "unrelated"),
        ("metric_estimated", None),
    ],
)
def test_scale_mismatch_refuses_world_fusion_but_keeps_57d(status, scale_id):
    cam, hand = camera(), hands(scale_status=status, scale_id=scale_id)
    with pytest.raises(ScaleMismatchError):
        fuse_world_hands(cam, hand)
    output = export_57d(cam, hand)
    assert not output["scale_compatible"].item()
    assert np.isfinite(output["features_57d"]).all()
    assert not output["world_valid"].any()
    assert output["world_unit"].item() == "unavailable"


def test_common_relative_unit_is_labelled_and_not_reported_as_meters():
    cam = camera(scale_status="relative", scale_id="normalization_v1")
    hand = hands(scale_status="relative", scale_id="normalization_v1")
    cam.positions[:, 0] = [5, 6, 7]
    hand.joints_camera[:, :, :, 0] = 2
    output = export_57d(cam, hand)
    assert output["world_unit"].item() == "shared_relative_unit"
    np.testing.assert_allclose(output["world_joints"][2, 0, 0], [4, 0, 0])


def test_world_fusion_uses_rotation_and_translation():
    cam, hand = camera(), hands()
    cam.rotations[:] = RZ
    cam.positions[:] = [10, 20, 30]
    hand.joints_camera[:] = [1, 0, 0]
    fused, valid = fuse_world_hands(cam, hand)
    np.testing.assert_allclose(fused[0, 0, 0], [10, 21, 30])
    assert valid.all()


def test_rejects_tiny_timestamp_difference_without_interpolation():
    cam, hand = camera(), hands()
    hand.timestamps_s[1] += 1e-12
    with pytest.raises(GeometryError, match="精确匹配"):
        export_57d(cam, hand)


@pytest.mark.parametrize("rotation", [np.diag([-1.0, 1.0, 1.0]), np.diag([1.0, 1.0, 2.0])])
def test_rejects_reflections_and_nonorthogonal_rotations(rotation):
    cam, hand = camera(), hands()
    cam.rotations[0] = rotation
    with pytest.raises(GeometryError):
        cam.validate()
    hand.wrist_rotations_camera[0, 0] = rotation
    with pytest.raises(GeometryError):
        hand.validate()


def test_rejects_boolean_coercion_and_disjoint_segment_reuse():
    cam = camera()
    cam.valid = np.array([1, 1, 0])
    with pytest.raises(GeometryError, match="布尔"):
        cam.validate()
    cam.valid = np.ones(3, bool)
    cam.segment_ids = np.array([1, 2, 1])
    with pytest.raises(GeometryError, match="不连续"):
        cam.validate()


def test_npz_round_trip_preserves_mano_and_raw_arrays(tmp_path):
    cam, hand = camera(), hands()
    cam.extras["input_intrinsics"] = np.eye(3)
    hand.extras["mano_betas"] = np.arange(20).reshape(2, 10)
    hand.extras["raw/joints"] = hand.joints_camera.copy()
    hand.extras["model_version"] = np.array("测试版本")
    camera_path = save_camera_track(tmp_path / "camera.attempt-1", cam)
    hand_path = save_hand_track(tmp_path / "hands.npz", hand)
    assert camera_path.exists() and not camera_path.with_suffix(".npz").exists()
    read_camera, read_hands = load_camera_track(camera_path), load_hand_track(hand_path)
    np.testing.assert_array_equal(read_camera.extras["input_intrinsics"], np.eye(3))
    for key, value in hand.extras.items():
        np.testing.assert_array_equal(read_hands.extras[key], value)
    assert read_hands.scale_id == "common"
    with pytest.raises(GeometryError, match="类型"):
        load_camera_track(hand_path)


def test_npz_rejects_unsafe_pickle_objects(tmp_path):
    hand = hands()
    hand.extras["bad"] = np.array([{"nested": 1}], dtype=object)
    with pytest.raises(GeometryError, match="对象数组"):
        save_hand_track(tmp_path / "hands.npz", hand)


def test_quality_ignores_camera_segment_jump_and_missing_hand():
    cam, hand = camera(4), hands(4)
    cam.positions[:, 0] = [0, 1, 1000, 1001]
    cam.segment_ids = np.array([0, 0, 1, 1])
    hand.valid[1, 0] = False
    hand.inferred[2, 0] = True
    summary = quality_summary(cam, hand)
    assert summary["camera"]["speed_p95_units_per_s"] == 1
    assert summary["camera"]["adjacent_valid_pairs"] == 2
    assert summary["hands"]["left"]["coverage"] == 0.75
    assert summary["hands"]["left"]["inferred_fraction"] == pytest.approx(1 / 3)
    json.dumps(summary, allow_nan=False)


def test_empty_tracks_are_well_defined():
    cam, hand = camera(0), hands(0)
    output = export_57d(cam, hand)
    assert output["features_57d"].shape == (0, 57)
    assert quality_summary(cam, hand)["camera"]["coverage"] == 0


def test_trajectory_ate_and_rpe_keep_scale_error():
    reference, prediction = camera(4), camera(4)
    reference.positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    prediction.positions = reference.positions * 2
    metrics = trajectory_errors(prediction, reference, rigid_align=True)
    assert metrics["ate_rmse"] == pytest.approx(np.sqrt(0.5))
    assert metrics["rpe_translation_rmse"] == pytest.approx(1)
    assert metrics["rpe_rotation_rmse_deg"] == pytest.approx(0)


def test_trajectory_rigid_alignment_recovers_coordinate_change():
    reference, prediction = camera(4), camera(4)
    reference.positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    prediction.positions = reference.positions @ RZ.T + [4, 5, 6]
    prediction.rotations[:] = RZ
    metrics = trajectory_errors(prediction, reference, rigid_align=True)
    assert metrics["ate_rmse"] == pytest.approx(0, abs=1e-10)
    assert metrics["orientation_rmse_deg"] == pytest.approx(0, abs=1e-6)
    assert metrics["rpe_translation_rmse"] == pytest.approx(0, abs=1e-10)


def test_trajectory_refuses_unrelated_relative_units():
    with pytest.raises(ScaleMismatchError):
        trajectory_errors(camera(scale_status="relative"), camera())


def test_parquet_has_dimensions_masks_and_provenance(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    cam, hand = camera(), hands()
    hand.valid[1, 0] = False
    path = write_57d_parquet(
        tmp_path / "annotations.parquet", export_57d(cam, hand), metadata={"model": "fixture"}
    )
    table = pq.read_table(path)
    assert table.num_rows == 3
    assert table.schema.field("features_57d").type.list_size == 57
    assert table["valid"][1].as_py() == [True, False, True]
    assert np.isnan(table["features_57d"][1].as_py()[9])
    info = json.loads(table.schema.metadata[b"ego.geometry"])
    assert info["provenance"]["model"] == "fixture"
    assert info["shapes"]["world_joints"] == [2, 21, 3]
    assert info["scales"]["camera_scale_status"] == "metric_estimated"
