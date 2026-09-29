from __future__ import annotations

import json

import numpy as np
import pytest

from ego_pipeline.backends.common import BackendError
from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import export_57d, load_hand_track, rotation_6d
from ego_pipeline.importers.egosmith import (
    POSE_LAYOUT,
    SOURCE_ENUM,
    axis_angle_to_matrix,
    import_consolidated,
    import_handpose57,
    load_egosmith_camera,
    save_import,
)


def publication(tmp_path, *, partial=False):
    root = tmp_path / "source57"
    root.mkdir()
    n = 3
    times = np.array([0.0, 0.03, 0.08])
    rotations = axis_angle_to_matrix(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, -0.1, 0.3]]))
    joints = np.zeros((2, n, 21, 3), np.float32)
    offsets = np.arange(63).reshape(21, 3) / 500
    for side in range(2):
        joints[side] = np.einsum("tij,kj->tki", rotations, offsets) + np.array([side * 0.2, 0.1, 1.0])
    poses = np.full((n, 57), np.nan, np.float32)
    poses[:, :3] = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0]])
    poses[:, 3:9] = rotation_6d(rotations)
    valid = np.ones((n, 2), dtype=bool)
    valid[1, 0] = False
    for side, offset in enumerate((9, 33)):
        poses[:, offset : offset + 3] = joints[side, :, 0]
        poses[:, offset + 3 : offset + 9] = rotation_6d(rotations)
        tips = joints[side][:, [4, 8, 12, 16, 20]] - joints[side, :, 0, None]
        poses[:, offset + 9 : offset + 24] = np.einsum("nki,nij->nkj", tips, rotations).reshape(n, 15)
        poses[~valid[:, side], offset : offset + 24] = np.nan
        joints[side, ~valid[:, side]] = np.nan
    camera_valid = np.ones(n, dtype=bool)
    if partial:
        camera_valid[2] = False
        poses[2, :9] = np.nan
    np.savez(
        root / "handpose57.npz",
        poses=poses,
        joints_camera=joints,
        hand_valid=valid,
        camera_valid=camera_valid,
        frame_index=np.arange(n),
        timestamp_sec=times,
        source_timestamp_sec=times + 12.3,
        source=np.where(valid, 1, 2).astype(np.uint8),
        track_id=np.full((n, 2), "tracked"),
        intrinsics=np.array([500, 500, 50, 50]),
    )
    metadata = {
        "schema": "handpose57_v1",
        "units": "meters_model_estimated",
        "hand_order": ["left", "right"],
        "pose_layout": POSE_LAYOUT,
        "source_enum": SOURCE_ENUM,
        "infiller_used": False,
        "rotation6_convention": "matrix first two columns: R00,R10,R20,R01,R11,R21",
        "source_start_sec": 12.3,
        "timestamp_mapping": {"origin": "source_pts"},
    }
    (root / "metadata.json").write_text(json.dumps(metadata))
    (root / "validation.json").write_text(
        json.dumps(
            {"schema": "handpose57_v1", "integrity_valid": True, "passed": not partial, "partial": partial}
        )
    )
    rehash(root)
    return root, poses


def rehash(root):
    files = {
        name: file_digest(root / name) for name in ("handpose57.npz", "metadata.json", "validation.json")
    }
    (root / "manifest.json").write_text(json.dumps({"schema": "handpose57_v1", "files": files}))


def test_57_import_reorders_features_preserves_pts_and_raw_joint_wrist(tmp_path):
    source, original = publication(tmp_path)
    camera, hands = import_handpose57(source)
    assert camera.timestamps_s.tolist() == [12.3, 12.33, 12.38]
    assert camera.scale_status == hands.scale_status == "metric_estimated"
    assert camera.scale_id is None and hands.scale_id is None
    assert hands.valid.tolist() == [[True, True], [False, True], [True, True]]
    assert not hands.inferred.any()
    values = export_57d(camera, hands)
    np.testing.assert_allclose(values["features_57d"][:, 9:24], original[:, 18:33], atol=1e-7)
    np.testing.assert_allclose(values["features_57d"][:, 24:27], original[:, 9:12], atol=1e-7)
    assert not values["scale_compatible"]
    result = save_import(tmp_path / "converted", camera, hands)
    imported = load_hand_track(result["hands"])
    np.testing.assert_array_equal(imported.timestamps_s, camera.timestamps_s)
    assert list(source.glob("camera.npz")) == []


def test_57_partial_and_timestamp_mismatch(tmp_path):
    source, _ = publication(tmp_path, partial=True)
    camera, _ = import_handpose57(source, timestamp_field="timestamp_sec")
    assert camera.valid.tolist() == [True, True, False]
    assert np.isnan(camera.positions[-1]).all()
    with pytest.raises(BackendError, match="任务索引"):
        import_handpose57(source, expected_timestamps=[0, 0.03, 0.08])


def test_57_rejects_modified_publication_and_fps_derived_time(tmp_path):
    source, _ = publication(tmp_path)
    (source / "metadata.json").write_text("{}")
    with pytest.raises(BackendError, match="SHA256"):
        import_handpose57(source)
    rehash(source)
    with pytest.raises(BackendError, match="schema"):
        import_handpose57(source)


def test_57_rejects_fps_derived_origin(tmp_path):
    source, _ = publication(tmp_path)
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["timestamp_mapping"]["origin"] = "fps_derived"
    (source / "metadata.json").write_text(json.dumps(metadata))
    rehash(source)
    with pytest.raises(BackendError, match="FPS"):
        import_handpose57(source)


def consolidated(tmp_path, *, with_source=True):
    n = 3
    scale = 2.0
    traj = np.array(
        [[1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, np.sqrt(0.5), np.sqrt(0.5)], [3, 0, 0, 0, 0, 0, 1]],
        dtype=float,
    )
    slam_path = tmp_path / "slam.npz"
    np.savez(
        slam_path, traj=traj, scale=scale, tstamp=np.array([0, 2]), img_focal=500.0, img_center=[50.0, 50.0]
    )
    params = {
        "schema": np.array("hawor_result_v1"),
        "pred_trans": np.zeros((2, n, 3)),
        "pred_rot": np.zeros((2, n, 3)),
        "pred_hand_pose": np.zeros((2, n, 45)),
        "pred_betas": np.zeros((2, n, 10)),
        "pred_valid": np.array([[True, False, True], [True, True, True]]),
    }
    if with_source:
        params["hand_source_mask"] = np.array([[1, 0, 2], [1, 1, 1]], dtype=np.uint8)
        params["pose_provenance"] = np.array("source_marked")
    result = tmp_path / "result.npz"
    np.savez(result, **params)
    return result, slam_path, np.array([10.0, 10.035, 10.08]), params


def test_consolidated_cpu_hook_world_inverse_scale_once_and_provenance(tmp_path):
    result, slam, times, _ = consolidated(tmp_path)
    calls = []

    def mano(side, trans, root, pose, betas):
        calls.append((side, len(trans)))
        joints = np.tile(np.array([2.0, 1.0, 1.0]), (len(trans), 21, 1))
        joints[:, 1:, 0] += 0.03
        return joints

    camera, hands = import_consolidated(result, slam, times, mano_runner=mano, batch_size=1)
    np.testing.assert_array_equal(camera.positions[:, 0], [2, 4, 6])
    np.testing.assert_allclose(hands.joints_camera[0, 0, 0], [0, 1, 1])
    np.testing.assert_allclose(hands.joints_camera[1, 1, 0], [1, 2, 1], atol=1e-12)
    assert hands.inferred.tolist() == [[False, False], [False, False], [True, False]]
    assert calls == [(0, 1), (0, 1), (1, 1), (1, 1), (1, 1)]
    assert camera.scale_id is None and hands.scale_id is None
    assert hands.extras["pred_hand_pose"].shape == (3, 2, 45)


def test_unknown_infiller_provenance_never_silently_becomes_observed(tmp_path):
    result, slam, times, _ = consolidated(tmp_path, with_source=False)
    with pytest.raises(BackendError, match="补全来源"):
        import_consolidated(result, slam, times, mano_runner=lambda *args: None)
    camera, hands = import_consolidated(
        result,
        slam,
        times,
        unknown_provenance="mark_inferred",
        mano_runner=lambda side, trans, *args: np.tile(np.array([0.0, 0.0, 1.0]), (len(trans), 21, 1)),
    )
    np.testing.assert_array_equal(hands.inferred, hands.valid)
    np.testing.assert_array_equal(hands.extras["provenance_unknown"], hands.valid)


def test_slam_dense_rows_and_sparse_keyframe_metadata_are_distinct(tmp_path):
    _, path, times, _ = consolidated(tmp_path)
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    permutation = [2, 0, 1]
    arrays["traj"] = arrays["traj"][permutation]
    arrays["tstamp"] = np.array(permutation)
    np.savez(path, **arrays)
    camera = load_egosmith_camera(path, times)
    np.testing.assert_array_equal(camera.positions[:, 0], [2, 4, 6])
    arrays["tstamp"] = np.array([0, 0, 1])
    np.savez(path, **arrays)
    with pytest.raises(BackendError, match="重复"):
        load_egosmith_camera(path, times)


def test_axis_angle_small_and_pi_angles_are_proper():
    matrices = axis_angle_to_matrix(np.array([[0, 0, 0], [1e-12, 0, 0], [0, 0, np.pi]]))
    np.testing.assert_allclose(matrices[0], np.eye(3))
    np.testing.assert_allclose(np.linalg.det(matrices), 1, atol=1e-12)
    np.testing.assert_allclose(matrices[2], np.diag([-1.0, -1.0, 1.0]), atol=1e-12)
