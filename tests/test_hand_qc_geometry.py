"""几何回放以快照为准，距离不受不可用世界尺度或相机跟踪影响。"""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import CameraTrack, HandTrack, save_camera_track, save_hand_track
from ego_pipeline.hand_qc.geometry_view import enrich_frames
from ego_pipeline.hand_qc.storage import init_db, iter_frames, write_frames


def hand_track(times=(0.0, 0.1, 0.2), *, scale="metric_estimated", scale_id=None):
    n = len(times)
    joints = np.zeros((n, 2, 21, 3))
    joints[:, 0, :, :] = [3.0, 0.0, 4.0]
    joints[:, 1, :, :] = [0.0, 0.0, 4.0]
    joints[:, :, 1:, 1] = np.arange(1, 21) * 0.01
    return HandTrack(
        np.asarray(times),
        joints,
        np.tile(np.eye(3), (n, 2, 1, 1)),
        np.ones((n, 2), bool),
        np.zeros((n, 2), bool),
        scale,
        scale_id,
    )


def frame_rows(track, offset=0):
    return [
        {
            "frame_index": i,
            "source_frame_index": i + offset,
            "timestamp_s": float(t),
            "end_s": float(track.timestamps_s[i + 1]) if i + 1 < len(track.timestamps_s) else float(t) + 0.1,
            "hands": [
                {
                    "side": ("left", "right")[h],
                    "metrics": {},
                    "valid": bool(track.valid[i, h]),
                    "inferred": bool(track.inferred[i, h]),
                    "segment_id": 0,
                }
                for h in range(2)
            ],
        }
        for i, t in enumerate(track.timestamps_s)
    ]


def camera_track(track, *, scale="metric_estimated", scale_id=None):
    n = len(track.timestamps_s)
    return CameraTrack(
        track.timestamps_s,
        np.column_stack((10 + np.arange(n), np.ones(n) * 2, np.zeros(n))),
        np.tile(Rotation.from_euler("z", 90, degrees=True).as_matrix(), (n, 1, 1)),
        np.ones(n, bool),
        np.zeros(n, dtype=np.int64),
        scale,
        scale_id,
    )


def snapshot(tmp_path, entries):
    """entries: (source_id,track,optional-source,video-sha,hands-sha)。"""
    reports = {}
    init_db(tmp_path / "frames.sqlite")
    for sid, track, source, video_sha, hands_sha in entries:
        source = {"id": sid, **source}
        frames = frame_rows(track, source.get("clip", {}).get("frame_start", 0))
        meta = enrich_frames(source, track, frames, {"max_gap_s": 0.2})
        reports[sid] = {
            "source_id": sid,
            "source": source,
            "geometry": meta,
            "source_fingerprints": {"video_path": {"sha256": video_sha}, "hands_path": {"sha256": hands_sha}},
        }
        write_frames(tmp_path, sid, frames)
    return reports


def test_distances_do_not_depend_on_camera_or_fusion(tmp_path):
    track = hand_track()
    camera = camera_track(track, scale="relative")
    camera.valid[1] = False
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(path)}, track, rows, {})
    assert meta["capabilities"] == {
        "camera_pose": True,
        "world_fusion": False,
        "raw_comparison": False,
        "distance_statistics": True,
    }
    assert rows[1]["geometry"]["camera"]["valid"] is False
    assert rows[1]["geometry"]["distances"] == {"camera_left": 5.0, "camera_right": 4.0, "left_right": 3.0}
    assert rows[1]["geometry"]["world_joints"] is None
    assert meta["camera_scale"]["unit"] == "relative_unit"
    assert meta["hand_scale"]["unit"] == "m"
    json.dumps(rows, allow_nan=False)


def test_fusion_rebases_camera_rotation_and_points_together(tmp_path):
    track = hand_track(scale_id="rig-one")
    camera = camera_track(track, scale_id="rig-one")
    camera.segment_ids[2] = 1
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(path)}, track, rows, {})
    assert meta["capabilities"]["world_fusion"] is True
    np.testing.assert_allclose(rows[0]["geometry"]["camera"]["position"], [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rows[0]["geometry"]["camera"]["rotation"], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rows[1]["geometry"]["camera"]["position"], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(rows[1]["geometry"]["world_joints"][0][0], [3, -1, 4], atol=1e-12)
    np.testing.assert_allclose(rows[2]["geometry"]["camera"]["position"], [0, 0, 0], atol=1e-12)
    assert rows[2]["geometry"]["camera"]["speed"] is None
    assert rows[2]["geometry"]["motion"]["left_world_speed"] is None
    assert [s["origin_frame_index"] for s in meta["segments"]] == [0, 2]


def test_first_valid_frame_is_recorded_as_origin(tmp_path):
    track = hand_track()
    camera = camera_track(track)
    camera.valid[0] = False
    camera.positions[0] = np.nan
    camera.rotations[0] = np.nan
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track, offset=20)
    meta = enrich_frames({"camera_path": str(path)}, track, rows, {})
    assert meta["segments"][0] == {
        "segment_id": 0,
        "origin_frame_index": 1,
        "origin_source_frame_index": 21,
        "origin_timestamp_s": 0.1,
    }
    np.testing.assert_allclose(rows[1]["geometry"]["camera"]["position"], [0, 0, 0])


def test_euler_singularity_and_rotation_speed_use_so3(tmp_path):
    track = hand_track()
    camera = camera_track(track)
    camera.rotations = Rotation.from_euler("y", np.array([[0], [90], [100]]), degrees=True).as_matrix()
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    enrich_frames({"camera_path": str(path)}, track, rows, {})
    assert rows[1]["geometry"]["camera"]["euler_singular"] is True
    assert rows[1]["geometry"]["camera"]["angular_speed_deg_s"] == pytest.approx(900)
    assert rows[2]["geometry"]["camera"]["angular_speed_deg_s"] == pytest.approx(100)


def test_camera_motion_breaks_at_declared_cuts_even_with_one_camera_segment(tmp_path):
    track = hand_track()
    camera = camera_track(track)
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    enrich_frames({"camera_path": str(path), "break_frames": [1]}, track, rows, {})
    assert rows[1]["geometry"]["camera"]["break_before"] is True
    assert rows[1]["geometry"]["camera"]["speed"] is None
    assert rows[1]["geometry"]["motion"]["left_speed"] is None
    assert rows[2]["geometry"]["camera"]["break_before"] is False
    assert rows[2]["geometry"]["camera"]["speed"] == pytest.approx(10)


def test_optional_files_fail_independently_and_preserve_current_geometry(tmp_path):
    track = hand_track()
    wrong = camera_track(hand_track([0, 0.2, 0.4]))
    camera = save_camera_track(tmp_path / "camera.npz", wrong)
    rows = frame_rows(track)
    meta = enrich_frames(
        {"camera_path": str(camera), "raw_hands_path": str(tmp_path / "missing.npz")}, track, rows, {}
    )
    assert len(meta["errors"]) == 2
    assert meta["capabilities"]["distance_statistics"] is True
    assert not meta["capabilities"]["camera_pose"]
    assert not meta["capabilities"]["raw_comparison"]
    assert rows[0]["geometry"]["distances"]["camera_left"] == 5
    bad = tmp_path / "corrupt.npz"
    bad.write_bytes(b"PK\x03\x04bad")
    meta = enrich_frames({"camera_path": str(bad)}, track, frame_rows(track), {})
    assert meta["capabilities"]["camera_pose"] is False


def test_raw_snapshot_uses_its_own_joints_and_validity(tmp_path):
    current, raw = hand_track(), hand_track()
    current.extras["hand_temporal_applied"] = np.array(True)
    raw.joints_camera[:, 0, :, 0] = 0
    raw.valid[1, 0] = False
    raw_path = save_hand_track(tmp_path / "raw.npz", raw)
    rows = frame_rows(current)
    meta = enrich_frames({"raw_hands_path": str(raw_path)}, current, rows, {})
    assert meta["variant"] == "filtered"
    assert meta["raw_hand_scale"] == meta["hand_scale"]
    assert rows[0]["geometry"]["distances"]["camera_left"] == 5
    assert rows[0]["geometry"]["raw"]["distances"]["camera_left"] == 4
    assert rows[1]["geometry"]["raw"]["joints_camera"][0] is None


def test_hand_speeds_do_not_cross_invalid_inferred_gaps_or_breaks():
    track = hand_track([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 0.9, 1.0])
    track.joints_camera += np.asarray(track.timestamps_s)[:, None, None, None] * np.array([1, 0, 0])
    track.valid[2, 0] = False
    track.inferred[4:6, 0] = True
    rows = frame_rows(track)
    rows[8]["hands"][0]["segment_id"] = 2
    enrich_frames({"break_frames": [7]}, track, rows, {})
    assert rows[1]["geometry"]["motion"]["left_speed"] == pytest.approx(1)
    assert all(rows[i]["geometry"]["motion"]["left_speed"] is None for i in (0, 2, 3, 4, 6, 7, 8))
    assert rows[5]["geometry"]["motion"]["left_speed"] == pytest.approx(1)


def test_unknown_processing_history_does_not_claim_raw_variant(tmp_path):
    track = hand_track()
    rows = frame_rows(track)
    assert enrich_frames({}, track, rows, {})["variant"] == "unspecified"
    assert enrich_frames({"hand_variant": "raw"}, track, rows, {})["variant"] == "raw"
    track.extras["hand_temporal_applied"] = np.array(False)
    assert enrich_frames({}, track, rows, {})["variant"] == "raw"
    track.extras["hand_temporal_applied"] = np.array(True)
    assert enrich_frames({}, track, rows, {})["variant"] == "filtered"


def test_model_diagnostics_keep_units_and_missing_values_and_camera_coverage(tmp_path):
    track = hand_track()
    track.extras["projection_rmse_px"] = np.array([[1.0, np.nan], [2.0, 3.0], [np.nan, np.nan]])
    track.extras["detection_score"] = np.array([[0.8, 0.9], [0.7, 0.6], [0.5, 0.4]])
    camera = camera_track(track)
    camera.valid[1] = False
    camera.extras["tracking_confidence_available"] = np.array(False)
    camera_path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(camera_path)}, track, rows, {})
    assert rows[0]["geometry"]["diagnostics"]["projection_rmse_px"] == [1.0, None]
    assert rows[0]["geometry"]["diagnostics"]["detection_score"] == [0.8, 0.9]
    assert meta["diagnostic_sources"]["projection_rmse_px"]["unit"] == "px"
    assert meta["diagnostic_sources"]["detection_score"]["available"] is True
    assert meta["camera_coverage"]["valid_frames"] == 2
    assert meta["camera_coverage"]["coverage"] == pytest.approx(2 / 3)
    assert meta["camera_coverage"]["segment_count"] == 1
    assert not meta["camera_coverage"]["tracking_confidence_available"]
    json.dumps(rows, allow_nan=False)


def test_frame_snapshot_preserves_inferred_and_null_geometry_without_source_reread(tmp_path):
    track = hand_track()
    track.inferred[1, 0] = True
    track.valid[2, 1] = False
    reports = snapshot(tmp_path, [("source", track, {}, "video", "hands")])
    reports["source"]["source"]["hands_path"] = "/not-readable"
    rows = list(iter_frames(tmp_path, "source"))
    assert len(rows) == 3
    assert rows[1]["hands"][0]["inferred"] is True
    assert rows[2]["geometry"]["joints_camera"][1] is None
    assert rows[2]["geometry"]["distances"]["camera_right"] is None
    assert rows[2]["geometry"]["distances"]["camera_left"] == 5.0


def test_optional_raw_geometry_never_uses_filtered_values(tmp_path):
    raw, current = hand_track(), hand_track()
    current.joints_camera[:, 0, :, 0] = 0
    current.extras["hand_temporal_applied"] = np.array(True)
    raw_path = save_hand_track(tmp_path / "raw.npz", raw)
    snapshot(tmp_path, [("source", current, {"raw_hands_path": str(raw_path)}, "video", "hands")])
    rows = list(iter_frames(tmp_path, "source"))
    assert rows[0]["geometry"]["distances"]["camera_left"] == 4.0
    assert rows[0]["geometry"]["raw"]["distances"]["camera_left"] == 5.0
