"""几何回放以快照为准，距离不受不可用世界尺度或相机跟踪影响。"""

import copy
import csv
import io
import json
import sqlite3

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import CameraTrack, HandTrack, save_camera_track, save_hand_track
from ego_pipeline.hand_qc.geometry_view import (
    enrich_frames,
    geometry_csv,
    geometry_samples,
    geometry_statistics,
)


def hand_track(times=(0., .1, .2), *, scale="metric_estimated", scale_id=None):
    n = len(times)
    joints = np.zeros((n, 2, 21, 3))
    joints[:, 0, :, :] = [3., 0., 4.]
    joints[:, 1, :, :] = [0., 0., 4.]
    joints[:, :, 1:, 1] = np.arange(1, 21) * .01
    return HandTrack(np.asarray(times), joints, np.tile(np.eye(3), (n, 2, 1, 1)),
                     np.ones((n, 2), bool), np.zeros((n, 2), bool), scale, scale_id)


def frame_rows(track, offset=0):
    return [{"frame_index": i, "source_frame_index": i + offset, "timestamp_s": float(t),
             "hands": [{"valid": bool(track.valid[i, h]), "inferred": bool(track.inferred[i, h]),
                        "segment_id": 0} for h in range(2)]}
            for i, t in enumerate(track.timestamps_s)]


def camera_track(track, *, scale="metric_estimated", scale_id=None):
    n = len(track.timestamps_s)
    return CameraTrack(track.timestamps_s, np.column_stack((10 + np.arange(n), np.ones(n) * 2, np.zeros(n))),
                       np.tile(Rotation.from_euler("z", 90, degrees=True).as_matrix(), (n, 1, 1)),
                       np.ones(n, bool), np.zeros(n, dtype=np.int64), scale, scale_id)


def snapshot(tmp_path, entries):
    """entries: (source_id,track,optional-source,video-sha,hands-sha)。"""
    reports = {}
    with sqlite3.connect(tmp_path / "frames.sqlite") as db:
        db.execute("CREATE TABLE frames(source_id TEXT,frame_index INTEGER,timestamp_s REAL,payload TEXT)")
        for sid, track, source, video_sha, hands_sha in entries:
            source = {"id": sid, **source}
            frames = frame_rows(track, source.get("clip", {}).get("frame_start", 0))
            meta = enrich_frames(source, track, frames, {"max_gap_s": .2})
            report = {"source_id": sid, "source": source, "geometry": meta,
                      "source_fingerprints": {"video_path": {"sha256": video_sha}, "hands_path": {"sha256": hands_sha}}}
            reports[sid] = report
            db.executemany("INSERT INTO frames VALUES(?,?,?,?)",
                           [(sid, r["frame_index"], r["timestamp_s"], json.dumps(r, allow_nan=False)) for r in frames])
    return reports


def test_distances_do_not_depend_on_camera_or_fusion(tmp_path):
    track = hand_track()
    camera = camera_track(track, scale="relative")
    camera.valid[1] = False
    path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(path)}, track, rows, {})
    assert meta["capabilities"] == {"camera_pose": True, "world_fusion": False,
                                    "raw_comparison": False, "distance_statistics": True}
    assert rows[1]["geometry"]["camera"]["valid"] is False
    assert rows[1]["geometry"]["distances"] == {"camera_left": 5., "camera_right": 4., "left_right": 3.}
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
    assert meta["segments"][0] == {"segment_id": 0, "origin_frame_index": 1,
                                     "origin_source_frame_index": 21, "origin_timestamp_s": .1}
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
    wrong = camera_track(hand_track([0, .2, .4]))
    camera = save_camera_track(tmp_path / "camera.npz", wrong)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(camera), "raw_hands_path": str(tmp_path / "missing.npz")}, track, rows, {})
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
    track = hand_track([0, .1, .2, .3, .4, .5, .8, .9, 1.])
    track.joints_camera += np.asarray(track.timestamps_s)[:, None, None, None] * np.array([1, 0, 0])
    track.valid[2, 0] = False
    track.inferred[4:6, 0] = True
    rows = frame_rows(track)
    rows[8]["hands"][0]["segment_id"] = 2
    enrich_frames({"break_frames": [7]}, track, rows, {})
    assert rows[1]["geometry"]["motion"]["left_speed"] == pytest.approx(1)
    assert all(rows[i]["geometry"]["motion"]["left_speed"] is None for i in (0, 2, 3, 4, 6, 7, 8))
    assert rows[5]["geometry"]["motion"]["left_speed"] == pytest.approx(1)


def test_statistics_population_units_extrema_histogram_and_snapshot_only(tmp_path):
    track = hand_track()
    track.inferred[1, 0] = True
    track.valid[2, 1] = False
    reports = snapshot(tmp_path, [("source", track, {}, "video", "hands")])
    stats = geometry_statistics(tmp_path, reports, bins=4)
    left = stats["groups"][0]["metrics"]["camera_left"]
    assert left["count"] == 2 and left["inferred_frames"] == 1
    assert left["min"] == left["max"] == 5
    assert left["std"] == 0
    assert left["p5"] == left["p50"] == left["p95"] == left["p99"] == 5
    assert left["p05"] == left["p5"] and left["median"] == left["p50"]
    assert sum(left["histogram"]["counts"]) == left["count"]
    assert left["min_sample"]["source_frame_index"] == 0
    assert stats["groups"][0]["metrics"]["left_right"]["count"] == 1
    all_values = geometry_statistics(tmp_path, reports, population="all")
    assert all_values["groups"][0]["metrics"]["camera_left"]["count"] == 3
    # 统计不读取视频或npz，输入路径消失/被改动也只能用不可变快照。
    reports["source"]["source"]["hands_path"] = "/missing-file"
    assert geometry_statistics(tmp_path, reports)["groups"][0]["metrics"]["camera_left"]["count"] == 2


def test_invalid_all_empty_stats_have_null_extrema(tmp_path):
    track = hand_track()
    track.valid[:] = False
    track.joints_camera[:] = np.nan
    reports = snapshot(tmp_path, [("s", track, {}, "video", "hands")])
    value = geometry_statistics(tmp_path, reports)["groups"][0]["metrics"]["camera_left"]
    assert value["count"] == 0 and value["min"] is None and value["max"] is None
    assert all(value[key] is None for key in ("std", "p5", "p50", "p95", "p99"))
    assert value["histogram"] == {"edges": [], "counts": []}


def test_relative_scale_ids_and_metric_grades_never_mix(tmp_path):
    entries = [(sid, hand_track(scale=status, scale_id=scale_id), {}, sid, sid)
               for sid, status, scale_id in [("a", "relative", "one"), ("b", "relative", "two"),
                                             ("c", "relative", None), ("d", "relative", None),
                                             ("e", "metric_estimated", None), ("f", "metric_calibrated", None)]]
    reports = snapshot(tmp_path, entries)
    groups = geometry_statistics(tmp_path, reports)["groups"]
    assert len(groups) == 6
    assert all(len(g["source_ids"]) == 1 for g in groups)


def test_exact_duplicate_references_deduplicate_and_overlap_versions_block_group(tmp_path):
    track = hand_track()
    reports = snapshot(tmp_path, [("a", track, {}, "same-video", "same-hands"),
                                  ("b", track, {}, "same-video", "different-clip-file")])
    stats = geometry_statistics(tmp_path, reports)
    group = stats["groups"][0]
    assert group["metrics"]["camera_left"]["count"] == 3
    assert group["duplicate_frame_references"] == 3
    assert stats["conflicts"] == []
    # 不同NPZ文件相同源帧数值相同仍去重；只有实际帧数值不同才阻止组合计。
    with sqlite3.connect(tmp_path / "frames.sqlite") as db:
        for index, payload in db.execute("SELECT frame_index,payload FROM frames WHERE source_id='b'").fetchall():
            frame = json.loads(payload)
            frame["geometry"]["joints_camera"][0][0][0] += .1
            db.execute("UPDATE frames SET payload=? WHERE source_id='b' AND frame_index=?",
                       (json.dumps(frame), index))
    stats = geometry_statistics(tmp_path, reports)
    assert stats["status"] == "conflict"
    assert len(stats["conflicts"]) == 3
    assert stats["groups"][0]["metrics"]["camera_left"]["count"] == 0
    assert stats["per_source"][0]["metrics"]["camera_left"]["count"] == 3
    assert geometry_samples(tmp_path, reports)["total"] == 0
    with pytest.raises(ValueError, match="重叠"):
        geometry_csv(tmp_path, reports)
    assert len(list(csv.DictReader(io.StringIO(geometry_csv(tmp_path, reports, source_id="a"))))) == 9


def test_samples_stable_pagination_range_group_and_csv(tmp_path):
    track = hand_track()
    relative = hand_track(scale="relative", scale_id="independent")
    reports = snapshot(tmp_path, [("z", track, {}, "v1", "h1"), ("a", relative, {}, "v2", "h2")])
    groups = geometry_statistics(tmp_path, reports)["groups"]
    gid = next(g["group_id"] for g in groups if g["unit"] == "m")
    full = geometry_samples(tmp_path, reports, metric="camera_left", group_id=gid)
    page1 = geometry_samples(tmp_path, reports, metric="camera_left", group_id=gid, limit=2)
    page2 = geometry_samples(tmp_path, reports, metric="camera_left", group_id=gid, limit=2, offset=2)
    assert page1["records"] + page2["records"] == full["records"]
    assert page1["next_offset"] == 2 and page2["next_offset"] is None
    assert all(r["source_id"] == "z" and r["unit"] == "m" for r in full["records"])
    assert geometry_samples(tmp_path, reports, min_value=5.1)["total"] == 0
    assert geometry_samples(tmp_path, reports, max_value=4., metric="camera_right")["total"] == 6
    exported = list(csv.DictReader(io.StringIO(geometry_csv(tmp_path, reports, group_id=gid, metric="camera_left"))))
    assert len(exported) == 3 and all(r["unit"] == "m" for r in exported)
    with pytest.raises(ValueError):
        geometry_samples(tmp_path, reports, offset=-1)
    with pytest.raises(ValueError):
        geometry_samples(tmp_path, reports, min_value=float("nan"))


def test_raw_requests_never_silently_use_filtered_current(tmp_path):
    raw, current = hand_track(), hand_track()
    current.joints_camera[:, 0, :, 0] = 0
    current.extras["hand_temporal_applied"] = np.array(True)
    raw_path = save_hand_track(tmp_path / "raw.npz", raw)
    reports = snapshot(tmp_path, [("s", current, {"raw_hands_path": str(raw_path)}, "video", "hands")])
    assert geometry_statistics(tmp_path, reports)["groups"][0]["metrics"]["camera_left"]["max"] == 4
    assert geometry_statistics(tmp_path, reports, variant="raw")["groups"][0]["metrics"]["camera_left"]["max"] == 5
    with sqlite3.connect(tmp_path / "frames.sqlite") as db:
        for index, (payload,) in enumerate(db.execute("SELECT payload FROM frames ORDER BY frame_index").fetchall()):
            value = json.loads(payload)
            value["geometry"]["raw"] = None
            db.execute("UPDATE frames SET payload=? WHERE frame_index=?", (json.dumps(value), index))
    assert geometry_statistics(tmp_path, reports, variant="raw")["status"] == "unavailable"


def test_unknown_processing_history_does_not_claim_raw_variant(tmp_path):
    track = hand_track()
    rows = frame_rows(track)
    assert enrich_frames({}, track, rows, {})["variant"] == "unspecified"
    assert enrich_frames({"hand_variant": "raw"}, track, rows, {})["variant"] == "raw"
    track.extras["hand_temporal_applied"] = np.array(False)
    assert enrich_frames({}, track, rows, {})["variant"] == "raw"
    track.extras["hand_temporal_applied"] = np.array(True)
    assert enrich_frames({}, track, rows, {})["variant"] == "filtered"


def test_legacy_batch_explicitly_unavailable(tmp_path):
    track = hand_track()
    reports = snapshot(tmp_path, [("s", track, {}, "video", "hands")])
    legacy = copy.deepcopy(reports)
    legacy["s"].pop("geometry")
    assert geometry_statistics(tmp_path, legacy)["reason"] == "legacy_schema"
    assert geometry_samples(tmp_path, legacy)["reason"] == "legacy_schema"


def test_model_diagnostics_keep_units_and_missing_values_and_camera_coverage(tmp_path):
    track = hand_track()
    track.extras["projection_rmse_px"] = np.array([[1., np.nan], [2., 3.], [np.nan, np.nan]])
    track.extras["detection_score"] = np.array([[.8, .9], [.7, .6], [.5, .4]])
    camera = camera_track(track)
    camera.valid[1] = False
    camera.extras["tracking_confidence_available"] = np.array(False)
    camera_path = save_camera_track(tmp_path / "camera.npz", camera)
    rows = frame_rows(track)
    meta = enrich_frames({"camera_path": str(camera_path)}, track, rows, {})
    assert rows[0]["geometry"]["diagnostics"]["projection_rmse_px"] == [1., None]
    assert rows[0]["geometry"]["diagnostics"]["detection_score"] == [.8, .9]
    assert meta["diagnostic_sources"]["projection_rmse_px"]["unit"] == "px"
    assert meta["diagnostic_sources"]["detection_score"]["available"] is True
    assert meta["camera_coverage"]["valid_frames"] == 2
    assert meta["camera_coverage"]["coverage"] == pytest.approx(2 / 3)
    assert meta["camera_coverage"]["segment_count"] == 1
    assert not meta["camera_coverage"]["tracking_confidence_available"]
    json.dumps(rows, allow_nan=False)
