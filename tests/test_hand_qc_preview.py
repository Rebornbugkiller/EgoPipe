"""未完成后质检的几何只读预览：来源绑定、时间语义和有界缓存。"""

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_hand_qc import dataset

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.geometry import CameraTrack, save_camera_track, save_hand_track
from ego_pipeline.hand_qc import preview
from ego_pipeline.hand_qc.settings import validate
from ego_pipeline.store import write_json


@pytest.fixture
def batch(tmp_path):
    _, source, track = dataset(tmp_path / "input", n=8, vfr=True)
    track.valid[1, 1] = False
    track.inferred[3, 0] = True
    track.extras["hand_temporal_applied"] = np.asarray(True)
    save_hand_track(source["hands_path"], track)
    raw = copy.deepcopy(track)
    raw.joints_camera[..., 0] += 0.01
    source["raw_hands_path"] = str(save_hand_track(tmp_path / "input/raw.npz", raw))
    source["source_sha256"] = file_digest(source["video_path"])
    camera = CameraTrack(
        track.timestamps_s,
        np.zeros((8, 3)),
        np.tile(np.eye(3), (8, 1, 1)),
        np.ones(8, bool),
        np.zeros(8, dtype=np.int64),
    )
    source["camera_path"] = str(save_camera_track(tmp_path / "input/camera.npz", camera))
    root = tmp_path / "qc"
    snapshot = root / "hand-qc-runs" / "run-preview"
    snapshot.mkdir(parents=True)
    (snapshot / "frames.sqlite").write_bytes(b"must never open as sqlite")
    write_json(snapshot / "reports.json", [{"source_id": "checked", "status": "complete"}])
    write_json(snapshot / "config.json", validate())
    manifest = tmp_path / "manifest.jsonl"
    rows = [{**source, "id": name} for name in ("one", "two", "three")]

    def publish():
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sha = file_digest(manifest)
        write_json(
            snapshot / "provenance.json",
            {"run_id": snapshot.name, "manifest_sha256": sha, "config_sha256": digest(validate())},
        )
        write_json(
            root / "active-input.json",
            {"run_id": snapshot.name, "manifest_path": str(manifest), "manifest_sha256": sha},
        )

    publish()
    return root, snapshot, manifest, rows, track, publish


def test_listing_is_lazy_and_missing_or_other_active_binding_is_compatible(batch, monkeypatch):
    root, snapshot, _, rows, _, _ = batch
    helper = preview.AnnotationPreview(root)
    calls = []
    original = preview.file_digest

    def digest(path):
        calls.append(str(path))
        return original(path)

    monkeypatch.setattr(preview, "file_digest", digest)
    monkeypatch.setattr(preview, "load_hand_track", lambda *_: pytest.fail("list must not load tracks"))
    reports = helper.reports(snapshot)
    assert set(reports) == {row["id"] for row in rows}
    assert all(
        r["preview_only"]
        and r["read_only"]
        and r["status"] == "not_checked"
        and r["qc_state"] == "pending"
        and "calibrated" not in r
        and "events" not in r
        and r["source_fingerprints"] == {}
        for r in reports.values()
    )
    assert not any(path in calls for path in (rows[0]["video_path"], rows[0]["hands_path"]))
    write_json(root / "active-input.json", {"run_id": "other-run"})
    assert helper.reports(snapshot) == {}
    (root / "active-input.json").unlink()
    assert helper.reports(snapshot) == {}
    with pytest.raises(FileNotFoundError):
        helper.exact_frame(snapshot, "one", index=0)


def test_preview_preserves_geometry_vfr_masks_and_does_not_write_or_claim_qc(batch, monkeypatch):
    root, snapshot, _, _, track, _ = batch
    before = {str(f): file_digest(f) for f in root.rglob("*") if f.is_file()}
    monkeypatch.setattr("ego_pipeline.hand_qc.vision.inspect_video", lambda *_: pytest.fail("no image QC"))
    monkeypatch.setattr("sqlite3.connect", lambda *_args, **_kwargs: pytest.fail("no QC database access"))
    helper = preview.AnnotationPreview(root)
    report = helper.report(snapshot, "one")
    assert report["preview_only"] and report["read_only"] and "events" not in report
    assert report["vision"]["timeline_status"] == "not_checked"
    assert report["vision"]["probe_scope"] == "first_frame_only"
    assert report["vision"]["image_frames"] == report["vision"]["flow_pairs"] == 0
    assert report["vision"]["projection"]["enabled"]
    assert "颜色请见页面图例" in report["vision"]["projection"]["notice"]
    assert "绿色" not in report["vision"]["projection"]["notice"]
    assert report["capabilities"]["raw_comparison"] and report["capabilities"]["camera_pose"]
    assert not report["capabilities"]["distance_statistics"]
    assert report["source_fingerprints"]["video_path"]["sha256"] == file_digest(
        report["source"]["video_path"]
    )
    result = helper.frame_window(
        snapshot, "one", float(track.timestamps_s[0]), float(track.timestamps_s[-1]) + 0.2
    )
    frames = result["frames"]
    assert [row["timestamp_s"] for row in frames] == track.timestamps_s.tolist()
    assert all(row["image_status"] == "not_checked" for row in frames)
    assert all(h["flow_state"] == "not_checked" for row in frames for h in row["hands"])
    assert [[h["valid"] for h in row["hands"]] for row in frames] == track.valid.tolist()
    assert [[h["inferred"] for h in row["hands"]] for row in frames] == track.inferred.tolist()
    assert frames[0]["hands"][0]["projected"] is not None
    assert frames[1]["geometry"]["joints_camera"][1] is None
    assert frames[0]["geometry"]["raw"]["joints_camera"] != frames[0]["geometry"]["joints_camera"]
    assert (
        helper.exact_frame(snapshot, "one", timestamp=float(track.timestamps_s[2]) - 1e-8)["frame_index"] == 1
    )
    assert helper.exact_frame(snapshot, "one", timestamp=float(track.timestamps_s[2]))["frame_index"] == 2
    assert helper.statistics(snapshot)["status"] == "unavailable"
    assert before == {str(f): file_digest(f) for f in root.rglob("*") if f.is_file()}


def test_clip_offset_and_half_open_end_are_preserved(batch):
    root, snapshot, _, rows, track, publish = batch
    clip = {
        "coordinate_scope": "independent_clip",
        "frame_start": 100,
        "frame_end": 108,
        "start_s": float(track.timestamps_s[0]),
        "end_s": float(track.timestamps_s[-1]) + 0.13,
        "source_fingerprint": rows[0]["source_sha256"],
    }
    rows[0]["clip"] = clip
    publish()
    helper = preview.AnnotationPreview(root)
    assert helper.exact_frame(snapshot, "one", index=0)["source_frame_index"] == 100
    last = helper.exact_frame(snapshot, "one", timestamp=clip["end_s"] - 1e-9)
    assert last["source_frame_index"] == 107 and last["end_s"] == clip["end_s"]
    with pytest.raises(ValueError, match="范围"):
        helper.exact_frame(snapshot, "one", timestamp=clip["end_s"])


def test_explicit_preview_mapping_preserves_original_pts_and_media_pts(batch, tmp_path):
    root, snapshot, _, rows, track, publish = batch
    mapping = tmp_path / "mapping.npz"
    np.savez(
        mapping,
        source_timestamps_s=track.timestamps_s,
        preview_timestamps_s=track.timestamps_s + 10,
        source_frame_indices=np.arange(1000, 1008),
    )
    rows[0]["timestamp_map_path"] = str(mapping)
    publish()
    helper = preview.AnnotationPreview(root)
    frame = helper.exact_frame(snapshot, "one", index=3)
    assert frame["timestamp_s"] == track.timestamps_s[3]
    assert frame["video_timestamp_s"] == track.timestamps_s[3] + 10
    assert frame["source_frame_index"] == 1003
    report = helper.report(snapshot, "one")
    assert report["vision"]["timeline_status"] == "not_checked"
    assert report["vision"]["timestamp_mapping"]["source_to_media_offset_s"] == -10
    assert not report["vision"]["timestamp_mapping"]["verified_by_full_video_scan"]


def test_cache_is_bounded_threadsafe_and_cannot_be_mutated_by_a_response(batch, monkeypatch):
    root, snapshot, _, rows, _, _ = batch
    loads, hashes = [], []
    load, digest = preview.load_hand_track, preview.file_digest

    def counted_load(path):
        loads.append(path)
        return load(path)

    def counted_hash(path):
        hashes.append(str(path))
        return digest(path)

    monkeypatch.setattr(preview, "load_hand_track", counted_load)
    monkeypatch.setattr(preview, "file_digest", counted_hash)
    helper = preview.AnnotationPreview(root, max_cached_clips=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(lambda _: helper.exact_frame(snapshot, "one", index=0), range(4)))
    assert len(loads) == 1
    frames[0]["hands"][0]["valid"] = False
    assert helper.exact_frame(snapshot, "one", index=0)["hands"][0]["valid"]
    report = helper.report(snapshot, "one")
    report["source"]["id"] = "mutated"
    assert helper.report(snapshot, "one")["source"]["id"] == "one"
    helper.report(snapshot, "two")
    helper.report(snapshot, "three")
    assert len(helper._clips) == 1 and len(loads) == 3
    helper.report(snapshot, "one")
    assert len(helper._clips) == 1 and len(loads) == 4
    assert hashes.count(rows[0]["video_path"]) == 1


@pytest.mark.parametrize(
    "change", ["manifest", "provenance", "config", "duplicate_id", "bad_clip", "bad_source_sha"]
)
def test_binding_or_input_mismatch_is_rejected_without_falling_back(batch, change):
    root, snapshot, manifest, rows, _, publish = batch
    helper = preview.AnnotationPreview(root)
    helper.reports(snapshot)
    if change == "manifest":
        manifest.write_text(manifest.read_text() + "\n")
    elif change == "provenance":
        write_json(snapshot / "provenance.json", {"run_id": snapshot.name, "manifest_sha256": "0" * 64})
    elif change == "config":
        changed = validate()
        changed["max_gap_s"] = 0.4
        write_json(snapshot / "config.json", changed)
    elif change == "duplicate_id":
        rows[1]["id"] = "one"
        publish()
    elif change == "bad_clip":
        rows[0]["clip"] = {"coordinate_scope": "independent_clip", "frame_start": 0, "frame_end": 99}
        publish()
    else:
        rows[0]["source_sha256"] = "0" * 64
        publish()
    with pytest.raises(ValueError):
        helper.report(snapshot, "one")


def test_cached_asset_drift_is_not_served(batch):
    root, snapshot, _, rows, _, _ = batch
    helper = preview.AnnotationPreview(root)
    helper.report(snapshot, "one")
    from pathlib import Path

    video = Path(rows[0]["video_path"])
    video.write_bytes(video.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="已变化"):
        helper.exact_frame(snapshot, "one", index=0)
    with pytest.raises(ValueError, match="SHA256"):
        helper.report(snapshot, "one")


def test_imported_provenance_and_export_hashes_are_verified(batch, tmp_path):
    root, snapshot, _, rows, _, publish = batch
    proof = tmp_path / "export-provenance.json"
    provenance = {
        "session": {"clip": None},
        "input_fingerprints": {"video_path": rows[0]["source_sha256"]},
        "hand_temporal": {
            "output_sha256": {
                "hands.npz": file_digest(rows[0]["hands_path"]),
                "hands_raw.npz": file_digest(rows[0]["raw_hands_path"]),
            }
        },
    }
    write_json(proof, provenance)
    rows[0]["annotation_import"] = {
        "export_provenance_path": str(proof),
        "export_provenance_sha256": file_digest(proof),
    }
    publish()
    helper = preview.AnnotationPreview(root)
    assert helper.report(snapshot, "one")["preview_only"]
    provenance["hand_temporal"]["output_sha256"]["hands.npz"] = "0" * 64
    write_json(proof, provenance)
    rows[0]["annotation_import"]["export_provenance_sha256"] = file_digest(proof)
    publish()
    with pytest.raises(ValueError, match="导出摘要"):
        helper.report(snapshot, "one")


def test_window_limits_unknown_source_and_invalid_exact_queries_fail_closed(batch):
    root, snapshot, _, _, track, _ = batch
    helper = preview.AnnotationPreview(root)
    start, end = float(track.timestamps_s[0]), float(track.timestamps_s[-1]) + 0.2
    result = helper.frame_window(snapshot, "one", start, end, limit=2)
    assert len(result["frames"]) == 2 and result["truncated"]
    for arguments in (
        {},
        {"index": -1},
        {"index": 8},
        {"index": True},
        {"timestamp": float("nan")},
        {"timestamp": start - 0.01},
        {"index": 0, "timestamp": start},
    ):
        with pytest.raises(ValueError):
            helper.exact_frame(snapshot, "one", **arguments)
    with pytest.raises(ValueError):
        helper.report(snapshot, "unknown")
    with pytest.raises(ValueError):
        helper.frame_window(snapshot, "one", start, start + 31)
    with pytest.raises(ValueError):
        helper.frame_window(snapshot, "one", start, end, limit=0)
    with pytest.raises(ValueError):
        preview.AnnotationPreview(root, max_cached_clips=3)


def test_preview_mapping_gaps_break_hand_segments_and_derivatives(batch, tmp_path):
    root, snapshot, _, rows, track, publish = batch
    mapping = tmp_path / "source-gaps.npz"
    np.savez(
        mapping,
        source_timestamps_s=track.timestamps_s,
        preview_timestamps_s=track.timestamps_s,
        source_frame_indices=np.array([100, 101, 110, 111, 112, 113, 114, 115]),
    )
    rows[0]["timestamp_map_path"] = str(mapping)
    publish()
    helper = preview.AnnotationPreview(root)
    before = helper.exact_frame(snapshot, "one", index=1)
    after = helper.exact_frame(snapshot, "one", index=2)
    assert before["hands"][0]["segment_id"] != after["hands"][0]["segment_id"]
    assert before["geometry"]["motion"]["left_acceleration"] is None
    assert after["geometry"]["motion"]["left_speed"] is None
    assert after["geometry"]["camera"]["speed"] is None


@pytest.mark.parametrize("optional", ["camera_path", "raw_hands_path", "calibration_path"])
def test_missing_optional_preview_asset_does_not_hide_video_or_current_hands(batch, optional):
    from pathlib import Path

    root, snapshot, _, rows, _, _ = batch
    Path(rows[0][optional]).unlink()
    helper = preview.AnnotationPreview(root)
    report = helper.report(snapshot, "one")
    row = helper.exact_frame(snapshot, "one", index=0)
    assert row["geometry"]["joints_camera"] is not None
    assert report["source_fingerprints"]["video_path"]["sha256"] == rows[0]["source_sha256"]
    assert any(e["capability"] == optional for e in report["geometry"]["errors"])
    if optional == "camera_path":
        assert not report["capabilities"]["camera_pose"] and row["geometry"]["camera"] is None
    elif optional == "raw_hands_path":
        assert not report["capabilities"]["raw_comparison"] and row["geometry"]["raw"] is None
    else:
        assert not report["vision"]["projection"]["enabled"]


def test_optional_preview_asset_change_invalidates_cache_then_degrades(batch):
    from pathlib import Path

    root, snapshot, _, rows, _, _ = batch
    helper = preview.AnnotationPreview(root)
    assert helper.report(snapshot, "one")["capabilities"]["camera_pose"]
    Path(rows[0]["camera_path"]).unlink()
    with pytest.raises(ValueError, match="已变化"):
        helper.exact_frame(snapshot, "one", index=0)
    assert not helper.report(snapshot, "one")["capabilities"]["camera_pose"]
