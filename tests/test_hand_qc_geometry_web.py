"""几何工作台的快照、可选输入降级、HTTP 筛选与历史兼容集成检查。"""

import json
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager

import numpy as np
import pytest
from test_hand_qc import dataset

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import CameraTrack, save_camera_track, save_hand_track
from ego_pipeline.hand_qc.evaluation import evaluate
from ego_pipeline.hand_qc.service import collect, exact_frame, open_run, run
from ego_pipeline.hand_qc.workbench import Workbench
from ego_pipeline.precheck.web import ReviewServer


@pytest.mark.parametrize("vfr", [False, True])
def test_preview_mapping_preserves_source_pts_and_decodes_the_selected_media_frame(tmp_path, vfr):
    manifest, source, hands = dataset(tmp_path / "input", n=6, vfr=vfr)
    media_times = hands.timestamps_s.copy()
    hands.timestamps_s = media_times + 100
    save_hand_track(source["hands_path"], hands)
    source["timestamp_map_path"] = str(tmp_path / "input/map.npz")
    np.savez(source["timestamp_map_path"], source_timestamps_s=hands.timestamps_s,
             preview_timestamps_s=media_times, source_frame_indices=np.arange(1000, 1006))
    manifest.write_text(json.dumps(source) + "\n")
    before = {k: file_digest(v) for k, v in source.items() if k.endswith("_path")}
    result = run(manifest, tmp_path / "out")
    assert result["statuses"] == {"complete": 1}
    snapshot, reports = open_run(tmp_path / "out")
    assert reports["sample"]["vision"]["timestamp_mapping"]["source_to_media_offset_s"] == 100
    with http_api(tmp_path / "out") as (base, get):
        row = get("/api/frame", id="sample", frame=3)
        assert row["timestamp_s"] == hands.timestamps_s[3]
        assert row["video_timestamp_s"] == media_times[3]
        assert row["source_frame_index"] == 1003
        with urllib.request.urlopen(base + "/api/still?id=sample&frame=3") as response:
            assert response.read().startswith(b'\xff\xd8')
    assert before == {k: file_digest(v) for k, v in source.items() if k.endswith("_path")}
    assert exact_frame(snapshot, "sample", index=3)["geometry"]["distances"]["left_right"] is not None


@pytest.mark.parametrize("invalid", ["source_pts", "media_pts", "frame_index", "rate"])
def test_invalid_preview_mapping_does_not_create_aligned_evidence(tmp_path, invalid):
    manifest, source, hands = dataset(tmp_path / "input", n=6)
    mapping = {"source_timestamps_s": hands.timestamps_s.copy(),
               "preview_timestamps_s": hands.timestamps_s.copy(), "source_frame_indices": np.arange(6)}
    if invalid == "source_pts":
        mapping["source_timestamps_s"] += 1
    elif invalid == "media_pts":
        mapping["preview_timestamps_s"][2] = np.nan
    elif invalid == "frame_index":
        mapping["source_frame_indices"][2] = -1
    else:
        mapping["preview_timestamps_s"] *= 2
    source["timestamp_map_path"] = str(tmp_path / "input/map.npz")
    np.savez(source["timestamp_map_path"], **mapping)
    manifest.write_text(json.dumps(source) + "\n")
    assert run(manifest, tmp_path / "out")["statuses"] == {"failed": 1}
    _, reports = open_run(tmp_path / "out")
    assert reports["sample"]["events"] == []


def geometry_dataset(tmp_path):
    manifest, source, hands = dataset(tmp_path)
    hands.scale_id = "shared-metric"
    save_hand_track(source["hands_path"], hands)
    camera = CameraTrack(hands.timestamps_s, np.zeros((len(hands.timestamps_s), 3)),
                         np.tile(np.eye(3), (len(hands.timestamps_s), 1, 1)),
                         np.ones(len(hands.timestamps_s), bool), np.zeros(len(hands.timestamps_s), int),
                         hands.scale_status, hands.scale_id)
    source["camera_path"] = str(save_camera_track(tmp_path / "camera.npz", camera))
    source["raw_hands_path"] = str(save_hand_track(tmp_path / "raw.npz", hands))
    manifest.write_text(json.dumps(source) + "\n")
    return manifest, source, hands


@contextmanager
def http_api(root):
    server = ReviewServer(None, hand_qc_root=root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/hand-qc"

    def get(path, **query):
        url = base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        with urllib.request.urlopen(url) as response:
            return json.load(response)

    try:
        yield base, get
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_v3_optional_geometry_fingerprints_and_http_statistics(tmp_path):
    manifest, source, hands = geometry_dataset(tmp_path / "input")
    before = {key: file_digest(path) for key, path in source.items() if key.endswith("_path")}
    result = run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    assert result["schema_version"] == report["schema_version"] == "ego.hand_qc.v3"
    assert report["capabilities"]["camera_pose"]
    assert report["capabilities"]["world_fusion"]
    assert report["capabilities"]["raw_comparison"]
    for key in ("camera_path", "raw_hands_path"):
        assert report["source_fingerprints"][key]["sha256"] == before[key]
    frame = exact_frame(snapshot, "sample", index=3)
    geometry = frame["geometry"]
    assert geometry["camera"]["valid"]
    assert geometry["world_joints"] is not None
    assert geometry["raw"] is not None
    assert geometry["distances"]["left_right"] == pytest.approx(.24)
    assert before == {key: file_digest(path) for key, path in source.items() if key.endswith("_path")}
    with http_api(tmp_path / "out") as (base, get):
        batch = get("/api/batch")
        assert batch["schema_version"] == "ego.hand_qc.v3"
        assert batch["sources"][0]["capabilities"]["world_fusion"]
        stats = get("/api/statistics", id="sample", variant="exported", population="observed")
        assert stats["status"] == "complete" and stats["groups"]
        assert stats["run_id"] == result["run_id"]
        assert stats["filters"]["source_id"] == "sample"
        samples = get("/api/distance-samples", id="sample", variant="raw", population="all",
                      metric="left_right", limit=3)
        assert samples["total"] == len(hands.timestamps_s)
        assert len(samples["records"]) == 3 and samples["next_offset"] == 3
        assert all(row["metric"] == "left_right" for row in samples["records"])
        group_id = stats["groups"][0]["group_id"]
        assert all(r["group_id"] == group_id for r in get(
            "/api/distance-samples", group_id=group_id, metric="left_right")["records"])
        assert get("/api/distance-samples", group_id="missing")["records"] == []
        assert get("/api/distance-samples", metric="left_right", min_value=2, max_value=3)["records"] == []
        next_page = get("/api/distance-samples", id="sample", metric="left_right", offset=3, limit=3)
        assert {r["frame_index"] for r in samples["records"]}.isdisjoint(
            r["frame_index"] for r in next_page["records"])
        with urllib.request.urlopen(base + "/api/export-geometry?format=csv&id=sample") as response:
            assert "attachment" in response.headers["Content-Disposition"]
            assert "text/csv" in response.headers["Content-Type"]
            assert "source_frame_index" in response.read().decode()


@pytest.mark.parametrize("invalid", ["camera_path", "raw_hands_path"])
def test_optional_geometry_failure_keeps_existing_hand_diagnostics(tmp_path, invalid):
    manifest, source, _ = geometry_dataset(tmp_path / "input")
    source[invalid] = str(tmp_path / "absent.npz")
    manifest.write_text(json.dumps(source) + "\n")
    result = run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    assert report["status"] == "partial"
    assert result["statuses"] == {"partial": 1}
    assert report["geometry"]["errors"]
    frame = exact_frame(snapshot, "sample", index=0)
    assert frame["hands"][0]["valid"] and frame["geometry"]["distances"]["left_right"] > 0
    capability = "camera_pose" if invalid == "camera_path" else "raw_comparison"
    assert not report["capabilities"][capability]


def test_optional_file_change_withdraws_geometry_but_keeps_hand_review(tmp_path, monkeypatch):
    from ego_pipeline.hand_qc import geometry_view

    manifest, source, _ = geometry_dataset(tmp_path / "input")
    original = geometry_view.enrich_frames
    changed = False

    def enrich_and_change(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            changed = True
            from pathlib import Path

            Path(source["camera_path"]).write_bytes(b"changed during geometry analysis")
        return result

    monkeypatch.setattr(geometry_view, "enrich_frames", enrich_and_change)
    run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    assert reports["sample"]["status"] == "partial"
    assert not reports["sample"]["capabilities"]["camera_pose"]
    frame = exact_frame(snapshot, "sample", index=0)
    assert frame["hands"][0]["valid"]
    assert frame["geometry"]["camera"] is None


def test_v2_snapshots_still_read_review_evaluate_and_stay_unchanged(tmp_path):
    manifest, _, _ = geometry_dataset(tmp_path / "input")
    result = run(manifest, tmp_path / "out")
    snapshot, _ = open_run(tmp_path / "out")
    for name in ("summary.json", "provenance.json"):
        path = snapshot / name
        data = json.loads(path.read_text())
        data["schema_version"] = "ego.hand_qc.v2"
        path.write_text(json.dumps(data))
    path = snapshot / "reports.json"
    reports = json.loads(path.read_text())
    for report in reports:
        report.pop("geometry", None)
        report.pop("schema_version", None)
    path.write_text(json.dumps(reports))
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        rows = db.execute("SELECT source_id,frame_index,payload FROM frames").fetchall()
        for sid, index, payload in rows:
            frame = json.loads(payload)
            frame.pop("geometry", None)
            db.execute("UPDATE frames SET payload=? WHERE source_id=? AND frame_index=?",
                       (json.dumps(frame), sid, index))
    before = {p.name: file_digest(p) for p in snapshot.iterdir() if p.is_file()}
    assert Workbench(tmp_path / "out").batches()[0]["schema_version"] == "ego.hand_qc.v2"
    with http_api(tmp_path / "out") as (base, get):
        batch = get("/api/batch")
        assert batch["schema_version"] == "ego.hand_qc.v2"
        assert not any(batch["sources"][0]["capabilities"].values())
        assert get("/api/statistics")["status"] == "unavailable"
        assert get("/api/frame", id="sample", frame=0)["frame_index"] == 0
        assert before == {p.name: file_digest(p) for p in snapshot.iterdir() if p.is_file()}
        report = get("/api/source", id="sample")
        body = {"run_id": result["run_id"], "source_id": "sample", "kind": "audit", "reviewer": "legacy",
                "start_s": report["start_s"], "end_s": report["end_s"], "complete": True, "issues": []}
        request = urllib.request.Request(base + "/api/review", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "X-QC-Token": batch["token"]})
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["saved"]
    assert evaluate(tmp_path / "out")["splits"]["unassigned"]["audited_duration_s"] > 0


def test_optional_paths_and_input_output_isolation(tmp_path):
    manifest, source, _ = geometry_dataset(tmp_path / "input")
    source["camera_path"] = "camera.npz"
    manifest.write_text(json.dumps(source) + "\n")
    assert collect(manifest)[0]["camera_path"] == str(manifest.parent / "camera.npz")
    with pytest.raises(ValueError, match="输入文件不能位于"):
        run(manifest, manifest.parent)


def test_geometry_http_validation_and_static_asset_boundary(tmp_path):
    manifest, _, _ = geometry_dataset(tmp_path / "input")
    run(manifest, tmp_path / "out")
    with http_api(tmp_path / "out") as (base, get):
        for query in ({"variant": "other"}, {"population": "inferred"}, {"min_value": "nan"},
                      {"id": "unknown"}, {"min_value": 2, "max_value": 1}):
            with pytest.raises(urllib.error.HTTPError) as error:
                get("/api/statistics", **query)
            assert error.value.code == 400
        with urllib.request.urlopen(base + "/static/vendor/three.module.js") as response:
            assert "javascript" in response.headers["Content-Type"]
        for path in ("/static/../service.py", "/static/%2e%2e/service.py", "/static/vendor/missing.js"):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + path)
            assert error.value.code == 404
