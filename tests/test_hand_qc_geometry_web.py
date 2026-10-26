"""几何工作台的快照、可选输入降级、HTTP 筛选与历史兼容集成检查。"""

import json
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
from ego_pipeline.hand_qc.service import collect, exact_frame, open_run, run
from ego_pipeline.precheck.web import ReviewServer


@pytest.mark.parametrize("vfr", [False, True])
def test_preview_mapping_preserves_source_pts_and_decodes_the_selected_media_frame(tmp_path, vfr):
    manifest, source, hands = dataset(tmp_path / "input", n=6, vfr=vfr)
    media_times = hands.timestamps_s.copy()
    hands.timestamps_s = media_times + 100
    save_hand_track(source["hands_path"], hands)
    source["timestamp_map_path"] = str(tmp_path / "input/map.npz")
    np.savez(
        source["timestamp_map_path"],
        source_timestamps_s=hands.timestamps_s,
        preview_timestamps_s=media_times,
        source_frame_indices=np.arange(1000, 1006),
    )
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
            assert response.read().startswith(b"\xff\xd8")
    assert before == {k: file_digest(v) for k, v in source.items() if k.endswith("_path")}
    assert exact_frame(snapshot, "sample", index=3)["geometry"]["distances"]["left_right"] is not None


@pytest.mark.parametrize("invalid", ["source_pts", "media_pts", "frame_index", "rate"])
def test_invalid_preview_mapping_does_not_create_aligned_evidence(tmp_path, invalid):
    manifest, source, hands = dataset(tmp_path / "input", n=6)
    mapping = {
        "source_timestamps_s": hands.timestamps_s.copy(),
        "preview_timestamps_s": hands.timestamps_s.copy(),
        "source_frame_indices": np.arange(6),
    }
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
    assert "events" not in reports["sample"]


def geometry_dataset(tmp_path):
    manifest, source, hands = dataset(tmp_path)
    hands.scale_id = "shared-metric"
    save_hand_track(source["hands_path"], hands)
    camera = CameraTrack(
        hands.timestamps_s,
        np.zeros((len(hands.timestamps_s), 3)),
        np.tile(np.eye(3), (len(hands.timestamps_s), 1, 1)),
        np.ones(len(hands.timestamps_s), bool),
        np.zeros(len(hands.timestamps_s), int),
        hands.scale_status,
        hands.scale_id,
    )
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


def test_v4_optional_geometry_fingerprints_and_http_frames(tmp_path):
    manifest, source, hands = geometry_dataset(tmp_path / "input")
    before = {key: file_digest(path) for key, path in source.items() if key.endswith("_path")}
    result = run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    assert result["schema_version"] == report["schema_version"] == "ego.hand_qc.v4"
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
    assert geometry["distances"]["left_right"] == pytest.approx(0.24)
    assert before == {key: file_digest(path) for key, path in source.items() if key.endswith("_path")}
    with http_api(tmp_path / "out") as (base, get):
        batch = get("/api/batch")
        assert batch["schema_version"] == "ego.hand_qc.v4"
        assert batch["sources"][0]["capabilities"]["world_fusion"]
        row = get("/api/frame", id="sample", frame=3)
        assert row["geometry"]["camera"]["valid"] is True
        assert row["geometry"]["raw"]["distances"]["left_right"] == pytest.approx(0.24)
        window = get(
            "/api/frames", id="sample", start=float(hands.timestamps_s[1]), end=float(hands.timestamps_s[4])
        )
        assert [r["frame_index"] for r in window["frames"]] == [1, 2, 3]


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
    original = geometry_view.prepare_geometry
    changed = False

    def enrich_and_change(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            changed = True
            from pathlib import Path

            Path(source["camera_path"]).write_bytes(b"changed during geometry analysis")
        return result

    monkeypatch.setattr(geometry_view, "prepare_geometry", enrich_and_change)
    run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    assert reports["sample"]["status"] == "partial"
    assert not reports["sample"]["capabilities"]["camera_pose"]
    frame = exact_frame(snapshot, "sample", index=0)
    assert frame["hands"][0]["valid"]
    assert frame["geometry"]["camera"] is None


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
        with urllib.request.urlopen(base + "/static/vendor/three.module.js") as response:
            assert "javascript" in response.headers["Content-Type"]
        for path in ("/static/../service.py", "/static/%2e%2e/service.py", "/static/vendor/missing.js"):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + path)
            assert error.value.code == 404


@pytest.mark.parametrize("endpoint", ["/api/statistics", "/api/distance-samples", "/api/export-geometry"])
def test_whole_batch_geometry_endpoints_are_retired_without_reading_frames(tmp_path, monkeypatch, endpoint):
    from ego_pipeline.hand_qc import storage

    monkeypatch.setattr(
        storage, "iter_frames", lambda *_a, **_kw: pytest.fail("retired endpoint must not read metrics")
    )
    # 没有批次和已清理链接都直接说明迁移目标，不回退整批计算。
    with http_api(tmp_path / "out") as (_, get):
        with pytest.raises(urllib.error.HTTPError) as error:
            get(endpoint, run="old-cleaned-run", format="csv")
        assert error.value.code == 410
        body = json.load(error.value)
        assert body["status"] == "retired"
        assert body["replacement"] == "/api/metrics/selections"
        assert "/api/metrics/selections" in body["error"]


def test_source_projection_notice_uses_viewer_legend_without_rewriting_committed_report(tmp_path):
    manifest, _, _ = geometry_dataset(tmp_path / "input")
    run(manifest, tmp_path / "out")
    snapshot, _ = open_run(tmp_path / "out")
    path = snapshot / "reports.json"
    reports = json.loads(path.read_text())
    reports[0]["vision"]["projection"]["notice"] = "针孔投影已启用。绿色是左手，蓝色是右手；虚线表示补全结果。"
    path.write_text(json.dumps(reports))
    before = file_digest(path)
    with http_api(tmp_path / "out") as (_, get):
        notice = get("/api/source", id="sample")["vision"]["projection"]["notice"]
        assert "颜色请见页面图例" in notice and "虚线表示补全" in notice
        assert "绿色" not in notice and "蓝色" not in notice
    assert file_digest(path) == before


def test_hand_qc_projection_description_does_not_change_shared_review_legend():
    from ego_pipeline.hand_qc.vision import _projection
    from ego_pipeline.review import _projection as shared_projection

    calibration = {"camera": {"width": 320, "height": 240, "fx": 500, "fy": 500, "cx": 160, "cy": 120}}
    video = {"width": 320, "height": 240, "rotation": "0", "has_display_matrix": False}
    assert "颜色请见页面图例" in _projection(calibration, video)["notice"]
    assert "绿色是左手" in shared_projection(calibration, video)["notice"]
