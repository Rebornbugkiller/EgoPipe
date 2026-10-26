"""区间准入必须真正限制输出；合成视频只用于工程回归。"""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.config import load_config
from ego_pipeline.contracts import Session, digest, file_digest, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.media import VideoError, index_video
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.precheck import admission, output, service
from ego_pipeline.precheck.intervals import summarize
from ego_pipeline.precheck.settings import load_settings, policy_key, validate_settings
from ego_pipeline.prepared_clips import payload_for, validate_payload
from ego_pipeline.store import TaskStore, artifact, write_json
from ego_pipeline.video_segments import bisect_video_segment, plan_video_segments, segment_index


def interval(identifier, lo, hi, times, end):
    return {
        "entry_id": "entry-" + identifier,
        "interval_id": identifier,
        "start_s": times[lo],
        "end_s": times[hi] if hi < len(times) else end,
        "source_frame_range": [lo, hi],
    }


def test_admitted_vfr_windows_never_bridge_gaps_and_retry_keeps_whitelist():
    times = [10.0, 10.1, 10.3, 10.6, 11.0, 11.1, 11.5, 11.8]
    source = {"timestamps_s": times, "frame_count": len(times), "start_s": 10.0, "end_s": 12.0}
    allowed = [interval("first", 1, 3, times, 12.0), interval("second", 5, 8, times, 12.0)]
    parts = plan_video_segments(source, target_s=0.4, allowed_intervals=allowed)
    assert [i for row in parts for i in range(row["frame_start"], row["frame_end"])] == [1, 2, 5, 6, 7]
    for part in parts:
        sliced = segment_index(source, part)
        assert sliced["timestamps_s"] == times[part["frame_start"] : part["frame_end"]]
        for child in bisect_video_segment(source, part):
            assert child["admission_interval"] == part["admission_interval"]
            assert part["frame_start"] <= child["frame_start"] < child["frame_end"] <= part["frame_end"]


@pytest.mark.parametrize("problem", ["pts", "frames", "overlap", "empty", "duplicate"])
def test_invalid_admission_whitelist_cannot_generate_segments(problem):
    source = {"timestamps_s": [10.0, 11.0, 12.0, 13.0], "frame_count": 4, "start_s": 10.0, "end_s": 14.0}
    allowed = [interval("first", 0, 2, source["timestamps_s"], 14.0)]
    if problem == "pts":
        allowed[0]["end_s"] = 11.5
    elif problem == "frames":
        allowed[0]["source_frame_range"] = [0, 5]
    elif problem == "overlap":
        allowed.append(interval("second", 1, 3, source["timestamps_s"], 14.0))
    elif problem == "duplicate":
        allowed.append(interval("first", 2, 4, source["timestamps_s"], 14.0))
    else:
        allowed = []
    with pytest.raises((ValueError, VideoError)):
        plan_video_segments(source, allowed_intervals=allowed)


def test_geometry_exports_only_admitted_frames_and_independent_coordinates(tmp_path):
    original = read_sessions(generate_demo(tmp_path / "input", seconds=2))[0]
    index = index_video(original.video_path)
    times, end = index["timestamps_s"], index["end_s"]
    allowed = [interval("first", 6, 18, times, end), interval("second", 36, 54, times, end)]
    session = replace(original, allowed_intervals=allowed)
    config = load_config()
    config.update(
        scheduler="streaming",
        max_retries=0,
        retry_backoff_s=0,
        task_key_version=2,
        task_store_root=str(tmp_path / "store"),
    )
    config["long_video"].update(enabled=True, target_s=0.25, hand_chunk_s=0.1)
    config["streaming"].update(active_sessions=2)
    result = run_pipeline([session], config, tmp_path / "run", lambda _: None)
    assert result["failed"] == result["failed_sources"] == 0
    frames = []
    for row in sorted(result["sessions"].values(), key=lambda value: value["clip"]["frame_start"]):
        with np.load(artifact(row, "labels")) as labels:
            frames.extend(labels["source_frame_indices"].tolist())
            assert labels["coordinate_scope"].item() == "independent_clip"
        assert row["clip"]["admission_interval"] in allowed
    assert frames == list(range(6, 18)) + list(range(36, 54))
    plan = json.loads((tmp_path / "run" / "source-plans" / (session.session_id + ".json")).read_text())
    assert plan["excluded_frames"] == len(times) - len(frames)
    assert plan["allowed_intervals"] == allowed
    exported = next(iter(result["sessions"].values()))
    store = TaskStore(config["task_store_root"])
    virtual_index = store.lookup(exported["task"]["upstream"]["index"])
    payload = payload_for(
        {
            "source": session,
            "fingerprints": session.fingerprints(),
            "upstream": {
                "index": virtual_index["task"]["upstream"]["source_index"],
                "calibration": exported["task"]["upstream"]["calibration"],
            },
        },
        exported["clip"],
        result["config"],
    )
    borrowed, _, _, _ = validate_payload(payload, result["config"])
    assert borrowed.allowed_intervals == allowed
    forged = json.loads(json.dumps(payload))
    forged["clip"]["frame_end"] += 1
    with pytest.raises(ValueError):
        validate_payload(forged, result["config"])
    forged = json.loads(json.dumps(payload))
    forged["source"]["allowed_intervals"][0]["end_s"] += 0.1
    with pytest.raises(ValueError):
        validate_payload(forged, result["config"])


def v2_batch(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"synthetic source identity; not decoded")
    config_path = tmp_path / "config.json"
    config_path.write_text('{"mode":"enforce"}')
    config = load_settings(config_path)
    root = tmp_path / "precheck"
    snapshot = root / "runs" / "batch"
    snapshot.mkdir(parents=True)
    write_json(snapshot / "config.json", config)
    write_json(root / "latest.json", {"snapshot": str(snapshot)})
    source = {
        "source_id": "source",
        "video_path": str(video),
        "sha256": file_digest(video),
        "provenance": {"metadata": {"level1": "category", "level2": "action"}},
    }
    intervals = [
        {**interval("first", 0, 2, [10.0, 11.0, 12.0, 13.0], 14.0), "decision": "pass"},
        {**interval("second", 3, 4, [10.0, 11.0, 12.0, 13.0], 14.0), "decision": "pass"},
    ]
    report = {"source": source, "routes": {"handpose": {"decision": "partial", "intervals": intervals}}}
    write_json(snapshot / "reports" / "source.json", report)
    (snapshot / "reports.jsonl").write_text(json.dumps(report) + "\n")
    rows = [
        {
            "schema_version": "ego.precheck.v2",
            "source_id": "source",
            "route": "handpose",
            "decision": "pass",
            "snapshot": str(snapshot),
            "video_path": str(video),
            "source_sha256": source["sha256"],
            **row,
        }
        for row in intervals
    ]
    manifest = snapshot / "accepted.handpose.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return manifest, config_path, rows


def test_v2_admission_verifies_all_entries_before_grouping_source(tmp_path, monkeypatch):
    manifest, config, rows = v2_batch(tmp_path)
    verified = []
    monkeypatch.setattr(admission, "verify_admission", lambda row, **_: verified.append(row["entry_id"]))
    sessions, receipt = admission.read_admitted_sessions(manifest, config)
    assert verified == [row["entry_id"] for row in rows]
    assert len(sessions) == 1 and sessions[0].session_id == "source"
    assert sessions[0].tags == ["category", "action"]
    assert len(sessions[0].allowed_intervals) == 2
    assert receipt["schema_version"] == "ego.handpose.precheck-admission.v2"
    assert receipt["verified"] == 2
    assert [row["technical_result"]["interval_id"] for row in receipt["records"]] == ["first", "second"]


def test_v2_invalid_last_entry_constructs_no_sessions_or_receipt(tmp_path, monkeypatch):
    manifest, config, rows = v2_batch(tmp_path)

    def verify(row, **_):
        if row["entry_id"] == rows[-1]["entry_id"]:
            raise ValueError("invalid last interval")

    monkeypatch.setattr(admission, "verify_admission", verify)
    monkeypatch.setattr(admission, "Session", lambda **_: pytest.fail("must verify complete manifest first"))
    output = tmp_path / "geometry"
    with pytest.raises(ValueError, match="last interval"):
        admission.read_admitted_sessions(manifest, config, output=output)
    assert not output.exists()


def test_legacy_session_serialization_does_not_gain_empty_whitelist():
    assert "allowed_intervals" not in Session("source", "/source.mp4").to_dict()


@pytest.fixture
def published_v2(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"synthetic source; verification tests do not decode")
    config = validate_settings(
        {"schema_version": "ego.precheck.v2", "mode": "enforce", "interval_policy": {"timestamp_gap_s": 2.0}}
    )
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    source = {
        "source_id": "source",
        "video_path": str(video),
        "sha256": file_digest(video),
        "provenance": {"catalog_import_id": "a" * 64, "metadata": {"level1": "a", "level2": "b"}},
    }
    routes = {}
    for route in ("handpose", "caption"):
        rows = []
        for key, lo, hi, state in (("first", 0, 2, "pass"), ("bad", 2, 3, "review"), ("last", 3, 4, "pass")):
            rows.append(
                {
                    **interval(route + key, lo, hi, [10.0, 11.0, 12.0, 13.0], 14.0),
                    "decision": state,
                    "reasons": ["synthetic"],
                    "admission_basis": "technical",
                    "validation_status": "engineering_only",
                }
            )
        routes[route] = summarize(rows)
    report = {
        "schema_version": "ego.precheck.v2",
        "admission_policy": "technical_only",
        "source": source,
        "routes": routes,
        "analysis": {"status": "complete", "coverage": {"decode": "full"}, "hand_status": "complete"},
        "analysis_key": digest(
            {"source_sha256": source["sha256"], "recipe": service.analysis_identity(config)}
        ),
        "technical_key": digest(
            {"source_sha256": source["sha256"], "recipe": service.technical_identity(config)}
        ),
        "policy_key": policy_key(config),
        "rules_revision": config["technical_revision"],
        "report_id": "b" * 64,
    }
    report["analysis_dir"] = str(tmp_path / "analysis")
    report["analysis"].update(observations_path="observations.jsonl", frame_timeline_path="timeline.jsonl")
    Path(report["analysis_dir"]).mkdir()
    (Path(report["analysis_dir"]) / "observations.jsonl").write_text('{"timestamp_s":10,"kind":"uniform"}\n')
    (Path(report["analysis_dir"]) / "timeline.jsonl").write_text(
        "".join(
            json.dumps({"timestamp_s": t, "frame_index": i}) + "\n"
            for i, t in enumerate([10.0, 11.0, 12.0, 13.0])
        )
    )
    write_json(Path(report["analysis_dir"]) / "analysis.json", report["analysis"])
    snapshot = tmp_path / "published" / "runs" / "batch"
    output.publish(snapshot, [report], config, {})
    write_json(snapshot.parent.parent / "latest.json", {"snapshot": str(snapshot)})
    return snapshot, config_path


def test_real_v2_proof_accepts_partial_routes_without_fabricating_calibration(published_v2):
    snapshot, config_path = published_v2
    sessions, receipt = admission.read_admitted_sessions(snapshot / "accepted.handpose.jsonl", config_path)
    assert len(sessions) == 1 and len(sessions[0].allowed_intervals) == 2
    assert receipt["verified"] == 2
    assert load_settings(config_path)["admission_policy"] == "technical_only"
    assert all(row["admission_basis"] == "technical" for row in receipt["records"])


def test_caption_consumes_v2_intervals_as_distinct_source_linked_tasks(published_v2):
    from ego_pipeline.caption.service import collect_sources

    snapshot, config_path = published_v2
    rows = collect_sources(snapshot / "accepted.caption.jsonl", {"precheck_config": str(config_path)})
    assert len(rows) == 2 and len({row["session_id"] for row in rows}) == 2
    assert all(row["source_session_id"] == "source" for row in rows)
    assert [(row["start_s"], row["end_s"]) for row in rows] == [(10.0, 12.0), (13.0, 14.0)]
    assert all(row["admission"]["admission_basis"] == "technical" for row in rows)


def test_hand_qc_import_accepts_v2_rules_proof_without_ai_or_human_review(published_v2, tmp_path):
    snapshot, config_path = published_v2
    _, receipt = admission.read_admitted_sessions(snapshot / "accepted.handpose.jsonl", config_path)
    receipt_path = tmp_path / "receipt.json"
    write_json(receipt_path, receipt)
    spec = importlib.util.spec_from_file_location(
        "prepare_v2", Path(__file__).parents[1] / "scripts/prepare_reviewed_hand_qc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved, sources = module.admitted_sources(receipt_path, module.Evidence())
    assert saved["schema_version"] == "ego.handpose.precheck-admission.v2"
    assert len(sources["source"]["allowed_intervals"]) == 2
    assert sources["source"]["admission_basis"] == "technical"
