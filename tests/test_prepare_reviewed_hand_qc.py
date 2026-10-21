"""真实任务提交/准入回执的导入回归；合成数组仅存在于 pytest 临时目录。"""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.contracts import Task, digest, file_digest
from ego_pipeline.geometry import CameraTrack, HandTrack, load_hand_track, save_camera_track, save_hand_track
from ego_pipeline.hand_qc.service import collect
from ego_pipeline.precheck import admission, service
from ego_pipeline.precheck.policy import evaluate_policy
from ego_pipeline.precheck.settings import validate_settings
from ego_pipeline.store import TaskStore, write_json
from ego_pipeline.video_segments import segment_index

SPEC = importlib.util.spec_from_file_location(
    "prepare_reviewed_hand_qc", Path(__file__).parents[1] / "scripts/prepare_reviewed_hand_qc.py")
prepare_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_module)


def build_batch(tmp_path):
    video = tmp_path / "synthetic-source.mp4"
    video.write_bytes(b"synthetic test source; never decoded or sent to a model")
    sid, source_sha = "original-video-id", file_digest(video)
    config = validate_settings({"mode": "enforce", "rules": {
        "revision": "synthetic-test-only", "calibrated": True,
        "handpose": {"hand_usable_ratio": {"min": .5}}}})
    config_path = tmp_path / "precheck-config.json"
    write_json(config_path, config)
    source = {"source_id": sid, "video_path": str(video), "sha256": source_sha,
              "provenance": {"catalog_import_id": "a" * 64,
                             "metadata": {"level1": "test-category", "level2": "test-action"}}}
    analysis = {"status": "complete", "hand_status": "complete", "media_invalid": False,
                "coverage": {"decode": "full"}, "metadata": {"duration_s": 1},
                "metrics": {"duration_s": 1, "hand_usable_ratio": .8}}
    report = {"source": source, "analysis": analysis, "analysis_dir": str(tmp_path),
              "analysis_key": digest({"source_sha256": source_sha, "recipe": service.analysis_identity(config)}),
              "policy_key": digest(config["rules"]), "report_id": "b" * 64,
              "rules_revision": config["rules"]["revision"], "routes": evaluate_policy(analysis, config["rules"])}
    precheck_root = tmp_path / "precheck"
    precheck_root.mkdir()
    service.finish_batch(precheck_root, [report], config, {})
    service.import_review_records(precheck_root, [{
        "review_kind": "ai", "reviewer": "synthetic-test-reviewer", "route": "handpose", "decision": "pass",
        "evidence": "Synthetic fixture with full decode coverage; not real video acceptance.",
        "report_id": report["report_id"], "source_sha256": source_sha,
        "rules_revision": config["rules"]["revision"]}])
    snapshot, _, _ = service.load_snapshot(precheck_root)
    _, receipt = admission.read_admitted_sessions(snapshot / "accepted.handpose.jsonl", config_path)
    receipt_path = tmp_path / "admission.json"
    write_json(receipt_path, receipt)
    run = tmp_path / "geometry"
    run.mkdir()
    store = TaskStore(run)
    committed = {}

    def commit(task, data):
        attempt, output = store.begin(task)
        artifacts = {}
        for name, item in data.items():
            path = output / (name + (".npz" if isinstance(item, (HandTrack, CameraTrack)) else ".json"))
            if isinstance(item, HandTrack):
                save_hand_track(path, item)
            elif isinstance(item, CameraTrack):
                save_camera_track(path, item)
            else:
                write_json(path, item)
            artifacts[name] = str(path)
        result = store.commit(task, attempt, artifacts, .1)
        committed[task.key] = result
        return result

    def path(result, name):
        return result["artifacts"][name]["path"]

    session = {"session_id": sid, "video_path": str(video), "tags": ["test-category", "test-action"]}
    fingerprints = {"video_path": source_sha}
    source_index = {"video_path": str(video), "timestamps_s": [10., 10.04, 10.11, 10.18], "frame_count": 4,
                    "start_s": 10., "end_s": 10.24, "duration_s": .24, "width": 640, "height": 360}
    source_task = Task(sid, "index", {"session": session, "fingerprints": fingerprints}, {"backend": "pyav"})
    source_result = commit(source_task, {"index": source_index})
    calibration = {"intrinsics": {"fx": 500., "fy": 500., "cx": 320., "cy": 180.}, "distortion": []}
    calibration_task = Task(sid, "calibration", {"session": session, "index_path": path(source_result, "index")},
                            {"backend": "synthetic-test-only"}, {"index": source_task.key})
    calibration_result = commit(calibration_task, {"calibration": calibration})
    clips, sessions = [], {}
    for number, (start, end) in enumerate(((0, 2), (2, 4))):
        cid = f"clip-{number}"
        clip = {"clip_id": cid, "source_id": sid, "segment_id": f"segment_{number:06d}",
                "frame_start": start, "frame_end": end, "source_frame_range": [start, end],
                "start_s": source_index["timestamps_s"][start],
                "end_s": source_index["timestamps_s"][end] if end < 4 else source_index["end_s"],
                "retry_depth": 0, "source_fingerprint": source_sha, "calibration_group_id": sid,
                "coordinate_scope": "independent_clip", "coordinate_segment_id": cid,
                "parent_clip_id": None, "cut_reason": "duration"}
        clip["duration_s"] = clip["end_s"] - clip["start_s"]
        clips.append(clip)
        clip_session = {**session, "session_id": cid, "clip": clip}
        index = segment_index(source_index, clip)
        index_task = Task(cid, "index", {"session": clip_session, "source_index_path": path(source_result, "index")},
                          {"backend": "virtual"}, {"source_index": source_task.key})
        index_result = commit(index_task, {"index": index})
        common = {"session": clip_session, "index_path": path(index_result, "index"),
                  "calibration_path": path(calibration_result, "calibration")}
        geometry_upstream = {"index": index_task.key, "calibration": calibration_task.key}
        times = np.array(index["timestamps_s"])
        n = len(times)
        joints = np.zeros((n, 2, 21, 3))
        joints[..., 2] = .5
        hands = HandTrack(times, joints, np.tile(np.eye(3), (n, 2, 1, 1)),
                          np.ones((n, 2), bool), np.zeros((n, 2), bool),
                          extras={"fixture": np.array("synthetic-test-only")})
        camera = CameraTrack(times, np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)),
                             np.ones(n, bool), np.zeros(n, dtype=np.int64))
        camera_task = Task(cid, "camera", common, {"backend": "synthetic-test-only"}, geometry_upstream)
        camera_result = commit(camera_task, {"camera": camera})
        hand_task = Task(cid, "hands", {**common, "frame_start": 0, "frame_end": n},
                         {"backend": "synthetic-test-only"}, geometry_upstream)
        hand_result = commit(hand_task, {"hands": hands})
        hand_paths = [path(hand_result, "hands")]
        temporal_upstream = {**geometry_upstream, "hands_0": hand_task.key}
        temporal_task = Task(cid, "hand_temporal", {
            "session": {"session_id": cid}, "index_path": path(index_result, "index"),
            "calibration_path": path(calibration_result, "calibration"), "hand_paths": hand_paths},
            {"backend": "temporal"}, temporal_upstream)
        temporal_metadata = {"enabled": True, "algorithm_version": "synthetic-test-only"}
        temporal_result = commit(temporal_task, {"hands": hands, "hands_raw": hands,
                                                "provenance": temporal_metadata})
        inputs = {**common, "fingerprints": fingerprints, "camera_path": path(camera_result, "camera"),
                  "hand_paths": hand_paths, "hand_temporal_path": path(temporal_result, "hands"),
                  "hand_temporal_provenance_path": path(temporal_result, "provenance")}
        export_upstream = {**temporal_upstream, "camera": camera_task.key, "hand_temporal": temporal_task.key}
        export_task = Task(cid, "export", inputs, {}, export_upstream)
        provenance = {"session": clip_session, "input_fingerprints": fingerprints, "upstream": export_upstream,
                      "code_version": export_task.code_version, "calibration": calibration,
                      "hand_temporal": temporal_metadata, "exported_hand_variant": "filtered"}
        export_result = commit(export_task, {"hands": hands, "hands_raw": hands, "provenance": provenance})
        sessions[cid] = {**export_result, "clip": clip, "session_id": cid, "stage": "export"}
    write_json(run / "source-plans" / (sid + ".json"), {"source_id": sid, "fingerprints": fingerprints,
               "source_index_path": path(source_result, "index"), "segments": clips})
    summary = {"run_id": "test-run", "scheduler": "long_video", "termination_reason": "completed",
               "started_at": receipt["verified_at"] + 1, "finished_at": receipt["verified_at"] + 2,
               "config": {"task_store_root": None}, "sessions": sessions,
               "sources": {sid: {"source_id": sid, "status": "succeeded", "clip_ids": [c["clip_id"] for c in clips]}}}
    write_json(run / "latest-run.json", summary)
    return {"run": run, "receipt": receipt_path, "summary": summary, "source": video, "store": store,
            "sid": sid, "output": tmp_path / "review-input.jsonl", "committed": committed}


@pytest.fixture
def batch(tmp_path):
    return build_batch(tmp_path)


def run_prepare(batch):
    return prepare_module.prepare(batch["run"], batch["receipt"], batch["output"])


def save_summary(batch):
    write_json(batch["run"] / "latest-run.json", batch["summary"])


def test_real_receipt_and_committed_leaves_keep_original_identity_pts_and_review(batch):
    before = {p: file_digest(p) for p in batch["run"].rglob("*.npz")}
    result = run_prepare(batch)
    rows = collect(batch["output"])
    assert result["clips"] == 2 and result["batch_status"] == "complete"
    assert [r["clip"]["start_s"] for r in rows] == [10., 10.11]
    assert all(r["recording_id"] == r["video_id"] == batch["sid"] for r in rows)
    assert all(r["video_path"] == str(batch["source"]) for r in rows)
    assert all(r["clip"]["coordinate_scope"] == "independent_clip" for r in rows)
    assert all(r["precheck_admission"]["receipt_sha256"] == file_digest(batch["receipt"]) for r in rows)
    assert all(r["precheck_admission"]["review_kind"] == "ai" for r in rows)
    assert all(r["precheck_admission"]["quality_decision"]["review"]["evidence"] for r in rows)
    assert all(r["annotation_import"]["annotation_quality_accepted"] is False for r in rows)
    assert all(r["category"] == ["test-category", "test-action"] for r in rows)
    assert before == {p: file_digest(p) for p in before}


def test_failed_leaf_and_superseded_parent_are_not_imported_and_partial_is_explicit(batch):
    summary = batch["summary"]
    summary["sources"][batch["sid"]]["status"] = "partial_success"
    summary["sessions"]["clip-1"]["status"] = "failed"
    summary["sessions"]["superseded-parent"] = {"status": "succeeded", "superseded_by_split": True,
                                                     "artifacts": {"hands": {"path": "/never/read/this"}}}
    save_summary(batch)
    assert run_prepare(batch)["clips"] == 1
    row = collect(batch["output"])[0]
    assert row["id"] == "clip-0"
    assert row["annotation_import"]["batch_status"] == "partial"
    assert row["annotation_import"]["source_complete"] is False


def test_historical_submission_receipt_survives_later_review_publication(batch):
    receipt = json.loads(batch["receipt"].read_text())
    record = receipt["records"][0]
    root = Path(record["snapshot"]).parent.parent
    service.import_review_records(root, [{"review_kind": "human", "reviewer": "later-reviewer",
        "route": "handpose", "decision": "exclude", "report_id": record["report_id"],
        "source_sha256": record["source_sha256"], "rules_revision": record["rules_revision"],
        "evidence": "Later exclusion retained separately from the historical GPU submission."}])
    current, _, _ = service.load_snapshot(root)
    assert str(current) != record["snapshot"]
    run_prepare(batch)
    proof = collect(batch["output"])[0]["precheck_admission"]
    assert proof["snapshot"] == record["snapshot"]
    assert proof["quality_decision_scope"] == "at_submission"
    assert proof["current_review_status"] == "not_checked"


def test_missing_source_interval_cannot_be_labelled_complete(batch):
    plan_path = batch["run"] / "source-plans" / (batch["sid"] + ".json")
    plan = json.loads(plan_path.read_text())
    plan["segments"].pop()
    write_json(plan_path, plan)
    batch["summary"]["sources"][batch["sid"]]["clip_ids"] = ["clip-0"]
    save_summary(batch)
    with pytest.raises(ValueError, match="未完整覆盖"):
        run_prepare(batch)
    assert not batch["output"].exists()


@pytest.mark.parametrize("kind", ["running", "deadline", "false-complete", "wrong-source", "duplicate-leaf",
                                  "superseded-leaf", "summary-artifact"])
def test_bad_or_running_summary_creates_no_output(batch, kind):
    summary = batch["summary"]
    if kind == "running":
        del summary["finished_at"]
    elif kind == "deadline":
        summary["termination_reason"] = "deadline"
    elif kind == "false-complete":
        summary["sessions"]["clip-1"]["status"] = "failed"
    elif kind == "wrong-source":
        summary["sources"]["unadmitted"] = summary["sources"].pop(batch["sid"])
    elif kind == "duplicate-leaf":
        summary["sources"][batch["sid"]]["clip_ids"].append("clip-0")
    elif kind == "superseded-leaf":
        summary["sessions"]["clip-0"]["superseded_by_split"] = True
    else:
        summary["sessions"]["clip-0"]["artifacts"]["hands"] = summary["sessions"]["clip-1"]["artifacts"]["hands"]
    save_summary(batch)
    with pytest.raises(ValueError):
        run_prepare(batch)
    assert not batch["output"].exists()


@pytest.mark.parametrize("kind", ["changed-source", "wrong-receipt-schema", "changed-config", "missing-ai-record",
                                  "receipt-after-geometry", "wrong-report", "not-enforce", "late-review"])
def test_invalid_admission_or_missing_review_is_rejected_before_any_manifest(batch, kind):
    receipt = json.loads(batch["receipt"].read_text())
    if kind == "changed-source":
        batch["source"].write_bytes(b"changed original")
    elif kind == "wrong-receipt-schema":
        receipt["schema_version"] = "ordinary manifest"
    elif kind == "changed-config":
        Path(receipt["precheck_config"]).write_text("{}")
    elif kind in {"missing-ai-record", "late-review"}:
        report_path = Path(receipt["records"][0]["report_path"])
        report = json.loads(report_path.read_text())
        if kind == "missing-ai-record":
            report["routes"]["handpose"].pop("review")
        else:
            report["routes"]["handpose"]["review"]["reviewed_at"] = batch["summary"]["started_at"] + 1
        receipt["records"][0]["quality_decision"] = report["routes"]["handpose"]
        write_json(report_path, report)
    elif kind == "receipt-after-geometry":
        receipt["verified_at"] = batch["summary"]["finished_at"] + 1
    elif kind == "wrong-report":
        receipt["records"][0]["report_id"] = "c" * 64
    else:
        cfg_path = Path(receipt["precheck_config"])
        cfg = json.loads(cfg_path.read_text())
        cfg["mode"] = "report"
        write_json(cfg_path, cfg)
        receipt["precheck_config_sha256"] = file_digest(cfg_path)
        receipt["settings_key"] = digest(cfg)
    write_json(batch["receipt"], receipt)
    with pytest.raises(ValueError):
        run_prepare(batch)
    assert not batch["output"].exists()


def rewrite_artifact_commit(batch, result, name, writer):
    path = Path(result["artifacts"][name]["path"])
    writer(path)
    result["artifacts"][name].update(sha256=file_digest(path), size_bytes=path.stat().st_size)
    write_json(batch["store"].directory(result["task_key"]) / "success.json", result)
    for session in batch["summary"]["sessions"].values():
        if session["task_key"] == result["task_key"]:
            session["artifacts"] = copy.deepcopy(result["artifacts"])
    save_summary(batch)


@pytest.mark.parametrize("name", ["hands", "hands_raw"])
def test_committed_but_shifted_annotation_pts_are_rejected(batch, name):
    result = batch["committed"][batch["summary"]["sessions"]["clip-0"]["task_key"]]

    def shift(path):
        track = load_hand_track(path)
        track.timestamps_s += .001
        save_hand_track(path, track)

    rewrite_artifact_commit(batch, result, name, shift)
    with pytest.raises(ValueError, match="时间轴必须逐位相同"):
        run_prepare(batch)
    assert not batch["output"].exists()


def test_missing_or_corrupt_upstream_success_cannot_be_replaced_by_filename_globs(batch):
    export = batch["summary"]["sessions"]["clip-0"]
    key = export["task"]["upstream"]["camera"]
    camera = batch["committed"][key]
    Path(camera["artifacts"]["camera"]["path"]).write_bytes(b"corrupt committed camera")
    with pytest.raises(ValueError, match="哈希校验失败"):
        run_prepare(batch)
    assert not batch["output"].exists()


def test_success_record_from_another_task_key_is_rejected(batch):
    a, b = [batch["summary"]["sessions"][f"clip-{i}"]["task_key"] for i in (0, 1)]
    wrong = copy.deepcopy(batch["committed"][b])
    wrong["task_key"] = a
    write_json(batch["store"].directory(a) / "success.json", wrong)
    with pytest.raises(ValueError, match="任务键"):
        run_prepare(batch)


def test_existing_output_is_never_overwritten(batch):
    batch["output"].write_text("keep existing")
    with pytest.raises(FileExistsError):
        run_prepare(batch)
    assert batch["output"].read_text() == "keep existing"


def test_cli_reports_failure_without_creating_output(batch, capsys):
    batch["receipt"].write_text("{}")
    assert prepare_module.main(["--run-dir", str(batch["run"]), "--admission-receipt", str(batch["receipt"]),
                                "--output", str(batch["output"])]) == 1
    assert "无法准备" in capsys.readouterr().err
    assert not batch["output"].exists()
