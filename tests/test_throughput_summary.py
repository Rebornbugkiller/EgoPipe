"""吞吐报告用成功提交作证据，双机按共同墙钟，只导出聚合数据。"""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from ego_pipeline.contracts import Task, file_digest

SPEC = importlib.util.spec_from_file_location(
    "summarize_throughput", Path(__file__).resolve().parents[1] / "scripts/summarize_throughput.py"
)
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def commit(root, task, payload, started, elapsed=1, metrics=None):
    attempt = "attempt-" + task.key[:12]
    directory = root / "output/tasks" / task.key[:2] / task.key
    output = directory / "attempts" / attempt / "output"
    output.mkdir(parents=True)
    artifact = output / "artifact.json"
    artifact.write_text(json.dumps(payload))
    name = {"index": "index", "calibration": "calibration", "camera": "camera", "hands": "hands",
            "export": "labels"}[task.stage]
    record = {"task_key": task.key, "attempt_id": attempt, "task": task.to_dict(), "status": "succeeded",
              "started_at": started, "finished_at": started + elapsed, "elapsed_s": elapsed,
              "artifacts": {name: {"path": str(artifact), "size_bytes": artifact.stat().st_size,
                                   "sha256": file_digest(artifact)}}, "metrics": metrics or {}}
    write(directory / "success.json", record)
    write(output.parent / "state.json", record)
    return record


def make_round(root, *, count=8, offset=0, start=1000, finish=1180, node="h20-2", version="test-v1",
               duration=75, fps=30, excluded=None, mixed=False):
    configs = {"calibration": {"backend": "geocalib"}, "camera": {"backend": "droid"},
               "hands": {"backend": "wilor"}, "hand_temporal": {"enabled": False}}
    if excluded == "imported":
        configs["hands"] = {"backend": "imported"}
    sessions, manifest, commits = {}, [], {}
    for i in range(count):
        sid = f"PRIVATE-SAMPLE-{offset + i}"
        source = f"/PRIVATE/SECRET/data/{offset + i}.mp4"
        session = {"session_id": sid, "video_path": source,
                   "tags": ["synthetic"] if excluded == "synthetic" else []}
        fingerprint = hashlib.sha256(f"source-{offset+i}".encode()).hexdigest()
        inputs = {"session": session, "fingerprints": {"video_path": fingerprint}}
        current_fps = 59.94 if mixed and i % 2 else fps
        frames = int(duration * current_fps)
        width, height = (3840, 2160) if mixed and i % 2 else (1920, 1080)
        index_payload = {"video_path": source, "duration_s": duration, "fps": current_fps,
                         "frame_count": frames, "width": width, "height": height,
                         "timestamps_s": [j / current_fps for j in range(frames)]}
        key_map, artifact_map = {}, {}
        for number, stage in enumerate(("index", "calibration", "camera", "hands")):
            upstream = {} if stage == "index" else {"index": key_map["index"]}
            if stage in {"camera", "hands"}:
                upstream["calibration"] = key_map["calibration"]
            extra = {"frame_start": 0, "frame_end": frames} if stage == "hands" else {}
            task = Task(sid, stage, {**inputs, **extra}, configs.get(stage, {"backend": "pyav"}),
                        upstream=upstream, code_version=version)
            stamp = start + 10 + number * 3
            if excluded == "cached_upstream" and stage in {"index", "calibration", "camera"}:
                stamp = start - 30 + number * 3
            record = commit(root, task, index_payload if stage == "index" else {"data": stage}, stamp,
                            metrics={"model_loads": 1, "model_load_seconds": 0.5,
                                     "decode_work_s": 0.2} if stage in {"camera", "hands"} else {})
            commits[i, stage] = record
            key_map[stage] = task.key
            artifact_map[stage] = next(iter(record["artifacts"].values()))["path"]
        export_inputs = {**inputs, "index_path": artifact_map["index"],
                         "camera_path": artifact_map["camera"], "calibration_path": artifact_map["calibration"],
                         "hand_paths": [artifact_map["hands"]]}
        task = Task(sid, "export", export_inputs, configs, upstream=key_map, code_version=version)
        record = commit(root, task, {"labels": "57D"}, start + 90)
        record["cached"] = excluded == "cached_export"
        sessions[sid] = record
        commits[i, "export"] = record
        manifest.append(session)
    root.mkdir(exist_ok=True, parents=True)
    (root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in manifest))
    run = {"run_id": f"run-{node}-{offset}-{start}-{version}", "started_at": start, "finished_at": finish,
           "termination_reason": "completed", "sessions": sessions, "code_version": version}
    write(root / "output/latest-run.json", run)
    state = {"started_at": start - 10, "finished_at": finish + 20, "status": "finished", "returncode": 0,
             "owned_processes_stopped": True}
    write(root / "state.json", state)
    write(root / "preparation.json", {"node": node})
    return run, state, commits


def test_natural_complete_round_uses_real_ledger_and_both_wall_clocks(tmp_path):
    make_round(tmp_path)
    result = summary.build_summary([tmp_path])
    assert result["totals"]["fresh_real_complete_computations"] == 8
    assert result["totals"]["unique_real_sources"] == 8
    assert result["totals"]["unique_real_video_hours"] == pytest.approx(10 / 60)
    assert result["wall"]["pipeline_common_wall_s"] == 180
    assert result["wall"]["supervisor_common_wall_s"] == 210
    projection = result["projection"]
    assert projection["available"]
    expected = 100 / ((10 / 60) / (180 / 3600))
    assert projection["estimated_100h_pipeline_wall_hours"] == pytest.approx(expected)
    assert projection["estimated_100h_with_20_percent_reserve_hours"] == pytest.approx(expected / 0.8)
    assert result["rounds"][0]["verification"]["valid_commits"] == 40
    assert result["rounds"][0]["stages"]["hands"]["model_loads_observed"] == 8


def test_two_nodes_use_common_elapsed_not_sum_and_deduplicate_content(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_round(first)
    make_round(second, offset=8, start=1010, finish=1300, node="h20-9")
    result = summary.build_summary([first, second])
    assert result["totals"]["unique_real_sources"] == 16
    assert result["wall"]["pipeline_common_wall_s"] == 300
    assert result["wall"]["supervisor_common_wall_s"] == 330
    assert result["projection"]["unique_video_hours_per_pipeline_wall_hour"] == pytest.approx(4)
    assert result["projection"]["estimated_100h_pipeline_wall_hours"] == pytest.approx(25)


def test_duplicate_sources_are_recomputation_not_double_new_output(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_round(first)
    make_round(second, node="h20-9")
    result = summary.build_summary([first, second, first])
    assert result["round_count"] == 2 and result["duplicate_round_inputs_ignored"] == 1
    assert result["totals"]["fresh_real_complete_computations"] == 16
    assert result["totals"]["unique_real_sources"] == 8
    assert result["totals"]["recomputed_sources"] == 8
    assert result["totals"]["recomputed_video_hours"] == pytest.approx(10 / 60)
    assert result["projection"]["fresh_recomputation_video_hours_per_pipeline_wall_hour"] == pytest.approx(
        2 * result["projection"]["unique_video_hours_per_pipeline_wall_hour"])


def test_non_h20_nodes_are_discovered_from_explicit_metadata(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_round(first, count=1, node="cluster_3")
    run, state, _ = make_round(second, count=1, offset=1, node="cluster_4")
    write(first / "preparation.json", {"node_id": "cluster_3"})
    (second / "preparation.json").unlink()
    write(second / "state.json", {**state, "node_id": "cluster_4"})
    write(second / "output/latest-run.json", {**run, "config": {"cluster": {"node_id": "cluster_4"}}})
    result = summary.build_summary([first, second])
    assert [row["node"] for row in result["rounds"]] == ["cluster_3", "cluster_4"]
    assert result["totals"]["unique_real_sources"] == 2
    assert "conflicting_node_metadata" not in result["warnings"]


@pytest.mark.parametrize("metadata_file,metadata", [
    ("preparation.json", {"node": "h20-9"}),
    ("preparation.json", {"node_id": "h20-9"}),
    ("state.json", {"node_id": "h20-9"}),
    ("output/latest-run.json", {"config": {"cluster": {"node_id": "h20-9"}}}),
])
def test_each_supported_node_field_works_without_other_metadata(tmp_path, metadata_file, metadata):
    run, state, _ = make_round(tmp_path, count=1)
    (tmp_path / "preparation.json").unlink()
    base = {"state.json": state, "output/latest-run.json": run}.get(metadata_file, {})
    write(tmp_path / metadata_file, {**base, **metadata})
    assert summary.build_summary([tmp_path])["rounds"][0]["node"] == "h20-9"


def test_conflicting_or_private_node_metadata_is_not_guessed_or_disclosed(tmp_path):
    run, _, _ = make_round(tmp_path, count=1, node="cluster_3")
    write(tmp_path / "output/latest-run.json", {**run, "config": {"cluster": {"node_id": "cluster_4"}}})
    result = summary.build_summary([tmp_path])
    assert result["rounds"][0]["node"] == "unspecified"
    assert result["warnings"]["conflicting_node_metadata"] == 1
    write(tmp_path / "preparation.json", {"node": "/PRIVATE/NODE/PATH"})
    write(tmp_path / "output/latest-run.json", run)
    result = summary.build_summary([tmp_path])
    assert result["rounds"][0]["node"] == "unspecified"
    assert result["warnings"]["invalid_node_metadata"] == 1
    assert "PRIVATE" not in json.dumps(result) + summary.markdown(result)


@pytest.mark.parametrize("same_size", [True, False])
def test_corrupt_upstream_excludes_export_and_blocks_projection(tmp_path, same_size):
    _, _, commits = make_round(tmp_path)
    path = Path(commits[0, "camera"]["artifacts"]["camera"]["path"])
    data = path.read_bytes()
    path.write_bytes(b"x" + data[1:] if same_size else data + b"x")
    result = summary.build_summary([tmp_path])
    assert result["totals"]["fresh_real_complete_computations"] == 7
    assert result["statuses"]["incomplete"] == 1
    assert not result["projection"]["available"]
    reason = "artifact_hash_mismatch" if same_size else "artifact_size_or_digest_invalid"
    assert result["rounds"][0]["excluded_from_real_fresh"][reason] == 1


def test_missing_commit_cannot_be_replaced_by_successful_attempt_mirror(tmp_path):
    _, _, commits = make_round(tmp_path)
    row = commits[0, "camera"]
    (tmp_path / "output/tasks" / row["task_key"][:2] / row["task_key"] / "success.json").unlink()
    result = summary.build_summary([tmp_path])
    assert result["totals"]["unique_real_sources"] == 7
    assert result["rounds"][0]["excluded_from_real_fresh"]["missing_success_commit"] == 1


def test_committed_export_wins_after_worker_death_and_stale_mirror(tmp_path):
    run, _, commits = make_round(tmp_path)
    row = commits[0, "export"]
    directory = tmp_path / "output/tasks" / row["task_key"][:2] / row["task_key"]
    stale = {**row, "status": "running"}
    write(directory / "attempts" / row["attempt_id"] / "state.json", stale)
    sid = row["task"]["session_id"]
    run["sessions"][sid] = {**row, "cached": True, "recovered_after_worker_death": True}
    write(tmp_path / "output/latest-run.json", run)
    result = summary.build_summary([tmp_path])
    assert result["totals"]["unique_real_sources"] == 8
    assert result["rounds"][0]["stages"]["export"]["statuses"] == {"succeeded": 8}


@pytest.mark.parametrize("excluded,reason", [
    ("imported", "imported_or_mock_upstream"), ("synthetic", "synthetic"),
    ("cached_upstream", "cached_or_prior_run_upstream"), ("cached_export", "cached_export"),
])
def test_non_fresh_or_non_real_exports_do_not_enter_throughput(tmp_path, excluded, reason):
    make_round(tmp_path, excluded=excluded)
    result = summary.build_summary([tmp_path])
    assert result["statuses"]["succeeded"] == 8
    assert result["totals"]["fresh_real_complete_computations"] == 0
    assert result["rounds"][0]["excluded_from_real_fresh"][reason] == 8
    assert not result["projection"]["available"]


def test_tampered_task_key_is_not_trusted_even_with_intact_artifact(tmp_path):
    _, _, commits = make_round(tmp_path)
    row = commits[0, "hands"]
    path = tmp_path / "output/tasks" / row["task_key"][:2] / row["task_key"] / "success.json"
    row["task"]["config"]["threshold"] = 0.99
    write(path, row)
    result = summary.build_summary([tmp_path])
    assert result["totals"]["unique_real_sources"] == 7
    assert result["rounds"][0]["excluded_from_real_fresh"]["invalid_task_key"] == 1


def test_failed_incomplete_not_started_attempts_stay_separate(tmp_path):
    run, _, _ = make_round(tmp_path)
    manifest = tmp_path / "manifest.jsonl"
    for status in ("failed", "incomplete", "not_started"):
        sid = "PRIVATE-" + status
        with manifest.open("a") as stream:
            stream.write(json.dumps({"session_id": sid, "video_path": "/PRIVATE/original.mp4"}) + "\n")
        run["sessions"][sid] = {"status": status}
        if status == "not_started":
            continue
        task = Task(sid, "hands", {}, {"backend": "wilor"}, code_version="test-v1")
        record = {"task_key": task.key, "attempt_id": status, "task": task.to_dict(), "started_at": 1050,
                  "status": "failed" if status == "failed" else "running"}
        if status == "failed":
            record.update(finished_at=1060, elapsed_s=10, error_type="ValueError",
                          error="PRIVATE /secret/path: decode failed")
        write(tmp_path / "output/tasks" / task.key[:2] / task.key / "attempts" / status / "state.json", record)
    write(tmp_path / "output/latest-run.json", run)
    result = summary.build_summary([tmp_path])
    assert result["statuses"] == {"succeeded": 8, "failed": 1, "incomplete": 1, "not_started": 1}
    assert result["rounds"][0]["stages"]["hands"]["statuses"]["incomplete"] == 1
    assert not result["projection"]["available"]
    assert "PRIVATE" not in json.dumps(result)
    assert "PRIVATE" not in summary.markdown(result)


@pytest.mark.parametrize("status", ["deadline", "interrupted", "error"])
def test_deadline_never_becomes_production_eta(tmp_path, status):
    _, state, _ = make_round(tmp_path)
    state["status"] = status
    write(tmp_path / "state.json", state)
    result = summary.build_summary([tmp_path])
    assert result["totals"]["unique_real_sources"] == 8
    assert not result["projection"]["available"]
    assert result["projection"]["estimated_100h_pipeline_wall_hours"] is None


def test_mixed_conditions_are_counted_without_apportioning_wall_or_30fps_conversion(tmp_path):
    make_round(tmp_path, mixed=True)
    result = summary.build_summary([tmp_path])
    assert len(result["conditions"]) == 2
    assert {x["native_fps"] for x in result["conditions"]} == {"30", "59.94"}
    assert result["projection"]["mixed_condition_wall_not_allocated"]
    assert all(not any("wall" in k or "estimated" in k for k in x) for x in result["conditions"])
    assert "不把约60fps" in result["projection"]["fps_conversion"]


def test_mixed_code_versions_block_projection(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_round(first)
    make_round(second, offset=8, node="h20-9", version="test-v2")
    result = summary.build_summary([first, second])
    assert "missing_or_mixed_code_versions" in result["projection"]["blocked_reasons"]


def test_gpu_statistics_and_missing_cards_are_not_filled_with_zero(tmp_path):
    make_round(tmp_path)
    rows = [{"timestamp": 1000 + i, "gpus": [{"index": 0, "utilization_percent": value,
                                              "memory_used_mib": 100 + 2 * value, "memory_total_mib": 1000}]}
            for i, value in enumerate([0, 50, 100])]
    (tmp_path / "resources.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\nbroken\n")
    result = summary.build_summary([tmp_path])
    gpus = result["rounds"][0]["gpu"]["gpus"]
    assert gpus[0]["utilization_percent"]["mean"] == 50
    assert gpus[0]["utilization_percent"]["p95"] == 95
    assert gpus[0]["memory_used_mib"]["p50"] == 200
    assert gpus[0]["memory_used_mib"]["max"] == 300
    assert gpus[7]["samples"] == 0 and gpus[7]["utilization_percent"]["mean"] is None
    assert result["warnings"]["malformed_telemetry"] == 1


def test_runtime_queue_service_load_and_idle_metrics(tmp_path):
    make_round(tmp_path)
    runtime = tmp_path / "output/runtime"
    runtime.mkdir()
    events = [{"time": 1005, "event": "submitted", "scheduler_wait_s": 2},
              {"time": 1008, "event": "completed", "execution": {"queue_wait_s": 3}},
              {"time": 1009, "event": "worker_restarted"}]
    (runtime / "executor-events.jsonl").write_text("\n".join(json.dumps(row) for row in events))
    rows = [{"unix_s": 1000, "event": "started"}, {"unix_s": 1001, "event": "ready"},
            {"unix_s": 1002, "event": "request_started", "request_id": "r"},
            {"unix_s": 1004, "event": "request_succeeded", "request_id": "r",
             "metrics": {"model_loads": 1, "model_load_seconds": 1.5}},
            {"unix_s": 1010, "event": "stopped"}]
    service = runtime / "geometry-0/model"
    service.mkdir(parents=True)
    (service / "lifecycle.jsonl").write_text("\n".join(json.dumps({**row, "service_id": "s"}) for row in rows))
    (service.parent / "pool.jsonl").write_text(json.dumps({"event": "evicted", "reason": "memory_budget",
                                                         "unix_s": 1011}))
    result = summary.build_summary([tmp_path])["rounds"][0]["runtime"]
    assert result["scheduler_wait_s"]["mean"] == 2
    assert result["worker_queue_wait_s"]["mean"] == 3
    assert result["worker_restarts"] == 1
    assert result["resident_service_count"] == 1
    assert result["service_lifetime_s"]["sum"] == 10
    assert result["service_busy_s"]["sum"] == 2
    assert result["service_idle_s"]["sum"] == 7
    assert result["resident_model_loads_observed"] == 1
    assert result["resident_model_load_seconds_observed"] == 1.5
    assert result["evictions"] == {"memory_budget": 1}


def test_output_is_aggregate_only_no_paths_ids_fingerprints_or_error_text(tmp_path):
    _, _, commits = make_round(tmp_path)
    result = summary.build_summary([tmp_path])
    text = json.dumps(result) + summary.markdown(result)
    assert "PRIVATE" not in text
    assert str(tmp_path) not in text
    assert commits[0, "export"]["task_key"] not in text
    fingerprint = commits[0, "export"]["task"]["inputs"]["fingerprints"]["video_path"]
    assert fingerprint not in text
