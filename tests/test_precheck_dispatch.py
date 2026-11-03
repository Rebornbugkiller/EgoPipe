"""真实派发账本/准入回归；下游标注调用被替换，不启动 GPU 或外部 API。"""

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ego_pipeline.caption import service as caption_service
from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import dispatch, output, service
from ego_pipeline.precheck.intervals import summarize
from ego_pipeline.precheck.settings import policy_key, validate_settings
from ego_pipeline.store import write_json


@pytest.fixture(autouse=True)
def prohibit_real_annotation(monkeypatch):
    from ego_pipeline import pipeline

    monkeypatch.setattr(
        caption_service, "run_caption", lambda *a, **k: pytest.fail("real caption is forbidden")
    )
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: pytest.fail("real geometry is forbidden"))


def publish(
    tmp_path,
    name="one",
    spans=((10.0, 11.0), (12.0, 13.0), (14.0, 15.0)),
    *,
    analysis_overrides=None,
    admission_policy="technical_only",
    basis=None,
):
    video = tmp_path / "source.mp4"
    if not video.exists():
        video.write_bytes(b"synthetic test source; no decoding or inference")
    config = validate_settings(
        {
            "schema_version": "ego.precheck.v2",
            "mode": "enforce",
            "admission_policy": admission_policy,
            "interval_policy": {"timestamp_gap_s": 2.0},
        }
    )
    config_path = tmp_path / (
        "precheck-technical.json" if admission_policy == "technical_only" else "precheck.json"
    )
    write_json(config_path, config)
    caption_config = tmp_path / "caption.json"
    if not caption_config.exists():
        caption_config.write_text("{}")
    source = {
        "source_id": "source",
        "video_path": str(video),
        "sha256": file_digest(video),
        "provenance": {"catalog_import_id": "a" * 64},
    }
    routes = {}
    for route in ("caption", "handpose"):
        rows = [
            {
                "interval_id": digest([route, a, b])[:24],
                "start_s": a,
                "end_s": b,
                "source_frame_range": [round((a - 10) * 10), round((b - 10) * 10)],
                "decision": "pass",
                "reasons": ["synthetic"],
                "admission_basis": basis
                or ("technical" if admission_policy == "technical_only" else "technical"),
                "validation_status": "engineering_only",
            }
            for a, b in spans
        ]
        routes[route] = summarize(rows)
    report = {
        "schema_version": "ego.precheck.v2",
        "source": source,
        "routes": routes,
        "analysis": {
            "status": "complete",
            "coverage": {"decode": "full"},
            "hand_status": "complete",
            "metadata": {
                "start_s": 10.0,
                "end_s": 15.0,
                "duration_s": 5.0,
                "frame_count": 50,
                "width": 640,
                "height": 480,
                "last_frame_duration_s": 0.1,
            },
        },
        "analysis_key": digest(
            {"source_sha256": source["sha256"], "recipe": service.analysis_identity(config)}
        ),
        "technical_key": digest(
            {"source_sha256": source["sha256"], "recipe": service.technical_identity(config)}
        ),
        "policy_key": policy_key(config),
        "rules_revision": config["technical_revision"],
        "report_id": digest([name, routes]),
        "base_routes": routes,
    }
    if admission_policy == "technical_only":
        report["admission_policy"] = admission_policy
    report["analysis_dir"] = str(tmp_path / ("analysis-" + name))
    report["analysis"].update(observations_path="observations.jsonl", frame_timeline_path="timeline.jsonl")
    report["analysis"].update(analysis_overrides or {})
    Path(report["analysis_dir"]).mkdir()
    (Path(report["analysis_dir"]) / "observations.jsonl").write_text('{"timestamp_s":10,"kind":"uniform"}\n')
    (Path(report["analysis_dir"]) / "timeline.jsonl").write_text(
        "".join(
            json.dumps({"timestamp_s": i / 10, "frame_index": i - 100, "pts": i, "time_base": "1/10"}) + "\n"
            for i in range(100, 150)
        )
    )
    write_json(Path(report["analysis_dir"]) / "analysis.json", report["analysis"])
    root = tmp_path / "precheck"
    snapshot = root / "runs" / name
    output.publish(snapshot, [report], config, {})
    write_json(root / "latest.json", {"snapshot": str(snapshot)})
    return {
        "root": root,
        "snapshot": snapshot,
        "config": config_path,
        "caption": caption_config,
        "output": tmp_path / "dispatch",
    }


def prepare(batch, *, launch=False, max_workers=2):
    return dispatch.dispatch_once(
        batch["root"],
        batch["config"],
        batch["output"],
        caption_config=batch["caption"],
        launch=launch,
        max_workers=max_workers,
    )


def jobs(batch):
    with dispatch._db(batch["output"]) as db:
        return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY start_s")]


def mock_caption(monkeypatch, callback=None):
    calls = []

    def run(manifest, destination, config):
        calls.append((str(manifest), str(destination)))
        if callback:
            callback(manifest, destination, config)
        return {"status": "succeeded", "sessions": {"synthetic": {"status": "succeeded"}}}

    monkeypatch.setattr(caption_service, "run_caption", run)
    return calls


def test_prepare_only_saves_receipt_before_reservations_and_starts_no_annotation(tmp_path, monkeypatch):
    batch = publish(tmp_path)
    original_db = dispatch._db

    def observed_db(root):
        receipts = list((Path(root) / "receipts").glob("*.json"))
        assert not receipts or json.loads(receipts[0].read_text())["records"]
        return original_db(root)

    monkeypatch.setattr(dispatch, "_db", observed_db)
    original_popen = subprocess.Popen

    def reject_worker(args, **kwargs):
        if "precheck-dispatch-worker" in args:
            pytest.fail("prepare-only spawned a worker")
        return original_popen(args, **kwargs)

    monkeypatch.setattr(dispatch.subprocess, "Popen", reject_worker)
    result = prepare(batch)
    assert len(result["new_reservations"]) == 3 and not result["launched"]
    assert {row["state"] for row in jobs(batch)} == {"prepared"}
    assert not list(batch["output"].rglob("annotations"))


def test_same_snapshot_is_idempotent_and_does_not_mutate_referenced_receipt(tmp_path, monkeypatch):
    batch = publish(tmp_path)
    first = prepare(batch)
    row = jobs(batch)[0]
    payload = json.loads(row["payload"])
    receipt_hash = file_digest(payload["receipt"])
    second = prepare(batch)
    assert not second["new_reservations"] and len(jobs(batch)) == len(first["new_reservations"])
    assert file_digest(payload["receipt"]) == receipt_hash
    calls = mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"
    assert len(calls) == 1


def test_new_snapshot_rebinds_unstarted_job_without_duplicate_or_output_change(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    original = jobs(batch)[0]
    original_output = json.loads(original["payload"])["output"]
    batch = publish(tmp_path, "two", spans=((10.0, 12.0),))
    result = prepare(batch)
    assert not result["new_reservations"]
    current = jobs(batch)
    assert len(current) == 1 and current[0]["job_key"] == original["job_key"]
    assert json.loads(current[0]["payload"])["output"] == original_output
    assert json.loads(current[0]["payload"])["entry"]["snapshot"] == str(batch["snapshot"])
    mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], current[0]["job_key"])["status"] == "complete"


def test_changed_split_overlapping_existing_reservation_stays_pending(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    batch = publish(tmp_path, "two", spans=((11.0, 13.0),))
    result = prepare(batch)
    assert len(result["new_reservations"]) == 1 and len(jobs(batch)) == 2
    assert result["overlap_pending"][0]["reason"] == "prior_interval_reservation"


@pytest.mark.parametrize("target", ["manifest", "receipt", "precheck_config", "downstream_config"])
def test_tampered_dispatch_evidence_never_calls_annotation(tmp_path, monkeypatch, target):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    row = jobs(batch)[0]
    payload = json.loads(row["payload"])
    path = Path(payload[target])
    path.write_text(path.read_text() + "\n")
    calls = mock_caption(monkeypatch)
    with pytest.raises(ValueError, match="已变化"):
        dispatch.run_worker(batch["output"], row["job_key"])
    assert not calls and jobs(batch)[0]["state"] == "failed"


def test_mixed_contracts_fail_before_any_receipt_or_reservation(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    manifest = batch["snapshot"] / "accepted.caption.jsonl"
    row = json.loads(manifest.read_text())
    row["schema_version"] = "ego.precheck.v1"
    with manifest.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        prepare(batch)
    assert not batch["output"].exists()


def test_worker_lock_excludes_another_process(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    key = jobs(batch)[0]["job_key"]
    code = (
        "import json,sys; from ego_pipeline.precheck import dispatch; "
        "dispatch._run_worker_locked=lambda *a: {'status':'unexpected_lock_entry'}; "
        "print(json.dumps(dispatch.run_worker(sys.argv[1],sys.argv[2])))"
    )
    with dispatch._job_lock(batch["output"], key):
        child = subprocess.run(
            [sys.executable, "-c", code, str(batch["output"]), key],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert json.loads(child.stdout)["status"] == "already_running"
    assert jobs(batch)[0]["state"] == "prepared"


@pytest.mark.parametrize("max_workers", [1, 2])
def test_worker_capacity_is_enforced_under_concurrent_claims(tmp_path, monkeypatch, max_workers):
    batch = publish(tmp_path)
    prepare(batch, max_workers=max_workers)
    first, second = jobs(batch)[:2]
    entered, release = threading.Event(), threading.Event()

    def blocked(*_):
        entered.set()
        assert release.wait(10)

    calls = mock_caption(monkeypatch, blocked)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(dispatch.run_worker, batch["output"], first["job_key"])
        assert entered.wait(10)
        result = dispatch.run_worker(batch["output"], second["job_key"])
        assert result["status"] == "capacity_pending"
        assert len(calls) == 1
        release.set()
        assert pending.result(timeout=10)["status"] == "complete"
    assert next(row for row in jobs(batch) if row["job_key"] == second["job_key"])["state"] == "prepared"


def test_dispatch_launches_at_most_requested_workers(tmp_path, monkeypatch):
    batch = publish(tmp_path)
    spawned = []
    original_popen = subprocess.Popen

    def fake_popen(args, **kwargs):
        if "precheck-dispatch-worker" not in args:
            return original_popen(args, **kwargs)
        spawned.append(args)
        return type("Child", (), {"pid": 900000 + len(spawned)})()

    monkeypatch.setattr(dispatch.subprocess, "Popen", fake_popen)
    result = prepare(batch, launch=True, max_workers=2)
    assert len(result["launched"]) == len(spawned) == 1


def test_distinct_routes_can_launch_one_worker_each_with_global_limit_two(tmp_path, monkeypatch):
    batch = publish(tmp_path)
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps({"scheduler": "streaming", "task_key_version": 2, "long_video": {"enabled": True}})
    )
    original_popen, spawned = subprocess.Popen, []

    def fake_popen(args, **kwargs):
        if "precheck-dispatch-worker" not in args:
            return original_popen(args, **kwargs)
        spawned.append(args[-1])
        return type("Child", (), {"pid": 900000 + len(spawned)})()

    monkeypatch.setattr(dispatch.subprocess, "Popen", fake_popen)
    result = dispatch.dispatch_once(
        batch["root"],
        batch["config"],
        batch["output"],
        geometry_config=geometry,
        caption_config=batch["caption"],
        max_workers=2,
        launch=True,
    )
    by_key = {row["job_key"]: row["route"] for row in jobs(batch)}
    assert len(result["launched"]) == len(spawned) == 2
    assert {by_key[key] for key in spawned} == {"handpose", "caption"}


def test_dead_worker_resumes_same_job_and_output(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    row = jobs(batch)[0]
    payload = json.loads(row["payload"])
    with dispatch._db(batch["output"]) as db:
        db.execute(
            "UPDATE jobs SET state='running',pid=?,pid_start=? WHERE job_key=?",
            (99999999, "dead", row["job_key"]),
        )
    calls = mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"
    assert calls == [(payload["manifest"], payload["output"])]
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "already_complete"
    assert len(calls) == 1


def test_hard_process_exit_leaves_recoverable_job_with_original_output(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    row = jobs(batch)[0]
    payload = json.loads(row["payload"])
    code = (
        "import os,sys; from ego_pipeline.precheck import dispatch; "
        "from ego_pipeline.caption import service; "
        "service.run_caption=lambda *a,**k: os._exit(91); "
        "dispatch.run_worker(sys.argv[1],sys.argv[2])"
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(batch["output"]), row["job_key"]],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert child.returncode == 91, child.stderr
    after_crash = jobs(batch)[0]
    assert after_crash["state"] == "running" and dispatch._start(after_crash["pid"]) is None
    calls = mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"
    assert calls == [(payload["manifest"], payload["output"])]
    assert len(jobs(batch)) == 1


def test_concurrent_dispatcher_cannot_duplicate_reservations(tmp_path, monkeypatch):
    batch = publish(tmp_path)
    original_recipe = dispatch._recipe
    entered, release = threading.Event(), threading.Event()

    def blocked_recipe(*args):
        entered.set()
        assert release.wait(10)
        return original_recipe(*args)

    monkeypatch.setattr(dispatch, "_recipe", blocked_recipe)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(prepare, batch)
        assert entered.wait(10)
        with pytest.raises(RuntimeError, match="其他进程"):
            prepare(batch)
        release.set()
        assert len(first.result(timeout=10)["new_reservations"]) == 3
    assert len(jobs(batch)) == 3


def test_failed_worker_can_retry_same_reserved_output_without_duplicate(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    row = jobs(batch)[0]
    attempted = []

    def transient_failure(manifest, destination, config):
        attempted.append(str(destination))
        if len(attempted) == 1:
            raise RuntimeError("synthetic transient failure")

    mock_caption(monkeypatch, transient_failure)
    with pytest.raises(RuntimeError, match="transient"):
        dispatch.run_worker(batch["output"], row["job_key"])
    assert jobs(batch)[0]["state"] == "failed"
    with pytest.raises(ValueError, match="显式重试"):
        dispatch.run_worker(batch["output"], row["job_key"])
    dispatch.retry_job(batch["output"], row["job_key"])
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"
    assert len(jobs(batch)) == 1 and attempted[0] == attempted[1]


@pytest.mark.parametrize(
    "failure",
    [
        "empty",
        "admission_stopped",
        "deadline_exceeded",
        "failed",
        "failed_sources",
        "not_started",
        "incomplete",
    ],
)
def test_geometry_incomplete_or_empty_execution_is_never_complete(tmp_path, monkeypatch, failure):
    from ego_pipeline import pipeline

    batch = publish(tmp_path, spans=((10.0, 12.0),))
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps({"scheduler": "streaming", "task_key_version": 2, "long_video": {"enabled": True}})
    )
    dispatch.dispatch_once(
        batch["root"], batch["config"], batch["output"], geometry_config=geometry, launch=False
    )
    row = jobs(batch)[0]
    result = {
        "finished_at": 1.0,
        "termination_reason": "completed",
        "sessions": {"clip": {"status": "succeeded"}},
        "succeeded": 1,
        "failed": 0,
        "failed_sources": 0,
        "not_started": 0,
        "incomplete": 0,
    }
    if failure == "empty":
        result["sessions"] = {}
    elif failure in {"admission_stopped", "deadline_exceeded"}:
        result["termination_reason"] = failure
    else:
        result[failure] = 1
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: result)
    with pytest.raises(RuntimeError, match="几何未完整成功"):
        dispatch.run_worker(batch["output"], row["job_key"])
    assert jobs(batch)[0]["state"] == "failed"


def test_geometry_success_ignores_superseded_parent_and_keeps_interval_receipt(tmp_path, monkeypatch):
    from ego_pipeline import pipeline

    batch = publish(tmp_path, spans=((10.0, 12.0),))
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps({"scheduler": "streaming", "task_key_version": 2, "long_video": {"enabled": True}})
    )
    dispatch.dispatch_once(
        batch["root"], batch["config"], batch["output"], geometry_config=geometry, launch=False
    )
    row = jobs(batch)[0]

    def annotation(sessions, config, destination):
        assert list((Path(destination) / "precheck-admissions").glob("*.json"))
        assert len(sessions) == 1 and sessions[0].allowed_intervals[0]["source_frame_range"] == [0, 20]
        return {
            "finished_at": 1.0,
            "termination_reason": "completed",
            "sessions": {
                "old-parent": {"status": "failed", "superseded_by_split": True},
                "leaf": {
                    "status": "succeeded",
                    "clip": {
                        "source_id": "source",
                        "source_frame_range": [0, 20],
                        "start_s": 10.0,
                        "end_s": 12.0,
                    },
                },
            },
            "sources": {"source": {"source_id": "source", "status": "succeeded", "clip_ids": ["leaf"]}},
            "succeeded": 1,
            "failed": 0,
            "failed_sources": 0,
            "not_started": 0,
            "incomplete": 0,
        }

    monkeypatch.setattr(pipeline, "run_pipeline", annotation)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"


@pytest.mark.parametrize("count", [0, 17, True, 1.5])
def test_invalid_worker_limit_creates_no_state(tmp_path, count):
    batch = publish(tmp_path)
    with pytest.raises(ValueError, match="max_workers"):
        prepare(batch, max_workers=count)
    assert not batch["output"].exists()


def failed_job(batch, monkeypatch):
    prepare(batch)
    row = jobs(batch)[0]
    mock_caption(monkeypatch, lambda *_: (_ for _ in ()).throw(RuntimeError("preserve original failure")))
    with pytest.raises(RuntimeError, match="original failure"):
        dispatch.run_worker(batch["output"], row["job_key"])
    return jobs(batch)[0]


def test_explicit_retry_appends_history_keeps_output_and_freezes_new_config(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    row = failed_job(batch, monkeypatch)
    previous = json.loads(row["payload"])
    config = tmp_path / "caption-corrected.json"
    config.write_text('{"concurrency":2}')
    result = dispatch.retry_job(batch["output"], row["job_key"], downstream_config=config)
    current = jobs(batch)[0]
    payload = json.loads(current["payload"])
    assert current["state"] == "prepared" and result["launched"] == []
    assert payload["output"] == previous["output"] and payload["entry"] == previous["entry"]
    assert payload["original_job_identity"]["job_key"] == row["job_key"]
    assert Path(payload["downstream_config"]).read_bytes() == config.read_bytes()
    audit = json.loads(Path(result["history"]).read_text())
    assert audit["previous_payload"] == previous
    assert json.loads(Path(audit["previous_result"]).read_text())["error"] == "preserve original failure"
    mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "complete"
    assert len(jobs(batch)) == 1
    assert Path(audit["previous_result"]).is_file()
    with pytest.raises(ValueError, match="complete"):
        dispatch.retry_job(batch["output"], row["job_key"], downstream_config=config)
    assert jobs(batch)[0]["state"] == "complete"


def test_explicit_retry_can_refresh_proof_only_for_identical_source_interval(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    row = failed_job(batch, monkeypatch)
    old_entry = json.loads(row["payload"])["entry"]
    current_batch = publish(tmp_path, "two", spans=((10.0, 12.0),))
    result = dispatch.retry_job(
        batch["output"],
        row["job_key"],
        run_dir=current_batch["root"],
        precheck_config=current_batch["config"],
    )
    payload = json.loads(jobs(batch)[0]["payload"])
    assert result["job_key"] == row["job_key"]
    assert payload["entry"]["snapshot"] != old_entry["snapshot"]
    assert payload["entry"]["source_frame_range"] == old_entry["source_frame_range"]
    assert payload["entry"]["start_s"] == old_entry["start_s"]


def test_retry_rejects_expanded_or_shifted_new_proof_and_preserves_failure(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    row = failed_job(batch, monkeypatch)
    current = publish(tmp_path, "two", spans=((11.0, 13.0),))
    with pytest.raises(ValueError, match="同原始区间"):
        dispatch.retry_job(
            batch["output"], row["job_key"], run_dir=current["root"], precheck_config=current["config"]
        )
    assert jobs(batch)[0]["state"] == "failed" and jobs(batch)[0]["payload"] == row["payload"]
    assert not (batch["output"] / "jobs" / row["job_key"] / "retry-history").exists()


def test_retry_cli_is_explicit_and_does_not_launch_by_default(tmp_path, monkeypatch, capsys):
    from ego_pipeline import cli

    calls = []
    monkeypatch.setattr(dispatch, "retry_job", lambda *a, **k: calls.append((a, k)) or {"status": "prepared"})
    assert cli.main(["precheck-dispatch-retry", "--output", str(tmp_path), "--job-key", "a" * 64]) == 0
    assert calls[0][1]["launch"] is False
    assert json.loads(capsys.readouterr().out)["status"] == "prepared"


def retire(batch):
    return dispatch.retire_unstarted_reservations(batch["output"], batch["root"], batch["config"])


def test_exact_interval_still_current_is_never_retired(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    old = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 12.0),))
    result = retire(batch)
    assert not result["retired"] and result["retained"][0]["reason"] == "exact_interval_still_admitted"
    assert jobs(batch) == [old]


def test_partial_current_snapshot_cannot_retire_an_absent_source(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    old = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    _, reports, config = service.load_snapshot(batch["root"])
    reports[0]["source"]["source_id"] = "different-current-source"
    reports[0]["report_id"] = digest(reports[0]["source"])
    current = batch["root"] / "runs" / "partial-other-source"
    output.publish(current, reports, config, {})
    write_json(batch["root"] / "latest.json", {"snapshot": str(current)})
    result = retire(batch)
    assert (
        not result["retired"] and result["retained"][0]["reason"] == "source_not_verified_in_current_snapshot"
    )
    assert jobs(batch) == [old]
    assert not prepare(batch)["new_reservations"]  # Same content under a new ID remains protected.


@pytest.mark.parametrize(
    "analysis", [{"status": "error"}, {"coverage": {"decode": "incomplete"}}, {"media_invalid": True}]
)
def test_failed_or_incomplete_current_analysis_cannot_authorize_retirement_even_with_matching_key(
    tmp_path, analysis
):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    old = jobs(batch)[0]
    old_entry = json.loads(old["payload"])["entry"]
    batch = publish(tmp_path, "failed-current", spans=(), analysis_overrides=analysis)
    current = service.load_snapshot(batch["root"])[1][0]
    assert current["source"]["sha256"] == old_entry["source_sha256"]
    assert current["analysis_key"] == old_entry["analysis_key"]
    assert all(
        not service.read_jsonl(batch["snapshot"] / f"accepted.{route}.jsonl")
        for route in ("caption", "handpose")
    )
    result = retire(batch)
    assert (
        not result["retired"] and result["retained"][0]["reason"] == "source_not_verified_in_current_snapshot"
    )
    assert jobs(batch) == [old] and not list(batch["output"].rglob("retirement.json"))


@pytest.mark.parametrize("tamper", ["caption", "handpose", "archive"])
def test_retirement_verifies_whole_current_batch_before_any_mutation(tmp_path, tamper):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    old = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    if tamper == "archive":
        (tmp_path / "analysis-two" / "observations.jsonl").write_text("tampered")
    else:
        (batch["snapshot"] / f"accepted.{tamper}.jsonl").write_text("")
    with pytest.raises(ValueError):
        retire(batch)
    assert jobs(batch) == [old]
    assert not list(batch["output"].rglob("retirement.json"))


@pytest.mark.parametrize("state", ["running", "complete", "failed", "not_selected"])
def test_retirement_never_releases_started_or_protected_states(tmp_path, state):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    row = jobs(batch)[0]
    with dispatch._db(batch["output"]) as db:
        db.execute("UPDATE jobs SET state=? WHERE job_key=?", (state, row["job_key"]))
    old = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    assert not retire(batch)["retired"] and jobs(batch) == [old]
    result = prepare(batch)
    assert not result["new_reservations"] and len(result["overlap_pending"]) == 2


@pytest.mark.parametrize("artifact", ["pid", "tasks", "summary", "symlink", "unknown_result"])
def test_retirement_requires_proof_of_no_downstream_execution(tmp_path, artifact):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    row = jobs(batch)[0]
    directory = batch["output"] / "jobs" / row["job_key"]
    if artifact == "pid":
        with dispatch._db(batch["output"]) as db:
            db.execute("UPDATE jobs SET pid=? WHERE job_key=?", (99999999, row["job_key"]))
    elif artifact == "unknown_result":
        write_json(directory / "result.json", {"status": "failed", "error": "unknown history"})
    elif artifact == "symlink":
        (directory / "annotations").mkdir()
        (directory / "annotations" / "outside").symlink_to(tmp_path / "source.mp4")
    else:
        target = (
            directory
            / "annotations"
            / ("cache/tasks/task/state.json" if artifact == "tasks" else "latest-run.json")
        )
        write_json(target, {"status": "running"})
    old = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    result = retire(batch)
    assert not result["retired"] and result["retained"] and jobs(batch) == [old]
    assert not prepare(batch)["new_reservations"]


def test_retry_of_real_failure_keeps_overlap_protection_even_after_pid_cleared(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    row = failed_job(batch, monkeypatch)
    dispatch.retry_job(batch["output"], row["job_key"])
    assert jobs(batch)[0]["pid"] is None and jobs(batch)[0]["state"] == "prepared"
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    result = retire(batch)
    assert not result["retired"] and "历史结果不能证明" in result["retained"][0]["reason"]
    assert not prepare(batch)["new_reservations"]


def test_retirement_accepts_verified_retry_history_of_pre_annotation_stale(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    row = jobs(batch)[0]
    directory = batch["output"] / "jobs" / row["job_key"]
    with dispatch._db(batch["output"]) as db:
        db.execute("UPDATE jobs SET state='stale_admission' WHERE job_key=?", (row["job_key"],))
    # Historical workers encoded this state only when annotation_started was still false.
    write_json(directory / "result.json", {"status": "stale_admission", "error": "old proof"})
    retry = dispatch.retry_job(batch["output"], row["job_key"])
    before = file_digest(retry["history"])
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    result = retire(batch)
    assert len(result["retired"]) == 1 and file_digest(retry["history"]) == before
    assert json.loads(Path(result["retired"][0]["history"]).read_text())["unstarted_evidence"]["retry_audits"]


def test_retirement_respects_worker_lock_and_leaves_all_evidence(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 14.0),))
    prepare(batch)
    row = jobs(batch)[0]
    batch = publish(tmp_path, "two", spans=((10.0, 11.0), (12.0, 14.0)))
    with dispatch._job_lock(batch["output"], row["job_key"]):
        result = retire(batch)
    assert not result["retired"] and result["retained"]
    assert jobs(batch) == [row]


@pytest.mark.parametrize("state", ["failed", "stale_admission", "superseded_unstarted", "not_selected"])
def test_worker_allowlist_cannot_bypass_explicit_retry_or_retirement(tmp_path, state):
    batch = publish(tmp_path, spans=((10.0, 12.0),))
    prepare(batch)
    row = jobs(batch)[0]
    with dispatch._db(batch["output"]) as db:
        db.execute("UPDATE jobs SET state=? WHERE job_key=?", (state, row["job_key"]))
    before = jobs(batch)[0]
    with pytest.raises(ValueError, match="状态不能直接启动"):
        dispatch.run_worker(batch["output"], row["job_key"])
    assert jobs(batch) == [before]
    assert not (batch["output"] / "jobs" / row["job_key"] / "result.json").exists()


def test_retire_cli_invokes_only_explicit_retirement(tmp_path, monkeypatch, capsys):
    from ego_pipeline import cli

    calls = []
    monkeypatch.setattr(
        dispatch, "retire_unstarted_reservations", lambda *a: calls.append(a) or {"retired": []}
    )
    assert (
        cli.main(
            [
                "precheck-dispatch-retire",
                "--output",
                str(tmp_path),
                "--run-dir",
                str(tmp_path / "qc"),
                "--config",
                str(tmp_path / "precheck.json"),
            ]
        )
        == 0
    )
    assert calls == [(str(tmp_path), str(tmp_path / "qc"), str(tmp_path / "precheck.json"))]
    assert json.loads(capsys.readouterr().out) == {"retired": []}


def test_technical_parent_subtracts_completed_and_real_failed_across_recipes(tmp_path, monkeypatch):
    batch = publish(tmp_path, spans=((11.0, 12.0), (13.0, 14.0)))
    prepare(batch)
    original = jobs(batch)
    mock_caption(monkeypatch)
    dispatch.run_worker(batch["output"], original[0]["job_key"])

    def failed(*_):
        raise RuntimeError("real downstream failure")

    mock_caption(monkeypatch, failed)
    with pytest.raises(RuntimeError, match="real downstream"):
        dispatch.run_worker(batch["output"], original[1]["job_key"])
    protected = jobs(batch)
    assert [row["state"] for row in protected] == ["complete", "failed"]
    before = {row["job_key"]: row for row in protected}
    recipe = dispatch._recipe
    monkeypatch.setattr(dispatch, "_recipe", lambda *a: digest([recipe(*a), "new recipe"]))
    batch = publish(tmp_path, "technical", spans=((10.0, 15.0),), admission_policy="technical_only")
    result = prepare(batch)
    assert len(result["new_reservations"]) == 3
    current = {row["job_key"]: row for row in jobs(batch)}
    assert all(current[key] == row for key, row in before.items())
    children = [json.loads(current[key]["payload"])["entry"] for key in result["new_reservations"]]
    assert [(e["start_s"], e["end_s"], e["source_frame_range"]) for e in children] == [
        (10.0, 11.0, [0, 10]),
        (12.0, 13.0, [20, 30]),
        (14.0, 15.0, [40, 50]),
    ]
    assert {c["state"] for pending in result["overlap_pending"] for c in pending["conflicts"]} == {
        "complete",
        "failed",
    }
    canonical = service.read_jsonl(batch["snapshot"] / "accepted.caption.jsonl")
    assert len(canonical) == 1 and canonical[0]["source_frame_range"] == [0, 50]
    for child in children:
        service.verify_admission(child, route="caption", config=dispatch.load_settings(batch["config"]))
        payload = json.loads(
            current[
                digest(
                    [
                        child["source_sha256"],
                        "caption",
                        child["start_s"],
                        child["end_s"],
                        current[result["new_reservations"][0]]["recipe"],
                    ]
                )
            ]["payload"]
        )
        receipt = json.loads(Path(payload["receipt"]).read_text())
        assert receipt["records"] == children and receipt["authorized_parents"] == canonical
        assert child["admission_parent"]["source_frame_range"] == [0, 50]


@pytest.mark.parametrize("basis", ["technical"])
def test_derived_technical_grant_is_strict_and_geometry_receipt_keeps_parent(tmp_path, basis):
    from ego_pipeline.precheck.admission import read_admitted_sessions

    batch = publish(tmp_path, spans=((10.0, 15.0),), admission_policy="technical_only", basis=basis)
    _, reports, config = service.load_snapshot(batch["root"])
    parent = service.read_jsonl(batch["snapshot"] / "accepted.handpose.jsonl")[0]
    child = output.derived_admission_record(parent, reports[0], 7, 23)
    assert child["admission_basis"] == basis
    assert child["start_s"] == 10.7 and child["end_s"] == 12.3
    assert output.derived_admission_record(parent, reports[0], 0, 50) == parent
    manifest = tmp_path / "derived.jsonl"
    output.write_jsonl(manifest, [child])
    sessions, receipt = read_admitted_sessions(manifest, batch["config"])
    assert sessions[0].allowed_intervals[0]["source_frame_range"] == [7, 23]
    record = receipt["records"][0]
    assert record["technical_result_scope"] == "authorized_parent_interval"
    assert record["technical_result"]["source_frame_range"] == [0, 50]
    assert receipt["admission_policy"] == "technical_only"
    for change in (
        {"start_s": 10.71},
        {"source_frame_range": [7, 51]},
        {"admission_basis": "ai_review"},
        {"admission_basis": "untrusted"},
        {"admission_policy": "content_review"},
        {"unexpected": True},
        {"admission_parent": {**child["admission_parent"], "end_s": 15.1}},
    ):
        with pytest.raises(ValueError):
            service.verify_admission({**child, **change}, route="handpose", config=config)
    with pytest.raises(ValueError):
        output.derived_admission_record({**parent, "admission_policy": "content_review"}, reports[0], 7, 23)
    with pytest.raises(ValueError):
        output.derived_admission_record({**parent, "admission_basis": "untrusted"}, reports[0], 7, 23)


def test_technical_child_refresh_after_new_snapshot_keeps_job_output_and_blocks_started_history(
    tmp_path, monkeypatch
):
    batch = publish(tmp_path, spans=((11.0, 12.0),))
    prepare(batch)
    mock_caption(monkeypatch)
    dispatch.run_worker(batch["output"], jobs(batch)[0]["job_key"])
    batch = publish(tmp_path, "technical", spans=((10.0, 15.0),), admission_policy="technical_only")
    prepare(batch)
    children = [row for row in jobs(batch) if row["state"] == "prepared"]
    started = children[1]
    annotations = Path(json.loads(started["payload"])["output"])
    annotations.mkdir()
    (annotations / "tasks").mkdir()
    untouched = dict(started)
    batch = publish(tmp_path, "next", spans=((10.0, 15.0),), admission_policy="technical_only")
    retirement = retire(batch)
    assert not retirement["retired"]
    result = prepare(batch)
    assert not result["new_reservations"]
    current = {row["job_key"]: row for row in jobs(batch)}
    assert current[started["job_key"]] == untouched
    old = children[0]
    payload, previous = json.loads(current[old["job_key"]]["payload"]), json.loads(old["payload"])
    assert payload["output"] == previous["output"]
    assert payload["entry"]["snapshot"] == str(batch["snapshot"])
    assert payload["entry"]["admission_parent"]["source_frame_range"] == [0, 50]
    assert payload["entry"]["source_frame_range"] == previous["entry"]["source_frame_range"]
    mock_caption(monkeypatch)
    assert dispatch.run_worker(batch["output"], old["job_key"])["status"] == "complete"


@pytest.mark.parametrize("old_policy", ["technical_only"])
def test_retire_exact_unstarted_old_config_before_new_technical_reservation(tmp_path, old_policy):
    batch = publish(tmp_path, spans=((10.0, 15.0),), admission_policy=old_policy)
    prepare(batch)
    original = jobs(batch)[0]
    old_payload = json.loads(original["payload"])
    old_receipt_sha = file_digest(old_payload["receipt"])
    if old_policy == "technical_only":
        # Same policy, but a separately frozen batch config is a different launch scope.
        old_config = tmp_path / "previous-frozen.json"
        old_config.write_bytes(batch["config"].read_bytes())
        with dispatch._db(batch["output"]) as db:
            old_payload["precheck_config"] = str(old_config)
            db.execute(
                "UPDATE jobs SET payload=? WHERE job_key=?", (json.dumps(old_payload), original["job_key"])
            )
    batch = publish(tmp_path, "next", spans=((10.0, 15.0),), admission_policy="technical_only")
    retirement = retire(batch)
    assert [r["job_key"] for r in retirement["retired"]] == [original["job_key"]]
    assert jobs(batch)[0]["state"] == "superseded_unstarted"
    assert file_digest(old_payload["receipt"]) == old_receipt_sha
    assert Path(retirement["retired"][0]["history"]).is_file()
    result = prepare(batch)
    assert result["new_reservations"] == [original["job_key"]]
    renewed = jobs(batch)[0]
    payload = json.loads(renewed["payload"])
    assert renewed["state"] == "prepared" and payload["output"] == old_payload["output"]
    assert payload["retirement_history"] == [retirement["retired"][0]["history"]]
    audit = json.loads(Path(payload["reservation_history"][0]).read_text())
    assert audit["previous_row"]["state"] == "superseded_unstarted"
    assert audit["receipt_sha256"] == file_digest(payload["receipt"])
    assert not prepare(batch)["new_reservations"]


def test_launch_filter_isolates_frozen_config_but_keeps_global_route_capacity(tmp_path, monkeypatch):
    first = publish(tmp_path, spans=((10.0, 11.0),))
    prepare(first)
    old = jobs(first)[0]
    previous_config = tmp_path / "previous-frozen.json"
    previous_config.write_bytes(first["config"].read_bytes())
    with dispatch._db(first["output"]) as db:
        payload = json.loads(old["payload"])
        payload["precheck_config"] = str(previous_config)
        db.execute("UPDATE jobs SET payload=? WHERE job_key=?", (json.dumps(payload), old["job_key"]))
    second = publish(tmp_path, "next", spans=((12.0, 13.0),), admission_policy="technical_only")
    prepare(second)
    selected = next(row for row in jobs(second) if row["job_key"] != old["job_key"])
    spawned = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "Popen",
        lambda args, **kwargs: spawned.append(args[-1]) or type("Child", (), {"pid": 99999999})(),
    )
    assert [
        row["job_key"] for row in dispatch.launch_pending(second["output"], precheck_config=second["config"])
    ] == [selected["job_key"]]
    assert spawned == [selected["job_key"]]
    with dispatch._db(second["output"]) as db:
        db.execute(
            "UPDATE jobs SET state='running',pid=?,pid_start=? WHERE job_key=?",
            (111, "alive", old["job_key"]),
        )
    monkeypatch.setattr(dispatch, "_start", lambda pid: "alive" if pid == 111 else None)
    assert not dispatch.launch_pending(second["output"], precheck_config=second["config"], max_workers=2)
    # Same path with changed bytes is not the frozen scope either.
    second["config"].write_text(second["config"].read_text() + "\n")
    with dispatch._db(second["output"]) as db:
        db.execute("UPDATE jobs SET state='complete' WHERE job_key=?", (old["job_key"],))
    assert not dispatch.launch_pending(second["output"], precheck_config=second["config"])


def test_two_technical_snapshots_recompute_difference_inside_shared_transaction(tmp_path, monkeypatch):
    first_root, second_root = tmp_path / "one", tmp_path / "two"
    first_root.mkdir()
    second_root.mkdir()
    first = publish(first_root, spans=((10.0, 15.0),), admission_policy="technical_only")
    second = publish(second_root, spans=((10.0, 15.0),), admission_policy="technical_only")
    second["output"] = first["output"]
    entered = threading.Barrier(2)
    recipe = dispatch._recipe

    def synchronized(*args):
        value = recipe(*args)
        entered.wait(10)
        return value

    monkeypatch.setattr(dispatch, "_recipe", synchronized)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(prepare, batch) for batch in (first, second)]
        results = [future.result(timeout=20) for future in futures]
    assert sorted(len(result["new_reservations"]) for result in results) == [0, 1]
    assert len(jobs(first)) == 1
    row = jobs(first)[0]
    assert json.loads(row["payload"])["entry"]["source_frame_range"] == [0, 50]


def test_technical_whole_batch_invalid_entry_never_creates_dispatch_output(tmp_path):
    batch = publish(tmp_path, spans=((10.0, 15.0),), admission_policy="technical_only")
    manifest = batch["snapshot"] / "accepted.caption.jsonl"
    parent = service.read_jsonl(manifest)[0]
    with manifest.open("a") as stream:
        stream.write(json.dumps({**parent, "end_s": 15.1}) + "\n")
    with pytest.raises(ValueError):
        prepare(batch)
    assert not batch["output"].exists()


def test_old_content_report_cannot_be_published_as_technical_pass(tmp_path):
    with pytest.raises(ValueError, match="移除|迁移"):
        validate_settings({"admission_policy": "content_review"})


@pytest.mark.parametrize(
    "state,expected", [("Z", None), ("X", None), ("x", None), ("R", "54321"), ("S", "54321")]
)
def test_linux_process_identity_rejects_exited_states_even_when_proc_file_exists(
    monkeypatch, state, expected
):
    original_path = dispatch.Path
    # /proc fields after the comm closing parenthesis are state through starttime.
    # Include a closing parenthesis in comm to exercise the real parsing boundary.
    record = "987123 (qc worker) name) " + " ".join([state, *(["0"] * 18), "54321"]) + "\n"

    class ProcStat:
        def exists(self):
            return True

        def read_text(self):
            return record

    monkeypatch.setattr(
        dispatch,
        "Path",
        lambda value: ProcStat() if str(value) == "/proc/987123/stat" else original_path(value),
    )
    assert dispatch._start(987123) == expected


def _rejected_leaf(code="droid_insufficient_keyframes", **extra):
    error = {"status": "failed", "failure_kind": "sample_rejected", "error_code": code,
             "retryable": False, "task_key": "f" * 64}
    return {**error, "errors": [error], **extra}


def _geometry_summary(sessions, sources):
    failed = sum(row.get("status") == "failed" and not row.get("superseded_by_split") for row in sessions.values())
    return {"finished_at": 1.0, "termination_reason": "completed", "sessions": sessions, "sources": sources,
            "succeeded": len(sessions) - failed, "failed": failed,
            "failed_sources": sum(s["status"] == "failed" for s in sources.values()),
            "not_started": 0, "incomplete": 0}


def test_geometry_outcome_separates_sample_rejection_from_retryable_failure():
    clip = {"start_s": 10.0, "end_s": 11.0, "source_frame_range": [0, 10]}
    partial = _geometry_summary(
        {"ok": {"status": "succeeded"}, "bad": _rejected_leaf(clip=clip)},
        {"source": {"status": "partial_success", "clip_ids": ["ok", "bad"]}},
    )
    outcome = dispatch.geometry_outcome(partial)
    assert outcome["outcome"] == "partial" and outcome["succeeded_clips"] == 1
    assert outcome["rejected_clips"][0]["error_codes"] == ["droid_insufficient_keyframes"]
    assert outcome["rejected_seconds"] == 1.0
    rejected = _geometry_summary({"bad": _rejected_leaf()}, {"source": {"status": "failed", "clip_ids": ["bad"]}})
    assert dispatch.geometry_outcome(rejected)["outcome"] == "rejected"
    # 可重试失败、未知拒绝码、来源状态与片段不符，都不能当作确定性结局。
    for broken in (
        {"status": "failed", "error": "cuda oom"},
        _rejected_leaf(code="unknown"),
        {**_rejected_leaf(), "retryable": True, "errors": [{**_rejected_leaf(), "retryable": True}]},
    ):
        summary = _geometry_summary({"ok": {"status": "succeeded"}, "bad": broken},
                                    {"source": {"status": "partial_success", "clip_ids": ["ok", "bad"]}})
        assert dispatch.geometry_outcome(summary)["outcome"] == "failed"
    lying = _geometry_summary({"ok": {"status": "succeeded"}, "bad": _rejected_leaf()},
                              {"source": {"status": "succeeded", "clip_ids": ["ok", "bad"]}})
    assert dispatch.geometry_outcome(lying)["outcome"] == "failed"


@pytest.mark.parametrize("expected", ["partial", "rejected"])
def test_sample_rejected_geometry_is_terminal_and_never_redispatched(tmp_path, monkeypatch, expected):
    from ego_pipeline import pipeline

    batch = publish(tmp_path, spans=((10.0, 12.0),))
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps({"scheduler": "streaming", "task_key_version": 2, "long_video": {"enabled": True}})
    )
    dispatch.dispatch_once(
        batch["root"], batch["config"], batch["output"], geometry_config=geometry, launch=False
    )
    row = jobs(batch)[0]
    sessions = {"bad": _rejected_leaf(clip={"start_s": 11.0, "end_s": 12.0, "source_frame_range": [10, 20]})}
    if expected == "partial":
        sessions["ok"] = {"status": "succeeded"}
    status = "partial_success" if expected == "partial" else "failed"
    summary = _geometry_summary(sessions, {"source": {"status": status, "clip_ids": sorted(sessions)}})
    calls = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: calls.append(1) or summary)
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == expected
    assert jobs(batch)[0]["state"] == expected
    result = json.loads((batch["output"] / "jobs" / row["job_key"] / "result.json").read_text())
    assert result["delivery"]["outcome"] == expected and len(result["delivery"]["rejected_clips"]) == 1
    # 终态不再启动下游，也不需要显式重试。
    assert dispatch.run_worker(batch["output"], row["job_key"])["status"] == "already_" + expected
    assert calls == [1]
