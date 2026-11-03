"""全库监督器有界工程回归；不解码媒体，不启动模型或远端任务。"""
import importlib.util
import json
import sqlite3
import threading
from pathlib import Path

import pytest

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import output as precheck_output
from ego_pipeline.precheck.intervals import summarize
from ego_pipeline.precheck.service import analysis_identity, technical_identity
from ego_pipeline.precheck.settings import policy_key, validate_settings
from ego_pipeline.store import write_json

SPEC = importlib.util.spec_from_file_location(
    "run_catalog_batch", Path(__file__).parents[1] / "scripts/run_catalog_batch.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
REAL_DISPATCH = runner.dispatch.dispatch_once


@pytest.fixture
def inputs(tmp_path):
    rows = []
    for number in range(4):
        video = tmp_path / (f"video-{number}.mp4")
        video.write_bytes(f"synthetic nonmedia {number}".encode())
        sid = f"source-{number}"
        rows.append({"source_id": sid, "video_path": str(video), "provenance": {
            "catalog_import_id": runner.IMPORT_ID,
            "metadata": {"video_id": sid, "source_local_path": str(video)}}})
    manifest, config, caption = [tmp_path / name for name in ("input.jsonl", "precheck.json", "caption.json")]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(config, validate_settings({"mode": "enforce"}))
    caption.write_text("{}")
    return {"manifest": manifest, "config": config, "caption_config": caption,
            "output": tmp_path / "batch", "dispatch_output": tmp_path / "dispatch",
            "expected_count": 4, "min_free_gb": 0}


def fake_precheck(*, manifest, output: Path, config):
    row = runner.read_jsonl(manifest)[0]
    directory = output / "analysis"
    directory.mkdir(parents=True)
    analysis = {"status": "complete", "coverage": {"decode": "full"},
                "metadata": {"start_s": 7., "end_s": 7.1, "duration_s": .1,
                             "frame_count": 2, "last_frame_duration_s": .05},
                "frame_timeline_path": "timeline.jsonl", "observations_path": "observations.jsonl"}
    (directory / "timeline.jsonl").write_text(
        '{"timestamp_s":7,"frame_index":0,"pts":140,"time_base":"1/20"}\n'
        '{"timestamp_s":7.05,"frame_index":1,"pts":141,"time_base":"1/20"}\n')
    (directory / "observations.jsonl").write_text('{"timestamp_s":7}\n')
    write_json(directory / "analysis.json", analysis)
    sha = file_digest(row["video_path"])
    routes = {route: summarize([{"interval_id": route + "-one", "start_s": 7., "end_s": 7.1,
                                "source_frame_range": [0, 2], "decision": "pass", "reasons": ["synthetic"],
                                "admission_basis": "technical", "validation_status": "engineering_only"}])
              for route in ("handpose", "caption")}
    report = {"schema_version": "ego.precheck.v2", "admission_policy": "technical_only",
              "source": {**row, "sha256": sha}, "analysis": analysis, "analysis_dir": str(directory),
              "analysis_key": digest({"source_sha256": sha, "recipe": analysis_identity(config)}),
              "technical_key": digest({"source_sha256": sha, "recipe": technical_identity(config)}), "policy_key": policy_key(config),
              "rules_revision": config["technical_revision"], "report_id": digest(row), "routes": routes, "cost": {}}
    snapshot = output / "runs" / "single-immutable"
    precheck_output.publish(snapshot, [report], config, {})
    write_json(output / "latest.json", {"snapshot": str(snapshot)})


@pytest.fixture(autouse=True)
def no_real_work(monkeypatch):
    monkeypatch.setattr(runner, "run_precheck", fake_precheck)
    monkeypatch.setattr(runner.dispatch, "dispatch_once", lambda *a, **k: {
        "new_reservations": [], "launched": [], "overlap_pending": []})
    monkeypatch.setattr(runner.dispatch, "launch_pending", lambda *a, **k: [])


def test_plan_is_read_only_and_default_requires_entire_catalog(inputs, capsys):
    options = ["--" + key.replace("_", "-") for key in inputs]
    args = [part for flag, value in zip(options, inputs.values()) for part in (flag, str(value))]
    assert runner.main(args) == 0
    assert json.loads(capsys.readouterr().out)["expected_count"] == 4
    assert not inputs["output"].exists() and not inputs["dispatch_output"].exists()
    with pytest.raises(ValueError, match="expected-count"):
        runner.make_plan(**{k: v for k, v in inputs.items() if k != "expected_count"})


@pytest.mark.parametrize("bad", ["id", "import", "path", "count", "report"])
def test_invalid_catalog_identity_never_creates_output(inputs, bad):
    rows = runner.read_jsonl(inputs["manifest"])
    if bad == "id":
        rows[-1] = rows[0]
    elif bad == "import":
        rows[0]["provenance"]["catalog_import_id"] = "old"
    elif bad == "path":
        rows[0]["video_path"] = "/different/source.mp4"
    elif bad == "count":
        rows.pop()
    else:
        write_json(inputs["config"], validate_settings({"mode": "report"}))
    inputs["manifest"].write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        runner.make_plan(**inputs)
    assert not inputs["output"].exists()


def test_single_source_snapshots_never_accumulate_and_resume_never_republishes(inputs, monkeypatch):
    calls = []
    def capture(qc, config, ledger, **kwargs):
        snapshot, reports, _ = runner.load_snapshot(qc)
        assert len(reports) == 1
        assert Path(qc).parent.name == reports[0]["source"]["source_id"]
        calls.append((str(snapshot), file_digest(snapshot / "reports.jsonl"), kwargs))
        return {"new_reservations": [], "overlap_pending": []}
    monkeypatch.setattr(runner.dispatch, "dispatch_once", capture)
    plan = runner.make_plan(**inputs)
    result = runner.execute_plan(plan, poll_seconds=.001)
    assert result["batch_complete"] and result["annotation_complete"] and len(calls) == 4
    assert result["source_progress"]["pending"] == 0
    assert isinstance(result["source_progress"]["pending"], int)
    monkeypatch.setattr(runner, "run_precheck", lambda **_: pytest.fail("resume must not republish"))
    again = runner.execute_plan(plan, poll_seconds=.001)
    assert again["batch_complete"] and len(calls) == 4
    assert all(file_digest(Path(path) / "reports.jsonl") == sha for path, sha, _ in calls)
    with sqlite3.connect(inputs["output"] / "source-ledger.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM sources WHERE state='planned'").fetchone()[0] == 4


def protection(inputs, *, bad_sha=False):
    row = runner.read_jsonl(inputs["manifest"])[0]
    evidence = inputs["manifest"].parent / "completed-submit.json"
    evidence.write_text('{"status":"complete","engineering_fixture":true}')
    proof = inputs["manifest"].parent / "protected.json"
    write_json(proof, {"schema_version": "ego.catalog.protected-sources.v1", "import_id": runner.IMPORT_ID,
        "members": [{"source_id": row["source_id"], "source_sha256": "0" * 64 if bad_sha else file_digest(row["video_path"]),
                     "extra_field": "preserved audit metadata", "evidence": [{"path": str(evidence), "sha256": file_digest(evidence)}]}]})
    return proof, evidence


def test_protected_completed_sources_still_scan_but_never_resubmit(inputs, monkeypatch):
    inputs["protected_sources"], _ = protection(inputs)
    submitted = []
    monkeypatch.setattr(runner.dispatch, "dispatch_once", lambda qc, *a, **k: submitted.append(Path(qc).parent.name) or {})
    result = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert result["batch_complete"] and result["source_progress"]["counts"] == {"planned": 3, "protected": 1}
    assert set(submitted) == {"source-1", "source-2", "source-3"}
    assert (inputs["output"] / "sources/source-0/qc/latest.json").is_file()
    assert not (inputs["dispatch_output"] / "dispatch.sqlite").exists()


def test_wrong_protected_source_hash_does_not_create_fake_completion(inputs, monkeypatch):
    inputs["protected_sources"], _ = protection(inputs, bad_sha=True)
    submitted = []
    monkeypatch.setattr(runner.dispatch, "dispatch_once", lambda qc, *a, **k: submitted.append(Path(qc).parent.name) or {})
    result = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert not result["batch_complete"] and result["exit_status"] == 1
    assert result["source_progress"]["counts"]["dispatch_failed"] == 1 and "source-0" not in submitted


def test_protection_evidence_changes_block_resume(inputs):
    inputs["protected_sources"], evidence = protection(inputs)
    plan = runner.make_plan(**inputs)
    evidence.write_text("changed")
    with pytest.raises(ValueError, match="变化"):
        runner.execute_plan(plan, poll_seconds=.001)
    assert not inputs["output"].exists()


def test_source_failure_is_local_and_all_other_sources_continue(inputs, monkeypatch):
    def scan(**kwargs):
        sid = runner.read_jsonl(kwargs["manifest"])[0]["source_id"]
        if sid == "source-1":
            raise RuntimeError("synthetic decode crash")
        fake_precheck(**kwargs)
    monkeypatch.setattr(runner, "run_precheck", scan)
    result = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert result["exit_status"] == 1 and not result["batch_complete"]
    assert result["source_progress"]["counts"] == {"planned": 3, "scan_failed": 1}
    assert (inputs["output"] / "sources/source-1/scan-failure.json").is_file()


def test_source_parallelism_is_bounded(inputs, monkeypatch):
    lock, barrier = threading.Lock(), threading.Barrier(2)
    current = maximum = 0
    def scan(**kwargs):
        nonlocal current, maximum
        with lock:
            current += 1
            maximum = max(maximum, current)
        barrier.wait(timeout=5)
        fake_precheck(**kwargs)
        with lock:
            current -= 1
    monkeypatch.setattr(runner, "run_precheck", scan)
    state = runner.execute_plan(runner.make_plan(**inputs, workers=2), poll_seconds=.001)
    assert state["batch_complete"] and maximum == 2


def test_stop_finishes_inflight_scan_without_new_dispatch_and_resumes(inputs, monkeypatch):
    stopped, scanned, submitted = threading.Event(), [], []
    def scan(**kwargs):
        scanned.append(runner.read_jsonl(kwargs["manifest"])[0]["source_id"])
        fake_precheck(**kwargs)
        stopped.set()
    monkeypatch.setattr(runner, "run_precheck", scan)
    monkeypatch.setattr(runner.dispatch, "dispatch_once", lambda *a, **k: submitted.append(a) or {})
    plan = runner.make_plan(**inputs, workers=1)
    state = runner.execute_plan(plan, poll_seconds=.001, stop_event=stopped)
    assert state["phase"] == "interrupted" and state["exit_status"] == 143
    assert len(scanned) == 1 and not submitted and state["source_progress"]["pending"] == 3
    monkeypatch.setattr(runner, "run_precheck", fake_precheck)
    state = runner.execute_plan(plan, poll_seconds=.001)
    assert state["batch_complete"] and len(submitted) == 4


def test_low_storage_prevents_scan_reservation_and_launch_until_recovered(inputs, monkeypatch):
    available, probes, operations = False, 0, []
    def space(_):
        nonlocal probes, available
        probes += 1
        if probes > 5:
            available = True
        return {"available": available, "volumes": []}
    def scan(**kwargs):
        assert available
        operations.append("scan")
        fake_precheck(**kwargs)
    def reserve(*a, **k):
        assert available
        operations.append("reserve")
        return {}
    def launch(*a, **k):
        assert available
        operations.append("launch")
        return []
    monkeypatch.setattr(runner, "_storage", space)
    monkeypatch.setattr(runner, "run_precheck", scan)
    monkeypatch.setattr(runner.dispatch, "dispatch_once", reserve)
    monkeypatch.setattr(runner.dispatch, "launch_pending", launch)
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["batch_complete"] and set(operations) == {"scan", "reserve"}


def test_storage_wait_stop_marker_exits_without_claiming_completion(inputs, monkeypatch):
    calls = 0
    def space(plan):
        nonlocal calls
        calls += 1
        if calls >= 3:
            (Path(plan["output"]) / "STOP").touch()
        return {"available": False, "volumes": []}
    monkeypatch.setattr(runner, "_storage", space)
    monkeypatch.setattr(runner, "run_precheck", lambda **_: pytest.fail("low storage must not scan"))
    monkeypatch.setattr(runner.dispatch, "launch_pending", lambda *a, **k: pytest.fail("low storage must not launch"))
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["phase"] == "interrupted" and not state["batch_complete"]
    assert state["source_progress"]["pending"] == 4


def test_annotations_drain_after_raw_scans_complete(inputs, monkeypatch):
    pending, pumps = [], []
    def reserve(*a, **k):
        pending.append("job")
        return {}
    def jobs(*_):
        rows = [{"job_key": f"key-{i}", "state": "prepared", "updated": 1., "source_id": "source-0"} for i in range(len(pending))]
        return {"counts": {"prepared": len(pending)}, "remaining": len(pending), "active": [],
                "failed_jobs": [], "stale_jobs": [], "jobs": rows}
    def launch(*a, **k):
        pumps.append(k)
        if pending:
            pending.pop()
        return []
    monkeypatch.setattr(runner.dispatch, "dispatch_once", reserve)
    monkeypatch.setattr(runner, "_job_progress", jobs)
    monkeypatch.setattr(runner.dispatch, "launch_pending", launch)
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["batch_complete"] and not pending and len(pumps) >= 4
    assert all(k["precheck_config"] == inputs["output"] / "frozen/precheck.json" for k in pumps)


def test_idle_pending_is_attention_required_not_fake_complete(inputs, monkeypatch):
    def jobs(*_):
        return {"counts": {"prepared": 1}, "remaining": 1, "active": [], "failed_jobs": [], "stale_jobs": [],
                "jobs": [{"job_key": "held", "state": "prepared", "updated": 1., "source_id": "source-0"}]}
    monkeypatch.setattr(runner, "_job_progress", jobs)
    state = runner.execute_plan(runner.make_plan(**inputs, idle_timeout_s=.01), poll_seconds=.001)
    assert state["phase"] == "attention_required" and state["exit_status"] == 2
    assert not state["batch_complete"] and not state["annotation_complete"]


def test_source_or_config_replacement_rejects_resume(inputs):
    plan = runner.make_plan(**inputs)
    runner.execute_plan(plan, poll_seconds=.001)
    row = runner.read_jsonl(inputs["manifest"])[0]
    Path(row["video_path"]).write_bytes(b"replaced original video")
    with pytest.raises(ValueError):
        runner.execute_plan(plan, poll_seconds=.001)


def test_snapshot_drift_rejects_resume(inputs):
    plan = runner.make_plan(**inputs)
    runner.execute_plan(plan, poll_seconds=.001)
    report = next((inputs["output"] / "sources/source-0/qc/runs").glob("*/reports/source-0.json"))
    report.write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        runner.execute_plan(plan, poll_seconds=.001)


def test_real_shared_ledger_keeps_old_completed_job_and_tracks_claimed_sources(inputs, monkeypatch):
    old = inputs["manifest"].parent / "old-source"
    old.mkdir()
    source = runner.read_jsonl(inputs["manifest"])[0]
    manifest = old / "input.jsonl"
    manifest.write_text(json.dumps(source) + "\n")
    fake_precheck(manifest=manifest, output=old / "qc", config=runner.load_settings(inputs["config"]))
    previous = REAL_DISPATCH(old / "qc", inputs["config"], inputs["dispatch_output"],
                             caption_config=inputs["caption_config"], launch=False)
    previous_key = previous["new_reservations"][0]
    with runner.dispatch._db(inputs["dispatch_output"]) as db:
        db.execute("UPDATE jobs SET state='complete' WHERE job_key=?", (previous_key,))
        before = dict(db.execute("SELECT * FROM jobs WHERE job_key=?", (previous_key,)).fetchone())
    def launch(ledger, **_):
        with runner.dispatch._db(ledger) as db:
            db.execute("UPDATE jobs SET state='complete' WHERE state='prepared'")
        return []
    monkeypatch.setattr(runner.dispatch, "dispatch_once", REAL_DISPATCH)
    monkeypatch.setattr(runner.dispatch, "launch_pending", launch)
    monkeypatch.setattr(runner, "_completion_proof", lambda ledger, key: {"job_key": key, "engineering_fixture": True})
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["batch_complete"]
    with runner.dispatch._db(inputs["dispatch_output"]) as db:
        after = dict(db.execute("SELECT * FROM jobs WHERE job_key=?", (previous_key,)).fetchone())
        assert after == before
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 4
    with sqlite3.connect(inputs["output"] / "source-ledger.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM sources WHERE annotation_claimed=1").fetchone()[0] == 4


def test_batch_lock_prevents_second_supervisor(inputs):
    import fcntl

    plan = runner.make_plan(**inputs)
    inputs["output"].mkdir()
    write_json(inputs["output"] / "batch-state.json", {"batch_id": plan["batch_id"]})
    with (inputs["output"] / ".catalog.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="已经运行"):
            runner.execute_plan(plan, poll_seconds=.001)


def test_first_initialization_failure_has_identity_and_can_resume(inputs, monkeypatch):
    plan = runner.make_plan(**inputs)
    original = runner._freeze
    monkeypatch.setattr(runner, "_freeze", lambda *args: (_ for _ in ()).throw(OSError("synthetic initialization interruption")))
    with pytest.raises(OSError):
        runner.execute_plan(plan, poll_seconds=.001)
    state = json.loads((inputs["output"] / "batch-state.json").read_text())
    assert state["batch_id"] == plan["batch_id"] and state["phase"] == "failed"
    assert state["error"]["type"] == "OSError"
    monkeypatch.setattr(runner, "_freeze", original)
    assert runner.execute_plan(plan, poll_seconds=.001)["batch_complete"]


def test_complete_flag_without_committed_outputs_is_attention_required(inputs, monkeypatch):
    def reserve(qc, config, ledger, **kwargs):
        result = REAL_DISPATCH(qc, config, ledger, **kwargs)
        with runner.dispatch._db(ledger) as db:
            db.execute("UPDATE jobs SET state='complete'")
        return result
    monkeypatch.setattr(runner.dispatch, "dispatch_once", reserve)
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["phase"] == "attention_required" and not state["batch_complete"]
    assert state["completion_verification_error_count"] == 4
    assert state["verified_complete_job_count"] == 0


def test_real_sqlite_writer_lock_skips_indexes_and_defers_dispatch_without_stopping_raw(inputs, monkeypatch):
    ledger = inputs["dispatch_output"]
    with runner.dispatch._db(ledger):
        pass
    blocker = sqlite3.connect(ledger / "dispatch.sqlite", check_same_thread=False)
    blocker.execute("BEGIN IMMEDIATE")
    raw, reserved, busy = [], [], []
    raw_lock = threading.Lock()
    real_db = runner.dispatch._db

    def short_db(root):
        connection = real_db(root)
        connection.execute("PRAGMA busy_timeout=5")
        return connection

    def scan(**kwargs):
        sid = runner.read_jsonl(kwargs["manifest"])[0]["source_id"]
        fake_precheck(**kwargs)
        with raw_lock:
            raw.append(sid)
            if len(raw) == 4:
                blocker.commit()

    def reserve(qc, config, destination, **kwargs):
        sid = Path(qc).parent.name
        try:
            result = REAL_DISPATCH(qc, config, destination, **kwargs)
        except sqlite3.OperationalError:
            busy.append(sid)
            raise
        reserved.append(sid)
        return result

    def finish(ledger, **_):
        with real_db(ledger) as db:
            db.execute("UPDATE jobs SET state='complete' WHERE state='prepared'")
        return []

    monkeypatch.setattr(runner.dispatch, "_db", short_db)
    monkeypatch.setattr(runner, "run_precheck", scan)
    monkeypatch.setattr(runner.dispatch, "dispatch_once", reserve)
    monkeypatch.setattr(runner.dispatch, "launch_pending", finish)
    monkeypatch.setattr(runner, "_completion_proof", lambda ledger, key: {"job_key": key, "engineering_fixture": True})
    try:
        state = runner.execute_plan(runner.make_plan(**inputs, workers=1), poll_seconds=.001)
        assert state["batch_complete"] and len(raw) == 4
        assert busy == ["source-0"] and len(reserved) == len(set(reserved)) == 4
        assert state["source_progress"]["counts"] == {"planned": 4}
        assert state["warnings"][0]["code"] == "optional_dispatch_indexes_skipped"
        with real_db(ledger) as db:
            assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 4
            assert db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'catalog_jobs_%'").fetchone()[0] == 0
        with sqlite3.connect(inputs["output"] / "source-ledger.sqlite") as db:
            assert db.execute("SELECT attempts,next_retry_at FROM dispatch_backoff WHERE source_id='source-0'").fetchone() == (1, 0.)
    finally:
        blocker.close()


def test_busy_then_stop_leaves_scanned_source_queued_without_model_failure(inputs, monkeypatch):
    stopped = threading.Event()
    def reserve(*args, **kwargs):
        stopped.set()
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(runner.dispatch, "dispatch_once", reserve)
    state = runner.execute_plan(runner.make_plan(**inputs, workers=1), poll_seconds=.001, stop_event=stopped)
    assert state["phase"] == "interrupted" and not state["annotation_complete"]
    assert state["source_progress"]["counts"].get("scanned") == 1
    assert not state["source_progress"]["counts"].get("dispatch_failed")
    with sqlite3.connect(inputs["output"] / "source-ledger.sqlite") as db:
        assert db.execute("SELECT attempts FROM dispatch_backoff").fetchone()[0] == 1


def test_sqlite_busy_detection_supports_python310_missing_sqlite_constants(monkeypatch):
    monkeypatch.delattr(sqlite3, "SQLITE_BUSY", raising=False)
    monkeypatch.delattr(sqlite3, "SQLITE_LOCKED", raising=False)
    assert runner._sqlite_busy(sqlite3.OperationalError("database is locked"))
    error = sqlite3.OperationalError("generic busy failure")
    error.sqlite_errorcode = 5
    assert runner._sqlite_busy(error)
    assert not runner._sqlite_busy(sqlite3.OperationalError("disk I/O error"))


def test_no_owned_jobs_never_acquires_shared_dispatch_write_lock(inputs, monkeypatch):
    monkeypatch.setattr(runner.dispatch, "launch_pending", lambda *a, **k: pytest.fail("no owned jobs must not launch"))
    state = runner.execute_plan(runner.make_plan(**inputs), poll_seconds=.001)
    assert state["batch_complete"]


def test_resume_skips_full_rehash_only_while_file_stamps_match(inputs, monkeypatch):
    import os

    plan = runner.make_plan(**inputs)
    assert runner.execute_plan(plan, poll_seconds=.001)["batch_complete"]
    hashed = []
    real = runner.verify_source_identity
    monkeypatch.setattr(runner, "verify_source_identity", lambda path, sha: hashed.append(path) or real(path, sha))
    assert runner.execute_plan(plan, poll_seconds=.001)["batch_complete"]
    assert hashed == []
    # 内容不变但元信息变化（如被重新拷贝）时，必须回到完整整读验真。
    video = Path(runner.read_jsonl(inputs["manifest"])[0]["video_path"])
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert runner.execute_plan(plan, poll_seconds=.001)["batch_complete"]
    assert hashed == [str(video)]
