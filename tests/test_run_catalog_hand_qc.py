"""后量化消费者工程验收：合成账本与 v4 文件，不启动模型或读取正式视频。"""
import fcntl
import importlib.util
import json
import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.hand_qc import SCHEMA
from ego_pipeline.hand_qc.storage import init_db
from ego_pipeline.precheck.settings import validate_settings
from ego_pipeline.store import write_json

SPEC = importlib.util.spec_from_file_location(
    "catalog_hand_qc", Path(__file__).parents[1] / "scripts/run_catalog_hand_qc.py"
)
consumer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(consumer)


@pytest.fixture
def batch(tmp_path, monkeypatch):
    ledger, output = tmp_path / "dispatch", tmp_path / "hand-metrics"
    ledger.mkdir()
    with sqlite3.connect(ledger / "dispatch.sqlite") as db:
        db.execute("CREATE TABLE jobs (job_key TEXT PRIMARY KEY,source_sha TEXT,route TEXT,start_s REAL,"
                   "end_s REAL,recipe TEXT,state TEXT,payload TEXT,pid INTEGER,pid_start TEXT,updated REAL)")
    precheck = tmp_path / "precheck.json"
    write_json(precheck, validate_settings({"schema_version": "ego.precheck.v2", "mode": "enforce",
                                           "admission_policy": "technical_only"}))
    qc_config = tmp_path / "hand-qc.yaml"
    qc_config.write_text("row_group_size: 4096\n")
    calls = {"prepare": [], "qc": []}

    def add_job(number=0, *, state="complete", scope=None, route="handpose"):
        scope = scope or precheck
        video, hands = tmp_path / f"video-{number}.mp4", tmp_path / f"hands-{number}.npz"
        video.write_bytes(b"test only, never decode" + str(number).encode())
        hands.write_bytes(b"test only, never load as hand model" + str(number).encode())
        source_sha, recipe = file_digest(video), "c" * 64
        entry = {"source_id": f"source-{number}", "source_sha256": source_sha, "route": route,
                 "start_s": 0., "end_s": 1., "source_frame_range": [0, 2], "interval_id": "interval",
                 "report_id": "report", "report_sha256": "d" * 64, "entry_id": f"entry-{number}"}
        key = digest([source_sha, route, 0., 1., recipe])
        job = ledger / "jobs" / key
        annotations = job / "annotations"
        annotations.mkdir(parents=True)
        manifest = job / "input.jsonl"
        manifest.write_text(json.dumps(entry) + "\n")
        receipt = ledger / "receipts" / (key + ".json")
        write_json(receipt, {"schema_version": "ego.precheck.dispatch-admission.v2", "records": [entry]})
        downstream = tmp_path / "geometry.json"
        downstream.write_text("{}")
        payload = {"entry": entry, "manifest": str(manifest), "manifest_sha256": file_digest(manifest),
                   "receipt": str(receipt), "receipt_sha256": file_digest(receipt),
                   "precheck_config": str(scope), "precheck_config_sha256": file_digest(scope),
                   "downstream_config": str(downstream), "downstream_config_sha256": file_digest(downstream),
                   "output": str(annotations), "recipe": recipe}
        summary = {"scheduler": "long_video", "termination_reason": "completed", "started_at": 1.,
                   "finished_at": 2., "run_id": f"annotation-{number}",
                   "sources": {entry["source_id"]: {"status": "succeeded"}},
                   "sessions": {f"clip-{number}": {"status": "succeeded"}}}
        write_json(annotations / "latest-run.json", summary)
        write_json(job / "result.json", {"status": "complete", "summary": summary, "annotation_started": True})
        admitted = {"schema_version": "ego.handpose.precheck-admission.v2", "route": "handpose",
                    "manifest": str(manifest), "manifest_sha256": file_digest(manifest),
                    "precheck_config_sha256": file_digest(scope)}
        write_json(annotations / "precheck-admissions" / "one.json", admitted)
        with sqlite3.connect(ledger / "dispatch.sqlite") as db:
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                key, source_sha, route, 0., 1., recipe, state, json.dumps(payload), None, None, 1.))
        row = {"id": f"clip-{number}", "video_path": str(video), "hands_path": str(hands),
               "recording_id": entry["source_id"], "source_sha256": source_sha,
               "annotation_import": {"batch_status": "complete", "admitted_intervals_complete": True}}
        return {"key": key, "directory": job, "annotations": annotations, "row": row,
                "payload": payload, "receipt": annotations / "precheck-admissions/one.json"}

    jobs = []

    def register(*args, **kwargs):
        job = add_job(*args, **kwargs)
        jobs.append(job)
        return job

    def fake_prepare(run_dir, receipt, manifest):
        job = next(j for j in jobs if j["annotations"] == run_dir)
        assert receipt == job["receipt"]
        calls["prepare"].append(job["key"])
        Path(manifest).write_text(json.dumps(job["row"]) + "\n")
        return {"batch_status": "complete", "clips": 1}

    def fake_qc(manifest, root, settings):
        calls["qc"].append(str(manifest))
        snapshot = Path(root) / "hand-qc-runs" / "new-run"
        snapshot.mkdir(parents=True)
        rows = consumer.hand_qc.collect(manifest)
        write_json(snapshot / "provenance.json", {"schema_version": SCHEMA, "run_id": "new-run",
                   "manifest_sha256": file_digest(manifest), "config_sha256": digest(settings)})
        write_json(snapshot / "config.json", settings)
        parquet = snapshot / "metrics" / "frames.parquet"
        parquet.parent.mkdir()
        schema = pa.schema([("frame_index", pa.int64())], metadata={b"schema_version": SCHEMA.encode()})
        pq.write_table(pa.Table.from_pylist([{"frame_index": 0}], schema=schema), parquet)
        init_db(snapshot / "frames.sqlite")
        write_json(snapshot / "reports.json", [{"source_id": r["id"], "source": r,
                   "schema_version": SCHEMA, "status": "complete", "metrics_path": "metrics/frames.parquet"}
                  for r in rows])
        summary = {"schema_version": SCHEMA, "run_id": "new-run", "sources": len(rows),
                   "statuses": {"complete": len(rows)}}
        write_json(snapshot / "summary.json", summary)
        write_json(Path(root) / "hand-qc-latest.json", {"run_id": "new-run"})
        return summary

    monkeypatch.setattr(consumer, "prepare", fake_prepare)
    monkeypatch.setattr(consumer.hand_qc, "run", fake_qc)
    def plan(include=()):
        return consumer.make_plan(ledger, output, qc_config, precheck, include)
    return SimpleNamespace(ledger=ledger, output=output, config=qc_config, precheck=precheck,
                           register=register, calls=calls, plan=plan, jobs=jobs)


def test_dry_run_does_not_create_output_or_execute_work(batch, capsys):
    batch.register()
    assert consumer.main(["--dispatch-output", str(batch.ledger), "--output", str(batch.output),
                          "--config", str(batch.config), "--precheck-config", str(batch.precheck)]) == 0
    assert not batch.output.exists() and not batch.calls["prepare"] and not batch.calls["qc"]
    assert json.loads(capsys.readouterr().out)["execute"] is False


def test_complete_job_commits_once_and_restart_verifies_without_recomputing(batch):
    job = batch.register()
    first = consumer.Consumer(batch.plan(), min_free_gb=0)
    assert first.cycle()["counts"] == {"complete": 1}
    saved = first.state(job["key"])
    assert saved["result"]["status"] == "complete" and saved["result"]["files"]
    second = consumer.Consumer(batch.plan(), min_free_gb=0)
    assert second.cycle()["counts"] == {"complete": 1}
    assert len(batch.calls["qc"]) == len(batch.calls["prepare"]) == 1
    with sqlite3.connect(batch.ledger / "dispatch.sqlite") as db:
        assert db.execute("SELECT state FROM jobs").fetchone()[0] == "complete"


def test_same_size_rewrite_with_restored_mtime_invalidates_hash_cache(batch):
    job = batch.register()
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    source = Path(job["row"]["video_path"])
    before, stat = run.fingerprint(source), source.stat()
    original = source.read_bytes()
    source.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.stat().st_size == stat.st_size and source.stat().st_mtime_ns == stat.st_mtime_ns
    assert run.fingerprint(source)["sha256"] != before["sha256"]


@pytest.mark.parametrize("changed", ["manifest", "metric", "source", "summary"])
def test_changed_completed_evidence_is_invalidated_and_not_recomputed(batch, changed):
    job = batch.register()
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    run.cycle()
    state = run.state(job["key"])
    path = {"manifest": batch.output / "jobs" / job["key"] / "manifest.jsonl",
            "metric": Path(state["result"]["snapshot"]) / "metrics/frames.parquet",
            "source": Path(job["row"]["video_path"]),
            "summary": job["annotations"] / "latest-run.json"}[changed]
    path.write_bytes(b"changed bytes")
    assert consumer.Consumer(batch.plan(), min_free_gb=0).cycle()["counts"] == {"invalidated": 1}
    assert len(batch.calls["qc"]) == 1


def test_noncomplete_caption_and_other_batch_jobs_are_not_consumed(batch, tmp_path):
    batch.register(0, state="failed")
    batch.register(1, state="running")
    batch.register(2, route="caption")
    other = tmp_path / "other-precheck.json"
    other.write_text(batch.precheck.read_text())
    batch.register(3, scope=other)
    result = consumer.Consumer(batch.plan(), min_free_gb=0).cycle()
    assert result["counts"] == {"not_consumed": 2} and not batch.calls["qc"]


def test_legacy_include_is_explicitly_unconsumed(batch, tmp_path):
    old = tmp_path / "old.json"
    old.write_text('{"rules": {"no_hand": 1}}')
    job = batch.register(scope=old)
    run = consumer.Consumer(batch.plan([old]), min_free_gb=0)
    run.cycle()
    assert run.state(job["key"])["reason"] == "unsupported_legacy_config"
    assert not batch.calls["qc"]


@pytest.mark.parametrize("problem", ["receipt-count", "partial", "dispatch-sha", "result-summary"])
def test_invalid_submission_never_reaches_prepare_or_qc(batch, problem):
    job = batch.register()
    if problem == "receipt-count":
        write_json(job["receipt"].with_name("two.json"), {})
    elif problem == "partial":
        summary = consumer._json(job["annotations"] / "latest-run.json")
        next(iter(summary["sessions"].values()))["status"] = "failed"
        write_json(job["annotations"] / "latest-run.json", summary)
        write_json(job["directory"] / "result.json", {"status": "complete", "summary": summary})
    elif problem == "dispatch-sha":
        Path(job["payload"]["receipt"]).write_text("{}")
    else:
        write_json(job["directory"] / "result.json", {"status": "complete", "summary": {}})
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    expected = "not_consumed" if problem in {"receipt-count", "partial"} else "failed"
    assert run.cycle()["counts"] == {expected: 1}
    run.cycle()
    assert not batch.calls["prepare"] and not batch.calls["qc"]


def test_existing_v3_result_is_never_counted_or_overwritten(batch):
    job = batch.register()
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    job_root = batch.output / "jobs" / job["key"]
    pointer = job_root / "metrics/hand-qc-latest.json"
    write_json(pointer, {"run_id": "legacy"})
    write_json(job_root / "metrics/hand-qc-runs/legacy/provenance.json", {"schema_version": "ego.hand_qc.v3"})
    write_json(job_root / "metrics/hand-qc-runs/legacy/summary.json", {"schema_version": "ego.hand_qc.v3"})
    assert run.cycle()["counts"] == {"failed": 1}
    assert not batch.calls["qc"] and consumer._json(pointer)["run_id"] == "legacy"


def test_missing_annotation_artifact_is_explicitly_not_consumed(batch):
    job = batch.register()
    (job["annotations"] / "latest-run.json").unlink()
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    assert run.cycle()["counts"] == {"not_consumed": 1} and not batch.calls["prepare"]
    assert run.state(job["key"])["reason"] == "partial_or_missing_annotation_evidence"


def test_failure_does_not_block_later_jobs_or_retry_forever(batch, monkeypatch):
    one, two = batch.register(0), batch.register(1)
    good_prepare = consumer.prepare
    attempts = []

    def fails_one(run_dir, receipt, manifest):
        attempts.append(str(run_dir))
        if run_dir == one["annotations"]:
            raise ValueError("committed source checksum mismatch")
        return good_prepare(run_dir, receipt, manifest)

    monkeypatch.setattr(consumer, "prepare", fails_one)
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    assert run.cycle()["counts"] == {"failed": 1, "complete": 1}
    run.cycle()
    assert len(attempts) == 2 and run.state(two["key"])["status"] == "complete"


def test_completed_jobs_do_not_starve_new_jobs_when_poll_is_bounded(batch):
    batch.register(0)
    batch.register(1)
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    assert run.cycle(limit=1)["processed_this_poll"] == 1
    assert run.cycle(limit=1)["counts"] == {"complete": 2}
    assert len(batch.calls["qc"]) == 2


def test_storage_guard_stop_and_single_consumer_lock(batch, monkeypatch):
    batch.register()
    monkeypatch.setattr(consumer.shutil, "disk_usage", lambda _: SimpleNamespace(free=10))
    run = consumer.Consumer(batch.plan())
    assert run.cycle()["status"] == "waiting_for_storage" and not batch.calls["prepare"]
    (batch.output / "STOP").touch()
    assert run.cycle()["status"] == "stopped" and not batch.calls["qc"]
    with (batch.output / ".consumer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="已有消费者"):
            consumer.run(batch.plan(), once=True)


def test_storage_guard_applies_when_previous_waiting_job_becomes_complete(batch, monkeypatch):
    job = batch.register(state="running")
    run = consumer.Consumer(batch.plan())
    run.cycle()
    with sqlite3.connect(batch.ledger / "dispatch.sqlite") as db:
        db.execute("UPDATE jobs SET state='complete' WHERE job_key=?", (job["key"],))
    monkeypatch.setattr(consumer.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    assert run.cycle()["status"] == "waiting_for_storage" and not batch.calls["qc"]


def test_stop_event_prevents_work_and_plan_changes_require_new_output(batch):
    batch.register()
    event = threading.Event()
    event.set()
    run = consumer.Consumer(batch.plan(), min_free_gb=0, stop=event)
    assert run.cycle()["status"] == "stopped" and not batch.calls["prepare"]
    batch.config.write_text("row_group_size: 1024\n")
    with pytest.raises(ValueError, match="不同配置"):
        consumer.Consumer(batch.plan(), min_free_gb=0)


def test_interrupted_quantification_without_commit_is_not_automatically_recomputed(batch):
    job = batch.register()
    run = consumer.Consumer(batch.plan(), min_free_gb=0)
    run.persist(job["key"], {"status": "running", "phase": "quantify"})
    assert run.cycle()["counts"] == {"failed": 1} and not batch.calls["qc"]


def _make_partial(batch, job, *, delivery_ok=True):
    """把已登记作业改写为：一个成功片段 + 一个确定性样本拒绝片段。"""
    error = {"status": "failed", "failure_kind": "sample_rejected", "error_code": "droid_insufficient_keyframes",
             "retryable": False, "task_key": "f" * 64}
    summary = consumer._json(job["annotations"] / "latest-run.json")
    sid = job["payload"]["entry"]["source_id"]
    ok = next(iter(summary["sessions"]))
    summary["sessions"]["rejected"] = {**error, "errors": [error], "clip": {"start_s": .5, "end_s": 1.}}
    summary["sources"] = {sid: {"source_id": sid, "status": "partial_success", "clip_ids": [ok, "rejected"]}}
    summary.update(succeeded=1, failed=1, failed_sources=0, not_started=0, incomplete=0)
    write_json(job["annotations"] / "latest-run.json", summary)
    delivery = consumer.geometry_outcome(summary)
    assert delivery["outcome"] == "partial"
    if not delivery_ok:
        delivery = {**delivery, "rejected_clips": []}
    write_json(job["directory"] / "result.json",
               {"status": "partial", "summary": summary, "annotation_started": True, "delivery": delivery})
    with sqlite3.connect(batch.ledger / "dispatch.sqlite") as db:
        db.execute("UPDATE jobs SET state='partial' WHERE job_key=?", (job["key"],))


def test_partial_job_quantifies_successful_clips(batch, monkeypatch):
    job = batch.register()
    _make_partial(batch, job)
    real = consumer.prepare
    monkeypatch.setattr(consumer, "prepare", lambda *a: {**real(*a), "batch_status": "partial"})
    assert consumer.Consumer(batch.plan(), min_free_gb=0).cycle()["counts"] == {"complete": 1}
    assert len(batch.calls["qc"]) == 1


def test_partial_job_with_forged_delivery_is_not_consumed(batch, monkeypatch):
    job = batch.register()
    _make_partial(batch, job, delivery_ok=False)
    real = consumer.prepare
    monkeypatch.setattr(consumer, "prepare", lambda *a: {**real(*a), "batch_status": "partial"})
    assert consumer.Consumer(batch.plan(), min_free_gb=0).cycle()["counts"] == {"not_consumed": 1}
    assert not batch.calls["qc"]
