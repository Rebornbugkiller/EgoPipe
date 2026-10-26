"""小批监督器工程回归；只用临时合成记录，禁止真实模型与正式批次执行。"""

import importlib.util
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import service
from ego_pipeline.precheck.intervals import summarize
from ego_pipeline.precheck.settings import policy_key, validate_settings
from ego_pipeline.store import write_json

SPEC = importlib.util.spec_from_file_location(
    "run_precheck_batch", Path(__file__).parents[1] / "scripts/run_precheck_batch.py"
)
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)


@pytest.fixture(autouse=True)
def no_real_work(monkeypatch):
    monkeypatch.setattr(
        supervisor, "run_precheck", lambda **_: pytest.fail("real precheck forbidden in supervisor tests")
    )
    monkeypatch.setattr(
        supervisor.dispatch,
        "dispatch_once",
        lambda *a, **k: {"new_reservations": [], "launched": [], "overlap_pending": []},
    )
    monkeypatch.setattr(supervisor.dispatch, "launch_pending", lambda *a, **k: [])
    monkeypatch.setattr(
        supervisor.dispatch, "retire_unstarted_reservations", lambda *a, **k: {"retired": [], "protected": []}
    )


@pytest.fixture
def inputs(tmp_path):
    rows = []
    for number in range(20):
        sid = f"source-{number:02d}"
        path = tmp_path / "videos" / (sid + ".mp4")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(("synthetic " + sid).encode())
        rows.append(
            {
                "source_id": sid,
                "video_path": str(path),
                "provenance": {
                    "catalog_import_id": supervisor.IMPORT_ID,
                    "metadata": {"video_id": sid, "source_local_path": str(path)},
                },
            }
        )
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = tmp_path / "precheck.json"
    write_json(
        config,
        validate_settings(
            {
                "schema_version": "ego.precheck.v2",
                "mode": "enforce",
                "interval_policy": {"timestamp_gap_s": 2.0},
            }
        ),
    )
    caption = tmp_path / "caption.json"
    caption.write_text("{}")
    selection = tmp_path / "selection.json"
    write_json(
        selection,
        {
            "manifest_sha256": file_digest(manifest),
            "import_id": supervisor.IMPORT_ID,
            "count": 20,
            "members": [{"source_id": row["source_id"]} for row in rows],
        },
    )
    return {
        "manifest": manifest,
        "config": config,
        "caption_config": caption,
        "output": tmp_path / "new-batch",
        "selection": selection,
    }


def report(row, root, config):
    directory = root / "mock-analysis" / row["source_id"]
    directory.mkdir(parents=True, exist_ok=True)
    analysis = {
        "status": "complete",
        "hand_status": "complete",
        "coverage": {"decode": "full"},
        "metadata": {"start_s": 0.0, "end_s": 1.0, "duration_s": 1.0},
        "observations_path": "observations.jsonl",
        "frame_timeline_path": "timeline.jsonl",
    }
    (directory / "observations.jsonl").write_text('{"timestamp_s":0,"kind":"uniform"}\n')
    (directory / "timeline.jsonl").write_text(
        '{"timestamp_s":0,"frame_index":0}\n{"timestamp_s":0.5,"frame_index":1}\n'
    )
    write_json(directory / "analysis.json", analysis)
    source = {**row, "sha256": file_digest(row["video_path"])}
    routes = {
        route: summarize(
            [
                {
                    "interval_id": route + "-one",
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "source_frame_range": [0, 2],
                    "decision": "review",
                    "reasons": ["synthetic_pending"],
                    "admission_basis": "technical",
                    "validation_status": "engineering_only",
                }
            ]
        )
        for route in ("handpose", "caption")
    }
    return {
        "schema_version": "ego.precheck.v2",
        "source": source,
        "analysis": analysis,
        "admission_policy": config["admission_policy"],
        "analysis_dir": str(directory),
        "analysis_key": digest(source),
        "technical_key": digest(
            {"source_sha256": source["sha256"], "recipe": service.technical_identity(config)}
        ),
        "policy_key": policy_key(config),
        "rules_revision": config["technical_revision"],
        "routes": routes,
        "base_routes": routes,
        "report_id": digest([source, routes]),
        "created_at": 1.0,
        "cost": {},
    }


def test_default_cli_plan_writes_nothing_and_preserves_selection(inputs, capsys):
    assert (
        supervisor.main(
            [
                "--manifest",
                str(inputs["manifest"]),
                "--config",
                str(inputs["config"]),
                "--output",
                str(inputs["output"]),
                "--caption-config",
                str(inputs["caption_config"]),
                "--selection",
                str(inputs["selection"]),
            ]
        )
        == 0
    )
    value = json.loads(capsys.readouterr().out)
    assert value["execute"] is False and value["total_sources"] == 20
    assert value["workers"] == 4 and value["max_annotation_workers"] == 2
    assert value["admission_policy"] == "technical_only"
    assert not inputs["output"].exists()


def test_aggregate_waits_for_admission_verification_lock(inputs):
    root = inputs["output"]
    config = supervisor.load_settings(inputs["config"])
    row = supervisor.read_jsonl(inputs["manifest"])[0]
    reports = {row["source_id"]: report(row, root, config)}
    started = threading.Event()

    def aggregate():
        started.set()
        return supervisor._aggregate(root, reports, config, {"completed": 1, "total": 20})

    with ThreadPoolExecutor(max_workers=1) as pool:
        with supervisor.output_lock(root / "qc"):
            future = pool.submit(aggregate)
            assert started.wait(2)
            # A held verification lock delays publication, rather than failing the batch.
            threading.Event().wait(0.1)
            finished_while_locked = future.done()
        snapshot = Path(future.result(timeout=5))
    assert not finished_while_locked
    assert supervisor.load_snapshot(root / "qc")[0] == snapshot


def test_technical_policy_is_frozen_and_reported_in_batch(inputs, monkeypatch):
    config = supervisor.load_settings(inputs["config"])
    config.update(admission_policy="technical_only")
    write_json(inputs["config"], config)
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    plan = supervisor.make_plan(**inputs)
    assert plan["admission_policy"] == "technical_only"
    state = supervisor.execute_plan(plan, poll_seconds=0.001)
    assert state["admission_policy"] == "technical_only"
    assert supervisor.load_settings(state["frozen"]["precheck"])["admission_policy"] == "technical_only"


def test_technical_batch_does_not_launch_or_wait_for_legacy_prepared_jobs(inputs, monkeypatch):
    root = inputs["output"]
    root.mkdir()
    config = supervisor.load_settings(inputs["config"])
    config["admission_policy"] = "technical_only"
    write_json(root / "configs" / "precheck.json", config)
    ledger = root.parent / "shared-dispatch"
    with supervisor.dispatch._db(ledger) as db:
        for key, path in (
            ("old", "/old/configs/precheck.json"),
            ("new", str(root / "configs" / "precheck.json")),
        ):
            db.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    "source-sha",
                    "caption",
                    0.0,
                    1.0,
                    "recipe",
                    "prepared",
                    json.dumps({"precheck_config": path}),
                    None,
                    None,
                    1.0,
                ),
            )
    assert [row["job_key"] for row in supervisor._job_rows(root, ledger)] == ["new"]
    assert supervisor._job_progress(root, ledger)["remaining"] == 1
    calls = []
    monkeypatch.setattr(
        supervisor.dispatch, "launch_pending", lambda output, **kwargs: calls.append(kwargs) or []
    )
    supervisor._launch_reserved(root, 2, ledger)
    assert calls == [{"max_workers": 2, "precheck_config": root / "configs" / "precheck.json"}]


def test_legacy_protected_failure_prevents_false_batch_completion(inputs, monkeypatch):
    config = supervisor.load_settings(inputs["config"])
    config["admission_policy"] = "technical_only"
    write_json(inputs["config"], config)
    ledger = inputs["output"].parent / "shared-dispatch"
    inputs["dispatch_output"] = ledger
    row = supervisor.read_jsonl(inputs["manifest"])[0]
    with supervisor.dispatch._db(ledger) as db:
        db.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "protected",
                "source-sha",
                "handpose",
                0.0,
                1.0,
                "recipe",
                "failed",
                json.dumps(
                    {
                        "precheck_config": "/old/config.json",
                        "entry": {"source_id": row["source_id"], "source_frame_range": [0, 2]},
                    }
                ),
                None,
                None,
                1.0,
            ),
        )
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    monkeypatch.setattr(supervisor.dispatch, "retire_unstarted_reservations", lambda *a: {"retired": []})
    monkeypatch.setattr(
        supervisor.dispatch,
        "dispatch_once",
        lambda *a, **k: {
            "new_reservations": [],
            "launched": [],
            "overlap_pending": [{"conflicts": [{"job_key": "protected"}]}],
        },
    )
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    assert state["dispatch"]["remaining"] == 0
    assert state["phase"] == "attention_required" and state["exit_status"] == 2
    assert not state["batch_complete"]
    assert state["protected_unfinished_intervals"][0]["state"] == "failed"
    with supervisor.dispatch._db(ledger) as db:
        db.execute("UPDATE jobs SET state='complete' WHERE job_key='protected'")
    assert supervisor._protected_unfinished(state["latest_dispatch"], ledger) == []


@pytest.mark.parametrize("problem", ["19", "duplicate", "wrong-import", "wrong-id", "old-path", "selection"])
def test_old_or_mismatched_inputs_are_rejected_without_creating_output(inputs, problem):
    rows = supervisor.read_jsonl(inputs["manifest"])
    if problem == "19":
        rows.pop()
    elif problem == "duplicate":
        rows[-1] = rows[0]
    elif problem == "wrong-import":
        rows[0]["provenance"]["catalog_import_id"] = "old-batch"
    elif problem == "wrong-id":
        rows[0]["provenance"]["metadata"]["video_id"] = "old-demo"
    elif problem == "old-path":
        rows[0]["video_path"] = "/old/sample.mp4"
    else:
        proof = json.loads(inputs["selection"].read_text())
        proof["manifest_sha256"] = "0" * 64
        write_json(inputs["selection"], proof)
    inputs["manifest"].write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        supervisor.make_plan(**inputs)
    assert not inputs["output"].exists()


def test_source_parallelism_and_every_partial_snapshot_are_explicit(inputs, monkeypatch):
    plan = supervisor.make_plan(**inputs)
    lock, barrier = threading.Lock(), threading.Barrier(4)
    active = maximum = 0

    def inspect(row, root, config):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        barrier.wait(timeout=10)
        value = report(row, root, config)
        with lock:
            active -= 1
        return value

    monkeypatch.setattr(supervisor, "_inspect_one", inspect)
    snapshots = []
    original = supervisor._aggregate

    def aggregate(root, reports, config, progress):
        path = original(root, reports, config, progress)
        summary = json.loads((Path(path) / "summary.json").read_text())
        snapshots.append(summary)
        return path

    monkeypatch.setattr(supervisor, "_aggregate", aggregate)
    state = supervisor.execute_plan(plan, poll_seconds=0.001)
    assert maximum == 4 and state["exit_status"] == 0 and state["batch_complete"]
    assert [s["source_progress"]["completed"] for s in snapshots] == list(range(1, 21))
    assert all(s["source_progress"]["total"] == 20 and not s["batch_complete"] for s in snapshots[:-1])
    assert len(supervisor.load_snapshot(inputs["output"] / "qc")[1]) == 20
    assert (inputs["output"] / "supervisor.pid.json").is_file()


def test_source_failure_is_archived_in_full_batch_report(inputs, monkeypatch):
    def inspect(row, root, config):
        if row["source_id"] == "source-02":
            raise RuntimeError("synthetic source failure")
        return report(row, root, config)

    monkeypatch.setattr(supervisor, "_inspect_one", inspect)
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    assert state["batch_complete"] and state["exit_status"] == 1
    assert state["source_failures"] == ["source-02"]
    values = supervisor.load_snapshot(inputs["output"] / "qc")[1]
    failed = next(value for value in values if value["source"]["source_id"] == "source-02")
    assert failed["analysis"]["status"] == "error"
    assert failed["analysis"]["execution_error"]["message"] == "synthetic source failure"
    assert len(values) == 20


def test_stop_event_prevents_new_sources_and_new_dispatch_without_killing_work(inputs, monkeypatch):
    stopped, inspected, dispatched = threading.Event(), [], []

    def inspect(row, root, config):
        inspected.append(row["source_id"])
        stopped.set()
        return report(row, root, config)

    monkeypatch.setattr(supervisor, "_inspect_one", inspect)
    monkeypatch.setattr(supervisor.dispatch, "dispatch_once", lambda *a, **k: dispatched.append(a))
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001, stop_event=stopped)
    assert 1 <= len(inspected) <= 4 and not dispatched
    assert state["phase"] == "interrupted" and state["exit_status"] == 143
    assert not state["batch_complete"] and state["source_progress"]["pending"]


def test_resume_reuses_finished_sources_and_rejects_changed_identity(inputs, monkeypatch):
    stopped, calls = threading.Event(), []

    def first(row, root, config):
        calls.append(row["source_id"])
        stopped.set()
        return report(row, root, config)

    monkeypatch.setattr(supervisor, "_inspect_one", first)
    plan = supervisor.make_plan(**inputs)
    supervisor.execute_plan(plan, poll_seconds=0.001, stop_event=stopped)
    before = set(calls)
    monkeypatch.setattr(
        supervisor,
        "_inspect_one",
        lambda row, root, config: calls.append(row["source_id"]) or report(row, root, config),
    )
    state = supervisor.execute_plan(plan, poll_seconds=0.001)
    assert state["batch_complete"] and len(calls) == len(set(calls)) == 20
    assert before <= set(calls)
    inputs["caption_config"].write_text('{"concurrency":2}')
    changed = supervisor.make_plan(**inputs)
    with pytest.raises(ValueError, match="已有批次不同"):
        supervisor.execute_plan(changed, poll_seconds=0.001)


def test_final_sources_drain_prepared_jobs_instead_of_claiming_completion(inputs, monkeypatch):
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    pending, pumps = [], []

    def dispatch_once(root, config, destination, **kwargs):
        count = len(supervisor.load_snapshot(root)[1])
        if count == 20:
            pending.append("synthetic-job")
        return {"launched": [], "new_reservations": [], "overlap_pending": []}

    def progress(root, dispatch_output=None):
        return {"counts": {"prepared": len(pending)}, "remaining": len(pending), "failed_jobs": []}

    def launch(root, maximum, dispatch_output=None):
        pumps.append(maximum)
        if pending:
            pending.pop()
        return []

    monkeypatch.setattr(supervisor.dispatch, "dispatch_once", dispatch_once)
    monkeypatch.setattr(supervisor, "_job_progress", progress)
    monkeypatch.setattr(supervisor, "_launch_reserved", launch)
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    assert state["batch_complete"] and not pending and pumps and set(pumps) == {2}


def test_config_drift_stops_new_dispatch_and_records_failure(inputs, monkeypatch):
    changed, dispatched = threading.Event(), []

    def inspect(row, root, config):
        if not changed.is_set():
            changed.set()
            inputs["caption_config"].write_text('{"concurrency":2}')
        return report(row, root, config)

    monkeypatch.setattr(supervisor, "_inspect_one", inspect)
    monkeypatch.setattr(supervisor.dispatch, "dispatch_once", lambda *a, **k: dispatched.append(a))
    with pytest.raises(ValueError, match="发生变化"):
        supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    state = json.loads((inputs["output"] / "batch-state.json").read_text())
    assert state["phase"] == "failed" and state["exit_status"] == 1 and not dispatched


def test_repeated_hard_crashes_stop_after_three_launches_and_are_reported(inputs, monkeypatch):
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    key = "c" * 64
    registered = []

    def reserve(root, config, destination, **kwargs):
        if registered:
            return {"launched": []}
        registered.append(key)
        with supervisor.dispatch._db(destination) as db:
            db.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    "a" * 64,
                    "caption",
                    0.0,
                    1.0,
                    "synthetic-recipe",
                    "running",
                    json.dumps(
                        {"precheck_config": str(config), "precheck_config_sha256": file_digest(config)}
                    ),
                    99999999,
                    "dead",
                    1.0,
                ),
            )
        return {"launched": [{"job_key": key, "pid": 99999999}]}

    def restart(root, maximum, dispatch_output=None):
        rows = supervisor._job_rows(root, dispatch_output)
        return [{"job_key": key, "pid": 99999999}] if rows[0]["state"] == "running" else []

    monkeypatch.setattr(supervisor.dispatch, "dispatch_once", reserve)
    monkeypatch.setattr(supervisor, "_launch_reserved", restart)
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    assert state["launch_attempts"][key] == 3
    assert state["dispatch"]["failed_jobs"] == [key] and state["exit_status"] == 1
    assert (inputs["output"] / "dispatch" / "jobs" / key / "supervisor-failure.json").is_file()


def test_network_filesystem_is_rejected_before_any_output_creation(inputs, monkeypatch):
    monkeypatch.setattr(
        supervisor, "require_local_database", lambda _: (_ for _ in ()).throw(ValueError("本地磁盘"))
    )
    with pytest.raises(ValueError, match="本地磁盘"):
        supervisor.make_plan(**inputs)
    assert not inputs["output"].exists()


def test_shared_dispatch_output_is_reused_and_bound_to_resume_identity(inputs, monkeypatch):
    shared = inputs["output"].parent / "same-batch-smoke-ledger"
    with supervisor.dispatch._db(shared) as db:
        db.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "a" * 64,
                "b" * 64,
                "caption",
                0.0,
                1.0,
                "original-recipe",
                "complete",
                json.dumps({"precheck_config": str(inputs["output"] / "configs" / "precheck.json")}),
                None,
                None,
                1.0,
            ),
        )
    destinations = []
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    monkeypatch.setattr(
        supervisor.dispatch,
        "dispatch_once",
        lambda qc, config, output, **kwargs: destinations.append(str(output)) or {"launched": []},
    )
    plan = supervisor.make_plan(**inputs, dispatch_output=shared)
    state = supervisor.execute_plan(plan, poll_seconds=0.001)
    assert destinations and set(destinations) == {str(shared)}
    assert state["dispatch_output"] == str(shared) and state["dispatch"]["counts"]["complete"] == 1
    assert not (inputs["output"] / "dispatch").exists()
    assert supervisor._job_rows(inputs["output"], shared)[0]["state"] == "complete"
    changed = supervisor.make_plan(**inputs, dispatch_output=shared.parent / "different-ledger")
    with pytest.raises(ValueError, match="已有批次不同"):
        supervisor.execute_plan(changed, poll_seconds=0.001)


@pytest.mark.parametrize("new_stale_event", [False, True])
def test_stale_refresh_is_bounded_and_needs_attention_instead_of_hotloop_or_false_completion(
    inputs, monkeypatch, new_stale_event
):
    monkeypatch.setattr(supervisor, "_inspect_one", report)
    stale_key, draining_key = "d" * 64, "e" * 64
    snapshots, pumps = [], []

    def reserve(root, config, destination, **kwargs):
        count = len(supervisor.load_snapshot(root)[1])
        snapshots.append(count)
        with supervisor.dispatch._db(destination) as db:
            db.execute(
                "INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    stale_key,
                    "a" * 64,
                    "caption",
                    0.0,
                    1.0,
                    "recipe",
                    "stale_admission",
                    json.dumps(
                        {"precheck_config": str(config), "precheck_config_sha256": file_digest(config)}
                    ),
                    None,
                    None,
                    1.0,
                ),
            )
            if count == 20:
                db.execute(
                    "INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        draining_key,
                        "b" * 64,
                        "handpose",
                        0.0,
                        1.0,
                        "recipe",
                        "prepared",
                        json.dumps(
                            {"precheck_config": str(config), "precheck_config_sha256": file_digest(config)}
                        ),
                        None,
                        None,
                        1.0,
                    ),
                )
        return {"launched": []}

    def launch(root, maximum, dispatch_output=None):
        if not snapshots or snapshots[-1] != 20:
            return []
        pumps.append(maximum)
        with supervisor.dispatch._db(dispatch_output) as db:
            if new_stale_event and len(pumps) == 2:
                db.execute("UPDATE jobs SET updated=2 WHERE job_key=?", (stale_key,))
            if len(pumps) >= 6:
                db.execute("UPDATE jobs SET state='complete' WHERE job_key=?", (draining_key,))
        return []

    monkeypatch.setattr(supervisor.dispatch, "dispatch_once", reserve)
    monkeypatch.setattr(supervisor, "_launch_reserved", launch)
    state = supervisor.execute_plan(supervisor.make_plan(**inputs), poll_seconds=0.001)
    assert len(pumps) >= 6
    assert snapshots.count(20) == (2 if new_stale_event else 1)
    assert state["phase"] == "attention_required" and state["exit_status"] == 2
    assert state["source_progress"]["completed"] == 20 and not state["batch_complete"]
    assert state["dispatch"]["pending_jobs"] == [stale_key] and not state["dispatch"]["failed_jobs"]
    rows = {row["job_key"]: row for row in supervisor._job_rows(inputs["output"])}
    assert rows[stale_key]["state"] == "stale_admission" and rows[draining_key]["state"] == "complete"
