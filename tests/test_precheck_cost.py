import json
import resource
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ego_pipeline.precheck import service
from ego_pipeline.precheck.settings import validate_settings
from ego_pipeline.store import write_json


def test_parallel_workers_use_self_reported_cpu_instead_of_process_wide_children_usage(tmp_path, monkeypatch):
    barrier = threading.Barrier(4)
    usage_calls = []

    def global_children_usage(*_):
        usage_calls.append(1)
        # Emulate unrelated children finishing while another worker is waiting.
        return SimpleNamespace(ru_utime=len(usage_calls) * 1000.0, ru_stime=len(usage_calls) * 500.0)

    def popen(args, **kwargs):
        directory = service.Path(args[-1])
        number = int(json.loads(service.Path(args[-2]).read_text())["video_path"])

        def wait(timeout=None):
            barrier.wait(timeout=5)
            write_json(
                directory / "analysis.json", {"status": "complete", "cost": {"cpu_seconds": number + 0.25}}
            )
            return 0

        return SimpleNamespace(pid=99999999, returncode=0, wait=wait, poll=lambda: 0)

    monkeypatch.setattr(resource, "getrusage", global_children_usage)
    monkeypatch.setattr(service.subprocess, "Popen", popen)
    config = validate_settings({"analysis": {"timeout_s": 10.0}})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(service.execute_analysis, {"video_path": str(i)}, config, tmp_path / str(i))
            for i in range(4)
        ]
        results = [future.result(timeout=10) for future in futures]
    assert [result[2] for result in results] == [0.25, 1.25, 2.25, 3.25]
    assert not usage_calls


@pytest.mark.parametrize(
    "body,returncode",
    [
        ({"status": "complete"}, 0),
        ({"status": "complete", "cost": None}, 0),
        ({"status": "complete", "cost": {"cpu_seconds": -1}}, 0),
        ({"status": "complete", "cost": {"cpu_seconds": True}}, 0),
        ({"status": "complete", "cost": {"cpu_seconds": "12"}}, 0),
        ({"status": "complete", "cost": {"cpu_seconds": float("inf")}}, 0),
        ({"status": "error", "cost": {"cpu_seconds": 12}}, 0),
        ({"status": "complete", "cost": {"cpu_seconds": 12}}, 1),
    ],
)
def test_failed_or_missing_worker_cpu_is_unknown_instead_of_global_difference(
    tmp_path, monkeypatch, body, returncode
):
    def popen(args, **kwargs):
        # JSON permits an Infinity token here only to exercise rejection of malformed worker cost.
        (service.Path(args[-1]) / "analysis.json").write_text(json.dumps(body))
        return SimpleNamespace(
            pid=99999999, returncode=returncode, wait=lambda timeout=None: returncode, poll=lambda: returncode
        )

    monkeypatch.setattr(service.subprocess, "Popen", popen)
    result, _, cpu = service.execute_analysis(
        {"video_path": "unused"}, validate_settings({"analysis": {"timeout_s": 10.0}}), tmp_path / "worker"
    )
    assert cpu is None
    assert result["status"] == (body["status"] if returncode == 0 else "error")


@pytest.mark.parametrize("schema,expected", [("ego.precheck.v2", 0.5)])
def test_source_controller_cpu_uses_current_thread_even_when_process_cpu_jumps(
    tmp_path, monkeypatch, schema, expected
):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"synthetic source; worker is mocked")
    thread_ticks = iter((10.0, 10.5, 11.0))
    process_calls = []
    monkeypatch.setattr(service.time, "thread_time", lambda: next(thread_ticks))
    monkeypatch.setattr(
        service.time, "process_time", lambda: process_calls.append(1000.0) or len(process_calls) * 1000.0
    )
    monkeypatch.setattr(
        service, "execute_analysis", lambda *a: (service.error_analysis("synthetic_failure"), 2.0, None)
    )
    cfg = validate_settings({"schema_version": schema})
    report = service.inspect_source(
        {"source_id": "source", "video_path": str(path)}, cfg, tmp_path / "qc", {}
    )
    assert report["cost"]["controller_cpu_seconds"] == expected
    assert report["cost"]["controller_cpu_scope"] == "current_controller_thread" and not process_calls
    assert report["cost"]["worker_cpu_seconds"] is None
    assert "excludes_interpreter_startup_and_imports" in report["cost"]["worker_cpu_scope"]
    ledger = list((tmp_path / "qc" / "attempt-ledger").glob("*.json"))
    assert len(ledger) == 1
    assert json.loads(ledger[0].read_text())["cost"]["controller_cpu_seconds"] == expected


def test_controller_cpu_fallback_explicitly_declares_process_wide_scope(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"synthetic source")
    ticks = iter((100.0, 102.0))
    monkeypatch.delattr(service.time, "thread_time", raising=False)
    monkeypatch.setattr(service.time, "process_time", lambda: next(ticks))
    monkeypatch.setattr(
        service, "execute_analysis", lambda *a: (service.error_analysis("synthetic_failure"), 2.0, None)
    )
    report = service.inspect_source(
        {"source_id": "source", "video_path": str(path)}, validate_settings({}), tmp_path / "qc", {}
    )
    assert report["cost"]["controller_cpu_seconds"] == 2.0
    assert report["cost"]["controller_cpu_scope"].startswith("whole_controller_process_fallback;")
    assert "may_overlap" in report["cost"]["controller_cpu_scope"]
