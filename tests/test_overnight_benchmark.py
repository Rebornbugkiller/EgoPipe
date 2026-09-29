"""监督器的故障路径与进程归属测试；不启动模型或 GPU。"""
from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/overnight_benchmark.py"
SPEC = importlib.util.spec_from_file_location("overnight_benchmark_under_test", MODULE_PATH)
bm = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bm
SPEC.loader.exec_module(bm)


def identity(pid, ticks=10, parent=900, session=None, state="S"):
    return bm.ProcessIdentity(pid, ticks, parent, pid if session is None else session, state)


def test_deadline_requires_explicit_utc():
    assert bm.utc_timestamp("2026-09-26T00:00:00Z") == bm.utc_timestamp("2026-09-26T00:00:00+00:00")
    for value in ("2026-09-26T00:00:00", "2026-09-26T08:00:00+08:00", "invalid"):
        with pytest.raises(argparse.ArgumentTypeError):
            bm.utc_timestamp(value)


def test_proc_name_can_contain_spaces_and_parentheses():
    fields = ["S", "99", "100", "101"] + ["0"] * 15 + ["123456"] + ["0"] * 8
    result = bm.parse_proc_stat(88, "88 (weird) worker (name)) " + " ".join(fields))
    assert result == bm.ProcessIdentity(88, 123456, 99, 101, "S")


def test_owned_tree_tracks_descendants_orphans_and_excludes_unrelated():
    rows = {
        100: identity(100),
        101: identity(101, parent=100, session=100),
        102: identity(102, parent=101, session=102),  # 后代主动 setsid。
        103: identity(103, parent=900, session=103),  # 被 subreaper 接管的孤儿。
        200: identity(200, parent=1, session=200),
        201: identity(201, parent=900, session=900),  # 监督器自己的 nvidia-smi。
    }
    tree = bm.ProcessTree(rows[100], reader=rows.get, table_reader=lambda: rows,
                          owner_pid=900, owner_session=900)
    tree.refresh()
    assert {row.pid for row in tree.alive()} == {100, 101, 102, 103}
    del rows[100]
    tree.refresh()
    assert {row.pid for row in tree.alive()} == {101, 102, 103}


def test_reused_pid_cannot_replace_a_tracked_identity():
    rows = {100: identity(100), 101: identity(101, parent=100, session=100)}
    tree = bm.ProcessTree(rows[100], reader=rows.get, table_reader=lambda: rows,
                          owner_pid=900, owner_session=900)
    tree.refresh()
    rows.update({100: identity(100, ticks=20, parent=1),
                 101: identity(101, ticks=20, parent=100, session=100),
                 102: identity(102, ticks=20, parent=100, session=100)})
    tree.refresh()
    assert tree.alive() == []
    assert tree.known[100].start_ticks == 10


def test_checked_signal_does_not_signal_reused_pid(monkeypatch):
    calls = []
    monkeypatch.setattr(bm.os, "kill", lambda *args: calls.append(args))
    assert bm.send_checked_signal(identity(100), signal.SIGKILL,
                                  reader=lambda pid: identity(pid, ticks=11)) == "exited_or_reused"
    assert calls == []


def test_pidfd_old_kernel_fallback_still_verifies_identity(monkeypatch):
    calls = []

    def unsupported(*args):
        raise OSError(errno.ENOSYS, "old kernel")

    monkeypatch.setattr(bm.os, "pidfd_open", unsupported, raising=False)
    monkeypatch.setattr(bm.signal, "pidfd_send_signal", lambda *args: None, raising=False)
    monkeypatch.setattr(bm.os, "kill", lambda *args: calls.append(args))
    row = identity(100)
    assert bm.send_checked_signal(row, signal.SIGINT, reader=lambda pid: row) == "sent"
    assert calls == [(100, signal.SIGINT)]


def test_stop_escalates_only_with_verified_owned_rows(monkeypatch):
    rows = {100: identity(100), 101: identity(101, parent=100, session=100)}
    tree = bm.ProcessTree(rows[100], reader=rows.get, table_reader=lambda: rows,
                          owner_pid=900, owner_session=900)
    calls = []

    def send(row, sig, **kwargs):
        calls.append((row.pid, sig))
        if sig == signal.SIGKILL:
            rows.pop(row.pid, None)
        return "sent"

    monkeypatch.setattr(bm, "send_checked_signal", send)
    monkeypatch.setattr(tree, "reap_orphans", lambda: None)
    result = bm.stop_tree(SimpleNamespace(poll=lambda: None), tree, interrupt=True, grace_s=0, term_grace_s=0)
    assert calls[0] == (100, signal.SIGINT)
    assert calls[1:3] == [(101, signal.SIGTERM), (100, signal.SIGTERM)]
    assert calls[3:] == [(101, signal.SIGKILL), (100, signal.SIGKILL)]
    assert result["verified_stopped"]


def test_unknown_child_identity_is_reported_without_signalling(monkeypatch):
    monkeypatch.setattr(bm, "process_identity", lambda pid: None)
    monkeypatch.setattr(bm.os, "kill", lambda *args: pytest.fail("must not signal an unverified PID"))
    result = bm.cleanup_wave(SimpleNamespace(pid=777, poll=lambda: None), None,
                             interrupt=True, grace_s=0, term_grace_s=0)
    assert not result["verified_stopped"]
    assert result["remaining"][0]["reason"] == "cannot_verify_identity"


def test_telemetry_close_before_start_is_safe(tmp_path):
    bm.Telemetry(tmp_path, [tmp_path], 0, 0).close()


def test_manifest_paths_are_resolved_and_duplicates_rejected(tmp_path):
    path = tmp_path / "manifest.jsonl"
    row = {"session_id": "clip", "video_path": "clips/a.mp4", "imu_path": "sensors/imu.csv"}
    path.write_text(json.dumps(row) + "\n")
    value = bm.read_manifest(path)[0]
    assert value["video_path"] == str(tmp_path / "clips/a.mp4")
    assert value["imu_path"] == str(tmp_path / "sensors/imu.csv")
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="重复"):
        bm.read_manifest(path)


def test_summary_counts_completed_exports_and_missing_sessions(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "latest-run.json").write_text(json.dumps({
        "sessions": {"a": {"status": "succeeded", "video_hours": 0.5}, "b": {"status": "failed"},
                     "foreign": {"status": "succeeded", "video_hours": 9}},
        "cached_tasks": 2, "task_count": 7, "wall_hours": 1,
    }))
    result = bm.wave_summary(tmp_path, [{"session_id": key} for key in ["a", "b", "c"]])
    assert result["succeeded"] == 1
    assert result["failed_session_ids"] == ["b", "c"]
    assert result["completed_video_hours"] == 0.5
    assert result["cached_tasks"] == 2


def test_cost_estimate_includes_failure_wall_time_and_rejects_cache():
    config = {"stages": {key: {"backend": "real"} for key in ["calibration", "camera", "hands", "caption"]}}
    state = {"wall_seconds": 7200, "totals": {"completed_video_hours": 10, "cached_tasks": 0, "synthetic": False}}
    assert bm.estimate(state, config)["rough_hours_for_100_video_hours"] == 20
    state["totals"]["cached_tasks"] = 1
    assert bm.estimate(state, config)["rough_hours_for_100_video_hours"] is None
    state["totals"].update(cached_tasks=0, synthetic=True)
    assert bm.estimate(state, config)["rough_hours_for_100_video_hours"] is None
    state["totals"]["synthetic"] = False
    config["stages"]["camera"]["backend"] = "imported"
    assert bm.estimate(state, config)["rough_hours_for_100_video_hours"] is None


@pytest.fixture
def fake_supervision(tmp_path, monkeypatch):
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps({"session_id": key, "video_path": f"{key}.mp4"}) + "\n"
                                for key in ["a", "b"]))
    config = tmp_path / "config.yaml"
    config.write_text("stages: {}\n")
    args = SimpleNamespace(manifest=str(manifest), config=str(config), run_root=str(tmp_path / "run"),
                           deadline_utc=time.time() + 600, wave_size=1, repeat=False,
                           python=sys.executable, project_dir=str(tmp_path), disk_path=[],
                           min_free_gb=0, min_free_percent=0, grace_seconds=0, term_grace_seconds=0)
    monkeypatch.setattr(bm.sys, "platform", "linux")
    monkeypatch.setattr(bm, "enable_subreaper", lambda: None)
    monkeypatch.setattr(bm, "boot_id", lambda: "test-boot")
    monkeypatch.setattr(bm, "process_identity", lambda pid: identity(pid))
    monkeypatch.setattr(bm, "Telemetry", lambda *args: SimpleNamespace(
        thread=SimpleNamespace(start=lambda: None), snapshot=lambda: {}, close=lambda: None))
    monkeypatch.setattr(bm, "cleanup_wave", lambda *args, **kwargs: {
        "actions": [], "remaining": [], "verified_stopped": True})
    launches = []
    outcomes = {}

    def popen(command, **kwargs):
        wave_path = Path(command[command.index("--manifest") + 1])
        output = Path(command[command.index("--output") + 1])
        rows = bm.read_manifest(wave_path)
        launches.append([row["session_id"] for row in rows])
        if len(launches) == outcomes.get("deadline_after_launch"):
            args.deadline_utc = time.time() - 1
        failed = set(outcomes.get("failed", []))
        sessions = {row["session_id"]: {"status": "failed"} if row["session_id"] in failed else {
            "status": "succeeded", "video_hours": 0.5} for row in rows}
        output.mkdir()
        (output / "latest-run.json").write_text(json.dumps({"sessions": sessions, "task_count": len(rows)}))
        code = 1 if any(row["session_id"] in failed for row in rows) else 0
        return SimpleNamespace(pid=1234, poll=lambda: code)

    monkeypatch.setattr(bm.subprocess, "Popen", popen)
    return args, launches, outcomes


def test_failed_wave_does_not_block_later_samples(fake_supervision):
    args, launches, outcomes = fake_supervision
    outcomes["failed"] = ["a"]
    assert bm.supervise(args) == 0
    state = bm.read_status(Path(args.run_root))
    assert launches == [["a"], ["b"]]
    assert state["finished"] and state["owned_processes_stopped"]
    assert state["totals"]["succeeded"] == state["totals"]["failed"] == 1
    assert state["totals"]["completed_video_hours"] == 0.5
    assert state["quarantined_session_ids"] == ["a"]
    assert state["stop_reason"] == "manifest_exhausted"


def test_repeat_quarantines_failures_and_keeps_unique_hours(fake_supervision):
    args, launches, outcomes = fake_supervision
    args.repeat = True
    outcomes.update(failed=["a"], deadline_after_launch=3)
    assert bm.supervise(args) == 0
    state = bm.read_status(Path(args.run_root))
    assert launches == [["a"], ["b"], ["b"]]
    assert state["stop_reason"] == "deadline"
    assert state["totals"]["completed_video_hours"] == 1
    assert state["totals"]["unique_completed_video_hours"] == 0.5


def test_low_disk_starts_no_wave(fake_supervision, monkeypatch):
    args, launches, _ = fake_supervision
    monkeypatch.setattr(bm, "disk_status", lambda *args: [{"low": True}])
    assert bm.supervise(args) == 0
    assert launches == []
    assert bm.read_status(Path(args.run_root))["stop_reason"] == "disk_low"


def test_expired_deadline_starts_no_wave(fake_supervision):
    args, launches, _ = fake_supervision
    args.deadline_utc = time.time() - 1
    assert bm.supervise(args) == 0
    assert launches == []
    state = bm.read_status(Path(args.run_root))
    assert state["stop_reason"] == "deadline" and state["finished"]


def test_cleanup_not_verified_stops_later_waves(fake_supervision, monkeypatch):
    args, launches, _ = fake_supervision
    monkeypatch.setattr(bm, "cleanup_wave", lambda *args, **kwargs: {
        "remaining": [{"pid": 1234}], "verified_stopped": False})
    assert bm.supervise(args) == 3
    assert launches == [["a"]]
    state = bm.read_status(Path(args.run_root))
    assert state["finished"] and not state["owned_processes_stopped"]
    assert state["stop_reason"] == "cleanup_incomplete"


def test_status_is_read_only_and_reports_stale_process(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    bm.atomic_json(path, {"hostname": bm.socket.gethostname(), "supervisor": {"pid": 123, "start_ticks": 1},
                          "boot_id": "boot", "finished": False})
    original, mtime = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(bm.sys, "platform", "linux")
    monkeypatch.setattr(bm, "boot_id", lambda: "boot")
    monkeypatch.setattr(bm, "process_identity", lambda pid: identity(pid, ticks=2))
    value = bm.read_status(tmp_path)
    assert value["stale_unfinished_state"] and value["status_read_only"]
    assert path.read_bytes() == original and path.stat().st_mtime_ns == mtime
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        bm.read_status(missing)
    assert not missing.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="真实 /proc 进程树验证需要 Linux")
def test_linux_cleanup_stops_setsided_grandchildren_without_touching_sibling(tmp_path):
    bm.enable_subreaper()
    ready = tmp_path / "child-ready"
    child_code = ("import os,signal,time; "
                  "signal.signal(signal.SIGINT,signal.SIG_IGN); signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                  f"open({str(ready)!r},'w').write(str(os.getpid())); time.sleep(120)")
    driver_code = ("import signal,subprocess,sys,time; "
                   "signal.signal(signal.SIGINT,signal.SIG_IGN); signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                   f"subprocess.Popen([sys.executable,'-c',{child_code!r}],start_new_session=True); time.sleep(120)")
    sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    driver = subprocess.Popen([sys.executable, "-c", driver_code], start_new_session=True)
    tree = bm.ProcessTree(bm.process_identity(driver.pid))
    try:
        limit = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < limit:
            tree.refresh()
            time.sleep(0.02)
        assert ready.exists()
        tree.refresh()
        child_pid = int(ready.read_text())
        assert child_pid in tree.known and sibling.pid not in tree.known
        cleanup = bm.stop_tree(driver, tree, interrupt=True, grace_s=0.05, term_grace_s=0.05)
        assert cleanup["verified_stopped"]
        assert sibling.poll() is None
        assert any(row["pid"] == child_pid and row["signal"] == "SIGKILL" for row in cleanup["actions"])
    finally:
        bm.cleanup_wave(driver, tree, interrupt=True, grace_s=0, term_grace_s=0)
        sibling.terminate()
        sibling.wait(timeout=5)
