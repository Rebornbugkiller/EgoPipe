import importlib.util
import json
import os
import signal
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("supervise_node_local", SCRIPTS / "supervise_node_local.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Clock:
    def __init__(self):
        self.now = 100.0
    def time(self):
        return self.now
    def monotonic(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def test_run_lock_refuses_concurrent_and_previously_recorded_run(tmp_path):
    with mod.exclusive_run(tmp_path):
        with pytest.raises(BlockingIOError):
            with mod.exclusive_run(tmp_path):
                pass
    (tmp_path / "state.json").write_text("{}")
    with pytest.raises(FileExistsError):
        with mod.exclusive_run(tmp_path):
            pass


def test_common_deadline_cannot_extend_or_enter_cleanup():
    mod.validate_deadline(100, 700, now=101)
    for deadline in (701, float("inf"), 160):
        with pytest.raises(ValueError):
            mod.validate_deadline(100, deadline, now=101)
    with pytest.raises(TimeoutError):
        mod.validate_deadline(100, 700, now=640)
    with pytest.raises(ValueError):
        mod.validate_deadline(102, 700, now=100)


def test_gpu0_preflight_checks_exact_device_and_compute_processes():
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="0, GPU-zero, 0, 0\n" if "--query-gpu=index,uuid,memory.used,utilization.gpu" in argv
                               else "")
    snapshot = mod.gpu0_snapshot(runner=run)
    mod.ensure_gpu0_idle(snapshot)
    assert all("--id=0" in argv for argv in calls)
    for change in ({"compute_apps": [{"pid": 123}]}, {"memory_used_mib": 1}, {"utilization_percent": 1}):
        with pytest.raises(RuntimeError):
            mod.ensure_gpu0_idle({**snapshot, **change})
    with pytest.raises(ValueError):
        mod.gpu0_snapshot(runner=lambda *a, **kw: SimpleNamespace(stdout="1, GPU-one, 0, 0\n"))


def test_observation_marker_is_fenced_to_common_start_and_cleanup(tmp_path):
    path = tmp_path / "end.json"
    assert mod.observation_end(path, started_at=100, cleanup_at=120, deadline=700) is None
    path.write_text(json.dumps({"started_at": 100, "end_epoch": 130}))
    assert mod.observation_end(path, started_at=100, cleanup_at=120, deadline=700) == 130
    for value in ({"started_at": 99, "end_epoch": 130}, {"started_at": 100, "end_epoch": 119},
                  {"started_at": 100, "end_epoch": 700}):
        path.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            mod.observation_end(path, started_at=100, cleanup_at=120, deadline=700)


def test_same_process_rejects_reused_and_zombie_pid():
    saved = {"pid": 20, "start_ticks": 1000}
    assert mod.same_process(saved, reader=lambda _: SimpleNamespace(start_ticks=1000, state="S"))
    assert not mod.same_process(saved, reader=lambda _: SimpleNamespace(start_ticks=1001, state="S"))
    assert not mod.same_process(saved, reader=lambda _: SimpleNamespace(start_ticks=1000, state="Z"))


def test_guard_owner_death_finds_setsid_orphan_but_does_not_kill_reused_pid(tmp_path, monkeypatch):
    owner = mod.ProcessIdentity(10, 100, 1, 10, "S")
    old = mod.ProcessIdentity(12, 102, 11, 12, "S")
    child = mod.ProcessIdentity(11, 101, 1, 11, "S")
    orphan = mod.ProcessIdentity(13, 103, 1, 13, "S")
    reused = mod.ProcessIdentity(12, 999, 1, 12, "S")
    (tmp_path / "owner.json").write_text(json.dumps(asdict(owner)))
    (tmp_path / "components.json").write_text(json.dumps([{"identity": asdict(child),
        "ownership_token": "component", "known": [asdict(child), asdict(old)]}]))
    alive = {11: child, 12: reused, 13: orphan}
    original = mod.RoundProcessTree
    def tree(root, roots, **kwargs):
        return original(root, roots, reader=alive.get, table_reader=lambda: dict(alive),
            token_reader=lambda pid, token: pid in {11, 13}, **kwargs)
    monkeypatch.setattr(mod, "RoundProcessTree", tree)
    monkeypatch.setattr(mod, "same_process", lambda _: False)
    clock = Clock()
    monkeypatch.setattr(mod, "time", clock)
    signals = []
    def checked(identity, number):
        assert number == signal.SIGKILL
        signals.append(identity.pid)
        alive.pop(identity.pid)
        return "sent"
    monkeypatch.setattr(mod, "send_checked_signal", checked)
    assert mod.guard(SimpleNamespace(run_root=tmp_path, deadline_unix_s=200)) == 0
    assert set(signals) == {11, 13}
    assert 12 in alive
    value = json.loads((tmp_path / "guard-cleanup.json").read_text())
    assert value["owned_processes_stopped"]


def test_guard_handles_owner_death_in_spawn_to_record_gap(tmp_path, monkeypatch):
    owner = mod.ProcessIdentity(10, 100, 1, 10, "S")
    orphan = mod.ProcessIdentity(14, 104, 1, 14, "S")
    (tmp_path / "owner.json").write_text(json.dumps(asdict(owner)))
    (tmp_path / "components.json").write_text(json.dumps([{"identity": None,
        "ownership_token": "spawn-token", "known": []}]))
    alive = {14: orphan}
    original = mod.RoundProcessTree
    monkeypatch.setattr(mod, "RoundProcessTree", lambda root, roots, **kw: original(root, roots,
        reader=alive.get, table_reader=lambda: dict(alive), token_reader=lambda p, t: p == 14, **kw))
    monkeypatch.setattr(mod, "same_process", lambda _: False)
    monkeypatch.setattr(mod, "send_checked_signal", lambda item, _: alive.pop(item.pid) and "sent")
    mod.guard(SimpleNamespace(run_root=tmp_path, deadline_unix_s=mod.time.time() + 100))
    assert not alive


@pytest.fixture
def fake_node(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "enable_subreaper", lambda: None)
    affinity = set(range(128))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: affinity, raising=False)
    def set_affinity(pid, cpus):
        affinity.clear()
        affinity.update(cpus)
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    events = []
    def identity(pid):
        return mod.ProcessIdentity(pid, pid + 1000, 1, pid, "S")
    monkeypatch.setattr(mod, "process_identity", identity)
    class Process:
        next_pid = 8000
        def __init__(self, argv, **kwargs):
            self.pid = Process.next_pid
            Process.next_pid += 1
            self.returncode = 0
            self.is_worker = "benchmark_node_local.py" in str(argv[1])
            events.append("worker" if self.is_worker else "guardian")
            if self.is_worker:
                assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
                assert kwargs["env"]["EGO_ROUND_COMPONENT_ID"]
        def poll(self):
            return self.returncode
        def wait(self, **kwargs):
            return self.returncode
    monkeypatch.setattr(mod.subprocess, "Popen", Process)
    class Sampler:
        def __init__(self, path):
            self.path = path
        def start(self):
            events.append("sampler_start")
        def close(self, **kwargs):
            events.append("sampler_close")
            return True
    monkeypatch.setattr(mod, "ResourceSampler", Sampler)
    class Tree:
        def __init__(self, root, *a, **kw):
            self.root = root
            self.known = {root.pid: root}
        def refresh(self):
            pass
        def reap_orphans(self):
            pass
    monkeypatch.setattr(mod, "RoundProcessTree", Tree)
    def clean(*a, **kw):
        events.append("cleanup")
        return {"verified_stopped": True, "actions": [], "remaining": []}
    monkeypatch.setattr(mod, "cleanup_wave", clean)
    snapshot = {"index": 0, "memory_used_mib": 0, "utilization_percent": 0,
                "compute_apps": [], "released": True}
    monkeypatch.setattr(mod, "gpu0_snapshot", lambda: dict(snapshot))
    config = tmp_path / "bridge.json"
    config.write_text(json.dumps({"env": {"CUDA_VISIBLE_DEVICES": "0"}}))
    root = tmp_path / "run"
    root.mkdir()
    end = root / "observation-end.json"
    end.write_text(json.dumps({"started_at": 100, "end_epoch": 101}))
    args = SimpleNamespace(config=config, request=tmp_path / "request.json", run_root=root,
        node_id="test", started_at=100, deadline_unix_s=200, repeat=3, observation_end_file=end)
    return args, events, clock, snapshot, Process


def test_supervisor_samples_before_model_and_cleans_before_common_observation_end(fake_node):
    args, events, clock, _, _ = fake_node
    assert mod.supervise(args) == 0
    state = json.loads((args.run_root / "state.json").read_text())
    assert events == ["sampler_start", "guardian", "worker", "cleanup", "sampler_close"]
    assert state["status"] == "complete"
    assert state["cpu_affinity_count"] == 64
    assert state["cpu_affinity"] == list(range(64))
    assert state["observation_end_epoch"] == 101
    assert state["cleanup_finished_at"] < state["finished_at"]
    assert state["owned_processes_stopped"] and state["guardian_stopped"]
    assert state["final_gpu_snapshot"]["released"]
    assert state["hard_deadline_met"]
    command = mod.worker_command(args)
    assert command[command.index("--run-root") + 1] == str(args.run_root)


def test_gpu0_busy_refuses_to_launch_any_worker_or_guardian(fake_node):
    args, events, _, snapshot, _ = fake_node
    snapshot["memory_used_mib"] = 8
    assert mod.supervise(args) == 1
    assert events == []
    state = json.loads((args.run_root / "state.json").read_text())
    assert "不抢占" in state["error"]


def test_deadline_stops_worker_even_without_observation_marker(fake_node, monkeypatch):
    args, events, clock, _, process_class = fake_node
    args.observation_end_file.unlink()
    def poll(self):
        return None if self.is_worker else 0
    monkeypatch.setattr(process_class, "poll", poll)
    assert mod.supervise(args) == 1
    state = json.loads((args.run_root / "state.json").read_text())
    assert state["stop_reason"] == "local_cleanup_deadline"
    assert state["cleanup_finished_at"] <= 140.21
    assert state["hard_deadline_met"]
    assert "cleanup" in events


def test_supervisor_refuses_gpu_remap_before_launch(fake_node, monkeypatch):
    args, events, _, _, _ = fake_node
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES=0"):
        mod.supervise(args)
    assert not events


def test_peer_stop_is_fenced_and_does_not_treat_absent_file_as_failure(tmp_path):
    assert mod.requested_stop(tmp_path, 100) is None
    path = tmp_path / "stop-request.json"
    path.write_text(json.dumps({"started_at": 99, "reason": "peer_failed"}))
    assert mod.requested_stop(tmp_path, 100) is None
    path.write_text(json.dumps({"started_at": 100, "reason": "peer_failed"}))
    assert mod.requested_stop(tmp_path, 100)["reason"] == "peer_failed"


def test_peer_failure_before_launch_starts_no_gpu_worker(fake_node):
    args, events, _, _, _ = fake_node
    (args.run_root / "stop-request.json").write_text(json.dumps({"started_at": 100, "reason": "peer_failed"}))
    assert mod.supervise(args) == 1
    assert events == []


def test_guard_runs_at_its_local_deadline_without_shared_heartbeat(tmp_path, monkeypatch):
    owner = mod.ProcessIdentity(10, 100, 1, 10, "S")
    (tmp_path / "owner.json").write_text(json.dumps(asdict(owner)))
    (tmp_path / "components.json").write_text("[]")
    clock = Clock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "same_process", lambda _: True)
    signals = []
    monkeypatch.setattr(mod, "send_checked_signal", lambda item, sig: signals.append((item.pid, sig)) or "sent")
    assert mod.guard(SimpleNamespace(run_root=tmp_path, deadline_unix_s=126)) == 0
    assert 101 <= clock.time() < 102
    assert signals == [(10, signal.SIGTERM)]
