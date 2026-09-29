import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import benchmark_crop_thp as mod  # noqa: E402


@pytest.mark.parametrize("mode", ["baseline", "candidate"])
def test_prctl_changes_only_candidate_self_and_get_proc_agree(mode):
    current, calls = 0, []

    def control(option, value=0):
        nonlocal current
        calls.append((option, value))
        if option == mod.PR_SET_THP_DISABLE:
            current = value
            return 0
        assert option == mod.PR_GET_THP_DISABLE
        return current

    result = mod.apply_thp_mode(mode, control=control, status_reader=lambda: {"THP_enabled": str(1 - current)})
    assert result["get_before"] == 0 and result["get_after"] == int(mode == "candidate")
    assert calls == [(mod.PR_GET_THP_DISABLE, 0)] + ([(mod.PR_SET_THP_DISABLE, 1)] if mode == "candidate" else []) + [(mod.PR_GET_THP_DISABLE, 0)]


def test_already_disabled_or_unconfirmed_thp_fails_closed():
    with pytest.raises(RuntimeError, match="初始THP"):
        mod.apply_thp_mode("baseline", control=lambda *_: 1, status_reader=lambda: {"THP_enabled": "0"})
    with pytest.raises(RuntimeError, match="未证实"):
        mod.apply_thp_mode("candidate", control=lambda *_: 0, status_reader=lambda: {"THP_enabled": "1"})


def test_full_output_schema_and_values_are_strict(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    item = {"img": np.ones((3, 2, 2), np.float32), "personid": 0, "right": np.float32(1)}
    mod.save_items([item], a)
    mod.save_items([item], b)
    mod.compare_saved(a, b)
    mod.save_items([{**item, "personid": np.int64(0)}], b)
    with pytest.raises(ValueError, match="类型"):
        mod.compare_saved(a, b)
    mod.save_items([{**item, "img": item["img"] + .001}], b)
    with pytest.raises(ValueError, match="严格数组"):
        mod.compare_saved(a, b)


def fake_suite(tmp_path, monkeypatch, *, mismatch=False, timeout=False):
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    processes, signals = [], []

    class Process:
        def __init__(self, argv, **kwargs):
            self.pid, self.code = 1000 + len(processes), None
            self.argv = argv
            self.timed_out = False
            self.identity = {"pid": self.pid, "start_ticks": self.pid + 100,
                             "command": " ".join(argv)}
            processes.append(self)
            output = Path(argv[argv.index("--output") + 1])
            output.mkdir()
            mode = argv[argv.index("--mode") + 1]
            image = np.zeros((3, 2, 2), np.float32) + int(mismatch and mode == "candidate")
            mod.save_items([{"img": image, "right": np.float32(1)}], output)
            phase = {"wall_seconds": 1 if mode == "baseline" else .5, "user_seconds": .1,
                     "system_seconds": .2, "minor_faults": 2, "major_faults": 0}
            mod.write_json(output / "state.json", {"status": "complete", "mode": mode,
                "phases": {"official_crop4": phase}, "input_digest": "same", "source_audit": {"sha": "same"}})

        def poll(self):
            return self.code

        def wait(self, timeout=None):
            if self.code is not None:
                return self.code
            if fake_timeout and not self.timed_out:
                self.timed_out = True
                raise subprocess.TimeoutExpired(self.argv, timeout)
            self.code = 0
            return 0

    fake_timeout = timeout
    monkeypatch.setattr(mod.subprocess, "Popen", Process)
    monkeypatch.setattr(mod, "process_identity", lambda pid: next(p.identity for p in processes if p.pid == pid))

    def kill(pid, signal):
        signals.append((pid, signal))
        next(p for p in processes if p.pid == pid).code = -signal

    monkeypatch.setattr(mod.os, "kill", kill)
    args = SimpleNamespace(config="config.json", request="private-request.json", hands="hands.npz",
                           output=str(tmp_path / "run"), frames=8, budget_seconds=120)
    return args, processes, signals


def test_abba_uses_four_fresh_processes_no_global_or_affinity_changes(tmp_path, monkeypatch):
    args, processes, signals = fake_suite(tmp_path, monkeypatch)
    report = mod.run(args)
    assert report["status"] == "complete" and report["arrays_equal"]
    assert [p.argv[p.argv.index("--mode") + 1] for p in processes] == list(mod.MODES)
    assert len({p.pid for p in processes}) == 4 and signals == []
    assert report["crop_speedup"] == 2 and report["global_thp_modified"] is False
    assert report["gpu_model_calls"] == 0 and report["owned_process_stopped"]
    with pytest.raises(FileExistsError):
        mod.run(args)
    assert len(processes) == 4


def test_array_difference_stops_all_later_branches(tmp_path, monkeypatch):
    args, processes, _ = fake_suite(tmp_path, monkeypatch, mismatch=True)
    report = mod.run(args)
    assert report["status"] == "failed" and not report["arrays_equal"]
    assert len(processes) == 2


def test_deadline_only_cleans_current_owned_child_and_stops_later_branches(tmp_path, monkeypatch):
    args, processes, signals = fake_suite(tmp_path, monkeypatch, timeout=True)
    report = mod.run(args)
    assert report["status"] == "incomplete" and not report["arrays_equal"]
    assert len(processes) == 1 and signals == [(processes[0].pid, mod.signal.SIGTERM)]
    assert report["owned_process_stopped"]


def test_pid_reuse_is_never_signalled(monkeypatch):
    process = SimpleNamespace(pid=123, poll=lambda: None)
    owner = {"pid": 123, "start_ticks": 4, "command": "our-child"}
    monkeypatch.setattr(mod, "process_identity", lambda _: {**owner, "start_ticks": 5})
    monkeypatch.setattr(mod.os, "kill", lambda *_: pytest.fail("不能杀复用PID"))
    assert mod.stop_owned(process, owner) is False


def test_rusage_uses_deltas_not_lifetime_totals():
    before = {"user_seconds": 10, "system_seconds": 20, "minor_faults": 100, "major_faults": 2, "maxrss_kib": 20}
    after = {"user_seconds": 13, "system_seconds": 22, "minor_faults": 105, "major_faults": 3, "maxrss_kib": 21}
    assert mod.usage_delta(before, after) == {"user_seconds": 3, "system_seconds": 2, "minor_faults": 5, "major_faults": 1}


@pytest.mark.parametrize("gpu,frames,budget", [("0", 8, 120), ("", 9, 120), ("", 8, 121)])
def test_gpu_visibility_and_large_budget_rejected_before_child_launch(tmp_path, monkeypatch, gpu, frames, budget):
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *_a, **_k: pytest.fail("不应启动子进程"))
    args = SimpleNamespace(output=str(tmp_path / "run"), frames=frames, budget_seconds=budget)
    with pytest.raises(ValueError):
        mod.run(args)
    assert not (tmp_path / "run").exists()
