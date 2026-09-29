from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("_diagnose_test_helpers", Path(__file__).with_name("test_benchmark_node_local.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
setup = _helpers.setup

import diagnose_node_local as diagnose  # noqa: E402
import supervise_node_diagnose as supervise  # noqa: E402


class Backend(_helpers.FakeBackend):
    def run_with_metrics(self, request):
        self.requests.append(request)
        self.clock[0] += self.duration
        frames = request["frame_end"] - request["frame_start"]
        data = {key: np.ones((frames, 2)) for key in diagnose._base.REQUIRED_ARRAYS}
        data["timestamps_s"] = np.asarray(request["timestamps_s"])
        data["valid"] = np.ones((frames, 2), dtype=bool)
        data["extra"] = np.asarray([2 if self.changed and len(self.requests) == 2 else 1])
        artifact = Path(request["output_dir"]) / "hands.npz"
        np.savez(artifact, **data)
        return {"hands": str(artifact)}, {"model_loads_total": 1, "service_starts": 1,
            "service_id": self.service_id, "service_identity": self.identity}


def run(setup, tmp_path, *, frames=60, repeat=0, backend_class=Backend, **kwargs):
    clock = [100.]
    instances = []
    def factory(config):
        value = backend_class(config, clock, **kwargs)
        instances.append(value)
        return value
    report = diagnose.run_diagnosis(setup[0], setup[1], tmp_path, frames=frames, repeat=repeat,
        started_at=1000, deadline_unix_s=1600, clock=lambda: clock[0], wall_clock=lambda: 900 + clock[0],
        path_validator=_helpers._paths, backend_factory=factory)
    return report, instances[0]


def test_sixty_frames_preserve_original_timestamps_and_do_not_mutate_input(setup, tmp_path):
    original = json.dumps(setup[0], sort_keys=True)
    report, backend = run(setup, tmp_path)
    assert report["status"] == "complete" and report["arrays_equal"]
    assert report["model_loads_total"] == 1 and len(backend.requests) == 1 and backend.closed
    request = backend.requests[0]
    assert request["frame_start"] == 10 and request["frame_end"] == 70
    assert request["timestamps_s"] == setup[0]["timestamps_s"][:60]
    assert request["calibration"] == setup[0]["calibration"]
    assert json.dumps(setup[0], sort_keys=True) == original


def test_six_hundred_four_independent_outputs_load_once(setup, tmp_path):
    report, backend = run(setup, tmp_path, frames=600, repeat=3)
    assert report["status"] == "complete" and report["hot_median_seconds"] == 1
    assert len(backend.requests) == 4 and backend.preloads == 1
    assert len({row["output_dir"] for row in backend.requests}) == 4
    assert all(row["frame_end"] == 610 for row in backend.requests)
    assert report["result_cache_hits"] == 0


def test_single_output_mismatch_stops_remaining_trials(setup, tmp_path):
    report, backend = run(setup, tmp_path, repeat=3, changed=True)
    assert report["status"] == "quality_failed" and len(backend.requests) == 2
    assert not report["arrays_equal"] and backend.closed


def test_request_over_ninety_seconds_stops_before_retry(setup, tmp_path):
    report, backend = run(setup, tmp_path, repeat=3, duration=91)
    assert report["status"] == "deadline_reached" and len(backend.requests) == 1 and backend.closed
    assert not report["trials"]


def test_preload_over_sixty_seconds_stops_before_inference(setup, tmp_path):
    class SlowPreload(Backend):
        def preload(self):
            value = super().preload()
            self.clock[0] += 59
            return value
    report, backend = run(setup, tmp_path, backend_class=SlowPreload)
    assert report["status"] == "deadline_reached" and not backend.requests and backend.closed


def test_timeout_keeps_current_blocked_stage_snapshot(setup, tmp_path):
    class TimeoutBackend(Backend):
        def run_with_metrics(self, request):
            (Path(request["output_dir"]) / "wilor-progress.json").write_text(json.dumps({
                "channels": {"main": {"stage": "reconstruction", "elapsed_s": 78}}, "status": "running"}))
            raise TimeoutError("stalled")
    report, backend = run(setup, tmp_path, backend_class=TimeoutBackend)
    assert report["status"] == "deadline_reached" and backend.closed
    assert report["failure_progress"]["channels"]["main"]["stage"] == "reconstruction"


def test_request_feed_mode_rejected_before_backend(setup, tmp_path):
    setup[0]["feed_mode"] = "baseline"
    with pytest.raises(ValueError, match="feed_mode"):
        run(setup, tmp_path)
    assert not (tmp_path / "benchmark").exists()


def test_same_directory_cannot_be_reused(setup, tmp_path):
    run(setup, tmp_path)
    with pytest.raises(FileExistsError):
        run(setup, tmp_path)


@pytest.mark.parametrize("frames,repeat", [(59, 0), (600, 4), (True, 0), (60, True)])
def test_invalid_frames_or_repetitions_rejected(setup, tmp_path, frames, repeat):
    with pytest.raises(ValueError):
        run(setup, tmp_path, frames=frames, repeat=repeat)


def test_supervision_reuses_guard_and_passes_real_repeat(monkeypatch):
    before = supervise.base.worker_command
    args = SimpleNamespace(frames=60, repeat=0, config="a", request="b", run_root="c", started_at=1, deadline_unix_s=500)
    observed = {}
    def fake_supervise(value):
        observed["args"] = value
        observed["command"] = supervise.base.worker_command(value)
        return 7
    monkeypatch.setattr(supervise.base, "supervise", fake_supervise)
    assert supervise.supervise(args) == 7
    assert args.repeat == 0 and observed["args"].repeat == 3
    assert observed["command"][observed["command"].index("--repeat") + 1] == "0"
    assert observed["command"][observed["command"].index("--frames") + 1] == "60"
    assert supervise.base.worker_command is before


def test_supervision_restores_worker_on_error(monkeypatch):
    before = supervise.base.worker_command
    def failure(args):
        raise RuntimeError("failed")
    monkeypatch.setattr(supervise.base, "supervise", failure)
    with pytest.raises(RuntimeError):
        supervise.supervise(SimpleNamespace(frames=600, repeat=3))
    assert supervise.base.worker_command is before


@pytest.mark.parametrize("value", ["", " ", "0,0", "0,", "-1", "0-3", ",", ",".join(map(str, range(65)))])
def test_invalid_cpu_affinity_never_calls_setter(monkeypatch, value):
    calls = []
    monkeypatch.setattr(supervise.os, "sched_getaffinity", lambda _: set(range(192)), raising=False)
    monkeypatch.setattr(supervise.os, "sched_setaffinity", lambda *args: calls.append(args), raising=False)
    with pytest.raises(ValueError):
        supervise.apply_cpu_affinity(value)
    assert not calls


def test_cpu_affinity_rejects_unallowed_core_before_start(monkeypatch):
    called = []
    monkeypatch.setattr(supervise.os, "sched_getaffinity", lambda _: {1, 2, 3}, raising=False)
    monkeypatch.setattr(supervise.os, "sched_setaffinity", lambda *args: called.append(args), raising=False)
    with pytest.raises(ValueError, match="未获允许"):
        supervise.apply_cpu_affinity("1,4")
    assert not called


def test_optional_affinity_default_does_not_change_os(monkeypatch):
    def unexpected(*args):
        raise AssertionError("默认不应设置 CPU affinity")
    monkeypatch.setattr(supervise.os, "sched_setaffinity", unexpected, raising=False)
    assert supervise.apply_cpu_affinity(None) is None


def test_affinity_applied_before_worker_and_recorded_in_running_state(monkeypatch, tmp_path):
    allowed = [set(range(192))]
    monkeypatch.setattr(supervise.os, "sched_getaffinity", lambda _: allowed[0], raising=False)
    monkeypatch.setattr(supervise.os, "sched_setaffinity", lambda _, values: allowed.__setitem__(0, set(values)), raising=False)
    before_atomic = supervise.base.atomic_json
    selected = list(range(48, 96)) + list(range(144, 160))
    args = SimpleNamespace(frames=60, repeat=0, cpu_affinity=",".join(map(str, selected)), run_root=tmp_path)
    def fake_supervise(args):
        assert allowed[0] == set(selected)
        # 与旧 supervisor 的默认逻辑相同，已限制为64核的 allowed 不会再被扩张。
        supervise.os.sched_setaffinity(0, sorted(supervise.os.sched_getaffinity(0))[:64])
        supervise.base.atomic_json(tmp_path / "state.json", {"status": "running"})
        return 0
    monkeypatch.setattr(supervise.base, "supervise", fake_supervise)
    assert supervise.supervise(args) == 0
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["requested_affinity"] == state["actual_affinity"] == selected
    assert supervise.base.atomic_json is before_atomic


def test_actual_affinity_mismatch_aborts_before_supervisor(monkeypatch):
    monkeypatch.setattr(supervise.os, "sched_getaffinity", lambda _: {0, 1, 2}, raising=False)
    monkeypatch.setattr(supervise.os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(supervise.base, "supervise", lambda _: pytest.fail("不应启动模型"))
    with pytest.raises(RuntimeError, match="实际 CPU affinity"):
        supervise.supervise(SimpleNamespace(frames=60, repeat=0, cpu_affinity="1"))
