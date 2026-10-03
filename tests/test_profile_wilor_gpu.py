import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "profile_wilor_gpu.py"
spec = importlib.util.spec_from_file_location("profile_wilor_gpu", SCRIPT)
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def request():
    return {"video_path": "/test/local-video.mp4", "timestamps_s": (np.arange(600) / 59.94).tolist(),
            "frame_start": 0, "frame_end": 600,
            "calibration": {"camera": {"width": 96, "height": 96, "fx": 200, "fy": 200,
                                        "cx": 48, "cy": 48}}}


def fake_runtime(events):
    class Trace:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def export_chrome_trace(self, path):
            Path(path).write_text('{"traceEvents":[]}')

        def key_averages(self, **kwargs):
            assert kwargs == {"group_by_input_shape": True}
            return self

        def table(self, **kwargs):
            events.append(("table", kwargs))
            return "CPU test of output shape only"

    def start(**kwargs):
        events.append(("profile", kwargs))
        return Trace()

    def scope(name):
        events.append(("scope", name))
        return nullcontext()

    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                             synchronize=lambda: events.append(("sync",)),
                             reset_peak_memory_stats=lambda: None,
                             max_memory_allocated=lambda: 100, max_memory_reserved=lambda: 200),
        profiler=SimpleNamespace(profile=start, record_function=scope,
                                 ProfilerActivity=SimpleNamespace(CPU="CPU", CUDA="CUDA")),
    )


class Backend:
    def __init__(self, fail=False):
        self.config = {}
        self.model = SimpleNamespace(forward=lambda: None)
        self.detector = lambda: None
        self.model_load_count = 0
        self.closed = False
        self.fail = fail

    def _load(self):
        self.model_load_count += 1

    def _legacy_gpu_call(self, call):
        call()

    def run_with_metrics(self, req):
        self.model.forward()
        self.detector()
        if self.fail:
            raise RuntimeError("test request failed")
        data = {name: np.zeros(1) for name in profile._workers.REQUIRED_ARRAYS}
        data.update(timestamps_s=np.asarray(req["timestamps_s"]), valid=np.ones((600, 2), dtype=bool),
                    inferred=np.zeros((600, 2), dtype=bool), joints_camera=np.zeros((600, 2, 21, 3)),
                    wrist_rotations_camera=np.zeros((600, 2, 3, 3)))
        destination = Path(req["output_dir"]) / "hands.npz"
        np.savez(destination, **data)
        return {"hands": str(destination)}, {"frames": 600}

    def close(self):
        self.closed = True


def test_profiler_records_cpu_cuda_memory_and_never_reports_speedup(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    events, backend = [], Backend()
    forward, detector = backend.model.forward, backend.detector
    result = profile.run_profile(request(), {}, tmp_path / "profile", backend=backend,
                                 torch_module=fake_runtime(events))
    assert result["status"] == "complete"
    assert result["eligible_for_throughput_comparison"] is False
    assert "speedup" not in result and "fps" not in result
    assert result["model_loads_total"] == 1
    assert result["peak_cuda_allocated_bytes"] == 100
    assert result["peak_cuda_reserved_bytes"] == 200
    settings = next(row[1] for row in events if row[0] == "profile")
    assert settings == {"activities": ["CPU", "CUDA"], "record_shapes": True,
                        "profile_memory": True, "with_stack": False}
    scopes = [row[1] for row in events if row[0] == "scope"]
    assert scopes == ["WiLoR/request", "WiLoR/model_forward", "WiLoR/detector_call"]
    assert backend.closed and backend.model.forward is forward and backend.detector is detector
    assert (tmp_path / "profile" / "trace.json").is_file()
    assert (tmp_path / "profile" / "operators-memory.txt").is_file()


def test_profiler_failure_restores_wrappers_and_retains_failed_report(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    events, backend = [], Backend(fail=True)
    forward, detector = backend.model.forward, backend.detector
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="test request failed"):
        profile.run_profile(request(), {}, output, backend=backend, torch_module=fake_runtime(events))
    assert backend.closed and backend.model.forward is forward and backend.detector is detector
    saved = json.loads((output / "profile.json").read_text())
    assert saved["status"] == "failed" and saved["backend_closed"] is True
    assert saved["eligible_for_throughput_comparison"] is False


@pytest.mark.parametrize("config", [
    {"batch_size": 16}, {"detector_batch_size": 4}, {"cooperative_feed": True},
    {"crop_workers": 16}, {"crop_inplace_candidate": True}, {"device": "cpu"},
])
def test_profiler_rejects_unapproved_quality_or_execution_changes(config):
    with pytest.raises(ValueError):
        profile.validate_inputs(request(), config)


def test_profiler_requires_explicit_single_gpu_before_output_creation(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        profile.run_profile(request(), {}, output, torch_module=fake_runtime([]))
    assert not output.exists()
