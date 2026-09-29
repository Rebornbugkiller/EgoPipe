from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from test_wilor_feed import arrays, backend, equal, request

spec = importlib.util.spec_from_file_location("benchmark_feed_micro", Path(__file__).parents[1] /
                                            "scripts" / "benchmark_feed_micro.py")
micro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(micro)


class FakeBackend:
    def __init__(self, clock, duration=1, changed=False):
        self.config = {"timeout_s": 7200}
        self.clock, self.duration, self.changed = clock, duration, changed
        self.modes, self.requests = [], []

    def run_with_metrics(self, req):
        self.requests.append(req)
        self.modes.append(req["feed_mode"])
        self.clock[0] += self.duration
        data = {key: np.arange(2, dtype=float) for key in micro.REQUIRED_ARRAYS}
        data["timestamps_s"] = np.asarray(req["timestamps_s"])
        data["valid"] = np.ones((600, 2), dtype=bool)
        if self.changed and len(self.modes) == 2:
            data["extra/raw_joints_canonical"][0] = 999
        path = Path(req["output_dir"]) / "hands.npz"
        np.savez(path, **data)
        return {"hands": str(path)}, {"model_load_count": 1, "load_wall_s": 0,
                                       "feed_mode": req["feed_mode"]}


def test_micro_abba_independent_outputs_same_request_no_reload(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock)
    req = request(tmp_path, count=601)
    result = micro.run_micro(req, {}, tmp_path / "micro", 500, backend=fake, clock=lambda: clock[0])
    assert result["status"] == "complete" and result["arrays_equal"]
    assert fake.modes == ["baseline", "candidate", "candidate", "baseline"]
    assert len({req["output_dir"] for req in fake.requests}) == 4
    assert all(req["frame_end"] == 600 and len(req["timestamps_s"]) == 600 for req in fake.requests)
    assert fake.config["timeout_s"] == 7200
    assert result["median_seconds"] == result["baseline_median_seconds"] == 1
    assert result["deadline_seconds_from_start"] == 180
    assert result["result_cache_hits"] == 0
    assert "output_dir" not in (tmp_path / "micro" / "SUMMARY.md").read_text()


def test_micro_quality_difference_stops_without_next_trial(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock, changed=True)
    result = micro.run_micro(request(tmp_path, count=600), {}, tmp_path / "micro", 280,
                             backend=fake, clock=lambda: clock[0])
    assert result["status"] == "quality_failed"
    assert len(fake.modes) == 2 and not result["arrays_equal"]
    assert result["median_seconds"] is None


def test_micro_deadline_never_opens_next_trial(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock, duration=100)
    result = micro.run_micro(request(tmp_path, count=600), {}, tmp_path / "micro", 280,
                             backend=fake, clock=lambda: clock[0])
    assert result["status"] == "deadline_reached"
    assert len(fake.modes) == 2
    assert not (tmp_path / "micro" / "2-candidate").exists()


def test_micro_rejects_missing_fixed_intrinsics_or_wrong_quality(tmp_path):
    req = request(tmp_path, count=600)
    del req["calibration"]
    with pytest.raises(ValueError, match="固定内参"):
        micro.run_micro(req, {}, tmp_path / "micro", 200, clock=lambda: 100)
    with pytest.raises(ValueError, match="batch32"):
        micro.run_micro(request(tmp_path, count=600), {"batch_size": 4}, tmp_path / "micro", 200,
                        clock=lambda: 100)


def test_feed_mode_switch_uses_same_backend_without_config_mutation(tmp_path, monkeypatch):
    candidate, calls = backend(monkeypatch)
    before = candidate.config.copy()
    try:
        outputs = []
        for i, mode in enumerate(micro.TRIAL_MODES):
            result, metrics = candidate.run_with_metrics({**request(tmp_path / str(i)), "feed_mode": mode})
            assert metrics["feed_mode"] == mode
            outputs.append(arrays(result))
        for item in outputs[1:]:
            equal(outputs[0], item)
        assert candidate.config == before
        assert calls["loads"] == 1
    finally:
        candidate.close()


def test_micro_consumes_real_hand_track_schema(tmp_path, monkeypatch):
    candidate, calls = backend(monkeypatch)
    candidate.config["batch_size"] = 32
    try:
        result = micro.run_micro(request(tmp_path, count=600), candidate.config, tmp_path / "micro",
                                 micro.time.monotonic() + 180, backend=candidate)
        assert result["status"] == "complete" and result["arrays_equal"]
        assert calls["loads"] == 1
        assert len(result["trials"]) == 4
    finally:
        candidate.close()
