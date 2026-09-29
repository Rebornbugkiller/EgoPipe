from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from test_wilor_feed import backend, request

from ego_pipeline.backends import wilor

spec = importlib.util.spec_from_file_location("benchmark_crop_workers", Path(__file__).parents[1] /
                                            "scripts" / "benchmark_crop_workers.py")
crop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crop)


class FakeBackend:
    def __init__(self, clock, *, duration=2, change=None, metric_change=None, missing=None):
        self.config = {**crop.FIXED_CONFIG, "crop_workers": 4}
        self.clock, self.duration = clock, duration
        self.change, self.metric_change, self.missing = change, metric_change, missing
        self.requests, self.workers = [], []
        self.closed = False

    def run_with_metrics(self, req):
        assert "feed_mode" not in req
        self.requests.append(req)
        workers = self.config["crop_workers"]
        self.workers.append(workers)
        index = len(self.requests) - 1
        self.clock[0] += self.duration
        data = {key: np.arange(2, dtype=float) for key in crop.REQUIRED_ARRAYS}
        data.update(timestamps_s=np.asarray(req["timestamps_s"]),
                    valid=np.ones((600, 2), dtype=bool), inferred=np.zeros((600, 2), dtype=bool),
                    joints_camera=np.zeros((600, 2, 21, 3)),
                    wrist_rotations_camera=np.zeros((600, 2, 3, 3)))
        # 比较器也必须包含required名单之外的已有输出，含相同位置NaN和文本元信息。
        data["optional_saved_array"] = np.array([1.0, np.nan])
        data["metric_status"] = np.array("metric_estimated")
        if self.change and index == 1:
            data[self.change].flat[0] = not data[self.change].flat[0] if data[self.change].dtype.kind == "b" else 999
        if self.missing:
            data.pop(self.missing)
        path = Path(req["output_dir"]) / "hands.npz"
        np.savez(path, **data)
        metrics = {"crop_workers": workers, "prefetch_frames": 2, "double_buffer": True,
                   "detector_batch_size": 1, "decoder_threads": 4, "crop_capacity": 64,
                   "frames": 600, "feed_mode": "baseline", "model_load_count": 1,
                   "models_loaded_this_request": int(index == 0), "load_wall_s": 0.5 if index == 0 else 0}
        if self.metric_change and index == 1:
            metrics.update(self.metric_change)
        return {"hands": str(path)}, metrics

    def close(self):
        self.closed = True


def test_abba_changes_only_crop_threads_and_uses_independent_outputs(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock)
    source = request(tmp_path, count=601)
    result = crop.run_micro([source], fake.config, tmp_path / "micro", 500,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "complete" and result["arrays_equal"]
    assert fake.workers == [4, 8, 8, 4]
    assert len({row["output_dir"] for row in fake.requests}) == 4
    assert all(row["frame_end"] == 600 and len(row["timestamps_s"]) == 600 for row in fake.requests)
    assert all(row["calibration"] == source["calibration"] for row in fake.requests)
    assert len(source["timestamps_s"]) == 601  # 原请求不会被截短修改。
    assert fake.config == {**crop.FIXED_CONFIG, "crop_workers": 4}
    assert not fake.closed  # 调用方拥有注入的模型生命周期。
    assert result["model_loads_total"] == 1 and result["result_cache_hits"] == 0
    assert [row["metrics"]["models_loaded_this_request"] for row in result["trials"]] == [1, 0, 0, 0]
    assert result["baseline_median_seconds"] == 1.75
    assert result["candidate_median_seconds"] == 2
    assert result["speedup"] == 0.875
    assert result["deadline_seconds_from_start"] == 180
    assert result["decoder_flush_on_close"] is False  # 旧冻结版本没有此metrics，仍兼容。
    assert "video_path" not in (tmp_path / "micro" / "SUMMARY.md").read_text()
    assert json.loads((tmp_path / "micro" / "comparison.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("field", ["valid", "joints_camera", "extra/raw_joints_canonical",
                                    "optional_saved_array"])
def test_any_saved_array_difference_stops_before_third_request(tmp_path, field):
    clock = [100.0]
    fake = FakeBackend(clock, change=field)
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "quality_failed" and not result["arrays_equal"]
    assert fake.workers == [4, 8]
    assert field in result["comparisons"][1]["differences"]
    assert result["speedup"] is None
    assert fake.config["crop_workers"] == 4
    assert not (tmp_path / "micro" / "2-crop8").exists()


@pytest.mark.parametrize("metrics", [
    {"crop_workers": 4}, {"model_load_count": 2}, {"models_loaded_this_request": 1},
    {"prefetch_frames": 1}, {"feed_mode": "candidate"}, {"cooperative_feed": True},
    {"decoder_threads": 0}, {"crop_capacity": 32}, {"load_wall_s": float("nan")},
    {"decoder_flush_on_close": True},
])
def test_metrics_must_prove_actual_settings_and_one_model_load(tmp_path, metrics):
    clock = [100.0]
    fake = FakeBackend(clock, metric_change=metrics)
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "failed" and result["error_type"] == "ValueError"
    assert fake.workers == [4, 8]
    assert result["speedup"] is None and fake.config["crop_workers"] == 4


@pytest.mark.parametrize("bad_trial", [0, 1, 2, 3])
@pytest.mark.parametrize("actual", [None, False, 1])
def test_enabled_decoder_flush_requires_explicit_true_every_trial(tmp_path, bad_trial, actual):
    clock = [100.0]
    fake = FakeBackend(clock)
    fake.config["decoder_flush_on_close"] = True
    original = fake.run_with_metrics
    def run(req):
        artifacts, metrics = original(req)
        if len(fake.requests) - 1 != bad_trial:
            metrics["decoder_flush_on_close"] = True
        elif actual is not None:
            metrics["decoder_flush_on_close"] = actual
        return artifacts, metrics
    fake.run_with_metrics = run
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "failed" and result["error_type"] == "ValueError"
    assert "decoder_flush_on_close=True" in result["error"]
    assert len(fake.requests) == bad_trial + 1
    assert result["decoder_flush_on_close"] is True
    assert result["speedup"] is None


def test_enabled_decoder_flush_is_identical_for_all_four_trials_and_reported(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock)
    fake.config["decoder_flush_on_close"] = True
    original = fake.run_with_metrics
    def run(req):
        assert fake.config["decoder_flush_on_close"] is True
        artifacts, metrics = original(req)
        return artifacts, {**metrics, "decoder_flush_on_close": True}
    fake.run_with_metrics = run
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "complete" and result["arrays_equal"]
    assert result["decoder_flush_on_close"] is True
    assert all(row["metrics"]["decoder_flush_on_close"] is True for row in result["trials"])
    assert "四轮共同decoder_flush_on_close=True" in (tmp_path / "micro" / "SUMMARY.md").read_text()


def test_explicit_false_decoder_flush_keeps_legacy_metrics_compatible(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock)
    fake.config["decoder_flush_on_close"] = False
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "complete" and result["decoder_flush_on_close"] is False


def test_decoder_flush_rejects_ambiguous_configuration(tmp_path):
    with pytest.raises(ValueError, match="必须为布尔"):
        crop.validate_config({"decoder_flush_on_close": 1})
    clock = [100.0]
    fake = FakeBackend(clock)
    with pytest.raises(ValueError, match="冻结decoder_flush"):
        crop.run_micro(request(tmp_path, count=600), {"decoder_flush_on_close": True},
                        tmp_path / "micro", 280, backend=fake, clock=lambda: clock[0])
    assert not fake.requests


def test_deadline_prevents_next_trial_without_retry(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock, duration=91)
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 900,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "deadline_reached" and not result["arrays_equal"]
    assert result["deadline_seconds_from_start"] == 180
    assert fake.workers == [4, 8]
    assert not (tmp_path / "micro" / "2-crop8").exists()


@pytest.mark.parametrize("field,value", [("feed_mode", None), ("feed_mode", "baseline"),
                                        ("synthetic", True), ("imported", True)])
def test_rejects_request_overrides_and_non_real_inputs(tmp_path, field, value):
    req = {**request(tmp_path, count=600), field: value}
    with pytest.raises(ValueError):
        crop.run_micro(req, {}, tmp_path / "micro", 280, clock=lambda: 100)
    assert not (tmp_path / "micro").exists()


@pytest.mark.parametrize("key,value", [("cooperative_feed", True), ("decoder_threads", 0),
                                      ("prefetch_frames", 1), ("double_buffer", False),
                                      ("detector_batch_size", 4), ("batch_size", 16),
                                      ("crop_workers", 8), ("decoder_threads", True)])
def test_rejects_quality_or_other_execution_changes(tmp_path, key, value):
    with pytest.raises(ValueError):
        crop.run_micro(request(tmp_path, count=600), {key: value}, tmp_path / "micro", 280,
                        clock=lambda: 100)


def test_rejects_missing_intrinsics_and_existing_output(tmp_path):
    req = request(tmp_path, count=600)
    req.pop("calibration")
    with pytest.raises(ValueError, match="固定内参"):
        crop.run_micro(req, {}, tmp_path / "micro", 280, clock=lambda: 100)
    (tmp_path / "micro").mkdir()
    with pytest.raises(FileExistsError):
        crop.run_micro(request(tmp_path, count=600), {}, tmp_path / "micro", 280,
                        clock=lambda: 100)


def test_missing_geometry_array_is_not_accepted_as_raw_only_equality(tmp_path):
    clock = [100.0]
    fake = FakeBackend(clock, missing="joints_camera")
    result = crop.run_micro(request(tmp_path, count=600), fake.config, tmp_path / "micro", 280,
                            backend=fake, clock=lambda: clock[0])
    assert result["status"] == "failed" and fake.workers == [4]
    assert "缺少" in result["error"]


def test_owned_backend_closes_after_failure_and_writes_running_state_first(tmp_path, monkeypatch):
    clock = [100.0]
    fake = FakeBackend(clock)
    def broken(req):
        state = json.loads((tmp_path / "micro" / "comparison.json").read_text())
        assert state["status"] == "running" and state["active_trial"]["crop_workers"] == 4
        raise RuntimeError("fake request failed")
    fake.run_with_metrics = broken
    monkeypatch.setattr(wilor, "WiLoRBackend", lambda config: fake)
    result = crop.run_micro(request(tmp_path, count=600), {}, tmp_path / "micro", 280,
                            clock=lambda: clock[0])
    assert result["status"] == "failed" and result["backend_closed"] and fake.closed
    assert not (tmp_path / "micro" / "1-crop8").exists()


def test_real_backend_cpu_mock_keeps_model_and_recreates_crop_pools(tmp_path, monkeypatch):
    instance, calls = backend(monkeypatch, feed=False, config_overrides=crop.FIXED_CONFIG)
    original_frames = wilor.iter_video_frames
    def frames(req, *, decoder_threads=0):
        assert decoder_threads == 4
        return original_frames(req)
    monkeypatch.setattr(wilor, "iter_video_frames", frames)
    original_pool, workers = wilor.ThreadPoolExecutor, []
    def pool(*args, **kwargs):
        workers.append(kwargs["max_workers"])
        return original_pool(*args, **kwargs)
    monkeypatch.setattr(wilor, "ThreadPoolExecutor", pool)
    try:
        result = crop.run_micro(request(tmp_path, count=600), instance.config, tmp_path / "micro",
                                crop.time.monotonic() + 180, backend=instance)
        assert result["status"] == "complete", result
        assert result["arrays_equal"] and calls["loads"] == 1
        assert workers == [4, 8, 8, 4]
        assert all(row["metrics"]["peak_pending_crops"] <= 64 for row in result["trials"])
        assert instance._feed is None
    finally:
        instance.close()
