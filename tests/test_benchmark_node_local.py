from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("benchmark_node_local", Path(__file__).parents[1] /
                                            "scripts" / "benchmark_node_local.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _paths(value, **_kwargs):
    return Path(value)


@pytest.fixture
def setup(tmp_path):
    model = {"cooperative_feed": False, "max_concurrent_requests": 1, "crop_workers": 4,
             "prefetch_frames": 2, "double_buffer": True, "batch_size": 32, "detector_batch_size": 1,
             **{key: str(tmp_path / key) for key in ("repo_path", "weights", "detector_weights", "model_config",
                                                    "mano_dir", "mano_mean_params")}}
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model))
    bridge = {"argv": [str(tmp_path / "venv/bin/python"), "-m", "ego_pipeline.backends.bridge",
                       "--backend", "wilor", "--config", str(model_path), "--serve-fd", "{control_fd}"],
              "max_concurrent_requests": 1, "cwd": str(tmp_path), "timeout_s": 100,
              "env": {**{key: str(tmp_path) for key in ("PYTHONPATH", "TMPDIR", "XDG_CACHE_HOME",
                                                       "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR")},
                      "CUDA_VISIBLE_DEVICES": "0"}}
    video = tmp_path / "input.mp4"
    video.write_bytes(b"not a real video: injectable CPU fixture")
    req = {"video_path": str(video), "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
           "frame_start": 10, "frame_end": 610, "timestamps_s": (np.arange(600) / 59.94).tolist(),
           "calibration": {"camera": {"width": 1920, "height": 1080, "fx": 800., "fy": 800.,
                                       "cx": 960., "cy": 540.}}}
    return req, bridge, model_path


class FakeBackend:
    def __init__(self, config, clock, *, changed=False, duration=1, bad_identity=False, load_count=1):
        self.config = config
        self.clock = clock
        self.changed, self.duration = changed, duration
        self.bad_identity, self.load_count = bad_identity, load_count
        self.service_id = "same-service"
        self.identity = {"pid": 100, "start_ticks": 77}
        self.starts = 1
        self.closed = False
        self.requests = []
        self.preloads = 0

    def preload(self):
        self.preloads += 1
        self.clock[0] += 2
        return {"model_ready": True, "model_loads_total": self.load_count,
                "model_load_seconds_total": 1}

    def run_with_metrics(self, request):
        self.requests.append(request)
        self.clock[0] += self.duration
        data = {key: np.ones((600, 2)) for key in bench.REQUIRED_ARRAYS}
        data["timestamps_s"] = np.asarray(request["timestamps_s"])
        data["valid"] = np.ones((600, 2), dtype=bool)
        data["extra/other"] = np.asarray([1., np.nan, 0.])
        if self.changed and len(self.requests) == 2:
            data["extra/other"][0] = 2
        artifact = Path(request["output_dir"]) / "hands.npz"
        np.savez(artifact, **data)
        return {"hands": str(artifact)}, {"model_loads_total": 1, "service_id": self.service_id,
                                          "service_identity": self.identity, "service_starts": 2 if self.bad_identity else 1}

    def close(self):
        self.closed = True


def _run(setup, tmp_path, **kwargs):
    req, config, _ = setup
    clock = [100.]
    instances = []
    def factory(config):
        instance = FakeBackend(config, clock, **kwargs)
        instances.append(instance)
        return instance
    report = bench.run_benchmark(req, config, tmp_path, started_at=1000, deadline_unix_s=1600,
                                 clock=lambda: clock[0], wall_clock=lambda: 1000 + clock[0] - 100,
                                 backend_factory=factory, path_validator=_paths)
    return report, instances[0]


def test_four_independent_requests_one_load_and_same_service(setup, tmp_path):
    report, backend = _run(setup, tmp_path)
    assert report["status"] == "complete" and report["arrays_equal"]
    assert report["model_loads_total"] == 1 and report["hot_median_seconds"] == 1
    assert report["preload_seconds"] == 2 and report["startup_and_first_seconds"] == 3
    assert len(backend.requests) == 4 and backend.preloads == 1 and backend.closed
    assert len({request["output_dir"] for request in backend.requests}) == 4
    assert all("feed_mode" not in request for request in backend.requests)
    assert all(request["frame_end"] == 610 for request in backend.requests)
    assert report["result_cache_hits"] == 0 and report["synthetic"] is True
    assert all(row["artifact_relative"] == f"trial-{row['index']}/hands.npz" for row in report["trials"])
    assert all(row["array_hashes"] == report["trials"][0]["array_hashes"] for row in report["trials"])
    summary = (tmp_path / "benchmark/SUMMARY.md").read_text()
    assert setup[0]["video_path"] not in summary
    assert "not a real video" not in summary


def test_output_difference_stops_without_retry(setup, tmp_path):
    report, backend = _run(setup, tmp_path, changed=True)
    assert report["status"] == "quality_failed" and not report["arrays_equal"]
    assert len(backend.requests) == 2 and backend.closed
    assert report["hot_median_seconds"] is None


def test_first_request_deadline_stops_before_hot_requests(setup, tmp_path):
    report, backend = _run(setup, tmp_path, duration=179)
    assert report["status"] == "deadline_reached"
    assert len(backend.requests) == 1 and backend.closed
    assert not (tmp_path / "benchmark/trial-1").exists()


def test_hot_phase_240_seconds_is_not_extended(setup, tmp_path):
    report, backend = _run(setup, tmp_path, duration=100)
    assert report["status"] == "deadline_reached"
    assert len(backend.requests) == 4 and backend.closed
    assert not report["arrays_equal"]


def test_repeated_run_cannot_reuse_successful_directory(setup, tmp_path):
    _run(setup, tmp_path)
    with pytest.raises(FileExistsError):
        _run(setup, tmp_path)


@pytest.mark.parametrize("key,value", [("cooperative_feed", True), ("max_concurrent_requests", 2),
                                       ("crop_workers", 2), ("prefetch_frames", 1), ("double_buffer", False),
                                       ("batch_size", 16), ("detector_batch_size", 4), ("crop_workers", True)])
def test_quality_and_supply_config_explicitly_locked(setup, key, value):
    _, config, path = setup
    model = json.loads(path.read_text())
    model[key] = value
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match=key):
        bench.validate_config(config, path_validator=_paths)


@pytest.mark.parametrize("change", ["bridge_concurrent", "wrong_backend", "wrong_module", "duplicate_config"])
def test_bridge_cannot_bypass_model_config(setup, change):
    _, config, path = setup
    if change == "bridge_concurrent":
        config["max_concurrent_requests"] = 2
    elif change == "wrong_backend":
        config["argv"][4] = "droid"
    elif change == "wrong_module":
        config["argv"][2] = "other.module"
    else:
        config["argv"] += ["--config", str(path)]
    with pytest.raises(ValueError):
        bench.validate_config(config, path_validator=_paths)


@pytest.mark.parametrize("value", ["candidate", "baseline", None])
def test_any_request_feed_override_rejected(setup, value):
    req = setup[0]
    req["feed_mode"] = value
    with pytest.raises(ValueError, match="feed_mode"):
        bench.validate_request(req, path_validator=_paths)


def test_wrong_input_hash_and_resolution_rejected(setup):
    req = setup[0]
    req["video_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="哈希"):
        bench.validate_request(req, path_validator=_paths)
    req["calibration"]["camera"]["width"] = 3840
    with pytest.raises(ValueError, match="1920x1080"):
        bench.validate_request(req, path_validator=_paths)


def test_failed_readiness_or_residency_is_not_pass(setup, tmp_path):
    report, backend = _run(setup, tmp_path, load_count=2)
    assert report["status"] == "failed" and not backend.requests and backend.closed
    assert "model_ready" in report["error"]


def test_changed_service_identity_stops(setup, tmp_path):
    report, backend = _run(setup, tmp_path, bad_identity=True)
    assert report["status"] == "failed" and len(backend.requests) == 1 and backend.closed


def test_array_hash_normalizes_nan_and_signed_zero(tmp_path):
    a = np.asarray([0., np.nan], dtype=np.float64)
    b = np.asarray([-0., np.nan], dtype=np.float64)
    b.view(np.uint64)[1] = 0x7ff8000000001234
    left, right = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(left, example=a)
    np.savez(right, example=b)
    assert bench.array_hashes(left) == bench.array_hashes(right)
    np.savez(right, example=b.astype(np.float32))
    assert bench.array_hashes(left) != bench.array_hashes(right)


def test_path_locality_does_not_resolve_venv_python_system_link():
    assert str(bench.validate_local_path("/mnt/data/venv/bin/python", resolve=False, must_exist=False)).startswith("/mnt/data/")
    with pytest.raises(ValueError, match="/mnt/data"):
        bench.validate_local_path("/srv/shared/code", must_exist=False)
    with pytest.raises(ValueError, match="/mnt/data"):
        bench.validate_local_path("/mnt/data/../../tmp/python", resolve=False, must_exist=False)


def test_request_fingerprint_ignores_input_and_output_paths(setup, tmp_path):
    first, _ = _run(setup, tmp_path)
    second_root = tmp_path / "another"
    second_root.mkdir()
    request, config, model = setup
    other = tmp_path / "other.mp4"
    other.write_bytes(Path(request["video_path"]).read_bytes())
    request["video_path"] = str(other)
    request["output_dir"] = "/old/private/output"
    second, _ = _run((request, config, model), second_root)
    assert first["request_fingerprint"] == second["request_fingerprint"]


def test_invalid_deadline_never_creates_benchmark(setup, tmp_path):
    with pytest.raises(ValueError, match="600"):
        bench.run_benchmark(setup[0], setup[1], tmp_path, started_at=1000, deadline_unix_s=1601,
                            path_validator=_paths)
    assert not (tmp_path / "benchmark").exists()


def test_preload_consumes_first_phase_budget_before_any_request(setup, tmp_path):
    req, config, _ = setup
    clock = [100.]
    fake = FakeBackend(config.copy(), clock)
    def slow_preload():
        clock[0] += 180
        return {"model_ready": True, "model_loads_total": 1}
    fake.preload = slow_preload
    report = bench.run_benchmark(req, config, tmp_path, started_at=1000, deadline_unix_s=1600,
                                 clock=lambda: clock[0], wall_clock=lambda: 1000 + clock[0] - 100,
                                 backend_factory=lambda _config: fake, path_validator=_paths)
    assert report["status"] == "deadline_reached"
    assert not fake.requests and fake.closed


def test_backend_error_keeps_report_and_closes_service(setup, tmp_path):
    req, config, _ = setup
    clock = [100.]
    fake = FakeBackend(config.copy(), clock)
    def failed_run(_request):
        raise EOFError("fake channel failure")
    fake.run_with_metrics = failed_run
    report = bench.run_benchmark(req, config, tmp_path, started_at=1000, deadline_unix_s=1600,
                                 clock=lambda: clock[0], wall_clock=lambda: 1000 + clock[0] - 100,
                                 backend_factory=lambda _config: fake, path_validator=_paths)
    assert report["status"] == "failed" and report["error_type"] == "EOFError"
    assert fake.closed and not report["arrays_equal"]
    saved = json.loads((tmp_path / "benchmark/comparison.json").read_text())
    assert saved["closed"] is True
