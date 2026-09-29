from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_resident_aba.py"
spec = importlib.util.spec_from_file_location("benchmark_resident_aba", MODULE_PATH)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def inputs(tmp_path, backend="geocalib"):
    paths = {}
    for label in ["A", "B"]:
        source = tmp_path / f"private-source-{label}.mp4"
        source.write_bytes(label.encode())
        request = {"video_path": str(source), "frame_start": 0, "frame_end": 3,
                   "timestamps_s": [0.0, 0.1, 0.2], "full_timestamps_s": [0.0, 0.1, 0.2],
                   "calibration": None}
        if backend == "droid":
            request["calibration"] = {"source": "provided", "camera": {
                "width": 100, "height": 80, "fx": 90, "fy": 90, "cx": 50, "cy": 40}}
        path = tmp_path / f"request-{label}.json"
        path.write_text(json.dumps(request))
        paths[label] = str(path)
    config = tmp_path / "config.json"
    config.write_text('{"weights":"unchanged-model"}')
    return Namespace(backend=backend, config=str(config), request_a=paths["A"], request_b=paths["B"],
                     model_python="never-started", output=str(tmp_path / "report"), timeout_s=60,
                     diagnostic_seed=None, peak_gb=24, prepare_only=True)


def test_prepare_only_reads_server_inputs_without_querying_or_starting_gpu(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    def forbidden(*args, **kwargs):
        raise AssertionError("GPU API must not be called in preparation mode")

    monkeypatch.setattr(resident, "gpu_memory_snapshot", forbidden)
    monkeypatch.setattr(resident, "ResidentCommandBackend", forbidden)
    args = inputs(tmp_path)
    report = benchmark.benchmark(args)
    assert report["status"] == "prepared"
    summary = (Path(args.output) / "SUMMARY.md").read_text()
    assert "private-source" not in summary
    assert args.request_a not in summary
    assert args.request_b not in summary
    assert not report["runs"]


def test_geocalib_requires_actual_estimation_and_droid_complete_source(tmp_path):
    args = inputs(tmp_path)
    requests = {key: benchmark.read_json(path) for key, path in [("A", args.request_a), ("B", args.request_b)]}
    requests["A"]["calibration"] = {"camera": {}}
    with pytest.raises(ValueError, match="跳过模型"):
        benchmark.validate_requests("geocalib", requests)
    droid_dir = tmp_path / "droid"
    droid_dir.mkdir()
    args = inputs(droid_dir, backend="droid")
    requests = {key: benchmark.read_json(path) for key, path in [("A", args.request_a), ("B", args.request_b)]}
    requests["B"]["full_timestamps_s"].append(0.3)
    with pytest.raises(Exception, match="完整"):
        benchmark.validate_requests("droid", requests)


def test_calibration_and_camera_comparators_separate_pts_validity_and_geometry(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, timestamps_s=[0.0, 0.1], valid=[True, False], positions=[[1.0, 2, 3], [np.nan]*3])
    np.savez(b, timestamps_s=[0.0, 0.1], valid=[True, True], positions=[[1.5, 2, 3], [2.0]*3])
    result = benchmark.compare_arrays(str(a), str(b))
    assert result["pts_exactly_equal"] and not result["valid_exactly_equal"]
    assert not result["all_arrays_exactly_equal"]
    assert result["differences"]["positions"]["max_abs_difference"] == 0.5
    c, d = tmp_path / "a.json", tmp_path / "b.json"
    c.write_text('{"camera":{"fx":100,"fy":100}}')
    d.write_text('{"camera":{"fx":107,"fy":100}}')
    result = benchmark.compare_calibration(str(c), str(d))
    assert result["focal_max_relative_difference"] == 0.07
    assert not result["camera_exactly_equal"]


def test_aba_harness_reuses_one_service_and_compares_against_isolated_cold_repeats(tmp_path, monkeypatch):
    from ego_pipeline.backends import command, resident

    class Model:
        resident = False
        live = 0

        def __init__(self, config):
            self.config = config
            self.calls = 0
            self.last_metrics = {}

        def run(self, request):
            self.calls += 1
            output = Path(request["output_dir"])
            output.mkdir()
            path = output / "calibration.json"
            fx = 100 if "source-A" in request["video_path"] else 105
            path.write_text(json.dumps({"source": "estimated", "camera": {"fx": fx, "fy": 100}}))
            self.last_metrics = {"model_loads": 1 if self.calls == 1 else 0,
                                 "model_loads_total": 1, "service_identity": {"pid": 123, "start_ticks": 321}}
            return {"calibration": str(path)}

        def close(self):
            self.closed = True

    monkeypatch.setattr(command, "CommandBackend", Model)
    monkeypatch.setattr(resident, "ResidentCommandBackend", Model)
    monkeypatch.setattr(resident, "gpu_memory_snapshot", lambda: (100.0, 100.0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    args = inputs(tmp_path)
    args.prepare_only = False
    report = benchmark.benchmark(args)
    assert report["status"] == "complete"
    assert report["resident_loaded_once"] and report["resident_identity_unchanged"]
    assert [row["source_label"] for row in report["runs"]] == ["A", "B", "A", "A", "B", "A"]
    assert len(report["comparisons"]) == 5
    assert all(row["camera_exactly_equal"] for row in report["comparisons"])
    summary = (Path(args.output) / "SUMMARY.md").read_text()
    assert "private-source" not in summary
