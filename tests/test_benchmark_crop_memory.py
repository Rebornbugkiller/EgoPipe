from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _script():
    spec = importlib.util.spec_from_file_location("benchmark_crop_memory", Path(__file__).parents[1] /
                                                 "scripts/benchmark_crop_memory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Dataset:
    def __init__(self, cfg, image, boxes, sides, **kwargs):
        self.image = image
        self.sides = sides

    def __len__(self):
        return len(self.sides)

    def __getitem__(self, index):
        return {"img": self.image.astype(np.float32), "right": self.sides[index]}


class DifferentDataset(Dataset):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        value["img"][0, 0, 0] += 1
        return value


class MutatingDataset(Dataset):
    def __getitem__(self, index):
        self.image[0, 0, 0] += 1
        return super().__getitem__(index)


def _case():
    return [(np.zeros((3, 4, 3), dtype=np.uint8), np.ones((1, 4)), np.array([1]))]


def test_complete_abba_compares_all_outputs_and_input():
    module = _script()
    report = {"trials": [], "arrays_equal": False}
    checkpoints = []
    module.benchmark_trials(_case(), Dataset, Dataset, {}, 2, float("inf"), report,
                            lambda: checkpoints.append(len(report["trials"])))
    assert report["arrays_equal"]
    assert [row["mode"] for row in report["trials"]] == ["baseline", "candidate", "candidate", "baseline"]
    assert checkpoints == [1, 2, 3, 4]
    assert report["speedup"] > 0


@pytest.mark.parametrize("candidate", [DifferentDataset, MutatingDataset])
def test_difference_stops_before_remaining_trials(candidate):
    module = _script()
    report = {"trials": [], "arrays_equal": False}
    with pytest.raises(ValueError, match="发生变化"):
        module.benchmark_trials(_case(), Dataset, candidate, {}, 2, float("inf"), report, lambda: None)
    assert len(report["trials"]) == 2
    assert not report["arrays_equal"]
    assert report["trials"][-1]["differences"]


def test_deadline_stops_before_work():
    module = _script()
    report = {"trials": [], "arrays_equal": False}
    with pytest.raises(TimeoutError):
        module.benchmark_trials(_case(), Dataset, Dataset, {}, 2, 0, report, lambda: None)
    assert report["trials"] == []


def test_reject_gpu_and_duplicate_run_without_import(monkeypatch, tmp_path):
    module = _script()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="GPU"):
        module.run("unused", "unused", "unused", tmp_path / "run")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        module.run("unused", "unused", "unused", tmp_path / "run")


def test_boundary_validation_is_separate_synthetic_evidence():
    module = _script()
    result = module.validate_boundary_cases(Dataset, Dataset, {}, 2, float("inf"))
    assert result == {"synthetic": True, "cases": 8, "arrays_equal": True,
                      "counted_in_real_performance": False, "gpu_model_calls": 0}
    with pytest.raises(ValueError, match="边界对照"):
        module.validate_boundary_cases(Dataset, DifferentDataset, {}, 2, float("inf"))
