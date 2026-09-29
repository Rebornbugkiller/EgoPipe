import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import benchmark_crop_roi as mod  # noqa: E402


@pytest.mark.parametrize("visible", [None, "0", "0,1"])
def test_cpu_only_entry_rejects_visible_gpus(tmp_path, monkeypatch, visible):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises(ValueError, match="只能做CPU"):
        mod.run("config", "request", "hands", "audit", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("frames,budget", [(9, 120), (0, 120), (True, 120), (8, 121), (8, 0)])
def test_entry_refuses_larger_or_unbounded_cpu_trial(tmp_path, monkeypatch, frames, budget):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="至多8帧"):
        mod.run("config", "request", "hands", "audit", tmp_path / "out", frames=frames, budget_seconds=budget)


def test_boundary_gate_compares_both_sides_all_fields_and_preserves_inputs():
    seen = []

    class Dataset:
        def __init__(self, cfg, image, boxes, sides, **kwargs):
            self.boxes, self.side = boxes, sides
            seen.append(int(sides[0]))

        def __getitem__(self, index):
            return {"box": self.boxes.copy(), "side": self.side.copy(), "image": np.arange(3, dtype=np.float32)}

    result = mod.boundaries(Dataset, Dataset, {}, 2., time.monotonic() + 10)
    assert result == {"synthetic": True, "cases": 8, "arrays_equal": True, "included_in_speedup": False}
    assert seen == [0, 0, 1, 1] * 4

    class Changed(Dataset):
        def __getitem__(self, index):
            return {**super().__getitem__(index), "side": np.array([9])}

    with pytest.raises(ValueError, match="完整Dataset"):
        mod.boundaries(Dataset, Changed, {}, 2., time.monotonic() + 10)
