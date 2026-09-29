"""同一常驻模型上交替比较串行/并行官方裁切，记录真实输出差异。"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.frames < 1 or not 1 <= args.workers <= 16:
        raise ValueError("参数超出范围")
    import numpy as np
    import torch

    from ego_pipeline.backends.wilor import WiLoRBackend
    from ego_pipeline.config import source_version

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("需要显式分配单张 GPU")
    torch.cuda.set_per_process_memory_fraction(0.08)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    request = json.loads(Path(args.request).read_text())
    n = min(args.frames, len(request["timestamps_s"]))
    request.update(timestamps_s=request["timestamps_s"][:n], frame_end=request.get("frame_start", 0) + n)
    config = json.loads(Path(args.config).read_text())
    model = WiLoRBackend(config)
    started = time.perf_counter()
    model._load()
    torch.cuda.synchronize()
    report = {"model_load_seconds": time.perf_counter() - started, "code_version": source_version(),
              "frames_per_run": n, "sequence": [0, args.workers, args.workers, 0], "runs": [],
              "note": "同一模型、权重、输入与精度；仅裁切并行数不同。模型加载单列，不是端到端产能。"}
    baseline = None
    for i, workers in enumerate(report["sequence"]):
        config["crop_workers"] = workers
        folder = root / f"trial_{i}"
        folder.mkdir()
        current = {**request, "output_dir": str(folder)}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model.run(current)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        with np.load(result["hands"], allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        if baseline is None:
            baseline = arrays
        if not np.array_equal(arrays["timestamps_s"], current["timestamps_s"]):
            raise ValueError("原始 PTS 发生变化")
        differences = {}
        for key, value in arrays.items():
            other = baseline[key]
            same = np.array_equal(value, other, equal_nan=True) if value.dtype.kind in "fc" else np.array_equal(value, other)
            if not same:
                item = {"shape": list(value.shape), "dtype": str(value.dtype)}
                if value.dtype.kind in "fc":
                    finite = np.isfinite(value) & np.isfinite(other)
                    item["max_abs_difference"] = float(np.max(np.abs(value[finite] - other[finite]))) if finite.any() else None
                    item["finite_mask_changes"] = int((np.isfinite(value) != np.isfinite(other)).sum())
                differences[key] = item
        row = {"trial": i, "crop_workers": workers, "seconds_excluding_load": wall,
               "frames_per_second": n / wall, "valid_left": int(arrays["valid"][:, 0].sum()),
               "valid_right": int(arrays["valid"][:, 1].sum()),
               "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
               "all_arrays_exactly_equal_to_first": not differences, "differences": differences}
        report["runs"].append(row)
        (root / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
