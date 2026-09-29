"""在独立 WiLoR 环境运行真实片段，并保存可核查的耗时、设备和质量统计。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np

from ego_pipeline.backends.wilor import WiLoRBackend
from ego_pipeline.geometry import load_hand_track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max-frames 必须为正整数")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("本脚本要求显式设置 CUDA_VISIBLE_DEVICES 为单张已分配 GPU")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("需要恰好一张可见 NVIDIA GPU")
    index = json.loads(Path(args.index).read_text())
    calibration = json.loads(Path(args.calibration).read_text())
    config = json.loads(Path(args.config).read_text())
    n = min(index["frame_count"], args.max_frames or index["frame_count"])
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    request = {
        "video_path": str(Path(args.video).resolve()),
        "timestamps_s": index["timestamps_s"][:n],
        "full_timestamps_s": index["timestamps_s"],
        "frame_start": 0,
        "frame_end": n,
        "calibration": calibration,
        "video_index": index,
        "output_dir": str(output),
    }
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = WiLoRBackend(config).run(request)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    hands = load_hand_track(result["hands"])
    if not np.array_equal(hands.timestamps_s, request["timestamps_s"]):
        raise ValueError("推理产物没有保留原始时间戳")
    residuals = hands.extras["projection_rmse_px"][hands.valid]
    status = {
        "status": "succeeded",
        "synthetic": False,
        "artifacts": result,
        "frames": n,
        "valid_left": int(hands.valid[:, 0].sum()),
        "valid_right": int(hands.valid[:, 1].sum()),
        "left_coverage": float(hands.valid[:, 0].mean()),
        "right_coverage": float(hands.valid[:, 1].mean()),
        "elapsed_s_including_model_load": elapsed,
        "frames_per_second_including_model_load": n / elapsed,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "cuda_visible_devices": visible,
        "gpu": torch.cuda.get_device_name(),
        "scale_status": hands.scale_status,
        "scale_id": hands.scale_id,
        "projection_rmse_p50_px": float(np.percentile(residuals, 50)) if len(residuals) else None,
        "projection_rmse_p95_px": float(np.percentile(residuals, 95)) if len(residuals) else None,
        "config": config,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "numpy", "pytorch-lightning", "smplx", "ultralytics", "av")
        },
        "python_executable": __import__("sys").executable,
        "quality_note": "真实模型工程小试，无外部真值；投影误差与覆盖率不能证明 3D 厘米级精度。",
    }
    target = output / "status.json"
    target.write_text(
        json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
