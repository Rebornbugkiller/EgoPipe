"""对已有真实预测做 CPU A/B，保留输入，记录分轴/投影代理和资源成本。"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import load_hand_track, save_hand_track
from ego_pipeline.hand_temporal import filter_hand_track
from ego_pipeline.temporal_metrics import hand_metrics, projection_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="单个候选配置；不传时比较 raw/local_poly/ray/joint_solve")
    parser.add_argument("--method", choices=("raw", "local_poly", "ray", "joint_solve"),
                        help="独立进程运行单方法时，内存峰值才可按方法比较")
    args = parser.parse_args()
    if args.config and args.method:
        parser.error("--config 和 --method 二选一")
    if args.output.exists():
        raise ValueError("输出必须是新目录")
    raw = load_hand_track(args.hands)
    calibration = json.loads(args.calibration.read_text())
    camera = calibration.get("camera", calibration)
    candidates = {"raw": None, "local_poly": {"method": "local_poly", "window_s": .12},
                  "ray": {"method": "local_poly", "translation_space": "ray", "depth_window_s": .3},
                  "joint_solve": {"method": "joint_solve", "joint_acceleration_weight": 1e-10}}
    if args.config:
        candidates = {args.config.stem: json.loads(args.config.read_text())}
    if args.method:
        candidates = {args.method: candidates[args.method]}
    args.output.mkdir(parents=True, exist_ok=False)
    minutes = (raw.timestamps_s[-1] - raw.timestamps_s[0]) / 60 if len(raw.timestamps_s) > 1 else 0
    report = {"schema_version": "ego.hand-temporal-benchmark.v2", "is_ground_truth": False,
              "input_sha256": {"hands": file_digest(args.hands), "calibration": file_digest(args.calibration)},
              "video_minutes": minutes, "methods": {},
              "rss_scope": "process cumulative high-water mark; use --method in separate processes to compare",
              "measurement_reference": "input_raw;fixed_valid_inferred_breaks_and_max_gap_s_0.2_for_all_methods",
              "acceptance": "needs GT MPJPE/AccErr, image fit, fast action timing and human review"}
    for name, config in candidates.items():
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            track = raw if config is None else filter_hand_track(raw, config, calibration)
            cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
            metrics = hand_metrics(track, camera, reference=raw)
            mask = raw.valid
            delta = track.joints_camera[:, :, 0] - raw.joints_camera[:, :, 0]
            displacement = np.sqrt(np.mean(delta[mask] ** 2, axis=0)).tolist() if mask.any() else None
            save_hand_track(args.output / f"{name}.npz", track)
            report["methods"][name] = {"status": "succeeded", "parameters": config, "metrics": metrics,
                                        "projection": projection_comparison(raw, track, camera),
                                        "wrist_displacement_from_raw_rms": displacement,
                                        "position_unit": "relative_unit" if raw.scale_status == "relative" else "m",
                                        "cpu_seconds": cpu, "wall_seconds": wall,
                                        "cpu_seconds_per_video_minute": cpu / minutes if minutes else None,
                                        "peak_process_rss_bytes": rss_bytes}
        except (ValueError, RuntimeError) as exc:
            report["methods"][name] = {"status": "failed", "error": str(exc)}
    if file_digest(args.hands) != report["input_sha256"]["hands"]:
        raise ValueError("运行期间输入改变")
    if file_digest(args.calibration) != report["input_sha256"]["calibration"]:
        raise ValueError("运行期间内参改变")
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(args.output / "report.json")
    if any(item["status"] != "succeeded" for item in report["methods"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
