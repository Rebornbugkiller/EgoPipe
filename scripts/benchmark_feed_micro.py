"""固定600帧、固定内参的同实例ABBA供料微基准；不计完整视频吞吐。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_ARRAYS = {"timestamps_s", "valid"} | {"extra/" + key for key in (
    "raw_joints_canonical", "raw_mano_global_orient", "raw_mano_hand_pose", "raw_mano_betas",
    "raw_crop_camera", "detection_count", "detection_score", "box_xyxy")}
TRIAL_MODES = ("baseline", "candidate", "candidate", "baseline")


def _write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def compare_arrays(left, right):
    differences = {}
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        for key in sorted(set(a.files) | set(b.files) | REQUIRED_ARRAYS):
            if key not in a.files or key not in b.files:
                differences[key] = {"missing": True}
                continue
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                differences[key] = {"shape_or_dtype_changed": True}
                continue
            equal = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
            if not equal:
                detail = {"shape": list(x.shape), "dtype": str(x.dtype)}
                if x.dtype.kind in "fc":
                    finite = np.isfinite(x) & np.isfinite(y)
                    detail["finite_mask_changes"] = int(np.count_nonzero(np.isfinite(x) != np.isfinite(y)))
                    detail["max_abs_difference"] = (float(np.max(np.abs(x[finite] - y[finite])))
                                                    if finite.any() else None)
                else:
                    detail["changed_items"] = int(np.count_nonzero(x != y))
                differences[key] = detail
    return {"arrays_equal": not differences, "differences": differences}


def _validate_request(requests):
    if isinstance(requests, list):
        if len(requests) != 1:
            raise ValueError("每节点微基准固定同一个600帧请求；requests列表必须恰好一项")
        request = copy.deepcopy(requests[0])
    elif isinstance(requests, dict):
        request = copy.deepcopy(requests)
    else:
        raise ValueError("requests必须是请求对象或单项列表")
    times = np.asarray(request.get("timestamps_s", []), dtype=float)
    if len(times) < 600 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("微基准必须提供至少600帧、严格递增的原始PTS")
    calibration = request.get("calibration")
    if not isinstance(calibration, dict) or not isinstance(calibration.get("camera"), dict):
        raise ValueError("微基准必须显式提供固定内参，不能重新调用GeoCalib")
    camera = calibration["camera"]
    if any(key not in camera for key in ("width", "height", "fx", "fy", "cx", "cy")):
        raise ValueError("固定内参缺少尺寸或焦距/主点")
    request["timestamps_s"] = times[:600].tolist()
    request["frame_start"] = int(request.get("frame_start", 0))
    request["frame_end"] = request["frame_start"] + 600
    return request


def run_micro(requests, config, phase_root, deadline, backend=None, *, clock=time.monotonic):
    """deadline为本机monotonic绝对时刻，始终再夹紧到180秒。

    可注入已预热的ResidentCommandBackend共享服务；本函数不关闭调用方所有的服务。
    直连WiLoR的硬中断由外层进程监督器执行，不能从Python线程强杀CUDA。
    """
    started = clock()
    if not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        raise ValueError("deadline必须是monotonic绝对有限时间")
    deadline = min(float(deadline), started + 180)
    if deadline <= started:
        raise TimeoutError("微基准尚未启动已到截止")
    request = _validate_request(requests)
    config = copy.deepcopy(config)
    if config.get("batch_size", 32) != 32 or config.get("detector_batch_size", 1) != 1:
        raise ValueError("微基准固定batch32和逐帧检测")
    if config.get("crop_workers", 4) != 4:
        raise ValueError("微基准固定crop4")
    config.update(batch_size=32, detector_batch_size=1, crop_workers=4, cooperative_feed=True)
    root = Path(phase_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    owned = backend is None
    if owned:
        from ego_pipeline.backends.wilor import WiLoRBackend
        backend = WiLoRBackend(config)
    source = json.dumps({key: request.get(key) for key in ("video_sha256", "source_fingerprint", "video_path",
                         "frame_start", "frame_end", "timestamps_s", "calibration")},
                        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    report: dict[str, Any] = {"status": "running", "frames_per_request": 600,
                              "request_fingerprint": hashlib.sha256(source).hexdigest(),
                              "result_cache_hits": 0, "synthetic": False, "scope": "hands_micro_only",
                              "trial_modes": list(TRIAL_MODES), "trials": [], "comparisons": [],
                              "arrays_equal": False, "median_seconds": None, "baseline_median_seconds": None,
                              "model_loads_total": None,
                              "deadline_seconds_from_start": deadline - started,
                              "note": "每次独立输出、同实例固定内参ABBA；不同模式只改CPU供料。"
                                      "直连GPU调用硬截止由所属进程外层监督器保证。"}
    original_timeout = getattr(backend, "config", {}).get("timeout_s")
    has_timeout = original_timeout is not None
    try:
        first_path = None
        for index, mode in enumerate(TRIAL_MODES):
            remaining = deadline - clock()
            if remaining <= 0:
                report["status"] = "deadline_reached"
                break
            out = root / f"{index}-{mode}"
            out.mkdir()
            trial_request = {**copy.deepcopy(request), "feed_mode": mode, "output_dir": str(out)}
            # resident的RPC超时不能超越本阶段剩余预算；仍不自动重试。
            if has_timeout:
                backend.config["timeout_s"] = min(float(original_timeout), remaining)
            before = clock()
            artifacts, metrics = backend.run_with_metrics(trial_request)
            wall = clock() - before
            hands = Path(artifacts["hands"]).resolve()
            if not hands.is_file() or hands.parent != out:
                raise ValueError("微基准后端必须在本次独立目录提交hands，拒绝复用旧产物")
            with np.load(hands, allow_pickle=False) as arrays:
                if not REQUIRED_ARRAYS <= set(arrays.files):
                    raise ValueError("微基准缺少检测/原始预测/PTS/有效标记数组")
                if not np.array_equal(arrays["timestamps_s"], request["timestamps_s"]):
                    raise ValueError("微基准PTS与原请求不一致")
            row = {"index": index, "mode": mode, "wall_seconds": wall,
                   "wall_excluding_load_seconds": max(0, wall - float(metrics.get("load_wall_s", 0))),
                   "metrics": metrics, "artifact": str(hands), "result_cache_hits": 0}
            report["trials"].append(row)
            report["model_loads_total"] = metrics.get("model_loads_total", metrics.get("model_load_count"))
            first_path = first_path or hands
            comparison = {"index": index, **compare_arrays(first_path, hands)}
            report["comparisons"].append(comparison)
            _write(root / "comparison.json", report)
            if not comparison["arrays_equal"]:
                report["status"] = "quality_failed"
                break
            if clock() > deadline:
                report["status"] = "deadline_reached"
                break
        else:
            report["status"] = "complete"
        if report["status"] == "complete":
            report["arrays_equal"] = all(row["arrays_equal"] for row in report["comparisons"])
            report["median_seconds"] = statistics.median(row["wall_excluding_load_seconds"]
                                                         for row in report["trials"] if row["mode"] == "candidate")
            report["baseline_median_seconds"] = statistics.median(row["wall_excluding_load_seconds"]
                for row in report["trials"] if row["mode"] == "baseline")
            report["speedup"] = report["baseline_median_seconds"] / report["median_seconds"]
            if report["model_loads_total"] not in (None, 1):
                report["status"] = "residency_failed"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if has_timeout:
            backend.config["timeout_s"] = original_timeout
        if owned:
            backend.close()
        report["wall_seconds"] = clock() - started
        _write(root / "comparison.json", report)
        summary = ["# WiLoR 固定600帧供料微基准", "", f"状态：{report['status']}",
                   f"完成请求：{len(report['trials'])}/4；结果缓存：0", f"全数组严格相同：{report['arrays_equal']}",
                   f"总墙钟：{report['wall_seconds']:.3f} 秒", "", "模式 | 耗时（秒） | 不含加载（秒）",
                   "--- | ---: | ---:"]
        summary += [f"{row['index']}-{row['mode']} | {row['wall_seconds']:.3f} | "
                    f"{row['wall_excluding_load_seconds']:.3f}" for row in report["trials"]]
        summary += ["", "只评估手部供料；不是caption推理或完整视频吞吐。源请求与逐项产物只留服务器。"]
        _write(root / "config.json", config)
        (root / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget-seconds", type=float, default=180)
    args = parser.parse_args()
    if not 0 < args.budget_seconds <= 180:
        parser.error("本阶段预算必须在(0,180]秒内，外层还需硬截止监督器")
    request = json.loads(Path(args.request).read_text())
    config = json.loads(Path(args.config).read_text())
    result = run_micro(request, config, args.output, time.monotonic() + args.budget_seconds)
    print(json.dumps({key: result[key] for key in ("status", "arrays_equal", "median_seconds",
                     "baseline_median_seconds", "wall_seconds", "model_loads_total")}, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "complete" and result["arrays_equal"] else 2)


if __name__ == "__main__":
    main()
