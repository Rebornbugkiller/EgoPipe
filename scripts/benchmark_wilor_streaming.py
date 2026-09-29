"""同一 600 帧的冷进程/常驻、串行准备/双缓冲交替对照；不外推整条管线产能。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def child(plan_path):
    import numpy as np
    import torch

    from ego_pipeline.backends.wilor import WiLoRBackend
    from ego_pipeline.config import source_version

    plan = json.loads(Path(plan_path).read_text())
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("微基准需要 CUDA_VISIBLE_DEVICES 显式分配单张 GPU")
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    config = plan["config"].copy()
    backend = WiLoRBackend(config)
    rows = []
    for item in plan["trials"]:
        config.update(item["preparation"])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        outputs = backend.run(item["request"])
        torch.cuda.synchronize()
        wall = time.perf_counter() - started
        with np.load(outputs["hands"], allow_pickle=False) as arrays:
            if not np.array_equal(arrays["timestamps_s"], item["request"]["timestamps_s"]):
                raise ValueError("原始 PTS 发生变化")
        row = {"id": item["id"], "source_label": item["source_label"],
               "preparation": item["preparation"], "wall_s": wall,
               "wall_excluding_load_s": wall - backend.last_metrics["load_wall_s"],
               "metrics": backend.last_metrics.copy(), "hands": outputs["hands"],
               "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
               "code_version": source_version()}
        rows.append(row)
        write_json(Path(plan["response"]), {"pid": os.getpid(), "runs": rows,
                                             "model_load_count": backend.model_load_count})


def compare(left_path, right_path):
    import numpy as np

    differences = {}
    with np.load(left_path, allow_pickle=False) as left, np.load(right_path, allow_pickle=False) as right:
        for key in sorted(set(left.files) | set(right.files)):
            if key not in left.files or key not in right.files:
                differences[key] = {"missing_array": True}
                continue
            a, b = left[key], right[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                differences[key] = {"shape_or_dtype_changed": True}
                continue
            same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, b)
            if same:
                continue
            detail = {"shape": list(a.shape), "dtype": str(a.dtype)}
            if a.dtype.kind in "fc":
                finite = np.isfinite(a) & np.isfinite(b)
                detail.update(finite_mask_changes=int((np.isfinite(a) != np.isfinite(b)).sum()),
                              max_abs_difference=float(np.abs(a[finite] - b[finite]).max())
                              if finite.any() else None)
            else:
                detail["different_items"] = int(np.count_nonzero(a != b))
            differences[key] = detail
    return {"all_arrays_exactly_equal": not differences, "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request")
    parser.add_argument("--request-b", help="另一视频的请求，用于 A/B/A 状态隔离验证")
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--crop-workers", type=int, default=4)
    parser.add_argument("--prefetch-frames", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument("--timeout-s", type=float, default=6600,
                        help="整个微基准预算，默认 110 分钟；外层仍须有两小时进程树监督器")
    parser.add_argument("--detector-candidates", action="store_true")
    parser.add_argument("--detector-fixed-size", type=int, default=640)
    parser.add_argument("--child-plan", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_plan:
        child(args.child_plan)
        return
    if not all((args.request, args.request_b, args.config, args.output)):
        parser.error("需要 --request、--request-b、--config 和 --output")
    if (args.frames < 1 or not 1 <= args.crop_workers <= 16 or not 1 <= args.prefetch_frames <= 16
            or not 0 < args.memory_fraction <= 0.8 or not 0 < args.timeout_s <= 7200):
        parser.error("容量或时间预算超出范围")
    config = json.loads(Path(args.config).read_text())
    if int(config.get("batch_size", 32)) != 32:
        parser.error("本对照固定 WiLoR 重建 batch_size=32")
    config.update(batch_size=32, detector_batch_size=1)
    config.pop("detector_fixed_size", None)
    requests = {label: json.loads(Path(path).read_text())
                for label, path in [("A", args.request), ("B", args.request_b)]}
    if requests["A"].get("video_path") == requests["B"].get("video_path"):
        parser.error("A/B/A 必须使用两个不同视频；源路径只留在服务器请求文件")
    for label, request in requests.items():
        if len(request["timestamps_s"]) < args.frames:
            parser.error(f"{label} 输入不足 {args.frames} 帧")
        request.update(timestamps_s=request["timestamps_s"][:args.frames],
                       frame_end=request.get("frame_start", 0) + args.frames)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.timeout_s
    serial = {"crop_workers": args.crop_workers, "prefetch_frames": 0, "double_buffer": False,
              "detector_batch_size": 1, "detector_fixed_size": None}
    buffered = {**serial, "prefetch_frames": args.prefetch_frames, "double_buffer": True}
    report = {"frames_per_request": args.frames, "groups": [], "runs": [], "comparisons": [],
              "note": "冷启动为独立 Python 进程；常驻组在同一进程复用一次加载。原始内参/PTS/FP32不变。"
                      "CPU准备与GPU计时重叠，不能相加。此为手部微基准，不是完整标注吞吐。",
              "status": "running"}

    def checkpoint():
        write_json(root / "comparison.json", report)

    def group(group_id, trials, residence):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("微基准达到硬预算")
        directory = root / group_id
        directory.mkdir()
        trial_plan = []
        for index, (label, prepare) in enumerate(trials):
            trial_id = f"{group_id}-{index}"
            output = directory / str(index)
            trial_plan.append({"id": trial_id, "source_label": label, "preparation": prepare,
                               "request": {**requests[label], "output_dir": str(output)}})
        plan = {"config": config, "memory_fraction": args.memory_fraction, "trials": trial_plan,
                "response": str(directory / "response.json")}
        plan_path = directory / "plan.json"
        write_json(plan_path, plan)
        started = time.perf_counter()
        with (directory / "model.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        "--child-plan", str(plan_path)], stdout=log, stderr=log)
            try:
                code = process.wait(timeout=remaining)
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        wall = time.perf_counter() - started
        if code:
            raise RuntimeError(f"{group_id} 模型进程失败：退出码 {code}，日志 {directory / 'model.log'}")
        response = json.loads(Path(plan["response"]).read_text())
        group_row = {"id": group_id, "residence": residence, "subprocess_wall_s": wall,
                     "model_load_count": response["model_load_count"], "pid": response["pid"],
                     "requests": len(response["runs"])}
        if response["model_load_count"] != 1:
            raise ValueError(f"{group_id} 预期加载一次，实际 {response['model_load_count']}")
        report["groups"].append(group_row)
        for row in response["runs"]:
            row.update(group=group_id, residence=residence)
            report["runs"].append(row)
        checkpoint()
        print(json.dumps(group_row, ensure_ascii=False), flush=True)
        return response["runs"]

    try:
        baseline = None
        # 外层冷/驻/驻/冷，内层串/双/双/串，顺序和所有尝试提前固定。
        for outer, residence in enumerate(["cold", "resident", "resident", "cold"]):
            preparations = [serial, buffered, buffered, serial]
            if residence == "cold":
                rows = []
                for inner, prepare in enumerate(preparations):
                    rows.extend(group(f"{outer}-cold-{inner}", [("A", prepare)], residence))
            else:
                rows = group(f"{outer}-resident", [("A", p) for p in preparations], residence)
            for row in rows:
                baseline = baseline or row["hands"]
                report["comparisons"].append({"id": row["id"], "reference": "first-cold-serial",
                                               **compare(baseline, row["hands"])})
            checkpoint()
        baseline_b = group("aba-reference-b", [("B", buffered)], "cold")[0]
        aba = group("aba", [("A", buffered), ("B", buffered), ("A", buffered)], "resident")
        for row in aba:
            reference = baseline if row["source_label"] == "A" else baseline_b["hands"]
            report["comparisons"].append({"id": row["id"], "reference": "isolated-source-baseline",
                                           **compare(reference, row["hands"])})
        if args.detector_candidates:
            rows = group("detector-candidates", [("A", {**buffered, "detector_batch_size": size,
                                 "detector_fixed_size": args.detector_fixed_size}) for size in [1, 4, 8, 1]],
                         "resident-candidate-only")
            for row in rows:
                report["comparisons"].append({"id": row["id"], "reference": "fixed-preprocess-batch1",
                                               **compare(rows[0]["hands"], row["hands"])})
                report["comparisons"].append({"id": row["id"], "reference": "legacy-preprocess-baseline",
                                               **compare(baseline, row["hands"])})
        report["all_arrays_exactly_equal"] = all(x["all_arrays_exactly_equal"] for x in report["comparisons"])
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        checkpoint()
    if not report["all_arrays_exactly_equal"]:
        raise SystemExit("对照存在输出差异；候选保持关闭，具体见 comparison.json")


if __name__ == "__main__":
    main()
