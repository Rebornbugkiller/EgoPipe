"""只用 CPU 复用既有检测框，对照官方裁切与只读原图候选；不调用模型。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ego_pipeline.backends.crop_memory import compare_crop_items, readonly_dataset_candidate

MODES = ("baseline", "candidate", "candidate", "baseline")


def _write(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _digest_arrays(arrays):
    result = hashlib.sha256()
    for array in arrays:
        result.update(str(array.shape).encode())
        result.update(str(array.dtype).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def benchmark_trials(cases, original, candidate, cfg, rescale_factor, deadline, report, checkpoint,
                     *, clock=time.monotonic):
    """四线程裁切 ABBA。每个输入保留原图快照，逐轮检查全部返回字段和原图。"""
    snapshots = [(image.copy(), boxes.copy(), sides.copy()) for image, boxes, sides in cases]
    reference = None
    for trial_index, mode in enumerate(MODES):
        if clock() >= deadline:
            raise TimeoutError("CPU 裁切验证达到预算，未完成 ABBA")
        dataset_class = original if mode == "baseline" else candidate
        work = []
        before = clock()
        for image, boxes, sides in cases:
            dataset = dataset_class(cfg, image, boxes, sides, rescale_factor=rescale_factor, fp16=False)
            work.extend((dataset, index) for index in range(len(dataset)))
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(dataset.__getitem__, index) for dataset, index in work]
            outputs = [future.result(timeout=max(0.001, deadline - clock())) for future in futures]
        wall = clock() - before
        differences = []
        for index, ((image, boxes, sides), snapshot) in enumerate(zip(cases, snapshots)):
            for field, current, saved in zip(("image", "boxes", "sides"), (image, boxes, sides), snapshot):
                if not np.array_equal(current, saved):
                    differences.append(f"input[{index}].{field}")
        if reference is None:
            reference = copy.deepcopy(outputs)
        differences.extend(compare_crop_items(reference, outputs))
        row = {"index": trial_index, "mode": mode, "wall_seconds": wall,
               "crop_items": len(outputs), "arrays_equal": not differences, "differences": differences}
        report["trials"].append(row)
        checkpoint()
        if differences:
            raise ValueError("裁切输出或输入发生变化，停止后续试验")
        if clock() >= deadline:
            raise TimeoutError("CPU 裁切验证达到预算，未完成 ABBA")
    report["arrays_equal"] = True
    old = statistics.median(row["wall_seconds"] for row in report["trials"] if row["mode"] == "baseline")
    new = statistics.median(row["wall_seconds"] for row in report["trials"] if row["mode"] == "candidate")
    report.update(baseline_median_seconds=old, candidate_median_seconds=new,
                  speedup=old / new if new else None)


def validate_boundary_cases(original, candidate, cfg, rescale_factor, deadline):
    """合成边界仅检查等价性，绝不计入真实样本或加速比。"""
    image = np.random.default_rng(20260927).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    snapshot = image.copy()
    # 小框、跨图边界大框，以及下采样阈值两侧；每种框各检查左右手。
    shapes = ((100, 100, 160, 170), (-100, -50, 450, 450),
              (100, 100, 310, 310), (100, 100, 312, 312))
    count = 0
    for box in shapes:
        for side in (0, 1):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU 边界一致性验证达到预算")
            boxes, sides = np.array([box], dtype=np.float32), np.array([side])
            old = original(cfg, image, boxes, sides, rescale_factor=rescale_factor, fp16=False)[0]
            new = candidate(cfg, image, boxes, sides, rescale_factor=rescale_factor, fp16=False)[0]
            differences = compare_crop_items(old, new)
            if differences or not np.array_equal(image, snapshot):
                raise ValueError("裁切合成边界对照不一致：" + ", ".join(differences))
            count += 1
    return {"synthetic": True, "cases": count, "arrays_equal": True,
            "counted_in_real_performance": False, "gpu_model_calls": 0}


def run(config_path, request_path, hands_path, output, *, frames=8, budget_seconds=120):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU 试验必须显式 CUDA_VISIBLE_DEVICES=，拒绝可见 GPU")
    if type(frames) is not int or not 1 <= frames <= 24 or not 0 < budget_seconds <= 120:
        raise ValueError("CPU 试验只允许 1–24 帧、至多 120 秒；外层还需 timeout 硬限制")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + budget_seconds
    report = {"status": "running", "stage": "initialize", "scope": "CPU_crop_only", "gpu_model_calls": 0,
              "result_cache_hits": 0, "reused_existing_detections": True,
              "trial_modes": list(MODES), "crop_workers": 4, "trials": [], "arrays_equal": False,
              "note": "既有真实帧/检测框的CPU裁切试验，不是新GPU推理或完整视频吞吐；"
                      "源请求和逐帧路径留服务器。未清系统页缓存。"}
    def checkpoint():
        _write(root / "comparison.json", report)
    checkpoint()
    try:
        from ego_pipeline.backends.common import (
            add_repo,
            dependency,
            iter_video_frames,
            rectified_frame,
        )
        config = json.loads(Path(config_path).read_text())
        request = json.loads(Path(request_path).read_text())
        if "feed_mode" in request:
            raise ValueError("CPU 裁切试验拒绝请求 feed_mode 覆盖")
        request.pop("output_dir", None)
        add_repo(config)
        imported = time.monotonic()
        report["stage"] = "source_audit_and_import"
        original = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
        candidate, source_audit = readonly_dataset_candidate(original)
        cfg = dependency("wilor.configs").get_config(config["model_config"], update_cachedir=True)
        cfg.defrost()
        if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
            if cfg.MODEL.IMAGE_SIZE != 256:
                raise ValueError("官方 ViT 要求 IMAGE_SIZE=256")
            cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.freeze()
        report.update(import_wall_seconds=time.monotonic() - imported, source_audit=source_audit)
        report["stage"] = "synthetic_boundary_validation"
        boundary_started = time.monotonic()
        report["boundary_validation"] = validate_boundary_cases(
            original, candidate, cfg, float(config.get("rescale_factor", 2.0)), deadline)
        report["boundary_validation_wall_seconds"] = time.monotonic() - boundary_started
        report["stage"] = "real_input_preparation"
        times = np.asarray(request["timestamps_s"], dtype=np.float64)
        with np.load(hands_path, allow_pickle=False) as prior:
            if not np.array_equal(prior["timestamps_s"], times):
                raise ValueError("既有检测结果 PTS 与原请求不一致")
            boxes = prior["extra/box_xyxy"].copy()
        if boxes.shape != (len(times), 2, 4):
            raise ValueError("既有框必须是 N×2×4")
        available = np.flatnonzero(np.isfinite(boxes).all(axis=2).any(axis=1))
        if not len(available):
            raise ValueError("既有结果没有可复用的检测框")
        selected = available[np.linspace(0, len(available) - 1, min(frames, len(available)), dtype=int)]
        start = int(request.get("frame_start", 0))
        wanted = set((selected + start).tolist())
        camera = request["calibration"]["camera"]
        cases, used_times = [], []
        input_bytes = 0
        before_decode = time.monotonic()
        for index, image in iter_video_frames(request, selected=wanted,
                                             decoder_threads=int(config.get("decoder_threads", 0))):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU 准备耗时超过预算")
            image = rectified_frame(image, camera)
            frame_boxes = boxes[index - start]
            sides = np.flatnonzero(np.isfinite(frame_boxes).all(axis=1))
            selected_boxes = frame_boxes[sides].copy()
            if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
                    or not image.flags.c_contiguous):
                raise ValueError("本候选仅验证实际连续三通道 uint8 BGR")
            input_bytes += image.nbytes + selected_boxes.nbytes + sides.nbytes
            # 为每幅原图和小数组留一份核验快照，额外限制到 256MiB。
            if input_bytes * 2 > 256 << 20:
                raise ValueError("真实帧和输入快照超过256MiB上限，请减少帧数")
            cases.append((image, selected_boxes, sides))
            used_times.append(times[index - start])
        if len(cases) != len(selected):
            raise ValueError("选中帧未全部解码")
        report.update(decode_wall_seconds=time.monotonic() - before_decode, frames=len(cases),
                      source_requests=1, crop_items=sum(len(item[1]) for item in cases),
                      input_and_snapshot_bytes=input_bytes * 2,
                      removed_copy_bytes_per_trial=sum(image.nbytes * len(box) for image, box, _ in cases),
                      input_digest=_digest_arrays([np.asarray(used_times)] +
                                                 [array for case in cases for array in case]))
        report["stage"] = "real_crop_abba"
        benchmark_trials(cases, original, candidate, cfg, float(config.get("rescale_factor", 2.0)),
                         deadline, report, checkpoint)
        report["status"] = "complete"
        report["stage"] = "finished"
    except BaseException as exc:
        report.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        report["wall_seconds"] = time.monotonic() - started
        checkpoint()
        lines = ["# WiLoR 原图只读候选：CPU 裁切对照", "", f"状态：{report['status']}",
                 f"完整 ABBA：{len(report['trials'])}/4；全部数组和原图严格一致：{report['arrays_equal']}",
                 f"总墙钟：{report['wall_seconds']:.3f}秒；GPU调用：0", "",
                 "轮次 | 模式 | CPU裁切墙钟（秒）", "---|---|---:"]
        lines += [f"{row['index']} | {row['mode']} | {row['wall_seconds']:.6f}" for row in report["trials"]]
        if report.get("speedup") is not None:
            lines += ["", f"本次小样本裁切中位数比值：{report['speedup']:.4f}；不是端到端加速倍率。"]
        if report.get("error"):
            lines += ["", f"中止阶段：{report['stage']}；错误类型：{report['error_type']}。详细错误留节点JSON。"]
        lines += ["", report["note"]]
        (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--hands", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = run(args.config, args.request, args.hands, args.output,
                 frames=args.frames, budget_seconds=args.budget_seconds)
    print(json.dumps({key: report[key] for key in ("status", "arrays_equal", "wall_seconds")}, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "complete" and report["arrays_equal"] else 2)


if __name__ == "__main__":
    main()
