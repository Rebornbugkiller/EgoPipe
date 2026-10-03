"""只读真实帧与既有检测框的恒等裁切 CPU ABBA；不启动模型。"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from benchmark_crop_memory import _digest_arrays, _write

from ego_pipeline.backends.crop_memory import (
    OFFICIAL_GETITEM_AST_SHA256,
    CropMemoryAuditError,
    _function_tree,
    function_ast_sha256,
)
from ego_pipeline.backends.crop_roi import AUDITED_FILTER_SOURCES, audit_filters

MODES = ("baseline", "candidate", "candidate", "baseline")


def compare_crop_bits(left, right, path="item"):
    """逐字段检查完整 Dataset 输出的类型、形状、dtype 和原始字节。"""
    if type(left) is not type(right):
        return [path + ":type"]
    if isinstance(left, dict):
        if set(left) != set(right):
            return [path + ":keys"]
        return [difference for key in sorted(left)
                for difference in compare_crop_bits(left[key], right[key], f"{path}.{key}")]
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return [path + ":length"]
        return [difference for index, (a, b) in enumerate(zip(left, right))
                for difference in compare_crop_bits(a, b, f"{path}[{index}]")]
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.dtype != b.dtype:
        return [path + ":shape/dtype"]
    return [] if a.tobytes() == b.tobytes() else [path + ":bytes"]


def _delta(before, after):
    return {key: value - before.get(key, 0) for key, value in after.items()}


def _one(dataset_class, cfg, image, box, side, rescale):
    boxes = np.asarray([box], dtype=np.float32)
    sides = np.asarray([side], dtype=np.int64)
    return dataset_class(cfg, image, boxes, sides, rescale_factor=rescale, fp16=False)[0]


def official_gaussian_probe(dataset_class):
    """审计后只观测官方 Gaussian 的实参，不修改上游模块全局变量。"""
    original = dataset_class.__getitem__
    if function_ast_sha256(original) != OFFICIAL_GETITEM_AST_SHA256:
        raise CropMemoryAuditError("官方 getitem AST 不匹配，不能提取 sigma")
    tree = _function_tree(original)
    expected = ast.parse(
        "gaussian(cvimg, sigma=(downsampling_factor-1)/2, channel_axis=2, preserve_range=True)",
        mode="eval",
    ).body
    observations = []
    namespace = dict(original.__globals__)
    gaussian = namespace["gaussian"]

    def observed(image, *, sigma, channel_axis, preserve_range):
        if len(observations) != 0:
            raise ValueError("官方一次裁切调用了多次 Gaussian")
        observations.append((image.copy(), float(sigma), channel_axis, preserve_range))
        return gaussian(image, sigma=sigma, channel_axis=channel_axis,
                        preserve_range=preserve_range)

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.dump(node, include_attributes=False) == ast.dump(
            expected, include_attributes=False
        ):
            node.func = ast.Name(id="_ego_observed_gaussian", ctx=ast.Load())
            count += 1
    if count != 1:
        raise CropMemoryAuditError("官方 Gaussian 调用不是恰好一处")
    ast.fix_missing_locations(tree)
    namespace["_ego_observed_gaussian"] = observed
    exec(compile(tree, "<crop_identity:probe_getitem>", "exec"), namespace)
    probe = namespace[original.__name__]
    probe.__defaults__, probe.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return type("ObservedOfficialViTDetDataset", (dataset_class,), {"__getitem__": probe}), observations, gaussian


def direct_identity_cost(cases, original, cfg, rescale, deadline, *, clock=time.perf_counter):
    """每个真实零半径框以 A/B/B/A 直接测原 Gaussian 与必要的 float64 转换。"""
    probe, observations, gaussian = official_gaussian_probe(original)
    rows = []
    for case_index, (image, box, side) in enumerate(cases):
        if time.monotonic() >= deadline:
            raise TimeoutError("直接 Gaussian/转换对照到时")
        observations.clear()
        _one(probe, cfg, image, box, side, rescale)
        if len(observations) != 1:
            raise ValueError("真实 radius=0 框未触发恰好一次官方 Gaussian")
        cvimg, sigma, channel_axis, preserve_range = observations.pop()
        if (cvimg.dtype != np.uint8 or not cvimg.flags.c_contiguous or channel_axis != 2
                or preserve_range is not True or not math.isfinite(sigma)
                or sigma <= 0 or int(4.0 * sigma + .5) != 0):
            raise ValueError("官方真实输入并非已审核的 radius=0 Gaussian")
        reference = None
        for mode in MODES:
            if time.monotonic() >= deadline:
                raise TimeoutError("直接 Gaussian/转换对照到时")
            started = clock()
            if mode == "baseline":
                result = gaussian(cvimg, sigma=sigma, channel_axis=channel_axis,
                                  preserve_range=preserve_range)
            else:
                result = cvimg.astype(np.float64, copy=True)
            elapsed = clock() - started
            if result.shape != cvimg.shape or result.dtype != np.float64:
                raise ValueError("原 Gaussian 或 float64 转换的输出类型改变")
            if reference is None:
                reference = result.tobytes()
            elif result.tobytes() != reference:
                raise ValueError("真实 radius=0 原 Gaussian 与转换结果并非逐位相同")
            rows.append({"case": case_index, "mode": mode, "sigma": sigma,
                         "seconds": elapsed})
            del result
        del cvimg, reference
    old = statistics.median(row["seconds"] for row in rows if row["mode"] == "baseline")
    new = statistics.median(row["seconds"] for row in rows if row["mode"] == "candidate")
    return {"cases": len(cases), "trials": rows, "gaussian_median_seconds": old,
            "conversion_median_seconds": new, "net_saved_median_seconds": old - new,
            "arrays_equal": True,
            "note": "每个真实零半径框分别做原 Gaussian/转换/转换/原 Gaussian；"
                    "两者输出逐位比较。净差是单调用成本差，不是每视频收益。"}


def boundary_cases(original, candidate, statistics_obj, cfg, rescale, deadline):
    image = np.random.default_rng(20260930).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    snapshot = image.copy()
    results = []
    # 两个阈值两侧均取样；边界样本只验质量，不计入真实样本性能。
    for side_length in (281.59, 281.61, 319.99, 320.01):
        for hand in (0, 1):
            if time.monotonic() >= deadline:
                raise TimeoutError("合成半径边界核验到时")
            # 匹配官方 BBOX_SHAPE=192:256，避免方框被扩高后错过边界。
            box = np.array([100, 90, 100 + side_length * .75, 90 + side_length], np.float32)
            before = statistics_obj.snapshot()
            old = _one(original, cfg, image, box, hand, rescale)
            new = _one(candidate, cfg, image, box, hand, rescale)
            delta = _delta(before, statistics_obj.snapshot())
            expected = (0, 0) if side_length < 281.6 else ((1, 0) if side_length < 320 else (0, 1))
            observed = (delta.get("identity_calls", 0), delta.get("gaussian_calls", 0))
            differences = compare_crop_bits(old, new)
            if differences or observed != expected or not np.array_equal(image, snapshot):
                raise ValueError("合成半径边界完整 Dataset 输出或原图不一致：" + ", ".join(differences))
            results.append({"box_long_side": side_length, "hand": hand,
                            "identity_calls": delta.get("identity_calls", 0),
                            "gaussian_calls": delta.get("gaussian_calls", 0)})
    return {"synthetic": True, "cases": results, "arrays_equal": True,
            "included_in_speedup": False}


def classify_real_cases(original, candidate, statistics_obj, cfg, rescale, frames, boxes,
                        request, config, deadline):
    from ego_pipeline.backends.common import iter_video_frames, rectified_frame

    available = np.flatnonzero(np.isfinite(boxes).all(axis=2).any(axis=1))
    if len(available) == 0:
        raise ValueError("既有检测产物没有可复用的真实框")
    # 长边仅用于提高抽中率；最终类别仍由候选实际调用计数决定。
    long_side = np.maximum(boxes[:, :, 2] - boxes[:, :, 0], boxes[:, :, 3] - boxes[:, :, 1])
    hinted = (available[np.any((long_side[available] > 281.6) & (long_side[available] < 320), axis=1)],
              available[np.any(long_side[available] >= 320, axis=1)], available)
    sampled = [pool[np.linspace(0, len(pool) - 1, min(len(pool), max(8, frames)), dtype=int)]
               for pool in hinted if len(pool)]
    chosen = np.unique(np.concatenate(sampled))
    wanted = set((chosen + int(request.get("frame_start", 0))).tolist())
    groups = {"radius_zero": [], "radius_positive": []}
    digests = []
    input_bytes = 0
    for index, image in iter_video_frames(request, selected=wanted,
                                          decoder_threads=int(config.get("decoder_threads", 0))):
        if time.monotonic() >= deadline:
            raise TimeoutError("真实帧分类到时")
        image = rectified_frame(image, request["calibration"]["camera"])
        if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
                or not image.flags.c_contiguous):
            raise ValueError("恒等候选只验证连续三通道 uint8 BGR")
        row = boxes[index - int(request.get("frame_start", 0))]
        for side in np.flatnonzero(np.isfinite(row).all(axis=1)):
            if all(len(group) >= frames for group in groups.values()):
                break
            box = row[side].copy()
            snapshot = image.copy()
            before = statistics_obj.snapshot()
            old = _one(original, cfg, image, box, int(side), rescale)
            new = _one(candidate, cfg, image, box, int(side), rescale)
            delta = _delta(before, statistics_obj.snapshot())
            differences = compare_crop_bits(old, new)
            if differences or not np.array_equal(image, snapshot):
                raise ValueError("真实框预验的 Dataset 输出或原图不一致：" + ", ".join(differences))
            calls = delta.get("identity_calls", 0) + delta.get("gaussian_calls", 0)
            if calls != 1:
                continue  # 未触发 Gaussian 的小框，既不是半径 0 也不是正半径。
            group = "radius_zero" if delta.get("identity_calls", 0) else "radius_positive"
            if len(groups[group]) >= frames:
                continue
            input_bytes += image.nbytes * 2 + box.nbytes
            if input_bytes > 256 << 20:
                raise ValueError("真实图像和核验快照超出 256 MiB 上限")
            groups[group].append((image, box, int(side)))
            digests.extend((np.asarray([index]), box))
        if all(len(group) >= frames for group in groups.values()):
            break
    if not all(groups.values()):
        raise ValueError("既有真实框未覆盖 radius=0 与 radius>0 两组，不能报告对照收益")
    return groups, _digest_arrays(digests), input_bytes


def benchmark_abba(groups, original, candidate, stats, cfg, rescale, deadline, report, checkpoint,
                   *, clock=time.monotonic):
    cases = groups["radius_zero"] + groups["radius_positive"]
    snapshots = [(image.copy(), box.copy()) for image, box, _ in cases]
    reference = None
    previous_stats = stats.snapshot()

    def work(dataset, index, queued):
        started = clock()
        output = dataset[index]
        return output, started - queued, clock() - started

    for number, mode in enumerate(MODES):
        if clock() >= deadline:
            raise TimeoutError("CPU ABBA 未完成即到截止")
        dataset_class = original if mode == "baseline" else candidate
        started = clock()
        datasets = [dataset_class(cfg, image, np.asarray([box], np.float32),
                                  np.asarray([side]), rescale_factor=rescale, fp16=False)
                    for image, box, side in cases]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(work, dataset, 0, clock()) for dataset in datasets]
            rows = [future.result(timeout=max(.001, deadline - clock())) for future in futures]
        outputs = [item[0] for item in rows]
        differences = []
        for index, ((image, box, _), (saved_image, saved_box)) in enumerate(zip(cases, snapshots)):
            if not np.array_equal(image, saved_image) or not np.array_equal(box, saved_box):
                differences.append(f"input[{index}]")
        if reference is None:
            reference = copy.deepcopy(outputs)
        differences.extend(compare_crop_bits(reference, outputs))
        current_stats = stats.snapshot()
        row = {"index": number, "mode": mode, "wall_seconds": clock() - started,
               "crop_items": len(cases), "radius_zero_items": len(groups["radius_zero"]),
               "radius_positive_items": len(groups["radius_positive"]),
               "queue_wait_sum_seconds": sum(item[1] for item in rows),
               "crop_work_sum_seconds": sum(item[2] for item in rows),
               "candidate_statistics": _delta(previous_stats, current_stats),
               "arrays_equal": not differences, "differences": differences}
        previous_stats = current_stats
        report["trials"].append(row)
        checkpoint()
        if differences:
            raise ValueError("CPU ABBA 的完整 Dataset 输出或原图发生变化")
        if clock() >= deadline:
            raise TimeoutError("CPU ABBA 未完成即到截止")
    report["arrays_equal"] = True
    for label, mode in (("baseline", "baseline"), ("candidate", "candidate")):
        report[label + "_median_seconds"] = statistics.median(
            row["wall_seconds"] for row in report["trials"] if row["mode"] == mode)
    new = report["candidate_median_seconds"]
    report["speedup"] = report["baseline_median_seconds"] / new if new else None


def run(config_path, request_path, hands_path, output, *, prior_report=None,
        frames=4, budget_seconds=180):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU 实验必须显式 CUDA_VISIBLE_DEVICES=")
    if type(frames) is not int or not 1 <= frames <= 8 or not 0 < budget_seconds <= 240:
        raise ValueError("每组至多 8 个真实框、预算至多 240 秒；另需外层硬截止")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + budget_seconds
    report = {"status": "running", "stage": "initialize", "scope": "CPU_crop_only",
              "candidate": "certified-gaussian-identity-v1", "gpu_model_calls": 0,
              "reused_existing_detections": True, "trial_modes": list(MODES),
              "trials": [], "arrays_equal": False, "default_enabled": False,
              "note": "按真实调用的半径统计分组；合成边界不计收益。"
                      "调度等待与裁切工作可重叠，不能相加当墙钟。"}
    def checkpoint():
        _write(root / "comparison.json", report)

    checkpoint()
    stats = None
    try:
        from ego_pipeline.backends.common import add_repo, dependency
        from ego_pipeline.backends.crop_identity import identity_dataset_candidate

        config = json.loads(Path(config_path).read_text())
        request = json.loads(Path(request_path).read_text())
        fingerprint_keys = ("video_sha256", "source_fingerprint", "video_path", "frame_start",
                            "frame_end", "timestamps_s", "calibration")
        fingerprint = {key: request.get(key) for key in fingerprint_keys}
        request_fingerprint = hashlib.sha256(json.dumps(
            fingerprint, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        report["request_fingerprint"] = request_fingerprint
        report["prior_hands_sha256"] = hashlib.sha256(Path(hands_path).read_bytes()).hexdigest()
        if prior_report is not None:
            prior = json.loads(Path(prior_report).read_text())
            if prior.get("status") != "complete" or prior.get("request_fingerprint") != request_fingerprint:
                raise ValueError("既有检测产物来源指纹与本次视频或固定内参不一致")
            if not prior.get("trials") or not Path(hands_path).samefile(
                Path(prior_report).parent / "0-crop4" / "hands.npz"
            ):
                raise ValueError("既有手部产物不是已核验的首轮裁切结果")
            report["prior_report_sha256"] = hashlib.sha256(Path(prior_report).read_bytes()).hexdigest()
        if "feed_mode" in request:
            raise ValueError("CPU 对照拒绝 feed_mode 请求覆盖")
        add_repo(config)
        original = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
        candidate, source_audit, stats = identity_dataset_candidate(original, AUDITED_FILTER_SOURCES)
        cfg = dependency("wilor.configs").get_config(config["model_config"], update_cachedir=True)
        cfg.defrost()
        if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
            if cfg.MODEL.IMAGE_SIZE != 256:
                raise ValueError("官方 ViT 要求 IMAGE_SIZE=256")
            cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.freeze()
        rescale = float(config.get("rescale_factor", 2.0))
        report.update(stage="synthetic_boundary_validation", source_audit=source_audit)
        report["boundary_validation"] = boundary_cases(original, candidate, stats, cfg, rescale, deadline)
        report["boundary_statistics"] = stats.snapshot()
        report["stage"] = "real_input_preparation"
        times = np.asarray(request["timestamps_s"], dtype=np.float64)
        with np.load(hands_path, allow_pickle=False) as prior:
            if not np.array_equal(prior["timestamps_s"], times):
                raise ValueError("既有检测 PTS 与请求不一致")
            boxes = prior["extra/box_xyxy"].copy()
        if boxes.shape != (len(times), 2, 4):
            raise ValueError("既有框不是 N×2×4")
        groups, digest, input_bytes = classify_real_cases(
            original, candidate, stats, cfg, rescale, frames, boxes, request, config, deadline)
        report.update(input_digest=digest, input_and_snapshot_bytes=input_bytes,
                      real_groups={key: len(value) for key, value in groups.items()},
                      preflight_statistics=_delta(report["boundary_statistics"], stats.snapshot()),
                      stage="real_crop_abba")
        checkpoint()
        benchmark_abba(groups, original, candidate, stats, cfg, rescale, deadline, report, checkpoint)
        report["stage"] = "direct_identity_call_abba"
        report["direct_identity_cost"] = direct_identity_cost(
            groups["radius_zero"], original, cfg, rescale, deadline)
        checkpoint()
        audit_filters(original.__getitem__.__globals__["gaussian"],
                      original.__getitem__.__globals__["cv2"], AUDITED_FILTER_SOURCES)
        report.update(status="complete", stage="finished")
    except BaseException as exc:
        report.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        report["wall_seconds"] = time.monotonic() - started
        if stats is not None:
            report["all_statistics"] = stats.snapshot()
        checkpoint()
        lines = ["# WiLoR 恒等裁切候选：CPU ABBA", "",
                 f"状态：{report['status']}；完整输出逐位一致：{report['arrays_equal']}。",
                 f"真实框分组：{report.get('real_groups')}；合成边界不计收益。",
                 f"四轮墙钟中位数：原 {report.get('baseline_median_seconds')} 秒，"
                 f"候选 {report.get('candidate_median_seconds')} 秒。",
                 f"零半径单调用：原 Gaussian {report.get('direct_identity_cost', {}).get('gaussian_median_seconds')} 秒，"
                 f"必要 float64 转换 {report.get('direct_identity_cost', {}).get('conversion_median_seconds')} 秒，"
                 f"净差 {report.get('direct_identity_cost', {}).get('net_saved_median_seconds')} 秒。",
                 "转换、原 Gaussian、回退及分轮线程等待见 comparison.json。",
                 "不把 80 ms 整体当作净节省，不把 CPU 裁切结果当成整视频吞吐。"]
        if report.get("error_type"):
            lines.append(f"失败阶段：{report['stage']}；错误：{report['error_type']}。")
        (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "request", "hands", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--budget-seconds", type=float, default=180)
    parser.add_argument("--prior-report")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run(args.config, args.request, args.hands, args.output,
                 prior_report=args.prior_report, frames=args.frames,
                 budget_seconds=args.budget_seconds)
    print(json.dumps({key: result.get(key) for key in
                      ("status", "arrays_equal", "speedup", "wall_seconds")}, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
