"""独立 CPU ROI Gaussian ABBA；只读已有帧/检测，不启动模型或改变正式配置。"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from benchmark_crop_memory import _digest_arrays, _write, benchmark_trials

from ego_pipeline.backends.crop_memory import compare_crop_items
from ego_pipeline.backends.crop_roi import audit_filters, roi_dataset_candidate


def boundaries(original, candidate, cfg, rescale, deadline):
    image = np.random.default_rng(20260927).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    snapshot = image.copy()
    boxes = ((700, 350, 1000, 650), (-180, -110, 180, 210),
             (1660, 820, 1980, 1140), (400, 300, 410, 312))
    for box in boxes:
        for side in (0, 1):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU ROI边界核验到时")
            args = (cfg, image, np.asarray([box], np.float32), np.asarray([side]))
            old = original(*args, rescale_factor=rescale, fp16=False)[0]
            new = candidate(*args, rescale_factor=rescale, fp16=False)[0]
            if compare_crop_items(old, new) or not np.array_equal(image, snapshot):
                raise ValueError("合成边界的完整Dataset输出或原图发生变化")
    return {"synthetic": True, "cases": 8, "arrays_equal": True, "included_in_speedup": False}


def run(config_path, request_path, hands_path, audit_path, output, *, frames=8, budget_seconds=120):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("必须显式 CUDA_VISIBLE_DEVICES=；本脚本只能做CPU核验")
    if type(frames) is not int or not 1 <= frames <= 8 or not 0 < budget_seconds <= 120:
        raise ValueError("仅允许至多8帧、120秒；外层还需要timeout硬截止")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started, statistics, seen = time.monotonic(), None, 0
    previous = {}
    deadline = started + budget_seconds
    report = {"status": "running", "candidate": "certified-gaussian-roi-v1", "gpu_model_calls": 0,
              "result_cache_hits": 0, "reused_existing_detections": True, "trials": [], "arrays_equal": False,
              "scope": "CPU_crop_only", "crop_workers": 4, "default_enabled": False}

    def checkpoint():
        nonlocal seen, previous
        if statistics is not None and len(report["trials"]) > seen:
            current = statistics.snapshot()
            report["trials"][-1]["roi_statistics"] = {k: value - previous.get(k, 0) for k, value in current.items()}
            previous, seen = current, len(report["trials"])
        _write(root / "comparison.json", report)

    checkpoint()
    try:
        from ego_pipeline.backends.common import add_repo, dependency, iter_video_frames, rectified_frame

        config = json.loads(Path(config_path).read_text())
        request = json.loads(Path(request_path).read_text())
        expected_sources = json.loads(Path(audit_path).read_text())
        if "feed_mode" in request:
            raise ValueError("CPU ROI试验拒绝请求feed_mode覆盖")
        add_repo(config)
        imported = time.monotonic()
        original = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
        candidate, source_audit, statistics = roi_dataset_candidate(original, expected_sources)
        cfg = dependency("wilor.configs").get_config(config["model_config"], update_cachedir=True)
        cfg.defrost()
        if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
            if cfg.MODEL.IMAGE_SIZE != 256:
                raise ValueError("官方ViT要求IMAGE_SIZE=256")
            cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.freeze()
        rescale = float(config.get("rescale_factor", 2.0))
        report.update(source_audit=source_audit, import_wall_seconds=time.monotonic() - imported,
                      stage="synthetic_boundary_validation")
        report["boundary_validation"] = boundaries(original, candidate, cfg, rescale, deadline)
        report["boundary_statistics"] = statistics.snapshot()
        previous = statistics.snapshot()
        checkpoint()
        times = np.asarray(request["timestamps_s"], dtype=np.float64)
        with np.load(hands_path, allow_pickle=False) as prior:
            if not np.array_equal(prior["timestamps_s"], times):
                raise ValueError("既有检测PTS与请求不符")
            boxes = prior["extra/box_xyxy"].copy()
        if boxes.shape != (len(times), 2, 4):
            raise ValueError("检测框不是N×2×4")
        # 8帧16手的CPU对照；只复用两只手框都存在的帧，不生成新的检测结果。
        available = np.flatnonzero(np.isfinite(boxes).all(axis=(1, 2)))
        if len(available) < frames:
            raise ValueError("没有足够双手已检出的原帧，拒绝临时换测试集")
        selected = available[np.linspace(0, len(available) - 1, frames, dtype=int)]
        start = int(request.get("frame_start", 0))
        wanted, cases, used_times = set((selected + start).tolist()), [], []
        before = time.monotonic()
        for index, image in iter_video_frames(request, selected=wanted,
                                             decoder_threads=int(config.get("decoder_threads", 0))):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU ROI解码准备到时")
            image = rectified_frame(image, request["calibration"]["camera"])
            cases.append((image, boxes[index - start].copy(), np.asarray([0, 1])))
            used_times.append(times[index - start])
            if sum(sum(array.nbytes for array in case) for case in cases) * 2 > 256 << 20:
                raise ValueError("原帧与快照超过256MiB预算")
        if len(cases) != frames:
            raise ValueError("原帧未完整解出")
        report.update(frames=frames, crop_items=frames * 2, decode_wall_seconds=time.monotonic() - before,
                      input_digest=_digest_arrays([np.asarray(used_times)] + [a for case in cases for a in case]),
                      stage="real_crop_abba")
        benchmark_trials(cases, original, candidate, cfg, rescale, deadline, report, checkpoint)
        # 运行中依赖文件不许悄悄变化。
        audit_filters(original.__getitem__.__globals__["gaussian"],
                      original.__getitem__.__globals__["cv2"], expected_sources)
        report["real_roi_statistics"] = {k: value - report["boundary_statistics"].get(k, 0)
                                          for k, value in statistics.snapshot().items()}
        report["status"] = "complete" if report["real_roi_statistics"].get("roi_calls", 0) else "not_exercised"
        report["stage"] = "finished"
    except BaseException as exc:
        report.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        report["wall_seconds"] = time.monotonic() - started
        if statistics is not None:
            report["all_statistics"] = statistics.snapshot()
        checkpoint()
        lines = ["# ROI Gaussian CPU裁切独立对照", "", f"状态：{report['status']}。墙钟：{report['wall_seconds']:.3f}秒。",
                 "只复用既有检测，GPU模型调用0；不是完整视频产出。未修改默认管线或质量参数。", "",
                 f"真实帧：{report.get('frames', 0)}；手裁切：{report.get('crop_items', 0)}；合成边界8项单列。",
                 f"完整ABBA/输出一致：{report.get('arrays_equal', False)}。",
                 f"旧/新中位秒：{report.get('baseline_median_seconds')} / {report.get('candidate_median_seconds')}。",
                 f"裁切局部倍率：{report.get('speedup')}。",
                 f"明确回退次数（含合成边界）：{report.get('all_statistics', {}).get('fallback_calls', 0)}。",
                 "真实及合成ROI覆盖统计、分轮回退保存在comparison.json；不把回退隐去后声称ROI收益。"]
        (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "request", "hands", "filter-audit", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=120)
    args = parser.parse_args()
    result = run(args.config, args.request, args.hands, args.filter_audit, args.output,
                 frames=args.frames, budget_seconds=args.budget_seconds)
    print(json.dumps({k: result.get(k) for k in ("status", "wall_seconds", "arrays_equal", "speedup")}, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
