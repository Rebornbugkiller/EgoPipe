#!/usr/bin/env python3
"""只读比较两波已提交几何产物；报告不包含源路径、会话名或逐样本清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

STAGES = ("calibration", "camera", "hands")
CORE = {
    "timestamps_s",
    "positions",
    "rotations",
    "valid",
    "segment_ids",
    "joints_camera",
    "wrist_rotations_camera",
    "inferred",
    "schema_version",
    "kind",
    "scale_status",
    "scale_id",
}
EXTRAS = {
    "invalid_reason",
    "detector_processed",
    "detection_max_score",
    "detection_threshold",
    "max_projection_rmse_px",
    "raw_keypoints_2d_crop",
    "crop_center",
    "crop_size",
    "raw_joints_canonical",
    "raw_mano_global_orient",
    "raw_mano_hand_pose",
    "raw_mano_betas",
    "raw_crop_camera",
    "translation_camera",
    "projection_rmse_px",
    "detection_score",
    "detection_count",
    "box_xyxy",
    "identity_policy",
    "left_wrist_basis",
    "raw_mano_convention",
    "temporal_tracking_applied",
    "raw_droid_twc_xyzw",
    "tracking_confidence_available",
    "inference_intrinsics_fx_fy_cx_cy",
    "inference_image_size_hw",
    "world_origin_frame_indices",
}
CALIBRATION_FIELDS = {
    "source",
    "ingestion",
    "camera.width",
    "camera.height",
    "camera.fx",
    "camera.fy",
    "camera.cx",
    "camera.cy",
    "camera.distortion_model",
    "camera.distortion",
    "diagnostics.sample_frame_indices",
    "diagnostics.shared_intrinsics",
    "diagnostics.method",
    "diagnostics.camera_model",
    "diagnostics.focal_uncertainty",
    "diagnostics.roll_uncertainty",
    "diagnostics.pitch_uncertainty",
}
NOTE = (
    "只比较成功提交且文件大小和 SHA256 校验通过的同源任务；运行中、失败和未配对任务分开计数。"
    "原始手模型预测与标定后手坐标、相机轨迹、内参分别报告。独立 GPU 推理与 SLAM 可能不逐位相同；"
    "数值一致性不是标注精度评测。没有执行推理，也没有读取源视频或下载源路径清单。"
)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("JSON 对象格式错误")
    return value


def task_identity(record: dict) -> tuple | None:
    task = record.get("task", {})
    stage, sid = task.get("stage"), task.get("session_id")
    if stage not in STAGES or not isinstance(sid, str) or not sid:
        return None
    inputs = task.get("inputs", {})
    start, end = inputs.get("frame_start", 0), inputs.get("frame_end")
    if stage == "hands" and (
        not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start
    ):
        return None
    return sid, stage, start, end


def collect(output: Path) -> tuple[dict, dict]:
    """success.json 是提交点；不把中断后仍 running 的镜像算成失败。"""
    counters = {stage: Counter() for stage in (*STAGES, "unclassified")}
    records = defaultdict(list)
    attempts = {}
    for path in sorted((output / "tasks").glob("*/*/attempts/*/state.json")):
        try:
            row = read_json(path)
            identity = task_identity(row)
            if identity:
                attempts[(row.get("task_key"), row.get("attempt_id"))] = row
        except (OSError, ValueError, TypeError):
            counters["unclassified"]["unreadable_ledger_files"] += 1
    for path in sorted((output / "tasks").glob("*/*/success.json")):
        try:
            row = read_json(path)
            identity = task_identity(row)
            if identity and row.get("status") == "succeeded":
                # 不输出该内部路径；重定位时只允许访问本提交目录的产物。
                row["_task_directory"] = path.parent
                records[identity].append(row)
                attempts[(row.get("task_key"), row.get("attempt_id"))] = row
        except (OSError, ValueError, TypeError):
            counters["unclassified"]["unreadable_commit_files"] += 1
    for row in attempts.values():
        stage = row["task"]["stage"]
        status = row.get("status")
        label = status if status in {"running", "succeeded", "failed"} else "other"
        counters[stage][f"attempts_{label}"] += 1
    selected = {}
    for identity, rows in records.items():
        stage = identity[1]
        counters[stage]["committed_tasks"] += len(rows)
        if len(rows) != 1:
            counters[stage]["ambiguous_task_spans"] += 1
        else:
            selected[identity] = rows[0]
    return selected, {stage: dict(counts) for stage, counts in counters.items()}


def artifact_file(record: dict, stage: str) -> Path:
    """即使账本复制过，也只能在该尝试的 output 下找产物。"""
    entry = record["artifacts"][stage]
    attempt = record["attempt_id"]
    if not isinstance(attempt, str) or Path(attempt).name != attempt:
        raise ValueError("尝试身份无效")
    directory = (record["_task_directory"] / "attempts" / attempt / "output").resolve()
    raw = Path(entry["path"])
    if raw.is_file() and raw.resolve().is_relative_to(directory):
        path = raw.resolve()
    else:
        path = (directory / raw.name).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("成功产物缺失或不属于提交尝试")
    if path.stat().st_size != entry["size_bytes"]:
        raise ValueError("成功产物大小不匹配")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError("成功产物内容校验失败")
    return path


def compare_array(left: np.ndarray, right: np.ndarray, chunk_elements: int = 1_000_000) -> dict:
    """分块临时数组，NaN 成对相等，数值误差只在两边有限的位置计算。"""
    a, b = np.asarray(left), np.asarray(right)
    result = {
        "pairs": 1,
        "shape_mismatch_pairs": int(a.shape != b.shape),
        "dtype_mismatch_pairs": int(a.dtype != b.dtype),
        "exact_equal_pairs": 0,
        "baseline_elements": int(a.size),
        "candidate_elements": int(b.size),
        "compared_elements": 0,
        "unequal_elements": 0,
        "nan_mask_mismatches": 0,
        "nonfinite_mask_mismatches": 0,
        "jointly_finite_elements": 0,
        "max_abs_difference": None,
        "shape_dtype_pair_counts": {f"{a.dtype.name}:{list(a.shape)} -> {b.dtype.name}:{list(b.shape)}": 1},
    }
    if a.shape != b.shape:
        return result
    if a.dtype.hasobject or b.dtype.hasobject:
        raise ValueError("不允许对象数组")
    numeric = a.dtype.kind in "biuf" and b.dtype.kind in "biuf"
    af, bf = a.reshape(-1), b.reshape(-1)
    for start in range(0, a.size, chunk_elements):
        x, y = af[start : start + chunk_elements], bf[start : start + chunk_elements]
        if numeric:
            nan_x, nan_y = np.isnan(x), np.isnan(y)
            same = (x == y) | (nan_x & nan_y)
            finite_x, finite_y = np.isfinite(x), np.isfinite(y)
            both = finite_x & finite_y
            result["nan_mask_mismatches"] += int(np.count_nonzero(nan_x != nan_y))
            result["nonfinite_mask_mismatches"] += int(np.count_nonzero(finite_x != finite_y))
            result["jointly_finite_elements"] += int(both.sum())
            if np.any(both):
                delta = np.abs(x[both].astype(np.float64) - y[both].astype(np.float64))
                maximum = float(delta.max())
                result["max_abs_difference"] = max(result["max_abs_difference"] or 0, maximum)
        else:
            same = x == y
        result["unequal_elements"] += int(np.count_nonzero(~same))
        result["compared_elements"] += int(x.size)
    result["exact_equal_pairs"] = int(not result["unequal_elements"] and a.dtype == b.dtype)
    return result


def merge_stats(target: dict, source: dict) -> None:
    for key, value in source.items():
        if key == "shape_dtype_pair_counts":
            counts = target.setdefault(key, {})
            for signature, count in value.items():
                counts[signature] = counts.get(signature, 0) + count
        elif key == "max_abs_difference":
            if value is not None:
                target[key] = max(target.get(key) or 0, value)
            else:
                target.setdefault(key, None)
        else:
            target[key] = target.get(key, 0) + value


def field_label(stage: str, key: str) -> str:
    if stage == "calibration":
        return key if key in CALIBRATION_FIELDS else "other_json_fields"
    return key if key in CORE or key in {"extra/" + name for name in EXTRAS} else "other_array_fields"


def field_group(stage: str, key: str) -> str:
    if stage != "hands":
        return stage
    if key in {"extra/invalid_reason", "extra/max_projection_rmse_px"}:
        return "hands_diagnostics"
    if key.startswith("extra/raw_") and key != "extra/raw_mano_convention":
        return "hands_raw_prediction"
    if key in {"timestamps_s", "valid", "inferred"}:
        return "hands_timeline_and_masks"
    if key in {"extra/detection_count", "extra/detection_score", "extra/box_xyxy",
               "extra/detection_max_score", "extra/detector_processed", "extra/detection_threshold",
               "extra/crop_center", "extra/crop_size"}:
        return "hands_detection"
    if key in {
        "joints_camera",
        "wrist_rotations_camera",
        "extra/translation_camera",
        "extra/projection_rmse_px",
    }:
        return "hands_calibrated_geometry"
    return "hands_metadata"


def flatten_json(value: dict, prefix: str = "") -> dict:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten_json(item, name))
        elif item is None:
            result[name] = np.array("<json-null>")
        else:
            result[name] = np.asarray(item)
    return result


def compare_files(stage: str, left: Path, right: Path) -> tuple[dict, bool]:
    a = flatten_json(read_json(left)) if stage == "calibration" else np.load(left, allow_pickle=False)
    b = flatten_json(read_json(right)) if stage == "calibration" else np.load(right, allow_pickle=False)
    fields, exact = {}, True
    try:
        for key in sorted(set(a) | set(b)):
            label = field_group(stage, key) + ":" + field_label(stage, key)
            target = fields.setdefault(label, {})
            if key not in a or key not in b:
                merge_stats(
                    target,
                    {
                        "missing_baseline_pairs": int(key not in a),
                        "missing_candidate_pairs": int(key not in b),
                    },
                )
                exact = False
                continue
            stats = compare_array(a[key], b[key])
            merge_stats(target, stats)
            exact &= bool(stats["exact_equal_pairs"])
        return fields, exact
    finally:
        if stage != "calibration":
            a.close()
            b.close()


def build_comparison(baseline_output: Path, candidate_output: Path) -> dict:
    baseline, baseline_counts = collect(baseline_output)
    candidate, candidate_counts = collect(candidate_output)
    result = {
        "schema_version": 1,
        "note": NOTE,
        "baseline_ledger": baseline_counts,
        "candidate_ledger": candidate_counts,
        "stages": {stage: dict(Counter()) for stage in STAGES},
        "fields": {},
    }
    seen_sessions = {stage: set() for stage in STAGES}
    paired_timing = defaultdict(lambda: {"baseline": [], "candidate": []})
    for identity in sorted(set(baseline) | set(candidate), key=repr):
        stage = identity[1]
        counts = result["stages"][stage]
        a, b = baseline.get(identity), candidate.get(identity)
        if a is None or b is None:
            label = "candidate_only_successes" if a is None else "baseline_only_successes"
            counts[label] = counts.get(label, 0) + 1
            continue
        af = a["task"].get("inputs", {}).get("fingerprints", {}).get("video_path")
        bf = b["task"].get("inputs", {}).get("fingerprints", {}).get("video_path")
        if not af or not bf or af != bf:
            counts["unverified_or_different_source_pairs"] = (
                counts.get("unverified_or_different_source_pairs", 0) + 1
            )
            continue
        try:
            fields, exact = compare_files(stage, artifact_file(a, stage), artifact_file(b, stage))
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            counts["artifact_validation_or_read_errors"] = (
                counts.get("artifact_validation_or_read_errors", 0) + 1
            )
            continue
        counts["compared_task_pairs"] = counts.get("compared_task_pairs", 0) + 1
        counts["all_fields_exact_pairs"] = counts.get("all_fields_exact_pairs", 0) + int(exact)
        seen_sessions[stage].add(identity[0])
        if stage == "hands":
            duration_a, duration_b = a.get("elapsed_s"), b.get("elapsed_s")
            if all(
                isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                for value in (duration_a, duration_b)
            ):
                frames = identity[3] - identity[2]
                bucket = (
                    "full_3600_frames"
                    if frames == 3600
                    else "short_tail_under3600"
                    if frames < 3600
                    else "other_sizes"
                )
                for group in ("all", bucket):
                    paired_timing[group]["baseline"].append(float(duration_a))
                    paired_timing[group]["candidate"].append(float(duration_b))
            else:
                counts["missing_pair_timing"] = counts.get("missing_pair_timing", 0) + 1
        for label, stats in fields.items():
            merge_stats(result["fields"].setdefault(label, {}), stats)
    for stage in STAGES:
        result["stages"][stage]["compared_unique_sessions"] = len(seen_sessions[stage])
    result["paired_hands_worker_seconds"] = {}
    for group, durations in paired_timing.items():
        a, b = durations["baseline"], durations["candidate"]
        result["paired_hands_worker_seconds"][group] = {
            "pairs": len(a),
            "baseline_sum": sum(a),
            "candidate_sum": sum(b),
            "baseline_median": median(a),
            "candidate_median": median(b),
            "baseline_sum_div_candidate_sum": sum(a) / sum(b) if sum(b) else None,
            "note": "成功任务的 worker 墙钟和，包含加载与准备；并行任务的和不是端到端墙钟或 GPU 核函数时间。",
        }
    return result


def markdown(result: dict) -> str:
    lines = ["# 同样本几何输出对比", "", result["note"], "", "## 成功任务配对", ""]
    lines += [
        "| 阶段 | 已比较任务对 | 数值及类型全相同 | 唯一会话数 | 仅基线成功 | 仅候选成功 | 无法比较 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, row in result["stages"].items():
        missing = row.get("unverified_or_different_source_pairs", 0) + row.get(
            "artifact_validation_or_read_errors", 0
        )
        lines.append(
            f"| {stage} | {row.get('compared_task_pairs', 0)} | {row.get('all_fields_exact_pairs', 0)} | {row['compared_unique_sessions']} | {row.get('baseline_only_successes', 0)} | {row.get('candidate_only_successes', 0)} | {missing} |"
        )
    lines += [
        "",
        "## 相同手块的计算成本",
        "",
        "以下为成功任务 worker 墙钟和，包含加载、解码和 CPU/GPU 处理。并行任务的和不是端到端墙钟，也不是纯 GPU 时间。",
        "",
        "| 分组 | 对数 | 基线合计秒 | 候选合计秒 | 基线中位秒 | 候选中位秒 | 合计比值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, row in result["paired_hands_worker_seconds"].items():
        ratio = row["baseline_sum_div_candidate_sum"]
        ratio_text = "—" if ratio is None else f"{ratio:.4f}"
        lines.append(
            f"| {group} | {row['pairs']} | {row['baseline_sum']:.3f} | {row['candidate_sum']:.3f} | {row['baseline_median']:.3f} | {row['candidate_median']:.3f} | {ratio_text} |"
        )
    lines += [
        "",
        "## 字段聚合",
        "",
        "最大差异只统计两边都为有限数值的位置；NaN/Inf 与有效性差异单独统计。空值不是误差为零。",
        "",
        "| 字段 | 对数 | 完全相同对数 | 形状/类型不同 | 缺失 | 不同元素 | NaN掩码差异 | 最大绝对差异 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in sorted(result["fields"].items()):
        max_delta = row.get("max_abs_difference")
        maximum = "—" if max_delta is None else f"{max_delta:.9g}"
        lines.append(
            f"| {key} | {row.get('pairs', 0)} | {row.get('exact_equal_pairs', 0)} | {row.get('shape_mismatch_pairs', 0)}/{row.get('dtype_mismatch_pairs', 0)} | {row.get('missing_baseline_pairs', 0) + row.get('missing_candidate_pairs', 0)} | {row.get('unequal_elements', 0)} | {row.get('nan_mask_mismatches', 0)} | {maximum} |"
        )
    lines += [
        "",
        "运行中与失败尝试数见聚合 JSON，未完成不计失败。本报告不做坐标对齐、插值、阈值放宽或精度达标判定。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-output", required=True, type=Path)
    parser.add_argument("--candidate-output", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args()
    if not all((path / "tasks").is_dir() for path in (args.baseline_output, args.candidate_output)):
        parser.error("两个输入都必须是包含 tasks/ 的波次 output 目录")
    result = build_comparison(args.baseline_output, args.candidate_output)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "geometry-comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (args.report_dir / "SUMMARY.md").write_text(markdown(result))
    print(json.dumps(result["stages"], ensure_ascii=False))


if __name__ == "__main__":
    main()
