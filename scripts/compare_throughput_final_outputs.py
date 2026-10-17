#!/usr/bin/env python3
"""只读核验完整去抖轨迹和57D最终产物，只输出不含私有身份的聚合结果。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from compare_overnight_geometry import compare_array, merge_stats
from summarize_throughput import Ledger, sample_info, stage_of

from ego_pipeline.geometry import export_57d, load_camera_track, load_hand_track

LABEL_FIELDS = (
    "timestamps_s", "features_57d", "valid", "feature_valid", "hand_inferred", "segment_ids",
    "world_origin_frame_indices", "world_valid", "world_joints", "scale_compatible",
    "camera_scale_status", "camera_scale_id", "hand_scale_status", "hand_scale_id", "world_unit",
    "schema_version",
)
TEMPORAL_FIELDS = (
    "timestamps_s", "joints_camera", "wrist_rotations_camera", "valid", "inferred",
    "schema_version", "kind", "scale_status", "scale_id",
)
TEMPORAL_OPTIONAL_FIELDS = (
    "extra/hand_temporal_applied", "extra/hand_temporal_config_json", "extra/hand_temporal_version",
    "extra/hand_temporal_segment_ids", "extra/hand_temporal_depth_fallback",
    "extra/hand_temporal_geometry_constraint", "extra/hand_temporal_observation_policy",
)
READ_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile)
NOTE = (
    "仅按export记录的视频内容指纹配对；success.json、文件大小、SHA256和全部上游提交均核验。"
    "每侧另从已提交的相机和整会话hand_temporal重建57D，检查已导出labels是否与其上游一致。"
    "重建一致只能排除该导出映射发生变化或损坏，不能证明上游模型、去抖或标注精度正确。"
    "两版最终数组差异不是精度误差；相机仍可能为relative，未经对齐的轨迹不解释为米制误差。"
    "只读取账本与产物，不读取原视频，不调用模型；报告不包含源路径、指纹或会话名。"
)


def compare_fields(left, right, names: tuple[str, ...]) -> tuple[dict, bool]:
    """字段名来自固定白名单；数组内容和任意metadata值都不写入报告。"""
    fields, exact = {}, True
    for name in names:
        if name not in left or name not in right:
            fields[name] = {
                "missing_baseline_pairs": int(name not in left),
                "missing_candidate_pairs": int(name not in right),
            }
            exact = False
            continue
        stats = compare_array(left[name], right[name])
        fields[name] = stats
        exact = exact and bool(stats["exact_equal_pairs"])
    return fields, exact


def merge_fields(target: dict, source: dict) -> None:
    for name, stats in source.items():
        merge_stats(target.setdefault(name, {}), stats)


def temporal_names(left, right) -> tuple[str, ...]:
    return TEMPORAL_FIELDS + tuple(
        name for name in TEMPORAL_OPTIONAL_FIELDS if name in left or name in right
    )


def artifact(row: dict, name: str) -> Path:
    # 调用方已用Ledger.graph核验归属、大小及内容摘要。
    return Path(row["artifacts"][name]["path"]).resolve()


def export_evidence(row: dict, graph: list[dict], info: dict) -> dict:
    """补核temporal引用；不接受graph里有正确产物但export实际指向另一个文件。"""
    temporal = [entry for entry in graph if stage_of(entry) == "hand_temporal"]
    camera = [entry for entry in graph if stage_of(entry) == "camera"]
    index = [entry for entry in graph if stage_of(entry) == "index"]
    if len(temporal) != 1 or len(camera) != 1 or len(index) != 1:
        raise ValueError("required_upstream_count")
    inputs = row["task"]["inputs"]
    temporal_path = artifact(temporal[0], "hands")
    if (temporal[0]["task_key"] not in row["task"]["upstream"].values()
            or Path(inputs["hand_temporal_path"]).resolve() != temporal_path):
        raise ValueError("temporal_reference")
    if "hand_temporal_provenance_path" in inputs:
        if Path(inputs["hand_temporal_provenance_path"]).resolve() != artifact(temporal[0], "provenance"):
            raise ValueError("temporal_provenance_reference")
    return {
        "labels": artifact(row, "labels"),
        "temporal": temporal_path,
        "camera": artifact(camera[0], "camera"),
        "index": artifact(index[0], "index"),
        "frames": info["frames"],
    }


def check_reconstruction(paths: dict) -> tuple[dict, bool, dict, bool, int]:
    camera = load_camera_track(paths["camera"])
    hands = load_hand_track(paths["temporal"])
    times = np.asarray(json.loads(paths["index"].read_text())["timestamps_s"], dtype=np.float64)
    if len(times) != paths["frames"]:
        raise ValueError("index_frame_count")
    timelines, timeline_exact = compare_fields(
        {"camera": times, "hand_temporal": times},
        {"camera": camera.timestamps_s, "hand_temporal": hands.timestamps_s},
        ("camera", "hand_temporal"),
    )
    rebuilt = export_57d(camera, hands)
    with np.load(paths["labels"], allow_pickle=False) as labels:
        # 检查全部export_57d字段，包括世界系禁用标记，避免只看57列数值。
        fields, exact = compare_fields(rebuilt, labels, LABEL_FIELDS)
        unknown_fields = len(set(labels.files) - set(LABEL_FIELDS))
    return fields, exact and not unknown_fields, timelines, timeline_exact, unknown_fields


def collect(outputs: list[Path]) -> tuple[dict, dict]:
    warnings, counts, rejected = Counter(), Counter(), Counter()
    candidates = defaultdict(list)
    reconstruction_fields, timeline_fields = {}, {}
    seen_roots = set()
    for output in outputs:
        output = output.resolve()
        if output in seen_roots:
            counts["duplicate_output_arguments_ignored"] += 1
            continue
        seen_roots.add(output)
        counts["output_roots"] += 1
        if not (output / "tasks").is_dir():
            rejected["missing_tasks_directory"] += 1
            continue
        ledger = Ledger(output, warnings)
        for key, row in sorted(ledger.commits.items()):
            if stage_of(row) != "export":
                continue
            counts["committed_exports"] += 1
            graph, issue = ledger.graph(key)
            if issue:
                rejected[issue] += 1
                continue
            info, issue = sample_info(row, graph, warnings)
            if issue:
                rejected[issue] += 1
                continue
            counts["verified_export_graphs"] += 1
            try:
                paths = export_evidence(row, graph, info)
            except READ_ERRORS:
                rejected["invalid_temporal_or_final_artifact_reference"] += 1
                continue
            candidates[info["identity"]].append(paths)
        counts["artifact_files_verified"] += sum(ledger.file_evidence.values())
        counts["artifact_bytes_verified"] += ledger.verified_bytes
    selected = {}
    for identity, items in sorted(candidates.items()):
        if len(items) != 1:
            counts["ambiguous_content_identities"] += 1
            rejected["ambiguous_content_exports"] += len(items)
            continue
        paths = items[0]
        try:
            fields, exact, timelines, timeline_exact, unknown_fields = check_reconstruction(paths)
        except READ_ERRORS:
            rejected["unreadable_or_invalid_final_geometry"] += 1
            continue
        merge_fields(reconstruction_fields, fields)
        merge_fields(timeline_fields, timelines)
        counts["reconstruction_checked_exports"] += 1
        counts["reconstruction_exact_exports"] += int(exact)
        counts["reconstruction_mismatched_exports"] += int(not exact)
        counts["index_timeline_exact_exports"] += int(timeline_exact)
        counts["index_timeline_mismatched_exports"] += int(not timeline_exact)
        counts["unexpected_label_fields"] += unknown_fields
        selected[identity] = paths
    counts["comparable_exports"] = len(selected)
    return selected, {
        "counts": dict(counts), "rejected": dict(rejected), "warnings": dict(warnings),
        "reconstruction_fields": reconstruction_fields, "index_timeline_fields": timeline_fields,
    }


def build_summary(baseline_output: Path, candidate_outputs: list[Path]) -> dict:
    baseline, baseline_audit = collect([baseline_output])
    candidate, candidate_audit = collect(candidate_outputs)
    shared = set(baseline) & set(candidate)
    counts = {
        "paired_content_exports": len(shared),
        "baseline_only_exports": len(set(baseline) - shared),
        "candidate_only_exports": len(set(candidate) - shared),
        "labels_exact_pairs": 0,
        "temporal_exact_pairs": 0,
        "unreadable_pairs": 0,
    }
    label_fields, temporal_fields = {}, {}
    for identity in sorted(shared):
        try:
            with np.load(baseline[identity]["labels"], allow_pickle=False) as left, np.load(
                candidate[identity]["labels"], allow_pickle=False
            ) as right:
                labels, labels_exact = compare_fields(left, right, LABEL_FIELDS)
            with np.load(baseline[identity]["temporal"], allow_pickle=False) as left, np.load(
                candidate[identity]["temporal"], allow_pickle=False
            ) as right:
                temporal, temporal_exact = compare_fields(left, right, temporal_names(left, right))
        except READ_ERRORS:
            counts["unreadable_pairs"] += 1
            continue
        merge_fields(label_fields, labels)
        merge_fields(temporal_fields, temporal)
        counts["labels_exact_pairs"] += int(labels_exact)
        counts["temporal_exact_pairs"] += int(temporal_exact)
    # 跨版本模型数值变化不视为审计工具失败；提交/上游一致性问题必须显式失败。
    integrity_ok = bool(shared) and not counts["unreadable_pairs"] and all(
        not audit["rejected"] and not audit["warnings"]
        and not audit["counts"].get("reconstruction_mismatched_exports", 0)
        and not audit["counts"].get("index_timeline_mismatched_exports", 0)
        for audit in (baseline_audit, candidate_audit)
    )
    return {
        "note": NOTE, "integrity_ok": integrity_ok,
        "baseline": baseline_audit, "candidate": candidate_audit,
        "comparison": {"counts": counts, "labels_fields": label_fields, "temporal_fields": temporal_fields},
    }


def field_table(fields: dict) -> list[str]:
    lines = [
        "|字段|比较对数|完全相同|形状/类型不同|缺失|不同元素|NaN掩码差异|最大绝对差异|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in sorted(fields.items()):
        maximum = item.get("max_abs_difference")
        delta = "—" if maximum is None else f"{maximum:.9g}"
        missing = item.get("missing_baseline_pairs", 0) + item.get("missing_candidate_pairs", 0)
        lines.append(
            f"|{name}|{item.get('pairs', 0)}|{item.get('exact_equal_pairs', 0)}|"
            f"{item.get('shape_mismatch_pairs', 0)}/{item.get('dtype_mismatch_pairs', 0)}|{missing}|"
            f"{item.get('unequal_elements', 0)}|{item.get('nan_mask_mismatches', 0)}|{delta}|"
        )
    return lines


def markdown(summary: dict) -> str:
    counts = summary["comparison"]["counts"]
    lines = [
        "# 完整去抖与最终57D产物审计", "", NOTE, "",
        f"提交与上游重建一致性检查通过：{summary['integrity_ok']}。这不要求两版模型输出数值相同。", "",
        "|跨版本配对|数量|", "|---|---:|",
        f"|相同视频内容的完整导出|{counts['paired_content_exports']}|",
        f"|仅旧版可比较导出|{counts['baseline_only_exports']}|",
        f"|仅新版可比较导出|{counts['candidate_only_exports']}|",
        f"|全部labels字段完全一致|{counts['labels_exact_pairs']}|",
        f"|去抖轨迹审核字段完全一致|{counts['temporal_exact_pairs']}|",
        f"|无法读取的配对|{counts['unreadable_pairs']}|", "",
    ]
    for side, label in (("baseline", "旧版"), ("candidate", "新版（可含两台）")):
        audit = summary[side]
        number = audit["counts"]
        lines += [
            f"## {label}单侧重建核对", "",
            f"已提交export {number.get('committed_exports', 0)}；全部上游提交通过核验 "
            f"{number.get('verified_export_graphs', 0)}；可比较 {number.get('comparable_exports', 0)}。",
            f"从相机与temporal重建后完全一致 {number.get('reconstruction_exact_exports', 0)} / "
            f"{number.get('reconstruction_checked_exports', 0)}；不一致 "
            f"{number.get('reconstruction_mismatched_exports', 0)}。",
            f"相机和完整temporal与index时间轴一致 {number.get('index_timeline_exact_exports', 0)}；"
            f"不一致 {number.get('index_timeline_mismatched_exports', 0)}。",
            "排除类别与计数：`" + json.dumps(audit["rejected"], sort_keys=True) + "`。",
            "账本警告类别与计数：`" + json.dumps(audit["warnings"], sort_keys=True) + "`。", "",
            "重建值与已保存labels的差异：", "", *field_table(audit["reconstruction_fields"]), "",
        ]
    lines += [
        "## 两版已导出labels差异", "", *field_table(summary["comparison"]["labels_fields"]), "",
        "## 两版完整hand_temporal差异", "", *field_table(summary["comparison"]["temporal_fields"]), "",
        "最大差异仅在两边均有限的位置计算；成对NaN按相同处理，NaN掩码变化单列。"
        "形状与类型计数详见aggregate.json；没有读取原视频或运行模型。", "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-output", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = build_summary(args.baseline_output, args.candidate_output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aggregate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (args.output / "SUMMARY.md").write_text(markdown(summary))
    print(json.dumps({"integrity_ok": summary["integrity_ok"], **summary["comparison"]["counts"]}))
    return 0 if summary["integrity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
