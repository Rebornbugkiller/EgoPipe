#!/usr/bin/env python3
"""归因手部失效和分段；所有抖动指标都是 high_frequency_proxy，不是真值精度。

``detection_score`` 是框置信度，不是三维点置信度；``projection_rmse_px`` 是
模型自洽残差，不是对外部真值的误差；``is_ground_truth`` 永远为 false。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ego_pipeline.geometry import load_hand_track
from ego_pipeline.hand_diagnostics import REASON_LABELS, failure_reasons


def quantiles(values):
    a = np.asarray(values, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    return {"count": int(a.size), "p50": float(np.percentile(a, 50)) if a.size else None,
            "p95": float(np.percentile(a, 95)) if a.size else None,
            "max": float(np.max(a)) if a.size else None}


def segments(track, hand, mode):
    valid = np.flatnonzero(track.valid[:, hand])
    if not len(valid):
        return []
    inferred = track.inferred[:, hand]
    breaks = np.asarray(track.extras.get("hand_temporal_break_before", np.zeros_like(track.valid)))
    breaks = breaks[:, hand] if breaks.ndim == 2 else breaks
    split = np.diff(valid) != 1
    if mode in {"pts", "inferred", "actual"}:
        split |= np.diff(track.timestamps_s[valid]) > 0.1
    if mode in {"inferred", "actual"}:
        split |= inferred[valid[1:]] != inferred[valid[:-1]]
    if mode == "actual":
        split |= breaks[valid[1:]]
    return np.split(valid, np.flatnonzero(split) + 1)


def _step(values, indices, hand):
    """相邻帧号之间的一阶位移中位；跨段/跨缺口的跳变不计入。

    腕点是 (T,2,21,3) 的关节 0，取 [:,:,0]；用 [:,:,:3] 会取到前三个关节。
    """
    ordered = np.asarray(sorted(indices))
    if len(ordered) < 2:
        return None
    left, right = ordered[:-1], ordered[1:]
    adjacent = right == left + 1
    if not adjacent.any():
        return None
    return float(np.median(np.linalg.norm(
        values[right[adjacent], hand, 0] - values[left[adjacent], hand, 0], axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-projection-rmse-px", type=float, default=25.0)
    args = parser.parse_args()
    track = load_hand_track(args.hands)
    reasons, source = failure_reasons(track, args.max_projection_rmse_px)
    n = len(track.timestamps_s)
    histogram = {}
    for side, hand in (("left", 0), ("right", 1)):
        counts = Counter(int(x) for x in reasons[:, hand])
        total = n
        histogram[side] = {REASON_LABELS[k]: {"code": k, "frames": counts.get(k, 0),
                                              "ratio": counts.get(k, 0) / total if total else 0}
                           for k in sorted(REASON_LABELS)}

    gaps = {}
    for side, hand in (("left", 0), ("right", 1)):
        bad = ~track.valid[:, hand]
        bad_ids = np.flatnonzero(bad)
        runs = [len(x) for x in np.split(bad_ids, np.flatnonzero(np.diff(bad_ids) != 1) + 1)] if bad.any() else []
        durations = [float(track.timestamps_s[x[-1]] - track.timestamps_s[x[0]]) if len(x) > 1 else float(np.median(np.diff(track.timestamps_s))) for x in np.split(bad_ids, np.flatnonzero(np.diff(bad_ids) != 1) + 1)] if bad.any() else []
        gaps[side] = {"gap_length_histogram": dict(sorted(Counter(runs).items())),
                      "gap_count": len(runs), "max_gap_frames": max(runs, default=0),
                      "max_gap_s": max(durations, default=0.0)}

    split_report = {}
    for side, hand in (("left", 0), ("right", 1)):
        values = {mode: len(segments(track, hand, mode)) for mode in ("valid", "pts", "inferred", "actual")}
        split_report[side] = {**values, "inferred_toggle_penalty": values["inferred"] - values["pts"],
                              "actual_segment_count": values["actual"]}

    # 分段耦合一律是比值：平滑后一阶位移/原始同位置位移，或跨缺口每帧位移/段内步长。
    # 不是帧数占比——占比不能说明缺口是否制造跳变，缺参考时写 null，不拿占比冒充保留比。
    # 腕点是 (T,2,21,3) 的关节 0（[:, :, 0]），不是 [:3]（那会取到前三个关节）。
    filtered = None
    try:
        from ego_pipeline.hand_temporal import filter_hand_track

        filtered = filter_hand_track(track, {"method": "local_poly", "window_s": 0.12,
                                            "polynomial_order": 2, "max_gap_s": 0.1})
    except Exception:
        filtered = None

    def retention(indices, hand):
        ordered = sorted(indices)
        if filtered is None or len(ordered) < 3:
            return None
        after = _step(filtered.joints_camera, ordered, hand)
        before = _step(track.joints_camera, ordered, hand)
        return float(after / before) if after is not None and before else None

    coupling = {}
    for side, hand in (("left", 0), ("right", 1)):
        seg = segments(track, hand, "actual")
        edge_ids = [i for x in seg for i in list(x[:3]) + list(x[-3:])]
        core_ids = [i for x in seg for i in x[3:-3]]
        core_step = _step(track.joints_camera, core_ids, hand)
        first_pairs = [x for x in seg if len(x) >= 2]
        first_step = (float(np.median(np.linalg.norm(
            np.stack([track.joints_camera[x[1], hand, 0] - track.joints_camera[x[0], hand, 0]
                      for x in first_pairs]), axis=1))) if first_pairs else None)
        spans = []
        for previous, following in zip(seg, seg[1:]):
            gap_frames = int(following[0] - previous[-1] - 1)
            if gap_frames <= 0 or not core_step:
                continue
            span = float(np.linalg.norm(track.joints_camera[following[0], hand, 0]
                                        - track.joints_camera[previous[-1], hand, 0]))
            spans.append(span / gap_frames / core_step)
        coupling[side] = {
            "segment_edge_retention": retention(edge_ids, hand),
            "segment_core_retention": retention(core_ids, hand),
            "segment_first_pair_ratio": (first_step / core_step if first_step is not None and core_step else None),
            "gap_span_per_frame_ratio": float(np.median(spans)) if spans else None,
            "core_step_median": core_step,
            "filtered_reference": "local_poly 0.12s（本脚本自算，非产物）" if filtered is not None else None,
        }

    detection = track.extras.get("detection_score")
    threshold = track.extras.get("detection_threshold")
    threshold_headroom = {}
    if detection is not None:
        for side, hand in (("left", 0), ("right", 1)):
            score = detection[:, hand]
            base = float(np.asarray(threshold).reshape(-1)[0]) if threshold is not None else None
            threshold_headroom[side] = {"base_threshold": base,
                                        "frames_below_0_1": int(np.isfinite(score).sum() and np.sum(score < 0.1)),
                                        "frames_below_0_2": int(np.sum(score < 0.2)),
                                        "frames_below_0_3": int(np.sum(score < 0.3))}
    else:
        threshold_headroom = {"source": "unavailable"}

    counts = track.extras.get("detection_count")
    ambiguous = {side: {"ambiguous_frame_count": int(np.sum(counts[:, hand] > 1)),
                        "ambiguous_rate": float(np.mean(counts[:, hand] > 1))}
                 for side, hand in (("left", 0), ("right", 1))} if counts is not None else {"source": "unavailable"}
    sensitivity = {"status": "unavailable_missing_raw_keypoints_or_crop_fields", "gating_flips": None,
                   "flip_margin_px": None}
    required = {"raw_joints_canonical", "raw_keypoints_2d_crop", "crop_center", "crop_size"}
    if required <= set(track.extras) and args.calibration:
        sensitivity = {"status": "computed", "gating_flips": {}, "flip_margin_px": {}}
        camera = json.loads(args.calibration.read_text())["camera"]
        # 几何重算只用于焦距敏感性；异常输入保持未通过，不改变产物。
        from ego_pipeline.backends.wilor import camera_space_hand
        for factor in (0.98, 0.99, 1.01, 1.02):
            flips = 0
            margins = []
            cam = dict(camera)
            cam["fx"] *= factor
            cam["fy"] *= factor
            for i in range(n):
                for h in range(2):
                    try:
                        _, _, _, rmse = camera_space_hand(track.extras["raw_joints_canonical"][i, h], track.extras["raw_keypoints_2d_crop"][i, h], np.eye(3), track.extras["crop_center"][i, h], float(track.extras["crop_size"][i, h]), h == 1, cam)
                    except Exception:
                        continue
                    old = track.extras.get("projection_rmse_px", np.full((n, 2), np.nan))[i, h]
                    if np.isfinite(old) and (old <= args.max_projection_rmse_px) != (rmse <= args.max_projection_rmse_px):
                        flips += 1
                    if np.isfinite(rmse):
                        margins.append(abs(args.max_projection_rmse_px - rmse))
            sensitivity["gating_flips"][f"fx_{factor:.2f}"] = flips
            sensitivity["flip_margin_px"][f"fx_{factor:.2f}"] = quantiles(margins)

    report = {"schema_version": "ego.hand-failure-attribution.v1", "is_ground_truth": False,
              "source": source, "hands": str(args.hands.name), "frame_count": n,
              "failure_reason_histogram": histogram, "gaps": gaps, "segmentation": split_report,
              "coupling": coupling, "threshold_headroom_frames": threshold_headroom,
              "ambiguous_detection": ambiguous, "intrinsics_sensitivity": sensitivity,
              "unresolved_frames": int(np.sum(reasons < 0)),
              "high_frequency_proxy": "本脚本不计算精度；短时残差仅可作为抖动代理"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "hand-failure-attribution.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 手部失效归因", "",
             f"产物：`{args.hands.name}`，{n} 帧；归因来源：`{source}`；真值评估：`is_ground_truth: false`。", ""]

    lines += ["## 失效原因", ""]
    for side, rows in histogram.items():
        active = {name: item for name, item in rows.items() if item["frames"]}
        lines.append(f"### {side}（有效 {rows['有效']['ratio']:.2%}）")
        lines.extend(f"- {name}：{item['frames']} 帧（{item['ratio']:.2%}）"
                     for name, item in active.items())
        silent = [name for name, item in rows.items() if not item["frames"] and name != "有效"]
        lines.append(f"- 本样本未触发：{'、'.join(silent) if silent else '无'}")
        lines.append("")
    lines += [f"未能归因的帧：{report['unresolved_frames']}。", ""]

    lines += ["## 缺口", ""]
    for side, item in gaps.items():
        lines.append(f"- {side}：{item['gap_count']} 个缺口，长度分布 {item['gap_length_histogram']}，"
                     f"最长 {item['max_gap_frames']} 帧 / {item['max_gap_s']:.3f} 秒")
    lines.append("")

    lines += ["## 分段与补帧代价", "",
              "`inferred_toggle_penalty` = 补帧并标 `inferred=True` 相比不补会多出的分段数；"
              "大于 0 说明补帧必须配套允许跨越，否则比不补更碎。", ""]
    for side, item in split_report.items():
        lines.append(f"- {side}：只用 valid 断段 {item['valid']}，加 PTS 缺口 {item['pts']}，"
                     f"加 inferred 切换 {item['inferred']}，实际 {item['actual']}；"
                     f"inferred_toggle_penalty = {item['inferred_toggle_penalty']}")
    lines.append("")

    lines += ["## 缺口是否制造新跳变", "",
              "边界保留比与段内保留比都是「平滑后一阶位移 / 原始同位置位移」；"
              "`segment_first_pair_ratio` 与 `gap_span_per_frame_ratio` 以段内步长为 1。", ""]
    for side, item in coupling.items():
        if item["segment_core_retention"] is None:
            lines.append(f"- {side}：无过滤参考（产物已滤过），不计算保留比")
            continue
        edge, core = item["segment_edge_retention"], item["segment_core_retention"]
        verdict = ("边界未被滤得更差" if edge is not None and core is not None and edge >= core
                   else "边界被滤得更狠（表现为手到缺口处变僵）")
        span = item["gap_span_per_frame_ratio"]
        lines.append(f"- {side}：边界保留比 {edge:.3f}、段内保留比 {core:.3f} → {verdict}；"
                     f"段首跳变/段内步长 {item['segment_first_pair_ratio']:.3f}，"
                     f"跨缺口每帧位移/段内步长 {f'{span:.3f}' if span is not None else '无缺口'}")
    lines.append("")

    lines += ["## 结论边界", "",
              "`detection_score` 是框置信度，不是三维点置信度；`projection_rmse_px` 是模型自洽残差，"
              "不是对外部真值的误差。本报告的 high_frequency_proxy 是抖动代理，不是精度或 accuracy；"
              "缺口是否制造跳变的结论只对本样本成立，不外推。", ""]
    (args.output / "HAND-FAILURE-ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"source": source, "unresolved_frames": report["unresolved_frames"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
