"""不依赖模型的逐帧指标和可追溯事件。距离默认按掌长归一化。"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..geometry import HAND_ORDER
from ..hand_diagnostics import failure_reasons
from ..hand_temporal import PARENTS

METHOD_VERSION = "coordinate-metrics-v4"
METRIC_DEFINITIONS = {
    "bone_length": {"unit": "track_unit", "elements": list(range(1, 21)), "element_kind": "bone"},
    "bone_ratio": {"unit": "ratio", "elements": list(range(1, 21)), "element_kind": "bone"},
    "bone_change": {"unit": "ratio", "elements": list(range(1, 21)), "element_kind": "bone"},
    "bone_ratio_change": {"unit": "ratio", "elements": list(range(1, 21)), "element_kind": "bone"},
    "joint_bend_deg": {"unit": "deg", "elements": list(range(21)), "element_kind": "joint"},
    "finger_residual": {"unit": "palm_length", "elements": list(range(1, 21)), "element_kind": "joint"},
    "wrist_residual": {"unit": "palm_length", "elements": [0], "element_kind": "joint"},
    "rotation_residual_deg": {"unit": "deg", "elements": [0], "element_kind": "hand"},
    "boundary_displacement": {"unit": "palm_length", "elements": [0], "element_kind": "hand"},
    "flow_residual": {"unit": "palm_length_px", "elements": list(range(21)), "element_kind": "joint"},
    "flow_observed_motion": {"unit": "palm_length_px", "elements": list(range(21)), "element_kind": "joint"},
    "flow_projected_motion": {"unit": "palm_length_px", "elements": list(range(21)), "element_kind": "joint"},
}
for _name, _definition in METRIC_DEFINITIONS.items():
    _definition["coordinate_space"] = (
        "image" if _name.startswith("flow_") else "wrist_local" if _name == "finger_residual" else "camera"
    )
    _definition["method_version"] = METHOD_VERSION
    _definition["missing_policy"] = "null_with_reason; never zero-filled"
LABELS = {name: name for name in METRIC_DEFINITIONS}


def metric(hand, name, values, joints=None, missing_reason="not_computable"):
    """保留所有元素；最大值仅为摘要，不是判断。"""
    values = np.atleast_1d(values).astype(float)
    ids = list(joints) if joints is not None else list(range(len(values)))
    definition = METRIC_DEFINITIONS.get(
        name, {"unit": "method_unit", "elements": ids, "element_kind": "joint"}
    )
    elements = definition["elements"]
    by_id = dict(zip(ids, values, strict=True))
    full = [float(by_id[k]) if k in by_id and np.isfinite(by_id[k]) else None for k in elements]
    good = [v for v in full if v is not None]
    hand["metrics"][name] = {
        "values": full,
        "valid": [v is not None for v in full],
        "reasons": [None if v is not None else missing_reason for v in full],
        "element_ids": elements,
        "element_kind": definition["element_kind"],
        "unit": definition["unit"],
        "method_version": METHOD_VERSION,
        "value": max(good) if good else None,
        "joint_indices": [elements[full.index(max(good))]] if good else [],
    }
    if definition["element_kind"] == "bone":
        hand["metrics"][name]["bone_edges"] = [[int(PARENTS[k]), k] for k in elements]


def iter_coordinate_frames(track, cfg, source_offset=0, break_frames=()):
    track.validate()
    n = len(track.timestamps_s)
    if not n:
        raise ValueError("空手部轨迹")
    reasons, reason_source = failure_reasons(track)
    breaks = np.zeros((n, 2), dtype=bool)
    breaks[0] = True
    for key in ("hand_temporal_break_before",):
        if key in track.extras:
            value = track.extras[key]
            if value.shape != (n, 2) or value.dtype.kind != "b":
                raise ValueError(f"{key} 必须为 (N,2) 布尔数组")
            breaks |= value
    for i in break_frames:
        if type(i) is not int or not 0 <= i < n:
            raise ValueError("break_frames 必须是轨迹内的整数帧号")
        breaks[i] = True
    hard_breaks = breaks.copy()
    breaks[1:] |= (np.diff(track.timestamps_s) > cfg["max_gap_s"])[:, None]
    breaks[1:] |= track.valid[1:] != track.valid[:-1]
    breaks[1:] |= track.inferred[1:] != track.inferred[:-1]
    for key in ("segment_ids", "hand_temporal_segment_ids"):
        if key in track.extras:
            ids = track.extras[key]
            if ids.shape == (n,):
                ids = np.repeat(ids[:, None], 2, axis=1)
            if ids.shape != (n, 2):
                raise ValueError(f"{key} 形状无效")
            breaks[1:] |= ids[1:] != ids[:-1]
            if key == "segment_ids":
                hard_breaks[1:] |= ids[1:] != ids[:-1]
    segment = np.cumsum(breaks, axis=0)
    epochs = np.cumsum(hard_breaks, axis=0)
    dt = np.diff(track.timestamps_s)
    end_times = np.r_[track.timestamps_s[1:], track.timestamps_s[-1] + (np.median(dt) if len(dt) else 1 / 30)]
    prepared = []
    for h in range(2):
        xyz = track.joints_camera[:, h]
        bones = xyz[:, 1:] - xyz[:, PARENTS[1:]]
        lengths = np.linalg.norm(bones, axis=-1)
        palms = np.linalg.norm(xyz[:, 9] - xyz[:, 0], axis=-1)
        local = np.einsum("nji,nkj->nki", track.wrist_rotations_camera[:, h], xyz - xyz[:, :1])
        references = {}
        neighbours = {}
        for seg in np.unique(segment[:, h]):
            ids = np.flatnonzero((segment[:, h] == seg) & track.valid[:, h])
            if not len(ids):
                continue
            ratios = np.divide(
                lengths[ids],
                palms[ids, None],
                out=np.full_like(lengths[ids], np.nan),
                where=palms[ids, None] > 1e-12,
            )
            reference_ratio = np.array(
                [
                    np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else np.nan
                    for column in ratios.T
                ]
            )
            references[seg] = (len(ids), np.median(lengths[ids], axis=0), reference_ratio)
            for j, i in enumerate(ids):
                if j and j + 1 < len(ids):
                    neighbours[i] = (ids[j - 1], ids[j + 1])
        prepared.append((xyz, bones, lengths, palms, local, references, neighbours))
    previous = [None, None]
    for i, t in enumerate(track.timestamps_s):
        row = {
            "frame_index": i,
            "source_frame_index": i + source_offset,
            "timestamp_s": float(t),
            "end_s": float(end_times[i]),
            "image_status": "not_checked",
            "hands": [],
        }
        for h, side in enumerate(HAND_ORDER):
            hand = {
                "side": side,
                "valid": bool(track.valid[i, h]),
                "inferred": bool(track.inferred[i, h]),
                "reason": int(reasons[i, h]),
                "reason_source": reason_source,
                "segment_id": int(segment[i, h]),
                "metrics": {},
                "projected": None,
                "projection_state": "not_checked",
                "flow_state": "not_checked",
            }
            row["hands"].append(hand)
            xyz, bones, lengths, palms, local, references, neighbours = prepared[h]
            if track.valid[i, h]:
                hand["positive_depth"] = (xyz[i, :, 2] > 0).tolist()
                metric(hand, "bone_length", lengths[i], range(1, 21))
                ratio = np.divide(
                    lengths[i], palms[i], out=np.full_like(lengths[i], np.nan), where=palms[i] > 1e-12
                )
                metric(hand, "bone_ratio", ratio, range(1, 21), missing_reason="degenerate_palm_reference")
                count, reference, reference_ratio = references[segment[i, h]]
                if count >= 3:
                    change = np.divide(
                        lengths[i], reference, out=np.full_like(reference, np.nan), where=reference > 1e-12
                    )
                    ratio_change = np.divide(
                        ratio, reference_ratio, out=np.full_like(ratio, np.nan), where=reference_ratio > 1e-12
                    )
                    metric(
                        hand,
                        "bone_change",
                        np.abs(change - 1),
                        range(1, 21),
                        missing_reason="degenerate_bone_reference",
                    )
                    metric(
                        hand,
                        "bone_ratio_change",
                        np.abs(ratio_change - 1),
                        range(1, 21),
                        missing_reason="degenerate_palm_or_bone_reference",
                    )
                inner = [k for k in range(1, 21) if PARENTS[k] > 0]
                a, b = bones[i, np.array(inner) - 1], bones[i, PARENTS[inner] - 1]
                den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                angles = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1) / np.maximum(den, 1e-12), -1, 1)))
                angles[den < 1e-12] = np.nan
                metric(hand, "joint_bend_deg", angles, PARENTS[inner])
                if i in neighbours:
                    p, q = neighbours[i]
                    alpha = (t - track.timestamps_s[p]) / (track.timestamps_s[q] - track.timestamps_s[p])
                    scale = float(np.median(palms[[p, i, q]]))
                    scale = scale if scale > 1e-12 else np.nan
                    expected = xyz[p, 0] * (1 - alpha) + xyz[q, 0] * alpha
                    metric(hand, "wrist_residual", np.linalg.norm(xyz[i, 0] - expected) / scale)
                    expected = local[p] * (1 - alpha) + local[q] * alpha
                    metric(
                        hand,
                        "finger_residual",
                        np.linalg.norm(local[i, 1:] - expected[1:], axis=1) / scale,
                        range(1, 21),
                    )
                    rotations = Rotation.from_matrix(track.wrist_rotations_camera[[p, q], h])
                    expected = Slerp([0, 1], rotations)([alpha])[0]
                    actual = Rotation.from_matrix(track.wrist_rotations_camera[i, h])
                    metric(hand, "rotation_residual_deg", np.degrees((expected.inv() * actual).magnitude()))
                p = previous[h]
                if p is not None and segment[i, h] != segment[p, h] and epochs[i, h] == epochs[p, h]:
                    metric(
                        hand,
                        "boundary_displacement",
                        np.linalg.norm(xyz[i, 0] - xyz[p, 0])
                        / (
                            max(float(palms[i]), float(palms[p]))
                            if max(float(palms[i]), float(palms[p])) > 1e-12
                            else np.nan
                        ),
                    )
                previous[h] = i
            for name, definition in METRIC_DEFINITIONS.items():
                if name not in hand["metrics"]:
                    metric(
                        hand,
                        name,
                        np.full(len(definition["elements"]), np.nan),
                        definition["elements"],
                        missing_reason="annotation_missing"
                        if not track.valid[i, h]
                        else "required_segment_or_temporal_context_unavailable",
                    )
            # Physical units remain tied to the source's declared scale, not inferred from plausible values.
            hand["metrics"]["bone_length"]["unit"] = (
                "relative_unit" if track.scale_status == "relative" else "m"
            )
            for name, item in hand["metrics"].items():
                item.update(
                    coordinate_space=METRIC_DEFINITIONS[name]["coordinate_space"],
                    scale_status=track.scale_status,
                    scale_id=track.scale_id,
                )
        row.update(
            coordinate_unit="relative_unit" if track.scale_status == "relative" else "m",
            scale_status=track.scale_status,
            scale_id=track.scale_id,
        )
        yield row


def coordinate_frames(track, cfg, source_offset=0, break_frames=()):
    """小窗口/预览入口；批处理使用生成器，不构造整视频 frame JSON。"""
    return list(iter_coordinate_frames(track, cfg, source_offset, break_frames))
