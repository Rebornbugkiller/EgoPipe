"""不依赖模型的逐帧指标和可追溯事件。距离默认按掌长归一化。"""

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..geometry import HAND_ORDER
from ..hand_diagnostics import failure_reasons
from ..hand_temporal import PARENTS
from .review_policy import corroboration, decorate

LABELS = {
    "annotation_gap": "标注缺失（未判定可见性）", "processing_failure": "未完成重建",
    "invalid_depth": "关节位于相机后方",
    "degenerate_bone": "骨段退化", "bone_change": "骨长变化",
    "bone_ratio_change": "骨段比例变化", "joint_bend_deg": "关节弯曲异常",
    "wrist_residual": "腕位置短时突变", "finger_residual": "局部手指短时突变",
    "rotation_residual_deg": "腕旋转短时突变", "boundary_displacement": "断点前后位置变化",
    "flow_residual": "图像与标注运动不一致",
    "freeze_motion": "疑似标注冻结", "data_error": "数据读取或契约错误",
}
IMAGE_TYPES = {"flow_residual", "freeze_motion"}


def metric(hand, name, values, joints=None):
    values = np.atleast_1d(values)
    good = np.isfinite(values)
    if not good.any():
        return
    ix = int(np.nanargmax(np.where(good, values, np.nan)))
    hand["metrics"][name] = {
        "value": float(values[ix]),
        "joint_indices": [int(joints[ix])] if joints is not None else [0],
    }


def coordinate_frames(track, cfg, source_offset=0, break_frames=()):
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
    rows = []
    for i, t in enumerate(track.timestamps_s):
        rows.append({"frame_index": i, "source_frame_index": i + source_offset,
                     "timestamp_s": float(t), "end_s": float(end_times[i]),
                     "image_status": "not_checked", "hands": [
                         {"side": side, "valid": bool(track.valid[i, h]),
                          "inferred": bool(track.inferred[i, h]), "reason": int(reasons[i, h]),
                          "reason_source": reason_source, "segment_id": int(segment[i, h]),
                          "metrics": {}, "flags": [], "projected": None,
                          "projection_state": "not_checked", "flow_state": "not_checked"}
                         for h, side in enumerate(HAND_ORDER)]})
    for h in range(2):
        xyz = track.joints_camera[:, h]
        bones = xyz[:, 1:] - xyz[:, PARENTS[1:]]
        lengths = np.linalg.norm(bones, axis=-1)
        palms = np.linalg.norm(xyz[:, 9] - xyz[:, 0], axis=-1)
        local = np.einsum("nji,nkj->nki", track.wrist_rotations_camera[:, h], xyz - xyz[:, :1])
        for seg in np.unique(segment[:, h]):
            ids = np.flatnonzero((segment[:, h] == seg) & track.valid[:, h])
            if not len(ids):
                continue
            reference = np.median(lengths[ids], axis=0)
            ratios = lengths[ids] / np.maximum(palms[ids, None], 1e-12)
            reference_ratio = np.median(ratios, axis=0)
            for j, i in enumerate(ids):
                hand = rows[i]["hands"][h]
                if np.any(xyz[i, :, 2] <= 0):
                    hand["flags"].append("invalid_depth")
                if np.any(lengths[i] <= 1e-10) or palms[i] <= 1e-10:
                    hand["flags"].append("degenerate_bone")
                if len(ids) >= 3:
                    metric(hand, "bone_change", np.abs(lengths[i] / np.maximum(reference, 1e-12) - 1), range(1, 21))
                    metric(hand, "bone_ratio_change",
                           np.abs(ratios[j] / np.maximum(reference_ratio, 1e-12) - 1), range(1, 21))
                inner = [k for k in range(1, 21) if PARENTS[k] > 0]
                a, b = bones[i, np.array(inner) - 1], bones[i, PARENTS[inner] - 1]
                den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                angles = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1) / np.maximum(den, 1e-12), -1, 1)))
                angles[den < 1e-12] = np.nan
                metric(hand, "joint_bend_deg", angles, PARENTS[inner])
                if j and j + 1 < len(ids):
                    p, q = ids[j - 1], ids[j + 1]
                    alpha = (track.timestamps_s[i] - track.timestamps_s[p]) / (track.timestamps_s[q] - track.timestamps_s[p])
                    scale = max(float(np.median(palms[[p, i, q]])), 1e-12)
                    prediction = xyz[p, 0] * (1 - alpha) + xyz[q, 0] * alpha
                    metric(hand, "wrist_residual", np.linalg.norm(xyz[i, 0] - prediction) / scale)
                    prediction = local[p] * (1 - alpha) + local[q] * alpha
                    metric(hand, "finger_residual", np.linalg.norm(local[i, 1:] - prediction[1:], axis=1) / scale, range(1, 21))
                    rotations = Rotation.from_matrix(track.wrist_rotations_camera[[p, q], h])
                    expected = Slerp([0, 1], rotations)([alpha])[0]
                    actual = Rotation.from_matrix(track.wrist_rotations_camera[i, h])
                    metric(hand, "rotation_residual_deg", np.degrees((expected.inv() * actual).magnitude()))
        previous = None
        for i in range(n):
            hand = rows[i]["hands"][h]
            if not track.valid[i, h]:
                hand["flags"].append("processing_failure" if reasons[i, h] == 6 else "annotation_gap")
                continue
            if (previous is not None and segment[i, h] != segment[previous, h]
                    and epochs[i, h] == epochs[previous, h]):
                metric(hand, "boundary_displacement", np.linalg.norm(xyz[i, 0] - xyz[previous, 0]) /
                       max(float(palms[i]), float(palms[previous]), 1e-12))
            previous = i
    return rows


def events_from_frames(source_id, rows, cfg):
    events, active = [], {}
    for row in rows:
        present = set()
        for hand in row["hands"]:
            signals = {name: {"value": 1., "joint_indices": [], "threshold": None} for name in hand["flags"]}
            for name, item in hand["metrics"].items():
                threshold = cfg["thresholds"].get(name)
                if threshold is not None and item["value"] > threshold:
                    signals[name] = {**item, "threshold": threshold}
            supports = corroboration(hand, signals)
            for name, signal in signals.items():
                key = (hand["side"], hand["segment_id"], name)
                present.add(key)
                event = active.get(key)
                if event is None or event["last_frame"] != row["frame_index"] - 1:
                    identity = f"{source_id}:{key}:{row['frame_index']}"
                    event = {"event_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
                             "source_id": source_id, "type": name, "label": LABELS[name],
                             "side": hand["side"], "segment_id": hand["segment_id"],
                             "start_s": row["timestamp_s"], "first_frame": row["frame_index"],
                             "peak_value": -1., "joint_indices": [], "threshold": signal["threshold"],
                             "evidence": "image" if name in IMAGE_TYPES else "coordinate",
                             "decision": "candidate", "rule_revision": cfg["rule_revision"]}
                    events.append(event)
                    active[key] = event
                event.update(end_s=row["end_s"], last_frame=row["frame_index"], last_s=row["timestamp_s"])
                if name in supports:
                    event["corroborating_frames"] = event.get("corroborating_frames", 0) + 1
                    examples = event.setdefault("corroboration_examples", [])
                    if len(examples) < 3:
                        examples.append({"frame_index": row["frame_index"], "source_frame_index": row["source_frame_index"],
                                         "timestamp_s": row["timestamp_s"], "signals": supports[name]})
                event["joint_indices"] = sorted(set(event["joint_indices"]) | set(signal["joint_indices"]))
                if signal["value"] > event["peak_value"]:
                    event.update(peak_value=signal["value"], peak_frame=row["frame_index"],
                                 peak_source_frame=row["source_frame_index"], peak_s=row["timestamp_s"])
        active = {k: v for k, v in active.items() if k in present}
    return [decorate(event) for event in events]
