"""质检回放的几何快照与统计；不改标注、不添加质量判定阈值。"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import digest
from ..geometry import (
    HAND_ORDER,
    fuse_world_hands,
    load_camera_track,
    load_hand_track,
    rebase_camera_track,
    scales_compatible,
)

DISTANCE_METRICS = ("camera_left", "camera_right", "left_right")
DISTANCE_LABELS = {"camera_left": "相机到左腕", "camera_right": "相机到右腕", "left_right": "双腕距离"}
GEOMETRY_SCHEMA = "ego.hand_qc.geometry.v1"


def _scale(track):
    return {"status": track.scale_status, "id": track.scale_id,
            "unit": "relative_unit" if track.scale_status == "relative" else "m"}


def _hand_arrays(values, valid):
    """无效手用 null；不能将 NaN 写进 JSON，也不能捏造零坐标。"""
    return [values[h].tolist() if valid[h] else None for h in range(2)]


def _distances(joints, valid):
    wrists = joints[:, 0]
    return {
        "camera_left": float(np.linalg.norm(wrists[0])) if valid[0] else None,
        "camera_right": float(np.linalg.norm(wrists[1])) if valid[1] else None,
        "left_right": float(np.linalg.norm(wrists[0] - wrists[1])) if valid.all() else None,
    }


def _diagnostics(track, source_key="hands_path"):
    """保留模型已有埋点；自洽残差和检测分数都不是关节真值精度。"""
    arrays, sources = {}, {}
    for name, unit, meaning in (("projection_rmse_px", "px", "模型投影自洽残差，不是真值投影误差"),
                                ("detection_score", "score", "检测器分数，不是关节位置准确率")):
        values = track.extras.get(name)
        available = values is not None and values.shape == track.valid.shape and values.dtype.kind in "fiu"
        arrays[name] = values if available else None
        sources[name] = {"unit": unit, "source": f"{source_key}.extras.{name}", "meaning": meaning,
                         "available": bool(available)}
    rows = [{name: [float(values[i, h]) if values is not None and np.isfinite(values[i, h]) else None
                    for h in range(2)] for name, values in arrays.items()} for i in range(len(track.timestamps_s))]
    return rows, sources


def _hand_breaks(track, frames, cfg, source):
    n = len(track.timestamps_s)
    breaks = np.ones((n, 2), dtype=bool)
    if n > 1:
        breaks[1:] = (np.diff(track.timestamps_s) > cfg.get("max_gap_s", .2))[:, None]
        breaks[1:] |= ~track.valid[1:] | ~track.valid[:-1]
        breaks[1:] |= track.inferred[1:] != track.inferred[:-1]
        for key in ("segment_ids", "hand_temporal_segment_ids"):
            value = track.extras.get(key)
            if value is not None:
                if value.shape == (n,):
                    value = np.repeat(value[:, None], 2, axis=1)
                if value.shape != (n, 2):
                    raise ValueError(f"{key} 形状必须为 (N,) 或 (N,2)")
                breaks[1:] |= value[1:] != value[:-1]
        # service 在图像检查后会重新划分 segment，这里也尊重那些已确认断点。
        if frames and all(len(f.get("hands", [])) == 2 for f in frames):
            ids = np.asarray([[h.get("segment_id", 0) for h in f["hands"]] for f in frames])
            breaks[1:] |= ids[1:] != ids[:-1]
    explicit = track.extras.get("hand_temporal_break_before")
    if explicit is not None:
        if explicit.shape != (n, 2) or explicit.dtype.kind != "b":
            raise ValueError("hand_temporal_break_before 必须为 (N,2) 布尔数组")
        breaks |= explicit
    for index in source.get("break_frames", []):
        if type(index) is not int or not 0 <= index < n:
            raise ValueError("break_frames 必须为轨迹内帧号")
        breaks[index] = True
    return breaks


def _motion(track, frames, cfg, source, camera=None, world=None, world_valid=None):
    n = len(track.timestamps_s)
    result = [{f"{side}_{name}": None for side in HAND_ORDER
               for name in ("speed", "angular_speed_deg_s", "world_speed")} for _ in range(n)]
    breaks = _hand_breaks(track, frames, cfg, source)
    for i in range(1, n):
        dt = float(track.timestamps_s[i] - track.timestamps_s[i - 1])
        for h, side in enumerate(HAND_ORDER):
            if breaks[i, h] or not (track.valid[i, h] and track.valid[i - 1, h]):
                continue
            result[i][f"{side}_speed"] = float(np.linalg.norm(
                track.joints_camera[i, h, 0] - track.joints_camera[i - 1, h, 0]) / dt)
            delta = track.wrist_rotations_camera[i - 1, h].T @ track.wrist_rotations_camera[i, h]
            result[i][f"{side}_angular_speed_deg_s"] = float(np.degrees(Rotation.from_matrix(delta).magnitude()) / dt)
            if (world is not None and world_valid[i, h] and world_valid[i - 1, h]
                    and camera.segment_ids[i] == camera.segment_ids[i - 1]):
                result[i][f"{side}_world_speed"] = float(np.linalg.norm(
                    world[i, h, 0] - world[i - 1, h, 0]) / dt)
    return result


def _camera_frames(camera, cfg, source):
    result = []
    for i, valid in enumerate(camera.valid):
        item = {"valid": bool(valid), "segment_id": int(camera.segment_ids[i]), "position": None,
                "rotation": None, "euler_xyz_deg": None, "euler_singular": False,
                "speed": None, "angular_speed_deg_s": None, "break_before": True}
        if valid:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                angles = Rotation.from_matrix(camera.rotations[i]).as_euler("xyz", degrees=True)
            item.update(position=camera.positions[i].tolist(), rotation=camera.rotations[i].tolist(),
                        euler_xyz_deg=angles.tolist(),
                        euler_singular=any("Gimbal lock" in str(w.message) for w in caught))
            if i:
                dt = float(camera.timestamps_s[i] - camera.timestamps_s[i - 1])
                if (camera.valid[i - 1] and camera.segment_ids[i] == camera.segment_ids[i - 1]
                        and dt <= cfg.get("max_gap_s", .2) and i not in source.get("break_frames", [])):
                    item["break_before"] = False
                    item["speed"] = float(np.linalg.norm(camera.positions[i] - camera.positions[i - 1]) / dt)
                    delta = camera.rotations[i - 1].T @ camera.rotations[i]
                    item["angular_speed_deg_s"] = float(np.degrees(Rotation.from_matrix(delta).magnitude()) / dt)
        result.append(item)
    return result


def enrich_frames(source, track, frames, cfg):
    """原地附加逐帧几何，返回 report.geometry；可选相机/raw故障只降低能力。"""
    track.validate()
    if len(frames) != len(track.timestamps_s):
        raise ValueError("几何快照与原始帧数不匹配")
    if any(float(row["timestamp_s"]) != float(t) for row, t in zip(frames, track.timestamps_s, strict=True)):
        raise ValueError("几何快照与原始时间戳不匹配")
    errors, camera, raw = [], None, None
    for kind, path in (("camera_pose", source.get("camera_path")),
                       ("raw_comparison", source.get("raw_hands_path"))):
        if not path:
            continue
        try:
            candidate = load_camera_track(path) if kind == "camera_pose" else load_hand_track(path)
            if not np.array_equal(candidate.timestamps_s, track.timestamps_s):
                raise ValueError("可选几何的时间轴与当前手部标注不一致")
            if kind == "camera_pose":
                camera = rebase_camera_track(candidate)
            else:
                if (candidate.scale_status, candidate.scale_id) != (track.scale_status, track.scale_id):
                    raise ValueError("原始与当前手部标注的尺度声明不一致")
                raw = candidate
        except Exception as exc:
            errors.append({"capability": kind, "message": f"{type(exc).__name__}: {exc}"})
    fusion = camera is not None and scales_compatible(camera, track)
    world, world_valid = fuse_world_hands(camera, track) if fusion else (None, None)
    raw_world, raw_world_valid = fuse_world_hands(camera, raw) if fusion and raw is not None else (None, None)
    motion = _motion(track, frames, cfg, source, camera, world, world_valid)
    raw_motion = _motion(raw, frames, cfg, source, camera, raw_world, raw_world_valid) if raw is not None else None
    cameras = _camera_frames(camera, cfg, source) if camera is not None else None
    diagnostics, diagnostic_sources = _diagnostics(track)
    raw_diagnostics, raw_diagnostic_sources = _diagnostics(raw, "raw_hands_path") if raw is not None else (None, None)
    for i, row in enumerate(frames):
        data = {"camera": cameras[i] if cameras is not None else None,
                "valid": track.valid[i].tolist(), "inferred": track.inferred[i].tolist(),
                "joints_camera": _hand_arrays(track.joints_camera[i], track.valid[i]),
                "wrist_rotations_camera": _hand_arrays(track.wrist_rotations_camera[i], track.valid[i]),
                "world_joints": _hand_arrays(world[i], world_valid[i]) if fusion else None,
                "distances": _distances(track.joints_camera[i], track.valid[i]),
                "motion": motion[i], "diagnostics": diagnostics[i], "raw": None}
        if raw is not None:
            data["raw"] = {"valid": raw.valid[i].tolist(), "inferred": raw.inferred[i].tolist(),
                           "joints_camera": _hand_arrays(raw.joints_camera[i], raw.valid[i]),
                           "wrist_rotations_camera": _hand_arrays(raw.wrist_rotations_camera[i], raw.valid[i]),
                           "world_joints": _hand_arrays(raw_world[i], raw_world_valid[i]) if fusion else None,
                           "distances": _distances(raw.joints_camera[i], raw.valid[i]), "motion": raw_motion[i],
                           "diagnostics": raw_diagnostics[i]}
        row["geometry"] = data
    segments = []
    if camera is not None:
        for sid in np.unique(camera.segment_ids):
            ids = np.flatnonzero((camera.segment_ids == sid) & camera.valid)
            origin = int(ids[0]) if len(ids) else None
            segments.append({"segment_id": int(sid), "origin_frame_index": origin,
                             "origin_source_frame_index": frames[origin].get("source_frame_index", origin) if origin is not None else None,
                             "origin_timestamp_s": float(track.timestamps_s[origin]) if origin is not None else None})
    temporal_flag = track.extras.get("hand_temporal_applied")
    flag = np.asarray(temporal_flag) if temporal_flag is not None else None
    temporal_applied = bool(flag.item()) if flag is not None and flag.shape == () else None
    variant = ("filtered" if temporal_applied else "raw"
               if temporal_applied is False or source.get("hand_variant") == "raw" else "unspecified")
    camera_coverage = None
    if camera is not None:
        confidence = np.asarray(camera.extras.get("tracking_confidence_available", False))
        camera_coverage = {"total_frames": len(frames), "valid_frames": int(camera.valid.sum()),
                           "coverage": float(camera.valid.mean()) if len(frames) else None,
                           "segment_count": len(segments),
                           "segments_with_valid_pose": sum(s["origin_frame_index"] is not None for s in segments),
                           "tracking_confidence_available": bool(confidence.item()) if confidence.shape == () else False}
    return {"schema_version": GEOMETRY_SCHEMA, "status": "partial" if errors else "complete",
            "capabilities": {"camera_pose": camera is not None, "world_fusion": bool(fusion),
                             "raw_comparison": raw is not None, "distance_statistics": True},
            "errors": errors, "hand_scale": _scale(track), "raw_hand_scale": _scale(raw) if raw is not None else None,
            "camera_scale": _scale(camera) if camera is not None else None,
            "camera_coverage": camera_coverage, "diagnostic_sources": diagnostic_sources,
            "raw_diagnostic_sources": raw_diagnostic_sources,
            "world_unit": ("shared_relative_unit" if camera.scale_status == "relative" else "m") if fusion else "unavailable",
            "world_origin": "first_valid_camera_frame_per_segment", "segments": segments, "variant": variant,
            "rotation_convention": "R_world_camera; extrinsic xyz degrees; matrix authoritative",
            "motion_convention": "adjacent_source_pts; camera-relative wrist speed includes camera motion",
            "frame_count": len(frames)}


def _options(variant, population, metric, min_value, max_value):
    if variant == "current":
        variant = "exported"
    if variant not in ("exported", "raw"):
        raise ValueError("variant 只能是 exported 或 raw")
    if population not in ("observed", "all"):
        raise ValueError("population 只能是 observed 或 all")
    if metric is not None and metric not in DISTANCE_METRICS:
        raise ValueError("未知距离指标")
    for value in (min_value, max_value):
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
            raise ValueError("距离筛选范围必须为有限数值")
    if min_value is not None and max_value is not None and min_value > max_value:
        raise ValueError("距离范围下限不能大于上限")
    return variant


def _reports(reports, source_id):
    values = list(reports.values()) if isinstance(reports, dict) else list(reports)
    if source_id is not None:
        selected = [r for r in values if r.get("source_id") == source_id]
        if not selected:
            raise ValueError("未知视频")
        return selected
    return sorted(values, key=lambda r: r["source_id"])


def _fingerprint(report, name):
    value = report.get("source_fingerprints", {}).get(name, {})
    return value.get("sha256") if isinstance(value, dict) else None


def _collect(snapshot, reports, source_id, variant, population, metric, min_value, max_value):
    selected = _reports(reports, source_id)
    records, frame_rows, legacy = [], [], []
    with sqlite3.connect(Path(snapshot) / "frames.sqlite") as db:
        for report in selected:
            sid = report["source_id"]
            meta = report.get("geometry")
            if not meta:
                legacy.append(sid)
                continue
            scale = meta.get("hand_scale", {"status": report.get("scale_status"), "id": report.get("scale_id")})
            scale_status, scale_id = scale.get("status"), scale.get("id")
            unit = scale.get("unit", "relative_unit" if scale_status == "relative" else "m")
            profile = "raw" if variant == "raw" else meta.get("variant", "unknown")
            source = report.get("source", {})
            revision = str(source.get("annotation_version", "default"))
            video_hash = _fingerprint(report, "video_path") or source.get("clip", {}).get("source_fingerprint")
            # 没有共同尺度ID的relative文件互不合池，空ID绝不被当成共同尺度。
            relative_group = (scale_id or f"unshared:{sid}") if scale_status == "relative" else None
            group_key = (unit, scale_status, relative_group, profile, revision)
            group_id = digest(list(group_key))[:20]
            hand_key = "raw_hands_path" if variant == "raw" and meta.get("capabilities", {}).get("raw_comparison") else "hands_path"
            annotation_hash = _fingerprint(report, hand_key)
            for (payload,) in db.execute("SELECT payload FROM frames WHERE source_id=? ORDER BY frame_index", (sid,)):
                frame = json.loads(payload)
                geom = frame.get("geometry")
                if not geom:
                    continue
                values = geom.get("raw") if variant == "raw" else geom
                if variant == "raw" and values is None and meta.get("variant") == "raw":
                    values = geom
                if values is None:
                    continue
                valid = values.get("valid", [h["valid"] for h in frame.get("hands", [])])
                inferred = values.get("inferred", [h["inferred"] for h in frame.get("hands", [])])
                if len(valid) != 2 or len(inferred) != 2:
                    continue
                frame_key = (video_hash or f"unverified:{sid}", frame.get("source_frame_index", frame["frame_index"]), group_id)
                # 独立切片的NPZ文件摘要不同，重叠源帧仍可能完全相同。
                # 只用该源帧实际标注值判断版本冲突，文件摘要仅保留来源证据。
                identity = digest({"joints": values.get("joints_camera"),
                                   "rotations": values.get("wrist_rotations_camera"),
                                   "valid": valid, "inferred": inferred, "timestamp_s": frame["timestamp_s"]})
                frame_rows.append({"source_id": sid, "group_id": group_id, "frame_key": frame_key,
                                   "identity": identity, "valid": valid, "inferred": inferred,
                                   "scale_status": scale_status, "scale_id": scale_id, "unit": unit,
                                   "hand_variant": profile, "annotation_version": revision})
                for name in DISTANCE_METRICS:
                    if metric is not None and metric != name:
                        continue
                    hands = (0,) if name == "camera_left" else (1,) if name == "camera_right" else (0, 1)
                    value = values.get("distances", {}).get(name)
                    is_inferred = any(inferred[h] for h in hands)
                    if (value is None or not isinstance(value, (float, int)) or not math.isfinite(value)
                            or not all(valid[h] for h in hands) or population == "observed" and is_inferred):
                        continue
                    if min_value is not None and value < min_value or max_value is not None and value > max_value:
                        continue
                    records.append({"source_id": sid, "frame_index": frame["frame_index"],
                                    "source_frame_index": frame.get("source_frame_index", frame["frame_index"]),
                                    "timestamp_s": frame["timestamp_s"], "metric": name, "value": float(value),
                                    "unit": unit, "scale_status": scale_status, "scale_id": scale_id,
                                    "inferred": is_inferred, "variant": variant, "hand_variant": profile,
                                    "annotation_version": revision, "group_id": group_id,
                                    "annotation_sha256": annotation_hash,
                                    "_frame_key": frame_key, "_identity": identity})
    return records, frame_rows, legacy


def _deduplicate(records, frames, *, single_source=False):
    """只有同一输入标注的重复引用可自动去重；不同版本重叠阻止组合计。"""
    identities, sources = defaultdict(set), defaultdict(set)
    for frame in frames:
        identities[frame["frame_key"]].add(frame["identity"])
        sources[frame["frame_key"]].add(frame["source_id"])
    conflict_keys = {key for key, values in identities.items() if len(values) > 1} if not single_source else set()
    conflicts = [{"source_fingerprint": key[0], "source_frame_index": key[1], "group_id": key[2],
                  "source_ids": sorted(sources[key]), "reason": "overlapping_annotation_versions"}
                 for key in sorted(conflict_keys)]
    blocked = {key[2] for key in conflict_keys}
    unique, seen = [], set()
    for item in sorted(records, key=lambda r: (r["source_id"], r["source_frame_index"], r["frame_index"], r["metric"])):
        key = (item["_frame_key"], item["metric"])
        if item["group_id"] in blocked or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique, conflicts, blocked


def _public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def _summary(records, bins):
    if not records:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "std": None,
                "p05": None, "p5": None, "p50": None, "p95": None, "p99": None,
                "min_sample": None, "max_sample": None,
                "histogram": {"edges": [], "counts": []}}
    values = np.asarray([r["value"] for r in records])
    counts, edges = np.histogram(values, bins=bins)
    return {"count": len(records), "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "median": float(np.median(values)), "std": float(values.std()),
            "p05": float(np.percentile(values, 5)), "p5": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "min_sample": _public(records[int(values.argmin())]), "max_sample": _public(records[int(values.argmax())]),
            "histogram": {"edges": edges.tolist(), "counts": counts.tolist()}}


def _metric_summaries(records, frames, population, bins, blocked=False):
    result = {}
    for metric in DISTANCE_METRICS:
        hands = (0,) if metric == "camera_left" else (1,) if metric == "camera_right" else (0, 1)
        invalid = sum(not all(f["valid"][h] for h in hands) for f in frames)
        inferred = sum(all(f["valid"][h] for h in hands) and any(f["inferred"][h] for h in hands) for f in frames)
        result[metric] = {"label": DISTANCE_LABELS[metric], "total_frames": len(frames),
                          "invalid_frames": invalid, "inferred_frames": inferred,
                          "excluded_inferred_frames": inferred if population == "observed" else 0,
                          "status": "conflict" if blocked else "complete",
                          **_summary([] if blocked else [r for r in records if r["metric"] == metric], bins)}
    return result


def geometry_statistics(snapshot, reports, *, source_id=None, variant="exported", population="observed", bins=30,
                        min_value=None, max_value=None, group_id=None):
    """全帧精确统计；不同单位/尺度等级/相对尺度/标注版本分别合池。"""
    variant = _options(variant, population, None, min_value, max_value)
    if type(bins) is not int or not 1 <= bins <= 200:
        raise ValueError("直方图桶数必须为1到200的整数")
    records, frames, legacy = _collect(snapshot, reports, source_id, variant, population, None, min_value, max_value)
    if group_id is not None:
        records = [r for r in records if r["group_id"] == group_id]
        frames = [f for f in frames if f["group_id"] == group_id]
    unique, conflicts, blocked = _deduplicate(records, frames, single_source=source_id is not None)
    if not frames:
        return {"status": "unavailable", "reason": "legacy_schema" if legacy else "variant_unavailable",
                "variant": variant, "population": population, "per_source": [], "groups": [], "conflicts": []}
    per_source = []
    for sid in sorted({f["source_id"] for f in frames}):
        own = [f for f in frames if f["source_id"] == sid]
        per_source.append({"source_id": sid, "unit": own[0]["unit"], "scale_status": own[0]["scale_status"],
                           "scale_id": own[0]["scale_id"], "hand_variant": own[0]["hand_variant"],
                           "metrics": _metric_summaries([r for r in records if r["source_id"] == sid], own, population, bins)})
    groups = []
    for gid in sorted({f["group_id"] for f in frames}):
        raw_frames = [f for f in frames if f["group_id"] == gid]
        seen, own = set(), []
        for frame in raw_frames:
            if frame["frame_key"] not in seen:
                seen.add(frame["frame_key"])
                own.append(frame)
        first = own[0]
        groups.append({"group_id": gid, "unit": first["unit"], "scale_status": first["scale_status"],
                       "scale_id": first["scale_id"], "hand_variant": first["hand_variant"],
                       "annotation_version": first["annotation_version"],
                       "source_ids": sorted({f["source_id"] for f in raw_frames}),
                       "duplicate_frame_references": len(raw_frames) - len(own),
                       "status": "conflict" if gid in blocked else "complete",
                       "metrics": _metric_summaries([r for r in unique if r["group_id"] == gid], own,
                                                    population, bins, gid in blocked)})
    return {"status": "conflict" if conflicts else "partial" if legacy else "complete", "variant": variant,
            "population": population, "weighting": "unique_source_frames", "per_source": per_source,
            "groups": groups, "conflicts": conflicts, "legacy_sources": legacy,
            "note": "距离用于复核模型估计，不是测量精度；相对尺度分组展示，冲突组合计不可用。"}


def geometry_samples(snapshot, reports, *, source_id=None, variant="exported", population="observed", metric=None,
                     offset=0, limit=500, min_value=None, max_value=None, minimum=None, maximum=None, group_id=None):
    """稳定分页；直方图范围为闭区间，相同输入/查询的顺序不变。"""
    min_value = min_value if min_value is not None else minimum
    max_value = max_value if max_value is not None else maximum
    variant = _options(variant, population, metric, min_value, max_value)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 5000:
        raise ValueError("offset须为非负整数，limit须为1到5000的整数")
    records, frames, legacy = _collect(snapshot, reports, source_id, variant, population, metric, min_value, max_value)
    if group_id is not None:
        records = [r for r in records if r["group_id"] == group_id]
        frames = [f for f in frames if f["group_id"] == group_id]
    unique, conflicts, _ = _deduplicate(records, frames, single_source=source_id is not None)
    total = len(unique)
    return {"status": "conflict" if conflicts else "complete" if frames else "unavailable",
            "reason": "legacy_schema" if legacy and not frames else None,
            "variant": variant, "population": population, "records": [_public(r) for r in unique[offset:offset + limit]],
            "total": total, "offset": offset, "limit": limit,
            "next_offset": offset + limit if offset + limit < total else None, "conflicts": conflicts}


def geometry_csv(snapshot, reports, *, source_id=None, variant="exported", population="observed", metric=None,
                 min_value=None, max_value=None, minimum=None, maximum=None, group_id=None):
    """导出快照距离明细；只有完整且不冲突的组合计能跨源导出。"""
    min_value = min_value if min_value is not None else minimum
    max_value = max_value if max_value is not None else maximum
    variant = _options(variant, population, metric, min_value, max_value)
    records, frames, _ = _collect(snapshot, reports, source_id, variant, population, metric, min_value, max_value)
    if group_id is not None:
        records = [r for r in records if r["group_id"] == group_id]
        frames = [f for f in frames if f["group_id"] == group_id]
    unique, conflicts, _ = _deduplicate(records, frames, single_source=source_id is not None)
    if conflicts:
        raise ValueError("同一源帧有多个重叠标注版本，请选择单个来源后导出")
    buffer = io.StringIO(newline="")
    fields = ["source_id", "frame_index", "source_frame_index", "timestamp_s", "metric", "value", "unit",
              "scale_status", "scale_id", "inferred", "variant", "hand_variant", "annotation_version", "group_id",
              "annotation_sha256"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for record in unique:
        row = _public(record)
        # 清单中的文本可以由用户提供，避免 CSV 公式注入。
        writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v
                         for k, v in row.items()})
    return buffer.getvalue()


statistics = geometry_statistics
samples = geometry_samples
csv_export = geometry_csv
