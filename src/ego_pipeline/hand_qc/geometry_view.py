"""质检回放的几何快照与统计；不改标注、不添加质量判定阈值。"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import (
    HAND_ORDER,
    fuse_world_hands,
    load_camera_track,
    load_hand_track,
    rebase_camera_track,
    scales_compatible,
)

GEOMETRY_SCHEMA = "ego.hand_qc.geometry.v1"


def _scale(track):
    return {
        "status": track.scale_status,
        "id": track.scale_id,
        "unit": "relative_unit" if track.scale_status == "relative" else "m",
    }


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


class _LazyRows:
    def __init__(self, n, getter):
        self.n, self.getter = n, getter

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self.getter(i)

    def __iter__(self):
        for i in range(self.n):
            yield self.getter(i)


def _diagnostics(track, source_key="hands_path"):
    arrays, sources = {}, {}
    for name, unit, meaning in (
        ("projection_rmse_px", "px", "模型投影自洽残差，不是真值投影误差"),
        ("detection_score", "score", "模型已有分数，不是关节位置准确率"),
    ):
        values = track.extras.get(name)
        available = values is not None and values.shape == track.valid.shape and values.dtype.kind in "fiu"
        arrays[name] = values if available else None
        sources[name] = {
            "unit": unit,
            "source": f"{source_key}.extras.{name}",
            "meaning": meaning,
            "available": bool(available),
        }

    def get(i):
        return {
            name: [
                float(values[i, h]) if values is not None and np.isfinite(values[i, h]) else None
                for h in range(2)
            ]
            for name, values in arrays.items()
        }

    return _LazyRows(len(track.timestamps_s), get), sources


def _hand_breaks(track, frames, cfg, source):
    n = len(track.timestamps_s)
    breaks = np.ones((n, 2), dtype=bool)
    if n > 1:
        breaks[1:] = (np.diff(track.timestamps_s) > cfg.get("max_gap_s", 0.2))[:, None]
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
    breaks = _hand_breaks(track, frames, cfg, source)

    def get(i):
        result = {
            f"{side}_{name}": None
            for side in HAND_ORDER
            for name in ("speed", "angular_speed_deg_s", "world_speed", "acceleration")
        }
        for h, side in enumerate(HAND_ORDER):
            if i and not breaks[i, h]:
                dt = float(track.timestamps_s[i] - track.timestamps_s[i - 1])
                result[f"{side}_speed"] = float(
                    np.linalg.norm(track.joints_camera[i, h, 0] - track.joints_camera[i - 1, h, 0]) / dt
                )
                delta = track.wrist_rotations_camera[i - 1, h].T @ track.wrist_rotations_camera[i, h]
                result[f"{side}_angular_speed_deg_s"] = float(
                    np.degrees(Rotation.from_matrix(delta).magnitude()) / dt
                )
                if (
                    world is not None
                    and world_valid[i, h]
                    and world_valid[i - 1, h]
                    and camera.segment_ids[i] == camera.segment_ids[i - 1]
                ):
                    result[f"{side}_world_speed"] = float(
                        np.linalg.norm(world[i, h, 0] - world[i - 1, h, 0]) / dt
                    )
            if 0 < i < n - 1 and not breaks[i, h] and not breaks[i + 1, h]:
                a = float(track.timestamps_s[i] - track.timestamps_s[i - 1])
                b = float(track.timestamps_s[i + 1] - track.timestamps_s[i])
                v0 = (track.joints_camera[i, h, 0] - track.joints_camera[i - 1, h, 0]) / a
                v1 = (track.joints_camera[i + 1, h, 0] - track.joints_camera[i, h, 0]) / b
                result[f"{side}_acceleration"] = float(np.linalg.norm(2 * (v1 - v0) / (a + b)))
        return result

    return _LazyRows(n, get)


def _camera_frames(camera, cfg, source):
    n = len(camera.timestamps_s)
    breaks = np.ones(n, dtype=bool)
    if n > 1:
        breaks[1:] = (
            ~camera.valid[1:]
            | ~camera.valid[:-1]
            | (camera.segment_ids[1:] != camera.segment_ids[:-1])
            | (np.diff(camera.timestamps_s) > cfg.get("max_gap_s", 0.2))
        )
    for i in source.get("break_frames", []):
        breaks[i] = True

    def get(i):
        item = {
            "valid": bool(camera.valid[i]),
            "segment_id": int(camera.segment_ids[i]),
            "position": None,
            "rotation": None,
            "euler_xyz_deg": None,
            "euler_singular": False,
            "speed": None,
            "angular_speed_deg_s": None,
            "acceleration": None,
            "break_before": bool(breaks[i]),
        }
        if not camera.valid[i]:
            return item
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            angles = Rotation.from_matrix(camera.rotations[i]).as_euler("xyz", degrees=True)
        item.update(
            position=camera.positions[i].tolist(),
            rotation=camera.rotations[i].tolist(),
            euler_xyz_deg=angles.tolist(),
            euler_singular=any("Gimbal lock" in str(w.message) for w in caught),
        )
        if i and not breaks[i]:
            dt = float(camera.timestamps_s[i] - camera.timestamps_s[i - 1])
            item["speed"] = float(np.linalg.norm(camera.positions[i] - camera.positions[i - 1]) / dt)
            delta = camera.rotations[i - 1].T @ camera.rotations[i]
            item["angular_speed_deg_s"] = float(np.degrees(Rotation.from_matrix(delta).magnitude()) / dt)
        if 0 < i < n - 1 and not breaks[i] and not breaks[i + 1]:
            a = float(camera.timestamps_s[i] - camera.timestamps_s[i - 1])
            b = float(camera.timestamps_s[i + 1] - camera.timestamps_s[i])
            v0 = (camera.positions[i] - camera.positions[i - 1]) / a
            v1 = (camera.positions[i + 1] - camera.positions[i]) / b
            item["acceleration"] = float(np.linalg.norm(2 * (v1 - v0) / (a + b)))
        return item

    return _LazyRows(n, get)


def prepare_geometry(source, track, cfg, frames=None, source_frame_indices=None):
    """原地附加逐帧几何，返回 report.geometry；可选相机/raw故障只降低能力。"""
    track.validate()
    if frames is not None and len(frames) != len(track.timestamps_s):
        raise ValueError("几何快照与原始帧数不匹配")
    if frames is not None and any(
        float(row["timestamp_s"]) != float(t) for row, t in zip(frames, track.timestamps_s, strict=True)
    ):
        raise ValueError("几何快照与原始时间戳不匹配")
    errors, camera, raw = [], None, None
    for kind, path in (
        ("camera_pose", source.get("camera_path")),
        ("raw_comparison", source.get("raw_hands_path")),
    ):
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
    raw_motion = (
        _motion(raw, frames, cfg, source, camera, raw_world, raw_world_valid) if raw is not None else None
    )
    cameras = _camera_frames(camera, cfg, source) if camera is not None else None
    diagnostics, diagnostic_sources = _diagnostics(track)
    raw_diagnostics, raw_diagnostic_sources = (
        _diagnostics(raw, "raw_hands_path") if raw is not None else (None, None)
    )

    def attach(row):
        i = row["frame_index"]
        data = {
            "camera": cameras[i] if cameras is not None else None,
            "valid": track.valid[i].tolist(),
            "inferred": track.inferred[i].tolist(),
            "joints_camera": _hand_arrays(track.joints_camera[i], track.valid[i]),
            "wrist_rotations_camera": _hand_arrays(track.wrist_rotations_camera[i], track.valid[i]),
            "world_joints": _hand_arrays(world[i], world_valid[i]) if fusion else None,
            "distances": _distances(track.joints_camera[i], track.valid[i]),
            "motion": motion[i],
            "diagnostics": diagnostics[i],
            "raw": None,
        }
        if raw is not None:
            data["raw"] = {
                "valid": raw.valid[i].tolist(),
                "inferred": raw.inferred[i].tolist(),
                "joints_camera": _hand_arrays(raw.joints_camera[i], raw.valid[i]),
                "wrist_rotations_camera": _hand_arrays(raw.wrist_rotations_camera[i], raw.valid[i]),
                "world_joints": _hand_arrays(raw_world[i], raw_world_valid[i]) if fusion else None,
                "distances": _distances(raw.joints_camera[i], raw.valid[i]),
                "motion": raw_motion[i],
                "diagnostics": raw_diagnostics[i],
            }
        missing = {}
        for h, side in enumerate(HAND_ORDER):
            for name, value in data["motion"].items():
                if not name.startswith(side + "_") or value is not None:
                    continue
                missing["motion." + name] = (
                    "annotation_missing"
                    if not track.valid[i, h]
                    else "world_transform_unavailable"
                    if name.endswith("world_speed") and not fusion
                    else "derivative_context_or_continuity_unavailable"
                )
        for name, value in data["distances"].items():
            if value is None:
                missing["distances." + name] = "required_wrist_annotation_missing"
        for name in ("position", "rotation", "speed", "angular_speed_deg_s", "acceleration"):
            if data["camera"] is None or data["camera"].get(name) is None:
                missing["camera." + name] = (
                    "camera_annotation_unavailable"
                    if camera is None
                    else "camera_pose_invalid"
                    if not camera.valid[i]
                    else "derivative_context_or_continuity_unavailable"
                )
        if not fusion:
            missing["world_joints"] = "camera_annotation_or_shared_scale_unavailable"
        data["missing_reasons"] = missing
        row["geometry"] = data
        return row

    segments = []
    if camera is not None:
        for sid in np.unique(camera.segment_ids):
            ids = np.flatnonzero((camera.segment_ids == sid) & camera.valid)
            origin = int(ids[0]) if len(ids) else None
            segments.append(
                {
                    "segment_id": int(sid),
                    "origin_frame_index": origin,
                    "origin_source_frame_index": (
                        int(source_frame_indices[origin])
                        if source_frame_indices is not None
                        else frames[origin].get("source_frame_index", origin)
                        if frames is not None
                        else origin + source.get("clip", {}).get("frame_start", 0)
                    )
                    if origin is not None
                    else None,
                    "origin_timestamp_s": float(track.timestamps_s[origin]) if origin is not None else None,
                }
            )
    temporal_flag = track.extras.get("hand_temporal_applied")
    flag = np.asarray(temporal_flag) if temporal_flag is not None else None
    temporal_applied = bool(flag.item()) if flag is not None and flag.shape == () else None
    variant = (
        "filtered"
        if temporal_applied
        else "raw"
        if temporal_applied is False or source.get("hand_variant") == "raw"
        else "unspecified"
    )
    camera_coverage = None
    if camera is not None:
        confidence = np.asarray(camera.extras.get("tracking_confidence_available", False))
        camera_coverage = {
            "total_frames": len(track.timestamps_s),
            "valid_frames": int(camera.valid.sum()),
            "coverage": float(camera.valid.mean()) if len(track.timestamps_s) else None,
            "segment_count": len(segments),
            "segments_with_valid_pose": sum(s["origin_frame_index"] is not None for s in segments),
            "tracking_confidence_available": bool(confidence.item()) if confidence.shape == () else False,
        }
    meta = {
        "schema_version": GEOMETRY_SCHEMA,
        "status": "partial" if errors else "complete",
        "capabilities": {
            "camera_pose": camera is not None,
            "world_fusion": bool(fusion),
            "raw_comparison": raw is not None,
            "distance_statistics": True,
        },
        "errors": errors,
        "hand_scale": _scale(track),
        "raw_hand_scale": _scale(raw) if raw is not None else None,
        "camera_scale": _scale(camera) if camera is not None else None,
        "camera_coverage": camera_coverage,
        "diagnostic_sources": diagnostic_sources,
        "raw_diagnostic_sources": raw_diagnostic_sources,
        "world_unit": ("shared_relative_unit" if camera.scale_status == "relative" else "m")
        if fusion
        else "unavailable",
        "world_origin": "first_valid_camera_frame_per_segment",
        "segments": segments,
        "variant": variant,
        "rotation_convention": "R_world_camera; extrinsic xyz degrees; matrix authoritative",
        "motion_convention": "adjacent_source_pts; camera-relative wrist speed includes camera motion",
        "frame_count": len(track.timestamps_s),
        "method_version": "coordinate-metrics-v4",
        "measurement_catalog": {
            "distances": {
                "objects": ["camera_left", "camera_right", "left_right"],
                "unit": _scale(track)["unit"],
                "coordinate_space": "camera",
                "method": "euclidean_wrist_distance-v1",
            },
            "wrist_speed": {
                "unit": _scale(track)["unit"] + "/s",
                "coordinate_space": "camera",
                "method": "adjacent_true_pts-v1",
            },
            "wrist_acceleration": {
                "unit": _scale(track)["unit"] + "/s^2",
                "coordinate_space": "camera",
                "method": "nonuniform_central_difference-v1",
            },
            "camera_speed": {
                "unit": _scale(camera)["unit"] + "/s" if camera is not None else None,
                "coordinate_space": "segment_world",
                "method": "adjacent_true_pts-v1",
            },
            "camera_acceleration": {
                "unit": _scale(camera)["unit"] + "/s^2" if camera is not None else None,
                "coordinate_space": "segment_world",
                "method": "nonuniform_central_difference-v1",
            },
        },
        "derivative_units": {
            "speed": "distance_unit/s",
            "acceleration": "distance_unit/s^2",
            "angular_speed_deg_s": "deg/s",
        },
    }
    return meta, attach


def enrich_frames(source, track, frames, cfg):
    meta, attach = prepare_geometry(source, track, cfg, frames)
    for frame in frames:
        attach(frame)
    return meta
