"""手、投影和相机的抖动代理；不把平滑度冒充真值精度。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def motion_metrics(times, values, valid, *, breaks=None, max_gap_s=0.2):
    """仅在有效的相邻帧内统计；导数用真实秒，差分比只对均匀采样给出。"""
    times, values, valid = np.asarray(times), np.asarray(values), np.asarray(valid, dtype=bool)
    if values.shape[0] != len(times) or valid.shape != (len(times),):
        raise ValueError("时间、数值和有效性长度不一致")
    if len(times) < 2:
        return {"pairs": 0, "triples": 0}
    dt = np.diff(times)
    if np.any(dt <= 0) or not np.isfinite(times).all():
        raise ValueError("时间必须有限且严格递增")
    finite = np.isfinite(values.reshape(len(times), -1)).all(axis=1)
    valid = valid & finite
    reset = np.zeros(len(times), dtype=bool) if breaks is None else np.asarray(breaks, dtype=bool)
    if reset.shape != (len(times),):
        raise ValueError("断点标记长度不一致")
    pairs = valid[:-1] & valid[1:] & ~reset[1:] & (dt <= max_gap_s)
    triples = pairs[:-1] & pairs[1:]
    shape = (-1,) + (1,) * (values.ndim - 1)
    delta = np.diff(values, axis=0)
    velocity = delta / dt.reshape(shape)
    acceleration = np.diff(velocity, axis=0) / ((dt[:-1] + dt[1:]) / 2).reshape(shape)

    def rms(array):
        return np.sqrt(np.mean(array * array, axis=0)).tolist() if len(array) else None

    first, second = rms(delta[pairs]), rms(np.diff(delta, axis=0)[triples])
    uniform = bool(pairs.any() and np.allclose(dt[pairs], np.median(dt[pairs]), rtol=1e-5, atol=1e-10))
    ratio = None
    if uniform and first is not None and second is not None:
        a, b = np.asarray(first), np.asarray(second)
        ratio = np.divide(b, a, out=np.full_like(b, np.nan), where=a > 1e-15)
        ratio = _nullable(ratio)
    return {"pairs": int(pairs.sum()), "triples": int(triples.sum()),
            "velocity_rms": rms(velocity[pairs]), "acceleration_rms": rms(acceleration[triples]),
            "first_difference_rms": first, "second_difference_rms": second,
            "uniform_sampling": uniform, "second_over_first_difference_rms": ratio,
            "white_position_noise_ratio": float(np.sqrt(3)) if uniform else None}


def _nullable(value):
    if np.ndim(value) == 0:
        return float(value) if np.isfinite(value) else None
    return [_nullable(v) for v in value]


def _same_measurement_timeline(track, reference):
    if (not np.array_equal(track.timestamps_s, reference.timestamps_s)
            or not np.array_equal(track.valid, reference.valid)
            or not np.array_equal(track.inferred, reference.inferred)):
        raise ValueError("量测必须使用同一原始时间轴、valid 和 inferred")
    if not np.isfinite(track.joints_camera[reference.valid]).all():
        raise ValueError("候选丢失原始有效帧的有限关节，不能缩小量测样本")


def hand_metrics(track, camera=None, *, reference=None, max_gap_s=0.2):
    """分轴腕运动和21关节投影；A/B统一由reference决定统计窗口。"""
    reference = track if reference is None else reference
    _same_measurement_timeline(track, reference)
    result = {}
    n = len(track.timestamps_s)
    explicit = reference.extras.get("hand_temporal_break_before", np.zeros((n, 2), dtype=bool))
    if explicit.shape not in ((n,), (n, 2)) or explicit.dtype.kind != "b":
        raise ValueError("原始断点必须是(N,)或(N,2)布尔数组")
    if explicit.shape == (n,):
        explicit = np.repeat(explicit[:, None], 2, axis=1)
    for h, side in enumerate(("left", "right")):
        breaks = explicit[:, h].copy()
        if n > 1:
            breaks[1:] |= reference.inferred[1:, h] != reference.inferred[:-1, h]
        for key in ("hand_temporal_segment_ids", "segment_ids"):
            ids = reference.extras.get(key)
            if ids is not None and n > 1:
                if ids.shape not in ((n,), (n, 2)):
                    raise ValueError("原始片段编号必须是(N,)或(N,2)")
                ids = ids[:, h] if ids.ndim == 2 else ids
                breaks[1:] |= ids[1:] != ids[:-1]
        points = track.joints_camera[:, h]
        keep = reference.valid[:, h]
        wrist = motion_metrics(track.timestamps_s, points[:, 0], keep, breaks=breaks, max_gap_s=max_gap_s)
        depth = points[keep, 0, 2]
        # H 是当前相机下关节云的最大轴跨度，仅作几何尺度代理。
        extent = np.ptp(points[keep], axis=1).max(axis=1) if keep.any() else np.array([])
        ratio = depth[extent > 1e-8] / extent[extent > 1e-8]
        result[side] = {"valid_frames": int(keep.sum()), "wrist_xyz": wrist,
                        "median_wrist_z": float(np.median(depth)) if len(depth) else None,
                        "position_unit": "relative_unit" if track.scale_status == "relative" else "m",
                        "scale_status": track.scale_status, "scale_id": track.scale_id,
                        "median_z_over_hand_extent": float(np.median(ratio)) if len(ratio) else None}
        if camera is not None:
            pixels = np.full(points.shape[:-1] + (2,), np.nan)
            # 不按候选的位置重新挑样本：若原来能投影的有效手跑到镜头后，显式失败。
            valid = keep & np.all(reference.joints_camera[:, h, :, 2] > 1e-8, axis=-1)
            if not np.all(points[valid, :, 2] > 1e-8):
                raise ValueError("候选把原始可投影手移到镜头后，不能缩小投影量测样本")
            pixels[valid] = points[valid, :, :2] / points[valid, :, 2:3]
            pixels[valid] = pixels[valid] * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
            result[side]["projected_21_joints_px"] = motion_metrics(
                track.timestamps_s, pixels, valid, breaks=breaks, max_gap_s=max_gap_s)
    return result


def camera_metrics(track):
    """相机平移按全段尺度归一化；旋转在世界轴中求角速度/角加速度。"""
    n = len(track.timestamps_s)
    breaks = np.r_[True, track.segment_ids[1:] != track.segment_ids[:-1]][:n]
    keep = track.valid
    positions = track.positions.copy()
    normalized = np.full_like(positions, np.nan)
    # 每个 SLAM 段有独立原点/尺度，不能共用一个归一化尺度。
    scales = {}
    for segment in np.unique(track.segment_ids):
        mask = keep & (track.segment_ids == segment)
        values = positions[mask]
        scale = float(np.sqrt(np.mean(np.sum((values - np.median(values, axis=0)) ** 2, axis=1)))) if len(values) else 0
        scales[str(int(segment))] = scale
        if scale > 1e-12:
            normalized[mask] = (values - np.median(values, axis=0)) / scale
    position = motion_metrics(track.timestamps_s, normalized, keep, breaks=breaks)
    raw_position = motion_metrics(track.timestamps_s, positions, keep, breaks=breaks)
    rotation = {"pairs": 0, "triples": 0}
    if n > 1:
        dt = np.diff(track.timestamps_s)
        pairs = keep[:-1] & keep[1:] & ~breaks[1:] & (dt <= 0.2)
        delta = np.full((n - 1, 3), np.nan)
        relative = track.rotations[1:][pairs] @ np.swapaxes(track.rotations[:-1][pairs], -1, -2)
        delta[pairs] = Rotation.from_matrix(relative).as_rotvec() if pairs.any() else np.empty((0, 3))
        omega = delta / dt[:, None]
        triples = pairs[:-1] & pairs[1:]
        accel = np.diff(omega, axis=0) / ((dt[:-1] + dt[1:]) / 2)[:, None]
        rotation = {"pairs": int(pairs.sum()), "triples": int(triples.sum()),
                    "angular_velocity_rms_rad_s": np.sqrt(np.mean(omega[pairs] ** 2, axis=0)).tolist() if pairs.any() else None,
                    "angular_acceleration_rms_rad_s2": np.sqrt(np.mean(accel[triples] ** 2, axis=0)).tolist() if triples.any() else None}
        first = np.sqrt(np.mean(delta[pairs] ** 2, axis=0)) if pairs.any() else None
        second = np.sqrt(np.mean(np.diff(delta, axis=0)[triples] ** 2, axis=0)) if triples.any() else None
        uniform = bool(pairs.any() and np.allclose(dt[pairs], np.median(dt[pairs]), rtol=1e-5, atol=1e-10))
        ratio = None
        if first is not None and second is not None and uniform:
            ratio = _nullable(np.divide(second, first, out=np.full(3, np.nan), where=first > 1e-15))
        rotation.update(rotation_increment_rms_rad=first.tolist() if first is not None else None,
                        rotation_second_difference_rms_rad=second.tolist() if second is not None else None,
                        uniform_sampling=uniform, second_over_first_difference_rms=ratio,
                        interpretation="world-axis rotation increments; white small-angle noise ratio is approximately sqrt(3)")
    return {"normalized_positions": position, "segment_scale_rms": scales,
            "raw_positions": raw_position, "scale_status": track.scale_status,
            "position_unit": "relative_unit" if track.scale_status == "relative" else "m",
            "rotation": rotation, "keyframe_ids_recorded": any("keyframe" in k for k in track.extras)}


def projection_comparison(raw, candidate, camera):
    """投影相对raw的移动量，以及对模型2D点的自洽误差；两者都不是图像真值。"""
    _same_measurement_timeline(candidate, raw)
    focal, center = np.array([camera["fx"], camera["fy"]]), np.array([camera["cx"], camera["cy"]])
    valid = raw.valid & np.all(raw.joints_camera[..., 2] > 1e-8, axis=-1)
    if not np.all(candidate.joints_camera[valid, :, 2] > 1e-8):
        raise ValueError("候选把原始可投影手移到镜头后，不能缩小投影比较样本")

    def project(track):
        points = track.joints_camera[valid]
        return points[..., :2] / points[..., 2:3] * focal + center

    a, b = project(raw), project(candidate)
    shifts = np.linalg.norm(b - a, axis=-1)
    result = {"kind": "model_projection_proxy;not_image_ground_truth", "valid_hands": int(valid.sum()),
              "displacement_from_raw_mean_px": float(shifts.mean()) if shifts.size else None,
              "displacement_from_raw_p95_px": float(np.quantile(shifts, .95)) if shifts.size else None,
              "displacement_from_raw_max_px": float(shifts.max()) if shifts.size else None}
    names = ("raw_keypoints_2d_crop", "crop_size", "crop_center")
    if all(name in raw.extras for name in names):
        keypoints = raw.extras[names[0]].copy()
        keypoints[:, 0, :, 0] *= -1
        observations = keypoints * raw.extras["crop_size"][:, :, None, None] + raw.extras["crop_center"][:, :, None]
        for name, xy in (("raw", a), ("candidate", b)):
            errors = np.linalg.norm(xy - observations[valid], axis=-1)
            result[name + "_model_2d_rmse_px"] = float(np.sqrt(np.mean(errors ** 2))) if errors.size else None
    return result
