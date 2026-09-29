"""几何数据、尺度检查和 57D 导出；模型原始输出通过 extras 原样保留。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCALE_STATUSES = frozenset({"relative", "metric_estimated", "metric_calibrated"})
HAND_ORDER = ("left", "right")
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
SCHEMA_VERSION = "ego.geometry.v1"


class GeometryError(ValueError):
    """坐标、时间轴或数组不符合约定。"""


class ScaleMismatchError(GeometryError):
    """没有足够依据把两个尺度相加。"""


def _shape(name: str, value: np.ndarray, expected: tuple[int, ...]) -> None:
    if value.shape != expected:
        raise GeometryError(f"{name} 形状应为 {expected}，实际为 {value.shape}")


def _boolean(name: str, value: np.ndarray) -> None:
    if value.dtype.kind != "b":
        raise GeometryError(f"{name} 必须是布尔数组，不能把未知值强制转成有效")


def _timestamps(value: np.ndarray) -> None:
    if value.ndim != 1 or not np.isfinite(value).all():
        raise GeometryError("timestamps_s 必须是一维有限数值")
    if np.any(np.diff(value) <= 0):
        raise GeometryError("timestamps_s 必须严格递增；不能静默去重或重排")


def _rotations(name: str, value: np.ndarray, valid: np.ndarray) -> None:
    active = value[valid]
    if not len(active):
        return
    if not np.isfinite(active).all():
        raise GeometryError(f"{name} 的有效帧必须全部有限")
    identity = np.swapaxes(active, -1, -2) @ active
    if not np.allclose(identity, np.eye(3), atol=1e-4, rtol=0):
        raise GeometryError(f"{name} 不是正交旋转矩阵")
    if not np.allclose(np.linalg.det(active), 1.0, atol=1e-4, rtol=0):
        raise GeometryError(f"{name} 必须属于 SO(3)，不能使用镜像矩阵")


def _metadata(scale_status: str, scale_id: str | None, extras: dict[str, np.ndarray]) -> None:
    if scale_status not in SCALE_STATUSES:
        raise GeometryError(f"未知 scale_status: {scale_status}")
    if scale_id is not None and (not isinstance(scale_id, str) or not scale_id.strip()):
        raise GeometryError("scale_id 必须是非空字符串或 None")
    for key, value in extras.items():
        if not isinstance(key, str) or not key:
            raise GeometryError("extras 的键必须是非空字符串")
        if np.asarray(value).dtype.hasobject:
            raise GeometryError(f"extras[{key!r}] 不支持对象数组；请使用数值或字符串数组")


@dataclass
class CameraTrack:
    """相机在世界坐标中的位置与旋转，位置单位由 scale_status / scale_id 声明。"""

    timestamps_s: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray  # R_world_camera
    valid: np.ndarray
    segment_ids: np.ndarray
    scale_status: str = "relative"
    scale_id: str | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps_s = np.asarray(self.timestamps_s, dtype=np.float64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.rotations = np.asarray(self.rotations, dtype=np.float64)
        self.valid = np.asarray(self.valid)
        self.segment_ids = np.asarray(self.segment_ids)
        self.extras = {key: np.asarray(value) for key, value in self.extras.items()}

    def validate(self) -> CameraTrack:
        _timestamps(self.timestamps_s)
        n = len(self.timestamps_s)
        _shape("positions", self.positions, (n, 3))
        _shape("rotations", self.rotations, (n, 3, 3))
        _shape("valid", self.valid, (n,))
        _shape("segment_ids", self.segment_ids, (n,))
        _boolean("valid", self.valid)
        if self.segment_ids.dtype.kind not in "iu" or np.any(self.segment_ids < 0):
            raise GeometryError("segment_ids 必须是非负整数")
        starts = np.r_[True, self.segment_ids[1:] != self.segment_ids[:-1]][:n]
        if len(np.unique(self.segment_ids[starts])) != int(starts.sum()):
            raise GeometryError("同一个 segment_id 不能在不连续片段中重复出现")
        if not np.isfinite(self.positions[self.valid]).all():
            raise GeometryError("有效相机位置必须全部有限")
        _rotations("rotations", self.rotations, self.valid)
        _metadata(self.scale_status, self.scale_id, self.extras)
        return self


@dataclass
class HandTrack:
    """左右手的真实关节坐标；joints_camera[:, :, 0] 是腕点，不是模型平移参数。"""

    timestamps_s: np.ndarray
    joints_camera: np.ndarray  # T, left/right, MANO-compatible 21 joints, xyz
    wrist_rotations_camera: np.ndarray  # R_camera_wrist
    valid: np.ndarray
    inferred: np.ndarray
    scale_status: str = "metric_estimated"
    scale_id: str | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps_s = np.asarray(self.timestamps_s, dtype=np.float64)
        self.joints_camera = np.asarray(self.joints_camera, dtype=np.float64)
        self.wrist_rotations_camera = np.asarray(self.wrist_rotations_camera, dtype=np.float64)
        self.valid = np.asarray(self.valid)
        self.inferred = np.asarray(self.inferred)
        self.extras = {key: np.asarray(value) for key, value in self.extras.items()}

    def validate(self) -> HandTrack:
        _timestamps(self.timestamps_s)
        n = len(self.timestamps_s)
        _shape("joints_camera", self.joints_camera, (n, 2, 21, 3))
        _shape("wrist_rotations_camera", self.wrist_rotations_camera, (n, 2, 3, 3))
        _shape("valid", self.valid, (n, 2))
        _shape("inferred", self.inferred, (n, 2))
        _boolean("valid", self.valid)
        _boolean("inferred", self.inferred)
        if not np.isfinite(self.joints_camera[self.valid]).all():
            raise GeometryError("有效手的关节坐标必须全部有限")
        _rotations("wrist_rotations_camera", self.wrist_rotations_camera, self.valid)
        _metadata(self.scale_status, self.scale_id, self.extras)
        return self


def _same_timeline(camera: CameraTrack, hands: HandTrack) -> None:
    if not np.array_equal(camera.timestamps_s, hands.timestamps_s):
        raise GeometryError("相机与手的时间轴必须精确匹配；请在上游显式对齐，禁止暗中插值")


def rotation_6d(rotations: np.ndarray) -> np.ndarray:
    """前两列按列连接：[R00, R10, R20, R01, R11, R21]。"""
    value = np.asarray(rotations)
    if value.shape[-2:] != (3, 3):
        raise GeometryError("旋转矩阵最后两维必须为 3x3")
    return np.concatenate([value[..., :, 0], value[..., :, 1]], axis=-1)


def rebase_camera_track(camera: CameraTrack) -> CameraTrack:
    """各段首个有效相机帧为局部世界原点；不跨 SLAM 断段拼接。"""
    camera.validate()
    positions = np.full_like(camera.positions, np.nan)
    rotations = np.full_like(camera.rotations, np.nan)
    origins = np.full(len(camera.timestamps_s), -1, dtype=np.int64)
    for segment in np.unique(camera.segment_ids):
        members = camera.segment_ids == segment
        indices = np.flatnonzero(members & camera.valid)
        if not len(indices):
            continue
        origin = indices[0]
        inverse = camera.rotations[origin].T
        positions[indices] = np.einsum(
            "ij,nj->ni", inverse, camera.positions[indices] - camera.positions[origin]
        )
        rotations[indices] = inverse @ camera.rotations[indices]
        origins[members] = origin
    extras = dict(camera.extras)
    extras["world_origin_frame_indices"] = origins
    return CameraTrack(
        camera.timestamps_s.copy(),
        positions,
        rotations,
        camera.valid.copy(),
        camera.segment_ids.copy(),
        camera.scale_status,
        camera.scale_id,
        extras,
    ).validate()


def scales_compatible(camera: CameraTrack, hands: HandTrack) -> bool:
    """同一个 scale_id 表示上游已经建立了共同尺度，不能只因为都声称是米就融合。"""
    return bool(
        camera.scale_id and camera.scale_id == hands.scale_id and camera.scale_status == hands.scale_status
    )


def fuse_world_hands(camera: CameraTrack, hands: HandTrack) -> tuple[np.ndarray, np.ndarray]:
    """在传入的世界坐标系融合，尺度不一致时明确拒绝；返回坐标和 T×2 有效标记。"""
    camera.validate()
    hands.validate()
    _same_timeline(camera, hands)
    if not scales_compatible(camera, hands):
        raise ScaleMismatchError("相机与手必须有相同的非空 scale_id 和 scale_status 才能融合")
    valid = camera.valid[:, None] & hands.valid
    with np.errstate(invalid="ignore"):
        joints = np.einsum("tij,thkj->thki", camera.rotations, hands.joints_camera)
        joints += camera.positions[:, None, None, :]
    joints[~valid] = np.nan
    return joints, valid


def export_57d(camera: CameraTrack, hands: HandTrack) -> dict[str, np.ndarray]:
    """按原始时间轴导出 57D；各段局部世界化，尺度不一致时仍可导出独立坐标块。"""
    camera.validate()
    hands.validate()
    _same_timeline(camera, hands)
    local_camera = rebase_camera_track(camera)
    n = len(camera.timestamps_s)
    features = np.full((n, 57), np.nan, dtype=np.float64)
    features[:, :3] = local_camera.positions
    features[:, 3:9] = rotation_6d(local_camera.rotations)
    for hand in range(2):
        wrist = hands.joints_camera[:, hand, 0]
        tips = hands.joints_camera[:, hand, FINGERTIP_INDICES, :]
        rotation = hands.wrist_rotations_camera[:, hand]
        # 行向量写法：(tip_camera - wrist_camera) @ R_camera_wrist。
        with np.errstate(invalid="ignore"):
            local_tips = np.einsum("nki,nij->nkj", tips - wrist[:, None, :], rotation)
        start = 9 + 24 * hand
        features[:, start : start + 15] = local_tips.reshape(n, 15)
        features[:, start + 15 : start + 18] = wrist
        features[:, start + 18 : start + 24] = rotation_6d(rotation)
        features[~hands.valid[:, hand], start : start + 24] = np.nan
    valid = np.column_stack((camera.valid, hands.valid))
    feature_valid = np.repeat(valid, [9, 24, 24], axis=1)
    features[~feature_valid] = np.nan
    compatible = scales_compatible(camera, hands)
    world_joints = np.full_like(hands.joints_camera, np.nan)
    world_valid = np.zeros_like(hands.valid)
    if compatible:
        world_joints, world_valid = fuse_world_hands(local_camera, hands)
    return {
        "timestamps_s": camera.timestamps_s.copy(),
        "features_57d": features,
        "valid": valid,
        "feature_valid": feature_valid,
        "hand_inferred": hands.inferred.copy(),
        "segment_ids": camera.segment_ids.copy(),
        "world_origin_frame_indices": local_camera.extras["world_origin_frame_indices"],
        "world_joints": world_joints,
        "world_valid": world_valid,
        "scale_compatible": np.array(compatible),
        "camera_scale_status": np.array(camera.scale_status),
        "camera_scale_id": np.array(camera.scale_id or ""),
        "hand_scale_status": np.array(hands.scale_status),
        "hand_scale_id": np.array(hands.scale_id or ""),
        "world_unit": np.array(
            ("shared_relative_unit" if camera.scale_status == "relative" else "m")
            if compatible
            else "unavailable"
        ),
        "schema_version": np.array(SCHEMA_VERSION),
    }


def _save_track(path: str | Path, track: CameraTrack | HandTrack, kind: str) -> Path:
    track.validate()
    fields = (
        ("timestamps_s", "positions", "rotations", "valid", "segment_ids")
        if kind == "camera"
        else ("timestamps_s", "joints_camera", "wrist_rotations_camera", "valid", "inferred")
    )
    arrays = {key: getattr(track, key) for key in fields}
    arrays.update(
        {
            "schema_version": np.array(SCHEMA_VERSION),
            "kind": np.array(kind),
            "scale_status": np.array(track.scale_status),
            "scale_id": np.array(track.scale_id or ""),
        }
    )
    arrays.update({"extra/" + key: value for key, value in track.extras.items()})
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 用文件对象，避免 NumPy 对非 .npz 临时文件名偷偷补后缀。
    with destination.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    return destination


def save_camera_track(path: str | Path, track: CameraTrack) -> Path:
    return _save_track(path, track, "camera")


def save_hand_track(path: str | Path, track: HandTrack) -> Path:
    return _save_track(path, track, "hands")


def _load_track(path: str | Path, kind: str) -> CameraTrack | HandTrack:
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema_version"]) != SCHEMA_VERSION or str(data["kind"]) != kind:
            raise GeometryError("轨迹文件类型或 schema_version 不兼容")
        fields = (
            ("timestamps_s", "positions", "rotations", "valid", "segment_ids")
            if kind == "camera"
            else ("timestamps_s", "joints_camera", "wrist_rotations_camera", "valid", "inferred")
        )
        values = {key: data[key] for key in fields}
        values.update(
            scale_status=str(data["scale_status"]),
            scale_id=str(data["scale_id"]) or None,
            extras={key[6:]: data[key] for key in data.files if key.startswith("extra/")},
        )
    cls = CameraTrack if kind == "camera" else HandTrack
    return cls(**values).validate()


def load_camera_track(path: str | Path) -> CameraTrack:
    return _load_track(path, "camera")  # type: ignore[return-value]


def load_hand_track(path: str | Path) -> HandTrack:
    return _load_track(path, "hands")  # type: ignore[return-value]


def write_57d_parquet(
    path: str | Path, data: dict[str, np.ndarray], *, metadata: dict[str, Any] | None = None
) -> Path:
    """分片由调度层负责；schema 元数据记录坐标和单位，固定长度数组保留 NaN。"""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Parquet 导出需要安装 pyarrow") from error
    n = len(data["timestamps_s"])
    _shape("features_57d", data["features_57d"], (n, 57))
    _shape("valid", data["valid"], (n, 3))
    _shape("hand_inferred", data["hand_inferred"], (n, 2))
    columns: dict[str, Any] = {}
    for name, value in data.items():
        value = np.asarray(value)
        if value.ndim == 0:
            continue
        if len(value) != n:
            raise GeometryError(f"{name} 不在同一时间轴")
        if value.ndim == 1:
            columns[name] = pa.array(value)
        else:
            width = int(np.prod(value.shape[1:]))
            columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(value.reshape(-1)), width)
    description = {
        "schema_version": SCHEMA_VERSION,
        "hand_order": HAND_ORDER,
        "fingertip_indices": FINGERTIP_INDICES,
        "rotation_6d": "first_column_then_second_column",
        "world_frame": "first_valid_camera_frame_of_each_segment",
        "features_layout": "camera_t3_r6,left_tips15_wrist_t3_r6,right_tips15_wrist_t3_r6",
        "shapes": {
            key: list(np.asarray(value).shape[1:])
            for key, value in data.items()
            if np.asarray(value).ndim > 1
        },
        "scales": {
            key: np.asarray(value).item() for key, value in data.items() if np.asarray(value).ndim == 0
        },
        "provenance": metadata or {},
    }
    table = pa.table(columns).replace_schema_metadata(
        {b"ego.geometry": json.dumps(description, ensure_ascii=False).encode("utf-8")}
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, destination, compression="zstd")
    return destination


def _motion_stats(
    positions: np.ndarray, timestamps: np.ndarray, valid: np.ndarray, segments: np.ndarray | None = None
) -> dict[str, Any]:
    usable = valid[1:] & valid[:-1]
    if segments is not None:
        usable &= segments[1:] == segments[:-1]
    delta_t = np.diff(timestamps)
    velocity = np.full((len(delta_t), 3), np.nan)
    velocity[usable] = np.diff(positions, axis=0)[usable] / delta_t[usable, None]
    speeds = np.linalg.norm(velocity[usable], axis=-1)
    adjacent = usable[1:] & usable[:-1]
    acceleration = np.diff(velocity, axis=0)[adjacent] / ((delta_t[1:] + delta_t[:-1]) / 2)[adjacent, None]
    if len(speeds):
        median = np.median(speeds)
        mad = np.median(np.abs(speeds - median))
        outliers = int(np.count_nonzero(speeds > median + max(6 * 1.4826 * mad, 1e-9)))
    else:
        outliers = 0
    return {
        "adjacent_valid_pairs": int(usable.sum()),
        "speed_p95_units_per_s": float(np.percentile(speeds, 95)) if len(speeds) else None,
        "acceleration_rms_units_per_s2": float(np.sqrt(np.mean(np.sum(acceleration**2, axis=-1))))
        if len(acceleration)
        else None,
        "speed_outlier_count": outliers,
    }


def quality_summary(camera: CameraTrack, hands: HandTrack) -> dict[str, Any]:
    """覆盖率与运动统计；加速度只是抖动线索，不能代替真值误差。"""
    camera.validate()
    hands.validate()
    _same_timeline(camera, hands)
    n = len(camera.timestamps_s)
    hand_reports = {}
    for index, side in enumerate(HAND_ORDER):
        hand_reports[side] = {
            "coverage": float(hands.valid[:, index].mean()) if n else 0.0,
            "inferred_fraction": float(
                (hands.valid[:, index] & hands.inferred[:, index]).sum() / max(1, hands.valid[:, index].sum())
            ),
            **_motion_stats(hands.joints_camera[:, index, 0], hands.timestamps_s, hands.valid[:, index]),
        }
    return {
        "frames": n,
        "duration_s": float(np.ptp(camera.timestamps_s)) if n else 0.0,
        "camera": {
            "coverage": float(camera.valid.mean()) if n else 0.0,
            "segments": len(np.unique(camera.segment_ids)),
            **_motion_stats(camera.positions, camera.timestamps_s, camera.valid, camera.segment_ids),
        },
        "hands": hand_reports,
        "camera_scale_status": camera.scale_status,
        "hand_scale_status": hands.scale_status,
        "world_fusion_allowed": scales_compatible(camera, hands),
        "note": "速度与加速度使用各自声明的尺度；异常值仅供复核，不自动删帧。",
    }


def _angle_degrees(rotations: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def trajectory_errors(
    predicted: CameraTrack, reference: CameraTrack, *, rigid_align: bool = False
) -> dict[str, Any]:
    """ATE/RPE：仅允许不缩放的刚体对齐，避免把尺度误差从指标中抹掉。"""
    predicted.validate()
    reference.validate()
    if not np.array_equal(predicted.timestamps_s, reference.timestamps_s):
        raise GeometryError("评估时间轴必须精确匹配")
    if not np.array_equal(predicted.segment_ids, reference.segment_ids):
        raise GeometryError("评估需预先划定相同的轨迹分段")
    both_metric = predicted.scale_status.startswith("metric_") and reference.scale_status.startswith(
        "metric_"
    )
    shared_relative = (
        predicted.scale_status == reference.scale_status == "relative"
        and predicted.scale_id
        and predicted.scale_id == reference.scale_id
    )
    if not (both_metric or shared_relative):
        raise ScaleMismatchError("评估要求双方为米制，或为有相同 scale_id 的共同相对尺度")
    positions = predicted.positions.copy()
    rotations = predicted.rotations.copy()
    valid = predicted.valid & reference.valid
    if rigid_align:
        for segment in np.unique(predicted.segment_ids):
            indices = np.flatnonzero(valid & (predicted.segment_ids == segment))
            if len(indices) < 3:
                raise GeometryError("每段刚体对齐至少需要三个有效对应点")
            x, y = positions[indices], reference.positions[indices]
            cx, cy = x.mean(axis=0), y.mean(axis=0)
            if np.linalg.matrix_rank(x - cx, tol=1e-10) < 2:
                raise GeometryError("共线或静止轨迹不能唯一确定位置刚体对齐")
            u, _, vt = np.linalg.svd((x - cx).T @ (y - cy))
            correction = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
            rotation = vt.T @ correction @ u.T
            positions[indices] = (x - cx) @ rotation.T + cy
            rotations[indices] = rotation @ rotations[indices]
    absolute = np.linalg.norm(positions[valid] - reference.positions[valid], axis=-1)
    orientation = _angle_degrees(np.swapaxes(reference.rotations[valid], -1, -2) @ rotations[valid])
    paired = valid[:-1] & valid[1:] & (predicted.segment_ids[:-1] == predicted.segment_ids[1:])
    indices = np.flatnonzero(paired)
    inverse_pred = np.swapaxes(rotations[indices], -1, -2)
    inverse_ref = np.swapaxes(reference.rotations[indices], -1, -2)
    dp = np.einsum("nij,nj->ni", inverse_pred, positions[indices + 1] - positions[indices])
    dr = np.einsum("nij,nj->ni", inverse_ref, reference.positions[indices + 1] - reference.positions[indices])
    rp = inverse_pred @ rotations[indices + 1]
    rr = inverse_ref @ reference.rotations[indices + 1]
    relative_translation = np.linalg.norm(dp - dr, axis=-1)
    relative_rotation = _angle_degrees(np.swapaxes(rr, -1, -2) @ rp)

    def rmse(values: np.ndarray) -> float | None:
        return float(np.sqrt(np.mean(values**2))) if len(values) else None

    return {
        "valid_frames": int(valid.sum()),
        "valid_pairs": int(paired.sum()),
        "unit": "m" if both_metric else "shared_relative_unit",
        "alignment": "SE3_per_segment" if rigid_align else "none",
        "ate_rmse": rmse(absolute),
        "orientation_rmse_deg": rmse(orientation),
        "rpe_translation_rmse": rmse(relative_translation),
        "rpe_rotation_rmse_deg": rmse(relative_rotation),
    }
