"""按真实时间平滑手部轨迹；原始模型 extras、有效标记和骨长保持不变。

One Euro 使用 Casiez 等人的公开低通/导数自适应公式；参考
https://gery.casiez.net/1euro/ 和其 BSD 许可的官方 Python 实现。
这里在旋转空间和腕系骨段方向上组合这些公式，不平均 57D 或旋转矩阵。
local_poly 是按真实 PTS 的局部二阶最小二乘拟合，均匀采样时对应
Savitzky--Golay 的思路；不会把可变帧率误当成固定帧间隔。

本算子不检测剪切或手身份。调用方应提供 hand_temporal_break_before。
按原始每帧骨长递归重建只保证骨长，不等于 MANO/关节角的生理约束。
"""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import GeometryError, HandTrack

VERSION = "ego.hand_temporal.v2"
# WiLoR 输出已经转换到 MANO-compatible 的 21 点顺序，每个手指从腕开始。
PARENTS = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19])
DEFAULT_CONFIG: dict[str, Any] = {
    "method": "local_poly",
    "window_s": 0.12,
    "polynomial_order": 2,
    "max_gap_s": 0.1,
    "derivative_cutoff": 1.0,
    "translation": {"min_cutoff": 2.0, "beta": 5.0},
    "rotation": {"min_cutoff": 2.0, "beta": 0.5},
    "articulation": {"min_cutoff": 2.0, "beta": 0.5},
    "translation_space": "xyz",
    "depth_window_s": 0.3,
    "depth": {"min_cutoff": 1.0, "beta": 1.0},
    "bridge_gap_s": 0.2,
    "joint_acceleration_weight": 1e-10,
    "joint_huber_delta_px": 5.0,
    "joint_irls_iterations": 4,
}


def _number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError(f"{name} 必须是有限数值")
    result = float(value)
    if not np.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        raise GeometryError(f"{name} 必须是{'非负' if allow_zero else '正'}有限数值")
    return result


def validate_temporal_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """补齐默认值并严格检查参数，返回独立且可 JSON 序列化的配置。"""
    if config is not None and not isinstance(config, Mapping):
        raise GeometryError("手部时序配置必须是对象")
    supplied = dict(config or {})
    unknown = set(supplied) - set(DEFAULT_CONFIG)
    if unknown:
        raise GeometryError(f"未知手部时序参数: {sorted(unknown)}")
    result = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in supplied.items():
        if key in ("translation", "rotation", "articulation", "depth"):
            if not isinstance(value, Mapping) or set(value) - {"min_cutoff", "beta"}:
                raise GeometryError(f"{key} 仅支持 min_cutoff 和 beta")
            result[key].update(value)
        else:
            result[key] = value
    if result["method"] not in ("one_euro", "local_poly", "joint_solve"):
        raise GeometryError("method 仅支持 one_euro、local_poly 或 joint_solve")
    if result["translation_space"] not in ("xyz", "ray"):
        raise GeometryError("translation_space 仅支持 xyz 或 ray")
    if result["method"] == "joint_solve" and result["translation_space"] != "xyz":
        raise GeometryError("joint_solve 直接求解相机系腕位置，不支持 translation_space=ray")
    iterations = result["joint_irls_iterations"]
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= 20:
        raise GeometryError("joint_irls_iterations 必须是 1 到 20 的整数")
    order = result["polynomial_order"]
    if isinstance(order, bool) or not isinstance(order, int) or order != 2:
        raise GeometryError("polynomial_order 当前只支持二阶拟合，即 2")
    for name in ("window_s", "max_gap_s", "derivative_cutoff", "depth_window_s", "joint_huber_delta_px"):
        result[name] = _number(result[name], name)
    for name in ("bridge_gap_s", "joint_acceleration_weight"):
        result[name] = _number(result[name], name, allow_zero=True)
    for name in ("translation", "rotation", "articulation", "depth"):
        result[name]["min_cutoff"] = _number(result[name]["min_cutoff"], f"{name}.min_cutoff")
        result[name]["beta"] = _number(result[name]["beta"], f"{name}.beta", allow_zero=True)
    return result


def _breaks(track: HandTrack) -> np.ndarray:
    n = len(track.timestamps_s)
    value = track.extras.get("hand_temporal_break_before", np.zeros((n, 2), dtype=bool))
    if value.dtype.kind != "b" or value.shape not in ((n,), (n, 2)):
        raise GeometryError("hand_temporal_break_before 必须是 (N,) 或 (N,2) 布尔数组")
    return np.repeat(value[:, None], 2, axis=1) if value.ndim == 1 else value


def _segments(
    track: HandTrack, hand: int, breaks: np.ndarray, max_gap: float, bridge_gap: float = 0.0,
) -> list[np.ndarray]:
    valid = np.flatnonzero(track.valid[:, hand])
    if not len(valid):
        return []
    missing = np.diff(valid) != 1
    elapsed = np.diff(track.timestamps_s[valid])
    if bridge_gap:
        # 缺口帧没有观测，不参与解；显式剪切标记即使落在缺口内也必须生效。
        cumulative = np.cumsum(breaks[:, hand], dtype=np.int64)
        explicit = cumulative[valid[1:]] != cumulative[valid[:-1]]
        gap_restart = np.where(missing, elapsed > bridge_gap, elapsed > max_gap)
    else:
        explicit = breaks[valid[1:], hand]
        gap_restart = missing | (elapsed > max_gap)
    restart = (
        gap_restart
        | explicit
        | (track.inferred[valid[1:], hand] != track.inferred[valid[:-1], hand])
    )
    return np.split(valid, np.flatnonzero(restart) + 1)


def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))


def _normalize_directions(values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norm, out=fallback.copy(), where=norm > 1e-12)


def _one_euro_vectors(
    times: np.ndarray, values: np.ndarray, parameters: dict[str, float], derivative_cutoff: float,
    *, unit: bool = False,
) -> np.ndarray:
    output = values.copy()
    derivative = np.zeros_like(values[0])
    for i in range(1, len(values)):
        dt = float(times[i] - times[i - 1])
        derivative += _alpha(derivative_cutoff, dt) * ((values[i] - values[i - 1]) / dt - derivative)
        # 向量速度的模确定同一个 alpha，避免坐标轴旋转改变滤波强度。
        cutoff = parameters["min_cutoff"] + parameters["beta"] * np.linalg.norm(derivative, axis=-1)
        alpha = np.asarray(_alpha(cutoff, dt))[..., None]
        output[i] = output[i - 1] + alpha * (values[i] - output[i - 1])
        if unit:
            output[i] = _normalize_directions(output[i], values[i])
    return output


def _one_euro_rotations(
    times: np.ndarray, matrices: np.ndarray, parameters: dict[str, float], derivative_cutoff: float,
) -> np.ndarray:
    output = matrices.copy()
    angular_speed = 0.0
    for i in range(1, len(matrices)):
        dt = float(times[i] - times[i - 1])
        change = Rotation.from_matrix(matrices[i - 1].T @ matrices[i]).as_rotvec()
        speed = float(np.linalg.norm(change) / dt)
        angular_speed += _alpha(derivative_cutoff, dt) * (speed - angular_speed)
        alpha = float(_alpha(parameters["min_cutoff"] + parameters["beta"] * angular_speed, dt))
        # 最短旋转插值直接处理 SO(3)，跨全局 +/- pi 或四元数符号不会跳到反方向。
        residual = Rotation.from_matrix(output[i - 1].T @ matrices[i]).as_rotvec()
        output[i] = output[i - 1] @ Rotation.from_rotvec(alpha * residual).as_matrix()
    return output


def _local_windows(times: np.ndarray, window_s: float, order: int) -> list[tuple[int, int, np.ndarray]]:
    coefficients = OrderedDict()
    cache_enabled, probes, hits = True, 0, 0
    windows = []
    span = min(window_s, float(times[-1] - times[0]))
    for value in times:
        # 在段首/段尾平移窗口，避免首尾只能用一两个点；仍不越过连续段边界。
        lower = max(float(times[0]), min(float(value) - span / 2, float(times[-1]) - span))
        upper = lower + span
        lo = int(np.searchsorted(times, lower - 1e-10, side="left"))
        hi = int(np.searchsorted(times, upper + 1e-10, side="right"))
        centered = times[lo:hi] - value
        scale = max(float(np.max(np.abs(centered))), 1e-12)
        degree = min(order, hi - lo - 1)
        design = np.vander(centered / scale, N=degree + 1, increasing=True)
        # 第一行给出在中心时刻 t=0 的拟合值；显式使用真实时间，支持 VFR。
        # 只复用完整设计矩阵逐字节相同的系数，绝不舍入时间或按名义 FPS 套模板。
        key = (design.dtype.str, design.shape, design.tobytes()) if cache_enabled else None
        weights = coefficients.get(key) if cache_enabled else None
        if weights is None:
            weights = np.linalg.pinv(design)[0]
            weights.flags.writeable = False
            if cache_enabled:
                coefficients[key] = weights
                if len(coefficients) > 1024:
                    coefficients.popitem(last=False)
        elif cache_enabled:
            hits += 1
            coefficients.move_to_end(key)
        if cache_enabled:
            probes += 1
            # 不规则时间轴通常没有复用；低命中时撤掉本段缓存及后续序列化开销。
            if probes >= 256 and hits / probes < 0.05:
                coefficients.clear()
                cache_enabled = False
        windows.append((lo, hi, weights))
    return windows


def _local_vectors(values: np.ndarray, windows: list[tuple[int, int, np.ndarray]]) -> np.ndarray:
    output = np.empty_like(values)
    for i, (lo, hi, weights) in enumerate(windows):
        output[i] = np.tensordot(weights, values[lo:hi], axes=(0, 0))
    return output


def _local_rotations(matrices: np.ndarray, windows: list[tuple[int, int, np.ndarray]]) -> np.ndarray:
    output = np.empty_like(matrices)
    for i, (lo, hi, weights) in enumerate(windows):
        relative = np.swapaxes(matrices[i], -1, -2) @ matrices[lo:hi]
        tangent = Rotation.from_matrix(relative).as_rotvec()
        output[i] = matrices[i] @ Rotation.from_rotvec(weights @ tangent).as_matrix()
    return output


def _smooth_segment(
    times: np.ndarray, joints: np.ndarray, rotations: np.ndarray, config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if len(times) <= 1:
        return joints.copy(), rotations.copy()
    root = joints[:, 0]
    # 腕局部坐标里处理每个骨段方向，分离整体运动与手指的相对运动。
    local = np.einsum("nki,nij->nkj", joints - root[:, None, :], rotations)
    bones = local[:, 1:] - local[:, PARENTS[1:]]
    lengths = np.linalg.norm(bones, axis=-1, keepdims=True)
    directions = np.divide(bones, lengths, out=np.zeros_like(bones), where=lengths > 1e-12)
    if config["method"] == "one_euro":
        derivative = config["derivative_cutoff"]
        smoothed_root = _one_euro_vectors(times, root, config["translation"], derivative)
        smoothed_rotations = _one_euro_rotations(times, rotations, config["rotation"], derivative)
        smoothed_directions = _one_euro_vectors(
            times, directions, config["articulation"], derivative, unit=True,
        )
    else:
        windows = _local_windows(times, config["window_s"], config["polynomial_order"])
        smoothed_root = _local_vectors(root, windows)
        smoothed_rotations = _local_rotations(rotations, windows)
        smoothed_directions = _normalize_directions(_local_vectors(directions, windows), directions)
    if config["translation_space"] == "ray":
        if np.any(root[:, 2] <= 0):
            raise GeometryError("ray 平滑要求有效腕点的深度为正")
        rays = np.column_stack((root[:, :2] / root[:, 2:3], np.log(root[:, 2])))
        if config["method"] == "one_euro":
            uv = _one_euro_vectors(times, rays[:, :2], config["translation"], derivative)
            depth = _one_euro_vectors(times, rays[:, 2:3], config["depth"], derivative)[:, 0]
        else:
            uv = _local_vectors(rays[:, :2], windows)
            depth = _local_vectors(
                rays[:, 2], _local_windows(times, config["depth_window_s"], config["polynomial_order"]),
            )
        with np.errstate(over="ignore", under="ignore"):
            z = np.exp(depth)
        if not np.isfinite(z).all() or np.any(z <= 0):
            raise GeometryError("ray 深度平滑产生不可表示的正深度，请检查输入或缩短窗口")
        smoothed_root = np.column_stack((uv * z[:, None], z))
    # 若某条骨段原长为 0，方向没有定义。保守保留该骨段在这一连续段内的原方向，
    # 不让未定义方向污染邻帧；长度仍逐帧原样保存。正常 MANO 骨架不触发此分支。
    degenerate = np.any(lengths[..., 0] <= 1e-12, axis=0)
    smoothed_directions[:, degenerate] = directions[:, degenerate]
    reconstructed = np.zeros_like(local)
    for joint in range(1, 21):
        reconstructed[:, joint] = (
            reconstructed[:, PARENTS[joint]] + smoothed_directions[:, joint - 1] * lengths[:, joint - 1]
        )
    camera_joints = np.einsum("nij,nkj->nki", smoothed_rotations, reconstructed)
    camera_joints += smoothed_root[:, None, :]
    return camera_joints, smoothed_rotations


def _camera_intrinsics(calibration: Any) -> dict[str, float]:
    """接收流水线 calibration JSON，或显式的 3x3 内参矩阵。"""
    if isinstance(calibration, Mapping):
        value = calibration.get("camera", calibration)
        if not isinstance(value, Mapping):
            raise GeometryError("calibration.camera 必须是内参对象")
        if all(key in value for key in ("fx", "fy", "cx", "cy")):
            try:
                camera = {key: float(value[key]) for key in ("fx", "fy", "cx", "cy")}
            except (TypeError, ValueError) as exc:
                raise GeometryError("相机内参必须是有限数值") from exc
        else:
            matrix = value.get("K", value.get("camera_matrix"))
            if matrix is None:
                raise GeometryError("joint_solve 需要 calibration.camera 的 fx/fy/cx/cy 或 K")
            camera = _camera_intrinsics(matrix)
    elif calibration is not None:
        try:
            matrix = np.asarray(getattr(calibration, "K", calibration), dtype=float)
        except (TypeError, ValueError) as exc:
            raise GeometryError("joint_solve 内参矩阵必须为 3x3") from exc
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.array_equal(
            matrix[2], [0, 0, 1]
        ) or matrix[0, 1] != 0 or matrix[1, 0] != 0:
            raise GeometryError("joint_solve 仅支持无 skew 的 3x3 针孔内参")
        camera = dict(zip(("fx", "fy", "cx", "cy"), matrix[[0, 1, 0, 1], [0, 1, 2, 2]]))
    else:
        raise GeometryError("joint_solve 需要 calibration 内参，不能猜测焦距")
    if not np.isfinite(list(camera.values())).all() or camera["fx"] <= 0 or camera["fy"] <= 0:
        raise GeometryError("相机焦距必须是有限正数，主点必须有限")
    return camera


def _joint_observations(track: HandTrack) -> tuple[np.ndarray, str]:
    """只读原始观测；投影自身关节的替代观测应由评测端显式提供并标记。"""
    n = len(track.timestamps_s)
    full = track.extras.get("raw_keypoints_2d_full")
    if full is not None:
        pixels = np.asarray(full, dtype=float)
        if pixels.shape != (n, 2, 21, 2):
            raise GeometryError("raw_keypoints_2d_full 必须是 (N,2,21,2)")
        source = "raw_keypoints_2d_full"
    else:
        names = ("raw_keypoints_2d_crop", "crop_center", "crop_size")
        if any(name not in track.extras for name in names):
            raise GeometryError("joint_solve 需要原始 2D 观测和裁切参数，不能静默改用自身投影")
        crop, center, size = (np.asarray(track.extras[name], dtype=float) for name in names)
        if crop.shape != (n, 2, 21, 2) or center.shape != (n, 2, 2) or size.shape != (n, 2):
            raise GeometryError("joint_solve 的原始 2D 点或裁切参数形状错误")
        if not np.isfinite(center[track.valid]).all() or not np.isfinite(size[track.valid]).all() or np.any(
            size[track.valid] <= 0
        ):
            raise GeometryError("有效手的裁切中心必须有限，尺寸必须为正")
        from .backends.wilor import crop_keypoints_to_pixels

        pixels = np.full_like(crop, np.nan)
        for frame, hand in np.argwhere(track.valid):
            pixels[frame, hand] = crop_keypoints_to_pixels(
                crop[frame, hand], center[frame, hand], size[frame, hand], right=bool(hand),
            )
        source = "raw_keypoints_2d_crop"
    if not np.isfinite(pixels[track.valid]).all():
        raise GeometryError("joint_solve 的有效手必须有完整有限的 21 个 2D 观测")
    return pixels, source


def _joint_roots(
    times: np.ndarray, relative_joints: np.ndarray, raw_roots: np.ndarray,
    pixels: np.ndarray, camera: dict[str, float], config: dict[str, Any],
) -> np.ndarray:
    """解块五对角的正规方程，内存随帧数线性增长；Huber 以像素残差计权。"""
    import warnings

    from scipy import sparse
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    from .backends.wilor import translation_system

    n = len(times)
    normalized = (pixels - [camera["cx"], camera["cy"]]) / [camera["fx"], camera["fy"]]
    systems, targets = zip(*(translation_system(j, p) for j, p in zip(relative_joints, normalized)))
    systems, targets = np.asarray(systems), np.asarray(targets)
    if np.any(np.linalg.matrix_rank(systems) != 3):
        raise GeometryError("joint_solve 的 2D 观测退化，不能确定腕深度")
    # 以线性轨迹为基线求残差，减少长时间轴和大正则项造成的消减误差。
    baseline = raw_roots.copy()
    if n > 1:
        baseline = raw_roots[0] + (raw_roots[-1] - raw_roots[0]) * (
            (times - times[0]) / (times[-1] - times[0])
        )[:, None]
    shifted_targets = targets - np.einsum("nki,ni->nk", systems, baseline)
    if n > 2 and config["joint_acceleration_weight"]:
        dt = np.diff(times)
        span = (dt[:-1] + dt[1:]) / 2
        coefficients = np.column_stack((1 / dt[:-1], -1 / dt[:-1] - 1 / dt[1:], 1 / dt[1:]))
        coefficients /= span[:, None]
        # dt 积分避免同样轨迹因 FPS 或 VFR 变化而改变正则强度。
        acceleration = sparse.coo_matrix(
            ((coefficients * np.sqrt(span[:, None])).ravel(),
             (np.repeat(np.arange(n - 2), 3), (np.arange(n - 2)[:, None] + np.arange(3)).ravel())),
            shape=(n - 2, n),
        ).tocsr()
        regularizer = sparse.kron(acceleration.T @ acceleration, sparse.eye(3), format="csc")
        regularizer *= config["joint_acceleration_weight"]
    else:
        regularizer = sparse.csc_matrix((3 * n, 3 * n))
    if n > 1:
        dt = np.diff(times)
        duration_weights = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]
    else:
        duration_weights = np.ones(1)
    row = np.broadcast_to(np.arange(n)[:, None, None] * 3 + np.arange(3)[None, :, None], (n, 3, 3))
    col = np.broadcast_to(np.arange(n)[:, None, None] * 3 + np.arange(3)[None, None, :], (n, 3, 3))
    weights = np.ones((n, 21))
    result = raw_roots.copy()
    for _ in range(config["joint_irls_iterations"]):
        equation_weights = np.repeat(weights, 2, axis=1) * duration_weights[:, None] / 42
        hessian = np.einsum("nki,nk,nkj->nij", systems, equation_weights, systems)
        normal = sparse.coo_matrix((hessian.ravel(), (row.ravel(), col.ravel())), shape=(n * 3, n * 3))
        rhs = np.einsum("nki,nk,nk->ni", systems, equation_weights, shifted_targets)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                delta = spsolve(normal.tocsc() + regularizer, rhs.ravel()).reshape(n, 3)
        except (MatrixRankWarning, RuntimeError, ValueError) as exc:
            raise GeometryError("joint_solve 稀疏方程求解失败") from exc
        result = baseline + delta
        if not np.isfinite(result).all():
            raise GeometryError("joint_solve 返回非有限腕位置")
        points = relative_joints + result[:, None]
        depth = points[..., 2:3]
        projected = np.divide(points[..., :2], depth, out=np.full_like(points[..., :2], np.inf),
                              where=depth > 1e-8)
        projected = projected * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
        errors = np.linalg.norm(projected - pixels, axis=-1)
        # 极坏观测不能把整个数据块权重清零，否则稀疏方程可能失去锚点。
        weights = np.clip(config["joint_huber_delta_px"] / np.maximum(errors, 1e-12), 1e-12, 1.0)
    return result


def filter_hand_track(
    track: HandTrack, config: Mapping[str, Any] | None = None, calibration: Any = None,
) -> HandTrack:
    """按完整会话过滤两条手轨迹；不改变输入、不填缺失、不混淆原始模型字段。

    hand_temporal_break_before 的 True 表示该帧必须重置，可用于上游已确认的
    剪切/身份改变。没有这个标记就只按有效性、推断状态与时间缺口分段，
    不会宣称自动识别了镜头剪切、错误身份或异常动作。
    """
    track.validate()
    parameters = validate_temporal_config(config)
    breaks = _breaks(track)
    if bool(np.asarray(track.extras.get("hand_temporal_applied", False))):
        raise GeometryError("输入已经过手部时序处理；请从原始 hands 重新生成，避免重复滤波")
    if parameters["translation_space"] == "ray" and np.any(track.joints_camera[:, :, 0, 2][track.valid] <= 0):
        raise GeometryError("ray 平滑要求有效腕点的深度为正")
    joints = track.joints_camera.copy()
    rotations = track.wrist_rotations_camera.copy()
    segment_ids = np.full(track.valid.shape, -1, dtype=np.int64)
    is_joint = parameters["method"] == "joint_solve"
    camera = _camera_intrinsics(calibration) if is_joint else None
    pixels, observation_source = _joint_observations(track) if is_joint else (None, "unused")
    for hand in range(2):
        segments = _segments(track, hand, breaks, parameters["max_gap_s"],
                             parameters["bridge_gap_s"] if is_joint else 0.0)
        for segment_id, indices in enumerate(segments):
            result_joints, result_rotations = _smooth_segment(
                track.timestamps_s[indices], track.joints_camera[indices, hand],
                track.wrist_rotations_camera[indices, hand], parameters,
            )
            if is_joint:
                relative = result_joints - result_joints[:, :1]
                roots = _joint_roots(track.timestamps_s[indices], relative,
                                     track.joints_camera[indices, hand, 0], pixels[indices, hand],
                                     camera, parameters)
                result_joints = relative + roots[:, None]
            joints[indices, hand] = result_joints
            rotations[indices, hand] = result_rotations
            segment_ids[indices, hand] = segment_id
    # 局部多项式有负权重，深度突变时可能过冲到镜头后。不能保留 valid=True
    # 却新增原本可投影点的丢失；整手回退该帧原几何，单独记录，便于检查。
    was_in_front = track.joints_camera[..., 2] > 1e-8
    depth_fallback = track.valid & np.any(was_in_front & (joints[..., 2] <= 1e-8), axis=-1)
    joints[depth_fallback] = track.joints_camera[depth_fallback]
    rotations[depth_fallback] = track.wrist_rotations_camera[depth_fallback]
    extras = {key: value.copy() for key, value in track.extras.items()}
    extras.update(
        hand_temporal_applied=np.array(True),
        hand_temporal_config_json=np.array(json.dumps(parameters, sort_keys=True, ensure_ascii=False)),
        hand_temporal_version=np.array(VERSION),
        hand_temporal_segment_ids=segment_ids,
        hand_temporal_depth_fallback=depth_fallback,
        hand_temporal_geometry_constraint=np.array("preserve_raw_per_frame_bone_lengths;not_MANO_pose"),
        hand_temporal_observation_policy=np.array("no_gap_filling;preserve_valid_and_inferred"),
        hand_temporal_observation_source=np.array(observation_source),
    )
    return HandTrack(
        track.timestamps_s.copy(), joints, rotations, track.valid.copy(), track.inferred.copy(),
        track.scale_status, track.scale_id, extras,
    ).validate()
