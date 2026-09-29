"""输入校验；已标定参数不因模型更换被悄悄覆盖。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _transform(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} 必须是有限的 4×4 刚体变换")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{name} 的末行不正确")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rotation), 1
    ):
        raise ValueError(f"{name} 的旋转必须属于 SO(3)")
    return matrix


def _camera(camera: dict[str, Any], width: int, height: int) -> None:
    required = {"width", "height", "fx", "fy", "cx", "cy", "distortion_model", "distortion"}
    if not isinstance(camera, dict) or not required <= camera.keys():
        raise ValueError(
            f"相机标定缺少字段：{sorted(required - camera.keys()) if isinstance(camera, dict) else required}"
        )
    if camera["width"] != width or camera["height"] != height:
        raise ValueError("标定分辨率与原始视频不一致；请显式变换内参，不能直接复用缩放后的参数")
    if not all(math.isfinite(float(camera[k])) for k in ("fx", "fy", "cx", "cy")):
        raise ValueError("内参包含非有限值")
    if min(camera["fx"], camera["fy"]) <= 0:
        raise ValueError("焦距必须大于零")
    if not 0 <= camera["cx"] <= width or not 0 <= camera["cy"] <= height:
        raise ValueError("主点超出图像范围，需人工确认裁切标定")
    if camera["distortion_model"] not in {
        "pinhole",
        "opencv",
        "fisheye",
        "simple_radial",
        "radial",
        "simple_divisional",
    }:
        raise ValueError("未支持的畸变模型")
    if not np.isfinite(np.asarray(camera["distortion"], dtype=float)).all():
        raise ValueError("畸变参数必须有限")


def validate_calibration(
    value: dict[str, Any], index: dict[str, Any], stereo: bool = False, inertial: bool = False
) -> None:
    _camera(value.get("camera"), index["width"], index["height"])
    if not stereo:
        return
    right = index.get("right")
    if right is None:
        raise ValueError("缺少右目视频索引")
    _camera(value.get("right_camera"), right["width"], right["height"])
    settings = value.get("stereo", {})
    if settings.get("synchronized") is not True:
        raise ValueError("双目必须明确声明 synchronized=true，并通过时间戳检查")
    baseline = float(settings.get("baseline_m", 0))
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("双目需要以米为单位的正基线")
    transform = _transform(settings.get("T_left_right"), "T_left_right")
    if not np.isclose(np.linalg.norm(transform[:3, 3]), baseline, rtol=0.01, atol=1e-6):
        raise ValueError("双目外参平移长度与 baseline_m 不一致")
    offset = float(settings.get("time_offset_s", 0))
    tolerance = float(settings.get("sync_tolerance_s", 0.005))
    if not math.isfinite(offset) or not 0 <= tolerance < 0.05:
        raise ValueError("双目时间偏移或同步容差无效")
    left_ts, right_ts = np.asarray(index["timestamps_s"]), np.asarray(right["timestamps_s"])
    if left_ts.shape != right_ts.shape or not np.all(np.abs(left_ts - (right_ts + offset)) <= tolerance):
        raise ValueError("左右目帧数或时间戳未同步，v0.1 不静默补帧")
    if inertial:
        imu = value.get("imu", {})
        _transform(imu.get("T_camera_imu"), "T_camera_imu")
        if imu.get("gyro_unit") != "rad/s" or imu.get("accel_unit") != "m/s2":
            raise ValueError("IMU 单位必须为 rad/s 和 m/s2")
        required = {
            "time_offset_s",
            "gyro_noise_density",
            "accel_noise_density",
            "gyro_random_walk",
            "accel_random_walk",
        }
        if not required <= imu.keys():
            raise ValueError(f"缺少 IMU 标定字段：{sorted(required - imu.keys())}")
        if any(not math.isfinite(float(imu[k])) for k in required):
            raise ValueError("IMU 参数必须为有限值")
        if any(float(imu[k]) <= 0 for k in required - {"time_offset_s"}):
            raise ValueError("IMU 噪声参数必须大于零")
