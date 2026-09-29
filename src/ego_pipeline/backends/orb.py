"""ORB-SLAM3 官方 stereo_euroc 可执行文件适配。

目前只接已经校正、精确同步的针孔双目；不把 IMU body 轨迹冒充 camera 轨迹。
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry import CameraTrack, save_camera_track
from .common import (
    BackendError,
    camera_parameters,
    dependency,
    iter_video_frames,
    local_file,
    output_path,
    quaternion_xyzw_to_matrix,
    timeline,
)


def euroc_trajectory(path: Path, times: np.ndarray) -> CameraTrack:
    try:
        rows = np.loadtxt(path, dtype=float, ndmin=2)
    except (OSError, ValueError) as exc:
        raise BackendError(f"ORB 未产生可读的 EuRoC 轨迹：{path}") from exc
    if not rows.size or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise BackendError("EuRoC 轨迹必须为 timestamp_ns tx ty tz qx qy qz qw 八列有限数值")
    positions = np.full((len(times), 3), np.nan)
    rotations = np.full((len(times), 3, 3), np.nan)
    valid = np.zeros(len(times), dtype=bool)
    stamp_ns = np.rint(times * 1e9).astype(np.int64)
    for row in rows:
        timestamp = int(round(row[0]))
        candidates = np.flatnonzero(np.abs(stamp_ns - timestamp) <= 1000)
        if len(candidates) != 1:
            raise BackendError("ORB 轨迹时间戳无法唯一匹配原始帧；不做插值")
        frame = candidates[0]
        if valid[frame]:
            raise BackendError("ORB 轨迹包含重复帧")
        positions[frame] = row[1:4]
        rotations[frame] = quaternion_xyzw_to_matrix(row[None, 4:8])[0]
        valid[frame] = True
    return CameraTrack(
        times,
        positions,
        rotations,
        valid,
        np.zeros(len(times), dtype=np.int64),
        "metric_calibrated",
        None,
        {
            "trajectory_source": np.array("ORB_SLAM3_stereo_SaveTrajectoryEuRoC"),
            "map_policy": np.array("official_export_largest_map_only"),
        },
    ).validate()


def stereo_settings(request: dict[str, Any]) -> str:
    times, _, _ = timeline(request, full_sequence=True)
    left = camera_parameters(request)
    calibration = request["calibration"]
    right = calibration.get("right_camera", {})
    stereo = calibration.get("stereo", {})
    baseline = float(stereo.get("baseline_m", 0))
    if (
        calibration.get("source") != "provided"
        or stereo.get("rectified") is not True
        or stereo.get("synchronized") is not True
        or baseline <= 0
        or float(stereo.get("time_offset_s", 0)) != 0
    ):
        raise BackendError(
            "原生 ORB 适配需要 source=provided、stereo.rectified=true、synchronized=true、正基线和零时差"
        )
    for camera in (left, right):
        if camera.get("distortion_model") not in {"pinhole", "none"} or any(camera.get("distortion", [])):
            raise BackendError("ORB v0.1 输入必须已经立体校正，不能只对两目分别去畸变")
    fields = ("width", "height", "fx", "fy", "cx", "cy")
    if any(key not in right or not np.isclose(left[key], right[key]) for key in fields):
        raise BackendError("ORB v0.1 的校正双目需要相同分辨率和内参")
    transform = np.asarray(stereo.get("T_left_right"), dtype=float)
    expected = np.eye(4)
    expected[0, 3] = baseline
    if transform.shape != (4, 4) or not np.allclose(transform, expected, atol=1e-6):
        raise BackendError("校正双目要求 T_left_right 将右相机点映射到左相机，平移为 [+baseline,0,0]")
    fps = float(1 / np.median(np.diff(times))) if len(times) > 1 else 30.0
    values = {
        "Camera.type": '"PinHole"',
        **{"Camera." + k: (int(left[k]) if k in {"width", "height"} else float(left[k])) for k in fields},
        "Camera.k1": 0.0,
        "Camera.k2": 0.0,
        "Camera.p1": 0.0,
        "Camera.p2": 0.0,
        "Camera.fps": fps,
        "Camera.RGB": 0,
        "Camera.bf": float(left["fx"]) * baseline,
        "ThDepth": 40.0,
        "ORBextractor.nFeatures": 1200,
        "ORBextractor.scaleFactor": 1.2,
        "ORBextractor.nLevels": 8,
        "ORBextractor.iniThFAST": 20,
        "ORBextractor.minThFAST": 7,
        "Viewer.KeyFrameSize": 0.05,
        "Viewer.KeyFrameLineWidth": 1.0,
        "Viewer.GraphLineWidth": 0.9,
        "Viewer.PointSize": 2.0,
        "Viewer.CameraSize": 0.08,
        "Viewer.CameraLineWidth": 3.0,
        "Viewer.ViewpointX": 0.0,
        "Viewer.ViewpointY": -0.7,
        "Viewer.ViewpointZ": -1.8,
        "Viewer.ViewpointF": 500.0,
    }
    return "%YAML:1.0\n" + "\n".join(f"{k}: {v}" for k, v in values.items()) + "\n"


class OrbSlam3Backend:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        times, _, _ = timeline(request, full_sequence=True)
        if request.get("imu_path"):
            raise BackendError(
                "v0.1 尚未核实 ORB stereo-inertial 原生导出的 body→camera 变换与 reset/map 标记；请使用已校验的 command 后端，或显式移除 IMU 降为纯双目"
            )
        if not request.get("right_video_path"):
            raise BackendError("orb_slam3 需要 right_video_path")
        settings = stereo_settings(request)
        executable = local_file(self.config.get("executable"), "ORB stereo_euroc executable")
        vocabulary = local_file(self.config.get("vocabulary"), "ORB vocabulary")
        scratch = self.config.get("scratch_dir")
        if not scratch or not Path(scratch).is_dir():
            raise BackendError("ORB 原生 demo 需要本地 PNG 临时目录；请设置存在的 scratch_dir")
        launcher = self.config.get("launcher", [])
        if not isinstance(launcher, list) or not all(isinstance(x, str) for x in launcher):
            raise BackendError('ORB launcher 必须是 argv 数组，例如 ["xvfb-run","-a"]')
        timeout = float(self.config.get("timeout_s", max(7200, float(np.ptp(times)) * 3)))
        cv2 = dependency("cv2")
        with tempfile.TemporaryDirectory(prefix="ego-orb-", dir=scratch) as temp:
            directory = Path(temp)
            left_dir, right_dir = [directory / "mav0" / camera / "data" for camera in ("cam0", "cam1")]
            left_dir.mkdir(parents=True)
            right_dir.mkdir(parents=True)
            timestamps = directory / "timestamps.txt"
            names = [str(int(round(t * 1e9))) for t in times]
            if len(set(names)) != len(names):
                raise BackendError("原始时间戳转纳秒后重复")
            timestamps.write_text("\n".join(names) + "\n", encoding="utf-8")
            yaml_path = directory / "stereo.yaml"
            yaml_path.write_text(settings, encoding="utf-8")
            right_request = {**request, "video_path": request["right_video_path"]}
            for left_item, right_item in zip_longest(
                iter_video_frames(request), iter_video_frames(right_request)
            ):
                if left_item is None or right_item is None or left_item[0] != right_item[0]:
                    raise BackendError("左右目视频帧数不一致")
                index, left_frame = left_item
                _, right_frame = right_item
                if left_frame.shape != right_frame.shape:
                    raise BackendError("左右目视频尺寸不一致")
                for folder, frame in ((left_dir, left_frame), (right_dir, right_frame)):
                    if not cv2.imwrite(str(folder / (names[index] + ".png")), frame):
                        raise BackendError("ORB 临时 PNG 写入失败，检查本地盘空间")
            command = [
                *launcher,
                str(executable),
                str(vocabulary),
                str(yaml_path),
                str(directory),
                str(timestamps),
                "ego",
            ]
            log_path = output_path(request, "orb.log")
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    command,
                    cwd=directory,
                    stdout=log,
                    stderr=log,
                    stdin=subprocess.DEVNULL,
                    shell=False,
                    start_new_session=(os.name == "posix"),
                )
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
                    raise BackendError(f"ORB 超时；日志：{log_path}") from exc
            if code:
                raise BackendError(f"ORB 退出码 {code}；日志：{log_path}")
            track = euroc_trajectory(directory / "f_ego.txt", times)
            path = save_camera_track(output_path(request, "camera.npz"), track)
            return {"camera": str(path)}
