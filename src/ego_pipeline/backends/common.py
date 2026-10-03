"""模型之间共用的严格输入检查和视频读取。"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..decoding import configure_decoder, validate_decoder_threads


class BackendError(RuntimeError):
    pass


SAMPLE_REJECTION_CODES = frozenset({'droid_insufficient_keyframes', 'droid_buffer_capacity'})


class SampleRejected(BackendError):
    """当前输入/质量配置下重试无益；服务能否复用须由桥接清理后另行确认。"""

    def __init__(self, code: str, message: str):
        if code not in SAMPLE_REJECTION_CODES:
            raise ValueError('未知样本拒绝代码，不得自动跳过')
        super().__init__(message)
        self.code = code
        self.service_reusable = False
        self.metrics: dict[str, Any] = {}


def sample_failure_fields(error: BaseException) -> dict[str, Any]:
    if not isinstance(error, SampleRejected):
        return {}
    return {'failure_kind': 'sample_rejected', 'error_code': error.code, 'retryable': False,
            'service_reusable': error.service_reusable, 'metrics': error.metrics}


def is_sample_rejection(record: dict) -> bool:
    return (record.get('status') == 'failed' and record.get('failure_kind') == 'sample_rejected'
            and record.get('error_code') in SAMPLE_REJECTION_CODES and record.get('retryable') is False)


def dependency(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise BackendError(
            f"缺少模型依赖 {name}；请按 docs/models.md 配置独立推理环境。原始错误：{exc}"
        ) from exc


def local_file(value: Any, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise BackendError(f"必须配置本地 {label} 路径；不会自动下载模型权重")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise BackendError(f"{label} 不存在：{path}；不会自动下载模型权重")
    return path


def add_repo(config: dict[str, Any], subdirectory: str | None = None) -> None:
    if not config.get("repo_path"):
        return
    path = Path(config["repo_path"]).expanduser().resolve()
    if not path.is_dir():
        raise BackendError(f"模型源码目录不存在：{path}")
    for item in (path, path / subdirectory if subdirectory else path):
        if str(item) not in sys.path:
            sys.path.insert(0, str(item))


def timeline(request: dict[str, Any], *, full_sequence: bool = False) -> tuple[np.ndarray, int, int]:
    times = np.asarray(request["timestamps_s"], dtype=np.float64)
    start = int(request.get("frame_start", 0))
    end = int(request.get("frame_end", start + len(times)))
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or start < 0
        or end - start != len(times)
    ):
        raise BackendError("timestamps_s 必须是当前任务的严格递增时间轴，长度等于 frame_end - frame_start")
    if full_sequence and start != 0:
        raise BackendError("相机后端必须从第 0 帧处理完整连续视频，不能独立拼接 SLAM 分块")
    if (
        full_sequence
        and "full_timestamps_s" in request
        and not np.array_equal(times, request["full_timestamps_s"])
    ):
        raise BackendError("相机后端的时间轴必须覆盖完整视频")
    return times, start, end


def output_path(request: dict[str, Any], name: str) -> Path:
    directory = Path(request["output_dir"]).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def write_json(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def iter_video_frames(
    request: dict[str, Any], *, selected: set[int] | None = None, decoder_threads: int = 0,
    decoder_flush_on_close: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """按解码帧序号读取 BGR；时间轴来自入口索引，不按 FPS 重新生成。"""
    try:
        validate_decoder_threads(decoder_threads)
    except ValueError as exc:
        raise BackendError(str(exc)) from exc
    if type(decoder_flush_on_close) is not bool:
        raise BackendError("decoder_flush_on_close 必须是布尔值")
    times, start, end = timeline(request)
    source_offset = request.get("source_frame_offset", 0)
    if type(source_offset) is not int or source_offset < 0:
        raise BackendError("source_frame_offset 必须为非负整数")
    av = dependency("av")
    path = local_file(request["video_path"], "video_path")
    count = 0
    with av.open(str(path), options={"err_detect": "explode"}) as container:
        if not container.streams.video:
            raise BackendError("文件没有视频流")
        stream = container.streams.video[0]
        primary_error = None
        decoded = None
        try:
            configure_decoder(stream, decoder_threads)
            if stream.time_base is None:
                raise BackendError("视频没有 time_base")
            if start or source_offset:
                container.seek(
                    math.floor(times[0] / float(stream.time_base)), stream=stream, backward=True, any_frame=False
                )
            # 显式持有候选迭代器，不能在 break 时先析构，随后才去 flush。
            if decoder_flush_on_close:
                decoded = container.decode(video=0)
            for frame in decoded if decoded is not None else container.decode(video=0):
                if frame.pts is None or frame.time_base is None:
                    raise BackendError("视频帧没有原始 PTS")
                timestamp = float(frame.pts * frame.time_base)
                if timestamp < times[0]:
                    continue
                if count == len(times):
                    break
                if timestamp != times[count]:
                    raise BackendError("视频 PTS 与请求索引不一致；拒绝漏帧、补帧或隐式改时间轴")
                index = start + count
                count += 1
                if selected is None or index in selected:
                    yield index, frame.to_ndarray(format="bgr24")
                if decoder_flush_on_close and count == len(times):
                    # 候选在请求尾帧后即收尾，不为清理多读包或解码完整余下视频。
                    break
            if count != end - start:
                raise BackendError(f"解码帧数不足：需要 {end - start}，实际 {count}；拒绝补帧")
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            if decoder_flush_on_close:
                cleanup_errors = []
                operations = [("decoder.flush_buffers", stream.codec_context.flush_buffers)]
                if decoded is not None and hasattr(decoded, "close"):
                    operations.append(("decoder.iterator.close", decoded.close))
                for operation, close in operations:
                    try:
                        # 同一生产线程、容器仍打开；先丢弃区间外缓冲再关闭迭代器。
                        # 不调用 decode(None)，也不读取余下包以凑到 EOF。
                        close()
                    except BaseException as cleanup_error:
                        cleanup_errors.append((operation, cleanup_error))
                if cleanup_errors:
                    details = [{"operation": operation, "type": type(error).__name__,
                                "message": str(error)} for operation, error in cleanup_errors]
                    if primary_error is None or isinstance(primary_error, GeneratorExit):
                        error = BackendError("视频解码器收尾失败")
                        error.decoder_cleanup_errors = details
                        raise error from cleanup_errors[0][1]
                    primary_error.decoder_cleanup_errors = details
                    if hasattr(primary_error, "add_note"):
                        primary_error.add_note(f"解码清理也失败（保留原异常）：{details}")


def camera_parameters(request: dict[str, Any]) -> dict[str, Any]:
    calibration = request.get("calibration")
    if not isinstance(calibration, dict) or not isinstance(calibration.get("camera"), dict):
        raise BackendError("该模型需要 calibration.camera；请先提供内参或运行 GeoCalib")
    camera = calibration["camera"]
    required = ("width", "height", "fx", "fy", "cx", "cy")
    if any(key not in camera for key in required):
        raise BackendError(f"内参缺少字段：{required}")
    values = np.asarray([camera[key] for key in required], dtype=float)
    if not np.isfinite(values).all() or np.any(values[:4] <= 0):
        raise BackendError("图像尺寸和焦距必须为有限正数")
    return camera


def rectified_frame(frame: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    if frame.shape[:2] != (camera["height"], camera["width"]):
        raise BackendError(f"帧尺寸 {frame.shape[:2]} 与标定尺寸不一致，拒绝静默缩放内参")
    distortion = np.asarray(camera.get("distortion", []), dtype=float)
    model = camera.get("distortion_model", "none")
    if not len(distortion) or np.all(distortion == 0):
        return frame
    cv2 = dependency("cv2")
    matrix = np.array(
        [[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=float
    )
    if model in {"opencv", "brown_conrady", "radial_tangential"}:
        if len(distortion) not in {4, 5, 8, 12, 14}:
            raise BackendError("OpenCV 畸变参数数量必须是 4、5、8、12 或 14")
        return cv2.undistort(frame, matrix, distortion, None, matrix)
    if model in {"fisheye", "opencv_fisheye"} and len(distortion) == 4:
        return cv2.fisheye.undistortImage(frame, matrix, distortion, Knew=matrix)
    raise BackendError(f"不支持的畸变模型 {model}；请显式提供已校正视频和对应内参")


def quaternion_xyzw_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternions, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4 or not np.isfinite(q).all():
        raise BackendError("四元数必须为有限的 N×4，顺序 xyzw")
    lengths = np.linalg.norm(q, axis=1)
    if np.any(lengths < 1e-8):
        raise BackendError("轨迹包含零四元数")
    x, y, z, w = (q / lengths[:, None]).T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(-1, 3, 3)
