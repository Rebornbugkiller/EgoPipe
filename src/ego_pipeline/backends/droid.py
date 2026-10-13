"""DROID-SLAM 官方 Python API：完整视频 track + terminate 原始帧回填。"""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..decoding import validate_decoder_threads
from ..geometry import CameraTrack, save_camera_track
from .common import (
    BackendError,
    SampleRejected,
    add_repo,
    camera_parameters,
    dependency,
    iter_video_frames,
    local_file,
    output_path,
    quaternion_xyzw_to_matrix,
    rectified_frame,
    timeline,
)
from .prepared_frames import PreparedFrameCache, cache_settings
from .runtime_guards import gpu_execution_lock, prefetched

DEFAULTS = {
    "buffer": 1024,
    "beta": 0.3,
    "filter_thresh": 2.4,
    "warmup": 8,
    "keyframe_thresh": 4.0,
    "frontend_thresh": 16.0,
    "frontend_window": 25,
    "frontend_radius": 2,
    "frontend_nms": 1,
    "backend_thresh": 22.0,
    "backend_radius": 2,
    "backend_nms": 3,
    "upsample": False,
}

# 官方 PoseTrajectoryFiller 每次临时追加 16 帧，必须和关键帧共享 buffer。
TRAJECTORY_FILL_BATCH = 16


def resize_geometry(
    height: int, width: int, intrinsics: np.ndarray, target_pixels: int = 384 * 512
) -> tuple[tuple[int, int], tuple[int, int], np.ndarray]:
    scale = np.sqrt(target_pixels / (height * width))
    h1, w1 = int(height * scale), int(width * scale)
    cropped = (h1 - h1 % 8, w1 - w1 % 8)
    if min(cropped) < 8:
        raise BackendError("DROID 推理尺寸太小")
    adjusted = np.asarray(intrinsics, dtype=np.float32).copy()
    adjusted[0::2] *= w1 / width
    adjusted[1::2] *= h1 / height
    # 官方从底部/右侧裁切，因此主点不用再平移。
    return (h1, w1), cropped, adjusted


def trajectory_to_track(poses: np.ndarray, times: np.ndarray) -> CameraTrack:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (len(times), 7):
        raise BackendError(f"DROID 轨迹必须覆盖全部原始帧，期望 {(len(times), 7)}，实际 {poses.shape}")
    # 官方 Droid.terminate 已经调用 camera_trajectory.inv()；这里不能再求逆。
    valid = np.isfinite(poses).all(axis=1) & (np.linalg.norm(poses[:, 3:], axis=1) > 1e-8)
    positions = np.full((len(times), 3), np.nan)
    rotations = np.full((len(times), 3, 3), np.nan)
    positions[valid] = poses[valid, :3]
    rotations[valid] = quaternion_xyzw_to_matrix(poses[valid, 3:])
    return CameraTrack(
        times,
        positions,
        rotations,
        valid,
        np.zeros(len(times), dtype=np.int64),
        "relative",
        None,
        {"raw_droid_twc_xyzw": poses, "tracking_confidence_available": np.array(False)},
    ).validate()


class DroidBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.network = None
        self.droid_class = None
        self.last_metrics: dict[str, Any] = {}

    def _load(self):
        weights = local_file(self.config.get("weights"), "DROID weights")
        if self.droid_class is None:
            add_repo(self.config, "droid_slam")
            self.droid_class = dependency("droid").Droid
        if self.network is None:
            # 仅调用官方权重加载，不构造 DepthVideo/轨迹/优化器；model_ready 确实包含 GPU 权重。
            with gpu_execution_lock(self.config):
                holder = self.droid_class.__new__(self.droid_class)
                holder.load_weights(str(weights))
                self.network = holder.net
        return weights

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        try:
            decoder_threads = validate_decoder_threads(self.config.get("decoder_threads", 0))
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        prepared_settings = None
        prepared_cache = None
        self.last_metrics = {
            "prepared_frame_cache": None,
            "decoder_threads": decoder_threads,
            "decoder_thread_type": "AUTO" if decoder_threads else "default",
            "track_decode_work_s": 0.0, "track_prepare_work_s": 0.0,
            "track_frame_wait_s": 0.0, "track_call_wall_s": 0.0,
            "terminate_decode_work_s": 0.0, "terminate_prepare_work_s": 0.0,
            "terminate_frame_wait_s": 0.0, "terminate_call_wall_s": 0.0,
            "track_decoded_frames": 0, "terminate_decoded_frames": 0,
        }
        metrics = self.last_metrics
        times, _, _ = timeline(request, full_sequence=True)
        if request.get("right_video_path") or request.get("imu_path"):
            raise BackendError("当前 DROID 适配器仅支持单目；双目请使用 orb_slam3 或显式外部适配器")
        camera = camera_parameters(request)
        load_started = time.perf_counter()
        weights = self._load()
        metrics["load_call_wall_s"] = time.perf_counter() - load_started
        torch = dependency("torch")
        cv2 = dependency("cv2")
        if not torch.cuda.is_available():
            raise BackendError("DROID-SLAM 需要已编译 CUDA 扩展和可用 NVIDIA GPU")
        # Ray 分配的 CUDA_VISIBLE_DEVICES 内第 0 张卡，与官方 Droid 固定 cuda:0 一致。
        if torch.multiprocessing.get_start_method(allow_none=True) is None:
            torch.multiprocessing.set_start_method("spawn")
        # DROID-SLAM 的稠密 BA 在 CUDA 上用非确定归约顺序，同一输入两次的位姿
        # 会有约 1e-1 量级的浮动；开启后改用确定版 kernel（可能变慢）。
        if self.config.get("deterministic"):
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
        intrinsics = np.array([camera[k] for k in ("fx", "fy", "cx", "cy")], dtype=np.float32)
        resized, cropped, adjusted = resize_geometry(
            camera["height"], camera["width"], intrinsics, int(self.config.get("target_pixels", 384 * 512))
        )
        # 缓存只存首遍缩放后的 uint8 帧加四项内参；按本次实际占用定容，避免默认上限
        # 把本来能跑的长视频变成失败。
        prepared_settings = cache_settings(
            self.config, frames=len(times), frame_bytes=int(cropped[0]) * int(cropped[1]) * 3 + 16
        )
        metrics["prepared_frame_cache"] = prepared_settings is not None

        def stream(phase):
            if phase == "terminate" and prepared_cache is not None:
                for index, image, matrix in prepared_cache.replay():
                    started = time.perf_counter()
                    tensor = torch.as_tensor(image).permute(2, 0, 1)[None]
                    intrinsics_tensor = torch.as_tensor(matrix)
                    metrics[f"{phase}_prepare_work_s"] += time.perf_counter() - started
                    yield index, tensor, intrinsics_tensor
                return
            # 默认两遍完整解码；候选仅将首遍最终预处理输入保存给第二遍。
            frames = iter(iter_video_frames(request, decoder_threads=decoder_threads)
                          if decoder_threads else iter_video_frames(request))
            try:
                while True:
                    started = time.perf_counter()
                    try:
                        index, frame = next(frames)
                    except StopIteration:
                        metrics[f"{phase}_decode_work_s"] += time.perf_counter() - started
                        break
                    metrics[f"{phase}_decode_work_s"] += time.perf_counter() - started
                    started = time.perf_counter()
                    image = rectified_frame(frame, camera)
                    image = cv2.resize(image, (resized[1], resized[0]))[: cropped[0], : cropped[1]]
                    image = np.ascontiguousarray(image)
                    if prepared_cache is not None:
                        prepared_cache.append(index, times[index], image, adjusted)
                    tensor = torch.as_tensor(image).permute(2, 0, 1)[None]
                    matrix = torch.as_tensor(adjusted.copy())
                    metrics[f"{phase}_prepare_work_s"] += time.perf_counter() - started
                    metrics[f"{phase}_decoded_frames"] += 1
                    # 保留原始帧序号；完整输出另存原 PTS，不拼接或重排 SLAM。
                    yield index, tensor, matrix
            finally:
                if hasattr(frames, "close"):
                    frames.close()

        def timed_frames(frames, phase):
            frames = iter(frames)
            while True:
                started = time.perf_counter()
                try:
                    value = next(frames)
                except StopIteration:
                    metrics[f"{phase}_frame_wait_s"] += time.perf_counter() - started
                    return
                metrics[f"{phase}_frame_wait_s"] += time.perf_counter() - started
                yield value

        outer = self

        class ResidentDroid(self.droid_class):
            def load_weights(self, filename):
                if outer.network is None:
                    raise BackendError("DROID 网络尚未完成预加载")
                self.net = outer.network

        args = {
            **DEFAULTS,
            **{key: self.config[key] for key in DEFAULTS if key in self.config},
            "weights": str(weights),
            "image_size": list(cropped),
            "disable_vis": True,
            "stereo": False,
            "frontend_device": "cuda:0",
            "backend_device": "cuda:0",
        }
        if int(args["buffer"]) <= int(args["warmup"]) + TRAJECTORY_FILL_BATCH:
            raise BackendError("DROID buffer 必须大于 warmup + 16，以容纳完整轨迹回填")
        cache_context = (PreparedFrameCache(times, **prepared_settings)
                         if prepared_settings is not None else nullcontext())
        try:
            with cache_context as prepared_cache:
                with gpu_execution_lock(self.config):
                    droid = ResidentDroid(SimpleNamespace(**args))
                try:
                    with prefetched(stream("track"), int(self.config.get("frame_prefetch", 2))) as frames:
                        for index, image, matrix in timed_frames(frames, "track"):
                            if int(droid.video.counter.value) >= int(args["buffer"]) - TRAJECTORY_FILL_BATCH:
                                raise SampleRejected('droid_buffer_capacity',
                                    "DROID 关键帧 buffer 将占用轨迹回填预留的 16 帧；"
                                    "增大 buffer 后重跑完整视频。不能拼接独立 SLAM 分块"
                                )
                            call_started = time.perf_counter()
                            with gpu_execution_lock(self.config):
                                droid.track(index, image, intrinsics=matrix)
                            metrics["track_call_wall_s"] += time.perf_counter() - call_started
                    if prepared_cache is not None:
                        prepared_cache.seal()
                    if int(droid.video.counter.value) < int(args["warmup"]):
                        raise SampleRejected('droid_insufficient_keyframes',
                                             "DROID 有效关键帧不足，无法初始化；视频过短、静止或纹理不足")
                    with prefetched(stream("terminate"), int(self.config.get("frame_prefetch", 2))) as frames:
                        call_started = time.perf_counter()
                        with gpu_execution_lock(self.config):
                            poses = droid.terminate(timed_frames(frames, "terminate"))
                        metrics["terminate_call_wall_s"] = time.perf_counter() - call_started
                    post_started = time.perf_counter()
                    track = trajectory_to_track(poses, times)
                    track.extras["inference_intrinsics_fx_fy_cx_cy"] = adjusted
                    track.extras["inference_image_size_hw"] = np.asarray(cropped)
                    metrics["geometry_work_s"] = time.perf_counter() - post_started
                    write_started = time.perf_counter()
                    path = save_camera_track(output_path(request, "camera.npz"), track)
                    metrics["write_wall_s"] = time.perf_counter() - write_started
                    return {"camera": str(path)}
                finally:
                    del droid
        finally:
            if prepared_cache is not None:
                metrics.update(prepared_cache.metrics)
