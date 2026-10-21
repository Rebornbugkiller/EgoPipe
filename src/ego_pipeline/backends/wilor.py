"""WiLoR 官方检测器、ViTDetDataset 和 MANO 重建模型。"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np

from ..decoding import validate_decoder_threads
from ..geometry import HandTrack, save_hand_track
from ..hand_diagnostics import HandReason
from .common import (
    BackendError,
    add_repo,
    camera_parameters,
    dependency,
    iter_video_frames,
    local_file,
    numpy,
    output_path,
    rectified_frame,
    timeline,
    write_json,
)
from .crop_pool import acquire_crop_pool, validate_crop_pool
from .feed import BytePrefetch, FeedRuntime, PinnedBatchPool, byte_size
from .prefetch import BoundedPrefetch
from .progress import ProgressRecorder


def crop_keypoints_to_pixels(
    crop_keypoints: np.ndarray, center: np.ndarray, box_size: float, *, right: bool,
) -> np.ndarray:
    """把模型裁切坐标还原到整幅校正图像，左手只在这里镜像一次。"""
    keypoints = np.asarray(crop_keypoints, dtype=np.float64).copy()
    center = np.asarray(center, dtype=np.float64)
    if keypoints.shape != (21, 2) or center.shape != (2,) or not np.isfinite(box_size) or box_size <= 0:
        raise BackendError("WiLoR 裁切坐标必须为 21×2，中心为二维，尺寸为有限正数")
    if not right:
        keypoints[:, 0] *= -1
    pixels = keypoints * box_size + center
    if not np.isfinite(pixels).all():
        raise BackendError("WiLoR 返回非有限裁切坐标")
    return pixels


def translation_system(
    joints: np.ndarray, normalized_keypoints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """构造 21 对 3D/2D 点的平移方程；输入 2D 为 (像素-主点)/焦距。"""
    joints = np.asarray(joints, dtype=np.float64)
    normalized = np.asarray(normalized_keypoints, dtype=np.float64)
    if joints.shape != (21, 3) or normalized.shape != (21, 2):
        raise BackendError("平移方程需要 21×3 关节和 21×2 归一化图像坐标")
    if not np.isfinite(joints).all() or not np.isfinite(normalized).all():
        raise BackendError("WiLoR 返回非有限坐标")
    system = np.zeros((42, 3))
    system[0::2, 0], system[1::2, 1] = 1, 1
    system[0::2, 2], system[1::2, 2] = -normalized[:, 0], -normalized[:, 1]
    target = (normalized * joints[:, 2:3] - joints[:, :2]).reshape(-1)
    return system, target


def camera_space_hand(
    joints: np.ndarray,
    crop_keypoints: np.ndarray,
    orientation: np.ndarray,
    center: np.ndarray,
    box_size: float,
    right: bool,
    camera: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """把裁切预测放回真实相机。

    使用模型给出的 2D/3D 对应点和标定 K 求平移，而非假设主点在画面中央、fx=fy。
    左手同时镜像点与腕部局部基，保持最终旋转的 determinant=+1。
    """
    joints = np.asarray(joints, dtype=np.float64).copy()
    keypoints = np.asarray(crop_keypoints, dtype=np.float64).copy()
    orientation = np.asarray(orientation, dtype=np.float64).reshape(3, 3).copy()
    if joints.shape != (21, 3) or keypoints.shape != (21, 2) or box_size <= 0:
        raise BackendError("WiLoR 必须输出 21 个关节与对应 2D 点，裁切尺寸必须大于 0")
    if not right:
        reflection = np.diag([-1.0, 1.0, 1.0])
        joints = joints @ reflection
        orientation = reflection @ orientation @ reflection
    pixels = crop_keypoints_to_pixels(keypoints, center, box_size, right=right)
    normalized = (pixels - [camera["cx"], camera["cy"]]) / [camera["fx"], camera["fy"]]
    if not np.isfinite(joints).all() or not np.isfinite(normalized).all():
        raise BackendError("WiLoR 返回非有限坐标")
    system, target = translation_system(joints, normalized)
    translation, _, rank, _ = np.linalg.lstsq(system, target, rcond=None)
    points = joints + translation
    if rank != 3 or np.any(points[:, 2] <= 1e-6):
        raise BackendError("无法用当前内参恢复有效手部平移：退化投影或关节位于相机后方")
    projected = points[:, :2] / points[:, 2:3] * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
    residual = float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1))))
    return points, orientation, translation, residual


class WiLoRBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model = None
        self.detector = None
        self.model_config = None
        self.model_load_count = 0
        self.last_metrics: dict[str, Any] = {}
        self._load_lock = threading.RLock()
        self._feed_lock = threading.Lock()
        self._gpu_thread_lock = threading.RLock()
        self._feed = None
        self._pinned = None

    def _load(self) -> None:
        if self.model is not None:
            return
        from pathlib import Path

        weights = local_file(self.config.get("weights"), "WiLoR weights")
        detector_weights = local_file(self.config.get("detector_weights"), "WiLoR detector_weights")
        model_config = local_file(self.config.get("model_config"), "WiLoR model_config")
        mano_dir = Path(self.config.get("mano_dir", "")).expanduser().resolve()
        mano_models = sorted(mano_dir.rglob("MANO_RIGHT.pkl")) if self.config.get("mano_dir") else []
        if not mano_models:
            raise BackendError("mano_dir 必须包含已获授权的 MANO_RIGHT.pkl；不会下载或接受 MANO 许可证")
        if len(mano_models) != 1:
            raise BackendError("mano_dir 内有多个 MANO_RIGHT.pkl；请明确指定唯一模型目录")
        mean_params = local_file(
            self.config.get("mano_mean_params", mano_dir / "mano_mean_params.npz"), "MANO mean_params"
        )
        add_repo(self.config)
        configs = dependency("wilor.configs")
        models = dependency("wilor.models")
        cfg = configs.get_config(str(model_config), update_cachedir=True)
        # 官方 load_wilor 会把路径改成相对 cwd 的 ./mano_data；这里使用相同加载流程并显式设绝对路径。
        cfg.defrost()
        if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
            if cfg.MODEL.IMAGE_SIZE != 256:
                raise BackendError("官方 WiLoR ViT 要求 MODEL.IMAGE_SIZE=256")
            cfg.MODEL.BBOX_SHAPE = [192, 256]
        if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
            cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        cfg.MANO.DATA_DIR = str(mano_dir)
        # smplx.MANOLayer 在 MODEL_PATH 目录下直接查找文件，不会像上面的校验一样递归。
        cfg.MANO.MODEL_PATH = str(mano_models[0].parent)
        cfg.MANO.MEAN_PARAMS = str(mean_params)
        cfg.freeze()
        device = self.config.get("device", "cuda")
        model = (
            models.WiLoR.load_from_checkpoint(str(weights), strict=False, cfg=cfg, init_renderer=False)
            .to(device)
            .eval()
        )
        detector = dependency("ultralytics").YOLO(str(detector_weights)).to(device)
        # 两个模型都加载成功才登记常驻实例，检测器失败不能留下不可重试的半初始化状态。
        self.model = model
        self.detector = detector
        self.model_config = cfg
        self.model_load_count += 1

    def _gpu_guard(self):
        # 实例线程锁还保证微基准 baseline/candidate 共用模型时不同时调用 GPU。

        from .runtime_guards import gpu_execution_lock
        @contextmanager
        def guard():
            with self._gpu_thread_lock:
                with gpu_execution_lock(self.config):
                    yield
        return guard()

    def _legacy_gpu_call(self, function):
        with self._gpu_guard():
            return function()

    def _get_feed(self):
        with self._feed_lock:
            if self._feed is None:
                if self.config.get("detector_batch_size", 1) != 1:
                    raise BackendError("cooperative_feed 只允许原逐帧检测")
                self._feed = FeedRuntime(self.config, self._gpu_guard)
            return self._feed

    def _get_pinned(self, torch, batch_size, feed):
        with self._feed_lock:
            if self._pinned is None:
                keys = self.config.get("feed_input_keys", ["img"])
                if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
                    raise BackendError("feed_input_keys 必须是模型输入键数组")
                self._pinned = PinnedBatchPool(
                    torch, self.config.get("device", "cuda"), batch_size,
                    feed.ready_batches,
                    self.config.get("feed_pinned_bytes", 256 << 20), feed.budget, keys,
                )
            return self._pinned

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        return self.run_with_metrics(request)[0]

    def run_with_metrics(self, request: dict[str, Any]):
        try:
            validate_crop_pool(self.config)
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        enabled = self.config.get("cooperative_feed", False)
        if type(enabled) is not bool:
            raise BackendError("cooperative_feed 必须是布尔值")
        if type(self.config.get("crop_identity_candidate", False)) is not bool:
            raise BackendError("crop_identity_candidate 必须是布尔值")
        if type(self.config.get("crop_inplace_candidate", False)) is not bool:
            raise BackendError("crop_inplace_candidate 必须是布尔值")
        if self.config.get("crop_inplace_candidate", False) and not self.config.get("crop_identity_candidate", False):
            raise BackendError("crop_inplace_candidate 需要同时启用 crop_identity_candidate")
        workspace = self.config.get("crop_workspace_candidate", False)
        if type(workspace) is not bool or (workspace and not self.config.get("crop_inplace_candidate", False)):
            raise BackendError("crop_workspace_candidate 必须是布尔值，且需要 crop_inplace_candidate")
        if workspace and (enabled or request.get("feed_mode") == "candidate"):
            raise BackendError("crop_workspace_candidate 尚不支持 cooperative_feed")
        mode = request.get("feed_mode")
        if mode is not None and mode not in {"baseline", "candidate"}:
            raise BackendError("feed_mode 仅接受微基准 baseline/candidate")
        if mode is not None:
            enabled = mode == "candidate"
        if not enabled:
            return self._run(request)
        feed = self._get_feed()
        with feed.context() as context:
            return self._run(request, feed, context)

    def close(self):
        with self._feed_lock:
            if self._feed is not None:
                self._feed.close()
                if self._pinned is not None:
                    self._pinned.close()
                self._feed = self._pinned = None

    def _run(self, request: dict[str, Any], feed=None, feed_context=None):
        interval = self.config.get("progress_interval_s", 0)
        try:
            progress = ProgressRecorder(
                output_path(request, "wilor-progress.json") if interval else None,
                interval, stacks=self.config.get("progress_stacks", False),
            )
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        with progress:
            return self._run_observed(request, feed, feed_context, progress)

    def _run_observed(self, request, feed, feed_context, progress):
        started = time.perf_counter()
        times, start, _ = timeline(request)
        camera = camera_parameters(request)
        try:
            decoder_threads = validate_decoder_threads(self.config.get("decoder_threads", 0))
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        decoder_flush_on_close = self.config.get("decoder_flush_on_close", False)
        if type(decoder_flush_on_close) is not bool:
            raise BackendError("decoder_flush_on_close 必须是布尔值")
        metrics: dict[str, Any] = {
            "pid": os.getpid(), "load_wall_s": 0.0, "decode_work_s": 0.0, "decode_wait_s": 0.0,
            "rectify_wall_s": 0.0, "detection_wall_s": 0.0, "crop_work_sum_s": 0.0,
            "crop_wait_wall_s": 0.0, "reconstruction_wall_s": 0.0, "geometry_wall_s": 0.0,
            "write_wall_s": 0.0, "detector_calls": 0, "reconstruction_batches": 0,
            "peak_pending_crops": 0, "status": "running",
            "feed_mode": "candidate" if feed else "baseline",
            "note": "并行准备与 GPU 执行时间会重叠；各项不能相加作为总墙钟。"
                    "detection/reconstruction 是含搬运和结果同步的调用墙钟，不是纯 CUDA 核时间。",
        }
        progress.attach(metrics)
        progress.phase("main", "model_load")
        load_started = time.perf_counter()
        def load_models():
            with self._load_lock:
                count_before = self.model_load_count
                self._load()
                return self.model_load_count - count_before
        loaded_this_request = (feed.call(feed_context, "load", load_models) if feed
                               else self._legacy_gpu_call(load_models))
        metrics["load_wall_s"] = time.perf_counter() - load_started
        metrics["model_load_count"] = self.model_load_count
        metrics["models_loaded_this_request"] = loaded_this_request
        progress.phase("main", "dependency_import")
        torch = dependency("torch")
        dataset_class = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
        identity_stats = None
        identity_enabled = self.config.get("crop_identity_candidate", False)
        inplace_enabled = self.config.get("crop_inplace_candidate", False)
        workspace_enabled = self.config.get("crop_workspace_candidate", False)
        if identity_enabled:
            from .crop_identity import identity_dataset_candidate
            from .crop_memory import CropMemoryAuditError
            from .crop_roi import AUDITED_FILTER_SOURCES

            try:
                dataset_class, identity_audit, identity_stats = identity_dataset_candidate(
                    dataset_class, AUDITED_FILTER_SOURCES, **({"inplace": True} if inplace_enabled else {}),
                    **({"workspace": True} if workspace_enabled else {}),
                )
            except CropMemoryAuditError as exc:
                raise BackendError(f"WiLoR 恒等裁切候选审计失败：{exc}") from exc
            metrics["crop_identity_audit"] = identity_audit
        recursive_to = dependency("wilor.utils").recursive_to
        batch_size = int(self.config.get("batch_size", 32))
        if batch_size < 1:
            raise BackendError("WiLoR batch_size 必须大于 0")
        crop_workers = self.config.get("crop_workers", 4 if feed else 0)
        if not isinstance(crop_workers, int) or isinstance(crop_workers, bool) or not 0 <= crop_workers <= 16:
            raise BackendError("WiLoR crop_workers 必须是 0–16 的整数")
        prefetch_frames = self.config.get("prefetch_frames", 0)
        if (not isinstance(prefetch_frames, int) or isinstance(prefetch_frames, bool)
                or not 0 <= prefetch_frames <= 16):
            raise BackendError("WiLoR prefetch_frames 必须是 0–16 的整数")
        double_buffer = self.config.get("double_buffer", False)
        if request.get("feed_mode") == "baseline":
            # 与性能版旧准备方式对照：原 crop4 + 两批 future 双缓冲，仍共用当前模型实例。
            double_buffer = True
        if not isinstance(double_buffer, bool) or (double_buffer and crop_workers == 0):
            raise BackendError("WiLoR double_buffer 必须是布尔值，启用时 crop_workers 必须大于 0")
        detector_batch = self.config.get("detector_batch_size", 1)
        if type(detector_batch) is not int or detector_batch not in {1, 4, 8}:
            raise BackendError("WiLoR detector_batch_size 仅允许独立候选 1/4/8")
        fixed_size = self.config.get("detector_fixed_size")
        if fixed_size is not None and (type(fixed_size) is not int or fixed_size < 32 or fixed_size % 32):
            raise BackendError("detector_fixed_size 必须是大于等于 32 且可被 32 整除的整数")
        if detector_batch > 1 and fixed_size is None:
            raise BackendError("批量检测必须显式固定 detector_fixed_size；与同配置的 batch=1 独立验收")
        ambiguity = self.config.get("ambiguous_detection", "reject")
        if ambiguity not in {"reject", "highest_confidence"}:
            raise BackendError("ambiguous_detection 必须是 reject 或 highest_confidence")
        n = len(times)
        joints = np.full((n, 2, 21, 3), np.nan)
        orientations = np.full((n, 2, 3, 3), np.nan)
        valid = np.zeros((n, 2), dtype=bool)
        extras = {
            "invalid_reason": np.full((n, 2), HandReason.NOT_PROCESSED, dtype=np.int8),
            "detector_processed": np.zeros((n, 2), dtype=bool),
            "detection_max_score": np.full((n, 2), np.nan),
            "detection_threshold": np.array(float(self.config.get("detection_threshold", 0.3))),
            "max_projection_rmse_px": np.array(float(self.config.get("max_projection_rmse_px", 25))),
            "raw_keypoints_2d_crop": np.full((n, 2, 21, 2), np.nan),
            "crop_center": np.full((n, 2, 2), np.nan),
            "crop_size": np.full((n, 2), np.nan),
            "raw_joints_canonical": np.full((n, 2, 21, 3), np.nan),
            "raw_mano_global_orient": np.full((n, 2, 3, 3), np.nan),
            "raw_mano_hand_pose": np.full((n, 2, 15, 3, 3), np.nan),
            "raw_mano_betas": np.full((n, 2, 10), np.nan),
            "raw_crop_camera": np.full((n, 2, 3), np.nan),
            "translation_camera": np.full((n, 2, 3), np.nan),
            "projection_rmse_px": np.full((n, 2), np.nan),
            "detection_score": np.full((n, 2), np.nan),
            "detection_count": np.zeros((n, 2), dtype=np.int64),
            "box_xyxy": np.full((n, 2, 4), np.nan),
            "identity_policy": np.array(ambiguity),
            "left_wrist_basis": np.array("mirrored_MANO_rest_basis_with_proper_rotation"),
            "raw_mano_convention": np.array("canonical_right_hand_before_unmirror"),
            "temporal_tracking_applied": np.array(False),
        }
        pending, metadata, crop_leases, post_futures = [], [], [], []
        crop_lock = threading.Lock()
        # 每请求按候选配置留 1 或 2 批裁切，仍共享同一字节预算与锁页输入槽。
        capacity = batch_size * (feed.crop_batches if feed else (2 if double_buffer else 1))
        pinned = self._get_pinned(torch, batch_size, feed) if feed else None
        if feed:
            image_size = int(getattr(getattr(self.model_config, "MODEL", None), "IMAGE_SIZE", 256))
            crop_item_bytes = 3 * image_size * image_size * 4 + 4096
            # 保守最低工作集：每上下文全部 pending 裁切 + RGB 当前/预取 + 共享锁页输入。
            # 增加 crop 批数必须同步预留；否则两个请求各占半套缓冲后会互相等待。
            # 太小的预算在开始前失败，避免两个生产者各占半套缓冲后互相等待。
            pinned_bytes = batch_size * (crop_item_bytes - 4096) * feed.ready_batches
            rgb_bytes = int(camera["width"]) * int(camera["height"]) * 3 * 2
            minimum_bytes = (feed.max_contexts * (capacity * crop_item_bytes
                             + (1 + max(1, prefetch_frames)) * rgb_bytes)
                             + pinned_bytes + feed.max_contexts * batch_size * 16384)
            if minimum_bytes > feed.budget.limit:
                raise BackendError(f"WiLoR 准备队列预算不足：保守最低 {minimum_bytes}，"
                                   f"当前 {feed.budget.limit} 字节；请减少上下文或分辨率，不能无界排队")
            metrics["feed_minimum_queue_bytes"] = minimum_bytes
            metrics["feed_context_id"] = feed_context.identity
            metrics["cooperative_feed"] = True
            metrics["feed_ready_batches"] = feed.ready_batches
            metrics["feed_crop_batches"] = feed.crop_batches

        metrics.update(crop_workers=crop_workers, prefetch_frames=prefetch_frames, double_buffer=double_buffer,
                       detector_batch_size=detector_batch, detector_fixed_size=fixed_size,
                       crop_capacity=capacity, frames=n, decoder_threads=decoder_threads,
                       decoder_flush_on_close=decoder_flush_on_close,
                       decoder_thread_type="AUTO" if decoder_threads else "default",
                       crop_identity_candidate=identity_enabled,
                       crop_inplace_candidate=inplace_enabled,
                       crop_workspace_candidate=workspace_enabled,
                       crop_queue_wait_sum_s=0.0, result_to_cpu_sum_s=0.0)

        def crop(dataset, item, submitted_at=None):
            before = time.perf_counter()
            channel = f"crop-{threading.get_native_id()}"
            progress.phase(channel, "crop")
            if submitted_at is not None:
                with crop_lock:
                    metrics["crop_queue_wait_sum_s"] += before - submitted_at
            try:
                return dataset[item]
            except BaseException as exc:
                progress.capture_failure(exc)
                raise
            finally:
                with crop_lock:
                    metrics["crop_work_sum_s"] += time.perf_counter() - before
                progress.phase(channel, "idle")

        def apply_geometry(data, batch_metadata):
            channel = "postprocess" if feed else "main"
            progress.phase(channel, "geometry", start + batch_metadata[-1][0])
            raw_joints, raw_2d, raw_orient, raw_pose, raw_betas, centers, sizes, raw_cameras = data
            if raw_betas.shape[1] != 10:
                raise BackendError("当前 WiLoR 适配器要求 10 个 MANO shape 参数")
            geometry_started = time.perf_counter()
            for item, (frame_index, side) in enumerate(batch_metadata):
                extras["raw_joints_canonical"][frame_index, side] = raw_joints[item]
                extras["raw_mano_global_orient"][frame_index, side] = raw_orient[item]
                extras["raw_mano_hand_pose"][frame_index, side] = raw_pose[item]
                extras["raw_mano_betas"][frame_index, side] = raw_betas[item]
                extras["raw_crop_camera"][frame_index, side] = raw_cameras[item]
                extras["raw_keypoints_2d_crop"][frame_index, side] = raw_2d[item]
                extras["crop_center"][frame_index, side] = centers[item]
                extras["crop_size"][frame_index, side] = sizes[item]
                try:
                    points, rotation, translation, error = camera_space_hand(
                        raw_joints[item], raw_2d[item], raw_orient[item], centers[item], float(sizes[item]),
                        side == 1, camera,
                    )
                except BackendError as exc:
                    extras["invalid_reason"][frame_index, side] = HandReason.GEOMETRY_INVALID
                    with crop_lock:
                        metrics["geometry_invalid_count"] = metrics.get("geometry_invalid_count", 0) + 1
                        # 有界摘要只放 metrics，避免异常文本进入逐帧数组。
                        summaries = metrics.setdefault("geometry_error_summaries", [])
                        if len(summaries) < 8:
                            summaries.append({"frame_index": start + frame_index, "side": side,
                                              "message": str(exc)[:240]})
                    continue
                extras["translation_camera"][frame_index, side] = translation
                extras["projection_rmse_px"][frame_index, side] = error
                if error > float(self.config.get("max_projection_rmse_px", 25)):
                    extras["invalid_reason"][frame_index, side] = HandReason.PROJECTION_RMSE
                    continue
                joints[frame_index, side] = points
                orientations[frame_index, side] = rotation
                valid[frame_index, side] = True
                extras["invalid_reason"][frame_index, side] = (
                    HandReason.DETECTOR_AMBIGUOUS_SELECTED
                    if extras["detection_count"][frame_index, side] > 1 else HandReason.NONE
                )
            with crop_lock:
                metrics["geometry_wall_s"] += time.perf_counter() - geometry_started
            if feed:
                progress.phase(channel, "idle")

        def flush():
            if not pending:
                return
            # 双缓冲保留后一批 futures：GPU 重建前一批时 CPU 可继续裁切后一批。
            # 新模式交给共享消费者；旧模式仍由调用线程执行，绝不同时调用 GPU 模型。
            count = min(batch_size, len(pending))
            progress.phase("main", "crop_wait", start + metadata[0][0])
            waiting = time.perf_counter()
            items = [item.result() for item in pending[:count]] if crop_workers else pending[:count]
            metrics["crop_wait_wall_s"] += time.perf_counter() - waiting
            inference_started = time.perf_counter()
            collate_started = time.perf_counter()
            prepared = None
            progress.phase("main", "batch_prepare")
            if feed:
                pinned_started = time.perf_counter()
                prepared, batch = pinned.prepare_items(items, feed_context.cancel)
                feed_context.metrics["pinned_prepare_wall_s"] += time.perf_counter() - pinned_started
                feed_context.metrics["collate_wall_s"] += time.perf_counter() - collate_started
            else:
                batch = torch.utils.data.default_collate(items)

            reconstruct_entered = [False]
            def reconstruct():
                reconstruct_entered[0] = True
                progress.phase("gpu", "transfer")
                events = None
                model_start = model_end = None
                try:
                    if feed:
                        device_batch, events = pinned.transfer(prepared, feed_context.metrics)
                    else:
                        device_batch = recursive_to(batch, self.config.get("device", "cuda"))
                    if feed and pinned.cuda:
                        model_start, model_end = (torch.cuda.Event(enable_timing=True),
                                                  torch.cuda.Event(enable_timing=True))
                        model_start.record()
                    progress.phase("gpu", "reconstruction")
                    with torch.inference_mode():
                        prediction = self.model(device_batch)
                    if model_end is not None:
                        model_end.record()
                    params = prediction["pred_mano_params"]
                    progress.phase("gpu", "result_to_cpu")
                    to_cpu_started = time.perf_counter()
                    result = (numpy(prediction["pred_keypoints_3d"]), numpy(prediction["pred_keypoints_2d"]),
                              numpy(params["global_orient"]).reshape(-1, 3, 3),
                              numpy(params["hand_pose"]).reshape(-1, 15, 3, 3),
                              numpy(params["betas"]).reshape(count, -1),
                              numpy(batch["box_center"]), numpy(batch["box_size"]).reshape(-1),
                              numpy(prediction["pred_cam"]))
                    metrics["result_to_cpu_sum_s"] += time.perf_counter() - to_cpu_started
                    if model_end is not None:
                        model_end.synchronize()
                        feed_context.metrics["model_cuda_ms"] += model_start.elapsed_time(model_end)
                    return result
                except BaseException as exc:
                    progress.capture_failure(exc)
                    raise
                finally:
                    if feed:
                        pinned.release(prepared[0], events, feed_context.metrics)
                    progress.phase("gpu", "idle")
            progress.phase("main", "reconstruction_call")
            try:
                result = (feed.call(feed_context, "reconstruction", reconstruct) if feed
                          else self._legacy_gpu_call(reconstruct))
            except BaseException:
                if feed and not reconstruct_entered[0]:
                    pinned.release(prepared[0])
                raise
            metrics["reconstruction_wall_s"] += time.perf_counter() - inference_started
            metrics["reconstruction_batches"] += 1
            if feed:
                result_lease = feed.budget.acquire(byte_size(result), feed_context.cancel)
                def postprocess(data=result, batch_metadata=metadata[:count], lease=result_lease):
                    try:
                        apply_geometry(data, batch_metadata)
                    finally:
                        lease.release()
                future = feed_context.track(feed.post_pool.submit(postprocess))
                future.add_done_callback(lambda _, lease=result_lease: lease.release())
                post_futures.append(future)
                if len(post_futures) >= feed.ready_batches:
                    post_futures.pop(0).result()
            else:
                apply_geometry(result, metadata[:count])
            for lease in crop_leases[:count]:
                lease.release()
            del crop_leases[:count]
            del pending[:count]
            del metadata[:count]

        def prepare_frames():
            # 由冻结模型配置控制；请求不能覆盖线程数，默认调用保持原样。
            decode_options = {}
            if decoder_threads:
                decode_options["decoder_threads"] = decoder_threads
            if decoder_flush_on_close:
                decode_options["decoder_flush_on_close"] = True
            iterator = iter(iter_video_frames(request, **decode_options))
            try:
                while True:
                    progress.phase("decode", "decode")
                    before = time.perf_counter()
                    try:
                        index, frame = next(iterator)
                    except StopIteration:
                        metrics["decode_work_s"] += time.perf_counter() - before
                        return
                    metrics["decode_work_s"] += time.perf_counter() - before
                    progress.phase("decode", "rectify", index)
                    before = time.perf_counter()
                    frame = rectified_frame(frame, camera)
                    metrics["rectify_wall_s"] += time.perf_counter() - before
                    progress.phase("decode", "prepared_frame", index)
                    yield index, frame
            except BaseException as exc:
                if not isinstance(exc, GeneratorExit):
                    progress.capture_failure(exc)
                raise
            finally:
                progress.phase("decode", "closing")
                if hasattr(iterator, "close"):
                    iterator.close()
                progress.phase("decode", "complete")

        def detect(frames, pool):
            submitted_crops = []
            progress.phase("main", "detection_call", frames[-1][0])
            before = time.perf_counter()
            kwargs = {"conf": float(self.config.get("detection_threshold", 0.3)), "verbose": False}
            if fixed_size is not None:
                # 独立候选固定为正方形 letterbox；默认检测方式完全不变。
                kwargs.update(imgsz=fixed_size, rect=False)
            def infer_detection():
                progress.phase("gpu", "detection", frames[-1][0])
                results = self.detector(frames[0][1] if detector_batch == 1 else [x[1] for x in frames], **kwargs)
                if len(results) != len(frames):
                    raise BackendError("WiLoR 检测结果数量与输入帧数不一致")
                detections = []
                for result in results:
                    boxes_object = result.boxes
                    detections.append(None if boxes_object is None else (
                        numpy(boxes_object.xyxy), numpy(boxes_object.conf), numpy(boxes_object.cls).astype(int)
                    ))
                progress.phase("gpu", "idle")
                return detections
            detections = (feed.call(feed_context, "detection", infer_detection)
                          if feed else self._legacy_gpu_call(infer_detection))
            metrics["detection_wall_s"] += time.perf_counter() - before
            metrics["detector_calls"] += 1
            progress.phase("main", "detection_selection", frames[-1][0])
            for (index, frame), detection in zip(frames, detections):
                if detection is None:
                    continue
                boxes, scores, classes = detection
                if np.any(~np.isin(classes, [0, 1])):
                    raise BackendError("WiLoR detector 应使用官方 0=左手、1=右手类别；当前模型类别不兼容")
                selected = []
                local_index = index - start
                for side in range(2):
                    candidates = np.flatnonzero(classes == side)
                    extras["detector_processed"][local_index, side] = True
                    extras["detection_count"][local_index, side] = len(candidates)
                    if not len(candidates):
                        extras["invalid_reason"][local_index, side] = HandReason.DETECTOR_NO_BOX
                        continue
                    extras["detection_max_score"][local_index, side] = np.max(scores[candidates])
                    if len(candidates) > 1 and ambiguity == "reject":
                        extras["invalid_reason"][local_index, side] = HandReason.DETECTOR_AMBIGUOUS
                        continue
                    item = candidates[np.argmax(scores[candidates])]
                    selected.append(item)
                    extras["detection_score"][local_index, side] = scores[item]
                    extras["box_xyxy"][local_index, side] = boxes[item]
                if not selected:
                    continue
                dataset = dataset_class(self.model_config, frame, boxes[selected], classes[selected],
                                        rescale_factor=float(self.config.get("rescale_factor", 2.0)), fp16=False)
                progress.phase("main", "crop_submit", index)
                for item, selected_detection in enumerate(selected):
                    if feed:
                        lease = feed.budget.acquire(crop_item_bytes, feed_context.cancel)
                        crop_leases.append(lease)
                        submitted_at = time.perf_counter()
                        def bounded_crop(ds=dataset, item_index=item, submitted=submitted_at):
                            if feed_context.cancel.is_set():
                                raise BackendError("WiLoR 裁切已取消")
                            value = crop(ds, item_index, submitted)
                            if byte_size(value) > crop_item_bytes:
                                raise BackendError("WiLoR 裁切结果超过预留字节，拒绝无界队列")
                            return value
                        future = feed_context.track(pool.submit(bounded_crop))
                        pending.append(future)
                        submitted_crops.append(future)
                    else:
                        submitted_at = time.perf_counter() if pool else None
                        pending.append(pool.submit(crop, dataset, item, submitted_at) if pool
                                       else crop(dataset, item))
                    metadata.append((local_index, int(classes[selected_detection])))
                    metrics["peak_pending_crops"] = max(metrics["peak_pending_crops"], len(pending))
                    if len(pending) >= capacity:
                        flush()
            return submitted_crops

        if feed:
            # 源 RGB 与 rectified RGB 可能短暂同时存在，按两帧字节预留后才解码。
            frame_bytes = int(camera["width"]) * int(camera["height"]) * 3 * 2
            prefetch = BytePrefetch(prepare_frames, max(1, prefetch_frames), feed.budget,
                                    feed_context.cancel, frame_bytes)
        else:
            prefetch = BoundedPrefetch(prepare_frames, prefetch_frames) if prefetch_frames else None
        progress.prefetch = prefetch
        frame_context = prefetch if prefetch else nullcontext(prepare_frames())
        if feed:
            pool = feed.crop_pool
            if self.config.get("crop_pool") is not None:
                metrics["crop_pool"] = dict(self.config["crop_pool"])
        elif self.config.get("crop_pool") is not None:
            pool = acquire_crop_pool(self.config)
            metrics["crop_pool"] = dict(self.config["crop_pool"])
        else:
            pool = ThreadPoolExecutor(max_workers=crop_workers) if crop_workers else None
        frame_leases = []
        try:
            with frame_context as frames:
                detector_frames = []
                progress.phase("main", "decode_wait")
                for item in frames:
                    if feed:
                        frame_leases.append(item[2])
                        frame_item, frame_lease = item[:2], item[2]
                        # dataset 在两个裁切都返回后才释放原 RGB 帧；不能只按解码队列记内存。
                        detector_frames.append(frame_item)
                    else:
                        detector_frames.append(item)
                    if len(detector_frames) == detector_batch:
                        submitted_crops = detect(detector_frames, pool)
                        detector_frames.clear()
                        if feed:
                            unfinished = [future for future in submitted_crops if not future.done()]
                            if not unfinished:
                                frame_lease.release()
                            else:
                                remaining = [len(unfinished)]
                                release_lock = threading.Lock()
                                def release_frame(_, lease=frame_lease, counter=remaining, lock=release_lock):
                                    with lock:
                                        counter[0] -= 1
                                        if counter[0] == 0:
                                            lease.release()
                                for future in unfinished:
                                    future.add_done_callback(release_frame)
                    progress.phase("main", "decode_wait")
                if detector_frames:
                    detect(detector_frames, pool)
                while pending:
                    flush()
                for future in post_futures:
                    progress.phase("main", "postprocess_wait")
                    future.result()
        except BaseException as exc:
            progress.capture_failure(exc)
            raise
        finally:
            progress.phase("main", "request_cleanup")
            if feed:
                feed_context.cancel.set()
                for future in feed_context.pending_futures():
                    future.cancel()
                for future in feed_context.pending_futures():
                    if not future.cancelled():
                        try:
                            future.result()
                        except BaseException:
                            pass
                for lease in crop_leases + frame_leases:
                    lease.release()
                metrics.update(feed_context.metrics)
                metrics.update(feed.snapshot())
                metrics["feed_peak_pinned_bytes"] = pinned.peak_pinned_bytes
            elif pool:
                pool.shutdown(wait=True, cancel_futures=True)
            if identity_stats is not None:
                identity_snapshot = identity_stats.snapshot()
                metrics.update(
                    crop_workspace_allocations=identity_snapshot.get("workspace_allocations", 0),
                    crop_workspace_reuses=identity_snapshot.get("workspace_reuses", 0),
                    crop_workspace_fallback_calls=identity_snapshot.get("workspace_fallback_calls", 0),
                    crop_identity_calls=identity_snapshot["identity_calls"],
                    crop_inplace_calls=identity_snapshot.get("inplace_calls", 0),
                    crop_gaussian_calls=identity_snapshot["gaussian_calls"],
                    crop_fallback_calls=identity_snapshot["fallback_calls"],
                    crop_identity_conversion_sum_s=identity_snapshot["identity_conversion_seconds"],
                    crop_gaussian_sum_s=identity_snapshot["gaussian_seconds"],
                    crop_positive_conversion_sum_s=identity_snapshot.get("positive_conversion_seconds", 0.0),
                    crop_positive_filter_sum_s=identity_snapshot.get("positive_filter_seconds", 0.0),
                    crop_positive_conversion_separately_measured=inplace_enabled,
                    crop_warp_sum_s=identity_snapshot["warp_seconds"],
                    crop_tensor_sum_s=identity_snapshot["tensor_seconds"],
                )
            if not prefetch:
                frames.close()
            metrics["decode_wait_s"] = prefetch.wait_s if prefetch else metrics["decode_work_s"]
            metrics["peak_prefetch_frames"] = prefetch.peak_queued if prefetch else 0
            metrics["wall_s"] = time.perf_counter() - started
            metrics["status"] = "not_committed"
            self.last_metrics = metrics
            write_json(output_path(request, "wilor-metrics.json"), metrics)
        progress.phase("main", "write")
        before_write = time.perf_counter()
        track = HandTrack(times, joints, orientations, valid, np.zeros_like(valid),
                          "metric_estimated", None, extras).validate()
        path = save_hand_track(output_path(request, "hands.npz"), track)
        metrics["write_wall_s"] = time.perf_counter() - before_write
        metrics["wall_s"] = time.perf_counter() - started
        metrics["status"] = "complete"
        # 计时独立 sidecar；不塞进模型数组，也不污染任务的产物/缓存契约。
        write_json(output_path(request, "wilor-metrics.json"), metrics)
        progress.phase("main", "complete")
        return {"hands": str(path)}, metrics
