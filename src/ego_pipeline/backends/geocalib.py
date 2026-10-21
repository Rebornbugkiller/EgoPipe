"""GeoCalib 官方 extractor；一组采样帧共享内参优化。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..decoding import validate_decoder_threads
from .common import (
    BackendError,
    add_repo,
    dependency,
    iter_video_frames,
    local_file,
    numpy,
    output_path,
    timeline,
    write_json,
)
from .runtime_guards import gpu_execution_lock


class GeoCalibBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model = None
        self.last_metrics: dict[str, Any] = {}

    def _load(self):
        if self.model is None:
            weights = local_file(self.config.get("weights"), "GeoCalib weights")
            add_repo(self.config)
            geocalib = dependency("geocalib")
            self.model = geocalib.GeoCalib(weights=str(weights)).to(self.config.get("device", "cuda")).eval()
        return self.model

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        self.last_metrics = {}
        if request.get("calibration") is not None:
            from .common import camera_parameters

            camera_parameters(request)
            path = write_json(output_path(request, "calibration.json"), request["calibration"])
            return {"calibration": str(path)}
        times, start, end = timeline(request)
        try:
            decoder_threads = validate_decoder_threads(self.config.get("decoder_threads", 0))
        except ValueError as exc:
            raise BackendError(str(exc)) from exc
        sampled_seek = self.config.get("sampled_seek", False)
        if type(sampled_seek) is not bool:
            raise BackendError("sampled_seek 必须为布尔值")
        decoder_flush_on_close = self.config.get("decoder_flush_on_close", True)
        if type(decoder_flush_on_close) is not bool:
            raise BackendError("decoder_flush_on_close 必须为布尔值")
        if self.config.get("camera_model", "pinhole") != "pinhole":
            raise BackendError("v0.1 的 GeoCalib 导出仅核实了 pinhole；鱼眼请提供已知标定或显式外部适配器")
        samples = int(self.config.get("sample_frames", 8))
        if samples < 1:
            raise BackendError("sample_frames 必须大于 0")
        indices = set(np.linspace(start, end - 1, min(len(times), samples), dtype=int).tolist())
        local_file(self.config.get("weights"), "GeoCalib weights")
        torch = dependency("torch")
        # 在原采样与像素输出完成后主动清理解码器，避免线程日志回调与析构互等。
        # 请求不能覆盖模型配置里的线程上限或收尾策略。
        decode_started = time.perf_counter()
        if sampled_seek:
            from .sampled_frames import iter_sampled_video_frames

            iterator = iter_sampled_video_frames(
                request, indices, decoder_threads=decoder_threads,
                decoder_flush_on_close=decoder_flush_on_close,
            )
        else:
            kwargs = {"decoder_flush_on_close": decoder_flush_on_close}
            if decoder_threads:
                kwargs["decoder_threads"] = decoder_threads
            iterator = iter_video_frames(request, selected=indices, **kwargs)
        frames = [frame for _, frame in iterator]
        self.last_metrics.update(sampled_seek=sampled_seek, sampled_frames=len(frames),
                                 sample_decode_wall_s=time.perf_counter() - decode_started,
                                 decoder_threads=decoder_threads,
                                 decoder_flush_on_close=decoder_flush_on_close)
        if not frames or any(frame.shape != frames[0].shape for frame in frames):
            raise BackendError("GeoCalib 共享内参要求采样帧尺寸一致")
        height, width = frames[0].shape[:2]
        inputs = (
            torch.from_numpy(np.stack([f[..., ::-1].copy().transpose(2, 0, 1) for f in frames])).float()
            / 255.0
        )
        with gpu_execution_lock(self.config), torch.inference_mode():
            model = self._load()
            # GeoCalib 的 NMF2D 用 torch.rand 生成随机初始基再迭代，不固定种子时
            # 同一输入每次的焦距会有约 1% 浮动，下游按阈值取合的帧会随之翻转。
            seed = self.config.get("seed")
            if seed is not None:
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
            result = model.calibrate(
                inputs.to(self.config.get("device", "cuda")), camera_model="pinhole", shared_intrinsics=True
            )
        camera = result["camera"]
        focal = numpy(camera.f).reshape(-1, 2)
        center = numpy(camera.c).reshape(-1, 2)
        values = np.concatenate((focal, center), axis=1)
        if not np.isfinite(values).all() or np.any(focal <= 0):
            raise BackendError("GeoCalib 返回无效焦距或主点")
        fx, fy, cx, cy = np.median(values, axis=0).tolist()
        diagnostics = {
            "sample_frame_indices": sorted(indices),
            "shared_intrinsics": True,
            "method": "geocalib",
            "camera_model": "pinhole",
        }
        for key in ("focal_uncertainty", "roll_uncertainty", "pitch_uncertainty"):
            if key in result:
                value = numpy(result[key])
                if np.isfinite(value).all():
                    diagnostics[key] = value.tolist()
        calibration = {
            "source": "estimated",
            "camera": {
                "width": width,
                "height": height,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "distortion_model": "pinhole",
                "distortion": [],
            },
            "diagnostics": diagnostics,
        }
        path = write_json(output_path(request, "calibration.json"), calibration)
        return {"calibration": str(path)}
