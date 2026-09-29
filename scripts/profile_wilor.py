"""隔离 WiLoR 阶段计时；固定小段输入，不把单模型速度当端到端吞吐。"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--memory-fraction", type=float, default=0.08)
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.memory_fraction <= 1:
        raise ValueError("frames 和 memory-fraction 超出范围")
    import cv2
    import numpy as np
    import torch

    from ego_pipeline.backends import wilor
    from ego_pipeline.backends.common import dependency
    from ego_pipeline.geometry import load_hand_track

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("须显式分配一张可见 GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request = json.loads(Path(args.request).read_text())
    n = min(args.frames, len(request["timestamps_s"]))
    request.update(timestamps_s=request["timestamps_s"][:n],
                   frame_end=request.get("frame_start", 0) + n, output_dir=str(output))
    config = json.loads(Path(args.config).read_text())
    elapsed = defaultdict(float)
    counts = defaultdict(int)

    def timed(name, fn):
        def invoke(*a, **kw):
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                elapsed[name] += time.perf_counter() - t
                counts[name] += 1
        return invoke

    original_frames = wilor.iter_video_frames

    def frames(*a, **kw):
        iterator = iter(original_frames(*a, **kw))
        while True:
            t = time.perf_counter()
            try:
                item = next(iterator)
            except StopIteration:
                elapsed["decode"] += time.perf_counter() - t
                return
            elapsed["decode"] += time.perf_counter() - t
            counts["decode"] += 1
            yield item

    wilor.iter_video_frames = frames
    wilor.camera_space_hand = timed("geometry", wilor.camera_space_hand)
    wilor.rectified_frame = timed("rectification", wilor.rectified_frame)
    backend = wilor.WiLoRBackend(config)
    started = time.perf_counter()
    timed("load", backend._load)()
    dataset = dependency("wilor.datasets.vitdet_dataset").ViTDetDataset
    dataset.__getitem__ = timed("crop", dataset.__getitem__)
    original_detector = backend.detector

    def detection(*a, **kw):
        torch.cuda.synchronize()
        try:
            return original_detector(*a, **kw)
        finally:
            torch.cuda.synchronize()

    backend.detector = timed("detector", detection)
    original_forward = backend.model.forward

    def forward(*a, **kw):
        torch.cuda.synchronize()
        try:
            return original_forward(*a, **kw)
        finally:
            torch.cuda.synchronize()

    backend.model.forward = timed("reconstruction", forward)
    torch.cuda.reset_peak_memory_stats()
    result = backend.run(request)
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    track = load_hand_track(result["hands"])
    if not np.array_equal(track.timestamps_s, request["timestamps_s"]):
        raise ValueError("输出时间戳发生变化")
    report = {
        "kind": "single_gpu_profile_with_synchronization",
        "frames": n, "wall_seconds_including_load": wall,
        "timings_seconds": dict(elapsed), "calls": dict(counts),
        "valid_left": int(track.valid[:, 0].sum()), "valid_right": int(track.valid[:, 1].sum()),
        "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "note": "逐调用 CUDA 同步仅用于定位耗时；不是完整管线吞吐。GPU7上与空闲caption服务共存，需单独复核。",
    }
    (output / "profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
