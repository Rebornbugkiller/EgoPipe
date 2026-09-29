"""合成工程样例：只验证编排、格式、重试与回放，不代表模型效果。"""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np

from .geometry import CameraTrack, HandTrack, save_camera_track, save_hand_track
from .media import index_video
from .store import write_json


def generate_demo(directory: str | Path, seconds: int = 4, fps: int = 30) -> Path:
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if seconds < 1 or fps < 1:
        raise ValueError("时长和帧率必须为正整数")
    video = root / "synthetic.mp4"
    if video.exists():
        raise FileExistsError(f"样例目录已有视频：{video}；请选择新目录")
    n, width, height = seconds * fps, 320, 240
    joints = np.empty((n, 2, 21, 3))
    rotations = np.tile(np.eye(3), (n, 2, 1, 1))
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        yy, xx = np.mgrid[:height, :width]
        for frame_id in range(n):
            rgb = np.zeros((height, width, 3), dtype=np.uint8) + 22
            rgb[::20, :, :] = 35
            rgb[:, ::20, :] = 35
            for side in range(2):
                wrist = np.array([(-0.16 if side == 0 else 0.16) + 0.025 * np.sin(frame_id / 15), 0.07, 0.7])
                joints[frame_id, side, 0] = wrist
                for finger in range(5):
                    for joint in range(4):
                        joints[frame_id, side, 1 + finger * 4 + joint] = wrist + np.array(
                            [(finger - 2) * 0.018, -(joint + 1) * 0.022, -0.005 * finger]
                        )
                for x, y, z in joints[frame_id, side]:
                    u, v = 300 * x / z + 160, 300 * y / z + 120
                    circle = (xx - u) ** 2 + (yy - v) ** 2 <= 10
                    rgb[circle] = [59, 210, 185] if side == 0 else [242, 169, 70]
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    timestamps = np.asarray(index_video(video)["timestamps_s"])
    valid = np.ones((n, 2), dtype=bool)
    valid[n // 3 : n // 3 + 3, 1] = False
    inferred = np.zeros_like(valid)
    inferred[n // 2 : n // 2 + 2, 0] = True
    camera = CameraTrack(
        timestamps,
        np.column_stack((timestamps * 0.02, np.zeros((n, 2)))),
        np.tile(np.eye(3), (n, 1, 1)),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=int),
        "metric_estimated",
        "synthetic-common-scale",
        {"synthetic": np.array(True)},
    )
    hands = HandTrack(
        timestamps,
        joints,
        rotations,
        valid,
        inferred,
        "metric_estimated",
        "synthetic-common-scale",
        {"synthetic": np.array(True), "raw_joints": joints.copy()},
    )
    save_camera_track(root / "camera.npz", camera)
    save_hand_track(root / "hands.npz", hands)
    write_json(
        root / "calibration.json",
        {
            "camera": {
                "width": width,
                "height": height,
                "fx": 300,
                "fy": 300,
                "cx": 160,
                "cy": 120,
                "distortion_model": "pinhole",
                "distortion": [],
            }
        },
    )
    write_json(
        root / "captions.json",
        {
            "segments": [
                {
                    "start_s": 0,
                    "end_s": seconds,
                    "hand": "both",
                    "action": "工程演示",
                    "object": "合成手部点",
                    "caption": "合成样例：双手点位左右移动，仅验证工程流程",
                }
            ]
        },
    )
    manifest = {
        "session_id": "synthetic-demo",
        "video_path": "synthetic.mp4",
        "calibration_path": "calibration.json",
        "imported_camera_path": "camera.npz",
        "imported_hands_path": "hands.npz",
        "imported_captions_path": "captions.json",
        "tags": ["synthetic", "engineering-only"],
    }
    path = root / "sessions.jsonl"
    path.write_text(json.dumps(manifest, ensure_ascii=False) + "\n")
    return path
