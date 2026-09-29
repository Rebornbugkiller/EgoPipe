"""对照评测只比较同一原始时间轴，不通过缩放抹去尺度误差。"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import FINGERTIP_INDICES, HandTrack


def hand_errors(prediction: HandTrack, reference: HandTrack) -> dict[str, Any]:
    prediction.validate()
    reference.validate()
    if not np.array_equal(prediction.timestamps_s, reference.timestamps_s):
        raise ValueError("手部评测时间轴不一致")
    if prediction.scale_status == "relative" or reference.scale_status == "relative":
        raise ValueError("绝对手部误差要求米制输入；不能把相对尺度误差报告为米")
    valid = prediction.valid & reference.valid & ~reference.inferred
    wrist = np.linalg.norm(prediction.joints_camera[:, :, 0] - reference.joints_camera[:, :, 0], axis=-1)
    tips = np.linalg.norm(
        prediction.joints_camera[:, :, FINGERTIP_INDICES] - reference.joints_camera[:, :, FINGERTIP_INDICES],
        axis=-1,
    )
    relative_rotation = (
        np.swapaxes(reference.wrist_rotations_camera, -1, -2) @ prediction.wrist_rotations_camera
    )
    angle = np.degrees(np.arccos(np.clip((np.trace(relative_rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    result: dict[str, Any] = {
        "units": "m",
        "alignment": "none",
        "reference_inferred_excluded": True,
        "valid_hand_frames": int(valid.sum()),
        "reference_hand_frames": int(reference.valid.sum()),
    }
    for side, name in enumerate(("left", "right")):
        mask = valid[:, side]
        result[name] = {
            "coverage": float(mask.sum() / max(1, reference.valid[:, side].sum())),
            "wrist_mean_m": float(wrist[:, side][mask].mean()) if mask.any() else None,
            "fingertip_mean_m": float(tips[:, side][mask].mean()) if mask.any() else None,
            "wrist_rotation_mean_deg": float(angle[:, side][mask].mean()) if mask.any() else None,
        }
    return result
