"""手部失效诊断，只读取有效标记，不参与模型判定。

invalid_reason 是处理状态码；3 可能有效，不能用 != 0 代替 ~valid。
旧产物证据不足时返回 UNKNOWN，不把未处理误报为无框。
"""

from enum import IntEnum

import numpy as np

from .geometry import GeometryError, HandTrack


class HandReason(IntEnum):
    UNKNOWN = -1
    NONE = 0
    DETECTOR_NO_BOX = 1
    DETECTOR_AMBIGUOUS = 2
    DETECTOR_AMBIGUOUS_SELECTED = 3
    GEOMETRY_INVALID = 4
    PROJECTION_RMSE = 5
    NOT_PROCESSED = 6


REASON_LABELS = {
    -1: "未知（证据不足）", 0: "有效", 1: "检测无框", 2: "同侧多框，已拒绝",
    3: "同侧多框，已选最高分（未验证身份）", 4: "几何重建无效",
    5: "投影自洽残差超阈值", 6: "未完成重建",
}


def failure_reasons(track: HandTrack, max_rmse: float | None = None) -> tuple[np.ndarray, str]:
    """优先读取埋点；旧产物只在 extras 足以定位门槛时归因。"""
    if "invalid_reason" in track.extras:
        reasons = track.extras["invalid_reason"]
        if reasons.shape != track.valid.shape or reasons.dtype.kind not in "iu":
            raise GeometryError("invalid_reason 必须是 (N,2) 整数数组")
        if not np.isin(reasons, list(REASON_LABELS)).all():
            raise GeometryError("invalid_reason 包含未知状态码")
        return reasons.copy(), "instrumented"
    reasons = np.full(track.valid.shape, HandReason.UNKNOWN, dtype=np.int8)
    reasons[track.valid] = HandReason.NONE
    counts = track.extras.get("detection_count")
    policy = str(track.extras.get("identity_policy", "unknown"))
    if counts is not None:
        if counts.shape != track.valid.shape:
            raise GeometryError("detection_count 必须是 (N,2)")
        if policy == "reject":
            reasons[~track.valid & (counts > 1)] = HandReason.DETECTOR_AMBIGUOUS
        elif policy == "highest_confidence":
            reasons[track.valid & (counts > 1)] = HandReason.DETECTOR_AMBIGUOUS_SELECTED
        processed = track.extras.get("detector_processed")
        if processed is not None:
            reasons[~track.valid & (counts == 0) & processed] = HandReason.DETECTOR_NO_BOX
    error = track.extras.get("projection_rmse_px")
    threshold = track.extras.get("max_projection_rmse_px", max_rmse)
    if error is not None and threshold is not None:
        reasons[~track.valid & np.isfinite(error) & (error > float(threshold))] = HandReason.PROJECTION_RMSE
    # 原始预测有值但残差缺失也可能是未处理，不能据此断言几何异常。
    return reasons, "inferred_from_extras"
