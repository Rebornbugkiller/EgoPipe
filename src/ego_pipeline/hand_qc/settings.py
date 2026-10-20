"""候选阈值必须经独立人工样本校准后才能作效果声明。"""

import copy
import math
from pathlib import Path

import yaml

DEFAULTS = {
    "max_image_frames": None, "max_gap_s": 0.2,
    "flow_fb_px": 1.5, "flow_min_eigenvalue": 0.0001,
    "min_hand_size_px": 20.,
    "rule_revision": "uncalibrated-v2", "calibration_evidence": None,
    "thresholds": {
        "bone_change": 0.15, "bone_ratio_change": 0.15,
        "joint_bend_deg": 165., "wrist_residual": 0.15,
        "finger_residual": 0.15, "rotation_residual_deg": 20.,
        "boundary_displacement": 2.,
        "flow_residual": 0.2, "freeze_motion": 0.15,
    },
}


def validate(config=None):
    result = copy.deepcopy(DEFAULTS)
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(result):
            raise ValueError("未知 hand-qc 配置字段")
        thresholds = config.get("thresholds", {})
        if not isinstance(thresholds, dict) or set(thresholds) - set(result["thresholds"]):
            raise ValueError("未知质检阈值")
        result.update({k: v for k, v in config.items() if k != "thresholds"})
        result["thresholds"].update(thresholds)
    for k in ("max_gap_s", "flow_fb_px", "flow_min_eigenvalue", "min_hand_size_px"):
        v = result[k]
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} 必须为有限正数")
    limit = result["max_image_frames"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("max_image_frames 必须为正整数或 null")
    for name, value in result["thresholds"].items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"阈值 {name} 必须为有限正数")
    if not isinstance(result["rule_revision"], str) or not result["rule_revision"].strip():
        raise ValueError("规则版本不能为空")
    # 此字段只记录外部证据，不允许布尔开关把候选规则冒充已校准。
    if result["calibration_evidence"] is not None and not isinstance(result["calibration_evidence"], dict):
        raise ValueError("calibration_evidence 必须为证据对象或 null")
    return result


def load(path=None):
    return validate(yaml.safe_load(Path(path).read_text()) if path else None)
