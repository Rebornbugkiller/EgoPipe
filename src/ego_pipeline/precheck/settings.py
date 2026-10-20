"""检测配方和准入规则分别版本化。候选阈值不是生产质量承诺。"""
from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import yaml

from . import ROUTES

DEFAULTS = {
    "mode": "report",
    "analysis": {
        "sample_interval_s": 10.0, "burst_interval_s": 60.0, "burst_seconds": 2.0,
        "burst_fps": 5.0, "max_samples": 10000, "max_side": 640,
        "timeout_s": 3600.0, "max_evidence": 24, "max_pixels": 33554432,
        "model_path": None, "model_sha256": None,
        "dark_threshold": 25, "bright_threshold": 245, "exposure_ratio": 0.8,
        "blur_variance": 50.0, "min_hand_area_ratio": 0.01, "min_hand_side_px": 24,
        "edge_margin_ratio": 0.02, "detection_confidence": 0.5,
        "motion_gap_s": 0.5, "operation_speed": 0.01, "shake_speed": 0.15,
        "shake_rotation_deg_s": 45.0,
    },
    "rules": {"revision": "uncalibrated", "calibrated": False,
              "common": {}, "handpose": {}, "caption": {}},
}

METRICS = {
    "duration_s", "fps", "width", "height", "black_ratio", "overexposed_ratio",
    "blur_ratio", "blockiness_mean", "low_information_ratio", "border_ratio_mean",
    "freeze_ratio", "static_ratio", "scene_change_ratio", "hand_visible_ratio",
    "hand_usable_ratio", "single_hand_ratio", "two_hands_ratio", "hand_small_ratio",
    "hand_edge_ratio", "hand_blur_ratio", "hand_dark_ratio", "hand_overexposed_ratio",
    "operation_active_ratio", "tracking_failure_ratio", "shake_ratio",
}
GEOMETRY_METRICS = {"tracking_failure_ratio", "shake_ratio", "scene_change_ratio"}


def number(value, *, positive=False):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def load_settings(path=None):
    supplied = yaml.safe_load(Path(path).read_text()) if path else {}
    return validate_settings({} if supplied is None else supplied, Path(path).resolve().parent if path else Path.cwd())


def validate_settings(supplied, base=None):
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("预检配置仅支持 mode、analysis、rules")
    config = copy.deepcopy(DEFAULTS)
    for section in ("analysis", "rules"):
        raw = supplied.get(section, {})
        if not isinstance(raw, dict) or set(raw) - set(DEFAULTS[section]):
            raise ValueError(f"预检 {section} 含未知配置")
        config[section].update(raw)
    config["mode"] = supplied.get("mode", "report")
    if not isinstance(config["mode"], str) or config["mode"] not in {"report", "enforce"}:
        raise ValueError("预检 mode 必须为 report 或 enforce")
    a = config["analysis"]
    for key, value in a.items():
        if key not in {"model_path", "model_sha256"} and not number(value, positive=True):
            raise ValueError(f"analysis.{key} 必须为有限正数")
    for key in ("max_samples", "max_side", "max_evidence", "max_pixels", "min_hand_side_px",
                "dark_threshold", "bright_threshold"):
        if type(a[key]) is not int:
            raise ValueError(f"analysis.{key} 必须为整数")
    if not (64 <= a["max_side"] <= 1920 and a["max_samples"] <= 100000
            and a["max_evidence"] <= 500 and a["max_pixels"] <= 134217728):
        raise ValueError("预检图像／样本上限超出允许范围")
    if a["burst_seconds"] > a["burst_interval_s"] or a["burst_fps"] > 30 or a["motion_gap_s"] > .5:
        raise ValueError("连续窗口、帧率或运动间隔无效")
    for key in ("exposure_ratio", "min_hand_area_ratio", "edge_margin_ratio", "detection_confidence"):
        if a[key] > 1:
            raise ValueError(f"analysis.{key} 必须在 (0,1] 内")
    if not a["dark_threshold"] < a["bright_threshold"] < 256:
        raise ValueError("曝光阈值顺序无效")
    if a["model_path"] is not None:
        if not isinstance(a["model_path"], str) or not a["model_path"]:
            raise ValueError("model_path 必须是本地模型路径")
        if not isinstance(a["model_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", a["model_sha256"]):
            raise ValueError("必须提供模型的完整小写 SHA-256")
        model = Path(a["model_path"]).expanduser()
        a["model_path"] = str((base or Path.cwd()).joinpath(model).resolve())
    elif a["model_sha256"] is not None:
        raise ValueError("模型哈希需要配套 model_path")
    rules = config["rules"]
    if type(rules["calibrated"]) is not bool or not isinstance(rules["revision"], str) or not rules["revision"].strip():
        raise ValueError("规则需要 calibrated 布尔值和非空 revision")
    if rules["calibrated"] and rules["revision"] == "uncalibrated":
        raise ValueError("已校准规则需要独立版本名")
    for group in ("common", *ROUTES):
        if not isinstance(rules[group], dict):
            raise ValueError(f"rules.{group} 必须为对象")
        for metric, bounds in rules[group].items():
            if metric not in METRICS or not isinstance(bounds, dict) or not bounds or set(bounds) - {"min", "max"}:
                raise ValueError(f"未知预检指标或边界：{metric}")
            if metric in GEOMETRY_METRICS:
                raise ValueError(f"{metric} 首版仅报告几何风险，不作为手部／动作准入条件")
            for value in bounds.values():
                if not number(value) or ((metric.endswith("_ratio") or metric.endswith("_ratio_mean")) and value > 1):
                    raise ValueError(f"指标 {metric} 边界无效")
            if bounds.get("min", 0) > bounds.get("max", float("inf")):
                raise ValueError(f"指标 {metric} 下限大于上限")
    return config
