"""技术可执行条件与原始量化配方；不包含内容质量门槛。"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

DEFAULTS = {
    "schema_version": "ego.precheck.v2",
    "admission_policy": "technical_only",
    "mode": "report",
    "analysis": {
        "sample_interval_s": 1.0,
        "max_side": 640,
        "timeout_s": 3600.0,
        "max_pixels": 33554432,
        "dark_threshold": 25,
        "bright_threshold": 245,
        "continuous_max_side": 160,
    },
    "interval_policy": {"timestamp_gap_s": 2.0},
    "technical_revision": "source-decode-pts-v3",
}


def number(value, *, positive=False):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def load_settings(path=None):
    supplied = yaml.safe_load(Path(path).read_text()) if path else {}
    return validate_settings({} if supplied is None else supplied)


def policy_key(config):
    """数值采样参数不改变技术准入资格。"""
    from ..contracts import digest, file_digest

    return digest(
        {
            "schema": "ego.precheck.technical-policy.v3",
            "technical_revision": config["technical_revision"],
            "timestamp_gap_s": config["interval_policy"]["timestamp_gap_s"],
            "policy_code": {
                name: file_digest(Path(__file__).parent / name) for name in ("intervals.py", "v2_policy.py")
            },
        }
    )


def validate_settings(supplied, base=None):
    if not isinstance(supplied, dict):
        raise ValueError("预检配置必须为对象")
    retired = set(supplied) & {"rules", "semantic"}
    if retired or supplied.get("admission_policy", "technical_only") != "technical_only":
        raise ValueError("旧内容准入配置已移除；请迁移到 technical_only 原始量化配置")
    if set(supplied) - set(DEFAULTS):
        raise ValueError("预检配置含未知字段")
    config = copy.deepcopy(DEFAULTS)
    for k, v in supplied.items():
        if k in {"analysis", "interval_policy"}:
            if not isinstance(v, dict) or set(v) - set(DEFAULTS[k]):
                raise ValueError(f"{k} 含已退役或未知配置，请迁移量化配置")
            config[k].update(v)
        else:
            config[k] = v
    if config["schema_version"] != "ego.precheck.v2":
        raise ValueError("旧预检版本已退役；仅支持 ego.precheck.v2 技术准入")
    if config["mode"] not in {"report", "enforce"}:
        raise ValueError("mode 必须为 report 或 enforce")
    if not isinstance(config["technical_revision"], str) or not config["technical_revision"].strip():
        raise ValueError("technical_revision 不能为空")
    for k, v in config["analysis"].items():
        if not number(v, positive=True):
            raise ValueError(f"analysis.{k} 必须为有限正数")
    for k in {
        "max_side",
        "continuous_max_side",
        "max_pixels",
        "dark_threshold",
        "bright_threshold",
    }:
        if type(config["analysis"][k]) is not int:
            raise ValueError(f"analysis.{k} 必须为整数")
    a = config["analysis"]
    if (
        not 32 <= a["continuous_max_side"] <= 640
        or not 64 <= a["max_side"] <= 1920
        or a["max_pixels"] > 134217728
    ):
        raise ValueError("图像尺寸预算超出允许范围")
    if not a["dark_threshold"] < a["bright_threshold"] < 256:
        raise ValueError("采样预算或像素测量阈值无效")
    if not number(config["interval_policy"]["timestamp_gap_s"], positive=True):
        raise ValueError("timestamp_gap_s 必须为有限正数")
    return config
