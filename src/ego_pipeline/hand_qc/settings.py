"""量化方法参数，不提供质量阈值或自动裁决。"""

import copy
import math
from pathlib import Path

import yaml

DEFAULTS = {
    "max_image_frames": None,
    "max_gap_s": 0.2,
    "flow_fb_px": 1.5,
    "flow_min_eigenvalue": 0.0001,
    "min_projection_span_px": 20.0,
    "row_group_size": 4096,
}


def validate(config=None):
    result = copy.deepcopy(DEFAULTS)
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(result):
            raise ValueError("旧阈值/校准配置已退役；仅接受量化方法参数")
        result.update(config)
    for name in ("max_gap_s", "flow_fb_px", "flow_min_eigenvalue", "min_projection_span_px"):
        value = result[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须为有限正数")
    for name in ("max_image_frames", "row_group_size"):
        value = result[name]
        if value is None and name == "max_image_frames":
            continue
        if type(value) is not int or value <= 0 or (name == "row_group_size" and value > 65536):
            raise ValueError(f"{name} 必须为正整数")
    return result


def load(path=None):
    return validate(yaml.safe_load(Path(path).read_text()) if path else None)
