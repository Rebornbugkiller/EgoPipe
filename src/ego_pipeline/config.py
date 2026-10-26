"""只解析配置，不在加载配置时启动模型或连接集群。"""

from __future__ import annotations

import hashlib
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .contracts import Resources

DEFAULTS: dict[str, Any] = {
    "executor": "local",
    "scheduler": "barrier",
    "streaming": {
        "active_sessions": 14,
        "in_flight": 16,
        "in_flight_geometry": None,
        "in_flight_cpu": None,
        "geometry_slots": 7,
        "geometry_stage_slots": {},
        "geometry_priority_stages": [],
        "cpu_slots": 4,
        "fingerprint_slots": 2,
        "cpu_budget": 64,
        "stop_admission_after_s": None,
        "deadline_after_s": None,
        "admission_deadline_epoch": None,
        "deadline_epoch": None,
    },
    "resident_policy": {},
    "geometry": {"tasks_per_gpu": None, "shared_crop_cpus": 0},
    "task_key_version": 1,
    "task_store_root": None,
    "cluster": {},
    "long_video": {
        "enabled": False,
        "target_s": 120,
        "max_s": 300,
        "hand_chunk_s": 15,
        "max_split_depth": 2,
        "source_slots": 2,
        "source_prepare_ahead": 0,
        "motion_precheck": {"enabled": True},
    },
    "ray_address": None,
    "ray_temp_dir": None,
    "ray_num_cpus": None,
    "ray_object_store_gb": None,
    "max_in_flight": 8,
    "max_retries": 2,
    "retry_backoff_s": 1,
    "lock_timeout_s": 7200,
    "cache_dir": None,
    "hand_chunk_frames": 900,
    "index_decoder_threads": 0,
    "session_batch_size": 16,
    "forecast_min_video_hours": 100,
    "budget": {"gpu_count": 16, "target_video_hours": 10000, "days": 30, "reserve_fraction": 0.2},
    "stages": {
        "calibration": {"backend": "provided", "resources": {"cpus": 1, "gpus": 0}},
        "camera": {"backend": "imported", "resources": {"cpus": 1, "gpus": 0}},
        "hands": {"backend": "imported", "resources": {"cpus": 1, "gpus": 0}},
        "hand_temporal": {
            "enabled": False,
            "backend": "temporal",
            "resources": {"cpus": 1, "gpus": 0},
            "parameters": {},
        },
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = yaml.safe_load(Path(path).read_text()) if path else {}
    if source is None:
        source = {}
    if not isinstance(source, dict):
        raise ValueError("配置必须为 YAML 对象")
    unknown = set(source) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"未知配置项：{sorted(unknown)}")
    config = _merge(DEFAULTS, source)
    from .decoding import validate_decoder_threads

    validate_decoder_threads(config["index_decoder_threads"])
    if config["task_key_version"] not in (1, 2):
        raise ValueError("task_key_version 必须为 1 或 2")
    if not isinstance(config["cluster"], dict):
        raise ValueError("cluster 必须为对象")
    if config["executor"] not in {"local", "ray"}:
        raise ValueError("executor 必须为 local 或 ray")
    validate_ray_temp_dir(config)
    if config["scheduler"] not in {"barrier", "streaming"}:
        raise ValueError("scheduler 必须为 barrier 或 streaming")
    validate_long_video(config)
    streaming = config["streaming"]
    if set(streaming) != set(DEFAULTS["streaming"]):
        raise ValueError("streaming 包含未知配置项")
    for key in ("active_sessions", "in_flight", "geometry_slots", "cpu_slots", "fingerprint_slots", "cpu_budget"):
        if not isinstance(streaming[key], int) or streaming[key] < 1:
            raise ValueError(f"streaming.{key} 必须为正整数")
    for key in ("in_flight_geometry", "in_flight_cpu"):
        value = streaming[key]
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"streaming.{key} 必须为正整数或 null")
    limits = streaming["geometry_stage_slots"]
    if not isinstance(limits, dict) or set(limits) - {"calibration", "camera", "hands"}:
        raise ValueError("geometry_stage_slots 仅支持三个几何阶段")
    for value in limits.values():
        if type(value) is not int or not 1 <= value <= streaming["geometry_slots"]:
            raise ValueError("geometry_stage_slots 的槽数必须在 1 与 geometry_slots 之间")
    priority = streaming["geometry_priority_stages"]
    if (not isinstance(priority, list) or not all(isinstance(stage, str) for stage in priority)
            or len(set(priority)) != len(priority) or any(stage not in limits for stage in priority)):
        raise ValueError("geometry_priority_stages 只能列出已明确限制槽数的几何阶段，不能重复")
    if sum(limits[stage] for stage in priority) >= streaming["geometry_slots"]:
        raise ValueError("优先阶段必须给其余几何阶段留出共享槽")
    for key in ("stop_admission_after_s", "deadline_after_s", "admission_deadline_epoch", "deadline_epoch"):
        value = streaming[key]
        if value is not None and (not math.isfinite(float(value)) or value < 0):
            raise ValueError(f"streaming.{key} 必须为非负有限秒数或 null")
    stop, deadline = streaming["stop_admission_after_s"], streaming["deadline_after_s"]
    if stop is not None and deadline is not None and stop > deadline:
        raise ValueError("停止接收新会话的时间不能晚于硬截止")
    stop, deadline = streaming["admission_deadline_epoch"], streaming["deadline_epoch"]
    if stop is not None and deadline is not None and stop > deadline:
        raise ValueError("停止接收新会话的时刻不能晚于硬截止")
    if not isinstance(config["resident_policy"], dict):
        raise ValueError("resident_policy 必须为对象")
    geometry = config["geometry"]
    if not isinstance(geometry, dict) or set(geometry) != {"tasks_per_gpu", "shared_crop_cpus"}:
        raise ValueError("geometry 仅支持 tasks_per_gpu/shared_crop_cpus")
    concurrency = geometry["tasks_per_gpu"]
    if concurrency is not None:
        if type(concurrency) is not int or concurrency not in (1, 2):
            raise ValueError("geometry.tasks_per_gpu 必须为 1、2 或 null")
        legacy = source.get("resident_policy", {}).get("cooperative_feed")
        if legacy is not None and legacy != (concurrency == 2):
            raise ValueError("geometry.tasks_per_gpu 与 cooperative_feed 冲突")
        config["resident_policy"]["cooperative_feed"] = concurrency == 2
        config["stages"]["hands"]["max_concurrent_requests"] = concurrency
    shared = geometry["shared_crop_cpus"]
    if (type(shared) is not int or shared < 0 or shared >= config["stages"]["hands"]["resources"]["cpus"]
            or (shared and not config["resident_policy"].get("cooperative_feed"))):
        raise ValueError("geometry.shared_crop_cpus 必须小于 hands CPU 需求，且仅用于双请求共享池")
    for key in ("ray_num_cpus", "ray_object_store_gb"):
        if config[key] is not None and (not math.isfinite(float(config[key])) or config[key] <= 0):
            raise ValueError(f"{key} 必须为正数或 null")
    for key in ("forecast_min_video_hours",):
        if not math.isfinite(float(config[key])) or config[key] < 0:
            raise ValueError(f"{key} 必须为非负有限数值")
    for key in ("max_in_flight", "hand_chunk_frames", "session_batch_size"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if not isinstance(config["max_retries"], int) or config["max_retries"] < 0:
        raise ValueError("max_retries 必须为非负整数")
    if config["retry_backoff_s"] < 0 or config["lock_timeout_s"] <= 0:
        raise ValueError("重试/锁等待时间无效")
    if set(config["stages"]) != set(DEFAULTS["stages"]):
        raise ValueError("stages 只支持 calibration、camera、hands、hand_temporal")
    for stage in config["stages"].values():
        Resources(**stage["resources"])
        if not isinstance(stage.get("backend"), str):
            raise ValueError("每个算子必须指定 backend")
    temporal = config["stages"]["hand_temporal"]
    if not isinstance(temporal["enabled"], bool):
        raise ValueError("hand_temporal.enabled 必须为布尔值")
    if temporal["backend"] != "temporal" or temporal["resources"].get("gpus", 0) != 0:
        raise ValueError("hand_temporal 必须使用 temporal CPU 后端")
    if not isinstance(temporal["parameters"], dict):
        raise ValueError("hand_temporal.parameters 必须为对象")
    if temporal["enabled"] or temporal["parameters"]:
        from .hand_temporal import validate_temporal_config

        temporal["parameters"] = validate_temporal_config(temporal["parameters"])
    budget = config["budget"]
    if any(not math.isfinite(float(v)) for v in budget.values()):
        raise ValueError("算力预算必须为有限数值")
    if min(budget["gpu_count"], budget["target_video_hours"], budget["days"]) <= 0:
        raise ValueError("算力预算必须为正数")
    if not 0 <= budget["reserve_fraction"] < 1:
        raise ValueError("reserve_fraction 必须位于 [0,1)")
    return config


def validate_long_video(config: dict[str, Any]) -> None:
    options = config.get("long_video", DEFAULTS["long_video"])
    if not isinstance(options, dict) or set(options) != set(DEFAULTS["long_video"]):
        raise ValueError("long_video 包含未知或缺失配置项")
    for key in ("enabled",):
        if type(options[key]) is not bool:
            raise ValueError(f"long_video.{key} 必须为布尔值")
    for key in ("target_s", "max_s", "hand_chunk_s"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"long_video.{key} 必须为正有限秒数")
    if not options["target_s"] <= options["max_s"] <= 300:
        raise ValueError("long_video 要求 target_s <= max_s <= 300")
    if type(options["max_split_depth"]) is not int or not 0 <= options["max_split_depth"] <= 2:
        raise ValueError("long_video.max_split_depth 必须为 0 到 2")
    if type(options["source_slots"]) is not int or options["source_slots"] < 1:
        raise ValueError("long_video.source_slots 必须为正整数")
    if type(options["source_prepare_ahead"]) is not int or options["source_prepare_ahead"] not in (0, 1):
        raise ValueError("long_video.source_prepare_ahead 必须为 0 或 1")
    if not isinstance(options["motion_precheck"], dict):
        raise ValueError("long_video.motion_precheck 必须为对象")
    if options["enabled"] and config["scheduler"] != "streaming":
        raise ValueError("long_video 需要 scheduler=streaming")


def validate_ray_temp_dir(config: dict[str, Any]) -> None:
    """本机 Ray 会在临时根追加 session/socket 后缀，提前检查 Unix socket 字节上限。"""
    if config.get("executor") != "ray" or config.get("ray_address") is not None:
        return
    directory = config.get("ray_temp_dir")
    if directory is None:
        return
    if not isinstance(directory, str) or not Path(directory).is_absolute() or "\x00" in directory:
        raise ValueError("ray_temp_dir 必须是绝对本地目录")
    # Linux PID_MAX_LIMIT 至多七位；日期、微秒和 socket 名与 Ray 本地 session 布局一致。
    suffix = "/session_2000-01-01_00-00-00_000000_9999999/sockets/plasma_store"
    size = len(os.fsencode(directory.rstrip("/") + suffix))
    if size > 107:
        raise ValueError(f"ray_temp_dir 过长：Ray socket 路径预计 {size} 字节，超过 AF_UNIX 的 107 字节上限；"
                         "请显式配置更短的本机临时目录")


def source_version() -> str:
    """源码变化让任务缓存自动失效；部署时各节点使用相同 wheel。"""
    root = Path(__file__).parent
    hasher = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        hasher.update(str(path.relative_to(root)).encode())
        hasher.update(path.read_bytes())
    return "0.1.0+" + hasher.hexdigest()[:16]
