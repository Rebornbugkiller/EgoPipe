"""Caption 独立配置：加载配置不会连接模型、占 GPU 或下载权重。"""
from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

COSMOS_REVISION = "f543c56225b2e04d0ad141e29655be3a45d9c455"
DEFAULTS = {
    "model": {
        "id": "nvidia/Cosmos3-Super", "revision": COSMOS_REVISION,
        "processor_revision": COSMOS_REVISION, "runtime_revision": None, "runtime_content_sha256": None,
        "base_url": "http://127.0.0.1:8001/v1", "api_key_env": None,
        "timeout_s": 600.0, "temperature": 0.2, "max_tokens": 4096, "seed": 0,
    },
    "window_s": 30.0, "context_s": 3.0, "sample_fps": 4.0, "refine_fps": 8.0,
    "max_retries": 2, "retry_backoff_s": 1.0, "concurrency": 1,
    "precheck_config": None, "service_accounting": None, "allow_unattested_service": False,
    "proxy": {"max_side": 1280, "codec": "libx264", "crf": 18,
              "decoder_threads": 1, "max_gap_s": 0.5},
    "inference_params": {"top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0,
                         "presence_penalty": 0.0},
}


def _number(value, *, minimum=0, inclusive=True):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and (value >= minimum if inclusive else value > minimum))


def _revision(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})", value):
        raise ValueError(f"{name} 必须为完整模型 commit 或 sha256 内容版本，不能使用 main/latest")


def validate_settings(supplied, base=None):
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("Caption 配置包含未知配置项")
    config = copy.deepcopy(DEFAULTS)
    for key, value in supplied.items():
        if isinstance(DEFAULTS[key], dict):
            if not isinstance(value, dict) or set(value) - set(DEFAULTS[key]):
                raise ValueError(f"Caption {key} 包含未知配置项")
            config[key].update(value)
        else:
            config[key] = value
    model = config["model"]
    if not isinstance(model["id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}", model["id"]):
        raise ValueError("model.id 必须为模型名称")
    for name in ("revision", "processor_revision"):
        _revision(model[name], f"model.{name}")
    runtime = model["runtime_revision"]
    if model["runtime_content_sha256"] is not None and (
            not isinstance(model["runtime_content_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", model["runtime_content_sha256"])):
        raise ValueError("model.runtime_content_sha256 必须为完整的运行时内容 SHA256")
    if runtime is not None:
        if (not isinstance(runtime, str) or not runtime.strip() or len(runtime) > 512
                or any(token in runtime.lower() for token in ("latest", "todo", "tbd", "replace_", "<", ">"))
                or runtime.lower() in {"main", "master"}):
            raise ValueError("model.runtime_revision 必须固定实际推理运行时，不能用分支或占位符")
    try:
        url = urlsplit(model["base_url"])
        valid_url = (url.scheme in {"http", "https"} and url.hostname and not url.username
                     and not url.password and not url.query and not url.fragment)
        _ = url.port
    except (ValueError, TypeError, AttributeError):
        valid_url = False
    if not valid_url:
        raise ValueError("model.base_url 必须为不含凭证、查询参数的 HTTP(S) 服务地址")
    key = model["api_key_env"]
    if key is not None and (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)):
        raise ValueError("model.api_key_env 只能指定环境变量名，不能写入密钥")
    if not _number(model["timeout_s"], inclusive=False):
        raise ValueError("model.timeout_s 必须为有限正数")
    if not _number(model["temperature"]) or model["temperature"] > 2:
        raise ValueError("model.temperature 必须位于 [0,2]")
    if type(model["max_tokens"]) is not int or not 1 <= model["max_tokens"] <= 65536:
        raise ValueError("model.max_tokens 必须为 1 到 65536 的整数")
    if type(model["seed"]) is not int or not -(2**63) <= model["seed"] < 2**63:
        raise ValueError("model.seed 必须为 64 位整数")
    for name in ("window_s", "sample_fps", "refine_fps"):
        if not _number(config[name], inclusive=False):
            raise ValueError(f"{name} 必须为有限正数")
    if not _number(config["context_s"]):
        raise ValueError("context_s 必须为有限非负数")
    if (config["window_s"] > 300 or config["context_s"] > config["window_s"]
            or config["sample_fps"] > 30 or config["refine_fps"] > 30
            or config["refine_fps"] < config["sample_fps"]):
        raise ValueError("窗口／上下文／采样率配置无效，不能降低复核采样率")
    for name in ("max_retries", "concurrency"):
        if type(config[name]) is not int or config[name] < (1 if name == "concurrency" else 0):
            raise ValueError(f"{name} 必须为有效整数")
    if type(config["allow_unattested_service"]) is not bool:
        raise ValueError("allow_unattested_service 必须为布尔值")
    if config["concurrency"] > 32 or config["max_retries"] > 10:
        raise ValueError("并发或重试次数过大")
    if not _number(config["retry_backoff_s"]):
        raise ValueError("retry_backoff_s 必须为有限非负数")
    proxy = config["proxy"]
    if type(proxy["max_side"]) is not int or not 64 <= proxy["max_side"] <= 4096:
        raise ValueError("proxy.max_side 必须为 64 到 4096 的整数")
    if proxy["codec"] != "libx264":
        raise ValueError("proxy.codec 当前仅支持 libx264")
    if type(proxy["crf"]) is not int or not 0 <= proxy["crf"] <= 30:
        raise ValueError("proxy.crf 必须为 0 到 30 的整数")
    if type(proxy["decoder_threads"]) is not int or not 0 <= proxy["decoder_threads"] <= 64:
        raise ValueError("proxy.decoder_threads 必须为 0 到 64 的整数")
    if not _number(proxy["max_gap_s"], inclusive=False):
        raise ValueError("proxy.max_gap_s 必须为有限正数")
    params = config["inference_params"]
    if not _number(params["top_p"], inclusive=False) or params["top_p"] > 1:
        raise ValueError("inference_params.top_p 必须位于 (0,1]")
    if type(params["top_k"]) is not int or (params["top_k"] != -1 and params["top_k"] < 1):
        raise ValueError("inference_params.top_k 必须为 -1 或正整数")
    if not _number(params["repetition_penalty"], inclusive=False):
        raise ValueError("inference_params.repetition_penalty 必须为正数")
    if (not _number(params["presence_penalty"], minimum=-2)
            or params["presence_penalty"] > 2):
        raise ValueError("inference_params.presence_penalty 必须位于 [-2,2]")
    for name in ("precheck_config", "service_accounting"):
        if config[name] is not None:
            if not isinstance(config[name], str) or not config[name].strip():
                raise ValueError(f"{name} 必须为本地配置／记录路径")
            path = Path(config[name]).expanduser()
            config[name] = str(((base or Path.cwd()) / path).resolve())
    return config


def load_settings(path=None):
    source = yaml.safe_load(Path(path).read_text()) if path else {}
    return validate_settings({} if source is None else source, Path(path).resolve().parent if path else None)
