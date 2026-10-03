"""把语义身份和节点执行信息分开，v1 账本不受影响。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import ExecutionSpec, TaskIdentity, digest, file_digest

# 这些项只控制执行，不控制模型输出。未知参数保留，防止漏掉质量变化。
EXECUTION_KEYS = {
    "resources", "argv", "env", "cwd", "timeout_s", "startup_timeout_s", "python",
    "max_concurrent_requests", "gpu_lock_path", "load_gate_dir", "runtime_dir", "base_url",
    "repo_path", "device", "crop_workers", "crop_identity_candidate", "prefetch_frames", "frame_prefetch", "double_buffer",
    "decoder_threads", "decoder_flush_on_close",
    "cooperative_feed", "feed_ready_batches", "feed_pinned_bytes", "feed_queue_bytes", "feed_crop_batches",
    "prepared_frame_cache", "prepared_frame_cache_dir", "prepared_frame_cache_memory_bytes",
    "prepared_frame_cache_max_bytes", "sampled_seek",
    "crop_inplace_candidate",
    "feed_input_keys", "asset_fingerprints", "model_assets", "retry_backoff_s",
}


def semantic_config(config: dict[str, Any]) -> dict[str, Any]:
    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in sorted(value.items()) if k not in EXECUTION_KEYS}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, str) and Path(value).is_absolute():
            path = Path(value)
            if path.is_file():
                return {"content_sha256": file_digest(path)}
            if path.is_dir():
                files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in {".pkl", ".npz", ".json", ".yaml", ".yml"})
                if not files:
                    raise ValueError("模型目录没有可校验的资产")
                return {"tree_sha256": digest({str(p.relative_to(path)): file_digest(p) for p in files})}
            raise ValueError("逻辑质量配置包含未冻结的绝对路径；请提供内容版本")
        return value
    result = normalize(config)
    assets = config.get("model_assets", {})
    hashes = config.get("asset_fingerprints", {})
    model_assets = {}
    for key, path in assets.items():
        if key == "bridge_config":
            from .model_versions import freeze_model_versions
            bridge = freeze_model_versions({"model": json.loads(Path(path).read_text())})["model"]
            result["bridge_model"] = semantic_config(bridge)
        else:
            model_assets[key] = hashes.get("model_assets/" + key) or file_digest(path)
    if model_assets:
        result["model_content"] = model_assets
    stable_hashes = {k: v for k, v in hashes.items() if k != "model_assets/bridge_config"}
    if stable_hashes:
        result["model_hashes"] = stable_hashes
    return result


def identity_for(stage, current, config, cfg, extra):
    recipes = config.get("_logical_stage_config") or {
        name: semantic_config(value) for name, value in config["stages"].items()
    }
    recipe_stage = "caption" if stage in {"caption_plan", "caption_export"} else stage
    quality = recipes if stage == "export" else recipes.get(recipe_stage, {"backend": "pyav"})
    if stage == "index" and (cfg.get("motion_precheck") or cfg.get("backend") == "virtual"):
        quality = semantic_config(cfg)
    if stage == "caption" and extra and extra.get("window"):
        quality = {**quality, "window": extra["window"]}
    interval = None
    if extra and "frame_start" in extra:
        interval = (int(extra["frame_start"]), int(extra["frame_end"]))
    elif current.get("index"):
        interval = (0, int(current["index"]["frame_count"]))
    clip = current.get("session", {}).get("clip")
    if clip:
        offset = int(clip["frame_start"])
        interval = ((offset + interval[0], offset + interval[1]) if interval is not None
                    else (offset, int(clip["frame_end"])))
        quality = {**quality, "virtual_clip": clip, "long_video_recipe_version": 1}
    identity = TaskIdentity(dict(current["fingerprints"]), interval, quality,
                            {"recipe_version": 2})
    argv = cfg.get("argv", [])
    execution = ExecutionSpec(
        node_id=config.get("cluster", {}).get("node_id", ""),
        python=argv[0] if argv else "", command=tuple(argv),
        local_cache=config.get("cache_dir") or "", run_dir=config.get("_run_root", ""),
        environment=dict(cfg.get("env", {})),
    )
    return identity, execution
