"""单机与多机共用的动态领活入口，不启动新模型服务监督器。"""
import argparse
import os
from pathlib import Path

from ego_pipeline.cluster import NodeSpec
from ego_pipeline.cluster_http import ClusterClient, read_token
from ego_pipeline.cluster_source import ClusterSessionSource
from ego_pipeline.config import load_config
from ego_pipeline.streaming import run_streaming


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--node-id", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config["scheduler"] != "streaming" or config["task_key_version"] != 2:
        raise ValueError("动态多机必须使用streaming及v2任务身份")
    if config["stages"]["caption"].get("mode") == "embodied_v2":
        raise ValueError("embodied_v2 暂不支持跨机租约来源，请使用本机 local/Ray 会话清单")
    config["cluster"]["node_id"] = args.node_id
    for env, key in [("EGO_ADMISSION_DEADLINE", "admission_deadline_epoch"), ("EGO_RUN_DEADLINE", "deadline_epoch")]:
        if os.environ.get(env):
            config["streaming"][key] = float(os.environ[env])
    spec = NodeSpec(node_id=args.node_id, active_limit=7, prefetch_limit=2,
                    asset_version=config["cluster"].get("asset_version", ""))
    client = ClusterClient(args.endpoint, read_token(args.token_file), timeout_s=2)
    source = ClusterSessionSource(client, spec)
    result = run_streaming([], config, args.output, print, session_source=source)
    print({key: result.get(key) for key in ("succeeded", "failed", "incomplete", "wall_hours")})


if __name__ == "__main__":
    main()
