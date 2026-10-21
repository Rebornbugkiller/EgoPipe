"""单机与多机共用的动态领活入口，不启动新模型服务监督器。"""
import argparse
import os
from pathlib import Path

from ego_pipeline.cluster import NodeSpec
from ego_pipeline.cluster_http import ClusterClient, read_token
from ego_pipeline.cluster_source import ClusterSessionSource
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.streaming import run_streaming


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--sessions", help="本节点负责准备的原视频清单；长视频模式必填")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["scheduler"] != "streaming" or config["task_key_version"] != 2:
        raise ValueError("动态多机必须使用streaming及v2任务身份")
    config["cluster"]["node_id"] = args.node_id
    for env, key in [("EGO_ADMISSION_DEADLINE", "admission_deadline_epoch"), ("EGO_RUN_DEADLINE", "deadline_epoch")]:
        if os.environ.get(env):
            config["streaming"][key] = float(os.environ[env])
    sessions = read_sessions(args.sessions) if args.sessions else []
    if config["long_video"]["enabled"] and not args.sessions:
        raise ValueError("长视频模式必须指定 --sessions，消费者可以使用空清单")
    long_video = config["long_video"]["enabled"]
    spec = NodeSpec(node_id=args.node_id,
                    active_limit=config["streaming"]["active_sessions"] if long_video else min(7, config["streaming"]["active_sessions"]),
                    cpu_budget=config["streaming"]["cpu_budget"] if long_video else 64,
                    workload="long_video" if long_video else "session", prefetch_limit=2,
                    asset_version=config["cluster"].get("asset_version", ""))
    # 使用控制客户端的 10 秒默认值；源发布/镜像 I/O 的短暂抖动实测超过 2 秒。
    # 超时仍停止本地调度，不自动重试可能已经生效的领活操作。
    client = ClusterClient(args.endpoint, read_token(args.token_file))
    source = ClusterSessionSource(client, spec)
    result = run_streaming(sessions, config, args.output, print, session_source=source)
    print({key: result.get(key) for key in ("succeeded", "failed", "incomplete", "wall_hours")})


if __name__ == "__main__":
    main()
