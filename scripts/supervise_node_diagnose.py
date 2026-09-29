#!/usr/bin/env python3
"""复用节点监督器的独占锁、采样、保险进程和身份清理，仅替换诊断 worker。"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import supervise_node_local as base


def worker_command(args):
    return [sys.executable, str(Path(__file__).with_name("diagnose_node_local.py")),
            "--config", str(args.config), "--request", str(args.request), "--run-root", str(args.run_root),
            "--frames", str(args.frames), "--repeat", str(args.diagnose_repeat),
            "--started-at", str(args.started_at), "--deadline-unix-s", str(args.deadline_unix_s)]


def apply_cpu_affinity(value):
    """只限制本次监督器及其子进程，不改变系统或其他任务的 CPU 分配。"""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cpu-affinity 必须是非空的逗号分隔 CPU 编号")
    pieces = [item.strip() for item in value.split(",")]
    if any(not item.isdecimal() for item in pieces):
        raise ValueError("cpu-affinity 仅接受逗号分隔的非负 CPU 编号")
    requested = [int(item) for item in pieces]
    if len(requested) > 64 or len(set(requested)) != len(requested):
        raise ValueError("cpu-affinity 不能重复，且最多 64 个逻辑核")
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("当前系统不支持显式 CPU affinity")
    allowed = set(os.sched_getaffinity(0))
    if not set(requested) <= allowed:
        raise ValueError("cpu-affinity 包含当前进程未获允许的 CPU")
    os.sched_setaffinity(0, requested)
    if set(os.sched_getaffinity(0)) != set(requested):
        raise RuntimeError("实际 CPU affinity 与请求不一致，拒绝启动模型")
    return sorted(requested)


def supervise(args):
    if type(args.frames) is not int or args.frames not in {60, 600}:
        raise ValueError("frames 必须为 60 或 600")
    if type(args.repeat) is not int or not 0 <= args.repeat <= 3:
        raise ValueError("repeat 必须为 0 至 3")
    requested_affinity = apply_cpu_affinity(getattr(args, "cpu_affinity", None))
    isolated = copy.copy(args)
    isolated.diagnose_repeat = args.repeat
    # 原外层只校验 repeat，不控制请求数。保留原实现与其已有测试；实际值交给诊断 worker。
    isolated.repeat = 3
    previous = base.worker_command
    previous_atomic = base.atomic_json

    def annotated_state(path, value):
        if Path(path).name == "state.json":
            actual = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
            value = {**value, "requested_affinity": requested_affinity, "actual_affinity": actual}
        return previous_atomic(path, value)

    base.worker_command = worker_command
    base.atomic_json = annotated_state
    try:
        return base.supervise(isolated)
    finally:
        base.worker_command = previous
        base.atomic_json = previous_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--frames", type=int, choices=(60, 600), required=True)
    parser.add_argument("--repeat", type=int, choices=range(4), default=0)
    parser.add_argument("--started-at", type=float, required=True)
    parser.add_argument("--deadline-unix-s", type=float, required=True)
    parser.add_argument("--observation-end-file", type=Path)
    parser.add_argument("--cpu-affinity", help="本次进程允许的 CPU 编号，逗号分隔；最多64个，不支持范围缩写")
    return supervise(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
