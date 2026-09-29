#!/usr/bin/env python3
"""单节点十分钟 WiLoR 快验：本地截止、独立保险进程、按身份清理。"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from bounded_gpu_run import ResourceSampler, RoundProcessTree
from overnight_benchmark import (
    ProcessIdentity,
    atomic_json,
    cleanup_wave,
    enable_subreaper,
    process_identity,
    send_checked_signal,
)

CLEANUP_RESERVE_S = 60
GUARD_RESERVE_S = 25


@contextmanager
def exclusive_run(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".node-local.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "state.json").exists():
            raise FileExistsError("本目录已运行过；禁止重复启动")
        yield


def validate_deadline(started_at, deadline, *, now=None):
    now = time.time() if now is None else now
    if (not all(math.isfinite(x) for x in (started_at, deadline, now))
            or not CLEANUP_RESERVE_S < deadline - started_at <= 600):
        raise ValueError("共同窗口必须大于60秒且不超过600秒")
    if started_at > now + 1:
        raise ValueError("共同起点不能设在未来")
    if now >= deadline - CLEANUP_RESERVE_S:
        raise TimeoutError("已进入固定清理时间，不能启动模型")


def same_process(value, *, reader=None):
    reader = reader or process_identity
    if not value:
        return False
    current = reader(int(value["pid"]))
    return bool(current and current.start_ticks == int(value["start_ticks"])
                and current.state not in {"Z", "X"})


def gpu0_snapshot(*, runner=None):
    """只查询物理 GPU0；不能把其他卡空闲当成 GPU0 空闲。"""
    runner = runner or subprocess.run
    common = {"capture_output": True, "text": True, "timeout": 5, "check": True}
    info = runner(["nvidia-smi", "--id=0", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                   "--format=csv,noheader,nounits"], **common)
    rows = list(csv.reader(info.stdout.splitlines()))
    if len(rows) != 1 or len(rows[0]) != 4 or int(rows[0][0]) != 0:
        raise ValueError("无法核实物理 GPU0")
    index, gpu_uuid, memory, utilization = [x.strip() for x in rows[0]]
    apps = runner(["nvidia-smi", "--id=0", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                   "--format=csv,noheader,nounits"], **common)
    processes = []
    for row in csv.reader(apps.stdout.splitlines()):
        if not row:
            continue
        if len(row) != 3 or row[1].strip() != gpu_uuid:
            raise ValueError("GPU0 计算进程查询返回了无法验证的设备")
        processes.append({"pid": int(row[0]), "gpu_uuid": row[1].strip(),
                          "used_gpu_memory_mib": row[2].strip()})
    return {"timestamp": time.time(), "index": int(index), "uuid": gpu_uuid,
            "memory_used_mib": float(memory), "utilization_percent": float(utilization),
            "compute_apps": processes,
            "released": not processes and float(memory) == 0}


def ensure_gpu0_idle(snapshot):
    if (snapshot["compute_apps"] or snapshot["memory_used_mib"] != 0
            or snapshot["utilization_percent"] != 0):
        raise RuntimeError("物理 GPU0 当前有占用；本轮不抢占、不启动模型")


def components_tree(row, owner, roots):
    """找回 setsid 和被重新收养的进程；旧 PID 被复用时不认新身份。"""
    identity = ProcessIdentity(**row["identity"]) if row.get("identity") else None
    probe = identity or ProcessIdentity(owner["pid"], owner["start_ticks"], 1, owner["session_id"], "S")
    tree = RoundProcessTree(probe, roots, ownership_token=row["ownership_token"],
                            owner_pid=owner["pid"], owner_session=owner["session_id"])
    if identity is None:
        tree.known.clear()
    for saved in row.get("known", []):
        item = ProcessIdentity(**saved)
        tree.known[item.pid] = item
    # Popen 后写身份前 owner 死亡也能找回；标记在启动前已写到本地。
    for pid, item in tree.table_reader().items():
        old = tree.known.get(pid)
        if (pid != owner["pid"] and tree.token_reader(pid, row["ownership_token"])
                and (old is None or old.start_ticks == item.start_ticks)):
            tree.known[pid] = item
    tree.refresh()
    return tree


def guardian_cleanup(root, owner):
    path = Path(root) / "components.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    roots = {r["identity"]["pid"] for r in rows if r.get("identity")}
    trees, actions = [], []
    for row in rows:
        tree = components_tree(row, owner, roots)
        trees.append(tree)
        for item in reversed(tree.alive()):
            actions.append({"pid": item.pid, "start_ticks": item.start_ticks,
                            "signal": "SIGKILL", "result": send_checked_signal(item, signal.SIGKILL)})
    return trees, actions


def guard(args):
    root = Path(args.run_root)
    owner = json.loads((root / "owner.json").read_text())
    guard_at = time.monotonic() + max(0, args.deadline_unix_s - GUARD_RESERVE_S - time.time())
    while time.monotonic() < guard_at:
        try:
            if json.loads((root / "cleanup.json").read_text()).get("owned_processes_stopped") is True:
                return 0
        except (OSError, ValueError):
            pass
        if not same_process(owner) or (root / "cleanup-request.json").exists():
            break
        time.sleep(.2)
    trees, actions = guardian_cleanup(root, owner)
    remaining = [asdict(item) for tree in trees for item in tree.alive()]
    until = time.monotonic() + 3
    # 再扫描组件标记，覆盖第一次扫描至杀死父进程间刚派生的 setsid 子进程。
    empty_scans = 0
    while time.monotonic() < until and empty_scans < 2:
        time.sleep(.1)
        trees, more_actions = guardian_cleanup(root, owner)
        actions.extend(more_actions)
        remaining = [asdict(item) for tree in trees for item in tree.alive()]
        empty_scans = 0 if remaining else empty_scans + 1
    # owner 若还活着但未及时清理，只给它 TERM；不按进程名清理。
    if same_process(owner):
        actions.append({"pid": owner["pid"], "signal": "SIGTERM",
                        "result": send_checked_signal(ProcessIdentity(**owner), signal.SIGTERM)})
    atomic_json(root / "guard-cleanup.json", {"owned_processes_stopped": not remaining,
                "actions": actions, "remaining": remaining, "finished_at": time.time(),
                "reason": "owner_exited_or_local_deadline"})
    return 0 if not remaining else 1


def observation_end(path, *, started_at, cleanup_at, deadline):
    if path is None or not Path(path).exists():
        return None
    value = json.loads(Path(path).read_text())
    end = float(value["end_epoch"])
    if (value.get("started_at") != started_at or not math.isfinite(end)
            or not cleanup_at <= end <= deadline - CLEANUP_RESERVE_S):
        raise ValueError("观测结束标记起点或时间范围不匹配")
    return end


def requested_stop(root, started_at):
    """另一节点失败时由控制端主动写本地停止通知，不以缺文件判失联。"""
    try:
        value = json.loads((Path(root) / "stop-request.json").read_text())
        return value if value.get("started_at") == started_at else None
    except (OSError, ValueError, TypeError):
        return None


def worker_command(args):
    return [sys.executable, str(Path(__file__).with_name("benchmark_node_local.py")),
            "--config", str(args.config), "--request", str(args.request),
            "--run-root", str(args.run_root), "--repeat", str(args.repeat),
            "--started-at", str(args.started_at), "--deadline-unix-s", str(args.deadline_unix_s)]


def supervise(args):
    validate_deadline(args.started_at, args.deadline_unix_s)
    if args.repeat != 3:
        raise ValueError("本轮只允许首次请求后重复3次")
    config = json.loads(Path(args.config).read_text())
    if any(str(value) != "0" for value in (os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                                          config.get("env", {}).get("CUDA_VISIBLE_DEVICES", "0"))):
        raise ValueError("本轮仅允许 CUDA_VISIBLE_DEVICES=0")
    root = Path(args.run_root).resolve()
    with exclusive_run(root):
        owner = process_identity(os.getpid())
        if owner is None:
            raise RuntimeError("不能验证监督器进程身份")
        owner_dict = asdict(owner)
        atomic_json(root / "owner.json", owner_dict)
        enable_subreaper()
        cpu_affinity = None
        if hasattr(os, "sched_getaffinity"):
            os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:64])
            cpu_affinity = sorted(os.sched_getaffinity(0))
            if not 1 <= len(cpu_affinity) <= 64:
                raise RuntimeError("实际 CPU affinity 必须为1至64个逻辑核")
        state = {"version": 1, "node_id": args.node_id, "started_at": args.started_at,
                 "owner_started_at": time.time(), "deadline_unix_s": args.deadline_unix_s,
                 "owner": owner_dict, "status": "starting", "gpu_ids": [0],
                 "resource_gpu_ids": list(range(8)), "result_cache_hits": 0,
                 "cpu_affinity": cpu_affinity,
                 "cpu_affinity_count": len(cpu_affinity) if cpu_affinity is not None else None}
        atomic_json(root / "state.json", state)
        atomic_json(root / "components.json", [])
        cleanup_due = time.monotonic() + max(0, args.deadline_unix_s - CLEANUP_RESERVE_S - time.time())
        hard_due = time.monotonic() + max(0, args.deadline_unix_s - time.time())
        sampler, guardian, worker, tree, component, handles = None, None, None, None, None, []
        stopping = False
        old_signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        for number in old_signals:
            signal.signal(number, stop)
        try:
            state["initial_gpu0"] = gpu0_snapshot()
            ensure_gpu0_idle(state["initial_gpu0"])
            if time.monotonic() >= cleanup_due or requested_stop(root, args.started_at):
                raise TimeoutError("本地截止或已收到同轮主动停止通知，不启动模型")
            sampler = ResourceSampler(root / "resources.jsonl")
            sampler.start()
            log = (root / "guardian.log").open("wb")
            handles.append(log)
            guardian = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                "--guard", "--run-root", str(root), "--deadline-unix-s", str(args.deadline_unix_s)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            identity = process_identity(guardian.pid)
            state["guardian"] = asdict(identity) if identity else None
            token = uuid.uuid4().hex
            component = {"name": "benchmark", "ownership_token": token, "identity": None, "known": []}
            atomic_json(root / "components.json", [component])
            log = (root / "worker.log").open("wb")
            handles.append(log)
            worker = subprocess.Popen(worker_command(args), stdin=subprocess.DEVNULL, stdout=log,
                stderr=log, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "EGO_ROUND_COMPONENT_ID": token})
            identity = process_identity(worker.pid)
            if identity is None:
                raise RuntimeError("不能验证新 worker 身份")
            component.update(identity=asdict(identity), known=[asdict(identity)])
            atomic_json(root / "components.json", [component])
            tree = RoundProcessTree(identity, {worker.pid}, ownership_token=token)
            state.update(status="running", worker=asdict(identity), worker_started_at=time.time())
            atomic_json(root / "state.json", state)
            while not stopping and time.monotonic() < cleanup_due:
                external_stop = requested_stop(root, args.started_at)
                if external_stop:
                    state.update(stop_reason="peer_stop_requested", stop_request=external_stop)
                    stopping = True
                    break
                tree.refresh()
                tree.reap_orphans()
                component["known"] = [asdict(i) for i in tree.known.values()]
                atomic_json(root / "components.json", [component])
                if worker.poll() is not None:
                    state.update(worker_returncode=worker.returncode, worker_finished_at=time.time())
                    break
                time.sleep(.2)
            else:
                state["stop_reason"] = "signal" if stopping else "local_cleanup_deadline"
        except BaseException as exc:
            state.update(error=f"{type(exc).__name__}: {exc}", stop_reason="supervisor_error")
        finally:
            state["status"] = "cleaning"
            atomic_json(root / "state.json", state)
            if worker is not None:
                if tree is None and component is not None:
                    tree = components_tree(component, owner_dict, {worker.pid})
                cleaned = cleanup_wave(worker, tree, interrupt=True, grace_s=1, term_grace_s=1)
                state.setdefault("worker_returncode", worker.poll())
                state.setdefault("worker_finished_at", time.time())
            else:
                cleaned = {"verified_stopped": True, "actions": [], "remaining": []}
            cleanup = {"owner": owner_dict, "node_id": args.node_id, **cleaned,
                       "owned_processes_stopped": cleaned["verified_stopped"], "finished_at": time.time()}
            try:
                cleanup["gpu0"] = gpu0_snapshot()
            except Exception as exc:
                cleanup["gpu0_error"] = f"{type(exc).__name__}: {exc}"
            atomic_json(root / "cleanup.json", cleanup)
            state.update(cleanup_finished_at=cleanup["finished_at"],
                         owned_processes_stopped=cleanup["owned_processes_stopped"],
                         status="awaiting_observation_end")
            atomic_json(root / "state.json", state)
            if guardian is not None:
                if not cleaned["verified_stopped"]:
                    atomic_json(root / "cleanup-request.json", {"requested_at": time.time()})
                try:
                    guardian.wait(timeout=min(2, max(.01, hard_due - time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
            # GPU 已释放，仍采到两节点共同收尾。标记是主动结束通知，不是活性心跳。
            if sampler is not None and not stopping:
                while time.monotonic() < cleanup_due:
                    if requested_stop(root, args.started_at):
                        state["stop_reason"] = "peer_stop_requested"
                        break
                    try:
                        end = observation_end(getattr(args, "observation_end_file", None),
                            started_at=args.started_at, cleanup_at=cleanup["finished_at"],
                            deadline=args.deadline_unix_s)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        state["observation_end_error"] = f"{type(exc).__name__}: {exc}"
                        break
                    if end is not None:
                        state["observation_end_epoch"] = end
                        remaining = min(end - time.time(), hard_due - time.monotonic() - 1)
                        if remaining <= 0:
                            break
                        time.sleep(min(.1, remaining))
                    else:
                        time.sleep(.1)
                    if stopping:
                        break
            state["sampler_stopped"] = sampler.close(timeout_s=6) if sampler is not None else True
            try:
                state["final_gpu_snapshot"] = gpu0_snapshot()
            except Exception as exc:
                state["final_gpu_snapshot"] = {"error": str(exc)}
            state.update(finished_at=time.time(), hard_deadline_met=time.monotonic() <= hard_due)
            state["guardian_stopped"] = guardian is None or guardian.poll() is not None
            state["status"] = ("complete" if state.get("worker_returncode") == 0
                and cleaned["verified_stopped"] and state["final_gpu_snapshot"].get("released")
                and state["sampler_stopped"] and state["hard_deadline_met"] and state["guardian_stopped"]
                and not state.get("stop_reason") and not state.get("error")
                and not state.get("observation_end_error") else "failed")
            atomic_json(root / "state.json", state)
            for handle in handles:
                handle.close()
            for number, handler in old_signals.items():
                signal.signal(number, handler)
        return 0 if state["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--node-id")
    parser.add_argument("--started-at", type=float)
    parser.add_argument("--deadline-unix-s", type=float, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--observation-end-file", type=Path)
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args()
    if not args.guard and (args.config is None or args.request is None or args.node_id is None
                           or args.started_at is None):
        parser.error("监督模式需要 --config --request --node-id --started-at")
    raise SystemExit(guard(args) if args.guard else supervise(args))


if __name__ == "__main__":
    main()
