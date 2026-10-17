"""统一快验的节点守护器；服务跨子测复用，父进程独立守截止与进程身份。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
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

NODE_CLEANUP_RESERVE_S = 60


def same_process(identity, *, reader=process_identity):
    if not identity:
        return False
    current = reader(int(identity["pid"]))
    return bool(current and current.start_ticks == int(identity["start_ticks"])
                and current.state not in {"Z", "X"})


def suite_alive(args, *, now=None):
    """共享心跳只作停止开关，不用它证明其他进程属于本轮。"""
    heartbeat = args.request_dir.parent.parent / "suite-heartbeat.json"
    try:
        value = json.loads(heartbeat.read_text())
        return (value.get("suite_id") == args.suite_id and value.get("status") != "finished"
                and (time.time() if now is None else now) - float(value["timestamp"]) <= 15)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def guard(args):
    """节点监督器被杀死时，独立进程仍按已记录身份关停本轮后代。"""
    spec = json.loads(args.config.read_text())
    runtime = Path(spec["runtime_root"])
    owner = json.loads((runtime / "node-owner.json").read_text())
    def cleanup_verified():
        try:
            return json.loads((runtime / "cleanup.json").read_text()).get("owned_processes_stopped") is True
        except (OSError, ValueError):
            return False
    while time.time() < args.suite_deadline_unix_s - 25:
        if cleanup_verified():
            return
        if not same_process(owner):
            break
        time.sleep(.2)
    # 最后25秒是独立保险；正常路径在提前60秒或close请求时已开始清理。
    if cleanup_verified():
        return
    rows = json.loads((runtime / "components.json").read_text()) if (runtime / "components.json").exists() else []
    roots = {row["identity"]["pid"] for row in rows}
    actions, trees = [], []
    for row in reversed(rows):
        identity = ProcessIdentity(**row["identity"])
        tree = RoundProcessTree(identity, roots, ownership_token=row["ownership_token"],
                                owner_pid=owner["pid"], owner_session=owner["session_id"])
        for saved in row.get("known", []):
            item = ProcessIdentity(**saved)
            tree.known[item.pid] = item
        # 被孤儿收养后PPID可变，继承的随机组件标记仍限定本轮归属。
        for pid, item in tree.table_reader().items():
            if tree.token_reader(pid, row["ownership_token"]):
                tree.known[pid] = item
        tree.refresh()
        trees.append(tree)
        for item in reversed(tree.alive()):
            actions.append({"pid": item.pid, "start_ticks": item.start_ticks,
                            "signal": "SIGKILL", "result": send_checked_signal(item, signal.SIGKILL)})
    remaining = [asdict(item) for tree in trees for item in tree.alive()]
    verify_deadline = min(args.suite_deadline_unix_s - 1, time.time() + 3)
    while remaining and time.time() < verify_deadline:
        time.sleep(.1)
        remaining = [asdict(item) for tree in trees for item in tree.alive()]
    if same_process(owner):
        send_checked_signal(ProcessIdentity(**owner), signal.SIGTERM)
    atomic_json(runtime / "guard-cleanup.json", {"actions": actions, "remaining": remaining,
                "owned_processes_stopped": not remaining,
                "finished_at": time.time(), "reason": "owner_exited_or_cleanup_deadline"})


def response(request, node_id, status, *, metrics=None, gates=None, error=None):
    return {"version": 1, "suite_id": request["suite_id"], "request_id": request["request_id"],
            "node_id": node_id, "op": request["op"], "phase": request.get("phase"),
            "status": status, "finished_at": time.time(), "metrics": {**(metrics or {}), **(gates or {})},
            "gates": gates or {}, "error": error}


def reply(directory, request, value):
    atomic_json(directory / (request["request_id"] + ".response.json"), value)


def topology_cpus(limit=64):
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = int((path / "physical_package_id").read_text())
            core = int((path / "core_id").read_text())
        except OSError:
            package, core = 0, cpu
        groups.setdefault(package, {}).setdefault(core, []).append(cpu)
    # 先平均取每个NUMA/package的物理核，再补SMT，避免简单截前64挤在一个socket。
    queues = []
    for cores in groups.values():
        queues.append([siblings[0] for _, siblings in sorted(cores.items())] +
                      [cpu for _, siblings in sorted(cores.items()) for cpu in siblings[1:]])
    result = []
    while len(result) < min(limit, len(allowed)):
        for queue in queues:
            if queue and len(result) < limit:
                result.append(queue.pop(0))
    return result


def worker(args):
    from compare_throughput_final_outputs import collect

    from ego_pipeline.async_executor import StreamingExecutor
    from ego_pipeline.cluster import NodeSpec
    from ego_pipeline.cluster_http import ClusterClient, read_token
    from ego_pipeline.cluster_source import ClusterSessionSource
    from ego_pipeline.config import load_config
    from ego_pipeline.contracts import digest
    from ego_pipeline.model_versions import freeze_model_versions
    from ego_pipeline.streaming import run_streaming

    spec = json.loads(args.config.read_text())
    config = load_config(spec["pipeline_config"])
    config["stages"] = freeze_model_versions(config["stages"])
    config["cluster"].update(node_id=args.node_id, tools_dir=str(Path(__file__).resolve().parent))
    executor = None
    completed = set()
    try:
        while time.time() < args.suite_deadline_unix_s:
            for path in sorted((args.request_dir / "work").glob("*.request.json")):
                if path.name in completed:
                    continue
                request = json.loads(path.read_text())
                if request["suite_id"] != args.suite_id:
                    raise ValueError("请求属于其他批次")
                completed.add(path.name)
                phase_root = Path(request["phase_root"])
                phase_root.mkdir(parents=True, exist_ok=True)
                try:
                    deadline = min(request["deadline_unix_s"], args.suite_deadline_unix_s)
                    if time.time() >= deadline:
                        raise TimeoutError("子测已截止")
                    op = request["op"]
                    if op == "preload":
                        if executor is not None:
                            raise ValueError("本批次禁止重复预热启动")
                        executor = StreamingExecutor(str(Path(spec["runtime_root"]) / "prewarm"), config)
                        refs = executor.preload()
                        remaining = max(0, deadline-time.time())
                        if executor.ray:
                            ready, pending = executor.ray.wait(refs, num_returns=len(refs), timeout=remaining)
                            if pending:
                                raise TimeoutError("模型预加载超过关卡预算")
                            metrics = executor.ray.get(ready)
                        else:
                            metrics = [ref.result(timeout=max(.01, deadline-time.time())) for ref in refs]
                        value = response(request, args.node_id, "succeeded", metrics={"workers": metrics},
                                         gates={"model_ready": all(item["model_ready"] for item in metrics)})
                    elif op == "micro":
                        if executor is None:
                            raise ValueError("未完成预热")
                        slot = next(s for s in executor.slots if s.kind == "geometry")
                        requests = request["payload"]["requests"]
                        if executor.ray:
                            ref = slot.worker.micro.remote(requests, str(phase_root / args.node_id), deadline)
                            metrics = executor.ray.get(ref, timeout=max(.01, deadline-time.time()))
                        else:
                            metrics = slot.worker.micro(requests, str(phase_root / args.node_id), deadline)
                        value = response(request, args.node_id, "succeeded", metrics=metrics,
                                         gates={"arrays_equal": metrics.get("arrays_equal", False)})
                    elif op == "run":
                        if executor is None:
                            raise ValueError("未完成预热")
                        payload = request["payload"]
                        output = Path(payload["output_root"])
                        executor.rebind(str(output))
                        run_config = dict(config)
                        run_config["task_store_root"] = str(output)
                        run_config["streaming"] = {**config["streaming"], "deadline_epoch": deadline,
                            "admission_deadline_epoch": deadline - request.get("drain_seconds", 60)}
                        client = ClusterClient(payload["endpoint"], read_token(payload["token_file"]), timeout_s=2)
                        node = NodeSpec(args.node_id, asset_version=spec["asset_version"], active_limit=7, prefetch_limit=2)
                        source = ClusterSessionSource(client, node, deadline_epoch=deadline)
                        result = run_streaming([], run_config, phase_root / args.node_id, lambda _: None,
                                               session_source=source, executor=executor, close_executor=False)
                        successes = {sid: r for sid,r in result["sessions"].items() if r["status"] == "succeeded"}
                        _, audit = collect([output])
                        counts = audit["counts"]
                        integrity = (not audit["rejected"] and counts.get("committed_exports", 0) ==
                                     counts.get("reconstruction_exact_exports", 0) == counts.get("index_timeline_exact_exports", 0))
                        metrics = {"successful_session_ids": sorted(successes), "successful_set_digest": digest(sorted(successes)),
                            "complete_video_seconds": sum(r["video_hours"]*3600 for r in successes.values()),
                            "wall_seconds": result["wall_hours"]*3600, "cached_tasks": result["cached_tasks"], "result_cache_hits": result["cached_tasks"],
                            "task_count": result["task_count"], "claimed_sessions": source.claimed,
                            "failed": result["failed"], "incomplete": result["incomplete"], "audit": audit}
                        value = response(request, args.node_id, "succeeded", metrics=metrics,
                            gates={"complete": client.status()["done"] and not result["failed"] and not result["incomplete"],
                                   "export_integrity": integrity})
                    else:
                        raise ValueError("不支持的worker请求")
                except Exception as exc:
                    value = response(request, args.node_id, "failed", error=type(exc).__name__ + ": " + str(exc))
                reply(args.request_dir / "work", request, value)
            time.sleep(.05)
    finally:
        if executor is not None:
            executor.close()


def supervise(args):
    from feed_heartbeat import HeartbeatMonitor

    from ego_pipeline.streaming import run_lock
    spec = json.loads(args.config.read_text())
    heartbeat = HeartbeatMonitor(args.request_dir.parent.parent, args.suite_id, lambda: suite_alive(args))
    args.request_dir.mkdir(parents=True, exist_ok=True)
    work = args.request_dir / "work"
    work.mkdir(exist_ok=True)
    runtime = Path(spec["runtime_root"])
    runtime.mkdir(parents=True, exist_ok=True)
    state = {"round_id": args.suite_id, "status": "starting"}
    gate_path = runtime / "round-state.json"
    atomic_json(gate_path, state)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, topology_cpus())
    enable_subreaper()
    processes, roots, logs, components = [], set(), [], []
    guardian = None
    owner = None
    samplers, sampler_outputs, pending, seen = {}, {}, {}, set()
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    def launch(name, command):
        token = uuid.uuid4().hex
        log = (runtime / (name + ".log")).open("wb")
        logs.append(log)
        process = subprocess.Popen(command["argv"], cwd=command.get("cwd"),
            env={**os.environ, **command.get("env", {}), "EGO_ROUND_COMPONENT_ID": token},
            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        identity = process_identity(process.pid)
        if identity is None:
            raise RuntimeError("新进程身份读取失败")
        roots.add(process.pid)
        tree = RoundProcessTree(identity, roots, ownership_token=token)
        processes.append((name, process, tree))
        components.append({"name": name, "identity": asdict(identity), "ownership_token": token,
                           "argv": command["argv"], "known": [asdict(identity)]})
        atomic_json(runtime / "components.json", components)
        return process
    def stop_sampler(phase):
        sampler = samplers.pop(phase, None)
        if sampler is None:
            return True
        stopped = sampler.close(timeout_s=min(6, max(0, args.suite_deadline_unix_s-time.time())))
        destination = sampler_outputs[phase]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if sampler.path.is_file():
            shutil.copyfile(sampler.path, destination)
        return stopped
    with run_lock(runtime):
        if (runtime / "node-started.json").exists():
            raise FileExistsError("本批节点已经启动过，禁止重复GPU轮次")
        atomic_json(runtime / "node-started.json", {"suite_id": args.suite_id, "started_at": time.time(),
                                                    "deadline": args.suite_deadline_unix_s})
        try:
            if time.time() >= args.suite_deadline_unix_s - NODE_CLEANUP_RESERVE_S:
                raise TimeoutError("节点启动时已进入固定清理保留时间")
            owner = process_identity(os.getpid())
            if owner is None:
                raise RuntimeError("不能核实节点监督器身份")
            atomic_json(runtime / "node-owner.json", asdict(owner))
            # 总窗口从模型启动前采到清理后；每关另有共同窗口，启动空闲也留证据。
            whole_sampler = ResourceSampler(runtime / "samples" / "suite.jsonl")
            whole_sampler.start()
            samplers["suite"] = whole_sampler
            sampler_outputs["suite"] = args.request_dir.parent.parent / f"resources-{args.node_id}.jsonl"
            guard_log = (runtime / "guard.log").open("wb")
            logs.append(guard_log)
            guardian = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--guard", "--config", str(args.config),
                "--request-dir", str(args.request_dir), "--suite-id", args.suite_id, "--node-id", args.node_id,
                "--suite-deadline-unix-s", str(args.suite_deadline_unix_s)], stdin=subprocess.DEVNULL,
                stdout=guard_log, stderr=guard_log, start_new_session=True)
            worker_command = {"argv": [sys.executable, str(Path(__file__).resolve()), "--worker", "--config", str(args.config),
                "--request-dir", str(args.request_dir), "--suite-id", args.suite_id, "--node-id", args.node_id,
                "--suite-deadline-unix-s", str(args.suite_deadline_unix_s)],
                "env": spec.get("worker_env", {})}
            geometry_process = launch("geometry", worker_command)
            next_tree = 0
            while not stopping and time.time() < args.suite_deadline_unix_s - NODE_CLEANUP_RESERVE_S:
                now = time.time()
                if not heartbeat.alive():
                    stopping = True
                    state["stop_reason"] = "suite_heartbeat_lost"
                    state["suite_heartbeat"] = dict(heartbeat.evidence)
                    break
                if geometry_process.poll() is not None:
                    stopping = True
                    state["stop_reason"] = "geometry_process_exited"
                    break
                if now >= next_tree - 1:
                    state["suite_heartbeat"] = dict(heartbeat.evidence)
                    state["status"] = "running"
                    atomic_json(gate_path, state)
                if stopping:
                    break
                if now >= next_tree:
                    for _, _, tree in processes:
                        tree.refresh()
                    atomic_json(runtime / "owned-processes.json", [asdict(i) for _,_,tree in processes for i in tree.known.values()])
                    for item, (_, _, tree) in zip(components, processes):
                        item["known"] = [asdict(i) for i in tree.known.values()]
                    atomic_json(runtime / "components.json", components)
                    next_tree = now + 2
                for path in sorted(args.request_dir.glob("*.request.json")):
                    if path.name in seen:
                        continue
                    request = json.loads(path.read_text())
                    if request.get("suite_id") != args.suite_id:
                        continue
                    seen.add(path.name)
                    op = request["op"]
                    if op == "sample_start":
                        phase = request["phase"]
                        if phase not in samplers:
                            destination = Path(request.get("payload", {}).get("resources_path") or (Path(request["phase_root"]) / f"resources-{args.node_id}.jsonl"))
                            sampler = ResourceSampler(runtime / "samples" / f"{phase}.jsonl")
                            sampler.start()
                            samplers[phase] = sampler
                            sampler_outputs[phase] = destination
                        reply(args.request_dir, request, response(request,args.node_id,"succeeded"))
                    elif op == "sample_stop":
                        stopped = stop_sampler(request["phase"])
                        reply(args.request_dir,request,response(request,args.node_id,"succeeded" if stopped else "failed"))
                    elif op == "close":
                        pending[request["request_id"]] = request
                        stopping = True
                    else:
                        pending[request["request_id"]] = request
                        atomic_json(work / path.name, request)
                for request_id, request in list(pending.items()):
                    result_path = work / (request_id + ".response.json")
                    if result_path.exists():
                        value = json.loads(result_path.read_text())
                        reply(args.request_dir, request, value)
                        del pending[request_id]
                        if value["status"] != "succeeded":
                            stopping = True
                    elif request["op"] != "close" and now >= request["deadline_unix_s"]:
                        reply(args.request_dir, request, response(request,args.node_id,"failed",error="phase_deadline"))
                        del pending[request_id]
                        stopping = True
                time.sleep(.05)
        finally:
            state["status"] = "finished"
            atomic_json(gate_path,state)
            cleanup = []
            for name, process, tree in reversed(processes):
                result = cleanup_wave(process,tree,interrupt=True,grace_s=1,term_grace_s=1)
                cleanup.append({"component":name,**result})
            samplers_stopped = all([stop_sampler(phase) for phase in list(samplers)])
            stopped = all(item["verified_stopped"] for item in cleanup) and samplers_stopped
            atomic_json(runtime / "cleanup.json", {"owned_processes_stopped":stopped,"components":cleanup,"finished_at":time.time()})
            atomic_json(args.request_dir / "node-stopped.json", {"suite_id": args.suite_id,
                "node_id": args.node_id, "owned_processes_stopped": stopped,
                "owner": asdict(owner) if owner is not None else None, "finished_at": time.time()})
            if guardian is not None:
                try:
                    guardian.wait(timeout=min(1, max(.01, args.suite_deadline_unix_s-time.time())))
                except subprocess.TimeoutExpired:
                    pass
            for request in pending.values():
                if request["op"] == "close":
                    reply(args.request_dir, request,response(request,args.node_id,"succeeded" if stopped else "failed",
                                                           gates={"owned_processes_stopped":stopped}))
                else:
                    reply(args.request_dir, request, response(request, args.node_id, "failed",
                          error=state.get("stop_reason", "node_stopped_before_response")))
            for log in logs:
                log.close()
            # 某个子测已主动截止时，继续响应总监督器的close，避免把已清理误报为失联。
            while time.time() < args.suite_deadline_unix_s - 1:
                answered = False
                for path in args.request_dir.glob("*.request.json"):
                    request = json.loads(path.read_text())
                    if request.get("suite_id") == args.suite_id and request.get("op") == "close":
                        reply(args.request_dir,request,response(request,args.node_id,"succeeded" if stopped else "failed",
                                                               gates={"owned_processes_stopped":stopped}))
                        answered = True
                if answered:
                    break
                time.sleep(.1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--request-dir",required=True,type=Path)
    p.add_argument("--suite-id",required=True)
    p.add_argument("--node-id",required=True)
    p.add_argument("--suite-deadline-unix-s",required=True,type=float)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--guard",action="store_true")
    args=p.parse_args()
    (guard if args.guard else worker if args.worker else supervise)(args)


if __name__ == "__main__":
    main()
