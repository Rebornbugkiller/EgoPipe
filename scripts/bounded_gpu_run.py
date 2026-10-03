#!/usr/bin/env python3
"""单轮 GPU 实验监督器：两小时上限、每秒采样、仅清理经身份核实的自有后代。"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict
from pathlib import Path

from overnight_benchmark import (
    ProcessTree,
    atomic_json,
    boot_id,
    cleanup_wave,
    enable_subreaper,
    gpu_sample,
    process_identity,
)

PR_SET_THP_DISABLE, PR_GET_THP_DISABLE = 41, 42


def thp_prctl(option, value=0):
    """只控制调用进程的透明大页策略；显式声明 libc 参数，不写系统配置。"""
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.prctl
    call.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    call.restype = ctypes.c_int
    result = call(option, value, 0, 0, 0)
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def read_thp_enabled():
    values = [line.split(':', 1)[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
              if line.startswith('THP_enabled:')]
    if len(values) != 1 or values[0] not in ('0', '1'):
        raise RuntimeError('/proc/self/status 无法核实 THP_enabled')
    return int(values[0])


def configure_thp(disable=False, *, control=None, status_reader=None):
    """默认完全沿用继承策略；显式禁用时，在任何自有子树启动前双重核验。"""
    if type(disable) is not bool:
        raise ValueError('disable-thp 必须为布尔值')
    result = {'policy': 'disable' if disable else 'inherit', 'before': None,
              'after': None, 'set_called': False}
    if not disable:
        return result
    if sys.platform != 'linux':
        raise RuntimeError('--disable-thp 仅支持可核验 prctl 的 Linux，拒绝启动')
    control, status_reader = control or thp_prctl, status_reader or read_thp_enabled

    def snapshot():
        value, enabled = control(PR_GET_THP_DISABLE), status_reader()
        if type(value) is not int or value not in (0, 1) or type(enabled) is not int or enabled != 1 - value:
            raise RuntimeError('PR_GET_THP_DISABLE 与 THP_enabled 不一致，拒绝启动')
        return {'pr_get_thp_disable': value, 'proc_thp_enabled': enabled}

    try:
        result['before'] = snapshot()
        if control(PR_SET_THP_DISABLE, 1) != 0:
            raise RuntimeError('PR_SET_THP_DISABLE 未成功，拒绝启动')
        result['set_called'] = True
        result['after'] = snapshot()
        if result['after'] != {'pr_get_thp_disable': 1, 'proc_thp_enabled': 0}:
            raise RuntimeError('当前进程 THP 未确认禁用，拒绝启动')
    except (OSError, AttributeError) as exc:
        raise RuntimeError('--disable-thp 不受支持或无法读回核验，拒绝启动') from exc
    return result


class RoundProcessTree(ProcessTree):
    """每个组件独立归属；caption 恢复不能把同轮 driver 当成自己的子树。"""

    def __init__(self, root, roots, *, ownership_token=None, token_reader=None, **kwargs):
        super().__init__(root, **kwargs)
        self.popen_roots = roots
        self.ownership_token = ownership_token
        self.token_reader = token_reader or self._has_token

    @staticmethod
    def _has_token(pid, token):
        try:
            return f"EGO_ROUND_COMPONENT_ID={token}".encode() in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            return False

    def refresh(self):
        if self.ownership_token is None:
            # 兼容既有工具测试；真实启动始终提供每代独立标记。
            return super().refresh()
        rows = self.table_reader()
        owned = {pid for pid, old in self.known.items()
                 if pid in rows and rows[pid].start_ticks == old.start_ticks}
        reused = {pid for pid, old in self.known.items()
                  if pid in rows and rows[pid].start_ticks != old.start_ticks}
        foreign_roots = self.popen_roots - {self.root.pid}
        owned.difference_update(foreign_roots)
        session_owned = any(rows[pid].session_id == self.root.pid for pid in owned)
        for pid, row in rows.items():
            same_session = session_owned and row.session_id == self.root.pid
            adopted = row.ppid == self.owner_pid and self.token_reader(pid, self.ownership_token)
            if (same_session or adopted) and pid > 1 and pid != self.owner_pid:
                if pid not in reused and pid not in foreign_roots:
                    owned.add(pid)
        changed = True
        while changed:
            previous = len(owned)
            owned.update(pid for pid, row in rows.items()
                         if row.ppid in owned and pid != self.owner_pid
                         and pid not in reused and pid not in foreign_roots)
            changed = len(owned) != previous
        for pid in owned:
            self.known[pid] = rows[pid]

    def reap_orphans(self):
        for pid in list(self.known):
            if pid not in self.popen_roots:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except (ChildProcessError, ProcessLookupError):
                    pass


class CaptionFatalLogMonitor:
    """逐代读取服务日志；只认未捕获的关键线程异常，每次最多读 64 KiB。"""

    read_limit = 64 * 1024
    line_limit = 8192
    traceback_limit = 64 * 1024
    _ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    _process_prefix = re.compile(r"^\([^\n)]*\bpid=\d+[^\n)]*\)\s*")
    _thread = re.compile(r"^Exception in thread (.+):$")
    _exception = re.compile(r"^(?:[\w.]+(?:Error|Exception)|SystemExit|KeyboardInterrupt)(?::|$)")

    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.identity = None
        self.partial = b""
        self.thread = None
        self.traceback = False
        self.traceback_bytes = 0
        self.last_read_bytes = 0

    def _reset_traceback(self):
        self.thread, self.traceback, self.traceback_bytes = None, False, 0

    def _line(self, raw):
        line = self._process_prefix.sub("", self._ansi.sub("", raw.decode("utf-8", errors="replace"))).strip()
        match = self._thread.match(line)
        if match:
            self._reset_traceback()
            self.thread = match.group(1)
        elif self.thread is not None:
            self.traceback_bytes += len(raw)
            if self.traceback_bytes > self.traceback_limit:
                self._reset_traceback()
            elif line == "Traceback (most recent call last):":
                self.traceback = True
            elif self.traceback and self._exception.match(line):
                # 普通请求也可能记录同一 AssertionError；必须有本代未捕获线程栈。
                cache_failure = line.startswith("AssertionError: Expected a cached item for mm_hash=")
                input_thread = re.search(r"\(process_input_sockets?\)$", self.thread) is not None
                evidence = ({"kind": "multimodal_cache_thread_failure" if cache_failure else "uncaught_input_thread",
                             "thread": self.thread[:256], "exception": line[:512],
                             "log_path": str(self.path), "scanned_to_offset": self.offset}
                            if cache_failure or input_thread else None)
                self._reset_traceback()
                return evidence
        return None

    def poll(self):
        self.last_read_bytes = 0
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if self.identity is not None and (identity != self.identity or stat.st_size < self.offset):
                    # 每代使用独立文件；截断/轮转时旧的半截栈不能串进新内容。
                    self.offset, self.partial = 0, b""
                    self._reset_traceback()
                self.identity = identity
                stream.seek(self.offset)
                chunk = stream.read(self.read_limit)
        except OSError:
            return None
        self.offset += len(chunk)
        self.last_read_bytes = len(chunk)
        lines = (self.partial + chunk).split(b"\n")
        self.partial = lines.pop()[-self.line_limit:]
        for raw in lines:
            evidence = self._line(raw[-self.line_limit:])
            if evidence is not None:
                return evidence
        return None


class CaptionRecovery:
    """单独恢复 caption 服务，健康检查不阻塞 driver；额外启动最多两次。"""

    def __init__(self, state, launch, cleanup, health, deadline, *, clock=None,
                 startup_timeout_s=480, max_restarts=2, publish=None, log_path=None):
        if (not 0 <= max_restarts <= 2 or type(startup_timeout_s) is not int
                or not 1 <= startup_timeout_s <= 7200):
            raise ValueError("caption 恢复最多重启两次，启动等待必须为 1–7200 秒的整数")
        self.state, self.launch, self.cleanup, self.health = state, launch, cleanup, health
        self.deadline, self.clock = deadline, clock or time.time
        self.startup_timeout_s, self.max_restarts = startup_timeout_s, max_restarts
        self.publish = publish or (lambda: None)
        self.log_path = log_path
        self.log_monitor = None
        self.health_interval_s = 5
        self.unhealthy_timeout_s = 30
        self.unhealthy_checks = 3
        self.current = None
        self.row = None
        self.state.update(caption_generations=[], caption_restarts=0, caption_recovery_status="not_started",
                          caption_restart_limit=max_restarts, caption_startup_timeout_s=startup_timeout_s,
                          caption_health_interval_s=self.health_interval_s,
                          caption_unhealthy_timeout_s=self.unhealthy_timeout_s,
                          caption_unhealthy_checks=self.unhealthy_checks)

    @property
    def ready(self):
        return self.state["caption_recovery_status"] == "ready"

    @property
    def terminal(self):
        return self.state["caption_recovery_status"] in {"exhausted", "cleanup_blocked", "deadline"}

    def start(self):
        if self.current is not None or self.terminal:
            raise RuntimeError("caption 服务已经启动或恢复已结束")
        return self._launch_generation()

    def _launch_generation(self):
        if self.clock() >= self.deadline:
            self.state["caption_recovery_status"] = "deadline"
            self.publish()
            return
        self.state["caption_recovery_status"] = "starting"
        self.publish()
        generation = len(self.state["caption_generations"])
        name = "caption" if generation == 0 else f"caption-restart-{generation}"
        self.current = self.launch(name)
        self.log_monitor = CaptionFatalLogMonitor(self.log_path(name)) if self.log_path is not None else None
        self.row = {"generation": generation, "name": name, "started_at": self.clock(),
                    "status": "starting", "health_checks": 0, "consecutive_health_failures": 0}
        process, tree = self.current
        self.row["identity"] = asdict(tree.root) if tree is not None else None
        self.row["pid"] = process.pid
        self.state["caption_generations"].append(self.row)
        self.state.update(caption_restarts=generation, caption_recovery_status="starting")
        self.publish()

    def _failed(self, reason):
        self.row.update(status="failed", failure_reason=reason, failed_at=self.clock(),
                        returncode=self.current[0].poll())
        # 先关请求入口，再清理旧代；不能让客户端在数秒清理期间误读上一代 ready。
        self.state["caption_recovery_status"] = "starting"
        self.publish()
        # 只有旧代确实退出，才允许新服务绑定端口或使用 GPU7。
        stopped = self.cleanup(self.row["name"], *self.current)
        self.row["cleanup"] = stopped
        self.current = None
        if not stopped["verified_stopped"]:
            self.state["caption_recovery_status"] = "cleanup_blocked"
            self.publish()
            return
        if self.clock() >= self.deadline:
            self.state["caption_recovery_status"] = "deadline"
        elif self.state["caption_restarts"] >= self.max_restarts:
            self.state["caption_recovery_status"] = "exhausted"
        else:
            self._launch_generation()
        self.publish()

    def tick(self):
        """就绪后仍巡检；暂时繁忙留足宽限，确认失败才使用原有重启预算。"""
        if self.terminal or self.current is None:
            return False
        if self.clock() >= self.deadline:
            self.state["caption_recovery_status"] = "deadline"
            self.publish()
            return True
        if self.current[0].poll() is not None:
            self._failed("process_exited")
            return True
        log_changed = False
        if self.log_monitor is not None:
            fatal = self.log_monitor.poll()
            log_changed = bool(self.log_monitor.last_read_bytes)
            self.row["log_scanned_bytes"] = self.log_monitor.offset
            if fatal is not None:
                self.row["fatal_log_evidence"] = fatal
                self._failed("fatal_service_thread")
                return True
        if self.ready and self.clock() - self.row["last_health_at"] < self.health_interval_s:
            return log_changed
        self.row["health_checks"] += 1
        self.row["last_health_at"] = self.clock()
        try:
            ready = self.health()
            self.row["last_health_status"] = "healthy" if ready else "not_ready"
        except (OSError, urllib.error.URLError) as exc:
            ready = False
            self.row["last_health_status"] = "not_ready"
            self.row["last_health_error_type"] = type(exc).__name__
        if ready:
            self.row.update(status="ready", consecutive_health_failures=0)
            self.row.pop("unhealthy_since", None)
            self.row.pop("last_health_error_type", None)
            self.row.setdefault("ready_at", self.clock())
            self.state["caption_recovery_status"] = "ready"
            self.state.setdefault("service_ready_at", self.clock())
        elif "ready_at" in self.row:
            self.row["consecutive_health_failures"] += 1
            self.row.setdefault("unhealthy_since", self.clock())
            if (self.row["consecutive_health_failures"] >= self.unhealthy_checks
                    and self.clock() - self.row["unhealthy_since"] >= self.unhealthy_timeout_s):
                self._failed("continuous_health_failure")
        elif self.clock() - self.row["started_at"] >= self.startup_timeout_s:
            self._failed("startup_health_timeout")
        self.publish()
        return True


class ResourceSampler:
    """GPU 采样独立线程只写本地 append 文件，绝不扫描进程树。"""
    def __init__(self, path, *, interval_s=1.0, sample_fn=None, clock=None):
        self.path = Path(path)
        self.interval = interval_s
        self.sample_fn = sample_fn or gpu_sample
        self.clock = clock or time
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="gpu-resource-sampler")
        self.thread.start()

    def _run(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        due = self.clock.monotonic()
        with self.path.open("a", encoding="utf-8") as stream:
            while not self.stop_event.is_set():
                began = self.clock.monotonic()
                try:
                    value = {"timestamp": self.clock.time(), **self.sample_fn()}
                except Exception as exc:
                    value = {"timestamp": self.clock.time(), "sample_error": type(exc).__name__}
                value["sample_seconds"] = self.clock.monotonic() - began
                value["scheduled_delay_seconds"] = max(0, began - due)
                stream.write(json.dumps(value) + "\n")
                stream.flush()
                due += self.interval
                if due < self.clock.monotonic():
                    due = self.clock.monotonic()
                self.stop_event.wait(max(0, due - self.clock.monotonic()))

    def close(self, timeout_s=12):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(0, timeout_s))
        return self.thread is None or not self.thread.is_alive()


def validate_cpu_budget(value):
    if type(value) is not int or value not in (64, 128):
        raise ValueError("cpu-budget 必须为 64 或 128")
    return value


def validate_cpu_placement(value):
    if type(value) is not str or value not in ('first', 'balanced-numa'):
        raise ValueError('cpu-placement 必须为 first 或 balanced-numa')
    return value


def parse_cpu_list(text, *, allow_empty=False):
    """解析只读 Linux cpulist；拒绝重叠或异常格式，不猜拓扑。"""
    text = text.strip()
    if not text and allow_empty:
        return set()
    if not re.fullmatch(r'[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*', text):
        raise ValueError('CPU topology cpulist 格式无效')
    result = set()
    for part in text.split(','):
        ends = [int(value) for value in part.split('-')]
        start, end = ends[0], ends[-1]
        if end < start or end > 1048575:
            raise ValueError('CPU topology cpulist 范围无效')
        values = set(range(start, end + 1))
        if result & values:
            raise ValueError('CPU topology cpulist 包含重复CPU')
        result.update(values)
    return result


def read_numa_nodes(available, sysfs_root):
    """每个 allowed CPU 必须明确属于一个 NUMA 节点；不要求被排除CPU可用。"""
    nodes, owner = {}, {}
    paths = list((Path(sysfs_root) / 'node').glob('node[0-9]*/cpulist'))
    if not paths:
        raise ValueError('CPU topology 缺少 NUMA 节点 cpulist')
    for path in paths:
        if not re.fullmatch(r'node[0-9]+', path.parent.name):
            raise ValueError('CPU topology NUMA 节点名无效')
        node = int(path.parent.name[4:])
        cpus = parse_cpu_list(path.read_text(), allow_empty=True)
        if node in nodes or cpus & owner.keys():
            raise ValueError('CPU topology NUMA 节点包含重复CPU')
        nodes[node] = cpus & set(available)
        owner.update({cpu: node for cpu in cpus})
    if not set(available) <= owner.keys():
        raise ValueError('CPU topology 没有覆盖全部 allowed CPU')
    return nodes, owner


def balanced_cpu_selection(available, budget, sysfs_root):
    """先每个物理核取一个 allowed 线程，再取 SMT；每层按 NUMA 轮询。"""
    nodes, owner = read_numa_nodes(available, sysfs_root)
    available = set(available)
    siblings = {}
    for cpu in sorted(available):
        path = Path(sysfs_root) / 'cpu' / f'cpu{cpu}' / 'topology/thread_siblings_list'
        group = parse_cpu_list(path.read_text())
        if cpu not in group:
            raise ValueError('CPU topology SMT 列表未包含自身')
        siblings[cpu] = frozenset(group)
    for cpu, group in siblings.items():
        for sibling in group & available:
            if siblings[sibling] != group or owner[sibling] != owner[cpu]:
                raise ValueError('CPU topology SMT 列表不对称或跨 NUMA 节点')
    groups = {}
    for node, cpus in nodes.items():
        unique = {siblings[cpu] for cpu in cpus}
        groups[node] = sorted((sorted(group & available) for group in unique), key=lambda group: group[0])
    selected = []
    max_threads = max(len(group) for groups_in_node in groups.values() for group in groups_in_node)
    for rank in range(max_threads):
        queues = {node: [group[rank] for group in groups[node] if len(group) > rank] for node in sorted(groups)}
        for offset in range(max(map(len, queues.values()))):
            for node in sorted(queues):
                if offset < len(queues[node]):
                    selected.append(queues[node][offset])
                    if len(selected) == budget:
                        return sorted(selected), nodes
    raise ValueError('CPU topology 独立核与 SMT 列表不足请求预算')


def check_command_cpu_budget(args, budget):
    """准备器预算与监督器必须一致；兼容没有预算元数据的旧命令文件。"""
    for name in ('command_json', 'service_command_json'):
        path = getattr(args, name, None)
        if path is None:
            continue
        spec = json.loads(Path(path).read_text())
        if not isinstance(spec, dict):
            raise ValueError("command JSON 必须为对象")
        if 'cpu_budget' in spec and validate_cpu_budget(spec['cpu_budget']) != budget:
            raise ValueError("命令配置 cpu_budget 与监督器 --cpu-budget 不一致，拒绝启动")


def configure_cpu_affinity(budget, placement='first', *, sysfs_root='/sys/devices/system', evidence=None):
    """只约束监督器自身；后续自有线程和子进程继承同一集合，不改系统或其他作业。"""
    validate_cpu_budget(budget)
    validate_cpu_placement(placement)
    if not hasattr(os, 'sched_getaffinity') or not hasattr(os, 'sched_setaffinity'):
        raise RuntimeError("当前平台无法核验CPU亲和性，拒绝启动GPU实验")
    available = sorted(os.sched_getaffinity(0))
    if len(available) < budget:
        raise ValueError(f"可用逻辑CPU仅 {len(available)} 个，少于请求的 {budget} 个，拒绝启动")
    nodes = None
    try:
        if placement == 'balanced-numa':
            selected, nodes = balanced_cpu_selection(available, budget, sysfs_root)
        else:
            selected = available[:budget]
            # first 保留旧行为；缺 sysfs 只影响可选记录，不影响原有选择规则。
            try:
                nodes, _ = read_numa_nodes(available, sysfs_root)
            except (OSError, ValueError):
                pass
    except (OSError, ValueError) as exc:
        raise ValueError(f'balanced-numa 无法可靠获取CPU topology，拒绝启动：{exc}') from exc
    os.sched_setaffinity(0, selected)
    actual = sorted(os.sched_getaffinity(0))
    if actual != selected:
        raise RuntimeError("实际CPU亲和性与请求集合不一致，拒绝启动")
    if evidence is not None:
        evidence.update(policy=placement, numa_core_counts=(
            {str(node): len(set(actual) & cpus) for node, cpus in sorted(nodes.items())}
            if nodes is not None else None))
    return actual


def supervise(args):
    startup_timeout_s = getattr(args, "caption_startup_timeout_s", 480)
    if type(startup_timeout_s) is not int or not 1 <= startup_timeout_s <= 7200:
        raise ValueError("caption 启动等待必须为 1–7200 秒的整数")
    drain_seconds = getattr(args, "drain_seconds", 1200)
    if type(drain_seconds) is not int or not 0 <= drain_seconds <= 7200:
        raise ValueError("drain-seconds 必须为 0–7200 秒的整数")
    cpu_budget = validate_cpu_budget(getattr(args, 'cpu_budget', 64))
    cpu_placement = validate_cpu_placement(getattr(args, 'cpu_placement', 'first'))
    disable_thp = getattr(args, 'disable_thp', False)
    if type(disable_thp) is not bool:
        raise ValueError('disable-thp 必须为布尔值')
    check_command_cpu_budget(args, cpu_budget)
    root = Path(args.run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "state.json").exists():
        raise FileExistsError("实验目录已有记录；恢复任务请用新计时目录并显式指定原 output")
    if not 1 <= args.seconds <= 7200:
        raise ValueError("每轮时间必须位于 1–7200 秒")
    cpu_evidence = {}
    cores = configure_cpu_affinity(cpu_budget, cpu_placement, evidence=cpu_evidence)
    thp = configure_thp(disable_thp)
    enable_subreaper()
    started = time.time()
    deadline = started + args.seconds
    cleanup_at = deadline - min(25, args.seconds / 4)
    processes = []
    popen_roots = set()
    logs = []
    stopping = False
    state = {"round_id": uuid.uuid4().hex, "started_at": started, "deadline": deadline,
             "cpu_budget": cpu_budget, "cpu_core_ids": cores,
             "cpu_placement": cpu_placement, "cpu_numa_core_counts": cpu_evidence['numa_core_counts'],
             "thp_policy": thp['policy'], "thp_before": thp['before'], "thp_after": thp['after'],
             "thp_set_called": thp['set_called'],
             "caption_startup_timeout_s": startup_timeout_s, "drain_seconds": drain_seconds,
             "caption_gate_deadline": max(started, deadline - 30),
             "admission_deadline": max(started, deadline - drain_seconds),
             "status": "starting", "boot_id": boot_id(), "owner": asdict(process_identity(os.getpid())),
             "processes": [], "cleanup": [], "command_file": args.command_json}

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    def launch(name, command_path):
        spec = json.loads(Path(command_path).read_text())
        argv = spec["argv"]
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError("command JSON 的 argv 必须是非空字符串数组")
        ownership_token = uuid.uuid4().hex
        environment = {**os.environ, **spec.get("env", {}), "EGO_RUN_DEADLINE": str(deadline),
                       "EGO_ADMISSION_DEADLINE": str(max(started, deadline - drain_seconds)),
                       "EGO_ROUND_COMPONENT_ID": ownership_token}
        if name == "driver" and args.service_command_json:
            environment.update(EGO_CAPTION_GATE_STATE=str(root / "state.json"),
                               EGO_CAPTION_GATE_ROUND_ID=state["round_id"],
                               EGO_CAPTION_GATE_DEADLINE=str(state["caption_gate_deadline"]))
        log = (root / f"{name}.log").open("wb")
        logs.append(log)
        process = subprocess.Popen(argv, cwd=spec.get("cwd"), env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True)
        identity = process_identity(process.pid)
        popen_roots.add(process.pid)
        tree = RoundProcessTree(identity, popen_roots, ownership_token=ownership_token) if identity else None
        processes.append((name, process, tree))
        state["processes"].append({"name": name, "identity": asdict(identity) if identity else None,
                                   "argv": argv, "ownership_token": ownership_token})
        atomic_json(root / "state.json", state)
        return process, tree

    def clean_component(name, process, tree):
        if tree is None:
            # 不能退回按监督器所有子进程扩展归属的通用树，否则恢复 caption 会碰到 driver。
            return {"verified_stopped": False, "actions": [], "remaining": [
                {"pid": process.pid, "reason": "cannot_verify_component_identity"}]}
        result = cleanup_wave(process, tree, interrupt=process.poll() is None, grace_s=2, term_grace_s=1)
        atomic_json(root / f"{name}-owned-processes.json", [asdict(x) for x in tree.known.values()])
        return result

    def caption_health():
        with urllib.request.urlopen(args.health_url, timeout=0.5) as response:
            return response.status == 200

    def refresh_processes():
        for _, _, tree in list(processes):
            if tree:
                tree.refresh()
                tree.reap_orphans()

    resource_path = Path(getattr(args, "resource_log", None) or root / "resources.jsonl").resolve()
    sampler = ResourceSampler(resource_path)
    state["resource_log"] = str(resource_path)
    try:
        atomic_json(root / "state.json", state)
        sampler.start()
        caption = None
        if args.service_command_json:
            caption = CaptionRecovery(
                state, lambda name: launch(name, args.service_command_json),
                clean_component, caption_health, cleanup_at,
                startup_timeout_s=startup_timeout_s,
                publish=lambda: atomic_json(root / "state.json", state),
                log_path=lambda name: root / f"{name}.log",
            )
            caption.start()
        if not stopping and time.time() < cleanup_at:
            # 几何和索引立即启动；caption 就绪门由调度器控制，不在此串行等健康检查。
            driver, _ = launch("driver", args.command_json)
            state.update(status="running", driver_started_at=time.time())
            atomic_json(root / "state.json", state)
            while not stopping and time.time() < cleanup_at:
                before = time.monotonic()
                refresh_processes()
                if driver.poll() is not None:
                    state.update(status="finished", returncode=driver.returncode, driver_finished_at=time.time())
                    break
                if caption is not None:
                    if not caption.terminal and caption.tick():
                        atomic_json(root / "state.json", state)
                    if caption.terminal:
                        if "caption_unavailable_at" not in state:
                            state.update(caption_unavailable_at=time.time(),
                                         caption_was_ready=any("ready_at" in row for row in state["caption_generations"]),
                                         caption_terminal_status=state["caption_recovery_status"])
                            atomic_json(root / "state.json", state)
                        # 恢复耗尽只关闭字幕门；driver 传播分支失败，几何继续到完成或原截止。
                        # 无法核实旧服务清理则仍停止整轮，不能忽略身份验证失败继续运行。
                        if state["caption_recovery_status"] != "exhausted":
                            state.update(status="caption_unavailable", stop_reason="caption_unavailable")
                            atomic_json(root / "state.json", state)
                            break
                time.sleep(max(0, 1 - (time.monotonic() - before)))
            else:
                state["status"] = "interrupted" if stopping else "deadline"
        else:
            state["status"] = "interrupted" if stopping else "deadline"
    except BaseException as exc:
        state.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # 无论 caption 重启几代，先结束 driver；每代只清理自己核实过的进程身份。
        ordered = sorted(reversed(processes), key=lambda item: item[0] != "driver")
        for name, process, tree in ordered:
            cleaned = clean_component(name, process, tree)
            state["cleanup"].append({"name": name, **cleaned})
            for generation in state.get("caption_generations", []):
                if generation["name"] == name:
                    generation.update(final_cleanup=cleaned, finished_at=time.time(),
                                      final_returncode=process.poll())
                    if generation["status"] != "failed":
                        generation.update(status="stopped", stop_reason="round_cleanup")
        state.update(finished_at=time.time(), wall_seconds=time.time() - started,
                     owned_processes_stopped=all(x["verified_stopped"] for x in state["cleanup"]))
        state["sampler_stopped"] = sampler.close()
        state["final_gpu_snapshot"] = gpu_sample()
        atomic_json(root / "state.json", state)
        for log in logs:
            log.close()
        lock.close()
    return 0 if state.get("returncode") == 0 and state["owned_processes_stopped"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--command-json", required=True)
    parser.add_argument("--service-command-json")
    parser.add_argument("--health-url", default="http://127.0.0.1:8000/health")
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--cpu-budget", type=int, choices=(64, 128), default=64,
                        help="本轮自有进程树的逻辑CPU亲和上限；启动前核验实际可用核")
    parser.add_argument("--cpu-placement", choices=('first', 'balanced-numa'), default='first',
                        help="first 沿用可用核顺序；balanced-numa 先独立物理核再SMT，按NUMA节点轮询")
    parser.add_argument("--disable-thp", action='store_true',
                        help="仅禁用本轮自有进程树的透明大页；启动前核验 prctl 和 /proc，默认保持继承策略")
    parser.add_argument("--drain-seconds", type=int, default=1200,
                        help="硬截止前停止接收新会话的秒数；短测使用 60")
    parser.add_argument("--resource-log", help="节点本地 GPU 采样 append 文件路径")
    parser.add_argument("--caption-startup-timeout-s", type=int, default=480,
                        help="每代 caption 健康就绪等待秒数（1–7200），仍受整轮硬截止限制")
    raise SystemExit(supervise(parser.parse_args()))


if __name__ == "__main__":
    main()
