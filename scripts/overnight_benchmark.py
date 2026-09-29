#!/usr/bin/env python3
"""Linux 上的有截止时间压测监督器；只清理本进程启动的波次及其后代。"""
from __future__ import annotations

import argparse
import csv
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def utc_timestamp(text: str) -> float:
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("截止时间须为带 UTC 时区的 ISO 时间，如 2026-09-26T00:00:00Z") from exc
    if value.tzinfo is None or value.utcoffset().total_seconds() != 0:
        raise argparse.ArgumentTypeError("--deadline-utc 必须显式带 Z 或 +00:00")
    return value.timestamp()


def iso_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_ticks: int
    ppid: int
    session_id: int
    state: str


def parse_proc_stat(pid: int, text: str) -> ProcessIdentity:
    # comm 字段可以包含空格和右括号，不能直接 split 整行。
    fields = text.rsplit(")", 1)[1].split()
    return ProcessIdentity(pid, int(fields[19]), int(fields[1]), int(fields[3]), fields[0])


def process_identity(pid: int) -> ProcessIdentity | None:
    try:
        return parse_proc_stat(pid, Path(f"/proc/{pid}/stat").read_text())
    except (OSError, ValueError, IndexError):
        return None


def process_table() -> dict[int, ProcessIdentity]:
    rows = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            row = process_identity(int(entry.name))
            if row is not None:
                rows[row.pid] = row
    return rows


def enable_subreaper() -> None:
    """接管本脚本后代中的孤儿进程，避免中间父进程先退出后丢失归属。"""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "不能设置 Linux 子进程回收器")


class ProcessTree:
    def __init__(self, root: ProcessIdentity, *, reader=None, table_reader=None,
                 owner_pid: int | None = None, owner_session: int | None = None):
        self.root = root
        self.known = {root.pid: root}
        self.reader, self.table_reader = reader or process_identity, table_reader or process_table
        self.owner_pid = os.getpid() if owner_pid is None else owner_pid
        self.owner_session = os.getsid(self.owner_pid) if owner_session is None else owner_session

    def refresh(self) -> None:
        rows = self.table_reader()
        # 波次拥有独立 session。采样用的 nvidia-smi 留在监督器 session，不会混入。
        owned = {pid for pid, old in self.known.items()
                 if pid in rows and rows[pid].start_ticks == old.start_ticks}
        reused = {pid for pid, old in self.known.items()
                  if pid in rows and rows[pid].start_ticks != old.start_ticks}
        # 只有仍有已核对的 session 成员时，才根据 session 扩展归属。
        # 已退出进程的 PID 被复用后，不允许把陌生的新 session 当作旧波次。
        session_owned = any(rows[pid].session_id == self.root.pid for pid in owned)
        for pid, row in rows.items():
            if (session_owned and row.session_id == self.root.pid) or (
                    row.ppid == self.owner_pid and row.session_id != self.owner_session):
                if pid > 1 and pid != self.owner_pid and pid not in reused:
                    owned.add(pid)
        changed = True
        while changed:
            previous = len(owned)
            owned.update(pid for pid, row in rows.items()
                         if row.ppid in owned and pid != self.owner_pid and pid not in reused)
            changed = len(owned) != previous
        for pid in owned:
            self.known[pid] = rows[pid]

    def alive(self) -> list[ProcessIdentity]:
        result = []
        for old in self.known.values():
            current = self.reader(old.pid)
            if current and current.start_ticks == old.start_ticks and current.state not in {"Z", "X"}:
                result.append(current)
        return result

    def reap_orphans(self) -> None:
        # 不抢走 Popen 对 driver 的 wait/returncode；只回收被本监督器接管的后代。
        for pid in list(self.known):
            if pid != self.root.pid:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except (ChildProcessError, ProcessLookupError):
                    pass


def send_checked_signal(identity: ProcessIdentity, signum: int, *, reader=process_identity) -> str:
    if identity.pid <= 1 or identity.pid == os.getpid():
        return "protected"
    current = reader(identity.pid)
    if current is None or current.start_ticks != identity.start_ticks or current.state in {"Z", "X"}:
        return "exited_or_reused"
    descriptor = None
    try:
        if callable(getattr(os, "pidfd_open", None)) and hasattr(signal, "pidfd_send_signal"):
            try:
                descriptor = os.pidfd_open(identity.pid, 0)
                current = reader(identity.pid)
                if current is None or current.start_ticks != identity.start_ticks:
                    return "exited_or_reused"
                signal.pidfd_send_signal(descriptor, signum)
            except OSError as exc:
                if exc.errno not in {errno.ENOSYS, errno.EINVAL}:
                    raise
                current = reader(identity.pid)
                if current is None or current.start_ticks != identity.start_ticks or current.state in {"Z", "X"}:
                    return "exited_or_reused"
                os.kill(identity.pid, signum)
        else:
            # 老内核的降级路径仍核对 start ticks；不按名字、进程组或全局进程名单发送信号。
            os.kill(identity.pid, signum)
        return "sent"
    except ProcessLookupError:
        return "exited_or_reused"
    except OSError as exc:
        return f"signal_error:{exc.errno}"
    finally:
        if descriptor is not None:
            os.close(descriptor)


def stop_tree(process: subprocess.Popen, tree: ProcessTree, *, interrupt: bool,
              grace_s: float, term_grace_s: float) -> dict[str, Any]:
    actions = []

    def send(row: ProcessIdentity, sig: int) -> None:
        actions.append({"pid": row.pid, "start_ticks": row.start_ticks, "signal": signal.Signals(sig).name,
                        "result": send_checked_signal(row, sig, reader=tree.reader)})

    def wait_for(seconds: float) -> bool:
        end = time.monotonic() + seconds
        while True:
            process.poll()
            tree.refresh()
            tree.reap_orphans()
            if not tree.alive():
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(min(0.25, max(0, end - time.monotonic())))

    tree.refresh()
    if interrupt:
        send(tree.root, signal.SIGINT)  # 先让 driver 进入 Ray/流水线自身的 finally。
    if not wait_for(grace_s if interrupt else min(2, grace_s)):
        for row in reversed(tree.alive()):
            send(row, signal.SIGTERM)
        if not wait_for(term_grace_s):
            for row in reversed(tree.alive()):
                send(row, signal.SIGKILL)
            wait_for(3)
    process.poll()
    remaining = [asdict(row) for row in tree.alive()]
    return {"actions": actions, "remaining": remaining, "verified_stopped": not remaining}


def cleanup_wave(process: subprocess.Popen, tree: ProcessTree | None, *, interrupt: bool,
                 grace_s: float, term_grace_s: float) -> dict[str, Any]:
    """无法证明进程归属时停止发信号，留下明确的未完成清理记录。"""
    try:
        if tree is None:
            identity = process_identity(process.pid)
            if identity is None:
                # 即使 driver 已退出，也不能据此证明它的后代全部结束。
                return {"actions": [], "verified_stopped": False,
                        "remaining": [{"pid": process.pid, "start_ticks": None,
                                       "driver_exited": process.poll() is not None,
                                       "reason": "cannot_verify_identity"}]}
            tree = ProcessTree(identity)
        return stop_tree(process, tree, interrupt=interrupt, grace_s=grace_s, term_grace_s=term_grace_s)
    except Exception as exc:
        # 清理报错不能掩盖波次结果，也不能让监督器继续开新波次。
        return {"actions": [], "verified_stopped": False,
                "remaining": [{"pid": process.pid, "start_ticks": tree.root.start_ticks if tree else None,
                               "reason": "cleanup_not_verified"}],
                "error": f"{type(exc).__name__}: {exc}"}


def disk_status(paths: list[Path], min_free_gb: float, min_free_percent: float) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
            percentage = 100 * usage.free / usage.total
            rows.append({"path": str(path), "total_bytes": usage.total, "free_bytes": usage.free,
                         "free_percent": percentage,
                         "low": usage.free < min_free_gb * 1024**3 or percentage < min_free_percent})
        except OSError as exc:
            rows.append({"path": str(path), "low": True, "error": str(exc)})
    return rows


def numeric(value: str) -> float | None:
    try:
        result = float(value.strip())
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def gpu_sample() -> dict[str, Any]:
    fields = ["index", "uuid", "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
              "power.draw", "power.limit", "temperature.gpu"]
    names = ["index", "uuid", "utilization_percent", "memory_utilization_percent", "memory_used_mib",
             "memory_total_mib", "power_w", "power_limit_w", "temperature_c"]
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=5, check=True)
        rows = []
        for values in csv.reader(output.stdout.splitlines()):
            if len(values) != len(names):
                raise ValueError("nvidia-smi 输出列数不匹配")
            row = dict(zip(names, values))
            rows.append({key: value.strip() if key == "uuid" else numeric(value) for key, value in row.items()})
        return {"gpus": rows, "gpu_count": len(rows), "expected_gpu_count": 8,
                "gpu_count_matches": len(rows) == 8}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"gpus": [], "gpu_count": 0, "expected_gpu_count": 8, "gpu_error": str(exc)}


class Telemetry:
    def __init__(self, root: Path, paths: list[Path], min_free_gb: float, min_free_percent: float):
        self.root, self.paths = root, paths
        self.min_free_gb, self.min_free_percent = min_free_gb, min_free_percent
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.last: dict[str, Any] = {}
        self.count = 0
        self.error: str | None = None
        self.previous_cpu: tuple[int, int] | None = None
        self.thread = threading.Thread(target=self._loop, name="benchmark-telemetry", daemon=True)

    def sample(self) -> dict[str, Any]:
        result: dict[str, Any] = {"timestamp": time.time(), "utc": iso_time(time.time())}
        result["disks"] = disk_status(self.paths, self.min_free_gb, self.min_free_percent)
        try:
            cpu = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
            total, idle = sum(cpu), cpu[3] + cpu[4]
            previous = self.previous_cpu
            result["cpu_utilization_percent"] = (100 * (1 - (idle - previous[1]) / (total - previous[0]))
                                                 if previous and total > previous[0] else None)
            self.previous_cpu = (total, idle)
            memory = {line.split(":")[0]: int(line.split()[1]) * 1024
                      for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line}
            result["ram_total_bytes"] = memory["MemTotal"]
            result["ram_available_bytes"] = memory.get("MemAvailable", memory["MemFree"])
            result["load_average"] = list(os.getloadavg())
        except (OSError, ValueError, IndexError, KeyError) as exc:
            result["system_error"] = str(exc)
        result.update(gpu_sample())
        return result

    def _loop(self) -> None:
        next_sample = time.monotonic()
        while not self.stopped.is_set():
            try:
                sample = self.sample()
                with (self.root / "resources.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                with self.lock:
                    self.last = sample
                    self.count += 1
            except Exception as exc:
                self.error = f"资源采样失败：{type(exc).__name__}: {exc}"
            next_sample += 15
            self.stopped.wait(max(0, next_sample - time.monotonic()))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {"sample_count": self.count, "latest": self.last, "error": self.error}

    def close(self) -> None:
        self.stopped.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=7)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("session_id"), str) or not row.get("video_path"):
            raise ValueError(f"清单第 {number} 行缺少 session_id/video_path")
        if row["session_id"] in seen:
            raise ValueError(f"清单 session_id 重复：{row['session_id']}")
        seen.add(row["session_id"])
        for key, value in list(row.items()):
            if key.endswith("_path") and value is not None:
                source = Path(value).expanduser()
                row[key] = str((source if source.is_absolute() else path.parent / source).resolve())
        rows.append(row)
    if not rows:
        raise ValueError("会话清单为空")
    return rows


def wave_summary(directory: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        summary = json.loads((directory / "output/latest-run.json").read_text())
        sessions = summary.get("sessions", {})
        completed = {key: value for key, value in sessions.items() if value.get("status") == "succeeded"}
        hours = {key: float(value.get("video_hours", 0)) for key, value in completed.items()}
        if any(not math.isfinite(value) or value < 0 for value in hours.values()):
            raise ValueError("运行摘要的视频小时无效")
        expected = {row["session_id"] for row in rows}
        return {"succeeded": len(expected & completed.keys()), "failed": len(expected - completed.keys()),
                "completed_video_hours": sum(value for key, value in hours.items() if key in expected),
                "completed_session_hours": {key: value for key, value in hours.items() if key in expected},
                "failed_session_ids": sorted(expected - completed.keys()),
                "cached_tasks": int(summary.get("cached_tasks", 0)), "task_count": int(summary.get("task_count", 0)),
                "pipeline_wall_hours": summary.get("wall_hours"),
                "synthetic": any(value.get("synthetic", False) for value in completed.values())}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return {"succeeded": 0, "failed": len(rows), "completed_video_hours": 0,
                "completed_session_hours": {}, "failed_session_ids": [row["session_id"] for row in rows],
                "cached_tasks": 0, "task_count": 0, "summary_error": str(exc), "synthetic": False}


def estimate(state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    totals = state["totals"]
    wall_hours = state["wall_seconds"] / 3600
    measured = totals["completed_video_hours"] / wall_hours if wall_hours > 0 else None
    reasons = []
    stages = config.get("stages", {})
    for stage in ("calibration", "camera", "hands", "caption"):
        if not stages.get(stage, {}).get("backend") or stages[stage]["backend"] == "imported":
            reasons.append(f"{stage} 未明确配置真实处理后端")
    if totals["cached_tasks"]:
        reasons.append("出现任务缓存复用，不能据此估计完整重算成本")
    if totals["synthetic"]:
        reasons.append("包含合成样例")
    if not measured:
        reasons.append("尚无完整管线成功产出")
    return {"observed_video_hours_per_wall_hour": measured,
            "rough_hours_for_100_video_hours": 100 / measured if measured and not reasons else None,
            "ineligible_reasons": reasons, "provisional": True,
            "note": "按全部实际墙钟时间计入失败、启动、截止清理开销；重复样本另计唯一小时。仅为当前单机部署的粗估，不代表精度验收或全部数据分布。"}


def supervise(args: argparse.Namespace) -> int:
    if sys.platform != "linux":
        raise RuntimeError("run 仅支持 Linux /proc 与子进程回收器；status 可在其他系统只读使用")
    import yaml  # 核心项目已有依赖；不需要另外安装 psutil。

    manifest, config_path, root = Path(args.manifest).resolve(), Path(args.config).resolve(), Path(args.run_root).resolve()
    rows = read_manifest(manifest)
    config_text = config_path.read_text()
    config = yaml.safe_load(config_text)
    if not isinstance(config, dict):
        raise ValueError("pipeline config 必须是 YAML 对象")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("该 run-root 已有监督器运行") from exc
    if (root / "state.json").exists():
        lock.close()
        raise ValueError("run-root 已有状态，请选择新目录；不会覆盖旧运行或偷偷续跑")
    enable_subreaper()
    supervisor = process_identity(os.getpid())
    if supervisor is None:
        lock.close()
        raise RuntimeError("无法读取监督器的 /proc 身份")
    snapshot_config = root / "pipeline-config.yaml"
    snapshot_config.write_text(config_text)
    paths = [root, *(Path(path).resolve() for path in args.disk_path)]
    if config.get("cache_dir"):
        cache = Path(config["cache_dir"]).expanduser()
        paths.append((Path(args.project_dir) / cache).resolve() if not cache.is_absolute() else cache)
    # cache 尚未创建时检查最近的已有父目录所在文件系统。
    paths = list(dict.fromkeys(next(parent for parent in [path, *path.parents] if parent.exists()) for path in paths))
    started_mono, started = time.monotonic(), time.time()
    deadline_mono = started_mono + max(0, args.deadline_utc - started)
    stopped = threading.Event()
    requested_reason = [None]

    def handle_signal(signum, frame):
        requested_reason[0] = f"supervisor_{signal.Signals(signum).name.lower()}"
        stopped.set()

    handlers = {sig: signal.signal(sig, handle_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    state: dict[str, Any] = {
        "schema_version": 1, "state": "running", "finished": False, "stop_reason": None,
        "hostname": socket.gethostname(), "supervisor": asdict(supervisor),
        "boot_id": boot_id(),
        "started_at": started, "started_utc": iso_time(started), "deadline_utc": iso_time(args.deadline_utc),
        "manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "repeat": args.repeat, "wave_size": args.wave_size, "source_sessions": len(rows), "waves": [],
        "active_wave": None, "wall_seconds": 0, "quarantined_session_ids": [],
        "totals": {"succeeded": 0, "failed": 0, "completed_video_hours": 0.0, "unique_completed_video_hours": 0.0,
                   "cached_tasks": 0, "task_count": 0, "synthetic": any("synthetic" in row.get("tags", []) for row in rows)},
    }
    telemetry = Telemetry(root, paths, args.min_free_gb, args.min_free_percent)
    quarantined: set[str] = set()
    unique_completed: dict[str, float] = {}
    active_process, active_tree = None, None
    cleanup_remaining = []

    def save() -> None:
        state["updated_at"] = time.time()
        state["wall_seconds"] = time.monotonic() - started_mono
        state["telemetry"] = telemetry.snapshot()
        state["quarantined_session_ids"] = sorted(quarantined)
        state["estimate"] = estimate(state, config)
        atomic_json(root / "state.json", state)

    def deadline() -> bool:
        return time.time() >= args.deadline_utc or time.monotonic() >= deadline_mono

    try:
        save()
        telemetry.thread.start()
        pass_number, wave_number = 0, 0
        while not stopped.is_set() and not deadline():
            candidates = [row for row in rows if row["session_id"] not in quarantined]
            if not candidates:
                state["stop_reason"] = "no_eligible_samples"
                break
            for offset in range(0, len(candidates), args.wave_size):
                disks = disk_status(paths, args.min_free_gb, args.min_free_percent)
                if stopped.is_set() or deadline() or any(row["low"] for row in disks):
                    state["stop_reason"] = requested_reason[0] or ("deadline" if deadline() else "disk_low")
                    stopped.set()
                    break
                wave_rows = candidates[offset:offset + args.wave_size]
                directory = root / "waves" / f"wave_{wave_number:06d}"
                directory.mkdir(parents=True)
                wave_manifest = directory / "manifest.jsonl"
                wave_manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in wave_rows))
                command = [args.python, "-m", "ego_pipeline", "run", "--manifest", str(wave_manifest),
                           "--config", str(snapshot_config), "--output", str(directory / "output")]
                wave = {"wave": wave_number, "pass": pass_number, "directory": str(directory), "command": command,
                        "session_ids": [row["session_id"] for row in wave_rows], "started_at": time.time(),
                        "status": "running", "interrupted": False}
                wave_started = time.monotonic()
                state["active_wave"] = wave
                save()
                with (directory / "pipeline.log").open("wb") as log:
                    environment = dict(os.environ, PYTHONUNBUFFERED="1")
                    source_path = str(Path(args.project_dir).resolve() / "src")
                    environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
                    try:
                        active_process = subprocess.Popen(command, cwd=args.project_dir, env=environment,
                                                          stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                          start_new_session=True)
                        identity = process_identity(active_process.pid)
                        if identity is None:
                            raise RuntimeError("无法核对新启动 driver 的进程身份")
                        active_tree = ProcessTree(identity)
                        wave["driver"] = asdict(identity)
                        next_save = 0.0
                        launch_blocked = False
                        while active_process.poll() is None:
                            active_tree.refresh()
                            if stopped.is_set() or deadline():
                                wave["interrupted"] = True
                                state["stop_reason"] = requested_reason[0] or "deadline"
                                stopped.set()
                                break
                            if time.monotonic() >= next_save:
                                launch_blocked = launch_blocked or any(row["low"] for row in disk_status(
                                    paths, args.min_free_gb, args.min_free_percent))
                                wave["new_work_blocked_by_disk"] = launch_blocked
                                wave["tracked_processes"] = [asdict(row) for row in active_tree.alive()]
                                wave["progress"] = wave_summary(directory, wave_rows)
                                save()
                                next_save = time.monotonic() + 5
                            stopped.wait(0.5)
                        cleanup = cleanup_wave(active_process, active_tree, interrupt=wave["interrupted"],
                                               grace_s=args.grace_seconds, term_grace_s=args.term_grace_seconds)
                        wave["cleanup"] = cleanup
                        cleanup_remaining.extend(cleanup["remaining"])
                        wave["exit_code"] = active_process.poll()
                        if launch_blocked and not state["stop_reason"]:
                            state["stop_reason"] = "disk_low"
                            stopped.set()
                    except Exception as exc:
                        wave["launch_or_supervision_error"] = f"{type(exc).__name__}: {exc}"
                        wave["exit_code"] = None
                        if active_process is not None:
                            cleanup = cleanup_wave(active_process, active_tree, interrupt=True,
                                                   grace_s=args.grace_seconds, term_grace_s=args.term_grace_seconds)
                            wave["cleanup"] = cleanup
                            cleanup_remaining.extend(cleanup["remaining"])
                    finally:
                        active_process, active_tree = None, None
                summary = wave_summary(directory, wave_rows)
                wave.update(summary)
                wave.update(finished_at=time.time(), wall_seconds=time.monotonic() - wave_started,
                            status="interrupted" if wave["interrupted"] else
                            "succeeded" if wave.get("exit_code") == 0 and summary["failed"] == 0 else "failed")
                for key in ("succeeded", "failed", "completed_video_hours", "cached_tasks", "task_count"):
                    state["totals"][key] += summary[key]
                state["totals"]["synthetic"] |= summary["synthetic"]
                for row in wave_rows:
                    hours = summary["completed_session_hours"].get(row["session_id"])
                    if hours is not None:
                        unique_completed[row["video_path"]] = max(unique_completed.get(row["video_path"], 0), hours)
                state["totals"]["unique_completed_video_hours"] = sum(unique_completed.values())
                if not wave["interrupted"]:
                    quarantined.update(summary["failed_session_ids"])
                atomic_json(directory / "wave.json", wave)
                state["waves"].append(wave)
                state["active_wave"] = None
                wave_number += 1
                if cleanup_remaining:
                    state["stop_reason"] = "cleanup_incomplete"
                    stopped.set()
                save()
                if stopped.is_set():
                    break
            if not args.repeat:
                state["stop_reason"] = state["stop_reason"] or "manifest_exhausted"
                break
            pass_number += 1
        state["stop_reason"] = state["stop_reason"] or requested_reason[0] or "deadline"
    except Exception as exc:
        state["stop_reason"] = "supervisor_error"
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if active_process is not None:
            cleanup = cleanup_wave(active_process, active_tree, interrupt=True,
                                   grace_s=args.grace_seconds, term_grace_s=args.term_grace_seconds)
            cleanup_remaining.extend(cleanup["remaining"])
        try:
            telemetry.close()
        except Exception as exc:
            state["telemetry_close_error"] = f"{type(exc).__name__}: {exc}"
        state.update(state="finished", finished=True, finished_at=time.time(), cleanup_remaining=cleanup_remaining,
                     owned_processes_stopped=not cleanup_remaining)
        try:
            save()
        finally:
            for sig, previous in handlers.items():
                signal.signal(sig, previous)
            lock.close()
    print(json.dumps({"state": str(root / "state.json"), "stop_reason": state["stop_reason"],
                      "totals": state["totals"], "estimate": state["estimate"]}, ensure_ascii=False, indent=2))
    return 3 if cleanup_remaining or state["stop_reason"] == "supervisor_error" else 0


def read_status(root: Path) -> dict[str, Any]:
    value = json.loads((root / "state.json").read_text())
    value["status_read_only"] = True
    if value.get("hostname") != socket.gethostname() or sys.platform != "linux":
        value["supervisor_liveness"] = "not_checked_on_this_host"
    else:
        current = process_identity(value["supervisor"]["pid"])
        same_boot = boot_id() == value.get("boot_id")
        live = current and current.start_ticks == value["supervisor"]["start_ticks"] and current.state not in {"Z", "X"}
        value["supervisor_liveness"] = "alive" if live and same_boot else "exited"
        value["stale_unfinished_state"] = not value.get("finished") and not (live and same_boot)
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="只读显示 state.json 和同机进程身份")
    status.add_argument("--run-root", required=True)
    run = commands.add_parser("run", help="启动有截止时间的连续压测")
    run.add_argument("--manifest", required=True)
    run.add_argument("--config", required=True)
    run.add_argument("--run-root", required=True)
    run.add_argument("--deadline-utc", required=True, type=utc_timestamp)
    run.add_argument("--wave-size", type=int, default=14)
    run.add_argument("--repeat", action="store_true", help="清单跑完后继续下一轮；失败样本不再重复")
    run.add_argument("--python", default=sys.executable, help="运行核心管线的 Python")
    run.add_argument("--project-dir", default=str(Path(__file__).resolve().parents[1]))
    run.add_argument("--disk-path", action="append", default=[], help="额外监控的已有目录，可重复")
    run.add_argument("--min-free-gb", type=float, default=50)
    run.add_argument("--min-free-percent", type=float, default=2)
    run.add_argument("--grace-seconds", type=float, default=30)
    run.add_argument("--term-grace-seconds", type=float, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            print(json.dumps(read_status(Path(args.run_root)), ensure_ascii=False, indent=2))
            return 0
        if args.wave_size < 1:
            raise ValueError("wave-size 必须大于零")
        values = [args.min_free_gb, args.min_free_percent, args.grace_seconds, args.term_grace_seconds]
        if any(not math.isfinite(value) or value < 0 for value in values) or args.min_free_percent > 100:
            raise ValueError("磁盘阈值与清理等待时间必须是有限非负数，百分比不能超过 100")
        return supervise(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
