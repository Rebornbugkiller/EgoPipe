"""独立模型环境的常驻服务。控制使用继承的 socket，模型日志不经过协议通道。"""

from __future__ import annotations

import atexit
import json
import math
import os
import select
import signal
import socket
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

from ..store import write_json
from .command import validate_outputs
from .common import BackendError, SampleRejected, is_sample_rejection, output_path, timeline

PROTOCOL_VERSION = 1
MAX_CONTROL_BYTES = 1024 * 1024


def process_identity(pid: int) -> dict[str, Any] | None:
    """Linux 使用 start_ticks 防止 PID 被复用；其他平台仅用于子进程句柄回收。"""
    try:
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            fields = stat.read_text().rsplit(")", 1)[1].split()
            return {"pid": pid, "start_ticks": int(fields[19])}
        if Path("/proc").is_dir():
            return None
        os.kill(pid, 0)
        return {"pid": pid, "start_ticks": None}
    except (OSError, ValueError, IndexError):
        return None


def owned_group_members(group_pid: int, service_id: str) -> list[dict[str, Any]]:
    """Leader 已退出时也能回收遗留子进程；进程组与随机 ownership 标记必须同时匹配。"""
    if not Path("/proc").is_dir():
        return []
    result = []
    token = f"EGO_SERVICE_ID={service_id}".encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) != group_pid or fields[0] == "Z":
                continue
            if token not in (proc / "environ").read_bytes().split(b"\0"):
                continue
            result.append({"pid": int(proc.name), "start_ticks": int(fields[19])})
        except (OSError, ValueError, IndexError):
            continue
    return result


def append_event(path: Path, event: str, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "unix_s": time.time(), "monotonic_s": time.monotonic(), **values}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def send_message(channel: socket.socket, value: dict[str, Any]) -> None:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() + b"\n"
    if len(data) > MAX_CONTROL_BYTES:
        raise BackendError("常驻控制消息超过大小限制")
    channel.sendall(data)


class ControlReader:
    def __init__(self, channel: socket.socket):
        self.channel = channel
        self.buffer = bytearray()

    def receive(self, timeout_s: float | None = None, process=None) -> dict[str, Any]:
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while b"\n" not in self.buffer:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("常驻模型响应超时")
            ready, _, _ = select.select([self.channel], [], [], min(remaining, 0.2) if remaining else 0.2)
            if not ready:
                if process is not None and process.poll() is not None:
                    raise BackendError(f"常驻模型退出，退出码 {process.returncode}")
                continue
            chunk = self.channel.recv(65536)
            if not chunk:
                raise EOFError("常驻模型控制通道已关闭")
            self.buffer.extend(chunk)
            if len(self.buffer) > MAX_CONTROL_BYTES:
                raise BackendError("常驻模型返回了过大的控制消息")
        line, _, rest = self.buffer.partition(b"\n")
        self.buffer = bytearray(rest)
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise BackendError("常驻模型返回无效 JSON 控制消息") from exc
        if not isinstance(value, dict) or value.get("version") != PROTOCOL_VERSION:
            raise BackendError("常驻模型协议版本不匹配")
        return value


def resident_argv(argv: Any) -> list[str]:
    """兼容旧 bridge.argv；只有明确的 --request/--response 成对参数会被转换。"""
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("resident_command.argv 必须是非空字符串数组")
    if any("{control_fd}" in x for x in argv):
        if any("{request}" in x or "{response}" in x for x in argv):
            raise ValueError("常驻 argv 不可同时包含单次请求和控制通道占位符")
        return list(argv)
    result, found = [], set()
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in {"--request", "--response"} and i + 1 < len(argv):
            kind = arg[2:]
            if argv[i + 1] != "{" + kind + "}":
                raise ValueError("旧桥接参数必须使用完整的 {request}/{response} 占位符")
            found.add(kind)
            i += 2
        else:
            result.append(arg)
            i += 1
    if found != {"request", "response"}:
        raise ValueError("常驻 argv 必须包含 {control_fd}，或完整的旧 bridge 请求参数")
    return result + ["--serve-fd", "{control_fd}"]


class ResidentCommandBackend:
    """每个实例拥有一个服务，不在内部重试；有限重试由任务账本统一管理。"""

    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        if type(config.get('reuse_after_sample_rejection', False)) is not bool:
            raise ValueError('reuse_after_sample_rejection 必须为布尔值')
        self.argv = resident_argv(config.get("argv"))
        for name, default in (("timeout_s", 7200), ("startup_timeout_s", 120), ("shutdown_timeout_s", 2)):
            value = float(config.get(name, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是正的有限秒数")
        self.runtime_dir = Path(config.get("runtime_dir", "/tmp/ego-resident-runtime")).resolve()
        self.service_key = str(config.get("service_key", "model"))
        self.process: subprocess.Popen | None = None
        self.identity: dict[str, Any] | None = None
        self.channel: socket.socket | None = None
        self.reader: ControlReader | None = None
        self.service_id: str | None = None
        self.last_metrics: dict[str, Any] = {}
        self.starts = 0
        self._lock = threading.RLock()
        concurrent = config.get("max_concurrent_requests", 1)
        if type(concurrent) is not int or concurrent not in (1, 2):
            raise ValueError("max_concurrent_requests 必须是 1 或 2")
        self._capacity = threading.BoundedSemaphore(concurrent)
        self._send_lock = threading.Lock()
        self._pending: dict[str, Future] = {}
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        self._event_path = self.runtime_dir / "lifecycle.jsonl"
        atexit.register(self.close)

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _event(self, event: str, **values: Any) -> None:
        append_event(self._event_path, event, service_key=self.service_key, service_id=self.service_id,
                     identity=self.identity, **values)

    def _start(self) -> None:
        if os.name != "posix":
            raise ValueError("常驻独立环境桥接目前要求 POSIX socketpair/pass_fds")
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.service_id = uuid.uuid4().hex
        parent, child = socket.socketpair()
        env = os.environ.copy()
        assigned_gpu = env.get("CUDA_VISIBLE_DEVICES")
        configured_gpu = self.config.get("env", {}).get("CUDA_VISIBLE_DEVICES")
        if assigned_gpu is not None and configured_gpu is not None and str(configured_gpu) != assigned_gpu:
            parent.close()
            child.close()
            raise ValueError("模型服务不得覆盖工作槽已分配的 CUDA_VISIBLE_DEVICES")
        env.update({str(k): str(v) for k, v in self.config.get("env", {}).items()})
        env["EGO_SERVICE_OWNER"] = json.dumps(process_identity(os.getpid()))
        env["EGO_SERVICE_ID"] = self.service_id
        env["EGO_MAX_CONCURRENT_REQUESTS"] = str(self.config.get("max_concurrent_requests", 1))
        for key, variable in (("gpu_lock_path", "EGO_GPU_LOCK_PATH"),
                              ("load_gate_dir", "EGO_MODEL_LOAD_GATE_DIR")):
            if self.config.get(key):
                env[variable] = str(self.config[key])
        argv = [item.replace("{control_fd}", str(child.fileno())) for item in self.argv]
        log_path = self.runtime_dir / f"{self.service_id}.log"
        started = time.monotonic()
        try:
            with log_path.open("ab") as log:
                self.process = subprocess.Popen(
                    argv, cwd=self.config.get("cwd"), env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=log, pass_fds=(child.fileno(),), start_new_session=True, shell=False,
                )
            self.identity = process_identity(self.process.pid)
            self.channel, self.reader = parent, ControlReader(parent)
            self.starts += 1
            self._event("started", argv=argv, log_path=str(log_path), start_number=self.starts)
            ready = self.reader.receive(float(self.config.get("startup_timeout_s", 120)), self.process)
            if ready.get("op") not in {"ready", "process_ready"} or ready.get("service_id") != self.service_id:
                raise BackendError("常驻服务握手身份不匹配")
            if ready.get("identity") != self.identity:
                raise BackendError("常驻服务 PID/start_ticks 与已启动子进程不匹配")
            self._event("process_ready", startup_seconds=time.monotonic() - started)
            self._closed = False
        except BaseException:
            parent.close()
            self._stop("startup_failed")
            raise
        finally:
            child.close()

    def _fail_pending(self, exc: BaseException) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
            for future in pending.values():
                if not future.done():
                    future.set_exception(exc)

    def _read_responses(self, reader, process) -> None:
        try:
            while True:
                message = reader.receive(process=process)
                request_id = message.get("request_id")
                with self._lock:
                    future = self._pending.get(request_id)
                    if future is None or message.get("op") not in {"result", "model_ready"}:
                        raise BackendError("常驻模型响应 request_id 不匹配，拒绝过期或串片结果")
                    self._pending.pop(request_id)
                    if not future.done():
                        future.set_result(message)
        except BaseException as exc:
            with self._lock:
                if self.process is process:
                    self._fail_pending(exc)

    def _rpc(self, op: str, **payload) -> tuple[dict, str, dict]:
        with self._lock:
            if self._closed:
                raise BackendError("常驻服务已关闭，拒绝启动新请求")
            if not self.alive:
                self._stop("restart_dead")
                self._start()
            assert self.channel is not None and self.reader is not None and self.process is not None
            if self._reader_thread is None or not self._reader_thread.is_alive():
                self._reader_thread = threading.Thread(target=self._read_responses,
                    args=(self.reader, self.process), daemon=True, name="resident-response-reader")
                self._reader_thread.start()
            request_id = uuid.uuid4().hex
            future = Future()
            self._pending[request_id] = future
            service_id, identity = self.service_id, dict(self.identity or {})
            request_process = self.process
            with self._send_lock:
                send_message(self.channel, {"version": PROTOCOL_VERSION, "op": op,
                                          "request_id": request_id, **payload})
        timeout = float(self.config.get("startup_timeout_s", 120) if op == "preload"
                        else self.config.get("timeout_s", 7200))
        try:
            message = future.result(timeout=timeout)
        except BaseException as exc:
            with self._lock:
                if self.process is request_process:
                    self._stop("rpc_failed")
            if isinstance(exc, FutureTimeoutError):
                raise TimeoutError("常驻模型响应超时") from exc
            raise
        return message, service_id, identity

    @staticmethod
    def _check_result(message: dict) -> None:
        if message.get("status") != "succeeded":
            error = str(message.get("error", "常驻模型未返回成功状态"))
            kind = message.get("error_type")
            if kind == 'SampleRejected' and is_sample_rejection(message):
                rejected = SampleRejected(message['error_code'], error)
                metrics = message.get('metrics')
                rejected.metrics = dict(metrics) if isinstance(metrics, dict) else {}
                rejected.service_reusable = (message.get('service_reusable') is True
                    and rejected.metrics.get('request_cleanup_completed') is True
                    and rejected.metrics.get('process_metrics_shared') is False)
                raise rejected
            if kind in {"ValueError", "TypeError", "ImportError", "FileNotFoundError"}:
                raise ValueError(f"{kind}: {error}")
            raise BackendError(f"{kind}: {error}")

    def preload(self) -> dict[str, Any]:
        """只有真实 _load 返回后才标记 model_ready，区别于控制通道握手。"""
        with self._capacity:
            service_id = None
            try:
                message, service_id, _ = self._rpc("preload")
                self._check_result(message)
                metrics = dict(message.get("metrics", {}))
                self._event("model_ready", metrics=metrics)
                return metrics
            except BaseException:
                with self._lock:
                    if service_id is not None and self.service_id == service_id:
                        self._stop("preload_failed")
                raise

    def run_with_metrics(self, request: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
        with self._capacity:
            timeline(request)
            request_path = output_path(request, "request.json")
            response_path = output_path(request, "response.json")
            write_json(request_path, request)
            response_path.unlink(missing_ok=True)
            started = time.monotonic()
            self._event("request_started", request_path=str(request_path))
            service_id = None
            try:
                message, service_id, identity = self._rpc("run", request=str(request_path),
                                                         response=str(response_path))
                self._check_result(message)
                metrics = dict(message.get("metrics", {}))
                metrics.update({"service_id": service_id, "service_identity": identity,
                    "service_starts": self.starts, "service_request_seconds": time.monotonic() - started})
                payload = json.loads(response_path.read_text(encoding="utf-8"))
                if (payload.get("request_id") != message["request_id"]
                        or payload.get("service_id") != service_id):
                    raise BackendError("常驻 response.json 身份不匹配")
                result = validate_outputs(payload.get("artifacts"), request)
                # 仅为旧单请求调用者保留；并发调用者必须使用本次返回的 metrics。
                self.last_metrics = metrics
                self._event("request_succeeded", request_id=message["request_id"], metrics=metrics)
                return result, metrics
            except BaseException as exc:
                reusable = (self.config.get('reuse_after_sample_rejection', False)
                            and isinstance(exc, SampleRejected) and exc.service_reusable
                            and service_id is not None and self.service_id == service_id and self.alive)
                if isinstance(exc, SampleRejected):
                    exc.service_reusable = reusable
                    exc.metrics.update(service_id=service_id, service_identity=self.identity,
                                       service_starts=self.starts)
                    self.last_metrics = dict(exc.metrics)
                self._event("request_failed", error_type=type(exc).__name__, error=str(exc),
                            elapsed_seconds=time.monotonic() - started, service_reusable=reusable,
                            metrics=exc.metrics if isinstance(exc, SampleRejected) else {})
                with self._lock:
                    if not reusable and service_id is not None and self.service_id == service_id:
                        self._stop("request_failed")
                raise

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        return self.run_with_metrics(request)[0]

    def _stop(self, reason: str) -> None:
        self._fail_pending(BackendError(f"常驻服务已停止: {reason}"))
        process, identity = self.process, self.identity
        if self.channel is not None:
            try:
                if process is not None and process.poll() is None:
                    with self._send_lock:
                        send_message(self.channel, {"version": PROTOCOL_VERSION, "op": "shutdown"})
            except (OSError, BackendError):
                pass
            self.channel.close()
        if process is not None:
            if process.poll() is None:
                try:
                    process.wait(timeout=min(float(self.config.get("shutdown_timeout_s", 2)), 0.2))
                except subprocess.TimeoutExpired:
                    # 仅对 Popen 拥有且 start_ticks 相同的会话进程组发信号。
                    if identity is not None and process_identity(process.pid) == identity:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    try:
                        process.wait(timeout=float(self.config.get("shutdown_timeout_s", 2)))
                    except subprocess.TimeoutExpired:
                        if identity is not None and process_identity(process.pid) == identity:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        process.wait(timeout=5)
            # DROID 等模型可能生成子进程；即使 leader 先崩溃，也不能遗留计算进程。
            remaining = owned_group_members(process.pid, self.service_id or "")
            for member in remaining:
                if process_identity(member["pid"]) == member:
                    try:
                        os.kill(member["pid"], signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            if remaining:
                until = time.monotonic() + float(self.config.get("shutdown_timeout_s", 2))
                while time.monotonic() < until:
                    if not owned_group_members(process.pid, self.service_id or ""):
                        break
                    time.sleep(0.05)
                for member in owned_group_members(process.pid, self.service_id or ""):
                    if process_identity(member["pid"]) == member:
                        try:
                            os.kill(member["pid"], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            self._event("stopped", reason=reason, returncode=process.returncode,
                        cleanup_remaining=owned_group_members(process.pid, self.service_id or ""))
        self.process = self.channel = self.reader = None
        self._reader_thread = None
        self.identity = None

    def close(self) -> None:
        with self._lock:
            self._stop("close")
            self._closed = True


def gpu_memory_snapshot() -> tuple[float, float]:
    """仅查询 Ray 已分配的物理 GPU；返回 total/free GiB，不初始化 Torch。"""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if len(devices) != 1 or devices[0] == "-1":
        raise ValueError("常驻几何工作槽必须恰好限定一张 CUDA_VISIBLE_DEVICES")
    result = subprocess.run(
        ["nvidia-smi", f"--id={devices[0]}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5,
    )
    total, free = (float(value.strip()) / 1024 for value in result.stdout.strip().split(","))
    if total <= 0 or free < 0 or free > total:
        raise BackendError("nvidia-smi 返回无效显存统计")
    return total, free


class ResidentServicePool:
    """一个 GPU slot 的模型集合。按估计峰值和实测空闲显存保留余量，只驱逐空闲服务。"""

    def __init__(self, runtime_dir: Path, policy: dict[str, Any]):
        self.runtime_dir = runtime_dir
        self.policy = dict(policy)
        self.reserve = float(policy.get("reserve_fraction", 0.2))
        self.max_services = int(policy.get("max_services", 3))
        if not math.isfinite(self.reserve) or not 0.2 <= self.reserve < 1:
            raise ValueError("常驻服务至少保留 20% 显存余量")
        if not 1 <= self.max_services <= 3:
            raise ValueError("每个工作槽最多缓存 1 至 3 个模型服务")
        self.services: dict[str, ResidentCommandBackend] = {}
        self.estimates: dict[str, float] = {}
        self.known_peaks: dict[str, float] = {}
        self.last_used: dict[str, float] = {}
        self._lock = threading.RLock()
        self.evictions = 0
        self.event_path = runtime_dir / "pool.jsonl"
        self._condition = threading.Condition(self._lock)
        self._legacy_execution_lock = threading.RLock()
        self.active: dict[str, int] = {}
        self._retire: set[str] = set()
        self._closed = False
        self.cooperative = bool(policy.get("cooperative_feed", False))

    def _memory(self) -> tuple[float, float]:
        if self.policy.get("gpu_total_memory_gb") is not None:
            total = float(self.policy["gpu_total_memory_gb"])
            free = float(self.policy.get("gpu_free_memory_gb", total))
            if not math.isfinite(total) or not math.isfinite(free) or total <= 0 or not 0 <= free <= total:
                raise ValueError("显存覆盖配置必须为正的有限容量")
            return total, free
        return gpu_memory_snapshot()

    def _evict(self, key: str, reason: str) -> None:
        if self.active.get(key):
            raise RuntimeError("禁止驱逐活跃常驻模型")
        service = self.services.pop(key)
        service.close()
        self.estimates.pop(key, None)
        self.last_used.pop(key, None)
        self.evictions += 1
        append_event(self.event_path, "evicted", service_key=key, reason=reason, evictions=self.evictions)

    def _idle_footprint(self, key: str) -> tuple[float, str]:
        """空闲模型只计真正保留的 allocator 显存；没有可靠测量才退回推理峰值。"""
        value = self.services[key].last_metrics.get("cuda_memory_reserved_bytes")
        if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0:
            return float(value) / 1024**3, "measured_reserved"
        return self.estimates[key], "conservative_peak"

    def _acquire(self, key: str, cfg: dict[str, Any], peak_gb: float):
        peak = float(cfg.get("gpu_peak_memory_gb", peak_gb))
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError("常驻 GPU 服务必须声明正的 gpu_peak_memory_gb 或 resources.gpu_memory_gb")
        deadline = time.monotonic() + float(cfg.get("timeout_s", 7200))
        with self._condition:
            while True:
                if self._closed:
                    raise BackendError("常驻模型池已关闭")
                for dead_key in [k for k, service in self.services.items()
                                 if not service.alive and not self.active.get(k)]:
                    self._evict(dead_key, "dead_service")
                total, free = self._memory()
                budget = total * (1 - self.reserve)
                peak = max(peak, self.known_peaks.get(key, 0))
                limit = int(cfg.get("max_concurrent_requests", 1))
                reserved_peak = peak * limit
                if reserved_peak > budget:
                    raise ValueError(f"并发 {limit} × 单任务估计峰值 {peak:.2f} GiB 超过保留余量后的 {budget:.2f} GiB")
                footprints = {k: ((self.estimates[k] * self.active[k], "active_peak") if self.active.get(k)
                                    else self._idle_footprint(k)) for k in self.services if k != key}
                resident_other = sum(value[0] for value in footprints.values())
                target = self.services.get(key)
                target_idle = self._idle_footprint(key) if target else (0.0, "not_loaded")
                retained = target_idle[0] if target_idle[1] == "measured_reserved" else 0.0
                fits = (resident_other + reserved_peak <= budget
                        and len(self.services) + (key not in self.services) <= self.max_services
                        and (self.active.get(key, 0) > 0 or free + retained >= reserved_peak + total * self.reserve))
                if fits and self.active.get(key, 0) < limit:
                    break
                candidates = [k for k in self.services if k != key and not self.active.get(k)]
                if not fits and candidates:
                    self._evict(min(candidates, key=lambda k: self.last_used[k]), "memory_budget")
                    continue
                if any(self.active.values()):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("等待活跃常驻服务释放容量超时")
                    self._condition.wait(min(remaining, 0.2))
                    continue
                raise BackendError("当前显存不足以保留 20% 余量；不占用其他工作槽或终止无关模型")
            if key not in self.services:
                service_cfg = {**cfg, "runtime_dir": str(self.runtime_dir / key), "service_key": key}
                if self.cooperative:
                    service_cfg["gpu_lock_path"] = str(self.runtime_dir / "gpu-execution.lock")
                    gate = self.policy.get("load_gate_dir") or os.environ.get("EGO_MODEL_LOAD_GATE_DIR")
                    if gate:
                        service_cfg["load_gate_dir"] = str(gate)
                self.services[key] = ResidentCommandBackend(service_cfg)
            self.estimates[key] = self.known_peaks[key] = peak
            self.last_used[key] = time.monotonic()
            self.active[key] = self.active.get(key, 0) + 1
            return self.services[key], peak, budget, resident_other, footprints

    def _execute(self, key, cfg, peak_gb, request=None):
        service, peak, budget, resident_other, footprints = self._acquire(key, cfg, peak_gb)
        retire = False
        try:
            if request is None:
                artifacts, raw_metrics = {}, service.preload()
                service.last_metrics = dict(raw_metrics)
            elif hasattr(service, "run_with_metrics"):
                artifacts, raw_metrics = service.run_with_metrics(request)
            else:
                artifacts, raw_metrics = service.run(request), dict(service.last_metrics)
            measured = float(raw_metrics.get("cuda_peak_reserved_bytes", 0)) / 1024**3
            with self._condition:
                self.estimates[key] = self.known_peaks[key] = max(peak, measured)
                metrics = {**raw_metrics, "resident_pool_evictions": self.evictions,
                           "resident_estimated_peak_gib": peak, "resident_budget_gib": budget,
                           "resident_other_idle_gib": resident_other,
                           "resident_other_idle_footprints": {
                               k: {"gib": value[0], "source": value[1]} for k, value in footprints.items()},
                           "resident_services": len(self.services),
                           "resident_peak_exceeded_estimate": measured > peak,
                           "resident_peak_exceeded_budget": measured + resident_other > budget}
                retire = metrics["resident_peak_exceeded_budget"]
                append_event(self.event_path, "preloaded" if request is None else "request_finished",
                             service_key=key, metrics=metrics)
            return artifacts, metrics
        except SampleRejected as exc:
            # 清理成功也必须更新实测显存预算；保留网络不等于跳过20%余量检查。
            measured = float(exc.metrics.get('cuda_peak_reserved_bytes', 0)) / 1024**3
            with self._condition:
                self.estimates[key] = self.known_peaks[key] = max(peak, measured)
                retire = measured + resident_other > budget
                append_event(self.event_path, 'sample_rejected', service_key=key, error_code=exc.code,
                             service_reusable=exc.service_reusable, metrics=exc.metrics,
                             measured_peak_exceeded_budget=retire)
            raise
        finally:
            with self._condition:
                self.active[key] = max(0, self.active.get(key, 1) - 1)
                if retire:
                    self._retire.add(key)
                if not self.active[key] and key in self.services:
                    if key in self._retire or not service.alive:
                        self._evict(key, "measured_peak_exceeded_budget" if key in self._retire else "request_failed")
                        self._retire.discard(key)
                self._condition.notify_all()

    def run(self, key: str, cfg: dict[str, Any], request: dict[str, Any], peak_gb: float) -> tuple[dict, dict]:
        if self.cooperative:
            return self._execute(key, cfg, peak_gb, request)
        with self._legacy_execution_lock:
            return self._execute(key, cfg, peak_gb, request)

    def preload(self, key: str, cfg: dict[str, Any], peak_gb: float) -> dict[str, Any]:
        if self.cooperative:
            return self._execute(key, cfg, peak_gb)[1]
        with self._legacy_execution_lock:
            return self._execute(key, cfg, peak_gb)[1]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"loaded_stages": sorted(k for k, service in self.services.items() if service.alive),
                    "active_stages": sorted(k for k, count in self.active.items() if count),
                    "active_requests": dict(self.active), "evictions": self.evictions,
                    "service_metrics": {k: dict(v.last_metrics) for k, v in self.services.items()}}

    def close(self) -> None:
        with self._condition:
            self._closed = True
            services = list(self.services.values())
            self._condition.notify_all()
        for service in services:
            service.close()
        with self._condition:
            self.services.clear()
            self.estimates.clear()
            self.last_used.clear()
            self._condition.notify_all()
