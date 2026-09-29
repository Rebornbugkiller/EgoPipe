"""只运行 WiLoR 的本地盘节点对照；外层监督器负责共同截止和 GPU 采样。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import socket
import statistics
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# 文件式导入也供 CPU 测试使用，不依赖 scripts 被安装成 Python 包。
_spec = importlib.util.spec_from_file_location("_node_local_micro", Path(__file__).with_name("benchmark_feed_micro.py"))
_micro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_micro)
compare_arrays = _micro.compare_arrays
_validate_request = _micro._validate_request
REQUIRED_ARRAYS = _micro.REQUIRED_ARRAYS


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def validate_local_path(value, *, resolve=True, must_exist=True):
    """Python 允许本地 venv 的解释器链接；代码、权重不能链接回 EFS。"""
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("运行路径必须是绝对本地路径")
    checked = path.resolve() if resolve else Path(os.path.abspath(path))
    if not checked.is_relative_to(Path("/mnt/data")):
        raise ValueError("运行路径必须在 /mnt/data")
    if must_exist and not path.exists():
        raise ValueError("运行路径缺失，先完成 CPU 本地化检查")
    return path


def validate_config(bridge_config, *, path_validator=validate_local_path):
    from ego_pipeline.backends.resident import resident_argv

    bridge = copy.deepcopy(bridge_config)
    if type(bridge.get("max_concurrent_requests")) is not int or bridge["max_concurrent_requests"] != 1:
        raise ValueError("bridge max_concurrent_requests 必须显式为 1")
    argv = resident_argv(bridge.get("argv"))
    if (len(argv) < 3 or argv[1:3] != ["-m", "ego_pipeline.backends.bridge"]
            or argv.count("--backend") != 1 or argv.count("--config") != 1):
        raise ValueError("argv 必须明确调用 WiLoR bridge 和唯一 --config")
    try:
        if argv[argv.index("--backend") + 1] != "wilor":
            raise ValueError("本入口只运行 WiLoR")
        model_path = path_validator(argv[argv.index("--config") + 1])
    except IndexError as exc:
        raise ValueError("bridge argv 参数缺失") from exc
    path_validator(argv[0], resolve=False)
    path_validator(bridge.get("cwd", ""))
    env = bridge.get("env", {})
    if not isinstance(env, dict):
        raise ValueError("bridge env 必须是对象")
    for key in ("PYTHONPATH", "TMPDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR"):
        if not env.get(key):
            raise ValueError(f"bridge 必须显式指定本地 {key}")
        for path in str(env[key]).split(os.pathsep):
            path_validator(path)
    if str(env.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))) != "0":
        raise ValueError("本轮仅使用 GPU0")
    model = json.loads(Path(model_path).read_text())
    expected = {"cooperative_feed": False, "max_concurrent_requests": 1, "crop_workers": 4,
                "prefetch_frames": 2, "double_buffer": True, "batch_size": 32, "detector_batch_size": 1}
    for key, value in expected.items():
        if type(model.get(key)) is not type(value) or model[key] != value:
            raise ValueError(f"model {key} 必须显式为 {value}")
    for key in ("repo_path", "weights", "detector_weights", "model_config", "mano_dir", "mano_mean_params"):
        path_validator(model.get(key, ""))
    for source in (bridge, model):
        for key in ("gpu_lock_path", "load_gate_dir"):
            if source.get(key):
                path_validator(source[key], must_exist=False)
    return bridge, model


def validate_request(requests, *, path_validator=validate_local_path):
    original = requests[0] if isinstance(requests, list) and len(requests) == 1 else requests
    if not isinstance(original, dict):
        raise ValueError("请求必须是对象或单项列表")
    if "feed_mode" in original:
        raise ValueError("请求禁止携带 feed_mode，不能覆盖冻结配置")
    if original.get("synthetic") or original.get("imported"):
        raise ValueError("本入口不接受 synthetic/imported 请求")
    request = _validate_request(original)
    camera = request["calibration"]["camera"]
    if (camera["width"], camera["height"]) != (1920, 1080):
        raise ValueError("本轮固定 1920x1080、600 帧")
    if any(not math.isfinite(float(camera[key])) for key in ("fx", "fy", "cx", "cy")):
        raise ValueError("固定内参必须是有限值")
    if camera["fx"] <= 0 or camera["fy"] <= 0 or request["frame_start"] < 0:
        raise ValueError("固定内参焦距或帧起点无效")
    expected = request.get("video_sha256", "")
    if not isinstance(expected, str) or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None:
        raise ValueError("请求必须显式提供 video_sha256")
    video = path_validator(request.get("video_path", ""))
    if _file_hash(video) != expected.lower():
        raise ValueError("本地 MP4 内容哈希与冻结请求不一致")
    request["video_sha256"] = expected.lower()
    request.pop("output_dir", None)
    return request


def array_hashes(path):
    """数组值哈希包含类型和尺寸；统一 NaN 位型及正负零，匹配严格数值对照。"""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in sorted(archive.files):
            value = np.ascontiguousarray(archive[key]).copy()
            if value.dtype.hasobject:
                raise ValueError("预测产物不允许 pickle/object 数组")
            if value.dtype.kind == "f":
                value[np.isnan(value)] = np.nan
                value[value == 0] = 0
            elif value.dtype.kind == "c":
                for part in (value.real, value.imag):
                    part[np.isnan(part)] = np.nan
                    part[part == 0] = 0
            metadata = {"dtype": str(value.dtype), "shape": list(value.shape)}
            digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
            digest.update(value.tobytes(order="C"))
            result[key] = {**metadata, "sha256": digest.hexdigest()}
    return result


@contextmanager
def _alarm(seconds):
    # 外层负责最终进程树硬截止；这里让握手+加载的总时长也受单阶段预算约束。
    enabled = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
    if not enabled:
        yield
        return
    previous = signal.getsignal(signal.SIGALRM)
    def expired(_signum, _frame):
        raise TimeoutError("节点对照阶段截止")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _save(root, report):
    (root / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    lines = ["# 本地盘 WiLoR 节点对照", "", f"状态：{report['status']}；完成请求：{len(report['trials'])}/4。",
             f"模型加载次数：{report['model_loads_total']}；结果缓存：0；全数组严格一致：{report['arrays_equal']}。",
             "", "|请求|处理墙钟秒|", "|---|---:|"]
    lines += [f"|{'首次' if row['index'] == 0 else '常驻 ' + str(row['index'])}|{row['wall_seconds']:.4f}|"
              for row in report["trials"]]
    lines += ["", f"预加载（含桥接启动）：{report.get('preload_seconds')} 秒。",
              f"新进程启动到首次完成：{report.get('startup_and_first_seconds')} 秒。",
              f"三次常驻中位数：{report.get('hot_median_seconds')} 秒。",
              "", "首次没有清系统页缓存；只评估手部节点速度，不是完整视频吞吐。",
              "私有请求和详细产物仅留服务器；GPU 释放由外层监督器独立核对。"]
    if report.get("error_type"):
        lines += ["", f"异常类型：{report['error_type']}；具体原因留服务器 JSON。"]
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def run_benchmark(requests, bridge_config, run_root, *, started_at, deadline_unix_s, repeat=3,
                  backend_factory=None, clock=time.monotonic, wall_clock=time.time,
                  path_validator=validate_local_path):
    """首次请求加三次热态；单次失败立即停止，不重启服务或追加轮次。"""
    from ego_pipeline.backends.resident import ResidentCommandBackend
    from ego_pipeline.config import source_version

    if type(repeat) is not int or repeat != 3:
        raise ValueError("本轮必须恰好三次常驻重复")
    if (not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in (started_at, deadline_unix_s)) or not 0 < deadline_unix_s - started_at <= 600):
        raise ValueError("共同 deadline 必须在 started_at 后 600 秒内")
    now_wall, now = wall_clock(), clock()
    if started_at > now_wall + 1 or now_wall >= deadline_unix_s - 60:
        raise TimeoutError("共同开始时间无效或已进入清理窗口")
    bridge, model = validate_config(bridge_config, path_validator=path_validator)
    request = validate_request(requests, path_validator=path_validator)
    parent = path_validator(run_root)
    if not Path(parent).is_dir():
        raise ValueError("run-root 必须由外层监督器先创建")
    root = Path(parent) / "benchmark"
    root.mkdir(exist_ok=False)
    runtime = root / "runtime"
    bridge_hash, model_hash = _digest(bridge), _digest(model)
    bridge["runtime_dir"] = str(runtime)
    request_key = {key: request[key] for key in ("video_sha256", "frame_start", "frame_end",
                                                "timestamps_s", "calibration")}
    report: dict[str, Any] = {
        "status": "running", "node": socket.gethostname(), "scope": "wilor_node_local_only",
        "code_version": source_version(), "entrypoint_sha256": _file_hash(__file__),
        "comparison_entrypoint_sha256": _file_hash(Path(__file__).with_name("benchmark_feed_micro.py")),
        "bridge_config_sha256": bridge_hash, "model_config_sha256": model_hash,
        "request_fingerprint": _digest(request_key), "run_root": str(root), "synthetic": backend_factory is not None,
        "started_at": started_at, "worker_started_at": now_wall, "deadline_unix_s": deadline_unix_s,
        "frames_per_request": 600, "result_cache_hits": 0, "model_loads_total": None,
        "preload_metrics": None, "preload_seconds": None, "process_ready_seconds": None,
        "startup_and_first_seconds": None,
        "trials": [], "comparisons": [], "arrays_equal": False, "hot_median_seconds": None,
        "service_id": None, "service_identity": None, "closed": False,
    }
    first_deadline = now + min(started_at + 180, deadline_unix_s - 60) - now_wall
    cleanup_deadline = now + deadline_unix_s - 60 - now_wall
    backend = None
    def remaining(deadline):
        seconds = deadline - clock()
        if seconds <= 0:
            raise TimeoutError("节点对照预算已到，停止新请求")
        return seconds
    def check_identity(metrics=None):
        if (backend.service_id != report["service_id"] or backend.identity != report["service_identity"]
                or backend.starts != 1):
            raise RuntimeError("常驻服务身份改变或发生重启")
        if metrics is not None:
            if (metrics.get("service_id") != report["service_id"]
                    or metrics.get("service_identity") != report["service_identity"]
                    or metrics.get("service_starts") != 1 or metrics.get("model_loads_total") != 1):
                raise RuntimeError("请求返回的服务身份或加载计数不符合单次加载约束")
    _save(root, report)
    try:
        remaining(first_deadline)
        backend = (backend_factory or ResidentCommandBackend)(bridge)
        backend.config["startup_timeout_s"] = remaining(first_deadline)
        before = clock()
        with _alarm(remaining(first_deadline)):
            preload = backend.preload()
        report["preload_seconds"] = clock() - before
        report["preload_metrics"] = preload
        report["model_loads_total"] = preload.get("model_loads_total")
        if preload.get("model_ready") is not True or preload.get("model_loads_total") != 1:
            raise RuntimeError("预加载没有证明 model_ready 且模型只加载一次")
        if not backend.service_id or not backend.identity:
            raise RuntimeError("预加载缺少可核查常驻服务身份")
        report.update(service_id=backend.service_id, service_identity=dict(backend.identity))
        lifecycle = runtime / "lifecycle.jsonl"
        if lifecycle.exists():
            for line in lifecycle.read_text().splitlines():
                event = json.loads(line)
                if event.get("service_id") == backend.service_id and event.get("event") == "process_ready":
                    report["process_ready_seconds"] = event.get("startup_seconds")
        check_identity()
        first_artifact = None
        hot_deadline = None
        for index in range(4):
            deadline = first_deadline if index == 0 else hot_deadline
            backend.config["timeout_s"] = remaining(deadline)
            check_identity()
            output = root / f"trial-{index}"
            output.mkdir()
            trial_request = {**copy.deepcopy(request), "output_dir": str(output)}
            before = clock()
            with _alarm(remaining(deadline)):
                artifacts, metrics = backend.run_with_metrics(trial_request)
            duration = clock() - before
            check_identity(metrics)
            artifact = Path(artifacts["hands"]).resolve()
            if not artifact.is_file() or artifact.parent != output.resolve():
                raise ValueError("后端必须在本次独立输出目录创建 hands，禁止复用旧产物")
            with np.load(artifact, allow_pickle=False) as archive:
                if not REQUIRED_ARRAYS <= set(archive.files):
                    raise ValueError("预测缺少原始手预测、检测、PTS 或有效标记")
                if not np.array_equal(archive["timestamps_s"], request["timestamps_s"]):
                    raise ValueError("预测 PTS 与请求原始 PTS 不一致")
                if archive["valid"].shape != (600, 2):
                    raise ValueError("有效标记必须是 600 帧×左右手")
            row = {"index": index, "mode": "first" if index == 0 else "hot", "wall_seconds": duration,
                   "metrics": metrics, "artifact": str(artifact),
                   "artifact_relative": str(artifact.relative_to(root.resolve())),
                   "array_hashes": array_hashes(artifact), "result_cache_hits": 0}
            report["trials"].append(row)
            report["model_loads_total"] = metrics["model_loads_total"]
            first_artifact = first_artifact or artifact
            comparison = {"index": index, **compare_arrays(first_artifact, artifact)}
            report["comparisons"].append(comparison)
            if index == 0:
                report["startup_and_first_seconds"] = clock() - now
                report["shared_start_to_first_seconds"] = clock() - now + now_wall - started_at
                hot_deadline = min(clock() + 240, cleanup_deadline)
            _save(root, report)
            if not comparison["arrays_equal"]:
                report["status"] = "quality_failed"
                break
            remaining(deadline)
        else:
            report["status"] = "complete"
            report["arrays_equal"] = True
            report["hot_median_seconds"] = statistics.median(row["wall_seconds"] for row in report["trials"][1:])
    except BaseException as exc:
        report.update(status="deadline_reached" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        if backend is not None:
            try:
                backend.close()
                report["closed"] = True
            except BaseException as exc:
                report.update(status="cleanup_failed", cleanup_error_type=type(exc).__name__, cleanup_error=str(exc))
        report["ended_at"] = wall_clock()
        report["wall_seconds"] = clock() - now
        _save(root, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--started-at", type=float, required=True)
    parser.add_argument("--deadline-unix-s", type=float, required=True)
    args = parser.parse_args()
    def terminated(_signum, _frame):
        raise InterruptedError("收到监督器 SIGTERM，结束本次节点对照")
    signal.signal(signal.SIGTERM, terminated)
    report = run_benchmark(json.loads(Path(args.request).read_text()), json.loads(Path(args.config).read_text()),
                           args.run_root, repeat=args.repeat, started_at=args.started_at,
                           deadline_unix_s=args.deadline_unix_s)
    print(json.dumps({key: report[key] for key in ("status", "arrays_equal", "hot_median_seconds",
                                                  "model_loads_total", "wall_seconds")}, ensure_ascii=False))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
