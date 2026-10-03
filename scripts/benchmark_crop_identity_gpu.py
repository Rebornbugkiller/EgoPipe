"""固定内参 600 帧 WiLoR 恒等裁切候选 ABBA；每轮独立保存全部手部数组。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "_identity_crop_workers", Path(__file__).with_name("benchmark_crop_workers.py")
)
_workers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_workers)

TRIAL_MODES = (False, True, True, False)
FIXED_CONFIG = {**_workers.FIXED_CONFIG, "crop_workers": 4}
REQUIRED_ARRAYS = _workers.REQUIRED_ARRAYS


def validate_config(config):
    result = _workers.validate_config(config)
    if type(result.get("crop_identity_candidate", False)) is not bool:
        raise ValueError("crop_identity_candidate 必须是布尔值")
    if result.get("crop_roi_candidate", False) or result.get("crop_memory_candidate", False):
        raise ValueError("恒等候选对照不能同时开启其他裁切候选")
    result["crop_identity_candidate"] = False
    return result


def compare_saved_arrays(left, right):
    """逐位比较保存数组，包括 NaN 载荷和有符号零。"""
    differences = {}
    with np.load(left, allow_pickle=False) as old, np.load(right, allow_pickle=False) as new:
        for name in sorted(set(old.files) | set(new.files) | REQUIRED_ARRAYS):
            if name not in old.files or name not in new.files:
                differences[name] = "missing"
                continue
            a, b = old[name], new[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                differences[name] = "shape_or_dtype_changed"
            elif a.tobytes() != b.tobytes():
                differences[name] = "bytes_changed"
    return {"arrays_equal": not differences, "differences": differences}


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _validate_metrics(metrics, mode, index, elapsed, *, decoder_flush_on_close):
    loads = _workers.validate_metrics(metrics, 4, decoder_flush_on_close=decoder_flush_on_close)
    if metrics.get("crop_identity_candidate") is not mode:
        raise ValueError("实际 metrics 未证明恒等候选开关状态")
    delta = metrics.get("models_loaded_this_request")
    if type(delta) is not int or delta not in ((0, 1) if index == 0 else (0,)):
        raise ValueError("实际 metrics 未证明后续请求复用模型")
    load_wall = metrics.get("load_wall_s")
    if (isinstance(load_wall, bool) or not isinstance(load_wall, (int, float))
            or not math.isfinite(load_wall) or not 0 <= load_wall <= elapsed):
        raise ValueError("模型加载耗时缺失或超出本轮墙钟")
    if mode:
        if metrics.get("crop_identity_calls", 0) <= 0:
            raise ValueError("候选轮次没有命中 radius=0")
        for key in ("crop_gaussian_calls", "crop_fallback_calls"):
            if type(metrics.get(key)) is not int or metrics[key] < 0:
                raise ValueError(f"候选轮次缺少 {key}")
        for key in ("crop_identity_conversion_sum_s", "crop_gaussian_sum_s",
                    "crop_warp_sum_s", "crop_tensor_sum_s", "crop_queue_wait_sum_s"):
            value = metrics.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"候选轮次缺少分段计时 {key}")
    return loads, load_wall


def run_micro(requests, config, output, deadline, backend=None, *, clock=time.monotonic):
    started = clock()
    if (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline)):
        raise ValueError("deadline 必须是本机 monotonic 有限截止")
    deadline = min(float(deadline), started + 900)
    if deadline <= started:
        raise TimeoutError("恒等候选试验开始前已到截止")
    request = _workers.validate_request(requests)
    config = validate_config(config)
    if backend is not None and validate_config(backend.config) != config:
        raise ValueError("注入后端与冻结配置不一致")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    fingerprint = {key: request.get(key) for key in (
        "video_sha256", "source_fingerprint", "video_path", "frame_start", "frame_end",
        "timestamps_s", "calibration")}
    report = {"status": "running", "scope": "hands_crop_identity_micro_only", "synthetic": False,
              "frames_per_request": 600, "trial_modes": list(TRIAL_MODES), "trials": [],
              "comparisons": [], "arrays_equal": False, "result_cache_hits": 0,
              "model_loads_total": None, "baseline_median_seconds": None,
              "candidate_median_seconds": None, "speedup": None,
              "deadline_seconds_from_start": deadline - started,
              "request_fingerprint": hashlib.sha256(json.dumps(
                  fingerprint, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
              "note": "同模型实例、固定内参、独立产物；四轮只切恒等候选开关。"
                      "逐位比较全部已保存 NPZ 数组；短测不代表完整管线吞吐。"}
    _write(root / "comparison.json", report)
    _write(root / "config.json", config)
    owned = backend is None
    had_flag = False
    old_flag = None
    try:
        if owned:
            from ego_pipeline.backends.wilor import WiLoRBackend
            backend = WiLoRBackend(config)
        had_flag = "crop_identity_candidate" in backend.config
        old_flag = backend.config.get("crop_identity_candidate")
        first_path = None
        for index, mode in enumerate(TRIAL_MODES):
            if clock() >= deadline:
                report["status"] = "deadline_reached"
                break
            trial_output = root / f"{index}-{'candidate' if mode else 'baseline'}"
            trial_output.mkdir()
            backend.config["crop_identity_candidate"] = mode
            trial_request = {**copy.deepcopy(request), "output_dir": str(trial_output)}
            report["active_trial"] = {"index": index, "crop_identity_candidate": mode}
            _write(root / "comparison.json", report)
            before = clock()
            artifacts, metrics = backend.run_with_metrics(trial_request)
            elapsed = clock() - before
            loads, load_wall = _validate_metrics(
                metrics, mode, index, elapsed,
                decoder_flush_on_close=config.get("decoder_flush_on_close", False))
            if owned and index == 0 and metrics["models_loaded_this_request"] != 1:
                raise ValueError("新实例首次请求没有恰好加载一次模型")
            path = _workers.validate_artifact(artifacts["hands"], trial_output, request)
            first_path = first_path or path
            comparison = {"index": index, **compare_saved_arrays(first_path, path)}
            report["trials"].append({"index": index, "crop_identity_candidate": mode,
                                     "wall_seconds": elapsed,
                                     "wall_excluding_load_seconds": elapsed - load_wall,
                                     "metrics": metrics, "result_cache_hits": 0})
            report["comparisons"].append(comparison)
            report["model_loads_total"] = loads
            report.pop("active_trial", None)
            _write(root / "comparison.json", report)
            if not comparison["arrays_equal"]:
                report["status"] = "quality_failed"
                break
            if clock() >= deadline:
                report["status"] = "deadline_reached"
                break
        else:
            report["status"] = "complete"
        if report["status"] == "complete":
            report["arrays_equal"] = True
            for label, mode in (("baseline", False), ("candidate", True)):
                report[label + "_median_seconds"] = statistics.median(
                    row["wall_excluding_load_seconds"] for row in report["trials"]
                    if row["crop_identity_candidate"] is mode)
            candidate = report["candidate_median_seconds"]
            report["speedup"] = report["baseline_median_seconds"] / candidate if candidate else None
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    finally:
        if backend is not None:
            if had_flag:
                backend.config["crop_identity_candidate"] = old_flag
            else:
                backend.config.pop("crop_identity_candidate", None)
            if owned:
                try:
                    backend.close()
                    report["backend_closed"] = True
                except BaseException as exc:
                    report.update(status="cleanup_failed", backend_closed=False,
                                  cleanup_error_type=type(exc).__name__)
        report["wall_seconds"] = clock() - started
        _write(root / "comparison.json", report)
        lines = ["# WiLoR 恒等裁切候选：600 帧 ABBA", "",
                 f"状态：{report['status']}；逐位一致：{report['arrays_equal']}；完成 {len(report['trials'])}/4 轮。",
                 f"模型累计加载：{report['model_loads_total']}；缓存命中：0。", "",
                 "|轮次|候选|墙钟秒|扣首次模型加载秒|命中数|裁切等待秒|",
                 "|---:|---|---:|---:|---:|---:|"]
        for row in report["trials"]:
            metrics = row["metrics"]
            identity_hits = str(metrics.get("crop_identity_calls", 0)) if row["crop_identity_candidate"] else "-"
            lines.append(f"|{row['index']}|{row['crop_identity_candidate']}|{row['wall_seconds']:.6f}|"
                         f"{row['wall_excluding_load_seconds']:.6f}|"
                         f"{identity_hits}|{metrics.get('crop_wait_wall_s', 0):.6f}|")
        lines += ["", "候选轮次分段秒数如下；并行阶段会重叠，不能相加作总墙钟。",
                  "", "|轮次|float64 转换|原 Gaussian|warp|图像转张量|线程队列等待|结果回 CPU|",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in report["trials"]:
            if not row["crop_identity_candidate"]:
                continue
            metrics = row["metrics"]
            keys = ("crop_identity_conversion_sum_s", "crop_gaussian_sum_s", "crop_warp_sum_s",
                    "crop_tensor_sum_s", "crop_queue_wait_sum_s", "result_to_cpu_sum_s")
            values = [(f"{metrics[key]:.6f}" if metrics.get(key) is not None else "未测") for key in keys]
            lines.append("|" + str(row["index"]) + "|" + "|".join(values) + "|")
        if report["speedup"] is not None:
            lines += ["", f"本次手部短测中位数倍率：{report['speedup']:.6f}；不是完整管线吞吐。"]
        if report.get("error_type"):
            lines += ["", f"错误：{report['error_type']}，细节见 comparison.json。"]
        lines += ["", report["note"]]
        (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def _proc_identity(pid, *, proc_root=Path("/proc")):
    stat = (proc_root / str(pid) / "stat").read_text()
    end = stat.rfind(") ")
    if end < 0:
        raise ValueError(f"无法解析 /proc/{pid}/stat")
    fields = stat[end + 2:].split()
    if len(fields) < 20 or int(stat[:stat.index(" (")]) != pid:
        raise ValueError(f"/proc/{pid}/stat 字段不完整或 PID 不一致")
    return {"pid": pid, "state": fields[0], "pgrp": int(fields[2]),
            "session": int(fields[3]), "starttime_ticks": int(fields[19])}


def _owned_group_members(root, *, proc_root=Path("/proc")):
    """枚举本会话的进程；读不到成员身份时停止清理，避免误杀复用的 PGID。"""
    members = []
    for entry in proc_root.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            member = _proc_identity(int(entry.name), proc_root=proc_root)
        except FileNotFoundError:
            continue  # 扫描期间正常退出。
        if member["pgrp"] != root["pid"]:
            continue
        if member["session"] != root["pid"] or member["starttime_ticks"] < root["starttime_ticks"]:
            raise RuntimeError(f"进程组 {root['pid']} 的成员身份不匹配：{member}")
        if member["pid"] == root["pid"] and member["starttime_ticks"] != root["starttime_ticks"]:
            raise RuntimeError(f"进程组 {root['pid']} 的组长 PID 已复用")
        if member["state"] not in ("Z", "X", "x"):
            members.append(member)
    return members


def _wait_for_group_exit(root, seconds):
    deadline = time.monotonic() + seconds
    while True:
        members = _owned_group_members(root)
        remaining = deadline - time.monotonic()
        if not members or remaining <= 0:
            return members
        time.sleep(min(0.05, remaining))


def supervise(command, seconds, output):
    """监督整个自建进程组，并留下可核查的 PID 与启动身份。"""
    if not 1 <= seconds <= 3600:
        raise ValueError("硬截止必须在 1–3600 秒之间")
    if Path(output).exists():
        raise FileExistsError("GPU 对照输出目录已存在，拒绝覆盖旧结果")
    started = time.monotonic()
    child = subprocess.Popen(command, start_new_session=True)
    root = None
    identity_error = None
    try:
        root = _proc_identity(child.pid)
        if root["pgrp"] != child.pid or root["session"] != child.pid:
            raise RuntimeError("新建子进程的进程组或会话身份不匹配")
    except (OSError, ValueError, RuntimeError) as exc:
        identity_error = f"{type(exc).__name__}: {exc}"
        root = None

    timed_out = False
    try:
        exit_code = child.wait(timeout=max(0, seconds - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        timed_out = True
        exit_code = None

    report = {"status": "hard_timeout" if timed_out else "child_exited",
              "exit_code": exit_code, "owned_process_group": child.pid,
              "root_identity": root, "child_reaped": not timed_out,
              "cleanup_verified": False, "term_targets": [], "kill_targets": [],
              "remaining_members": None}
    if identity_error:
        report["verification_error"] = identity_error
    try:
        if root is not None:
            members = _owned_group_members(root)
            report["members_after_child_wait"] = members
            if members:
                report["term_targets"] = members
                os.killpg(root["pid"], signal.SIGTERM)
                members = _wait_for_group_exit(root, 5)
            if members:
                report["kill_targets"] = members
                os.killpg(root["pid"], signal.SIGKILL)
                members = _wait_for_group_exit(root, 2)
            report["remaining_members"] = members
            report["cleanup_verified"] = not members
            if members:
                report["status"] = "cleanup_failed"
            elif not timed_out and report["term_targets"]:
                report["status"] = "descendants_cleaned"
        elif timed_out and child.poll() is None:
            # 非 Linux 本机缺少 /proc，仍可安全终止直接持有的子进程。
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)
    except (OSError, RuntimeError, ValueError) as exc:
        report["status"] = "cleanup_failed"
        report["verification_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if child.poll() is None:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)
        report["child_reaped"] = child.poll() is not None
        report["exit_code"] = child.returncode
        if not report["cleanup_verified"] and not timed_out:
            report["status"] = "cleanup_failed"
        Path(output).mkdir(parents=True, exist_ok=True)
        _write(Path(output) / "supervisor.json", report)
    if timed_out:
        return 124
    return exit_code if report["status"] == "child_exited" else 125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "config", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--hard-timeout-seconds", type=float, default=1200)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        command = [sys.executable, str(Path(__file__).resolve()), "--request", args.request,
                   "--config", args.config, "--output", args.output,
                   "--hard-timeout-seconds", str(args.hard_timeout_seconds), "--worker"]
        raise SystemExit(supervise(command, args.hard_timeout_seconds, args.output))
    requests = json.loads(Path(args.request).read_text())
    config = json.loads(Path(args.config).read_text())
    report = run_micro(requests, config, args.output,
                       time.monotonic() + max(1, args.hard_timeout_seconds - 10))
    print(json.dumps({key: report.get(key) for key in
                      ("status", "arrays_equal", "speedup", "wall_seconds")}, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "complete" and report["arrays_equal"] else 2)


if __name__ == "__main__":
    main()
