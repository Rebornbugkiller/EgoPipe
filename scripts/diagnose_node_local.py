#!/usr/bin/env python3
"""WiLoR 有界定位：只缩短原请求帧区间，沿用简单供料和常驻服务。"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import signal
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_diagnose_benchmark", Path(__file__).with_name("benchmark_node_local.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def diagnosis_request(value, frames, *, path_validator=_base.validate_local_path):
    if type(frames) is not int or frames not in {60, 600}:
        raise ValueError("frames 只能为 60 或 600")
    request = _base.validate_request(value, path_validator=path_validator)
    request["timestamps_s"] = request["timestamps_s"][:frames]
    request["frame_end"] = request["frame_start"] + frames
    return request


def progress_snapshot(output):
    """只读本次请求的过程快照；解析失败保留为诊断信息，不掩盖原异常。"""
    path = Path(output) / "wilor-progress.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return {"snapshot_error": type(exc).__name__}


def save(root, report):
    path = root / "comparison.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    lines = ["# WiLoR 节点有界诊断", "", f"状态：{report['status']}；每次 {report['frames_per_request']} 帧。",
             f"完成请求 {len(report['trials'])}/{report['repeat'] + 1}；加载次数 {report['model_loads_total']}；结果缓存 0。",
             f"全数组严格一致：{report['arrays_equal']}；预加载 {report['preload_seconds']} 秒。", "",
             "|请求|墙钟秒|", "|---|---:|"]
    lines += [f"|{row['index']}|{row['wall_seconds']:.4f}|" for row in report["trials"]]
    if report.get("error_type"):
        lines += ["", f"异常类型：{report['error_type']}；失败环节：{report.get('current_stage')}。"]
    lines += ["", "首请求未清系统页缓存；这是单模型诊断，不代表完整视频或双机吞吐。"]
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def run_diagnosis(requests, bridge_config, run_root, *, frames, repeat, started_at, deadline_unix_s,
                  backend_factory=None, clock=time.monotonic, wall_clock=time.time,
                  path_validator=_base.validate_local_path):
    from ego_pipeline.backends.resident import ResidentCommandBackend
    from ego_pipeline.config import source_version

    if type(repeat) is not int or not 0 <= repeat <= 3:
        raise ValueError("repeat 必须是 0 至 3")
    if (not all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)
                for x in (started_at, deadline_unix_s)) or not 60 < deadline_unix_s - started_at <= 600):
        raise ValueError("共同窗口必须大于60秒且不超过600秒")
    wall, begin = wall_clock(), clock()
    if started_at > wall + 1 or wall >= deadline_unix_s - 60:
        raise TimeoutError("共同窗口无效或已进入清理时间")
    bridge, model = _base.validate_config(bridge_config, path_validator=path_validator)
    request = diagnosis_request(requests, frames, path_validator=path_validator)
    parent = path_validator(run_root)
    if not parent.is_dir():
        raise ValueError("run-root 必须由监督器创建")
    root = parent / "benchmark"
    root.mkdir(exist_ok=False)
    bridge_digest = _base._digest(bridge)
    bridge["runtime_dir"] = str(root / "runtime")
    cleanup_at = begin + deadline_unix_s - 60 - wall
    report = {"status": "running", "scope": "wilor_node_diagnosis_only", "code_version": source_version(),
              "entrypoint_sha256": _base._file_hash(__file__), "frames_per_request": frames, "repeat": repeat,
              "started_at": started_at, "worker_started_at": wall, "deadline_unix_s": deadline_unix_s,
              "bridge_config_sha256": bridge_digest, "model_config_sha256": _base._digest(model),
              "request_fingerprint": _base._digest({key: request[key] for key in
                  ("video_sha256", "frame_start", "frame_end", "timestamps_s", "calibration")}),
              "synthetic": backend_factory is not None, "result_cache_hits": 0, "model_loads_total": None,
              "preload_seconds": None, "preload_metrics": None, "service_id": None, "service_identity": None,
              "trials": [], "comparisons": [], "arrays_equal": False, "hot_median_seconds": None,
              "current_stage": "preload", "current_trial": None, "closed": False}
    backend, current_output, first_artifact = None, None, None

    def remaining(until):
        value = until - clock()
        if value <= 0:
            raise TimeoutError("诊断阶段超时，停止后续请求")
        return value

    def identity_check(metrics=None):
        if (backend.service_id != report["service_id"] or backend.identity != report["service_identity"]
                or backend.starts != 1):
            raise RuntimeError("常驻服务发生重启或身份变化")
        if metrics is not None and (metrics.get("service_id") != report["service_id"]
                or metrics.get("service_identity") != report["service_identity"]
                or metrics.get("service_starts") != 1 or metrics.get("model_loads_total") != 1):
            raise RuntimeError("请求不能证明一次模型加载和同一服务")

    save(root, report)
    try:
        preload_at = min(clock() + 60, cleanup_at)
        backend = (backend_factory or ResidentCommandBackend)(bridge)
        backend.config["startup_timeout_s"] = remaining(preload_at)
        before = clock()
        with _base._alarm(remaining(preload_at)):
            metrics = backend.preload()
        report.update(preload_seconds=clock() - before, preload_metrics=metrics,
                      model_loads_total=metrics.get("model_loads_total"), service_id=backend.service_id,
                      service_identity=copy.deepcopy(backend.identity))
        remaining(preload_at)
        if metrics.get("model_ready") is not True or metrics.get("model_loads_total") != 1:
            raise RuntimeError("预加载未证明 model_ready 和加载一次")
        if not backend.service_id or not backend.identity:
            raise RuntimeError("模型服务缺少可核查身份")
        identity_check()
        for index in range(repeat + 1):
            until = min(clock() + 90, cleanup_at)
            backend.config["timeout_s"] = remaining(until)
            identity_check()
            current_output = root / f"trial-{index}"
            current_output.mkdir()
            report.update(current_stage="request", current_trial=index)
            save(root, report)
            before = clock()
            with _base._alarm(remaining(until)):
                artifacts, metrics = backend.run_with_metrics({**copy.deepcopy(request), "output_dir": str(current_output)})
            duration = clock() - before
            remaining(until)
            identity_check(metrics)
            artifact = Path(artifacts["hands"]).resolve()
            if not artifact.is_file() or artifact.parent != current_output.resolve():
                raise ValueError("产物必须来自本次独立请求目录")
            with np.load(artifact, allow_pickle=False) as archive:
                if not _base.REQUIRED_ARRAYS <= set(archive.files):
                    raise ValueError("预测缺少原始数组")
                if not np.array_equal(archive["timestamps_s"], request["timestamps_s"]):
                    raise ValueError("原始 PTS 改变")
                if archive["valid"].shape != (frames, 2):
                    raise ValueError("有效标记形状不符合请求")
            report["trials"].append({"index": index, "mode": "first" if index == 0 else "hot",
                "wall_seconds": duration, "metrics": metrics, "artifact": str(artifact),
                "artifact_relative": str(artifact.relative_to(root.resolve())),
                "array_hashes": _base.array_hashes(artifact), "progress_snapshot": progress_snapshot(current_output),
                "result_cache_hits": 0})
            first_artifact = first_artifact or artifact
            comparison = {"index": index, **_base.compare_arrays(first_artifact, artifact)}
            report["comparisons"].append(comparison)
            if not comparison["arrays_equal"]:
                report["status"] = "quality_failed"
                break
            save(root, report)
        else:
            report.update(status="complete", arrays_equal=True, current_stage="complete")
            if repeat:
                report["hot_median_seconds"] = statistics.median(row["wall_seconds"] for row in report["trials"][1:])
    except BaseException as exc:
        report.update(status="deadline_reached" if isinstance(exc, TimeoutError) else "failed",
                      error_type=type(exc).__name__, error=str(exc),
                      failure_progress=progress_snapshot(current_output) if current_output else None)
    finally:
        if backend is not None:
            try:
                backend.close()
                report["closed"] = True
            except BaseException as exc:
                report.update(status="cleanup_failed", cleanup_error_type=type(exc).__name__, cleanup_error=str(exc))
        report.update(ended_at=wall_clock(), wall_seconds=clock() - begin)
        save(root, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "request", "run-root"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--frames", type=int, choices=(60, 600), required=True)
    parser.add_argument("--repeat", type=int, choices=range(4), default=0)
    parser.add_argument("--started-at", type=float, required=True)
    parser.add_argument("--deadline-unix-s", type=float, required=True)
    args = parser.parse_args()
    def stopped(_signum, _frame):
        raise InterruptedError("收到监督器停止通知")
    signal.signal(signal.SIGTERM, stopped)
    report = run_diagnosis(json.loads(Path(args.request).read_text()), json.loads(Path(args.config).read_text()),
                           args.run_root, frames=args.frames, repeat=args.repeat, started_at=args.started_at,
                           deadline_unix_s=args.deadline_unix_s)
    print(json.dumps({key: report[key] for key in ("status", "frames_per_request", "hot_median_seconds", "model_loads_total")}))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
