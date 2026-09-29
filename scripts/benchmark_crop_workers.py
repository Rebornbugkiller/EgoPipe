"""固定内参600帧的crop4→8→8→4对照；只改变CPU裁切线程，不启cooperative feed。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_crop_workers_micro", Path(__file__).with_name("benchmark_feed_micro.py"))
_micro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_micro)
compare_arrays = _micro.compare_arrays
_validate_request = _micro._validate_request
REQUIRED_ARRAYS = _micro.REQUIRED_ARRAYS | {
    "joints_camera", "wrist_rotations_camera", "inferred", "extra/translation_camera", "extra/projection_rmse_px",
}
TRIAL_WORKERS = (4, 8, 8, 4)
FIXED_CONFIG = {"cooperative_feed": False, "decoder_threads": 4, "prefetch_frames": 2,
                "double_buffer": True, "detector_batch_size": 1, "batch_size": 32}


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_request(requests):
    original = requests[0] if isinstance(requests, list) and len(requests) == 1 else requests
    if not isinstance(original, dict):
        raise ValueError("请求必须为对象或单项列表")
    if "feed_mode" in original:
        raise ValueError("裁切线程对照拒绝feed_mode请求覆盖")
    if any(original.get(key) for key in ("synthetic", "imported", "imported_hands_path")):
        raise ValueError("裁切线程对照不接受synthetic/imported结果")
    return _validate_request(requests)


def validate_config(config):
    result = copy.deepcopy(config)
    if type(result.get("decoder_flush_on_close", False)) is not bool:
        raise ValueError("decoder_flush_on_close必须为布尔值")
    for key, expected in FIXED_CONFIG.items():
        value = result.get(key, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"裁切线程对照固定{key}={expected}")
        result[key] = expected
    workers = result.get("crop_workers", 4)
    if type(workers) is not int or workers != 4:
        raise ValueError("裁切线程对照必须从crop_workers=4开始")
    result["crop_workers"] = 4
    return result


def validate_metrics(metrics, workers, *, decoder_flush_on_close=False):
    expected = {"crop_workers": workers, "prefetch_frames": 2, "double_buffer": True,
                "detector_batch_size": 1, "decoder_threads": 4, "crop_capacity": 64,
                "frames": 600, "feed_mode": "baseline"}
    for key, value in expected.items():
        actual = metrics.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"实际metrics没有证明{key}={value}")
    if metrics.get("cooperative_feed", False) is not False:
        raise ValueError("实际metrics错误开启cooperative_feed")
    if decoder_flush_on_close and metrics.get("decoder_flush_on_close") is not True:
        raise ValueError("实际metrics没有证明decoder_flush_on_close=True")
    if not decoder_flush_on_close and metrics.get("decoder_flush_on_close", False) is not False:
        raise ValueError("实际metrics与decoder_flush_on_close=False不一致")
    loads = metrics.get("model_load_count", metrics.get("model_loads_total"))
    if type(loads) is not int or loads != 1:
        raise ValueError("实际metrics必须证明模型累计仅加载一次")
    return loads


def validate_artifact(path, output, request):
    path = Path(path).resolve()
    if path.parent != output or not path.is_file():
        raise ValueError("后端必须写本次独立目录的hands产物，拒绝旧结果复用")
    with np.load(path, allow_pickle=False) as values:
        if not REQUIRED_ARRAYS <= set(values.files):
            raise ValueError("缺少原始预测/检测/PTS/有效标记/几何数组")
        if not np.array_equal(values["timestamps_s"], request["timestamps_s"]):
            raise ValueError("产物PTS与固定600帧原请求不一致")
        for name, shape in {"valid": (600, 2), "inferred": (600, 2),
                            "joints_camera": (600, 2, 21, 3),
                            "wrist_rotations_camera": (600, 2, 3, 3)}.items():
            if values[name].shape != shape:
                raise ValueError(f"产物{name}不覆盖完整600帧")
    return path


def run_micro(requests, config, output, deadline, backend=None, *, clock=time.monotonic):
    started = clock()
    if (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline)):
        raise ValueError("deadline必须是本机monotonic有限截止")
    deadline = min(float(deadline), started + 180)
    if deadline <= started:
        raise TimeoutError("裁切线程试验尚未开始已到截止")
    request, config = validate_request(requests), validate_config(config)
    owned = backend is None
    if backend is not None:
        validate_config(backend.config)
        for key, value in config.items():
            if key in FIXED_CONFIG and backend.config.get(key, value) != value:
                raise ValueError("注入后端与冻结配置不一致")
        if backend.config.get("decoder_flush_on_close", False) != config.get("decoder_flush_on_close", False):
            raise ValueError("注入后端与冻结decoder_flush_on_close配置不一致")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    fingerprint = {key: request.get(key) for key in ("video_sha256", "source_fingerprint", "video_path",
                   "frame_start", "frame_end", "timestamps_s", "calibration")}
    report = {"status": "running", "scope": "hands_crop_workers_micro_only", "synthetic": False,
              "frames_per_request": 600, "trial_crop_workers": list(TRIAL_WORKERS), "trials": [],
              "comparisons": [], "arrays_equal": False, "result_cache_hits": 0,
              "model_loads_total": None, "baseline_median_seconds": None,
              "candidate_median_seconds": None, "speedup": None,
              "decoder_flush_on_close": config.get("decoder_flush_on_close", False),
              "deadline_seconds_from_start": deadline - started,
              "request_fingerprint": hashlib.sha256(json.dumps(fingerprint, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
              "note": "同实例固定内参ABBA；唯一执行变化是crop4/8，每次独立产物且结果缓存0。"
                      "全部已保存NPZ数组按shape/dtype/精确数值比较，NaN按同位置相等；"
                      "不代表未保存模型头直接逐项核验、精度真值验收或完整视频吞吐。"
                      "内部180秒只在请求边界检查，底层GPU调用硬中断由外层监督器保证。"}
    _write(root / "comparison.json", report)
    _write(root / "config.json", config)
    original_workers, had_workers = None, False
    try:
        if owned:
            from ego_pipeline.backends.wilor import WiLoRBackend
            backend = WiLoRBackend(config)
        had_workers = "crop_workers" in backend.config
        original_workers = backend.config.get("crop_workers")
        first_path = None
        for number, workers in enumerate(TRIAL_WORKERS):
            if clock() >= deadline:
                report["status"] = "deadline_reached"
                break
            trial_output = root / f"{number}-crop{workers}"
            trial_output.mkdir()
            # _run每次新建自己的ThreadPoolExecutor；模型实例保持相同，不调用_load重置。
            backend.config["crop_workers"] = workers
            trial_request = {**copy.deepcopy(request), "output_dir": str(trial_output)}
            report["active_trial"] = {"index": number, "crop_workers": workers}
            _write(root / "comparison.json", report)
            before = clock()
            artifacts, metrics = backend.run_with_metrics(trial_request)
            elapsed = clock() - before
            loads = validate_metrics(metrics, workers,
                                     decoder_flush_on_close=report["decoder_flush_on_close"])
            delta = metrics.get("models_loaded_this_request")
            if type(delta) is not int or delta not in ((0, 1) if number == 0 else (0,)):
                raise ValueError("实际metrics没有证明后续请求没有重新加载模型")
            if owned and number == 0 and delta != 1:
                raise ValueError("新实例首次请求应恰好加载一次模型")
            load_wall = metrics.get("load_wall_s")
            if (isinstance(load_wall, bool) or not isinstance(load_wall, (int, float))
                    or not math.isfinite(load_wall) or not 0 <= load_wall <= elapsed):
                raise ValueError("load_wall_s缺失或超出本次请求墙钟")
            path = validate_artifact(artifacts["hands"], trial_output, request)
            first_path = first_path or path
            comparison = {"index": number, **compare_arrays(first_path, path)}
            report["trials"].append({"index": number, "crop_workers": workers, "wall_seconds": elapsed,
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
            report["arrays_equal"] = all(row["arrays_equal"] for row in report["comparisons"])
            for label, workers in (("baseline", 4), ("candidate", 8)):
                report[label + "_median_seconds"] = statistics.median(
                    row["wall_excluding_load_seconds"] for row in report["trials"]
                    if row["crop_workers"] == workers)
            report["speedup"] = report["baseline_median_seconds"] / report["candidate_median_seconds"]
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    finally:
        if backend is not None:
            if had_workers:
                backend.config["crop_workers"] = original_workers
            else:
                backend.config.pop("crop_workers", None)
            if owned:
                try:
                    backend.close()
                    report["backend_closed"] = True
                except BaseException as exc:
                    report.update(status="cleanup_failed", backend_closed=False,
                                  cleanup_error_type=type(exc).__name__)
        report["wall_seconds"] = clock() - started
        _write(root / "comparison.json", report)
        lines = ["# 固定内参600帧：裁切4/8线程ABBA", "", f"状态：{report['status']}",
                 f"完成请求：{len(report['trials'])}/4；全部已保存数组严格一致：{report['arrays_equal']}",
                 f"模型加载次数：{report['model_loads_total']}；结果缓存：0；总墙钟：{report['wall_seconds']:.3f}秒。",
                 f"四轮共同decoder_flush_on_close={report['decoder_flush_on_close']}；开启时逐轮核验实际metrics为True。",
                 "", "|轮次|crop线程|墙钟秒|扣模型加载秒|", "|---|---:|---:|---:|"]
        lines += [f"|{row['index']}|{row['crop_workers']}|{row['wall_seconds']:.6f}|"
                  f"{row['wall_excluding_load_seconds']:.6f}|" for row in report["trials"]]
        if report["speedup"] is not None:
            lines += ["", f"本次手部微基准中位数倍率：{report['speedup']:.6f}；不是完整管线吞吐倍率。"]
        if report.get("error_type"):
            lines += ["", f"错误类型：{report['error_type']}；详细错误保留节点JSON。"]
        lines += ["", report["note"]]
        (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget-seconds", type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.budget_seconds) or not 0 < args.budget_seconds <= 180:
        parser.error("内部预算必须为(0,180]秒；外层仍需身份监督和硬截止")
    report = run_micro(json.loads(Path(args.request).read_text()), json.loads(Path(args.config).read_text()),
                       args.output, time.monotonic() + args.budget_seconds)
    print(json.dumps({key: report[key] for key in ("status", "arrays_equal", "model_loads_total",
                     "wall_seconds", "speedup")}, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "complete" and report["arrays_equal"] else 2)


if __name__ == "__main__":
    main()
