"""独立600帧WiLoR CPU/CUDA算子与内存剖析；本轮不作为吞吐成绩。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_profile_identity", Path(__file__).with_name("benchmark_crop_identity_gpu.py")
)
_identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_identity)
_workers = _identity._workers


def validate_inputs(requests, config):
    request = _workers.validate_request(requests)
    validated = copy.deepcopy(config)
    workers = validated.get("crop_workers", 4)
    if type(workers) is not int or workers not in (4, 8):
        raise ValueError("固定600帧剖析只接受已验证的 crop_workers=4/8")
    validated["crop_workers"] = 4
    validated = _workers.validate_config(validated)
    validated["crop_workers"] = workers
    for name in ("crop_identity_candidate", "crop_inplace_candidate"):
        if type(validated.get(name, False)) is not bool:
            raise ValueError(f"{name} 必须为布尔值")
    if validated.get("crop_inplace_candidate", False) and not validated.get("crop_identity_candidate", False):
        raise ValueError("正半径数组复用剖析需要同时开启恒等候选")
    if validated.get("device", "cuda") not in ("cuda", "cuda:0"):
        raise ValueError("剖析只使用唯一可见 GPU 的 cuda:0")
    return request, validated


@contextmanager
def named_calls(backend, torch):
    model, detector = backend.model, backend.detector
    original_forward = model.forward

    def forward(*args, **kwargs):
        with torch.profiler.record_function("WiLoR/model_forward"):
            return original_forward(*args, **kwargs)

    def detect(*args, **kwargs):
        with torch.profiler.record_function("WiLoR/detector_call"):
            return detector(*args, **kwargs)

    model.forward, backend.detector = forward, detect
    try:
        yield
    finally:
        model.forward, backend.detector = original_forward, detector


def run_profile(requests, config, output, *, backend=None, torch_module=None):
    request, config = validate_inputs(requests, config)
    if torch_module is None:
        import torch as torch_module
    torch = torch_module
    if (not os.environ.get("CUDA_VISIBLE_DEVICES") or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1):
        raise ValueError("须通过 CUDA_VISIBLE_DEVICES 显式分配一张 GPU；不能在多卡或 CPU 环境运行剖析")
    if backend is not None and validate_inputs(request, backend.config)[1] != config:
        raise ValueError("注入后端与冻结模型配置不一致")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    hands = root / "hands"
    hands.mkdir()
    fingerprint = {key: request.get(key) for key in (
        "video_sha256", "source_fingerprint", "video_path", "source_frame_offset",
        "frame_start", "frame_end", "timestamps_s", "calibration")}
    report = {
        "status": "running", "scope": "wilor_profiler_diagnostic_only", "frames": 600,
        "eligible_for_throughput_comparison": False, "result_cache_hits": 0,
        "activities": ["CPU", "CUDA"], "profile_memory": True, "record_shapes": True,
        "request_fingerprint": hashlib.sha256(json.dumps(
            fingerprint, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "note": "本轮含 profiler 与额外同步开销，只用于定位算子、CPU/CUDA交接和内存；"
                "不是端到端吞吐成绩，不与无剖析轮计算提速。模型加载在采集区间外单列。",
    }
    _identity._write(root / "profile.json", report)
    _identity._write(root / "config.json", config)
    try:
        if backend is None:
            from ego_pipeline.backends.wilor import WiLoRBackend

            backend = WiLoRBackend(config)
        load_started = time.perf_counter()
        backend._legacy_gpu_call(backend._load)
        torch.cuda.synchronize()
        report["model_load_wall_s"] = time.perf_counter() - load_started
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with named_calls(backend, torch):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True, with_stack=False,
            ) as profiler:
                with torch.profiler.record_function("WiLoR/request"):
                    artifacts, metrics = backend.run_with_metrics({**request, "output_dir": str(hands)})
                    torch.cuda.synchronize()
        report["profiled_request_wall_s"] = time.perf_counter() - started
        _workers.validate_artifact(artifacts["hands"], hands, request)
        profiler.export_chrome_trace(str(root / "trace.json"))
        averages = profiler.key_averages(group_by_input_shape=True)
        for name, sort in (("cpu", "self_cpu_time_total"), ("cuda", "self_device_time_total"),
                           ("memory", "self_cpu_memory_usage")):
            (root / f"operators-{name}.txt").write_text(averages.table(sort_by=sort, row_limit=80) + "\n")
        report.update(status="complete", metrics=metrics,
                      model_loads_total=backend.model_load_count,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                      artifacts={"trace": "trace.json", "cpu_operators": "operators-cpu.txt",
                                 "cuda_operators": "operators-cuda.txt", "memory_operators": "operators-memory.txt",
                                 "hands": "hands/hands.npz"})
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        try:
            if backend is not None:
                backend.close()
                report["backend_closed"] = True
        finally:
            _identity._write(root / "profile.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "config", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--hard-timeout-seconds", type=float, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.hard_timeout_seconds <= 900:
        raise ValueError("剖析硬截止须为1–900秒")
    if not args.worker:
        command = [sys.executable, str(Path(__file__).resolve()), "--request", args.request,
                   "--config", args.config, "--output", args.output, "--hard-timeout-seconds",
                   str(args.hard_timeout_seconds), "--worker"]
        raise SystemExit(_identity.supervise(command, args.hard_timeout_seconds, args.output))
    report = run_profile(json.loads(Path(args.request).read_text()), json.loads(Path(args.config).read_text()),
                         args.output)
    print(json.dumps({key: report[key] for key in ("status", "scope", "eligible_for_throughput_comparison")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
