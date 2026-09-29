"""真实 GeoCalib/DROID 的冷进程与常驻 A/B/A 验证；输入文件仅在服务器读取。"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_requests(backend: str, requests: dict[str, dict[str, Any]]) -> None:
    from ego_pipeline.backends.common import camera_parameters, timeline

    if requests["A"].get("video_path") == requests["B"].get("video_path"):
        raise ValueError("A/B/A 必须使用两个不同视频；源路径不写入聚合报告")
    for label, request in requests.items():
        timeline(request, full_sequence=(backend == "droid"))
        if not Path(request["video_path"]).is_file():
            raise ValueError(f"{label} 视频文件不存在")
        if backend == "droid":
            camera_parameters(request)
            full = request.get("full_timestamps_s")
            if full is None or not np.array_equal(full, request["timestamps_s"]):
                raise ValueError("DROID A/B/A 必须提供完整全视频 PTS；不把独立块拼成 SLAM")
        elif request.get("calibration") is not None:
            raise ValueError("GeoCalib 验证请求必须 calibration=null，防止直接复用已有内参跳过模型")


def bridge_child(args: argparse.Namespace) -> None:
    from ego_pipeline.backends import get_backend
    from ego_pipeline.backends.bridge import BackendProfiler, serve
    from ego_pipeline.store import write_json

    backend = get_backend(args.backend, read_json(args.config))
    if args.diagnostic_seed is not None:
        # 只在本独立验证脚本内固定随机源，生产桥接和模型配置不改。
        import random

        import torch

        original_run = backend.run

        def seeded_run(request):
            seed = int(request["aba_diagnostic_seed"])
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            return original_run(request)

        backend.run = seeded_run
    if args.serve_fd is not None:
        serve(backend, args.serve_fd)
        return
    request = read_json(args.request)
    artifacts, metrics = BackendProfiler(backend).run(request)
    write_json(args.response, artifacts)
    write_json(Path(request["output_dir"]) / "backend-metrics.json", metrics)


def compare_arrays(left_path: str, right_path: str) -> dict[str, Any]:
    changes = {}
    with np.load(left_path, allow_pickle=False) as left, np.load(right_path, allow_pickle=False) as right:
        for key in sorted(set(left.files) | set(right.files)):
            if key not in left.files or key not in right.files:
                changes[key] = {"missing_array": True}
                continue
            a, b = left[key], right[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                changes[key] = {"shape_or_dtype_changed": True}
                continue
            equal = (np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc"
                     else np.array_equal(a, b))
            if equal:
                continue
            info = {"shape": list(a.shape), "dtype": str(a.dtype)}
            if a.dtype.kind in "fc":
                finite = np.isfinite(a) & np.isfinite(b)
                info.update(finite_mask_changes=int(np.count_nonzero(np.isfinite(a) != np.isfinite(b))),
                            max_abs_difference=float(np.max(np.abs(a[finite] - b[finite])))
                            if finite.any() else None)
            else:
                info["different_items"] = int(np.count_nonzero(a != b))
            changes[key] = info
    return {"all_arrays_exactly_equal": not changes, "differences": changes,
            "pts_exactly_equal": "timestamps_s" not in changes,
            "valid_exactly_equal": "valid" not in changes,
            "note": "相机相对轨迹未作坐标对齐；数值差异不是米制真值误差。"}


def compare_calibration(left_path: str, right_path: str) -> dict[str, Any]:
    a, b = read_json(left_path), read_json(right_path)
    left, right = a["camera"], b["camera"]
    changes = {name: {"a": left.get(name), "b": right.get(name)}
               for name in sorted(set(left) | set(right)) if left.get(name) != right.get(name)}
    relative = max(abs(float(left[name]) - float(right[name])) / abs(float(left[name]))
                   for name in ("fx", "fy"))
    return {"camera_exactly_equal": not changes, "all_json_exactly_equal": a == b,
            "focal_max_relative_difference": relative, "camera_differences": changes,
            "note": "GeoCalib 有随机初始化；未固定诊断种子时差异需与冷进程重复 A 的差异并列。"}


def aggregate_markdown(report: dict[str, Any]) -> str:
    lines = ["# GeoCalib/DROID 常驻 A/B/A 验证", "", f"模型：{report['backend']}；状态：{report['status']}。",
             "", "这是一项模型状态隔离验证，不是完整视频吞吐基准。输入请求、私有源路径和详细产物留服务器。",
             "", f"诊断随机种子：{report['diagnostic_seed']}（仅本脚本；生产桥接配置不变）。",
             "", "|模式|调用|来源|加载次数|墙钟秒|峰值显存 GiB|空闲保留 GiB|",
             "|---|---|---|---:|---:|---:|---:|"]
    for row in report["runs"]:
        metrics = row["metrics"]
        lines.append(f"|{row['mode']}|{row['id']}|{row['source_label']}|{metrics.get('model_loads')}|"
                     f"{row['wall_seconds']:.3f}|{metrics.get('cuda_peak_reserved_bytes', 0) / 1024**3:.3f}|"
                     f"{metrics.get('cuda_memory_reserved_bytes', 0) / 1024**3:.3f}|")
    lines += ["", f"常驻组模型只加载一次：{report.get('resident_loaded_once')}。",
              f"常驻组服务身份相同：{report.get('resident_identity_unchanged')}。",
              f"全部对照逐项完全相同：{report.get('output_equivalence_passed')}。",
              "", "完整 PTS、有效标记和数值差异分别记录；有差异时不会写成精度提高或整体输出一致。",
              "相机仍为 relative；未经对齐的轨迹差异不作为米制误差。"]
    for item in report["comparisons"]:
        result = {k: v for k, v in item.items() if k not in {"differences", "camera_differences", "note"}}
        lines += ["", "- " + json.dumps(result, ensure_ascii=False)]
    if report.get("error_type"):
        lines += ["", f"本轮未完成：{report['error_type']}；具体异常留服务器 comparison.json。"]
    return "\n".join(lines) + "\n"


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from ego_pipeline.backends.command import CommandBackend
    from ego_pipeline.backends.resident import ResidentCommandBackend, gpu_memory_snapshot
    from ego_pipeline.config import source_version
    from ego_pipeline.contracts import digest, file_digest
    from ego_pipeline.geometry import load_camera_track
    from ego_pipeline.store import write_json

    if not 0 < args.timeout_s <= 6600 or not math.isfinite(args.peak_gb) or args.peak_gb <= 0:
        raise ValueError("最多 6600 秒，必须给出正的模型峰值 GiB；外层仍使用两小时监督器")
    requests = {label: read_json(path) for label, path in [("A", args.request_a), ("B", args.request_b)]}
    validate_requests(args.backend, requests)
    config = read_json(args.config)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {"backend": args.backend, "status": "prepared", "diagnostic_seed": args.diagnostic_seed,
              "code_version": source_version(), "model_config_sha256": digest(config),
              "frames": {label: len(req["timestamps_s"]) for label, req in requests.items()},
              "request_sha256": {label: file_digest(path) for label, path in
                                 [("A", args.request_a), ("B", args.request_b)]},
              "runs": [], "comparisons": [], "timeout_s": args.timeout_s}

    def checkpoint():
        write_json(root / "comparison.json", report)
        (root / "SUMMARY.md").write_text(aggregate_markdown(report), encoding="utf-8")

    checkpoint()
    if args.prepare_only:
        return report
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or visible == "-1":
        raise ValueError("验证必须显式分配一张 CUDA_VISIBLE_DEVICES")
    total, free = gpu_memory_snapshot()
    if args.peak_gb > total * 0.8 or free < args.peak_gb + total * 0.2:
        raise ValueError("当前 GPU 无法为声明的峰值保留 20% 余量")
    argv = [args.model_python, str(Path(__file__).resolve()), "--bridge-child", "--backend", args.backend,
            "--config", str(Path(args.config).resolve()), "--request", "{request}", "--response", "{response}"]
    if args.diagnostic_seed is not None:
        argv += ["--diagnostic-seed", str(args.diagnostic_seed)]
    backend_config = {"argv": argv, "runtime_dir": str(root / "runtime"), "timeout_s": args.timeout_s}
    started = time.monotonic()
    deadline = started + args.timeout_s
    resident = None

    def run(mode: str, label: str, index: int):
        nonlocal resident
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("A/B/A 验证达到硬时间预算")
        request = {**requests[label], "output_dir": str(root / f"{mode}-{index}-{label}")}
        if args.diagnostic_seed is not None:
            request["aba_diagnostic_seed"] = args.diagnostic_seed + (0 if label == "A" else 1)
        if mode == "cold":
            model = CommandBackend({**backend_config, "timeout_s": remaining})
        else:
            if resident is None:
                resident = ResidentCommandBackend(backend_config)
            model = resident
            model.config["timeout_s"] = remaining
        before = time.monotonic()
        artifacts = model.run(request)
        if args.backend == "droid":
            track = load_camera_track(artifacts["camera"]).validate()
            if not np.array_equal(track.timestamps_s, requests[label]["timestamps_s"]):
                raise ValueError("DROID 产物没有保留当前视频完整原始 PTS")
        elif read_json(artifacts["calibration"])["source"] != "estimated":
            raise ValueError("GeoCalib 没有执行实际估计")
        row = {"id": f"{mode}-{index}-{label}", "mode": mode, "source_label": label,
               "wall_seconds": time.monotonic() - before, "metrics": model.last_metrics.copy(),
               "artifacts": artifacts}
        report["runs"].append(row)
        checkpoint()
        print(json.dumps({k: row[k] for k in ("id", "mode", "source_label", "wall_seconds")}), flush=True)
        return row

    try:
        report["status"] = "running"
        cold = [run("cold", label, i) for i, label in enumerate(["A", "B", "A"])]
        warm = [run("resident", label, i) for i, label in enumerate(["A", "B", "A"])]
        report["resident_loaded_once"] = sum(row["metrics"]["model_loads"] for row in warm) == 1
        identities = [row["metrics"]["service_identity"] for row in warm]
        report["resident_identity_unchanged"] = identities[0] == identities[1] == identities[2]
        artifact = "camera" if args.backend == "droid" else "calibration"
        compare = compare_arrays if args.backend == "droid" else compare_calibration
        pairs = [("cold-A-repeat", cold[0], cold[2]), ("resident-A-repeat", warm[0], warm[2])]
        pairs += [(f"cold-vs-resident-{i}", cold[i], warm[i]) for i in range(3)]
        for label, left, right in pairs:
            report["comparisons"].append({"id": label,
                **compare(left["artifacts"][artifact], right["artifacts"][artifact])})
        equality_key = "all_arrays_exactly_equal" if args.backend == "droid" else "all_json_exactly_equal"
        report["output_equivalence_passed"] = all(row[equality_key] for row in report["comparisons"])
        if not report["resident_loaded_once"] or not report["resident_identity_unchanged"]:
            raise ValueError("常驻 A/B/A 没有保持一次权重加载和同一服务身份")
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="incomplete", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if resident is not None:
            resident.close()
        report["wall_seconds"] = time.monotonic() - started
        checkpoint()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["geocalib", "droid"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--request-a")
    parser.add_argument("--request-b")
    parser.add_argument("--model-python", default=sys.executable)
    parser.add_argument("--output")
    parser.add_argument("--peak-gb", type=float, default=64)
    parser.add_argument("--timeout-s", type=float, default=6600)
    parser.add_argument("--diagnostic-seed", type=int, help="仅独立质量验证固定随机源；生产桥接不改")
    parser.add_argument("--prepare-only", action="store_true", help="只校验输入并写准备记录，不查询或启动 GPU")
    parser.add_argument("--bridge-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--serve-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--request", help=argparse.SUPPRESS)
    parser.add_argument("--response", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.diagnostic_seed is not None and not 0 <= args.diagnostic_seed < 2**32 - 1:
        parser.error("诊断种子必须位于 [0, 2**32-2]")
    if args.bridge_child:
        bridge_child(args)
    else:
        if not all((args.request_a, args.request_b, args.output)):
            parser.error("需要 --request-a、--request-b 和 --output")
        benchmark(args)


if __name__ == "__main__":
    main()
