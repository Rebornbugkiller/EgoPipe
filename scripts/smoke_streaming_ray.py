#!/usr/bin/env python3
"""真实 Ray、零 GPU 的流式贯通检查；合成数据只能验工程，不能计吞吐。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

# 命令行入口在 NumPy/PyAV/Ray 导入前限制原生线程并隐藏 GPU。
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

import ego_pipeline
import ego_pipeline.async_executor as executor_module
from ego_pipeline.config import load_config, source_version
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.geometry import load_hand_track
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import artifact, write_json


def _gate(path: Path, timeout_s: float) -> None:
    until = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() >= until:
            raise TimeoutError(f"工程事件未发生：{path.name}")
        time.sleep(0.01)


class ObservedRunner(OperatorRunner):
    """只替换合成 caption 和人为等待；仍走真实算子、账本、时序与导出。"""

    def _execute(self, task, output):
        options = self.config["resident_policy"]["smoke"]
        events, gates = Path(options["events"]), Path(options["gates"])
        events.mkdir(parents=True, exist_ok=True)
        gates.mkdir(parents=True, exist_ok=True)
        observed = {"task_key": task.key, "session": task.session_id, "stage": task.stage,
                    "frame_start": task.inputs.get("frame_start"), "pid": os.getpid(),
                    "started_at": time.time(), "synthetic": True}
        unordered = options["unordered"]
        start = task.inputs.get("frame_start", 0)
        try:
            if unordered and task.session_id == "slow" and task.stage == "camera":
                (gates / "slow-camera-started").touch()
                _gate(gates / "fast-exported", options["gate_timeout_s"])
            if unordered and task.session_id == "fast" and task.stage == "hands" and start == 0:
                _gate(gates / "fast-later-hand", options["gate_timeout_s"])
            if unordered and task.session_id == "fast" and task.stage == "caption" and start == 0:
                _gate(gates / "fast-later-caption", options["gate_timeout_s"])
            if unordered and task.session_id == "fast" and task.stage == "caption" and start > 0:
                _gate(gates / "slow-camera-started", options["gate_timeout_s"])
            if task.stage == "hand_temporal":
                tracks = [load_hand_track(path) for path in task.inputs["hand_paths"]]
                pts = np.concatenate([track.timestamps_s for track in tracks])
                assert len(pts) == 60 and np.all(np.diff(pts) > 0), "去抖没有收到完整有序轨迹"
                observed["temporal_input_frames"] = len(pts)
            if task.stage == "caption":
                window = task.inputs["window"]
                path = output / "captions.json"
                write_json(path, {"schema_version": "0.1.0", "time_reference": "source_pts_seconds",
                    "window": window,
                    "boundary_ambiguous": False, "segments": [{
                        "start_s": window["start_s"], "end_s": window["end_s"], "hand": "both",
                        "action": "synthetic", "object": "synthetic", "caption": "合成工程测试片段"}]})
                result = {"captions": str(path)}, {"synthetic": True}
            else:
                result = super()._execute(task, output)
            observed["finished_at"] = time.time()
            if task.session_id == "fast":
                marker = None
                if task.stage == "hands" and start > 0:
                    marker = "fast-later-hand"
                elif task.stage == "caption" and start > 0:
                    marker = "fast-later-caption"
                if marker:
                    (gates / marker).touch()
            return result
        finally:
            observed.setdefault("finished_at", time.time())
            write_json(events / f"{task.key}-{output.parent.name}.json", observed)


class ObservedSlotRunner(executor_module._SlotRunner):
    def __init__(self, root, config, slot_id):
        super().__init__(root, config, slot_id)
        self.runner = ObservedRunner(root, self.runner.config)


def smoke_config(root: Path, *, real_ray: bool, unordered: bool) -> dict[str, Any]:
    config = load_config()
    config.update(scheduler="streaming", executor="ray" if real_ray else "local", max_retries=0,
                  retry_backoff_s=0, hand_chunk_frames=10)
    config["streaming"].update(active_sessions=2, in_flight=7, geometry_slots=1, caption_slots=2,
                               cpu_slots=4, fingerprint_slots=1, cpu_budget=7, deadline_after_s=90)
    config["stages"]["hand_temporal"]["enabled"] = True
    config["stages"]["caption"].update(backend="smoke_synthetic", window_s=0.6, overlap_s=0.2)
    for stage in config["stages"].values():
        stage["resources"] = {"cpus": 1, "gpus": 0, "memory_gb": 0.1}
    config["resident_policy"]["smoke"] = {
        "events": str(root / "observations"), "gates": str(root / "gates"),
        "unordered": unordered, "gate_timeout_s": 45 if real_ray else 5,
    }
    return config


def _events(root: Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in sorted((root / "observations").glob("*.json"))]


def audit_order(events: list[dict[str, Any]]) -> dict[str, bool]:
    def find(session, stage):
        return [row for row in events if row["session"] == session and row["stage"] == stage]

    fast_export, slow_camera = find("fast", "export")[0], find("slow", "camera")[0]
    checks = {"fast_export_before_slow_camera": fast_export["finished_at"] < slow_camera["finished_at"],
              "caption_geometry_overlap": any(row["started_at"] < slow_camera["finished_at"]
                  and row["finished_at"] > slow_camera["started_at"] for row in find("fast", "caption"))}
    for stage in ("hands", "caption"):
        rows = find("fast", stage)
        first = next(row for row in rows if row["frame_start"] == 0)
        checks[f"{stage}_out_of_order"] = any(row["frame_start"] > 0 and
                                               row["finished_at"] < first["finished_at"] for row in rows)
    checks["whole_session_temporal"] = all(row.get("temporal_input_frames") == 60
                                           for row in events if row["stage"] == "hand_temporal")
    assert all(checks.values()), checks
    return checks


def audit_capacity(path: Path, config: dict[str, Any]) -> dict[str, Any]:
    pending, peak, peak_by_kind = {}, 0, {"cpu": 0, "caption": 0, "geometry": 0}
    options = config["streaming"]
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "submitted":
            pending[row["task_key"]] = row["slot"].split("-", 1)[0]
            peak = max(peak, len(pending))
            assert row["cpu_reserved"] + options["fingerprint_slots"] <= options["cpu_budget"]
            for kind in peak_by_kind:
                count = list(pending.values()).count(kind)
                peak_by_kind[kind] = max(peak_by_kind[kind], count)
                assert count <= options[f"{kind}_slots"]
        elif row["event"] == "completed":
            pending.pop(row["task_key"])
    assert not pending and peak <= options["in_flight"] and peak_by_kind["geometry"] == 0
    return {"max_in_flight_tasks": peak, "max_by_kind": peak_by_kind,
            "cpu_budget_including_fingerprint": options["cpu_budget"]}


def compare_outputs(left: dict[str, Any], right: dict[str, Any]) -> dict[str, bool]:
    def without_output_paths(value):
        if isinstance(value, dict):
            return {key: without_output_paths(item) for key, item in value.items() if key != "path"}
        if isinstance(value, list):
            return [without_output_paths(item) for item in value]
        return value

    comparisons = {}
    for sid in ("slow", "fast"):
        a, b = left["sessions"][sid], right["sessions"][sid]
        with np.load(artifact(a, "labels")) as aa, np.load(artifact(b, "labels")) as bb:
            assert set(aa.files) == set(bb.files)
            for key in aa.files:
                if aa[key].dtype.kind in "fc":
                    assert np.array_equal(aa[key], bb[key], equal_nan=True), (sid, key)
                else:
                    assert np.array_equal(aa[key], bb[key]), (sid, key)
            assert aa["features_57d"].shape == (60, 57)
        # 两个独立输出根的产物路径必然不同；保留窗口顺序和全部标注字段逐项比较。
        assert without_output_paths(json.loads(Path(artifact(a, "captions")).read_text())) == without_output_paths(
            json.loads(Path(artifact(b, "captions")).read_text()))
        comparisons[sid] = True
    return comparisons


def run_smoke(root: Path, *, real_ray: bool = True, ray_temp_root: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    original_slot = executor_module._SlotRunner
    ray = None
    by_value_module = None
    started = time.time()
    try:
        if real_ray:
            if sys.platform != "linux":
                raise RuntimeError("这个真实 Ray 检查只在 Linux core 环境运行")
            import ray as ray_module

            ray = ray_module
            if ray.is_initialized():
                raise RuntimeError("拒绝复用未知 Ray 实例")
            # 测试脚本不作为包安装到 Worker；按值序列化观测类，生产包仍从冻结 src 导入。
            by_value_module = sys.modules[__name__]
            ray.cloudpickle.register_pickle_by_value(by_value_module)
            source_root = Path(ego_pipeline.__file__).resolve().parent.parent
            package_root = Path(__file__).resolve().parents[1]
            python_paths = list(dict.fromkeys([str(source_root), str(package_root),
                *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]))
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            ray.init(address="local", num_cpus=7, num_gpus=0, include_dashboard=False,
                     object_store_memory=100 * 1024**2, _temp_dir=str(ray_temp_root or root / "ray"),
                     runtime_env={"env_vars": {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                         "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                         "PYTHONPATH": os.pathsep.join(python_paths)}})
            assert ray.cluster_resources().get("GPU", 0) == 0
        executor_module._SlotRunner = ObservedSlotRunner
        manifest = generate_demo(root / "input", seconds=2, fps=30)
        source = read_sessions(manifest)[0]
        sessions = [replace(source, session_id=sid) for sid in ("slow", "fast")]
        unordered_root, ordered_root = root / "unordered", root / "ordered"
        config = smoke_config(unordered_root, real_ray=real_ray, unordered=True)

        def committed(message):
            if message == "已导出：fast":
                (unordered_root / "gates" / "fast-exported").touch()

        first = run_pipeline(sessions, config, unordered_root, committed)
        assert first["succeeded"] == 2 and first["cached_tasks"] == 0
        assert first["peak_active_sessions"] <= 2 and first["peak_in_flight"] <= config["streaming"]["in_flight"]
        observations = _events(unordered_root)
        order_checks = audit_order(observations)
        slow_camera = next(row for row in observations if row["session"] == "slow" and row["stage"] == "camera")
        order_checks["fast_commit_before_slow_camera"] = first["sessions"]["fast"]["finished_at"] < slow_camera["finished_at"]
        assert order_checks["fast_commit_before_slow_camera"]
        capacities = audit_capacity(unordered_root / "runtime" / "executor-events.jsonl", config)
        if real_ray:
            assert len({row["pid"] for row in observations}) >= 2, "没有观察到多个真实 Worker 进程"
        resumed = run_pipeline(sessions, config, unordered_root, lambda _: None)
        assert resumed["succeeded"] == 2 and resumed["cached_tasks"] == resumed["task_count"]
        assert _events(unordered_root) == observations, "缓存恢复仍然调用了算子"
        ordered_config = smoke_config(ordered_root, real_ray=real_ray, unordered=False)
        ordered_config["streaming"].update(cpu_slots=1, caption_slots=1, in_flight=2)
        ordered = run_pipeline(sessions, ordered_config, ordered_root, lambda _: None)
        assert ordered["succeeded"] == 2
        comparisons = compare_outputs(first, ordered)
        result = {"status": "passed", "real_ray": real_ray, "synthetic": True, "performance_eligible": False,
                  "code_version": source_version(), "package_path": str(Path(ego_pipeline.__file__).resolve()),
                  "elapsed_s": time.time() - started, "gpu_count": 0, "checks": order_checks,
                  "capacity": capacities, "outputs_identical": comparisons,
                  "all_successes_reused": True, "first_task_count": first["task_count"],
                  "ray_version": ray.__version__ if ray else None,
                  "limitations": ["不运行真实模型，不验证 CUDA/显存/模型常驻", "几何阶段用 CPU 槽，不覆盖七卡资源分配",
                                  "数据和 caption 均为合成，不能计入性能或质量产出"]}
        write_json(root / "SMOKE-RESULT.json", result)
        return result
    except BaseException as exc:
        write_json(root / "SMOKE-RESULT.json", {"status": "failed", "real_ray": real_ray,
            "synthetic": True, "performance_eligible": False, "gpu_count": 0,
            "error_type": type(exc).__name__, "error": str(exc), "elapsed_s": time.time() - started})
        raise
    finally:
        executor_module._SlotRunner = original_slot
        if ray is not None:
            ray.shutdown()
            if by_value_module is not None:
                ray.cloudpickle.unregister_pickle_by_value(by_value_module)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="全新输出目录，不能复用")
    parser.add_argument("--ray-temp-root", required=True, type=Path, help="数据盘独立短路径")
    parser.add_argument("--expected-source-root", required=True, type=Path)
    parser.add_argument("--timeout-s", type=int, default=150)
    args = parser.parse_args()
    actual = Path(ego_pipeline.__file__).resolve().parent.parent
    if actual != args.expected_source_root.resolve():
        raise RuntimeError(f"导入源码不匹配：{actual}")
    if not 1 <= args.timeout_s <= 600:
        raise ValueError("timeout-s 必须在 1 至 600 秒之间")

    def deadline(*_):
        raise TimeoutError("CPU-only Ray smoke 达到硬时限")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.timeout_s)
    try:
        result = run_smoke(args.output, ray_temp_root=args.ray_temp_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
