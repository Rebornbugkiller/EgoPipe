"""算子执行、持久化和错误分类；不把依赖缺失降级成假预测。"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .cache import stage_local
from .contracts import Task, canonical_json, digest, file_digest
from .geometry import (
    HandTrack,
    export_57d,
    load_camera_track,
    load_hand_track,
    quality_summary,
    save_camera_track,
    save_hand_track,
    write_57d_parquet,
)
from .store import TaskStore, write_json


def _read(path: str) -> Any:
    return json.loads(Path(path).read_text())


def _caption_metrics(value: dict[str, Any]) -> dict[str, Any]:
    """只汇总本阶段实际调用；不把上游成本再计一次。"""
    costs = value.get("costs", {})
    result = {key: costs[key] for key in ("added_requests", "added_frames", "http_seconds", "wall_seconds")
              if key in costs}
    usages = [row["usage"] for row in costs.get("calls", []) if isinstance(row.get("usage"), dict)]
    counts = {key: [row[key] for row in usages if isinstance(row.get(key), (int, float))
                    and not isinstance(row[key], bool) and math.isfinite(row[key]) and row[key] >= 0]
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    result["token_usage"] = ({key: sum(values) if values else None for key, values in counts.items()}
                             if any(counts.values()) else None)
    result["needs_review"] = value.get("needs_review", False)
    return result


def _slice_extras(extras: dict[str, np.ndarray], start: int, end: int, size: int) -> dict[str, np.ndarray]:
    return {k: v[start:end] if v.ndim and v.shape[0] == size else v for k, v in extras.items()}


def concatenate_hands(paths: list[str]) -> HandTrack:
    tracks = [load_hand_track(path).validate() for path in paths]
    if not tracks:
        raise ValueError("没有手部片段")
    first = tracks[0]
    if any((x.scale_status, x.scale_id) != (first.scale_status, first.scale_id) for x in tracks):
        raise ValueError("手部批次的尺度契约不同")
    extra: dict[str, np.ndarray] = {}
    if any(set(t.extras) != set(first.extras) for t in tracks):
        raise ValueError("手部批次的中间产物字段不一致")
    for key, value in first.extras.items():
        values = [t.extras[key] for t in tracks]
        if all(v.ndim and v.shape[0] == len(t.timestamps_s) for v, t in zip(values, tracks)):
            extra[key] = np.concatenate(values)
        elif all(
            np.array_equal(value, v, equal_nan=True) if value.dtype.kind in "fc" else np.array_equal(value, v)
            for v in values
        ):
            extra[key] = value
        else:
            # 不丢弃每批不同的中间状态，也不把常量数组误解释成逐帧值。
            for i, v in enumerate(values):
                extra[f"chunk_{i:06d}/{key}"] = v
    return HandTrack(
        np.concatenate([t.timestamps_s for t in tracks]),
        np.concatenate([t.joints_camera for t in tracks]),
        np.concatenate([t.wrist_rotations_camera for t in tracks]),
        np.concatenate([t.valid for t in tracks]),
        np.concatenate([t.inferred for t in tracks]),
        first.scale_status,
        first.scale_id,
        extra,
    ).validate()


def _filter_hands(track: HandTrack, parameters: dict[str, Any] | None) -> tuple[HandTrack, dict[str, Any]]:
    from .hand_temporal import filter_hand_track, validate_temporal_config

    parameters = validate_temporal_config(parameters)
    started, cpu_started = time.perf_counter(), time.process_time()
    filtered = filter_hand_track(track, parameters).validate()
    timing = {
        "filter_wall_seconds": time.perf_counter() - started,
        "filter_cpu_seconds": time.process_time() - cpu_started,
    }
    if not np.array_equal(filtered.timestamps_s, track.timestamps_s):
        raise ValueError("时序处理改变了原始 PTS")
    if not np.array_equal(filtered.valid, track.valid) or not np.array_equal(
        filtered.inferred, track.inferred
    ):
        raise ValueError("时序处理改变了有效性或推断标记")
    if (filtered.scale_status, filtered.scale_id) != (track.scale_status, track.scale_id):
        raise ValueError("时序处理改变了尺度契约")
    return filtered, {
        **timing,
        "enabled": True,
        "parameters": parameters,
        "algorithm_version": str(filtered.extras["hand_temporal_version"].item()),
        "frame_count": len(track.timestamps_s),
        "timestamps_preserved": True,
        "validity_preserved": True,
        "is_ground_truth": False,
    }


def smooth_hands(
    hands_path: str | Path,
    output_dir: str | Path,
    config: dict[str, Any] | None = None,
    camera_path: str | Path | None = None,
) -> Path:
    """仅处理已有预测；独占新目录，最后才写成功标记，不覆盖原标签。"""
    from .config import source_version

    started, cpu_started = time.perf_counter(), time.process_time()
    hands_path = Path(hands_path).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请选择新目录：{output}")
    input_hashes = {"hands": file_digest(hands_path)}
    hands = load_hand_track(hands_path).validate()
    camera = None
    if camera_path is not None:
        camera_path = Path(camera_path).resolve()
        input_hashes["camera"] = file_digest(camera_path)
        camera = load_camera_track(camera_path).validate()
        if not np.array_equal(camera.timestamps_s, hands.timestamps_s):
            raise ValueError("相机和手部完整时间轴不一致")
    filtered, metadata = _filter_hands(hands, config)
    output.mkdir(parents=True, exist_ok=False)
    partial = output / ".partial"
    try:
        partial.mkdir()
        shutil.copyfile(hands_path, partial / "hands_raw.npz")
        save_hand_track(partial / "hands.npz", filtered)
        if file_digest(partial / "hands_raw.npz") != input_hashes["hands"]:
            raise ValueError("处理期间手部输入发生变化")
        if camera is not None:
            if file_digest(camera_path) != input_hashes["camera"]:
                raise ValueError("处理期间相机输入发生变化")
            data = export_57d(camera, filtered)
            np.savez_compressed(partial / "labels.npz", **data)
            write_57d_parquet(partial / "labels.parquet", data, metadata={"hand_temporal": metadata})
        provenance = {
            **metadata,
            "status": "succeeded",
            "code_version": source_version(),
            "source_hands": str(hands_path),
            "source_camera": str(camera_path) if camera_path is not None else None,
            "input_sha256": input_hashes,
            "output_sha256": {p.name: file_digest(p) for p in sorted(partial.iterdir())},
            "wall_seconds": time.perf_counter() - started,
            "cpu_seconds": time.process_time() - cpu_started,
            "hands": "hands.npz",
            "hands_raw": "hands_raw.npz",
            "note": "已有预测的独立 CPU 后处理；未调用 GPU 模型；平滑不等于精度提高。",
        }
        for path in partial.iterdir():
            path.rename(output / path.name)
        partial.rmdir()
        # 唯一的完整提交标志；中断后没有这个文件的目录不可当作成功结果。
        write_json(output / "provenance.json", provenance)
    except BaseException:
        shutil.rmtree(output)
        raise
    return output


class OperatorRunner:
    def __init__(self, root: str, execution_config: dict[str, Any]):
        self.store = TaskStore(root)
        self.config = execution_config
        self.backends: dict[str, Any] = {}
        self.index_cache: dict[str, Any] = {}
        self.local_paths: dict[tuple[str, str], str] = {}
        self.resident_pool = None
        self.initialization_lock = threading.RLock()

    def close(self) -> None:
        if self.resident_pool is not None:
            self.resident_pool.close()
        for backend in self.backends.values():
            if hasattr(backend, "close"):
                backend.close()
        self.backends.clear()

    def _resident(self):
        from .backends.resident import ResidentServicePool
        with self.initialization_lock:
            if self.resident_pool is None:
                policy = self.config.get("resident_policy", {})
                runtime = Path(policy.get("runtime_dir", self.store.root / "runtime" / f"worker-{os.getpid()}"))
                self.resident_pool = ResidentServicePool(runtime, policy)
            return self.resident_pool

    def preload(self, stages: list[str]) -> dict[str, Any]:
        loaded = {}
        for stage in stages:
            cfg = self.config["stages"][stage]
            if cfg.get("backend") != "resident_command":
                continue
            key = stage + "-" + digest(cfg)[:16]
            loaded[stage] = self._resident().preload(key, cfg, cfg["resources"].get("gpu_memory_gb", 0))
        snapshot = self._resident().snapshot()
        actual = {key.split("-", 1)[0] for key in snapshot["loaded_stages"]}
        return {"model_ready": set(stages).issubset(actual) and set(stages).issubset(loaded),
                "stages": loaded, "snapshot": snapshot, "pid": os.getpid()}

    def resident_stages(self) -> list[str]:
        """给槽调度器返回实际存活服务，驱逐后的模型不再被误判为已加载。"""
        if self.resident_pool is None:
            return []
        return sorted({key.split("-", 1)[0] for key in self.resident_pool.snapshot()["loaded_stages"]})

    def run(self, data: dict[str, Any], *, attempt_budget: dict[str, Any] | None = None) -> dict[str, Any]:
        from .attempt_budget import exhausted_result, remaining_attempts
        from .backends.common import SampleRejected, sample_failure_fields

        task = Task.from_dict(data)
        pending_failure = None
        retry_limit = self.config["max_retries"] + 1
        if attempt_budget is not None:
            # 至少进入一次锁以复查成功提交点；额度耗尽时不再 begin。
            retry_limit = max(1, min(retry_limit, remaining_attempts(self.store, task, attempt_budget)))
        for retry in range(retry_limit):
            attempt_id = None
            failure_record = None
            started = time.monotonic()
            try:
                with self.store.lock(task.key, self.config["lock_timeout_s"]):
                    existing = self.store.lookup(task.key)
                    if existing:
                        return {**existing, "cached": True}
                    if pending_failure is not None:
                        self.store.fail(task, *pending_failure)
                        pending_failure = None
                    rejected = self.store.lookup_rejection(task.key)
                    if rejected is not None:
                        return rejected
                    if attempt_budget is not None and remaining_attempts(self.store, task, attempt_budget) == 0:
                        return exhausted_result(self.store, task, attempt_budget,
                                                RuntimeError("本轮提交的有限重试额度已耗尽"))
                    attempt_id, output = self.store.begin(task)
                    started = time.monotonic()
                    try:
                        artifacts, metrics = self._execute(task, output)
                        result = self.store.commit(
                            task, attempt_id, artifacts, time.monotonic() - started, metrics
                        )
                        return {**result, "cached": False}
                    except Exception as exc:
                        # 失败日志也是 IO；写日志失败不能覆盖原错误或绕过任务重试。
                        failed_elapsed = time.monotonic() - started
                        try:
                            failure_record = self.store.fail(task, attempt_id, exc, failed_elapsed)
                        except Exception:
                            pending_failure = (attempt_id, exc, failed_elapsed)
                            failure_record = None
                        raise
            except Exception as exc:
                # 包括加锁、缓存读取、begin 和 commit；每次重试先检查成功提交点。
                permanent = isinstance(exc, (ValueError, TypeError, ImportError, FileNotFoundError, SampleRejected))
                if permanent or retry == retry_limit - 1:
                    if failure_record:
                        return {
                            **failure_record,
                            "task_key": task.key,
                            "status": "failed",
                            "cached": False,
                            "session_id": task.session_id,
                            "stage": task.stage,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    if attempt_budget is not None:
                        result = {"task_key": task.key, "task": task.to_dict(), "status": "failed",
                                  "cached": False, "session_id": task.session_id, "stage": task.stage,
                                  "error_type": type(exc).__name__, "error": str(exc),
                                  **sample_failure_fields(exc)}
                        try:
                            with self.store.lock(task.key, self.config["lock_timeout_s"]):
                                existing = self.store.lookup(task.key)
                                if existing:
                                    return {**existing, "cached": True}
                                if remaining_attempts(self.store, task, attempt_budget) == 0:
                                    return exhausted_result(self.store, task, attempt_budget, exc)
                                if attempt_id is None:
                                    attempt_id, _ = self.store.begin(task)
                                # 已有尝试只补写日志；持锁时不能调用会再次加锁的 record_failure。
                                record = self.store.fail(task, attempt_id, exc, time.monotonic() - started)
                                return {**record, **result}
                        except Exception as persistence_error:
                            result["persistence_error"] = (
                                f"失败记录未能持久化：{type(persistence_error).__name__}: {persistence_error}"
                            )
                            return result
                    return self.store.record_failure(task, exc, time.monotonic() - started)
                time.sleep(self.config["retry_backoff_s"] * 2**retry)
        raise AssertionError("不可达")

    def _local_video(self, source: str, fingerprint: str) -> str:
        key = (source, fingerprint)
        with self.initialization_lock:
            cached = self.local_paths.get(key)
            if cached is not None and Path(cached).is_file():
                return cached
            # 同源只做一次本地准备；不同源的慢复制不持有总初始化锁。
            if not hasattr(self, "_video_locks"):
                self._video_locks = {}
            lock = self._video_locks.setdefault(key, threading.Lock())
        with lock:
            with self.initialization_lock:
                cached = self.local_paths.get(key)
                if cached is not None and not Path(cached).is_file():
                    self.local_paths.pop(key, None)
                    cached = None
            if cached is None:
                cached = stage_local(source, fingerprint, self.config.get("cache_dir"))
                with self.initialization_lock:
                    cached = self.local_paths.setdefault(key, cached)
            return cached

    def _video(self, task: Task) -> str:
        return self._local_video(task.inputs["session"]["video_path"],
                                 task.inputs["fingerprints"]["video_path"])

    def _index(self, task: Task) -> dict[str, Any]:
        path = task.inputs["index_path"]
        with self.initialization_lock:
            existing = self.index_cache.get(path)
        if existing is not None:
            return existing
        loaded = _read(path)
        with self.initialization_lock:
            if path not in self.index_cache:
                if len(self.index_cache) >= 4:
                    self.index_cache.pop(next(iter(self.index_cache)))
                self.index_cache[path] = loaded
            return self.index_cache[path]

    def _request(self, task: Task, output: Path) -> dict[str, Any]:
        session = task.inputs["session"]
        index = self._index(task)
        if task.stage == "caption_export" and task.inputs.get("source_index_path"):
            index = _read(task.inputs["source_index_path"])
        start, end = task.inputs.get("frame_start", 0), task.inputs.get("frame_end", index["frame_count"])
        request = {
            **session,
            "video_path": self._video(task),
            "output_dir": str(output),
            "timestamps_s": index["timestamps_s"][start:end],
            "full_timestamps_s": index["timestamps_s"],
            "frame_start": start,
            "frame_end": end,
            "video_index": index,
            "task_type": task.stage,
            "calibration": _read(task.inputs["calibration_path"])
            if task.inputs.get("calibration_path")
            else None,
        }
        if "window" in task.inputs:
            request["window"] = task.inputs["window"]
        for key in ("caption_plan_path", "caption_paths", "caption_clip", "caption_context_failures"):
            if key in task.inputs:
                request[key] = task.inputs[key]
        if task.stage in {"caption_plan", "caption", "caption_export"}:
            request["source_fingerprints"] = task.inputs.get("fingerprints", {})
            request["source_fingerprint"] = task.inputs.get("fingerprints", {}).get("video_path")
            request["checkpoint_dir"] = str(self.store.directory(task.key) / "checkpoints")
            request["seam_checkpoint_dir"] = str(self.store.root / "caption-seams" /
                                                  task.upstream.get("caption_plan", task.key))
        if session.get("clip"):
            request["source_frame_offset"] = (0 if task.stage == "caption_export"
                and task.inputs.get("source_index_path") else session["clip"]["frame_start"])
        if session.get("right_video_path"):
            source = session["right_video_path"]
            fp = task.inputs["fingerprints"]["right_video_path"]
            request["right_video_path"] = self._local_video(source, fp)
        return request

    def _execute(self, task: Task, output: Path) -> tuple[dict[str, str], dict[str, Any]]:
        from .media import index_video

        stage, cfg = task.stage, task.config
        session = task.inputs["session"]
        if stage == "index":
            if cfg.get("backend") == "virtual":
                from .video_segments import segment_index

                index = segment_index(_read(task.inputs["source_index_path"]), session["clip"])
                write_json(output / "index.json", index)
                return {"index": str(output / "index.json")}, {
                    "frame_count": index["frame_count"], "virtual": True, "decoded_frames": 0,
                }
            from .decoding import validate_decoder_threads

            decoder_threads = validate_decoder_threads(cfg.get("decoder_threads", 0))
            prepare_started = time.perf_counter()
            video = self._video(task)
            prepare_seconds = time.perf_counter() - prepare_started
            decode_started = time.perf_counter()
            index_options = {"decoder_threads": decoder_threads} if decoder_threads else {}
            if cfg.get("motion_precheck"):
                index_options["motion_precheck"] = cfg["motion_precheck"]
            index = index_video(video, **index_options)
            index["video_path"] = session["video_path"]
            if session.get("right_video_path"):
                right = (index_video(session["right_video_path"], decoder_threads=decoder_threads)
                         if decoder_threads else index_video(session["right_video_path"]))
                index["right"] = {k: right[k] for k in ("timestamps_s", "frame_count", "width", "height")}
            decode_seconds = time.perf_counter() - decode_started
            path = output / "index.json"
            write_started = time.perf_counter()
            write_json(path, index)
            return {"index": str(path)}, {
                "video_hours": index["duration_s"] / 3600,
                "frame_count": index["frame_count"],
                "decoder_threads": decoder_threads,
                "decoder_thread_type": "AUTO" if decoder_threads else "default",
                "input_prepare_wall_s": prepare_seconds,
                "index_decode_wall_s": decode_seconds,
                "write_wall_s": time.perf_counter() - write_started,
            }
        if stage == "export":
            return self._export(task, output)
        if stage == "hand_temporal":
            # 全会话纯 CPU 后处理，不能进入 _request 搬视频或初始化模型。
            if cfg.get("backend") != "temporal":
                raise ValueError("手部时序算子需要 temporal 后端")
            raw = concatenate_hands(task.inputs["hand_paths"])
            if not np.array_equal(raw.timestamps_s, self._index(task)["timestamps_s"]):
                raise ValueError("时序输入没有覆盖原始完整时间轴")
            filtered, metrics = _filter_hands(raw, cfg.get("parameters"))
            save_hand_track(output / "hands_raw.npz", raw)
            save_hand_track(output / "hands.npz", filtered)
            write_json(
                output / "provenance.json",
                {
                    **metrics,
                    "code_version": task.code_version,
                    "upstream": task.upstream,
                    "input_sha256": {p: file_digest(p) for p in task.inputs["hand_paths"]},
                    "output_sha256": {
                        name: file_digest(output / name) for name in ("hands_raw.npz", "hands.npz")
                    },
                },
            )
            return {
                "hands": str(output / "hands.npz"),
                "hands_raw": str(output / "hands_raw.npz"),
                "provenance": str(output / "provenance.json"),
            }, metrics
        request = self._request(task, output)
        name = cfg["backend"]
        if stage in {"caption_plan", "caption_export"}:
            from .embodied_caption import CaptionPlanner, export_embodied, is_embodied

            if name != "vllm" or not is_embodied(cfg):
                raise ValueError("语义字幕阶段需要 embodied_v2/vllm 配置")
            if stage == "caption_export":
                artifacts = export_embodied(request, cfg)
                return artifacts, {"backend": name, **_caption_metrics(_read(artifacts["captions"]))}
            planner = CaptionPlanner(cfg)
            artifacts = planner.run(request)
            return artifacts, {"backend": name, **_caption_metrics(_read(artifacts["caption_plan"]))}
        if stage == "calibration" and session.get("calibration_path"):
            calibration = _read(session["calibration_path"])
            from .validation import validate_calibration

            validate_calibration(
                calibration,
                self._index(task),
                bool(session.get("right_video_path")),
                bool(session.get("imu_path")),
            )
            # 外部文件也可能来自估计器，不能把“用户提供文件”改写成测量标定。
            calibration.setdefault("source", "provided")
            calibration["ingestion"] = "provided_file"
            path = output / "calibration.json"
            write_json(path, calibration)
            return {"calibration": str(path)}, {"source": "provided"}
        if name == "provided":
            raise ValueError("缺少 calibration_path；请提供内参或配置 GeoCalib")
        if name == "imported":
            return self._import(task, request, output), {"source": "imported"}
        metrics: dict[str, Any] = {"backend": name}
        key = stage + ":" + canonical_json(cfg)
        if name == "resident_command":
            service_key = stage + "-" + digest(cfg)[:16]
            artifacts, resident_metrics = self._resident().run(
                service_key, cfg, request, task.resources.gpu_memory_gb
            )
            metrics.update(resident_metrics)
        elif key not in self.backends:
            if stage == "caption" and name == "vllm":
                from .caption import VLLMCaptioner
                from .embodied_caption import EmbodiedCaptioner, is_embodied

                self.backends[key] = (EmbodiedCaptioner(cfg) if is_embodied(cfg) else VLLMCaptioner(cfg))
            else:
                from .backends import get_backend

                self.backends[key] = get_backend(name, cfg)
        if name != "resident_command":
            backend = self.backends[key]
            artifacts = backend.run(request)
            metrics.update(getattr(backend, "last_metrics", {}))
            if stage == "caption" and cfg.get("mode") == "embodied_v2":
                metrics.update(_caption_metrics(_read(artifacts["captions"])))
        if stage == "camera":
            track = load_camera_track(artifacts["camera"]).validate()
            if not np.array_equal(track.timestamps_s, request["timestamps_s"]):
                raise ValueError("相机输出时间轴与原始 PTS 不一致")
        elif stage == "hands":
            track = load_hand_track(artifacts["hands"]).validate()
            if not np.array_equal(track.timestamps_s, request["timestamps_s"]):
                raise ValueError("手部输出时间轴与原始 PTS 不一致")
        elif stage == "calibration":
            from .validation import validate_calibration

            validate_calibration(
                _read(artifacts["calibration"]),
                self._index(task),
                bool(session.get("right_video_path")),
                bool(session.get("imu_path")),
            )
        return artifacts, metrics

    def _import(self, task: Task, request: dict[str, Any], output: Path) -> dict[str, str]:
        from .caption import parse_caption_response

        stage = task.stage
        source = task.inputs["session"].get(f"imported_{'captions' if stage == 'caption' else stage}_path")
        if not source:
            raise ValueError(f"{stage} 使用 imported，但清单未提供对应文件")
        if stage == "camera":
            track = load_camera_track(source).validate()
            if request.get("clip"):
                start, end = request["clip"]["frame_start"], request["clip"]["frame_end"]
                track = replace(track, timestamps_s=track.timestamps_s[start:end],
                    positions=track.positions[start:end], rotations=track.rotations[start:end],
                    valid=track.valid[start:end], segment_ids=track.segment_ids[start:end],
                    extras=_slice_extras(track.extras, start, end, len(track.timestamps_s)))
                if not np.array_equal(track.timestamps_s, request["timestamps_s"]):
                    raise ValueError("导入的相机片段时间轴与源区间不一致")
                return {"camera": str(save_camera_track(output / "camera.npz", track))}
            if not np.array_equal(track.timestamps_s, request["timestamps_s"]):
                raise ValueError("导入的相机时间轴与视频不一致")
            path = output / "camera.npz"
            shutil.copyfile(source, path)
            return {"camera": str(path)}
        if stage == "hands":
            hands = load_hand_track(source).validate()
            offset = request.get("source_frame_offset", 0)
            full = (hands.timestamps_s[offset:request["clip"]["frame_end"]]
                    if request.get("clip") else hands.timestamps_s)
            if not np.array_equal(full, request["full_timestamps_s"]):
                raise ValueError("导入的手部时间轴与视频不一致")
            start, end = offset + request["frame_start"], offset + request["frame_end"]
            sliced = replace(
                hands,
                timestamps_s=hands.timestamps_s[start:end],
                joints_camera=hands.joints_camera[start:end],
                wrist_rotations_camera=hands.wrist_rotations_camera[start:end],
                valid=hands.valid[start:end],
                inferred=hands.inferred[start:end],
                extras=_slice_extras(hands.extras, start, end, len(hands.timestamps_s)),
            )
            path = save_hand_track(output / "hands.npz", sliced)
            return {"hands": str(path)}
        if stage == "caption":
            value = _read(source)
            index = self._index(task)
            if isinstance(value, dict) and value.get("schema_version") == "embodied.caption.v2":
                from .embodied_caption import validate_embodied_document

                parsed = validate_embodied_document(value, require_coverage=True,
                    start_s=index["start_s"], end_s=index["end_s"])
                path = output / "captions.json"
                write_json(path, parsed)
                return {"captions": str(path)}
            # 导入格式采用视频绝对 PTS。先转成窗口相对时间再复用严格校验。
            segments = value.get("segments", value) if isinstance(value, dict) else value
            relative = [
                {**s, "start_s": s["start_s"] - index["start_s"], "end_s": s["end_s"] - index["start_s"]}
                for s in segments
            ]
            parsed = parse_caption_response(
                json.dumps({"segments": relative}), index["start_s"], index["end_s"]
            )
            path = output / "captions.json"
            write_json(path, parsed)
            return {"captions": str(path)}
        raise ValueError(f"不支持的导入算子：{stage}")

    def _export(self, task: Task, output: Path) -> tuple[dict[str, str], dict[str, Any]]:
        from .caption import merge_captions

        camera = load_camera_track(task.inputs["camera_path"]).validate()
        raw_hands = concatenate_hands(task.inputs["hand_paths"])
        temporal_path = task.inputs.get("hand_temporal_path")
        hands = load_hand_track(temporal_path).validate() if temporal_path else raw_hands
        index = self._index(task)
        if not np.array_equal(camera.timestamps_s, index["timestamps_s"]):
            raise ValueError("相机标签没有覆盖原始完整时间轴")
        if not np.array_equal(raw_hands.timestamps_s, index["timestamps_s"]):
            raise ValueError("原始手部标签没有覆盖原始完整时间轴")
        if not np.array_equal(hands.timestamps_s, index["timestamps_s"]):
            raise ValueError("手部标签没有覆盖原始完整时间轴")
        temporal_metadata = (
            _read(task.inputs["hand_temporal_provenance_path"]) if temporal_path else {"enabled": False}
        )
        data = export_57d(camera, hands)
        clip = task.inputs["session"].get("clip")
        if clip:
            data["source_frame_indices"] = np.arange(clip["frame_start"], clip["frame_end"], dtype=np.int64)
            data["clip_id"] = np.array(clip["clip_id"])
            data["source_id"] = np.array(clip["source_id"])
            data["coordinate_scope"] = np.array("independent_clip")
        labels = output / "labels.npz"
        np.savez_compressed(labels, **data)
        parquet = write_57d_parquet(
            output / "labels.parquet",
            data,
            metadata={
                "session_id": task.session_id,
                "upstream": task.upstream,
                "code_version": task.code_version,
                **({"clip": clip} if clip else {}),
            },
        )
        hand_path = save_hand_track(output / "hands.npz", hands)
        extra_artifacts = {}
        if temporal_path:
            extra_artifacts["hands_raw"] = str(save_hand_track(output / "hands_raw.npz", raw_hands))
        if task.inputs.get("caption_export_path"):
            captions = str(output / "captions.json")
            shutil.copyfile(task.inputs["caption_export_path"], captions)
        else:
            captions = merge_captions(task.inputs["caption_paths"], output / "captions.json",
                                      **({"source_id": clip["source_id"]} if clip else {}))
        if clip:
            from .long_video import project_captions

            write_json(captions, project_captions(_read(captions), clip))
        caption_value = _read(captions)
        if task.inputs.get("caption_plan_path") and "tasks" not in caption_value:
            plan = _read(task.inputs["caption_plan_path"])
            caption_value.update({key: plan[key] for key in (
                "tasks", "task_description_zh", "task_description_en")})
            write_json(captions, caption_value)
        if "tasks" in caption_value:
            task_document = {
                "schema_version": "embodied.tasks.v1",
                "time_reference": "source_pts_seconds",
                "tasks": caption_value["tasks"],
                "task_description_zh": caption_value.get("task_description_zh", ""),
                "task_description_en": caption_value.get("task_description_en", ""),
            }
            if clip:
                task_document["clip"] = clip
            write_json(output / "tasks.json", task_document)
            extra_artifacts["tasks"] = str(output / "tasks.json")
        quality = quality_summary(camera, hands)
        quality["synthetic"] = "synthetic" in task.inputs["session"].get("tags", [])
        quality["scale_grade"] = (
            "measured"
            if bool(data["scale_compatible"]) and camera.scale_status == "metric_calibrated"
            else "estimated"
            if bool(data["scale_compatible"])
            else "independent_scales"
        )
        quality["is_ground_truth"] = False
        write_json(output / "quality.json", quality)
        write_json(
            output / "provenance.json",
            {
                "session": task.inputs["session"],
                "input_fingerprints": task.inputs["fingerprints"],
                "upstream": task.upstream,
                "code_version": task.code_version,
                "calibration": _read(task.inputs["calibration_path"]),
                "frame_count": len(camera.timestamps_s),
                "video_hours": index["duration_s"] / 3600,
                "stage_configs": task.config,
                "hand_temporal": temporal_metadata,
                "exported_hand_variant": "filtered" if temporal_path else "raw",
            },
        )
        return {
            "labels": str(labels),
            "parquet": str(parquet),
            "hands": str(hand_path),
            "captions": captions,
            "quality": str(output / "quality.json"),
            "provenance": str(output / "provenance.json"),
            **extra_artifacts,
        }, quality
