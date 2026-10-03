"""按有界会话批次展开 DAG，所有中间成功结果可跨进程复用。"""

from __future__ import annotations

import json
import os
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from .config import source_version
from .contracts import Session, Task
from .executor import make_executor
from .media import caption_windows
from .model_versions import freeze_model_versions
from .store import artifact, write_json


def run_pipeline(
    sessions: list[Session], config: dict[str, Any], root: str | Path, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    from .streaming import run_lock, run_streaming, validate_caption_inputs

    validate_caption_inputs(sessions, config)
    if config.get("long_video", {}).get("enabled"):
        from .long_video import run_long_video

        return run_long_video(sessions, config, Path(root).resolve(), progress)
    if config.get("scheduler") == "streaming":
        return run_streaming(sessions, config, Path(root).resolve(), progress)
    with run_lock(Path(root).resolve()):
        return _run_barrier(sessions, config, root, progress)


def _run_barrier(
    sessions: list[Session], config: dict[str, Any], root: str | Path, progress: Callable[[str], None]
) -> dict[str, Any]:
    started_at = time.time()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = deepcopy(config)
    config["stages"] = freeze_model_versions(config["stages"])
    config["_run_root"] = str(root)
    if config.get("task_key_version", 1) == 2:
        from .task_identity import semantic_config
        config["_logical_stage_config"] = {name: semantic_config(value) for name, value in config["stages"].items()}
    from .streaming import (
        CAPTION_STAGES,
        caption_gate_failure,
        embodied_enabled,
        make_caption_ready_gate,
        make_task,
    )
    embodied = embodied_enabled(config)
    caption_ready = make_caption_ready_gate()
    executor = make_executor(str(root), config)
    version = source_version()
    run_id = uuid.uuid4().hex
    summary: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started_at,
        "initialization_seconds": time.time() - started_at,
        "config": config,
        "code_version": version,
        "sessions": {},
        "caption_outputs": {},
        "task_count": 0,
        "cached_tasks": 0,
        "executed_video_hours": 0.0,
    }

    def persist() -> None:
        write_json(root / "runs" / f"{run_id}.json", summary)
        write_json(root / "latest-run.json", summary)

    def execute(tasks: list[Task]) -> list[dict[str, Any]]:
        if not tasks:
            return []
        # stereo 外部进程等可能有不同资源，按资源与 stage 分组。
        groups: dict[tuple[str, str], list[Task]] = {}
        for task in tasks:
            key = (task.stage, json.dumps(task.to_dict()["resources"], sort_keys=True))
            groups.setdefault(key, []).append(task)
        by_key: dict[str, Any] = {}
        for group in groups.values():
            progress(f"{group[0].stage}：{len(group)} 个任务")
            gate_deadline = float(os.environ.get("EGO_CAPTION_GATE_DEADLINE", time.time() + 900))
            while group[0].stage in CAPTION_STAGES and not caption_ready():
                if caption_gate_failure() or time.time() >= gate_deadline:
                    break
                time.sleep(0.1)
            results = (executor.map(group) if group[0].stage not in CAPTION_STAGES or caption_ready() else
                       [{"task_key": t.key, "session_id": t.session_id, "stage": t.stage,
                         "status": "failed", "error_type": "CaptionServiceUnavailable",
                         "error": caption_gate_failure() or "字幕服务未在截止时间前就绪"} for t in group])
            for result in results:
                by_key[result["task_key"]] = result
                summary["task_count"] += 1
                summary["cached_tasks"] += bool(result.get("cached"))
        return [{**by_key[task.key], "session_id": task.session_id, "stage": task.stage} for task in tasks]

    try:
        size = config["session_batch_size"]
        for offset in range(0, len(sessions), size):
            batch = sessions[offset : offset + size]
            context: dict[str, dict[str, Any]] = {}
            for session in batch:
                progress(f"校验内容指纹：{session.session_id}")
                for attempt in range(config["max_retries"] + 1):
                    try:
                        fingerprints = session.fingerprints()
                        break
                    except OSError as exc:
                        if attempt == config["max_retries"]:
                            summary["sessions"][session.session_id] = {
                                "session_id": session.session_id,
                                "stage": "fingerprint",
                                "status": "failed",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                            fingerprints = None
                        else:
                            time.sleep(config["retry_backoff_s"] * 2**attempt)
                if fingerprints is not None:
                    context[session.session_id] = {
                        "session": session.to_dict(),
                        "fingerprints": fingerprints,
                        "upstream": {},
                        "results": {},
                    }

            def make(session_id: str, stage: str, extra: dict[str, Any] | None = None) -> Task:
                return make_task(session_id, stage, context[session_id], config, version, extra)

            alive = list(context)
            caption_alive = []
            for stage in ("index", "calibration", "camera"):
                tasks = [make(session_id, stage) for session_id in alive]
                next_alive = []
                for task, result in zip(tasks, execute(tasks)):
                    sid = task.session_id
                    if result["status"] != "succeeded":
                        summary["sessions"][sid] = result
                        continue
                    context[sid]["upstream"][stage] = task.key
                    context[sid]["results"][stage] = result
                    context[sid][f"{stage}_path"] = artifact(result, stage)
                    if stage == "index":
                        context[sid]["index"] = json.loads(Path(context[sid]["index_path"]).read_text())
                    next_alive.append(sid)
                alive = next_alive
                if stage == "index":
                    caption_alive = list(alive)
                persist()
            hand_tasks = []
            for sid in alive:
                index = json.loads(Path(context[sid]["index_path"]).read_text())
                for start in range(0, index["frame_count"], config["hand_chunk_frames"]):
                    hand_tasks.append(
                        make(
                            sid,
                            "hands",
                            {
                                "frame_start": start,
                                "frame_end": min(start + config["hand_chunk_frames"], index["frame_count"]),
                            },
                        )
                    )
            hand_results = execute(hand_tasks)
            failed_hands: set[str] = set()
            for task, result in zip(hand_tasks, hand_results):
                sid = task.session_id
                if result["status"] != "succeeded":
                    failed_hands.add(sid)
                    summary["sessions"][sid] = result
                    continue
                context[sid].setdefault("hand_paths", []).append(artifact(result, "hands"))
                context[sid]["upstream"][f"hands_{task.inputs['frame_start']}"] = task.key
            alive = [sid for sid in alive if sid not in failed_hands]
            persist()
            if config["stages"].get("hand_temporal", {}).get("enabled", False):
                temporal_tasks = [make(sid, "hand_temporal") for sid in alive]
                next_alive = []
                for task, result in zip(temporal_tasks, execute(temporal_tasks)):
                    sid = task.session_id
                    if result["status"] != "succeeded":
                        summary["sessions"][sid] = result
                        continue
                    context[sid]["upstream"]["hand_temporal"] = task.key
                    context[sid]["hand_temporal_path"] = artifact(result, "hands")
                    context[sid]["hand_temporal_provenance_path"] = artifact(result, "provenance")
                    next_alive.append(sid)
                alive = next_alive
                persist()
            if embodied:
                plan_tasks = [make(sid, "caption_plan") for sid in caption_alive]
                planned = []
                for task, result in zip(plan_tasks, execute(plan_tasks)):
                    sid = task.session_id
                    if result["status"] != "succeeded":
                        summary["sessions"][sid] = result
                        continue
                    context[sid]["caption_plan_path"] = artifact(result, "caption_plan")
                    context[sid]["upstream"]["caption_plan"] = task.key
                    context[sid]["windows"] = json.loads(Path(context[sid]["caption_plan_path"]).read_text())["windows"]
                    planned.append(sid)
                caption_alive = planned
            else:
                caption_alive = list(alive)
            caption_tasks = []
            for sid in caption_alive:
                cfg = config["stages"]["caption"]
                index = json.loads(Path(context[sid]["index_path"]).read_text())
                if cfg["backend"] == "imported" and not embodied:
                    caption_tasks.append(make(sid, "caption"))
                else:
                    windows = (context[sid]["windows"] if embodied else caption_windows(
                        index, cfg["window_s"], cfg["overlap_s"], cfg["sample_fps"]))
                    for window in windows:
                        caption_tasks.append(
                            make(
                                sid,
                                "caption",
                                {
                                    "window": window,
                                    "frame_start": window["frame_start"],
                                    "frame_end": window["frame_end"],
                                },
                            )
                        )
            failed_captions: set[str] = set()
            for task, result in zip(caption_tasks, execute(caption_tasks)):
                sid = task.session_id
                if result["status"] != "succeeded":
                    failed_captions.add(sid)
                    summary["sessions"][sid] = result
                    continue
                context[sid].setdefault("caption_paths", []).append(artifact(result, "captions"))
                suffix = task.inputs.get("window", {}).get("window_id", "imported")
                context[sid]["upstream"][f"caption_{suffix}"] = task.key
            caption_alive = [sid for sid in caption_alive if sid not in failed_captions]
            if embodied:
                caption_exports = [make(sid, "caption_export") for sid in caption_alive]
                completed = []
                for task, result in zip(caption_exports, execute(caption_exports)):
                    sid = task.session_id
                    summary["caption_outputs"][sid] = result
                    if result["status"] != "succeeded":
                        summary["sessions"][sid] = result
                        continue
                    context[sid]["caption_export_path"] = artifact(result, "captions")
                    context[sid]["tasks_path"] = artifact(result, "tasks")
                    context[sid]["upstream"]["caption_export"] = task.key
                    completed.append(sid)
                caption_alive = completed
            alive = [sid for sid in alive if sid in caption_alive]
            persist()
            export_tasks = [make(sid, "export") for sid in alive]
            for task, result in zip(export_tasks, execute(export_tasks)):
                summary["sessions"][task.session_id] = result
                if result["status"] == "succeeded":
                    index = json.loads(Path(context[task.session_id]["index_path"]).read_text())
                    result["video_hours"] = index["duration_s"] / 3600
                    result["synthetic"] = "synthetic" in context[task.session_id]["session"].get("tags", [])
                    if not result.get("cached"):
                        summary["executed_video_hours"] += result["video_hours"]
            persist()
    finally:
        summary["finished_at"] = time.time()
        summary["wall_hours"] = (summary["finished_at"] - summary["started_at"]) / 3600
        summary["succeeded"] = sum(r["status"] == "succeeded" for r in summary["sessions"].values())
        summary["failed"] = len(sessions) - summary["succeeded"]
        try:
            persist()
        finally:
            executor.close()
    return summary
