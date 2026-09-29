"""按有界会话批次展开 DAG，所有中间成功结果可跨进程复用。"""

from __future__ import annotations

import json
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from .config import source_version
from .contracts import Resources, Session, Task
from .executor import make_executor
from .media import caption_windows
from .model_versions import freeze_model_versions
from .store import artifact, write_json


def run_pipeline(
    sessions: list[Session], config: dict[str, Any], root: str | Path, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    from .streaming import run_lock, run_streaming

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
            for result in executor.map(group):
                by_key[result["task_key"]] = result
                summary["task_count"] += 1
                summary["cached_tasks"] += bool(result.get("cached"))
        return [by_key[task.key] for task in tasks]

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
                current = context[session_id]
                if stage == "index":
                    cfg = {"backend": "pyav", "resources": {"cpus": 1, "gpus": 0}}
                    if config.get("index_decoder_threads", 0):
                        cfg["decoder_threads"] = config["index_decoder_threads"]
                elif stage == "export":
                    cfg = config["stages"]
                else:
                    cfg = dict(config["stages"][stage])
                    if (
                        stage == "camera"
                        and current["session"].get("right_video_path")
                        and cfg["backend"] != "imported"
                    ):
                        cfg = cfg.get("stereo", {"backend": "unsupported_stereo", "resources": {"cpus": 1}})
                resources = Resources(**cfg.get("resources", {"cpus": 1}))
                fields = {
                    "index": {"video_path", "right_video_path"},
                    "calibration": {"video_path", "right_video_path", "calibration_path", "imu_path"},
                    "camera": {"video_path", "right_video_path", "imu_path", "imported_camera_path"},
                    "hands": {"video_path", "imported_hands_path"},
                    "caption": {"video_path", "imported_captions_path"},
                }
                upstream_names = {
                    "index": set(),
                    "calibration": {"index"},
                    "camera": {"index", "calibration"},
                    "hands": {"index", "calibration"},
                    "caption": {"index"},
                }
                if stage == "export":
                    names = {"session", "fingerprints", "index_path", "calibration_path", "camera_path",
                             "hand_paths", "caption_paths", "hand_temporal_path", "hand_temporal_provenance_path"}
                    inputs = {k: v for k, v in current.items() if k in names}
                    upstream = dict(current["upstream"])
                elif stage == "hand_temporal":
                    inputs = {
                        "session": {"session_id": session_id},
                        "index_path": current["index_path"],
                        "hand_paths": list(current["hand_paths"]),
                    }
                    upstream = {
                        k: v for k, v in current["upstream"].items() if k == "index" or k.startswith("hands_")
                    }
                else:
                    required = fields[stage]
                    inputs = {
                        "session": {
                            k: v for k, v in current["session"].items() if k in required or k == "session_id"
                        },
                        "fingerprints": {k: v for k, v in current["fingerprints"].items() if k in required},
                    }
                    for dependency in upstream_names[stage]:
                        inputs[f"{dependency}_path"] = current[f"{dependency}_path"]
                    upstream = {k: v for k, v in current["upstream"].items() if k in upstream_names[stage]}
                if extra:
                    inputs.update(extra)
                return Task(session_id, stage, inputs, cfg, upstream, resources, version)

            alive = list(context)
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
                    next_alive.append(sid)
                alive = next_alive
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
            caption_tasks = []
            for sid in alive:
                cfg = config["stages"]["caption"]
                index = json.loads(Path(context[sid]["index_path"]).read_text())
                if cfg["backend"] == "imported":
                    caption_tasks.append(make(sid, "caption"))
                else:
                    for window in caption_windows(
                        index, cfg["window_s"], cfg["overlap_s"], cfg["sample_fps"]
                    ):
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
            alive = [sid for sid in alive if sid not in failed_captions]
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
