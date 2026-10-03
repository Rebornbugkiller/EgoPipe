"""原视频共享准备、独立局部坐标片段和有界持续调度。"""
from __future__ import annotations

import json
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from .config import source_version, validate_long_video
from .contracts import digest
from .executor import make_executor
from .media import caption_windows
from .model_versions import freeze_model_versions
from .store import artifact, write_json
from .streaming import (
    CAPTION_STAGES,
    _fingerprint,
    block_caption_branch,
    caption_gate_failure,
    embodied_enabled,
    make_caption_ready_gate,
    make_task,
    run_lock,
)
from .video_segments import bisect_video_segment, hand_frame_ranges, plan_video_segments


def project_captions(value, clip):
    """保留源动作身份；裁切只改变本片可见区间，不制造新动作。"""
    result = deepcopy(value)
    result["clip"] = clip
    result["segments"] = []
    for row in value["segments"]:
        left, right = max(row["start_s"], clip["start_s"]), min(row["end_s"], clip["end_s"])
        if left >= right:
            continue
        ids = row.get("source_action_ids") or [digest({
            "source": clip["source_id"],
            **{k: row[k] for k in ("start_s", "end_s", "hand", "action", "object", "caption")},
        })]
        result["segments"].append({**row, "start_s": left, "end_s": right,
            "source_action_ids": ids,
            "source_interval_s": row.get("source_interval_s", [row["start_s"], row["end_s"]]),
            "clipped_by_clip": bool(row.get("clipped_by_clip"))
                               or left != row["start_s"] or right != row["end_s"]})
    return result


def _context(session, *, parent=None):
    return {"session": session, "parent": parent, "upstream": {}, "pending": set(),
            "scheduled": set(), "results": {}, "errors": [], "hands_by_start": {},
            "captions_by_number": {}, "hand_next": 0, "caption_next": 0}


def _prepare_source(session, config, cache, queued_at):
    started = time.time()
    timer = time.monotonic()
    value, error = None, None
    try:
        value = _fingerprint(session, config, cache)
    except Exception as exc:
        error = {"session_id": session.session_id, "stage": "fingerprint", "status": "failed",
                 "error_type": type(exc).__name__, "error": str(exc)}
    return value, error, {"source_id": session.session_id, "queued_at": queued_at, "started_at": started,
        "queue_seconds": max(0., started - queued_at), "elapsed_s": time.monotonic() - timer,
        "status": "failed" if error else "succeeded", "includes": ["fingerprint", "cache_copy", "cache_verify"]}


def run_long_video(sessions, config, root, progress=print, *, executor=None, close_executor=True):
    validate_long_video(config)
    if any(s.right_video_path or s.imu_path for s in sessions):
        raise ValueError("长视频独立片段模式当前仅支持单目；双目/IMU 保持整视频模式")
    if len({s.session_id for s in sessions}) != len(sessions):
        raise ValueError("长视频源 session_id 不得重复")
    root = Path(root).resolve()
    with run_lock(root):
        return _run(sessions, config, root, progress, executor, close_executor)


def _run(sessions, config, root, progress, shared_executor, close_executor):
    started = time.time()
    config = deepcopy(config)
    config["stages"] = freeze_model_versions(config["stages"])
    config["_run_root"] = str(root)
    if config.get("task_key_version", 1) == 2:
        from .task_identity import semantic_config

        config["_logical_stage_config"] = {
            name: semantic_config(value) for name, value in config["stages"].items()
        }
    caption_ready = make_caption_ready_gate()
    embodied = embodied_enabled(config)
    options, limits = config["long_video"], config["streaming"]
    version, run_id = source_version(), uuid.uuid4().hex
    executor = shared_executor or make_executor(str(config.get("task_store_root") or root), config)
    pool = ThreadPoolExecutor(max_workers=limits["fingerprint_slots"], thread_name_prefix="long-source")
    cache = None
    if config.get("cache_dir"):
        from .cache import RunVideoCache
        cache = RunVideoCache(config["cache_dir"])
    deadline = min(limits.get("deadline_epoch") or float("inf"),
                   started + (limits.get("deadline_after_s") if limits.get("deadline_after_s") is not None
                              else float("inf")))
    admission = min(limits.get("admission_deadline_epoch") or float("inf"),
                    started + (limits.get("stop_admission_after_s")
                               if limits.get("stop_admission_after_s") is not None else float("inf")))
    waiting, clips_waiting = deque(sessions), deque()
    last_admitted_source = None
    sources, clips, fingerprints, running = {}, {}, {}, {}
    stages = deque(("index", "calibration", "camera", "hands", "caption_plan", "caption"))
    summary = {"run_id": run_id, "started_at": started, "config": config, "code_version": version,
               "scheduler": "long_video", "sessions": {}, "sources": {}, "task_count": 0,
               "cached_tasks": 0, "executed_video_hours": 0.0, "peak_active_sessions": 0,
               "peak_in_flight": 0, "termination_reason": "completed", "task_metrics": [],
               "initialization_seconds": time.time() - started, "excluded_video_hours": 0.0,
               "source_preparation": [], "caption_outputs": {}}

    def persist():
        summary["active_sessions"], summary["active_sources"] = len(clips), len(sources)
        summary["in_flight"] = len(running) + len(fingerprints)
        write_json(root / "runs" / f"{run_id}.json", summary)
        write_json(root / "latest-run.json", summary)

    def add_segments(source, segments, parent_clip=None):
        for segment in segments:
            clip_id = "clip-" + digest({"source_id": source["session"]["session_id"],
                "fingerprints": source["fingerprints"], "segment": segment,
                "recipe": {k: options[k] for k in ("target_s", "max_s", "max_split_depth")}})[:32]
            clip = {**segment, "clip_id": clip_id, "source_id": source["session"]["session_id"],
                    "source_fingerprint": source["fingerprints"]["video_path"],
                    "calibration_group_id": source["session"]["session_id"],
                    "coordinate_scope": "independent_clip", "coordinate_segment_id": clip_id,
                    "parent_clip_id": parent_clip, "cut_reason": "buffer_capacity" if parent_clip else "duration"}
            source["leaves"][clip_id] = clip
            clips_waiting.append((source["session"]["session_id"], clip))
        write_json(root / "source-plans" / (source["session"]["session_id"] + ".json"), {
            "source_id": source["session"]["session_id"], "source_index_path": source["index_path"],
            "fingerprints": source["fingerprints"], "segments": list(source["leaves"].values()),
            "motion_precheck": source["index"].get("motion_precheck"), "excluded_frames": 0})

    def make_clip(parent, clip):
        source = sources[parent]
        c = _context({**source["session"], "session_id": clip["clip_id"], "clip": clip}, parent=parent)
        c.update(fingerprints=source["fingerprints"], source_index_path=source["index_path"],
                 source_index_key=source["upstream"]["index"])
        return c

    def refresh_clip(c):
        source = sources[c["parent"]]
        if source.get("caption_blocked") and "caption_export" not in c["scheduled"]:
            error = source["caption_blocked"]
            block_caption_branch(c, error["stage"], error["error"])
        if "calibration_path" in source:
            c["calibration_path"] = source["calibration_path"]
            c["upstream"]["calibration"] = source["upstream"]["calibration"]
        if "calibration" in source["results"] and source["results"]["calibration"]["status"] != "succeeded":
            if source["results"]["calibration"] not in c["errors"]:
                c["errors"].append(source["results"]["calibration"])
        if embodied:
            plan_result = source["results"].get("caption_plan")
            if (plan_result and plan_result["status"] != "succeeded" and not c.get("caption_blocked")
                    and plan_result not in c["errors"]):
                c["errors"].append(plan_result)
            if "caption_plan_path" not in source:
                return
            c["caption_plan_path"] = source["caption_plan_path"]
            c["upstream"]["caption_plan"] = source["upstream"]["caption_plan"]
        clip = c["session"]["clip"]
        required = [i for i, w in enumerate(source["windows"])
                    if w is None or (w.get("owned_start_s", w["start_s"]) < clip["end_s"]
                                     and w.get("owned_end_s", w["end_s"]) > clip["start_s"])]
        # 最多 6 秒的接缝复核可能改动 clip 边缘；一起等邻近上下文，仍不等整源。
        context_windows = ([i for i, w in enumerate(source["windows"])
                            if w["start_s"] < clip["end_s"] + 3 and w["end_s"] > clip["start_s"] - 3]
                           if embodied else required)
        complete = all(i in source["caption_results"] for i in context_windows)
        for i in required:
            r = source["caption_results"].get(i)
            if r and r["status"] != "succeeded" and r not in c["errors"]:
                c["errors"].append(r)
        if complete and all(source["caption_results"][i]["status"] == "succeeded" for i in required):
            successes = [i for i in context_windows if source["caption_results"][i]["status"] == "succeeded"]
            c["caption_paths"] = [artifact(source["caption_results"][i], "captions") for i in successes]
            c["caption_context_failures"] = [{"window": source["windows"][i],
                "task_key": source["caption_results"][i]["task_key"]}
                for i in context_windows if i not in successes]
            for i in successes:
                c["upstream"][f"caption_{i}"] = source["caption_results"][i]["task_key"]

    def ready(c, stage):
        if stage in CAPTION_STAGES and c.get("caption_blocked"):
            return None
        if "fingerprints" not in c:
            return None
        if stage == "index":
            return {} if stage not in c["scheduled"] else None
        if "index" not in c:
            return None
        if c["parent"] is None:
            if stage == "calibration":
                return {} if stage not in c["scheduled"] else None
            if stage == "caption_plan":
                return {} if embodied and stage not in c["scheduled"] else None
            if stage == "caption" and c["caption_next"] < len(c.get("windows", [])):
                w = c["windows"][c["caption_next"]]
                return {} if w is None else {"window": w, "frame_start": w["frame_start"], "frame_end": w["frame_end"]}
            if (stage == "caption_export" and embodied and "caption_plan_path" in c
                    and stage not in c["scheduled"] and len(c["caption_results"]) == len(c["windows"])
                    and all(r["status"] == "succeeded" for r in c["caption_results"].values())):
                c["caption_paths"] = [artifact(c["caption_results"][i], "captions")
                                      for i in sorted(c["caption_results"])]
                return {}
            return None
        if stage == "caption_export":
            return ({} if embodied and "caption_paths" in c and stage not in c["scheduled"] else None)
        # 字幕失败仅关闭该片段的导出；几何仍运行完并进入缓存。
        if any(e.get("stage") not in CAPTION_STAGES for e in c["errors"]):
            return None
        if "calibration_path" not in c:
            return None
        if stage == "camera":
            return {} if stage not in c["scheduled"] else None
        if stage == "hands" and c["hand_next"] < len(c["hand_ranges"]):
            a, b = c["hand_ranges"][c["hand_next"]]
            return {"frame_start": a, "frame_end": b}
        if len(c["hands_by_start"]) != len(c["hand_ranges"]):
            return None
        c["hand_paths"] = [c["hands_by_start"][i] for i in sorted(c["hands_by_start"])]
        temporal = config["stages"]["hand_temporal"]["enabled"]
        if stage == "hand_temporal" and temporal:
            return {} if stage not in c["scheduled"] else None
        if (stage == "export" and not c["errors"] and "camera_path" in c and "caption_paths" in c
                and (not embodied or "caption_export_path" in c)
                and (not temporal or "hand_temporal_path" in c) and stage not in c["scheduled"]):
            return {}
        return None

    def finish(task, result, c, number):
        stage, sid = task.stage, task.session_id
        result = {**result, "session_id": sid, "stage": stage}
        c["pending"].discard(task.key)
        summary["task_count"] += 1
        summary["cached_tasks"] += bool(result.get("cached"))
        summary["task_metrics"].append({"task_key": task.key, "session_id": sid, "stage": stage,
            "status": result["status"], "cached": bool(result.get("cached")),
            "elapsed_s": result.get("elapsed_s"), "metrics": result.get("metrics", {}),
            "execution": result.get("execution", {})})
        c["results"][stage] = result
        if stage == "caption_export":
            summary["caption_outputs"][sid] = result
        if stage == "caption":
            c["caption_results"][number] = result
        if result["status"] != "succeeded":
            # 字幕单窗失败只影响覆盖该窗的片段；其余源窗口仍继续。
            if stage != "caption":
                c["errors"].append(result)
            return
        if stage in {"index", "calibration", "camera"}:
            c[f"{stage}_path"], c["upstream"][stage] = artifact(result, stage), task.key
        if stage == "index":
            c["index"] = json.loads(Path(c["index_path"]).read_text())
            if c["parent"] is None:
                cap = config["stages"]["caption"]
                if not embodied:
                    c["windows"] = ([None] if cap["backend"] == "imported" else
                        caption_windows(c["index"], cap["window_s"], cap["overlap_s"], cap["sample_fps"]))
                add_segments(c, plan_video_segments(c["index"], target_s=options["target_s"], max_s=options["max_s"]))
            else:
                c["hand_ranges"] = hand_frame_ranges(c["index"], window_s=options["hand_chunk_s"])
        elif stage == "caption_plan":
            c["caption_plan_path"] = artifact(result, "caption_plan")
            c["upstream"][stage] = task.key
            c["windows"] = json.loads(Path(c["caption_plan_path"]).read_text())["windows"]
        elif stage == "caption":
            c["upstream"][f"caption_{number}"] = task.key
        elif stage == "caption_export":
            c["caption_export_path"] = artifact(result, "captions")
            c["tasks_path"] = artifact(result, "tasks")
            c["upstream"][stage] = task.key
            summary["caption_outputs"][sid] = result
        elif stage == "hands":
            start = task.inputs["frame_start"]
            c["hands_by_start"][start], c["upstream"][f"hands_{start}"] = artifact(result, "hands"), task.key
        elif stage == "hand_temporal":
            c["hand_temporal_path"] = artifact(result, "hands")
            c["hand_temporal_provenance_path"] = artifact(result, "provenance")
            c["upstream"][stage] = task.key
        elif stage == "export":
            result.update(video_hours=c["index"]["duration_s"] / 3600,
                          synthetic="synthetic" in c["session"].get("tags", []), clip=c["session"]["clip"])
            summary["sessions"][sid] = result
            if not result.get("cached"):
                summary["executed_video_hours"] += result["video_hours"]
            summary.setdefault("first_clip_completed_at", time.time())
            summary["last_clip_completed_at"] = time.time()
            progress(f"已导出片段：{sid}")

    def close_clip(sid, c):
        if sid not in summary["sessions"]:
            error = c["errors"][0]
            summary["sessions"][sid] = {**error, "session_id": sid, "errors": c["errors"], "clip": c["session"]["clip"]}
            camera_error = next((e for e in c["errors"] if e.get("error_code") == "droid_buffer_capacity"), None)
            if camera_error:
                source = sources[c["parent"]]
                children = bisect_video_segment(source["index"], c["session"]["clip"],
                                                max_depth=options["max_split_depth"])
                if children:
                    source["leaves"].pop(sid)
                    summary["sessions"][sid]["superseded_by_split"] = True
                    add_segments(source, children, sid)
        del clips[sid]

    def source_result(c, final=False):
        leaves = list(c["leaves"])
        statuses = [summary["sessions"].get(sid, {}).get("status", "incomplete") for sid in leaves]
        if c["errors"] and not leaves:
            status = "failed"
        elif leaves and all(s == "succeeded" for s in statuses):
            caption_result = c["results"].get("caption_export", {})
            status = "partial_success" if caption_result.get("status") == "failed" else "succeeded"
        elif any(s == "succeeded" for s in statuses):
            status = "partial_success"
        elif statuses and all(s == "failed" for s in statuses):
            status = "failed"
        else:
            status = "incomplete" if final else "running"
        return {"source_id": c["session"]["session_id"], "status": status, "clip_ids": leaves,
            "errors": c["errors"], "duration_s": c.get("index", {}).get("duration_s"),
            "completed_video_hours": sum(summary["sessions"].get(sid, {}).get("video_hours", 0)
                for sid in leaves if summary["sessions"].get(sid, {}).get("status") == "succeeded"),
            "motion_precheck": c.get("index", {}).get("motion_precheck"), "excluded_video_hours": 0.0,
            "caption_result": c["results"].get("caption_export"),
            "caption_plan_path": c.get("caption_plan_path"),
            "caption_failures": [r for r in c.get("caption_results", {}).values() if r["status"] != "succeeded"]}

    try:
        while waiting or sources or clips or clips_waiting or running or fingerprints:
            now = time.time()
            if now >= deadline:
                summary["termination_reason"] = "deadline"
                break
            while waiting and now < admission and len(sources) < options["source_slots"]:
                session = waiting.popleft()
                c = _context(session.to_dict())
                c.update(source=session, is_long_source=True, leaves={}, caption_results={}, admitted_at=time.time())
                sources[session.session_id] = c
            for sid, c in sources.items():
                if (len(fingerprints) >= limits["fingerprint_slots"]
                        or len(running) + len(fingerprints) >= limits["in_flight"]):
                    break
                if "fingerprint" not in c["scheduled"]:
                    c["scheduled"].add("fingerprint")
                    fingerprints[pool.submit(_prepare_source, c["source"], config, cache, c["admitted_at"])] = sid
            for future in list(fingerprints):
                if not future.done():
                    continue
                sid = fingerprints.pop(future)
                try:
                    value, error, preparation = future.result()
                    summary["source_preparation"].append(preparation)
                    if error:
                        sources[sid]["errors"].append(error)
                    else:
                        sources[sid]["fingerprints"] = value
                except Exception as exc:
                    sources[sid]["errors"].append({"session_id": sid, "stage": "fingerprint", "status": "failed",
                        "error_type": type(exc).__name__, "error": str(exc)})
            while clips_waiting and now < admission and len(clips) < limits["active_sessions"]:
                position = next((i for i, (parent, _) in enumerate(clips_waiting)
                                 if parent != last_admitted_source), 0)
                clips_waiting.rotate(-position)
                parent, clip = clips_waiting.popleft()
                clips_waiting.rotate(position)
                last_admitted_source = parent
                clips[clip["clip_id"]] = make_clip(parent, clip)
                summary["last_clip_admitted_at"] = time.time()
            for c in clips.values():
                refresh_clip(c)
            changed = True
            while changed and len(running) + len(fingerprints) < limits["in_flight"]:
                changed = False
                priority = limits.get("geometry_priority_stages", [])
                ordered = [s for s in stages if s in priority] + [s for s in stages if s not in priority]
                for stage in ("export", "caption_export", "hand_temporal", *ordered):
                    candidates = (list(clips.items()) + list(sources.items()) if stage == "caption_export"
                                  else list(sources.items()) + list(clips.items()))
                    # 每次提交把对应上下文移至其队尾，避免长片的手任务占满入口。
                    for sid, c in candidates:
                        extra = ready(c, stage)
                        if extra is None:
                            continue
                        if stage in CAPTION_STAGES and not caption_ready():
                            failure = caption_gate_failure()
                            if failure:
                                error = block_caption_branch(c, stage, failure)
                                if stage == "caption_export":
                                    summary["caption_outputs"][sid] = error
                            continue
                        task = make_task(sid, stage, c, config, version, extra)
                        if task.key in running:
                            continue  # 同内容多源先等唯一在途任务提交，随后从账本复用。
                        if hasattr(executor, "mark_ready"):
                            executor.mark_ready(task)
                        if not executor.capacity(task):
                            continue
                        number = c["caption_next"] if stage == "caption" else None
                        executor.submit(task)
                        running[task.key] = (task, c, number)
                        c["scheduled"].add(stage)
                        c["pending"].add(task.key)
                        if stage == "hands":
                            c["hand_next"] += 1
                        if stage == "caption":
                            c["caption_next"] += 1
                        collection = sources if c["parent"] is None else clips
                        collection[sid] = collection.pop(sid)
                        if stage in stages:
                            stages.remove(stage)
                            stages.append(stage)
                        changed = True
                        break
                    if changed:
                        break
            summary["peak_active_sessions"] = max(summary["peak_active_sessions"], len(clips))
            summary["peak_in_flight"] = max(summary["peak_in_flight"], len(running) + len(fingerprints))
            result = executor.wait_one(timeout_s=0.05)
            if result is not None:
                task, c, number = running.pop(result["task_key"])
                finish(task, result, c, number)
                persist()
            for sid, c in list(clips.items()):
                geometry_done = ("camera_path" in c and "hand_ranges" in c
                    and len(c["hands_by_start"]) == len(c["hand_ranges"])
                    and (not config["stages"]["hand_temporal"]["enabled"] or "hand_temporal_path" in c))
                geometry_failed = any(e.get("stage") not in CAPTION_STAGES for e in c["errors"])
                if not c["pending"] and (sid in summary["sessions"] or c["errors"] and (geometry_done or geometry_failed)):
                    close_clip(sid, c)
            for sid, c in list(sources.items()):
                if c["pending"] or sid in fingerprints.values():
                    continue
                children_finished = all(cid in summary["sessions"] for cid in c["leaves"])
                caption_finished = "windows" in c and len(c["caption_results"]) == len(c["windows"])
                if embodied and caption_finished:
                    caption_finished = ("caption_export" in c["results"]
                        or any(r["status"] != "succeeded" for r in c["caption_results"].values()))
                fatal = bool(c.get("caption_blocked")) or any(
                    e.get("stage") in {"fingerprint", "index", "caption_plan"} for e in c["errors"])
                if not ((fatal or caption_finished) and children_finished):
                    continue
                summary["sources"][sid] = source_result(c, True)
                if cache is not None and "fingerprints" in c:
                    cache.release(c["fingerprints"]["video_path"])
                del sources[sid]
                persist()
            if now >= admission and not running and not fingerprints and not clips:
                summary["termination_reason"] = "admission_stopped"
                break
            if not running:
                time.sleep(.01)
    except BaseException as exc:
        summary["termination_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "scheduler_error"
        summary["scheduler_error"] = {"error_type": type(exc).__name__, "error": str(exc)}
        raise
    finally:
        for sid, c in clips.items():
            summary["sessions"].setdefault(sid, {"session_id": sid, "status": "incomplete",
                "clip": c["session"]["clip"], "running_task_keys": sorted(c["pending"]), "errors": c["errors"]})
        for _, clip in clips_waiting:
            summary["sessions"].setdefault(clip["clip_id"], {"session_id": clip["clip_id"], "status": "not_started", "clip": clip})
        for sid, c in sources.items():
            summary["sources"][sid] = source_result(c, True)
        for s in waiting:
            summary["sources"][s.session_id] = {"source_id": s.session_id, "status": "not_started"}
        for status in ("succeeded", "failed", "incomplete", "not_started"):
            summary[status] = sum(r["status"] == status and not r.get("superseded_by_split")
                                  for r in summary["sessions"].values())
        summary["failed_sources"] = sum(r["status"] == "failed" for r in summary["sources"].values())
        summary["source_status_counts"] = {status: sum(r["status"] == status for r in summary["sources"].values())
            for status in ("succeeded", "partial_success", "failed", "incomplete", "not_started")}
        summary["finished_at"] = time.time()
        summary["wall_hours"] = (summary["finished_at"] - started) / 3600
        pool.shutdown(wait=False, cancel_futures=True)
        if close_executor or summary["termination_reason"] != "completed":
            executor.close()
        summary["cleanup_finished_at"] = time.time()
        summary["total_wall_s"] = summary["cleanup_finished_at"] - started
        summary["first_clip_latency_s"] = (summary["first_clip_completed_at"] - started
            if "first_clip_completed_at" in summary else None)
        summary["tail_after_last_admission_s"] = (summary["last_clip_completed_at"] - summary["last_clip_admitted_at"]
            if summary.get("last_clip_completed_at", 0) >= summary.get("last_clip_admitted_at", float("inf")) else None)
        summary["preparation_pending_at_exit"] = len(fingerprints)
        completed = sum(r.get("video_hours", 0) for r in summary["sessions"].values() if r["status"] == "succeeded")
        summary["completed_video_hours"] = completed
        summary["observed_video_hours_per_wall_hour"] = completed * 3600 / max(summary["total_wall_s"], 1e-9)
        summary["contains_cached_work"] = summary["cached_tasks"] > 0
        persist()
    return summary
