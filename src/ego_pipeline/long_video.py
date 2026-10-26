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
from .model_versions import freeze_model_versions
from .scheduling_limits import in_flight_room, split_in_flight
from .store import artifact, write_json
from .streaming import (
    _fingerprint,
    make_task,
    run_lock,
)
from .video_segments import bisect_video_segment, hand_frame_ranges, plan_video_segments


def _context(session, *, parent=None):
    return {"session": session, "parent": parent, "upstream": {}, "pending": set(),
            "scheduled": set(), "results": {}, "errors": [], "hands_by_start": {},
            "hand_next": 0}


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


def run_long_video(sessions, config, root, progress=print, *, executor=None, close_executor=True, clip_source=None):
    validate_long_video(config)
    if clip_source is not None and (not config.get("task_store_root") or not config.get("cluster", {}).get("node_id")
                                    or config.get("task_key_version") != 2 or not close_executor):
        raise ValueError("跨机片段要求共享 task_store_root、节点身份、v2 任务键和退出清理")
    if any(s.right_video_path or s.imu_path for s in sessions):
        raise ValueError("长视频独立片段模式当前仅支持单目；双目/IMU 保持整视频模式")
    if len({s.session_id for s in sessions}) != len(sessions):
        raise ValueError("长视频源 session_id 不得重复")
    root = Path(root).resolve()
    with run_lock(root):
        return _run(sessions, config, root, progress, executor, close_executor, clip_source)


def _run(sessions, config, root, progress, shared_executor, close_executor, clip_source):
    started = time.time()
    config = deepcopy(config)
    config["stages"] = freeze_model_versions(config["stages"])
    config["_run_root"] = str(root)
    if config.get("task_key_version", 1) == 2:
        from .task_identity import semantic_config

        config["_logical_stage_config"] = {
            name: semantic_config(value) for name, value in config["stages"].items()
        }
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
    source_sequence = 0
    stages = deque(("index", "calibration", "camera", "hands"))
    summary = {"run_id": run_id, "started_at": started, "config": config, "code_version": version,
               "scheduler": "long_video", "sessions": {}, "sources": {}, "task_count": 0,
               "cached_tasks": 0, "executed_video_hours": 0.0, "peak_active_sessions": 0,
               "peak_in_flight": 0, "termination_reason": "completed", "task_metrics": [],
               "initialization_seconds": time.time() - started, "excluded_video_hours": 0.0,
               "source_preparation": [], "source_admissions": [],
               "peak_active_sources": 0, "peak_preparing_sources": 0}

    def own_sources():
        return [c for c in sources.values() if not c.get("foreign")]

    def active_source_count():
        return sum(not c["preparing_ahead"] for c in own_sources())

    def global_source(c):
        now = time.monotonic()
        if now - c.get("global_status_at", -10) >= .5:
            c["global_status"] = clip_source.client.source_status(c["session"]["session_id"])
            c["global_status_at"] = now
        return c["global_status"]

    def receive_clips():
        from .prepared_clips import validate_payload
        for sid, payload in clip_source.take_payloads(max(0, limits["active_sessions"] - len(clips) - len(clips_waiting))):
            source, index, index_path, calibration_path = validate_payload(payload, config)
            if sid != payload["clip"]["clip_id"]:
                raise ValueError("领取租约与片段 ID 不一致")
            parent = source.session_id
            if parent not in sources:
                c = _context(source.to_dict())
                c.update(source=source, is_long_source=True, foreign=True, leaves={}, admitted_at=time.time(),
                    preparing_ahead=False, source_sequence=-1, expected_fingerprints=payload["fingerprints"],
                    index=index, index_path=index_path, calibration_path=calibration_path,
                    upstream={"index": payload["source_index_key"], "calibration": payload["calibration_key"]},
                    scheduled={"index", "calibration"})
                sources[parent] = c
            elif sources[parent].get("fingerprints", sources[parent].get("expected_fingerprints")) != payload["fingerprints"]:
                raise ValueError("借入源与本节点上下文不一致")
            sources[parent]["leaves"][sid] = payload["clip"]
            clips_waiting.append((parent, payload["clip"]))

    def persist():
        summary["active_sessions"], summary["active_sources"] = len(clips), active_source_count()
        summary["preparing_sources"] = len(own_sources()) - summary["active_sources"]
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
                    "parent_clip_id": parent_clip, "cut_reason": "buffer_capacity" if parent_clip else
                    "precheck_interval" if source["session"].get("allowed_intervals") is not None else "duration"}
            source["leaves"][clip_id] = clip
            if clip_source is None:
                clips_waiting.append((source["session"]["session_id"], clip))
        write_json(root / "source-plans" / (source["session"]["session_id"] + ".json"), {
            "source_id": source["session"]["session_id"], "source_index_path": source["index_path"],
            "fingerprints": source["fingerprints"], "segments": list(source["leaves"].values()),
            "motion_precheck": source["index"].get("motion_precheck"),
            "allowed_intervals": source["session"].get("allowed_intervals"),
            "excluded_frames": source["index"]["frame_count"] - sum(
                item["frame_end"] - item["frame_start"] for item in source["leaves"].values())})

    def make_clip(parent, clip):
        source = sources[parent]
        c = _context({**source["session"], "session_id": clip["clip_id"], "clip": clip}, parent=parent)
        c.update(source_index_path=source["index_path"],
                 source_index_key=source["upstream"]["index"])
        return c

    def source_errors(c):
        """源级致命错误：指纹、索引或标定失败，片段无法再推进几何。"""
        if c["parent"] is None:
            return [e for e in c["errors"]
                    if e.get("stage") in {"fingerprint", "index", "calibration"}]
        return [e for e in sources[c["parent"]]["errors"]
                if e.get("stage") in {"fingerprint", "index", "calibration"}]

    def refresh_clip(c):
        source = sources[c["parent"]]
        if "fingerprints" in source:
            c["fingerprints"] = source["fingerprints"]
        if source["errors"] and not c["errors"]:
            c["errors"].extend(source["errors"])
        if "calibration_path" in source:
            c["calibration_path"] = source["calibration_path"]
            c["upstream"]["calibration"] = source["upstream"]["calibration"]
        if "calibration" in source["results"] and source["results"]["calibration"]["status"] != "succeeded":
            if source["results"]["calibration"] not in c["errors"]:
                c["errors"].append(source["results"]["calibration"])

    def ready(c, stage):
        if "fingerprints" not in c or c.get("foreign") or c["errors"]:
            return None
        if stage == "index":
            return {} if stage not in c["scheduled"] else None
        if "index" not in c:
            return None
        if c["parent"] is None:
            if stage == "calibration":
                return {} if not c["preparing_ahead"] and stage not in c["scheduled"] else None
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
        if (stage == "export" and not c["errors"] and "camera_path" in c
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
        if result["status"] != "succeeded":
            c["errors"].append(result)
            return
        if stage in {"index", "calibration", "camera"}:
            c[f"{stage}_path"], c["upstream"][stage] = artifact(result, stage), task.key
        if stage == "index":
            c["index"] = json.loads(Path(c["index_path"]).read_text())
            if c["parent"] is None:
                segments = plan_video_segments(c["index"], target_s=options["target_s"], max_s=options["max_s"],
                    allowed_intervals=c["session"].get("allowed_intervals"))
                if c["preparing_ahead"]:
                    c["prepared_segments"] = segments
                else:
                    add_segments(c, segments)
            else:
                c["hand_ranges"] = hand_frame_ranges(c["index"], window_s=options["hand_chunk_s"])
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
        if hasattr(executor, "forget_ready_session"):
            executor.forget_ready_session(sid)
        if sid not in summary["sessions"]:
            error = c["errors"][0]
            summary["sessions"][sid] = {**error, "session_id": sid, "errors": c["errors"], "clip": c["session"]["clip"]}
            camera_error = next((e for e in c["errors"] if e.get("error_code") == "droid_buffer_capacity"), None)
            if camera_error and clip_source is not None:
                summary["sessions"][sid].update(status="failed", error_type="UnsupportedDynamicClipSplit",
                    error="跨机片段租约当前不支持运行中二分；本片段失败，不发布未登记子片段")
            if camera_error and clip_source is None:
                source = sources[c["parent"]]
                children = bisect_video_segment(source["index"], c["session"]["clip"],
                                                max_depth=options["max_split_depth"])
                if children:
                    source["leaves"].pop(sid)
                    summary["sessions"][sid]["superseded_by_split"] = True
                    add_segments(source, children, sid)
        if clip_source is not None:
            clip_source.complete(sid, summary["sessions"][sid], config["task_store_root"])
        del clips[sid]

    def source_result(c, final=False):
        leaves = list(c["leaves"])
        statuses = [summary["sessions"].get(sid, {}).get("status", "incomplete") for sid in leaves]
        if clip_source is not None and not c.get("foreign") and c.get("published"):
            known = c.get("global_status") if final else global_source(c)
            if known:
                statuses = [row["status"] for row in known["clips"].values()]
        if c["errors"] and (not leaves or c.get("publication_failed")):
            status = "failed"
        elif leaves and all(s == "succeeded" for s in statuses):
            status = "succeeded"
        elif any(s == "succeeded" for s in statuses):
            status = "partial_success"
        elif statuses and all(s == "failed" for s in statuses):
            status = "failed"
        else:
            status = "incomplete" if final else "running"
        completed_hours = sum(summary["sessions"].get(sid, {}).get("video_hours", 0)
                              for sid in leaves if summary["sessions"].get(sid, {}).get("status") == "succeeded")
        if clip_source is not None and not c.get("foreign") and c.get("global_status"):
            completed_hours = sum(c["leaves"][sid]["duration_s"] / 3600
                for sid, row in c["global_status"]["clips"].items() if row["status"] == "succeeded")
        allowed = c["session"].get("allowed_intervals")
        source_seconds = c.get("index", {}).get("duration_s")
        admitted_seconds = sum(row["end_s"] - row["start_s"] for row in allowed) if allowed is not None else source_seconds
        return {"source_id": c["session"]["session_id"], "status": status, "clip_ids": leaves,
            **({"produced_here": not c.get("foreign", False)} if clip_source is not None else {}),
            "errors": c["errors"], "duration_s": c.get("index", {}).get("duration_s"),
            "completed_video_hours": completed_hours,
            "processing_scope": "admitted_intervals" if allowed is not None else "full_source",
            "admitted_video_hours": admitted_seconds / 3600 if admitted_seconds is not None else None,
            "not_admitted_video_hours": max(0., source_seconds - admitted_seconds) / 3600
                if source_seconds is not None and admitted_seconds is not None else None,
            "motion_precheck": c.get("index", {}).get("motion_precheck"), "excluded_video_hours": 0.0}

    try:
        while waiting or sources or clips or clips_waiting or running or fingerprints or (clip_source is not None and not clip_source.done()):
            now = time.time()
            if clip_source is not None:
                clip_source.check()
            if now >= deadline:
                summary["termination_reason"] = "deadline"
                break
            # 只提前做指纹/本地缓存/索引；标定和片段必须等正式源槽空出。
            # 按最初接纳顺序晋升，不能使用被公平调度轮转过的 sources 字典顺序。
            for c in sorted(own_sources(), key=lambda value: value["source_sequence"]):
                if now >= admission or active_source_count() >= options["source_slots"]:
                    break
                if c["preparing_ahead"] and not c["errors"]:
                    c["preparing_ahead"] = False
                    c["admission_record"]["geometry_admitted_at"] = time.time()
                    if "prepared_segments" in c:
                        add_segments(c, c.pop("prepared_segments"))
            while (waiting and now < admission
                   and len(own_sources()) < options["source_slots"] + options["source_prepare_ahead"]):
                session = waiting.popleft()
                c = _context(session.to_dict())
                ahead = active_source_count() >= options["source_slots"]
                record = {"source_id": session.session_id, "preparation_admitted_at": time.time(),
                          "geometry_admitted_at": None if ahead else time.time()}
                c.update(source=session, is_long_source=True, leaves={}, admitted_at=time.time(),
                         preparing_ahead=ahead, source_sequence=source_sequence, admission_record=record)
                source_sequence += 1
                summary["source_admissions"].append(record)
                sources[session.session_id] = c
            summary["peak_active_sources"] = max(summary["peak_active_sources"], active_source_count())
            summary["peak_preparing_sources"] = max(summary["peak_preparing_sources"],
                                                    len(own_sources()) - active_source_count())
            for sid, c in sources.items():
                if (len(fingerprints) >= limits["fingerprint_slots"]
                        or not in_flight_room(limits, (entry[0] for entry in running.values()), "cpu", len(fingerprints))):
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
                        c = sources[sid]
                        if c.get("expected_fingerprints", value) != value:
                            if cache is not None:
                                cache.release(value["video_path"])
                            raise ValueError("借入视频实际指纹与源准备不一致")
                        c["fingerprints"] = value
                except Exception as exc:
                    sources[sid]["errors"].append({"session_id": sid, "stage": "fingerprint", "status": "failed",
                        "error_type": type(exc).__name__, "error": str(exc)})
            if clip_source is not None:
                from .prepared_clips import payload_for
                for c in own_sources():
                    if c.get("published") or c.get("publication_failed"):
                        continue
                    sid = c["session"]["session_id"]
                    if c["errors"] and not c["pending"]:
                        clip_source.client.fail_source(sid, clip_source.node.node_id, str(c["errors"][0]))
                        c["publication_failed"] = True
                    elif c["leaves"] and "calibration_path" in c:
                        entries = [{"session_id": clip["clip_id"], "cost": clip["duration_s"],
                                    "payload": payload_for(c, clip, config)} for clip in c["leaves"].values()]
                        clip_source.client.publish_source_clips(sid, clip_source.node.node_id, entries)
                        c["published"] = True
                if now < admission:
                    receive_clips()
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
            while changed and (split_in_flight(limits) or
                               len(running) + len(fingerprints) < limits["in_flight"]):
                changed = False
                priority = limits.get("geometry_priority_stages", [])
                ordered = [s for s in stages if s in priority] + [s for s in stages if s not in priority]
                for stage in ("export", "hand_temporal", *ordered):
                    candidates = list(sources.items()) + list(clips.items())
                    # 每次提交把对应上下文移至其队尾，避免长片的手任务占满入口。
                    for sid, c in candidates:
                        extra = ready(c, stage)
                        if extra is None:
                            continue
                        task = make_task(sid, stage, c, config, version, extra)
                        if task.key in running:
                            continue  # 同内容多源先等唯一在途任务提交，随后从账本复用。
                        if hasattr(executor, "mark_ready"):
                            executor.mark_ready(task)
                        kind = "geometry" if task.resources.gpus else "cpu"
                        if not in_flight_room(limits, (entry[0] for entry in running.values()), kind, len(fingerprints)):
                            continue
                        if not executor.capacity(task):
                            continue
                        executor.submit(task)
                        running[task.key] = (task, c)
                        c["scheduled"].add(stage)
                        c["pending"].add(task.key)
                        if stage == "hands":
                            c["hand_next"] += 1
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
                task, c = running.pop(result["task_key"])
                finish(task, result, c, None)
                persist()
            for sid, c in list(clips.items()):
                geometry_done = ("camera_path" in c and "hand_ranges" in c
                    and len(c["hands_by_start"]) == len(c["hand_ranges"])
                    and (not config["stages"]["hand_temporal"]["enabled"] or "hand_temporal_path" in c))
                # 几何失败（含缓冲区容量拒绝）后片段等不到完整几何，必须就地结算；
                # 源级致命错误同样让片段拿不到必需上游，一起纳入。
                geometry_failed = bool(c["errors"]) or bool(source_errors(c))
                if not c["pending"] and (sid in summary["sessions"] or (c["errors"] and (geometry_done or geometry_failed))):
                    close_clip(sid, c)
            for sid, c in list(sources.items()):
                if c["pending"] or sid in fingerprints.values():
                    continue
                # 索引前失败（指纹/索引）说明永远不会切出片段，直接结算；
                # 否则必须等所有片段（含失败）收口，且不能把空 leaves 当成"全部收口"。
                fatal = any(e.get("stage") in {"fingerprint", "index"} for e in c["errors"])
                children_finished = bool(c["leaves"]) and all(
                    cid in summary["sessions"] for cid in c["leaves"])
                if clip_source is not None:
                    if c.get("foreign"):
                        children_finished = clip_source.done() and not any(x["parent"] == sid for x in clips.values())
                    elif c.get("published"):
                        children_finished = all(x["status"] in {"succeeded", "failed"}
                                                for x in global_source(c)["clips"].values())
                    fatal = c.get("publication_failed", False) if not c.get("foreign") else False
                if not (fatal or children_finished):
                    continue
                summary["sources"][sid] = source_result(c, True)
                if cache is not None and "fingerprints" in c:
                    cache.release(c["fingerprints"]["video_path"])
                if hasattr(executor, "forget_ready_session"):
                    executor.forget_ready_session(sid)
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
            # 本地 close 不保证忙线程已退出。只释放从未发布片段且无在途索引
            # 的预备源；其他源保留原有审计缓存，不能删除可能还在使用的文件。
            if cache is not None:
                for c in sources.values():
                    if c["preparing_ahead"] and not c["pending"] and "fingerprints" in c:
                        cache.release(c["fingerprints"]["video_path"])

                def release_preparation(future):
                    if not future.cancelled() and future.exception() is None:
                        value, error, _ = future.result()
                        if error is None and value is not None:
                            cache.release(value["video_path"])

                for future in fingerprints:
                    future.add_done_callback(release_preparation)
        if clip_source is not None:
            clip_source.close()
            summary["cluster"] = {"claimed": clip_source.claimed, "completed": clip_source.completed,
                                  "close_errors": clip_source.close_errors}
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
