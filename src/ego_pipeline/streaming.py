"""单个任务完成就推进依赖，完成一个视频就提交一个视频。"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from .config import source_version
from .contracts import Resources, Session, Task
from .executor import make_executor
from .media import caption_windows
from .model_versions import freeze_model_versions
from .store import artifact, write_json

CAPTION_STAGES = {"caption_plan", "caption", "caption_export"}


def embodied_enabled(config):
    return config["stages"]["caption"].get("mode", "legacy") == "embodied_v2"


def validate_caption_inputs(sessions, config):
    if embodied_enabled(config) and any(s.right_video_path or s.imu_path for s in sessions):
        raise ValueError("embodied_v2 首版仅支持单目视频，请移除双目/IMU 输入或使用 legacy 模式")


@contextmanager
def run_lock(root: Path):
    """锁文件不删除，避免重启后两个进程锁住不同 inode。"""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "driver.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"该运行目录已有调度器：{root}") from exc
        try:
            ticks = None
            proc = Path(f"/proc/{os.getpid()}/stat")
            if proc.exists():
                ticks = int(proc.read_text().rsplit(")", 1)[1].split()[19])
            stream.seek(0)
            stream.truncate()
            json.dump({"pid": os.getpid(), "start_ticks": ticks, "started_at": time.time()}, stream)
            stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def make_caption_ready_gate() -> Callable[[], bool]:
    """调度前等待本轮字幕服务就绪，不提前消耗单窗的请求/重试预算。"""
    cache = {"checked_at": -float("inf"), "ready": False}

    def ready():
        gate = os.environ.get("EGO_CAPTION_GATE_STATE")
        if not gate:
            return True
        if time.monotonic() - cache["checked_at"] < 0.25:
            return cache["ready"]
        cache.update(checked_at=time.monotonic(), ready=False)
        try:
            value = json.loads(Path(gate).read_text())
            generations = value.get("caption_generations") if isinstance(value, dict) else None
            cache["ready"] = bool(
                isinstance(value, dict)
                and value.get("round_id") == os.environ.get("EGO_CAPTION_GATE_ROUND_ID")
                and value.get("caption_recovery_status") == "ready"
                and value.get("status") in {"starting", "running"}
                and value.get("caption_gate_deadline") == float(os.environ["EGO_CAPTION_GATE_DEADLINE"])
                and time.time() < value["caption_gate_deadline"]
                and isinstance(generations, list) and generations
                and isinstance(generations[-1], dict) and generations[-1].get("status") == "ready")
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return cache["ready"]

    return ready


def caption_gate_failure() -> str | None:
    """仅把本轮已确认结束的服务门判成失败；启动中、旧状态和临时读错继续等。"""
    gate = os.environ.get("EGO_CAPTION_GATE_STATE")
    if not gate:
        return None
    try:
        deadline = float(os.environ["EGO_CAPTION_GATE_DEADLINE"])
        if time.time() >= deadline:
            return "caption 服务就绪门已到本轮截止时间，停止未提交的字幕任务"
        value = json.loads(Path(gate).read_text())
        if (not isinstance(value, dict)
                or not os.environ.get("EGO_CAPTION_GATE_ROUND_ID")
                or value.get("round_id") != os.environ["EGO_CAPTION_GATE_ROUND_ID"]
                or value.get("caption_gate_deadline") != deadline):
            return None
        status, recovery = value.get("status"), value.get("caption_recovery_status")
        if recovery in {"exhausted", "cleanup_blocked", "deadline"}:
            return f"caption 服务已停止恢复（{recovery}），停止未提交的字幕任务"
        if status in {"finished", "error", "interrupted", "deadline"}:
            return f"caption 所属轮次已结束（{status}），停止未提交的字幕任务"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def block_caption_branch(current: dict[str, Any], stage: str, message: str) -> dict[str, Any]:
    """调度前终止只记分支失败，不消耗模型请求预算，也不取消已提交的几何。"""
    if not current.get("caption_blocked"):
        error = {"session_id": current["session"]["session_id"], "stage": stage, "status": "failed",
                 "error_type": "CaptionServiceUnavailable", "error": message, "cached": False,
                 "remaining_work_policy": "stop_unscheduled_caption_keep_geometry"}
        current["caption_blocked"] = error
        current["errors"].append(error)
        if "results" in current:
            current["results"][stage] = error
    return current["caption_blocked"]


def make_task(sid: str, stage: str, current: dict[str, Any], config: dict[str, Any],
              version: str, extra: dict[str, Any] | None = None) -> Task:
    if stage == "index":
        cfg = {"backend": "pyav", "resources": {"cpus": 1, "gpus": 0}}
        if current["session"].get("clip"):
            cfg["backend"] = "virtual"
        elif current.get("is_long_source"):
            cfg["motion_precheck"] = config["long_video"]["motion_precheck"]
        if config.get("index_decoder_threads", 0):
            cfg["decoder_threads"] = config["index_decoder_threads"]
    elif stage == "export":
        cfg = config["stages"]
    else:
        cfg = dict(config["stages"]["caption" if stage in CAPTION_STAGES else stage])
        if stage == "camera" and current["session"].get("right_video_path") and cfg["backend"] != "imported":
            cfg = cfg.get("stereo", {"backend": "unsupported_stereo", "resources": {"cpus": 1}})
    resources = Resources(**cfg.get("resources", {"cpus": 1}))
    fields = {
        "index": {"video_path", "right_video_path"},
        "calibration": {"video_path", "right_video_path", "calibration_path", "imu_path"},
        "camera": {"video_path", "right_video_path", "imu_path", "imported_camera_path"},
        "hands": {"video_path", "imported_hands_path"},
        "caption": {"video_path", "imported_captions_path"},
        "caption_plan": {"video_path"},
        "caption_export": {"video_path"},
    }
    dependencies = {"index": set(), "calibration": {"index"}, "camera": {"index", "calibration"},
                    "hands": {"index", "calibration"}, "caption": {"index"},
                    "caption_plan": {"index"}, "caption_export": {"index", "caption_plan"}}
    if embodied_enabled(config):
        dependencies["caption"].add("caption_plan")
    if stage == "export":
        # 明确白名单，调度状态、并发配置、完成顺序永不进入任务键。
        names = {"session", "fingerprints", "index_path", "calibration_path", "camera_path", "hand_paths",
                 "caption_paths", "hand_temporal_path", "hand_temporal_provenance_path",
                 "caption_plan_path", "caption_export_path", "tasks_path"}
        inputs = {k: v for k, v in current.items() if k in names}
        upstream = dict(current["upstream"])
    elif stage == "hand_temporal":
        inputs = {"session": {"session_id": sid}, "index_path": current["index_path"],
                  "hand_paths": list(current["hand_paths"])}
        upstream = {k: v for k, v in current["upstream"].items() if k == "index" or k.startswith("hands_")}
    else:
        required = fields[stage]
        inputs = {
            "session": {k: v for k, v in current["session"].items()
                        if k in required or k in {"session_id", "clip"}},
            "fingerprints": {k: v for k, v in current["fingerprints"].items() if k in required},
        }
        for dependency in dependencies[stage]:
            inputs[f"{dependency}_path"] = current[f"{dependency}_path"]
        upstream = {k: v for k, v in current["upstream"].items() if k in dependencies[stage]}
        if stage == "caption_export":
            inputs["caption_paths"] = list(current["caption_paths"])
            upstream.update({k: v for k, v in current["upstream"].items() if k.startswith("caption_")})
            if current["session"].get("clip"):
                inputs["source_index_path"] = current["source_index_path"]
                inputs["caption_clip"] = current["session"]["clip"]
                inputs["caption_context_failures"] = current.get("caption_context_failures", [])
                upstream["source_index"] = current["source_index_key"]
        if stage == "index" and current["session"].get("clip"):
            inputs["source_index_path"] = current["source_index_path"]
            upstream["source_index"] = current["source_index_key"]
    if extra:
        inputs.update(extra)
    if config.get("task_key_version", 1) == 2:
        from .task_identity import identity_for
        identity, execution = identity_for(stage, current, config, cfg, extra)
        return Task(sid, stage, inputs, cfg, upstream, resources, version,
                    key_version=2, logical_identity=identity, execution=execution)
    return Task(sid, stage, inputs, cfg, upstream, resources, version)


def _fingerprint(session: Session, config: dict[str, Any], cache: Any) -> dict[str, str]:
    for attempt in range(config["max_retries"] + 1):
        acquired = []
        try:
            result = session.fingerprints()
            if cache is not None:
                for name in ("video_path", "right_video_path"):
                    source = getattr(session, name)
                    if source:
                        cache.acquire(source, result[name])
                        acquired.append(result[name])
            return result
        except OSError:
            for fingerprint in acquired:
                cache.release(fingerprint)
            if attempt == config["max_retries"]:
                raise
            time.sleep(config["retry_backoff_s"] * 2**attempt)
        except Exception:
            for fingerprint in acquired:
                cache.release(fingerprint)
            raise
    raise AssertionError("unreachable")


def run_streaming(sessions: list[Session], config: dict[str, Any], root: Path,
                  progress: Callable[[str], None], *, session_source=None,
                  executor=None, close_executor: bool = True) -> dict[str, Any]:
    validate_caption_inputs(sessions, config)
    if session_source is not None and embodied_enabled(config):
        raise ValueError("embodied_v2 暂不支持跨机租约来源，请使用本机 local/Ray 会话清单")
    if config.get("long_video", {}).get("enabled"):
        if session_source is not None:
            raise ValueError("长视频模式暂不接入跨机租约来源，请使用本机原视频清单")
        from .long_video import run_long_video
        return run_long_video(sessions, config, root, progress, executor=executor, close_executor=close_executor)
    with run_lock(root):
        return _run(sessions, config, root, progress, session_source=session_source,
                    shared_executor=executor, close_executor=close_executor)


def _run(sessions: list[Session], config: dict[str, Any], root: Path,
         progress: Callable[[str], None], *, session_source=None,
         shared_executor=None, close_executor=True) -> dict[str, Any]:
    started = time.time()
    config = deepcopy(config)
    config["stages"] = freeze_model_versions(config["stages"])
    config["_run_root"] = str(root)
    if config.get("task_key_version", 1) == 2:
        from .task_identity import semantic_config
        config["_logical_stage_config"] = {name: semantic_config(value) for name, value in config["stages"].items()}
    cfg = config["streaming"]
    version, run_id = source_version(), uuid.uuid4().hex
    deadline = cfg.get("deadline_epoch")
    if cfg.get("deadline_after_s") is not None:
        deadline = min(deadline or float("inf"), started + cfg["deadline_after_s"])
    admission = cfg.get("admission_deadline_epoch")
    if cfg.get("stop_admission_after_s") is not None:
        admission = min(admission or float("inf"), started + cfg["stop_admission_after_s"])
    store_root = str(config.get("task_store_root") or root)
    executor = shared_executor or make_executor(store_root, config)
    pool = ThreadPoolExecutor(max_workers=cfg["fingerprint_slots"], thread_name_prefix="fingerprint")
    cache = None
    # 缓存类是独立扩展；没有启用缓存时不改变路径或任务指纹。
    if config.get("cache_dir"):
        from .cache import RunVideoCache

        cache = RunVideoCache(config["cache_dir"])
    if session_source is not None and sessions:
        raise ValueError("动态会话来源和固定列表不能同时提供")
    waiting = deque(sessions)
    source_open = session_source is not None
    caption_ready = make_caption_ready_gate()
    active: dict[str, dict[str, Any]] = {}
    fingerprints: dict[Any, str] = {}
    running: dict[str, Task] = {}
    embodied = embodied_enabled(config)
    stage_order = deque(("index", "calibration", "camera", "hands", "caption_plan", "caption"))
    cursors: dict[str, int] = {}
    summary: dict[str, Any] = {
        "run_id": run_id, "started_at": started, "initialization_seconds": time.time() - started,
        "config": config, "code_version": version, "sessions": {}, "task_count": 0, "cached_tasks": 0,
        "executed_video_hours": 0.0, "scheduler": "streaming", "peak_active_sessions": 0,
        "peak_in_flight": 0, "termination_reason": "completed", "caption_outputs": {},
    }

    def persist() -> None:
        summary["active_sessions"] = len(active)
        summary["in_flight"] = len(running) + len(fingerprints)
        write_json(root / "runs" / f"{run_id}.json", summary)
        write_json(root / "latest-run.json", summary)

    def context(session: Session) -> dict[str, Any]:
        return {"session": session.to_dict(), "source": session, "upstream": {}, "scheduled": set(),
                "finished": set(), "errors": [], "pending": set(), "hands_next": 0, "hands_done": 0,
                "caption_next": 0, "caption_done": 0, "hands_by_start": {}, "captions_by_number": {}}

    def ready(c: dict[str, Any], stage: str) -> dict[str, Any] | None:
        if stage in CAPTION_STAGES and c.get("caption_blocked"):
            return None
        if c.get('sample_rejected') and (not embodied or stage not in CAPTION_STAGES):
            return None  # 已派任务照常完成；不再为确定性异常视频领取新任务。
        if "fingerprints" not in c:
            return None
        if stage == "index":
            return {} if stage not in c["scheduled"] else None
        if "index_path" not in c:
            return None
        if stage == "calibration":
            return {} if stage not in c["scheduled"] else None
        if stage == "caption_plan":
            return {} if embodied and stage not in c["scheduled"] else None
        if stage == "caption_export":
            if (not embodied or "caption_plan_path" not in c or stage in c["scheduled"]
                    or len(c["captions_by_number"]) != len(c["windows"])):
                return None
            c["caption_paths"] = [c["captions_by_number"][key] for key in sorted(c["captions_by_number"])]
            return {}
        if stage == "caption":
            if "windows" not in c:
                return None
            number = c["caption_next"]
            if number >= len(c["windows"]):
                return None
            window = c["windows"][number]
            return {} if window is None else {"window": window, "frame_start": window["frame_start"],
                                               "frame_end": window["frame_end"]}
        if "calibration_path" not in c:
            return None
        if stage == "camera":
            return {} if stage not in c["scheduled"] else None
        if stage == "hands":
            start = c["hands_next"]
            return ({"frame_start": start, "frame_end": min(start + config["hand_chunk_frames"], c["index"]["frame_count"])}
                    if start < c["index"]["frame_count"] else None)
        hands_complete = c["hands_done"] == c["hands_expected"] and len(c["hands_by_start"]) == c["hands_expected"]
        if not hands_complete:
            return None
        c["hand_paths"] = [c["hands_by_start"][key] for key in sorted(c["hands_by_start"])]
        temporal = config["stages"]["hand_temporal"]["enabled"]
        if stage == "hand_temporal":
            return {} if temporal and stage not in c["scheduled"] else None
        if stage == "export" and stage not in c["scheduled"] and not c["errors"]:
            if "camera_path" not in c or (temporal and "hand_temporal_path" not in c):
                return None
            if "windows" not in c or len(c["captions_by_number"]) != len(c["windows"]):
                return None
            if embodied and "caption_export_path" not in c:
                return None
            c["caption_paths"] = [c["captions_by_number"][key] for key in sorted(c["captions_by_number"])]
            return {}
        return None

    def finish(task: Task, result: dict[str, Any]) -> None:
        sid, stage = task.session_id, task.stage
        # v2 按内容复用；顶层归属当前会话，result.task 保留最初生成缓存的来源。
        result = {**result, "session_id": sid, "stage": stage}
        c = active[sid]
        c["pending"].discard(task.key)
        c["finished"].add(stage)
        summary["task_count"] += 1
        summary["cached_tasks"] += bool(result.get("cached"))
        if stage == "hands":
            c["hands_done"] += 1
        if stage == "caption":
            c["caption_done"] += 1
        if stage == "caption_export":
            summary["caption_outputs"][sid] = result
        if result["status"] != "succeeded":
            c["errors"].append(result)
            from .backends.common import is_sample_rejection
            if is_sample_rejection(result):
                c['sample_rejected'] = True
            return
        if stage in {"index", "calibration", "camera"}:
            c[f"{stage}_path"] = artifact(result, stage)
            c["upstream"][stage] = task.key
            if stage == "index":
                c["index"] = json.loads(Path(c["index_path"]).read_text())
                frames, chunk = c["index"]["frame_count"], config["hand_chunk_frames"]
                c["hands_expected"] = (frames + chunk - 1) // chunk
                caption_cfg = config["stages"]["caption"]
                if not embodied:
                    c["windows"] = ([None] if caption_cfg["backend"] == "imported" else caption_windows(
                        c["index"], caption_cfg["window_s"], caption_cfg["overlap_s"], caption_cfg["sample_fps"]))
        elif stage == "caption_plan":
            c["caption_plan_path"] = artifact(result, "caption_plan")
            c["upstream"][stage] = task.key
            c["windows"] = json.loads(Path(c["caption_plan_path"]).read_text())["windows"]
        elif stage == "caption_export":
            c["caption_export_path"] = artifact(result, "captions")
            c["tasks_path"] = artifact(result, "tasks")
            c["upstream"][stage] = task.key
            summary["caption_outputs"][sid] = result
        elif stage == "hands":
            start = task.inputs["frame_start"]
            c["hands_by_start"][start] = artifact(result, "hands")
            c["upstream"][f"hands_{start}"] = task.key
        elif stage == "caption":
            window = task.inputs.get("window", {})
            number = ((window["start_s"], window["window_id"]) if embodied else window.get("frame_start", 0))
            c["captions_by_number"][number] = artifact(result, "captions")
            c["upstream"][f"caption_{window.get('window_id', 'imported')}"] = task.key
        elif stage == "hand_temporal":
            c["upstream"][stage] = task.key
            c["hand_temporal_path"] = artifact(result, "hands")
            c["hand_temporal_provenance_path"] = artifact(result, "provenance")
        elif stage == "export":
            result["video_hours"] = c["index"]["duration_s"] / 3600
            result["synthetic"] = "synthetic" in c["session"].get("tags", [])
            if not result.get("cached"):
                summary["executed_video_hours"] += result["video_hours"]
            summary["sessions"][sid] = result
            progress(f"已导出：{sid}")

    try:
        while waiting or active or running or fingerprints or source_open:
            now = time.time()
            if deadline is not None and now >= deadline:
                summary["termination_reason"] = "deadline"
                break
            allow_admission = admission is None or now < admission
            if source_open:
                session_source.check()
                if allow_admission:
                    room = cfg["active_sessions"] - len(active)
                    for item in session_source.take(room):
                        active[item.session_id] = context(item)
                    source_open = not session_source.done()
                elif not active:
                    source_open = False
            while waiting and allow_admission and len(active) < cfg["active_sessions"]:
                item = waiting.popleft()
                active[item.session_id] = context(item)
            for sid, c in active.items():
                if len(fingerprints) >= cfg["fingerprint_slots"] or len(running) + len(fingerprints) >= cfg["in_flight"]:
                    break
                if "fingerprint" not in c["scheduled"]:
                    c["scheduled"].add("fingerprint")
                    fingerprints[pool.submit(_fingerprint, c["source"], config, cache)] = sid
            for future in list(fingerprints):
                if not future.done():
                    continue
                sid = fingerprints.pop(future)
                try:
                    active[sid]["fingerprints"] = future.result()
                except Exception as exc:
                    active[sid]["errors"].append({"session_id": sid, "stage": "fingerprint", "status": "failed",
                                                   "error_type": type(exc).__name__, "error": str(exc)})
                    active[sid]["finished"].add("fingerprint")

            # 每次领取后重新轮询。导出优先，其余阶段和每阶段会话都转动游标。
            changed = True
            while changed and len(running) + len(fingerprints) < cfg["in_flight"]:
                changed = False
                # 仅对有槽上限的轻阶段启用优先级，避免其热槽被长任务拿走。
                # export/整会话去抖仍最高优先；优先组内部继续使用轮询顺序。
                priority = cfg.get("geometry_priority_stages", [])
                ordered = [stage for stage in stage_order if stage in priority]
                ordered.extend(stage for stage in stage_order if stage not in priority)
                for stage in ("export", "caption_export", "hand_temporal", *ordered):
                    keys = list(active)
                    if not keys:
                        break
                    first = cursors.get(stage, 0) % len(keys)
                    for offset in range(len(keys)):
                        pos = (first + offset) % len(keys)
                        sid, c = keys[pos], active[keys[pos]]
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
                            continue  # 相同内容只保留一个在途任务，提交成功后其他会话再读缓存。
                        if hasattr(executor, "mark_ready"):
                            executor.mark_ready(task)
                        if not executor.capacity(task):
                            continue
                        executor.submit(task)
                        running[task.key] = task
                        c["pending"].add(task.key)
                        c["scheduled"].add(stage)
                        if stage == "hands":
                            c["hands_next"] = extra["frame_end"]
                        if stage == "caption":
                            c["caption_next"] += 1
                        cursors[stage] = pos + 1
                        if stage in stage_order:
                            # 只将刚领取的阶段移到队尾；不能旋转其他待处理阶段。
                            # 否则快速 caption 每次提交都把几何顺序重置，手部会反复让位。
                            stage_order.remove(stage)
                            stage_order.append(stage)
                        changed = True
                        break
                    if changed:
                        break

            summary["peak_active_sessions"] = max(summary["peak_active_sessions"], len(active))
            summary["peak_in_flight"] = max(summary["peak_in_flight"], len(running) + len(fingerprints))
            result = executor.wait_one(timeout_s=0.05)
            if result is not None:
                task = running.pop(result["task_key"])
                finish(task, result)
                persist()

            for sid in list(active):
                c = active[sid]
                if c["pending"] or sid in fingerprints.values():
                    continue
                if sid in summary["sessions"]:
                    pass
                elif c["errors"] and not any(ready(c, stage) is not None for stage in
                                             ("index", "calibration", "camera", "hands", "caption_plan", "caption",
                                              "caption_export", "hand_temporal", "export")):
                    summary["sessions"][sid] = {**c["errors"][0], "errors": c["errors"]}
                    if c.get('sample_rejected'):
                        skipped = {stage: int(stage not in c['scheduled']) for stage in
                                   ('index', 'calibration', 'camera', 'hand_temporal', 'export')}
                        if not config['stages'].get('hand_temporal', {}).get('enabled', False):
                            skipped['hand_temporal'] = 0
                        skipped['hands'] = max(0, c.get('hands_expected', 0) -
                            (c['hands_next'] + config['hand_chunk_frames'] - 1) // config['hand_chunk_frames'])
                        skipped['caption'] = max(0, len(c.get('windows', [])) - c['caption_next'])
                        summary['sessions'][sid].update(
                            remaining_work_policy='stop_unscheduled_keep_inflight', skipped_unstarted=skipped)
                else:
                    continue
                if session_source is not None:
                    session_source.complete(sid, summary["sessions"][sid], store_root)
                if cache is not None:
                    for name in ("video_path", "right_video_path"):
                        if c.get("fingerprints", {}).get(name):
                            cache.release(c["fingerprints"][name])
                del active[sid]
                persist()
            if not running and not fingerprints and not active and waiting and not allow_admission:
                summary["termination_reason"] = "admission_stopped"
                break
            if not running:
                time.sleep(0.01 if fingerprints else 0.05)
    except BaseException as exc:
        summary["termination_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "scheduler_error"
        summary["scheduler_error"] = {"error_type": type(exc).__name__, "error": str(exc)}
        raise
    finally:
        for sid, c in active.items():
            summary["sessions"].setdefault(sid, {"session_id": sid, "status": "incomplete",
                "stage": "scheduler", "running_task_keys": sorted(c["pending"]),
                "completed_task_keys": sorted(c["upstream"].values()), "errors": c["errors"]})
        for session in waiting:
            summary["sessions"].setdefault(session.session_id, {"session_id": session.session_id, "status": "not_started"})
        summary["finished_at"] = time.time()
        summary["wall_hours"] = (summary["finished_at"] - started) / 3600
        for status in ("succeeded", "failed", "incomplete", "not_started"):
            summary[status] = sum(item["status"] == status for item in summary["sessions"].values())
        persist()
        pool.shutdown(wait=False, cancel_futures=True)
        if close_executor or summary["termination_reason"] != "completed":
            executor.close()
        if session_source is not None:
            session_source.close()
        summary["cleanup_finished_at"] = time.time()
        persist()
    return summary
