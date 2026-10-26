"""可恢复的 caption 任务；与相机、手部和几何导出完全独立。"""
from __future__ import annotations

import bisect
import copy
import fcntl
import json
import math
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ..contracts import Resources, Task, TaskIdentity, digest, file_digest
from ..media import index_video
from ..store import TaskStore, artifact, write_json
from . import RECIPE_VERSION, SCHEMA_VERSION

PROMPT = """Annotate observable manipulation actions in this first-person video in English.
Identify the visible actor, left/right/both hands when clear, manipulated objects,
the action and visible state change. Split distinct actions, including repeated actions.
Do not infer invisible objects, hidden actions, intent, success, or handedness.
Do not describe camera motion as a manipulation action. No speech transcription.
Return JSON only: {\"segments\":[{\"start\":0.0,\"end\":1.0,\"caption\":\"...\",
\"uncertain\":false,\"continues_before\":false,\"continues_after\":false}]}.
Times are seconds from the START OF THIS PROXY VIDEO, not source timestamps.
Use [start,end) intervals within its stated duration. An empty list means no observed
action. Mark uncertain observations instead of inventing detail. Use precise, short,
factual action descriptions. Context may help explain an action but must not create
events that are not visible. Simultaneous actions may overlap.
"""


class SourceChangedError(ValueError):
    pass


class SourceGuard:
    """提交点前核验源内容；源漂移时撤销本轮成功标记，保留尝试与证据。"""
    def __init__(self, path, sha256, initial_stat):
        self.path, self.sha256 = Path(path), sha256
        self.signature = self._signature(initial_stat)
        self.changed = False

    @staticmethod
    def _signature(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def check(self, *, full=False):
        try:
            before = self._signature(self.path.stat())
            valid = before == self.signature
            if full and valid:
                valid = file_digest(self.path) == self.sha256 and self._signature(self.path.stat()) == before
        except OSError:
            valid = False
        if not valid:
            self.changed = True
            raise SourceChangedError("源视频在标注期间发生变化，禁止提交或复用本轮结果")


def _invalidate_commits(store, keys, run_id):
    invalidated = []
    for key in sorted(keys):
        with store.lock(key):
            path = store.directory(key) / "success.json"
            if path.is_file():
                target = store.directory(key) / "invalidated" / f"{run_id}.json"
                target.parent.mkdir(exist_ok=True)
                os.replace(path, target)
                write_json(target.with_suffix(".reason.json"), {"reason": "source_changed_during_run", "run_id": run_id})
                invalidated.append(key)
    return invalidated


def collect_sources(manifest, settings):
    """v2 整批在同一快照锁内验真，任何一条失败都不产生模型任务。"""
    from ..precheck.service import load_snapshot, read_jsonl

    path = Path(manifest).resolve()
    rows = read_jsonl(path)
    if not any(row.get("schema_version") == "ego.precheck.v2" for row in rows):
        return _collect_source_rows(path, settings)
    if not settings.get("precheck_config"):
        raise ValueError("消费准入清单必须提供当前 precheck_config")
    snapshots = {str(Path(row["snapshot"]).resolve()) for row in rows
                 if isinstance(row.get("snapshot"), str) and row["snapshot"]}
    if (len(snapshots) != 1 or any(row.get("schema_version") != "ego.precheck.v2"
                                 or not row.get("snapshot") for row in rows)):
        raise ValueError("v2 caption 准入不能混合批次或契约")
    from ..precheck.admission import _existing_precheck_lock

    config_path = Path(settings["precheck_config"]).resolve()
    manifest_sha, config_sha = file_digest(path), file_digest(config_path)
    snapshot = Path(next(iter(snapshots)))
    from ..precheck.service import admission_verification_batch

    with _existing_precheck_lock(snapshot) as precheck_root, admission_verification_batch():
        result = _collect_source_rows(path, settings)
        if file_digest(path) != manifest_sha or file_digest(config_path) != config_sha:
            raise ValueError("caption 核验期间准入清单或配置已变化，未提交标注")
        if load_snapshot(precheck_root)[0].resolve() != snapshot:
            raise ValueError("caption 核验期间预检快照已变化，未提交标注")
        return result


def _collect_source_rows(manifest, settings):
    from ..precheck.service import read_jsonl, verify_admission

    path = Path(manifest).resolve()
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("caption 清单为空")
    output, seen = [], set()
    for row in rows:
        v2 = row.get("schema_version") == "ego.precheck.v2"
        sid = row.get("entry_id") if v2 else row.get("session_id", row.get("source_id", row.get("id")))
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid):
            raise ValueError("caption session_id/source_id 必须是合法的唯一标识")
        if sid in seen:
            raise ValueError(f"重复的 caption session_id：{sid}")
        seen.add(sid)
        raw = row.get("video_path")
        if not isinstance(raw, str) or not raw or "://" in raw:
            raise ValueError("caption video_path 必须为本地文件路径")
        video = (path.parent / Path(raw).expanduser()).resolve()
        if not video.is_file():
            raise ValueError(f"源视频不存在：{video}")
        admission = any(k in row for k in ("route", "snapshot", "policy_key", "decision", "report_id"))
        if admission:
            if not settings.get("precheck_config"):
                raise ValueError("消费准入清单必须提供当前 precheck_config")
            from ..precheck.settings import load_settings

            verify_admission(row, route="caption", config=load_settings(settings["precheck_config"]))
        interval = {}
        if ("start_s" in row) != ("end_s" in row):
            raise ValueError("caption 取样区间必须同时提供 start_s 和 end_s")
        if "start_s" in row:
            for key in ("start_s", "end_s"):
                value = row[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("取样区间必须是有限的原始 PTS 秒数")
                interval[key] = float(value)
            if interval["end_s"] <= interval["start_s"]:
                raise ValueError("取样 end_s 必须大于 start_s")
        elif v2:
            raise ValueError("v2 caption 准入必须绑定获准原 PTS 区间")
        claimed = row.get("source_sha256")
        if claimed is not None and (not isinstance(claimed, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed)):
            raise ValueError("source_sha256 必须是完整 SHA256")
        output.append({"session_id": sid, "video_path": str(video), **interval,
                       "source_sha256": claimed,
                       "source_session_id": row.get("source_session_id", row.get("source_id") if v2 else None),
                       "pilot_category": row.get("pilot_stratum", row.get("pilot_category", row.get("category"))),
                       "admission": {k: row[k] for k in ("snapshot", "report_id", "report_sha256", "policy_key",
                           "interval_id", "entry_id", "source_frame_range", "admission_basis",
                           "validation_status") if k in row}})
    if any(row.get("schema_version") == "ego.precheck.v2" for row in rows):
        from ..precheck.service import load_snapshot

        snapshots = {str(Path(row["snapshot"]).resolve()) for row in rows
                     if row.get("schema_version") == "ego.precheck.v2"}
        if len(snapshots) != 1 or any(row.get("schema_version") != "ego.precheck.v2" for row in rows):
            raise ValueError("v2 caption 准入不能混合批次或契约")
        snapshot = Path(next(iter(snapshots)))
        if load_snapshot(snapshot.parent.parent)[0].resolve() != snapshot:
            raise ValueError("caption 核验期间预检快照已变化，未提交标注")
    return output


@contextmanager
def _run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".caption.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一 caption 输出目录已有运行中的任务") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _code_version():
    directory = Path(__file__).parent
    names = ("__init__.py", "service.py", "media.py", "model.py", "settings.py")
    return RECIPE_VERSION + "+" + digest({n: file_digest(directory / n) for n in names})[:20]


def quality_settings(settings):
    value = copy.deepcopy(settings)
    for key in ("concurrency", "max_retries", "retry_backoff_s", "precheck_config", "service_accounting"):
        value.pop(key, None)
    for key in ("base_url", "api_key_env", "timeout_s"):
        value.get("model", {}).pop(key, None)
    return value


def _task(sid, stage, source_sha, settings, version, interval, upstream=None, extra=None):
    quality = {"recipe": RECIPE_VERSION, "prompt": PROMPT, "settings": quality_settings(settings),
               **(extra or {})}
    identity = TaskIdentity({"video_path": source_sha}, tuple(interval) if interval else None,
                            quality, {"model": settings["model"]["id"],
                                      "revision": settings["model"]["revision"],
                                      "processor_revision": settings["model"]["processor_revision"],
                                      "runtime_revision": settings["model"]["runtime_revision"],
                                      "runtime_content_sha256": settings["model"].get("runtime_content_sha256")})
    return Task(sid, stage, {}, {}, upstream=upstream or {}, resources=Resources(cpus=1, gpus=0),
                code_version=version, key_version=2, logical_identity=identity)


def _execute(store, task, settings, callback, *, validate_source=None, on_commit=None):
    with store.lock(task.key):
        if validate_source:
            validate_source()
        cached = store.lookup(task.key)
        if cached:
            return {**cached, "cached": True}
        for attempt in range(settings["max_retries"] + 1):
            attempt_id, output = store.begin(task)
            started = time.monotonic()
            try:
                paths = callback(output)
                if validate_source:
                    validate_source(full=True)
                result = store.commit(task, attempt_id, paths, time.monotonic() - started)
                if on_commit:
                    on_commit(task.key)
                return {**result, "cached": False}
            except Exception as exc:
                raw = getattr(exc, "raw_response", None)
                if raw is not None:
                    write_json(output / "raw-response.json", raw)
                result = store.fail(task, attempt_id, exc, time.monotonic() - started)
                if attempt == settings["max_retries"] or isinstance(exc, SourceChangedError):
                    return {**result, "cached": False}
                time.sleep(settings["retry_backoff_s"] * 2**attempt)
    raise AssertionError("unreachable")


def _check_service_instance(settings, expected, *, require_running=False):
    if expected is None:
        return None
    current = json.loads(Path(settings["service_accounting"]).read_text())
    for key in ("model_id", "revision", "pid", "started_at", "runtime_revision", "runtime_content_sha256",
                "base_url", "processor_revision", "server_start_ticks"):
        if current.get(key) != expected.get(key):
            raise ValueError("模型服务实例在标注期间发生变化：" + key)
    if require_running and current.get("status") != "running":
        raise ValueError("绑定的模型服务已经停止，不能借用其他同名服务")
    if require_running and current.get("server_start_ticks") and Path("/proc/self/stat").is_file():
        try:
            process = Path(f"/proc/{int(current['pid'])}/stat").read_text()
            if process.rsplit(")", 1)[1].split()[19] != str(current["server_start_ticks"]):
                raise ValueError("模型服务进程标识已变化")
        except (OSError, IndexError, KeyError) as exc:
            raise ValueError("绑定的模型服务进程已经退出") from exc
    return current


def _window_artifacts(client, video, index, window, settings, fps, instructions, output, *, attestation=None):
    from .media import make_proxy

    proxy = make_proxy(video, index, window, output, fps=fps, settings=settings)
    _check_service_instance(settings, attestation, require_running=True)
    response = client.generate(proxy["path"], duration_s=proxy["duration_s"], instructions=instructions)
    _check_service_instance(settings, attestation, require_running=True)
    write_json(output / "response.json", response)
    write_json(output / "proxy.json", proxy)
    # 代理也进入完整性校验；保留它供原始模型输入回放。
    return {"response": str(output / "response.json"), "proxy_metadata": str(output / "proxy.json"),
            "sampling": proxy["sampling_path"], "proxy": proxy["path"]}


def _read_response(result):
    return json.loads(Path(artifact(result, "response")).read_text())


def _candidate(segment, window, task_key, number):
    start = window["context_start_s"] + segment["start"]
    end = window["context_start_s"] + segment["end"]
    start, end = max(start, window["core_start_s"]), min(end, window["core_end_s"])
    if end <= start:
        return None
    reasons = []
    if segment.get("uncertain"):
        reasons.append("uncertain_observation")
    if (segment.get("continues_before") or segment.get("continues_after")
            or window["context_start_s"] + segment["start"] < start - 1e-7
            or window["context_start_s"] + segment["end"] > end + 1e-7):
        reasons.append("window_continuation")
    return {"id": digest({"task": task_key, "segment": number})[:24],
            "start_s": start, "end_s": end, "caption": segment["caption"],
            "review_status": "unreviewed", "review_required": bool(reasons),
            "review_reasons": reasons, "source_windows": [window["window_id"]],
            "origin_ids": [digest({"task": task_key, "segment": number})[:24]],
            "evidence": [{"task_key": task_key, "kind": "initial"}]}


def _refine_jobs(candidates, windows, index, settings):
    jobs = []
    radius = max(settings["context_s"], 1.0)
    for left, right in zip(windows, windows[1:]):
        seam = left["core_end_s"]
        ids = [s["id"] for s in candidates if s["start_s"] < seam + radius and s["end_s"] > seam - radius]
        if ids:
            jobs.append({"window_id": "seam-" + left["window_id"],
                         "core_start_s": max(index["start_s"], seam - radius),
                         "core_end_s": min(index["end_s"], seam + radius), "candidate_ids": ids, "seam_s": seam})
    for candidate in candidates:
        if "uncertain_observation" in candidate["review_reasons"]:
            jobs.append({"window_id": "uncertain-" + candidate["id"],
                         "core_start_s": max(index["start_s"], candidate["start_s"] - 1),
                         "core_end_s": min(index["end_s"], candidate["end_s"] + 1),
                         "candidate_ids": [candidate["id"]]})
    for job in jobs:
        job["context_start_s"], job["context_end_s"] = job["core_start_s"], job["core_end_s"]
        job["frame_start"] = max(0, bisect.bisect_right(index["timestamps_s"], job["context_start_s"]) - 1)
        job["frame_end"] = max(job["frame_start"] + 1,
                               bisect.bisect_left(index["timestamps_s"], job["context_end_s"]))
    return jobs


def _apply_refinement(segments, job, response, task_key):
    """仅显式的同一次动作证据可以跨窗合并；文字相像不是证据。"""
    available = {s["id"]: copy.deepcopy(s) for s in segments}

    def resolve(sid):
        return next((s for s in available.values() if sid == s["id"] or sid in s["origin_ids"]), None)

    involved = set(job["candidate_ids"])
    parsed = response.get("parsed", {})
    links = response.get("links", parsed.get("links", []) if isinstance(parsed, dict) else [])
    proposals = response.get("segments", [])
    annotated = set()
    for sid in involved:
        segment = resolve(sid)
        if segment is not None and segment["id"] not in annotated:
            segment["evidence"].append({"task_key": task_key, "kind": "refinement",
                                        "proposals": proposals, "proxy_start_s": job["context_start_s"]})
            annotated.add(segment["id"])
    linked = set()
    for link in links:
        left_id, right_id = link.get("left_id"), link.get("right_id")
        if left_id not in involved or right_id not in involved or left_id == right_id:
            raise ValueError("复核链接引用了本次候选之外的动作")
        if link.get("same_action") is not True:
            continue
        left, right = resolve(left_id), resolve(right_id)
        if left is None or right is None or left is right or set(left["source_windows"]) & set(right["source_windows"]):
            continue
        seam = job.get("seam_s")
        left, right = sorted((left, right), key=lambda s: (s["start_s"], s["end_s"]))
        if (seam is None or not left["start_s"] <= seam <= left["end_s"] + 1e-6
                or not right["start_s"] - 1e-6 <= seam <= right["end_s"]
                or abs(left["end_s"] - right["start_s"]) > 1e-6):
            continue
        origins = sorted(set(left["origin_ids"] + right["origin_ids"]))
        reasons = sorted((set(left["review_reasons"]) | set(right["review_reasons"])) - {"window_continuation"})
        merged = {**left, "id": digest({"origins": origins})[:24], "origin_ids": origins,
                  "start_s": min(left["start_s"], right["start_s"]),
                  "end_s": max(left["end_s"], right["end_s"]),
                  "source_windows": sorted(set(left["source_windows"] + right["source_windows"])),
                  "review_reasons": reasons, "review_required": bool(reasons),
                  "evidence": left["evidence"] + right["evidence"] + [{"task_key": task_key, "kind": "merge", "link": link}]}
        # 使用覆盖接缝的局部复核描述；端点仍以看到完整动作的初标为准。
        for proposal in proposals:
            if job["context_start_s"] + proposal["start"] <= seam < job["context_start_s"] + proposal["end"]:
                merged["caption"] = proposal["caption"]
                break
        del available[left["id"]]
        del available[right["id"]]
        available[merged["id"]] = merged
        linked.update(origins)
    for sid in involved - linked:
        segment = resolve(sid)
        if segment is not None:
            reason = "boundary_requires_review" if "seam_s" in job else "uncertain_observation"
            segment["review_reasons"] = sorted(set(segment["review_reasons"] + [reason]))
            segment["review_required"] = True
    return sorted(available.values(), key=lambda s: (s["start_s"], s["end_s"], s["id"]))


def run_caption(manifest, output, settings=None, *, client=None, progress=print):
    from .media import plan_windows
    from .model import CaptionClient
    from .settings import validate_settings

    cfg = validate_settings(settings or {})
    client_supplied = client is not None
    if not client_supplied and not cfg.get("service_accounting") and not cfg["allow_unattested_service"]:
        raise ValueError("生产 caption 需要 service_accounting 绑定实际模型版本；外部开发服务须显式设置 allow_unattested_service")
    runtime_attestation = None
    if cfg.get("service_accounting"):
        runtime_attestation = json.loads(Path(cfg["service_accounting"]).read_text())
        for key, expected in (("model_id", cfg["model"]["id"]), ("revision", cfg["model"]["revision"]),
                              ("runtime_revision", cfg["model"]["runtime_revision"]),
                              ("processor_revision", cfg["model"]["processor_revision"]),
                              ("base_url", cfg["model"]["base_url"].rstrip("/"))):
            if runtime_attestation.get(key) != expected:
                raise ValueError("模型服务运行记录与配置不匹配：" + key)
        runtime_sha = runtime_attestation.get("runtime_content_sha256")
        if not isinstance(runtime_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", runtime_sha):
            raise ValueError("模型服务未记录可核对的运行时内容摘要")
        if cfg["model"].get("runtime_content_sha256") not in (None, runtime_sha):
            raise ValueError("配置与实际模型服务的运行时内容摘要不一致")
        cfg["model"]["runtime_content_sha256"] = runtime_sha
    client = client if client is not None else CaptionClient(cfg)
    sources = collect_sources(manifest, cfg)
    root = Path(output).expanduser().resolve()
    for source in sources:
        if Path(source["video_path"]).is_relative_to(root):
            raise ValueError("源视频不能放在 caption 输出目录内")
    with _run_lock(root):
        run_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
        version = _code_version()
        reusable = runtime_attestation is not None or client_supplied
        cache_version = version if reusable else version + "+unattested-" + run_id
        summary = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "status": "running",
                   "started_at": time.time(), "sessions": {}, "task_count": 0, "cached_tasks": 0,
                   "model": {k: v for k, v in cfg["model"].items() if k != "api_key_env"},
                   "gpu_hours": None, "gpu_accounting": "use the model service lifecycle record, not HTTP task duration",
                   "service_accounting_path": cfg.get("service_accounting"),
                   "runtime_attestation": runtime_attestation,
                   "runtime_attestation_status": "verified" if runtime_attestation else "unattested",
                   "cache_reuse_allowed": reusable,
                   "is_ground_truth": False, "semantic_quality": "unverified"}
        store = TaskStore(root / "cache")
        guard, new_commits = None, set()

        def persist():
            write_json(root / "runs" / f"{run_id}.json", summary)
            write_json(root / "latest-run.json", summary)

        def execute(task, callback):
            result = _execute(store, task, cfg, callback,
                              validate_source=guard.check if guard else None, on_commit=new_commits.add)
            summary["task_count"] += 1
            summary["cached_tasks"] += bool(result.get("cached"))
            return result

        persist()
        for source in sources:
            guard, new_commits = None, set()
            sid = source["session_id"]
            state = {"session_id": sid, "status": "running", "stage": "index", "completed_windows": 0}
            summary["sessions"][sid] = state
            persist()
            report = {"schema_version": SCHEMA_VERSION, "source": dict(source), "segments": [], "windows": [],
                      "quality": {"semantic_accuracy": "unverified", "is_ground_truth": False}, "provenance": {
                          "code_version": version, "recipe": RECIPE_VERSION, "settings": quality_settings(cfg),
                          "time_basis": "source_pts_seconds", "prompt": PROMPT,
                          "runtime_attestation_status": "verified" if runtime_attestation else "unattested"}}
            try:
                video = Path(source["video_path"])
                before = video.stat()
                source_sha = file_digest(video)
                if source.get("source_sha256") and source_sha != source["source_sha256"]:
                    raise ValueError("清单中的源视频 SHA256 已失效")
                if (before.st_size, before.st_mtime_ns) != (video.stat().st_size, video.stat().st_mtime_ns):
                    raise ValueError("源视频在计算指纹期间发生变化")
                report["source"].update(sha256=source_sha, size_bytes=before.st_size, mtime_ns=before.st_mtime_ns)
                guard = SourceGuard(video, source_sha, before)
                guard.check()
                task = _task(sid, "caption_index", source_sha, cfg, cache_version, None)

                def build_index(directory):
                    value = index_video(video, decoder_threads=cfg.get("decoder_threads", cfg.get("proxy", {}).get("decoder_threads", 1)))
                    write_json(directory / "index.json", value)
                    return {"index": str(directory / "index.json")}

                indexed = execute(task, build_index)
                if indexed["status"] != "succeeded":
                    raise RuntimeError(indexed.get("error", "视频索引失败"))
                index = json.loads(Path(artifact(indexed, "index")).read_text())
                index["video_path"] = str(video)
                report["source"].update(start_s=index["start_s"], end_s=index["end_s"])
                bounds = source.get("start_s", index["start_s"]), source.get("end_s", index["end_s"])
                if bounds[0] < index["start_s"] - 1e-6 or bounds[1] > index["end_s"] + 1e-6:
                    raise ValueError("指定区间超出源视频 PTS 范围")
                limited = {**index, "start_s": max(bounds[0], index["start_s"]),
                           "end_s": min(bounds[1], index["end_s"]), "duration_s": bounds[1] - bounds[0]}
                report["source"]["requested_interval"] = {"start_s": limited["start_s"], "end_s": limited["end_s"]}
                windows = plan_windows(limited, cfg)
                state.update(stage="caption", total_windows=len(windows))
                candidates, upstream = [], {"index": task.key}

                def initial_job(window):
                    wt = _task(sid, "caption_generate", source_sha, cfg, cache_version,
                               (window["frame_start"], window["frame_end"]), {"index": task.key},
                               {"window": window, "fps": cfg["sample_fps"]})
                    instruction = PROMPT + f"\nProxy duration: {window['context_end_s'] - window['context_start_s']:.9f} seconds."
                    result = _execute(store, wt, cfg, lambda directory, w=window, p=instruction: _window_artifacts(
                        client, video, index, w, cfg, cfg["sample_fps"], p, directory,
                        attestation=runtime_attestation), validate_source=guard.check, on_commit=new_commits.add)
                    return window, wt, result

                # HTTP 并发单独限流；不申请几何 GPU 槽，也不按请求数重复计算 GPU 成本。
                pool = ThreadPoolExecutor(max_workers=cfg["concurrency"]) if cfg["concurrency"] > 1 else None
                try:
                    completed = pool.map(initial_job, windows) if pool else map(initial_job, windows)
                    for window, wt, result in completed:
                        summary["task_count"] += 1
                        summary["cached_tasks"] += bool(result.get("cached"))
                        record = {**window, "task_key": wt.key, "status": result["status"],
                                  "cached": result.get("cached", False)}
                        if result["status"] == "succeeded":
                            record["artifacts"] = result["artifacts"]
                            proxy_meta = json.loads(Path(artifact(result, "proxy_metadata")).read_text())
                            record["has_source_gaps"] = bool(proxy_meta.get("has_source_gaps"))
                            for number, raw in enumerate(_read_response(result)["segments"]):
                                candidate = _candidate(raw, window, wt.key, number)
                                if candidate:
                                    if record["has_source_gaps"]:
                                        candidate["review_reasons"].append("source_gap")
                                        candidate["review_required"] = True
                                    candidates.append(candidate)
                            upstream[window["window_id"]] = wt.key
                        else:
                            record["error"] = result.get("error", "推理失败")
                        report["windows"].append(record)
                        state["completed_windows"] += 1
                        if progress:
                            progress(f"caption {sid}：{state['completed_windows']}/{len(windows)} 个窗口")
                        persist()
                finally:
                    if pool:
                        pool.shutdown(wait=True, cancel_futures=True)
                report["segments"] = sorted(candidates, key=lambda s: (s["start_s"], s["end_s"], s["id"]))
                report["refinements"] = []
                initial = {s["id"]: copy.deepcopy(s) for s in candidates}
                for job in _refine_jobs(candidates, windows, limited, cfg):
                    if any(w["status"] != "succeeded" and w["core_start_s"] < job["core_end_s"]
                           and w["core_end_s"] > job["core_start_s"] for w in report["windows"]):
                        report["refinements"].append({**job, "status": "blocked", "error": "初标窗口失败"})
                        continue
                    context = [initial[i] for i in job["candidate_ids"]]
                    rt = _task(sid, "caption_refine", source_sha, cfg, cache_version,
                               (job["frame_start"], job["frame_end"]), upstream,
                               {"window": job, "fps": cfg["refine_fps"], "candidates": context})
                    instructions = PROMPT + "\nRecheck these candidate actions against the video. " + (
                        "Also return links:[{left_id,right_id,same_action:true|false|null}]. "
                        "Use true ONLY for the same continuous occurrence across the seam, never merely similar "
                        "or repeated actions. All candidate times below are SOURCE PTS; subtract proxy_start_s "
                        "to compare. Return new segments in PROXY-relative seconds.\n") + json.dumps({
                            "proxy_start_s": job["context_start_s"], "candidates": context}, ensure_ascii=False)
                    result = execute(rt, lambda directory, w=job, p=instructions: _window_artifacts(
                        client, video, index, w, cfg, cfg["refine_fps"], p, directory,
                        attestation=runtime_attestation))
                    record = {**job, "task_key": rt.key, "status": result["status"]}
                    if result["status"] == "succeeded":
                        record["artifacts"] = result["artifacts"]
                        response = _read_response(result)
                        try:
                            report["segments"] = _apply_refinement(report["segments"], job, response, rt.key)
                        except ValueError as exc:
                            record.update(status="failed", error=str(exc))
                    else:
                        record["error"] = result.get("error", "局部复核失败")
                    if record["status"] != "succeeded":
                        for segment in report["segments"]:
                            if set(segment["origin_ids"]) & set(job["candidate_ids"]):
                                segment["review_required"] = True
                                segment["review_reasons"] = sorted(set(segment["review_reasons"] + ["refinement_failed"]))
                    report["refinements"].append(record)
                    persist()
                failed = [w for w in report["windows"] + report["refinements"] if w["status"] != "succeeded"]
                report["status"] = ("partial" if any(w["status"] == "succeeded" for w in report["windows"])
                                    else "failed") if failed else "succeeded"
                report["quality"].update(failed_windows=len(failed),
                    generated_segments=len(report["segments"]),
                    review_required=sum(s["review_required"] for s in report["segments"]),
                    structural_validation="passed" if not failed else "partial",
                    coverage_complete=not failed)
                guard.check(full=True)
            except Exception as exc:
                report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                report["quality"].update(coverage_complete=False, structural_validation="failed")
                if guard and guard.changed:
                    report["invalidated_tasks"] = _invalidate_commits(store, new_commits, run_id)
                    report["quality"]["source_changed"] = True
            report["result_version"] = digest({"source": report["source"], "segments": report["segments"],
                                                "windows": [{k: v for k, v in w.items() if k != "cached"}
                                                            for w in report["windows"]],
                                                "refinements": report.get("refinements", []),
                                                "provenance": report["provenance"], "status": report["status"]})
            destination = root / "caption-runs" / run_id / "sessions" / sid / "captions.json"
            write_json(destination, report)
            write_json(destination.with_name("quality.json"), report["quality"])
            write_json(destination.with_name("provenance.json"), report["provenance"])
            state.update(status=report["status"], stage="completed", report_path=str(destination),
                         result_version=report["result_version"], error=report.get("error"))
            persist()
        statuses = [s["status"] for s in summary["sessions"].values()]
        if cfg.get("service_accounting"):
            try:
                costs = _check_service_instance(cfg, runtime_attestation)
                if costs.get("status") in {"stopped", "exited", "failed"} and costs.get("finished_at") is not None:
                    hours = costs.get("gpu_hours")
                    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours < 0:
                        raise ValueError("服务 GPU 小时无效")
                    summary["gpu_hours"] = hours
                summary["service_metrics"] = costs
                summary["gpu_accounting"] = "complete service lifetime, including load and idle; not attributable per task"
            except (OSError, ValueError, TypeError, KeyError) as exc:
                summary["gpu_accounting_warning"] = str(exc)
        summary.update(status="succeeded" if all(s == "succeeded" for s in statuses) else
                       ("failed" if all(s == "failed" for s in statuses) else "partial"),
                       finished_at=time.time(), succeeded=statuses.count("succeeded"),
                       partial=statuses.count("partial"), failed=statuses.count("failed"))
        persist()
        return summary
