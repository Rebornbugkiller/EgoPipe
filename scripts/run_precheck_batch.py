#!/usr/bin/env python3
"""固定 20 条正式视频的小批监督器；默认只显示计划，--execute 才运行。"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import re
import signal
import sqlite3
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from ego_pipeline.cluster import require_local_database
from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import dispatch
from ego_pipeline.precheck.output import publish, write_jsonl
from ego_pipeline.precheck.service import (
    load_snapshot,
    output_lock,
    read_jsonl,
    run_precheck,
    technical_identity,
)
from ego_pipeline.precheck.settings import load_settings, policy_key
from ego_pipeline.precheck.v2_policy import deduplicate_intervals
from ego_pipeline.store import write_json

IMPORT_ID = "64b19c6e4bc4c75d8b99b7ee1d67bef54c43216591d90b14e262570cf1f0b2c1"
TOTAL_SOURCES = 20
MAX_CRASH_LAUNCHES = 3


def make_plan(manifest, config, output, *, geometry_config=None, caption_config=None,
              workers=4, max_annotation_workers=2, selection=None, dispatch_output=None):
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers 必须在 1 到 16 之间")
    if type(max_annotation_workers) is not int or not 1 <= max_annotation_workers <= 16:
        raise ValueError("max-annotation-workers 必须在 1 到 16 之间")
    manifest, config, root = Path(manifest).resolve(), Path(config).resolve(), Path(output).resolve()
    ledger = Path(dispatch_output).resolve() if dispatch_output else root / "dispatch"
    require_local_database(ledger / "dispatch.sqlite")
    rows = read_jsonl(manifest)
    if len(rows) != TOTAL_SOURCES:
        raise ValueError("监督器只接受固定 20 条正式视频")
    seen = set()
    for row in rows:
        sid = row.get("source_id")
        provenance = row.get("provenance", {})
        metadata = provenance.get("metadata", {}) if isinstance(provenance, dict) else {}
        original_path = metadata.get("source_local_path") if isinstance(metadata, dict) else None
        video = row.get("video_path")
        if (not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid)
                or sid in seen or not isinstance(provenance, dict) or not isinstance(metadata, dict)
                or provenance.get("catalog_import_id") != IMPORT_ID
                or metadata.get("video_id") != sid or not isinstance(video, str)
                or not Path(video).is_absolute()
                or not isinstance(original_path, str) or not Path(original_path).is_absolute()
                or Path(original_path).resolve() != Path(video).resolve()):
            raise ValueError("每条输入必须保留唯一原 source_id、正式导入批次和原视频路径")
        if Path(video).resolve().is_relative_to(root):
            raise ValueError("原视频不能位于监督器输出目录中")
        seen.add(sid)
    settings = load_settings(config)
    if settings.get("schema_version") != "ego.precheck.v2" or settings["mode"] != "enforce":
        raise ValueError("小批监督器要求 v2 enforce 配置")
    inputs = {"manifest": {"path": str(manifest), "sha256": file_digest(manifest)},
              "precheck": {"path": str(config), "sha256": file_digest(config)}}
    for name, path in (("geometry", geometry_config), ("caption", caption_config)):
        if path:
            source = Path(path).resolve()
            inputs[name] = {"path": str(source), "sha256": file_digest(source)}
    if not geometry_config and not caption_config:
        raise ValueError("至少提供 geometry-config 或 caption-config")
    if geometry_config:
        from ego_pipeline.config import load_config

        geometry = load_config(geometry_config)
        if geometry["scheduler"] != "streaming" or not geometry["long_video"]["enabled"]:
            raise ValueError("几何自动派发必须显式启用 streaming 和 long_video")
    if caption_config:
        from ego_pipeline.caption.settings import load_settings as caption_settings

        caption_settings(caption_config)
    if selection:
        selection = Path(selection).resolve()
        proof = json.loads(selection.read_text())
        if (not isinstance(proof, dict) or not isinstance(proof.get("members"), list)
                or any(not isinstance(row, dict) for row in proof["members"])
                or proof.get("manifest_sha256") != inputs["manifest"]["sha256"]
                or proof.get("import_id") != IMPORT_ID or proof.get("count") != TOTAL_SOURCES
                or {r.get("source_id") for r in proof.get("members", [])} != seen
                or len(proof.get("members", [])) != TOTAL_SOURCES):
            raise ValueError("selection 证明与本次 20 条正式清单不一致")
        inputs["selection"] = {"path": str(selection), "sha256": file_digest(selection)}
    if any(Path(item["path"]).is_relative_to(root) for item in inputs.values()):
        raise ValueError("输入和配置不能放在本次输出目录内")
    plan = {"schema_version": "ego.precheck.batch-plan.v1", "execute": False,
            "output": str(root), "dispatch_output": str(ledger), "import_id": IMPORT_ID, "inputs": inputs,
            "admission_policy": settings.get("admission_policy", "technical_only"),
            "total_sources": TOTAL_SOURCES, "source_ids": [r["source_id"] for r in rows],
            "workers": workers, "max_annotation_workers": max_annotation_workers,
            "dispatch_storage": "local_ssd_required", "quality_accuracy_claim": False,
            "_rows": rows, "_settings": settings}
    plan["batch_id"] = digest({k: plan[k] for k in ("inputs", "source_ids", "import_id", "dispatch_output")})
    return plan


def _check_inputs(plan):
    for name, item in plan["inputs"].items():
        if file_digest(item["path"]) != item["sha256"]:
            raise ValueError("批次输入或配置发生变化：" + name)


def _freeze(plan, root):
    """只复制本批配置和清单；模型服务与原视频保持现状。"""
    directory = root / "configs"
    directory.mkdir(exist_ok=True)
    frozen = {}
    for name, item in plan["inputs"].items():
        if name == "precheck":
            continue
        source = Path(item["path"])
        target = directory / (name + source.suffix)
        payload = source.read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise ValueError("已冻结的批次文件被修改：" + name)
        else:
            with target.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        frozen[name] = str(target)
    settings = copy.deepcopy(plan["_settings"])
    path = directory / "precheck.json"
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise ValueError("已冻结的预检配置被修改")
    else:
        write_json(path, settings)
    frozen["precheck"] = str(path)
    return frozen, settings


def _failed_report(row, config, shard, error):
    analysis = {"status": "error", "media_invalid": False, "metric_computation_status": "unavailable",
                "coverage": {"decode": "none"}, "metadata": {}, "metrics": {}, "evidence": [],
                "issues": ["source_execution_failed"],
                "execution_error": {"type": type(error).__name__, "message": str(error)}}
    write_json(Path(shard) / "failure-analysis" / "analysis.json", analysis)
    routes = {route: {"decision": "error", "reasons": ["source_execution_failed"], "intervals": [],
                      "durations_s": {}, "validation_status": "engineering_only"}
              for route in ("handpose", "caption")}
    source = {**row, "input_path": row["video_path"], "sha256": None}
    return {"schema_version": "ego.precheck.v2", "source": source, "analysis": analysis,
            "admission_policy": config.get("admission_policy", "technical_only"),
            "analysis_dir": str(Path(shard) / "failure-analysis"), "analysis_key": digest([row["source_id"], analysis]),
            "technical_key": digest({"source_sha256": source.get("sha256"), "recipe": technical_identity(config)}),
            "policy_key": policy_key(config), "rules_revision": config["technical_revision"],
            "routes": routes, "base_routes": copy.deepcopy(routes), "created_at": time.time(),
            "report_id": digest([source, analysis]), "cost": {},
            "validation_status": "engineering_only", "quality_accuracy_claim": False}


def _inspect_one(row, root, config):
    sid = row["source_id"]
    manifest = root / "source-inputs" / (sid + ".jsonl")
    manifest.parent.mkdir(exist_ok=True)
    if manifest.exists():
        if read_jsonl(manifest) != [row]:
            raise ValueError("分片输入与冻结批次不一致")
    else:
        write_jsonl(manifest, [row])
    shard = root / "shards" / sid
    try:
        run_precheck(manifest=manifest, output=shard, config=config)
        _, reports, _ = load_snapshot(shard)
        if len(reports) != 1 or reports[0]["source"]["source_id"] != sid:
            raise ValueError("分片报告不属于预期来源")
        return reports[0]
    except Exception as error:
        report = _failed_report(row, config, shard, error)
        write_json(root / "source-failures" / (sid + ".json"), report)
        return report


def _aggregate(root, reports, config, progress):
    qc = root / "qc"
    # Admission verification holds the same lock while reading complete source/archive
    # hashes. A finished source must wait for that reader, not fail the whole batch.
    with output_lock(qc, wait=True):
        values = copy.deepcopy(list(reports.values()))
        deduplicate_intervals(values)
        snapshot = qc / "runs" / uuid.uuid4().hex
        summary = publish(snapshot, values, config, {"scope": "completed_source_shards", "money": None})
        summary.update(source_progress=progress, qc_complete=progress["completed"] == TOTAL_SOURCES,
                       batch_complete=False, annotation_completion="see_batch_state")
        write_json(snapshot / "summary.json", summary)
        write_json(snapshot / "batch-progress.json", progress)
        write_json(qc / "latest.json", {"snapshot": str(snapshot), "summary": summary})
    return str(snapshot)


def _job_rows(root, dispatch_output=None):
    path = (Path(dispatch_output) if dispatch_output else root / "dispatch") / "dispatch.sqlite"
    if not path.is_file():
        return []
    with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("SELECT * FROM jobs")]
    config_path = Path(root).resolve() / "configs" / "precheck.json"
    if config_path.is_file() and load_settings(config_path).get("admission_policy") == "technical_only":
        # A shared ledger retains prior model-gated jobs. They protect their ranges,
        # but must neither run nor keep this replacement batch alive indefinitely.
        rows = [row for row in rows if json.loads(row["payload"]).get("precheck_config") == str(config_path)]
    return rows


def _launch_reserved(root, maximum, dispatch_output=None):
    """补位只启动已登记任务；worker 自己核对完整准入与并发容量。"""
    config_path = Path(root).resolve() / "configs" / "precheck.json"
    scope = ({"precheck_config": config_path} if config_path.is_file()
             and load_settings(config_path).get("admission_policy") == "technical_only" else {})
    return dispatch.launch_pending(Path(dispatch_output) if dispatch_output else root / "dispatch",
                                   max_workers=maximum, **scope)


def _job_progress(root, dispatch_output=None):
    rows = _job_rows(root, dispatch_output)
    counts = {key: 0 for key in ("prepared", "running", "stale_admission", "complete", "failed", "superseded_unstarted")}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    return {"counts": counts, "failed_jobs": [r["job_key"] for r in rows if r["state"] == "failed"],
            "pending_jobs": [r["job_key"] for r in rows if r["state"] == "stale_admission"],
            "remaining": sum(counts.get(s, 0) for s in ("prepared", "running"))}


def _protected_unfinished(result, ledger):
    """历史占位仍未完成时，补送任务排空不能冒充原片已经标完。"""
    keys = {item["job_key"] for pending in result.get("overlap_pending", [])
            for item in pending.get("conflicts", []) if item.get("job_key")}
    database = Path(ledger) / "dispatch.sqlite"
    if not keys or not database.is_file():
        return []
    with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("SELECT * FROM jobs") if row["job_key"] in keys]
    blocked = []
    for row in rows:
        if row["state"] == "complete":
            continue
        entry = json.loads(row["payload"])["entry"]
        blocked.append({"job_key": row["job_key"], "state": row["state"], "route": row["route"],
                        "source_id": entry["source_id"], "start_s": row["start_s"], "end_s": row["end_s"],
                        "source_frame_range": entry.get("source_frame_range")})
    return sorted(blocked, key=lambda row: row["job_key"])


def execute_plan(plan, *, poll_seconds=5., stop_event=None):
    """仅此函数执行新批次；调用方负责显式 --execute。"""
    _check_inputs(plan)
    root = Path(plan["output"])
    ledger = Path(plan["dispatch_output"])
    state_path = root / "batch-state.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else None
    if root.exists() and previous is None:
        raise ValueError("输出目录已存在但没有本批状态，拒绝混入旧输出")
    if previous and previous.get("batch_id") != plan["batch_id"]:
        raise ValueError("恢复输入或配置与已有批次不同")
    root.mkdir(parents=True, exist_ok=True)
    stopped = stop_event or threading.Event()
    with (root / ".batch.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("同一小批已有监督器运行") from error
        frozen, config = _freeze(plan, root)
        frozen_hashes = {name: file_digest(path) for name, path in frozen.items()}
        state = {"schema_version": "ego.precheck.batch-state.v1", "batch_id": plan["batch_id"],
                 "admission_policy": config.get("admission_policy", "technical_only"),
                 "pid": os.getpid(), "pid_start": dispatch._start(os.getpid()), "started_at": time.time(),
                 "phase": "running", "exit_status": None, "batch_complete": False,
                 "dispatch_output": str(ledger),
                 "dispatch_scope": ("current_precheck_config" if config.get("admission_policy") == "technical_only"
                                    else "shared_ledger"),
                 "inputs": plan["inputs"], "frozen": frozen, "frozen_sha256": frozen_hashes,
                 "source_progress": {"completed": 0, "total": TOTAL_SOURCES, "running": [], "pending": plan["source_ids"]},
                 "source_failures": [], "dispatch": {"counts": {}, "remaining": 0},
                 "launch_attempts": (previous or {}).get("launch_attempts", {}),
                 "admission_refresh_attempts": (previous or {}).get("admission_refresh_attempts", []),
                 "quality_accuracy_claim": False}
        write_json(root / "supervisor.pid.json", {"pid": state["pid"], "pid_start": state["pid_start"]})
        reports = {}
        for row in plan["_rows"]:
            path = root / "completed-sources" / (row["source_id"] + ".json")
            if path.is_file():
                report = json.loads(path.read_text())
                if report["source"]["source_id"] != row["source_id"]:
                    raise ValueError("恢复报告来源不一致")
                reports[row["source_id"]] = report
        pending = [row for row in plan["_rows"] if row["source_id"] not in reports]
        futures = {}
        error = None
        last_pump = 0.

        def persist():
            state["source_progress"] = {"completed": len(reports), "total": TOTAL_SOURCES,
                "running": sorted(futures.values()), "pending": [row["source_id"] for row in pending]}
            state["source_failures"] = [sid for sid, report in reports.items() if report["analysis"].get("status") != "complete"]
            state["dispatch"] = _job_progress(root, ledger)
            state["protected_unfinished_intervals"] = _protected_unfinished(state.get("latest_dispatch", {}), ledger)
            state["updated_at"] = time.time()
            write_json(state_path, state)

        def record_launches(values):
            for value in values if isinstance(values, list) else values.get("launched", []):
                key = value["job_key"]
                state["launch_attempts"][key] = state["launch_attempts"].get(key, 0) + 1

        def guard():
            _check_inputs(plan)
            for name, path in frozen.items():
                if file_digest(path) != frozen_hashes[name]:
                    raise ValueError("冻结配置或清单发生变化：" + name)

        def pump(new_snapshot=False):
            nonlocal last_pump
            if stopped.is_set() or not (root / "qc" / "latest.json").is_file():
                return
            guard()
            for row in _job_rows(root, ledger):
                if (row["state"] == "running" and (not row["pid"] or dispatch._start(row["pid"]) != row["pid_start"])
                        and state["launch_attempts"].get(row["job_key"], 0) >= MAX_CRASH_LAUNCHES):
                    with dispatch._db(ledger) as db:
                        db.execute("UPDATE jobs SET state='failed',updated=? WHERE job_key=? AND state='running'",
                                   (time.time(), row["job_key"]))
                    write_json(ledger / "jobs" / row["job_key"] / "supervisor-failure.json",
                               {"reason": "worker_crash_retry_exhausted", "quality_accuracy_claim": False})
            stale = [row for row in _job_rows(root, ledger) if row["state"] == "stale_admission"]
            refresh = digest({"snapshot": str(load_snapshot(root / "qc")[0]),
                              "stale": sorted((row["job_key"], row["updated"], row["payload"]) for row in stale)})
            if new_snapshot or (stale and refresh not in state["admission_refresh_attempts"]):
                if config.get("admission_policy") == "technical_only" and (ledger / "dispatch.sqlite").is_file():
                    # Retire only proven never-started reservations for sources already
                    # verified in this snapshot; completed/running/real failures remain.
                    state["latest_retirement"] = dispatch.retire_unstarted_reservations(
                        ledger, root / "qc", frozen["precheck"])
                result = dispatch.dispatch_once(root / "qc", frozen["precheck"], ledger,
                    geometry_config=frozen.get("geometry"), caption_config=frozen.get("caption"),
                    max_workers=plan["max_annotation_workers"], launch=True)
                if refresh not in state["admission_refresh_attempts"]:
                    state["admission_refresh_attempts"].append(refresh)
                state["latest_dispatch"] = result
                record_launches(result.get("launched", []))
            else:
                record_launches(_launch_reserved(root, plan["max_annotation_workers"], ledger))
            last_pump = time.monotonic()

        try:
            persist()
            if reports:
                state["qc_snapshot"] = _aggregate(root, reports, config, state["source_progress"])
                pump(True)
            with ThreadPoolExecutor(max_workers=plan["workers"], thread_name_prefix="precheck-source") as pool:
                while pending or futures or _job_progress(root, ledger)["remaining"]:
                    if not stopped.is_set():
                        guard()
                        while pending and len(futures) < plan["workers"] and not stopped.is_set():
                            row = pending.pop(0)
                            futures[pool.submit(_inspect_one, row, root, config)] = row["source_id"]
                    if futures:
                        done, _ = wait(futures, timeout=min(1., poll_seconds), return_when=FIRST_COMPLETED)
                        for future in sorted(done, key=lambda item: futures[item]):
                            sid = futures.pop(future)
                            try:
                                report = future.result()
                            except Exception as source_error:
                                row = next(row for row in plan["_rows"] if row["source_id"] == sid)
                                report = _failed_report(row, config, root / "shards" / sid, source_error)
                            reports[sid] = report
                            write_json(root / "completed-sources" / (sid + ".json"), report)
                            persist()
                            state["qc_snapshot"] = _aggregate(root, reports, config, state["source_progress"])
                            pump(True)
                            print(json.dumps({"event": "source_completed", "source_id": sid,
                                "completed": len(reports), "total": TOTAL_SOURCES, "batch_complete": False}), flush=True)
                    elif stopped.is_set():
                        break
                    else:
                        stopped.wait(min(1., poll_seconds))
                    if time.monotonic() - last_pump >= poll_seconds:
                        pump()
                    state["phase"] = "stopping" if stopped.is_set() else "draining" if not pending and not futures else "running"
                    persist()
            persist()
            state["batch_complete"] = (len(reports) == TOTAL_SOURCES and not stopped.is_set()
                and not state["dispatch"]["remaining"] and not state["dispatch"].get("pending_jobs")
                and not state["protected_unfinished_intervals"])
            state["phase"] = "interrupted" if stopped.is_set() else "attention_required" if (
                state["dispatch"].get("pending_jobs") or state["protected_unfinished_intervals"]) else "finished_with_failures" if (
                state["source_failures"] or state["dispatch"]["failed_jobs"]) else "finished"
            state["exit_status"] = (143 if stopped.is_set() else 2 if state["phase"] == "attention_required"
                                    else 1 if state["phase"] == "finished_with_failures" else 0)
        except Exception as failure:
            error = failure
            stopped.set()
            state.update(phase="failed", exit_status=1, error={"type": type(failure).__name__, "message": str(failure)})
        finally:
            state["finished_at"] = time.time()
            persist()
        if error is not None:
            raise error
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "config", "output"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--geometry-config")
    parser.add_argument("--caption-config")
    parser.add_argument("--selection")
    parser.add_argument("--dispatch-output", help="复用本次小批已有的本地派发账本；默认 output/dispatch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-annotation-workers", type=int, default=2)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    stopped = threading.Event()
    previous_handlers = {}
    try:
        plan = make_plan(args.manifest, args.config, args.output, geometry_config=args.geometry_config,
                         caption_config=args.caption_config, workers=args.workers,
                         max_annotation_workers=args.max_annotation_workers, selection=args.selection,
                         dispatch_output=args.dispatch_output)
        if not args.execute:
            print(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}, ensure_ascii=False, indent=2))
            return 0
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, lambda *_: stopped.set())
        result = execute_plan(plan, stop_event=stopped)
        print(json.dumps(result, ensure_ascii=False))
        return result["exit_status"]
    except (OSError, ValueError, RuntimeError) as error:
        print("预检小批监督器失败：" + str(error), file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
