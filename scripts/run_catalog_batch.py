#!/usr/bin/env python3
"""正式全库监督器：单源不可变技术扫描、共享账本送标；默认只显示计划。"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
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
from ego_pipeline.precheck.service import (
    analysis_identity,
    load_snapshot,
    read_jsonl,
    run_precheck,
    source_stat,
    verify_source_identity,
)
from ego_pipeline.precheck.settings import load_settings, policy_key
from ego_pipeline.precheck.v2_policy import verify_artifacts
from ego_pipeline.store import TaskStore, write_json

IMPORT_ID = "64b19c6e4bc4c75d8b99b7ee1d67bef54c43216591d90b14e262570cf1f0b2c1"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
SHA = re.compile(r"[0-9a-f]{64}")


def _protected(path, source_ids):
    if not path:
        return {}, []
    value = json.loads(Path(path).read_text())
    if (not isinstance(value, dict) or value.get("schema_version") != "ego.catalog.protected-sources.v1"
            or value.get("import_id") != IMPORT_ID or not isinstance(value.get("members"), list)):
        raise ValueError("保护来源证明格式或正式导入批次不一致")
    result, evidence = {}, []
    for member in value["members"]:
        if not isinstance(member, dict):
            raise ValueError("保护来源成员必须为对象")
        sid, sha = member.get("source_id"), member.get("source_sha256")
        if sid not in source_ids or sid in result or not isinstance(sha, str) or not SHA.fullmatch(sha):
            raise ValueError("保护来源编号、唯一性或整视频摘要无效")
        routes = member.get("routes", ["handpose", "caption"])
        if not isinstance(routes, list) or not routes or any(not isinstance(r, str) for r in routes) or len(routes) != len(set(routes)) or set(routes) - {"handpose", "caption"}:
            raise ValueError("保护来源的用途必须明确")
        files = member.get("evidence")
        if not isinstance(files, list) or not files:
            raise ValueError("保护来源必须附带已完成提交证据")
        for item in files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError("保护证据必须是路径和SHA对象")
            target = Path(item["path"])
            if not target.is_absolute() or file_digest(target) != item.get("sha256"):
                raise ValueError("保护来源证据文件缺失或摘要变化")
            evidence.append({"path": str(target.resolve()), "sha256": item["sha256"]})
        result[sid] = {**member, "routes": routes}
    return result, evidence


def make_plan(manifest, config, output, *, dispatch_output, geometry_config=None,
              caption_config=None, protected_sources=None, expected_count=14664,
              workers=4, max_annotation_workers=2, min_free_gb=200., idle_timeout_s=600.):
    for name, value, limit in (("workers", workers, 16), ("max_annotation_workers", max_annotation_workers, 16)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(name + " 必须在1到16之间")
    if type(expected_count) is not int or expected_count <= 0:
        raise ValueError("expected-count 必须为正整数；全库默认14664")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in (min_free_gb, idle_timeout_s)) or idle_timeout_s == 0:
        raise ValueError("磁盘保护值须非负，idle-timeout-s须为正数")
    root, ledger = Path(output).resolve(), Path(dispatch_output).resolve()
    require_local_database(root / "source-ledger.sqlite")
    require_local_database(ledger / "dispatch.sqlite")
    paths = {"manifest": manifest, "precheck": config, "geometry": geometry_config,
             "caption": caption_config, "protected_sources": protected_sources}
    inputs = {}
    for name, filename in paths.items():
        if filename:
            source = Path(filename).resolve()
            if source.is_relative_to(root):
                raise ValueError("输入与源配置必须放在本轮输出目录外")
            inputs[name] = {"path": str(source), "sha256": file_digest(source)}
    if not geometry_config and not caption_config:
        raise ValueError("至少配置一种标注用途")
    settings = load_settings(inputs["precheck"]["path"])
    if settings["mode"] != "enforce" or settings["admission_policy"] != "technical_only":
        raise ValueError("全库派发要求新版technical_only enforce技术配置")
    rows, seen = read_jsonl(inputs["manifest"]["path"]), set()
    if len(rows) != expected_count:
        raise ValueError("清单数量不等于expected-count")
    for row in rows:
        sid, video = row.get("source_id"), row.get("video_path")
        prov = row.get("provenance", {})
        meta = prov.get("metadata", {}) if isinstance(prov, dict) else {}
        original = meta.get("source_local_path") if isinstance(meta, dict) else None
        if (not isinstance(sid, str) or not ID.fullmatch(sid) or sid in seen
                or not isinstance(prov, dict) or not isinstance(meta, dict)
                or prov.get("catalog_import_id") != IMPORT_ID or meta.get("video_id") != sid
                or not isinstance(video, str) or not Path(video).is_absolute()
                or not isinstance(original, str) or not Path(original).is_absolute()
                or Path(video).resolve() != Path(original).resolve()
                or row.get("video_id", sid) != sid or row.get("import_id", IMPORT_ID) != IMPORT_ID
                or Path(video).resolve().is_relative_to(root)):
            raise ValueError("正式来源身份、路径、批次或唯一性无效")
        seen.add(sid)
    if geometry_config:
        from ego_pipeline.config import load_config

        geometry = load_config(inputs["geometry"]["path"])
        if geometry["scheduler"] != "streaming" or not geometry["long_video"]["enabled"]:
            raise ValueError("几何配置必须启用streaming和long_video")
    if caption_config:
        from ego_pipeline.caption.settings import load_settings as caption_settings

        caption_settings(inputs["caption"]["path"])
    protected, evidence = _protected(protected_sources, seen)
    if any(Path(item["path"]).is_relative_to(root) for item in evidence):
        raise ValueError("保护来源证据不能置于本轮输出目录内")
    identity = {"inputs": inputs, "import_id": IMPORT_ID, "dispatch_output": str(ledger),
                "expected_count": expected_count, "source_ids": [r["source_id"] for r in rows],
                "analysis_identity": analysis_identity(settings), "policy_key": policy_key(settings)}
    return {"schema_version": "ego.catalog.batch-plan.v1", "execute": False, **identity,
            "batch_id": digest(identity), "output": str(root), "workers": workers,
            "max_annotation_workers": max_annotation_workers, "min_free_gb": float(min_free_gb),
            "idle_timeout_s": float(idle_timeout_s), "protected_source_count": len(protected),
            "_rows": rows, "_settings": settings, "_protected": protected, "_evidence": evidence}


def _guard(plan, frozen=None):
    stamps = plan.setdefault("_guard_stamps", {})
    for item in [*plan["inputs"].values(), *plan["_evidence"]]:
        stat = Path(item["path"]).stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if item["path"] in stamps:
            if stamps[item["path"]] != stamp:
                raise ValueError("本轮输入、配置或保护证据已变化：" + item["path"])
            continue
        if file_digest(item["path"]) != item["sha256"]:
            raise ValueError("本轮输入、配置或保护证据已变化：" + item["path"])
        stamps[item["path"]] = stamp
    for item in (frozen or {}).values():
        stat = Path(item["path"]).stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if item["path"] in stamps:
            if stamps[item["path"]] != stamp:
                raise ValueError("本轮冻结文件已变化")
            continue
        if file_digest(item["path"]) != item["sha256"]:
            raise ValueError("本轮冻结文件已变化")
        stamps[item["path"]] = stamp


def _freeze(plan, root):
    directory = root / "frozen"
    directory.mkdir(exist_ok=True)
    frozen = {}
    for name, item in plan["inputs"].items():
        source = Path(item["path"])
        target = directory / (name + source.suffix)
        data = source.read_bytes()
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("冻结输入与原批次不同")
        else:
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        frozen[name] = {"path": str(target), "sha256": file_digest(target)}
    return frozen


def _source_db(root):
    db = sqlite3.connect(root / "source-ledger.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS sources (source_id TEXT PRIMARY KEY,input_sha TEXT NOT NULL,"
               "state TEXT NOT NULL,record TEXT,annotation_claimed INTEGER NOT NULL DEFAULT 0,updated REAL NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS protected_jobs (job_key TEXT PRIMARY KEY,source_id TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS launch_attempts (job_key TEXT PRIMARY KEY,count INTEGER NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS dispatch_backoff (source_id TEXT PRIMARY KEY,attempts INTEGER NOT NULL,next_retry_at REAL NOT NULL,last_error TEXT NOT NULL)")
    db.commit()
    return db


def _storage(plan):
    checks = []
    for filename in (plan["output"], plan["dispatch_output"]):
        path = Path(filename)
        while not path.exists():
            path = path.parent
        usage = shutil.disk_usage(path)
        checks.append({"path": filename, "free_bytes": usage.free,
                       "minimum_bytes": int(plan["min_free_gb"] * 1024**3)})
    return {"available": all(r["free_bytes"] >= r["minimum_bytes"] for r in checks), "volumes": checks}


def _content_stamps(report):
    """原片和技术档案的 (dev, ino, size, mtime_ns, ctime_ns)；恢复时与登记值比对。"""
    artifact = report.get("analysis_artifacts")
    if not artifact:
        raise ValueError("报告缺少技术归档摘要")
    paths = [report["source"]["video_path"]] if report["source"].get("sha256") else []
    paths += [str(Path(artifact["directory"]) / name) for name in artifact.get("files", {})]
    return {str(Path(p).resolve()): source_stat(p) for p in paths}


def _validate_snapshot(row, qc, config, expected=None, trusted_stamps=None):
    """完整验真原片与档案；恢复时若元信息与上次完整验真一致，则不再整读原片。"""
    snapshot, reports, saved = load_snapshot(qc)
    if saved != config or len(reports) != 1:
        raise ValueError("单源扫描快照与冻结配置或数量不一致")
    report = reports[0]
    source = report["source"]
    if (source["source_id"] != row["source_id"]
            or Path(source["video_path"]).resolve() != Path(row["video_path"]).resolve()
            or source.get("provenance") != row.get("provenance")
            or report.get("admission_policy") != "technical_only"
            or report.get("policy_key") != policy_key(config)):
        raise ValueError("单源扫描身份不一致")
    path = snapshot / "reports" / (row["source_id"] + ".json")
    proof = {"snapshot": str(snapshot), "report_path": str(path), "report_sha256": file_digest(path),
             "source_sha256": source.get("sha256"), "status": report["analysis"]["status"]}
    if expected and any(proof.get(k) != expected.get(k) for k in proof):
        raise ValueError("已完成源的不可变快照发生变化")
    before = _content_stamps(report)
    if not trusted_stamps or before != trusted_stamps:
        if source.get("sha256"):
            verify_source_identity(source["video_path"], source["sha256"])
        verify_artifacts(report)
    # 只登记验真前后都未变的元信息，避免把验真期间被改动的文件记成可信。
    after = _content_stamps(report)
    return report, proof, after if after == before else None


def _technical_routes(report):
    return {route: {"decision": value["decision"], "reasons": value.get("reasons", []),
                    "durations_s": value.get("durations_s", {})}
            for route, value in report["routes"].items() if route in ("handpose", "caption")}


def _scan_one(row, root, config):
    directory = root / "sources" / row["source_id"]
    directory.mkdir(parents=True, exist_ok=True)
    manifest, qc = directory / "input.jsonl", directory / "qc"
    if manifest.exists():
        if read_jsonl(manifest) != [row]:
            raise ValueError("单源输入与本轮固定清单不一致")
    else:
        with manifest.open("x") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    # A crash after publication but before the source-ledger commit reuses this
    # exact source snapshot. It is never republished while its workers use it.
    if not (qc / "latest.json").is_file():
        run_precheck(manifest=manifest, output=qc, config=config)
    report, proof, stamps = _validate_snapshot(row, qc, config)
    return {"input_sha": digest(row), "qc_root": str(qc), **proof, "content_stamps": stamps,
            "technical_routes": _technical_routes(report),
            "technical_holds": {route: report["routes"][route]["decision"] != "pass" for route in ("handpose", "caption")},
            "technical_failure": report["analysis"].get("status") != "complete"
            or report["analysis"].get("coverage", {}).get("decode") != "full"
            or bool(report["analysis"].get("media_invalid"))}


def _job_progress(ledger, config_path):
    if not (ledger / "dispatch.sqlite").is_file():
        return {"counts": {}, "remaining": 0, "active": [], "failed_jobs": [], "stale_jobs": [], "jobs": []}
    with sqlite3.connect((ledger / "dispatch.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute(
            "SELECT job_key,state,pid,pid_start,updated,json_extract(payload,'$.entry.source_id') AS source_id "
            "FROM jobs WHERE json_extract(payload,'$.precheck_config')=? AND state<>'superseded_unstarted'",
            (str(config_path),))]
    counts = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    return {"counts": counts, "remaining": sum(counts.get(s, 0) for s in ("prepared", "running")),
            "active": [r for r in rows if r["pid"] and dispatch._start(r["pid"]) == r["pid_start"]],
            "failed_jobs": [r["job_key"] for r in rows if r["state"] == "failed"],
            "stale_jobs": [r["job_key"] for r in rows if r["state"] == "stale_admission"], "jobs": rows}


def _shared_active(ledger):
    if not (ledger / "dispatch.sqlite").is_file():
        return []
    with sqlite3.connect((ledger / "dispatch.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT job_key,route,pid,pid_start FROM jobs WHERE state='running'")
                if r["pid"] and dispatch._start(r["pid"]) == r["pid_start"]]


def _unfinished_protected(db, ledger):
    keys = [r[0] for r in db.execute("SELECT job_key FROM protected_jobs")]
    if not keys:
        return []
    if not (ledger / "dispatch.sqlite").is_file():
        raise ValueError("已登记的历史占位账本缺失")
    found = {}
    with sqlite3.connect((ledger / "dispatch.sqlite").as_uri() + "?mode=ro", uri=True) as shared:
        shared.row_factory = sqlite3.Row
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            found.update({r["job_key"]: dict(r) for r in shared.execute(
                "SELECT job_key,state,route FROM jobs WHERE job_key IN (" + ",".join("?" for _ in chunk) + ")", chunk)})
    return [found.get(key, {"job_key": key, "state": "missing"}) for key in keys
            if found.get(key, {}).get("state") not in dispatch.TERMINAL_STATES]


def _completion_proof(ledger, key):
    """Check committed outputs once per completed job, never trust a DB flag alone."""
    from ego_pipeline.contracts import Task
    from ego_pipeline.precheck.dispatch_view import DispatchView

    view = DispatchView(ledger)
    job = view.job(key)
    detail = view.detail(key)
    result, summary = detail.get("result", {}), detail.get("summary", {})
    if (job["state"] not in dispatch.TERMINAL_STATES or result.get("status") != job["state"]
            or result.get("annotation_started") is not True or not summary
            or result.get("summary") != summary or not detail.get("result_link_verified")):
        raise ValueError("完成账本缺少对应完整结果、来源或区间证据")
    keys, delivery = [], None
    if job["route"] == "caption" and job["state"] != "complete":
        raise ValueError("Caption 只有完整完成一种终态")
    if job["state"] in {"partial", "rejected"}:
        delivery = dispatch.geometry_outcome(summary)
        if delivery["outcome"] != job["state"] or result.get("delivery") != delivery:
            raise ValueError("部分交付与片段结果分类不一致")
        store_root = Path(summary.get("config", {}).get("task_store_root") or job["annotations"])
        store = TaskStore(store_root)
        for row in delivery["rejected_clips"]:
            errors = summary["sessions"][row["clip_id"]].get("errors") or [summary["sessions"][row["clip_id"]]]
            for error in errors:
                # 确定性拒绝必须在任务库里有对应的终态失败记录，不能只凭摘要声明。
                if not isinstance(error.get("task_key"), str) or store.lookup_rejection(error["task_key"]) is None:
                    raise ValueError("拒绝片段缺少任务库中的确定性拒绝记录")
        leaves = [r for r in summary.get("sessions", {}).values()
                  if not r.get("superseded_by_split") and r.get("status") == "succeeded"]
        keys = [row.get("task_key") for row in leaves]
    elif job["route"] == "caption":
        run, reports = view.caption(job)
        if run.get("status") != "succeeded" or not run.get("finished_at"):
            raise ValueError("Caption未完整结束")
        store_root = job["annotations"] / "cache"
        for report in reports.values():
            if not report.get("quality", {}).get("coverage_complete") or not report.get("windows"):
                raise ValueError("Caption缺少完整窗口覆盖")
            for item in [*report["windows"], *report.get("refinements", [])]:
                if item.get("status") != "succeeded":
                    raise ValueError("Caption包含未成功窗口")
                keys.append(item.get("task_key"))
    else:
        leaves = [r for r in summary.get("sessions", {}).values() if not r.get("superseded_by_split")]
        if (summary.get("termination_reason") != "completed" or not summary.get("finished_at") or not leaves
                or any(summary.get(k, 0) for k in ("failed", "failed_sources", "incomplete", "not_started"))
                or any(r.get("status") != "succeeded" for r in leaves)):
            raise ValueError("几何缺少完整完成摘要")
        store_root = Path(summary.get("config", {}).get("task_store_root") or job["annotations"])
        keys = [row.get("task_key") for row in leaves]
    if not store_root.is_dir():
        raise ValueError("完成标注的任务提交库缺失")
    store, seen, visiting = TaskStore(store_root), set(), set()

    def check(task_key):
        if not isinstance(task_key, str) or not SHA.fullmatch(task_key) or task_key in visiting:
            raise ValueError("完成任务键无效或依赖循环")
        if task_key in seen:
            return
        visiting.add(task_key)
        committed = store.lookup(task_key, verify=True)
        if committed is None:
            raise ValueError("完成标注缺少实际提交产物或摘要校验失败")
        task = Task.from_dict(committed["task"])
        if task.key != task_key:
            raise ValueError("完成提交任务身份不一致")
        for dependency in task.upstream.values():
            check(dependency)
        visiting.remove(task_key)
        seen.add(task_key)

    for key_to_check in keys:
        check(key_to_check)
    return {"job_key": key, "state": job["state"], "verified_at": time.time(), "committed_tasks": len(seen),
            "result_sha256": file_digest(job["directory"] / "result.json"),
            "summary_sha256": file_digest(job["annotations"] / "latest-run.json"),
            **({"rejected_clips": len(delivery["rejected_clips"]),
                "rejected_seconds": delivery["rejected_seconds"]} if delivery else {})}


def _initialize_root(root, batch_id):
    if root.exists():
        state = root / "batch-state.json"
        if not state.is_file() or json.loads(state.read_text()).get("batch_id") != batch_id:
            raise ValueError("输出目录不是本次固定批次，拒绝混入或更改恢复身份")
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = root.with_name("." + root.name + ".initializing-" + uuid.uuid4().hex)
    temporary.mkdir()
    write_json(temporary / "batch-state.json", {"schema_version": "ego.catalog.batch-state.v1",
        "batch_id": batch_id, "phase": "initializing", "batch_complete": False, "annotation_complete": False})
    try:
        # Publish identity together with the directory. A crash before rename
        # leaves no half-initialized output root; after rename it can resume.
        os.rename(temporary, root)
    except OSError:
        shutil.rmtree(temporary)
        state = root / "batch-state.json"
        if not state.is_file() or json.loads(state.read_text()).get("batch_id") != batch_id:
            raise ValueError("输出目录已由其他运行占用") from None


def _sqlite_busy(error):
    return isinstance(error, sqlite3.OperationalError) and (
        getattr(error, "sqlite_errorcode", None) in {5, 6}
        or any(word in str(error).lower() for word in ("locked", "busy")))


def _optional_indexes(ledger, warnings):
    path = ledger / "dispatch.sqlite"
    if not path.is_file():
        return
    try:
        # These are optional performance aids. Never wait for the shared writer
        # or prevent raw scans merely to create an index.
        with sqlite3.connect(path, timeout=.05) as shared:
            shared.execute("PRAGMA busy_timeout=50")
            shared.execute("CREATE INDEX IF NOT EXISTS catalog_jobs_scope_state ON jobs(json_extract(payload,'$.precheck_config'),state)")
            shared.execute("CREATE INDEX IF NOT EXISTS catalog_jobs_source_route ON jobs(source_sha,route,start_s,end_s)")
    except sqlite3.OperationalError as exc:
        if not _sqlite_busy(exc):
            raise
        warnings.append({"code": "optional_dispatch_indexes_skipped", "reason": "sqlite_busy",
                         "at": time.time(), "indexes": ["catalog_jobs_scope_state", "catalog_jobs_source_route"]})


def _execute_plan(plan, *, poll_seconds=5., stop_event=None):
    _guard(plan)
    root, ledger = Path(plan["output"]), Path(plan["dispatch_output"])
    _initialize_root(root, plan["batch_id"])
    stopped = stop_event or threading.Event()
    with (root / ".catalog.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("本批全库监督器已经运行") from exc
        owned = {"pid": os.getpid(), "pid_start": dispatch._start(os.getpid()), "attempt_id": uuid.uuid4().hex}
        plan["_owned_attempt"] = owned
        initializing = json.loads((root / "batch-state.json").read_text())
        initializing.update(owned, phase="initializing", batch_complete=False, annotation_complete=False,
                            started_at=time.time(), exit_status=None)
        write_json(root / "batch-state.json", initializing)
        frozen = _freeze(plan, root)
        config_path = Path(frozen["precheck"]["path"])
        config = load_settings(config_path)
        state = {"schema_version": "ego.catalog.batch-state.v1", "batch_id": plan["batch_id"],
                 "import_id": IMPORT_ID, "total_sources": len(plan["_rows"]), "output": str(root),
                 "dispatch_output": str(ledger), "frozen": frozen, "pid": os.getpid(),
                 "pid_start": owned["pid_start"], "started_at": time.time(),
                 "attempt_id": owned["attempt_id"], "phase": "running", "batch_complete": False,
                 "annotation_complete": False, "exit_status": None, "warnings": []}
        write_json(root / "supervisor.pid.json", {k: state[k] for k in ("pid", "pid_start", "batch_id", "attempt_id")})
        with _source_db(root) as db:
            for row in plan["_rows"]:
                old = db.execute("SELECT input_sha FROM sources WHERE source_id=?", (row["source_id"],)).fetchone()
                if old and old["input_sha"] != digest(row):
                    raise ValueError("source_ledger中来源身份与本轮输入不一致")
                db.execute("INSERT OR IGNORE INTO sources(source_id,input_sha,state,updated) VALUES(?,?,'pending',?)",
                           (row["source_id"], digest(row), time.time()))
            db.commit()
            # Indexes change query cost only, never job identity or eligibility.
            # The shared ledger remains on local disk and retains every old row.
            _optional_indexes(ledger, state["warnings"])
            by_id = {row["source_id"]: row for row in plan["_rows"]}
            if {row[0] for row in db.execute("SELECT source_id FROM sources")} != set(by_id):
                raise ValueError("source_ledger来源集合与本批清单不一致")
            # Validate each committed source once on resume. No historical report
            # can become a new credential without the current source/hash proof.
            for entry in db.execute("SELECT source_id,state,record FROM sources WHERE record IS NOT NULL").fetchall():
                record = json.loads(entry["record"])
                if record.get("input_sha") != digest(by_id[entry["source_id"]]):
                    raise ValueError("完成来源记录身份已变化")
                if record.get("qc_root"):
                    _, _, stamps = _validate_snapshot(by_id[entry["source_id"]], Path(record["qc_root"]), config,
                                                      record, trusted_stamps=record.get("content_stamps"))
                    if stamps and stamps != record.get("content_stamps"):
                        # 旧记录补登记验真元信息，下次恢复不再整读原片。
                        record["content_stamps"] = stamps
                        db.execute("UPDATE sources SET record=? WHERE source_id=?",
                                   (json.dumps(record), entry["source_id"]))
                if record.get("dispatch_result"):
                    proof = record["dispatch_result"]
                    if file_digest(proof["path"]) != proof["sha256"]:
                        raise ValueError("已完成来源派发记录已变化")
            pending = [r["source_id"] for r in db.execute("SELECT source_id FROM sources WHERE state='pending' ORDER BY rowid")]
            ready = [r["source_id"] for r in db.execute("SELECT source_id FROM sources WHERE state='scanned' ORDER BY rowid")]
            futures, failure = {}, None
            last_pump, idle_since = 0., None
            last_signature = None
            dispatch_backoff_until = 0.
            claimed = {r[0] for r in db.execute("SELECT source_id FROM sources WHERE annotation_claimed=1")}
            verified_complete, completion_errors = {}, {}

            def check_completion(key):
                if key not in verified_complete and key not in completion_errors:
                    try:
                        proof = _completion_proof(ledger, key)
                        write_json(root / "completion-proofs" / (key + ".json"), proof)
                        verified_complete[key] = proof
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        completion_errors[key] = str(exc)

            def progress():
                state["storage"] = _storage(plan)
                counts = {r["state"]: r["count"] for r in db.execute("SELECT state,COUNT(*) AS count FROM sources GROUP BY state")}
                state["source_progress"] = {"total": len(by_id), "counts": counts, "running": sorted(futures.values()),
                                             "pending": len(pending), "awaiting_dispatch": len(ready)}
                state["raw_scan_complete"] = not pending and not futures
                jobs = _job_progress(ledger, config_path)
                for job in jobs["jobs"]:
                    if job["state"] in dispatch.TERMINAL_STATES:
                        check_completion(job["job_key"])
                    if (job["state"] in {"running", "failed", *dispatch.TERMINAL_STATES}
                            and job["source_id"] not in claimed):
                        db.execute("UPDATE sources SET annotation_claimed=1 WHERE source_id=?", (job["source_id"],))
                        claimed.add(job["source_id"])
                db.commit()
                state["raw_scan_failure_count"] = db.execute("SELECT COUNT(*) FROM sources WHERE state='scan_failed' OR json_extract(record,'$.technical_failure')=1").fetchone()[0]
                routes = ["handpose" if name == "geometry" else name for name in ("geometry", "caption") if name in frozen]
                state["technical_hold_source_count"] = db.execute(
                    "SELECT COUNT(*) FROM sources WHERE " + " OR ".join("json_extract(record,?)=1" for _ in routes),
                    tuple("$.technical_holds." + route for route in routes)).fetchone()[0]
                state["launch_count"] = db.execute("SELECT COALESCE(SUM(count),0) FROM launch_attempts").fetchone()[0]
                state["dispatch_backoff_source_count"] = db.execute("SELECT COUNT(*) FROM dispatch_backoff WHERE next_retry_at>0").fetchone()[0]
                state["dispatch"] = {k: v for k, v in jobs.items() if k != "jobs"}
                state["shared_active_jobs"] = _shared_active(ledger)
                state["protected_unfinished_intervals"] = _unfinished_protected(db, ledger)
                for row in db.execute("SELECT job_key FROM protected_jobs"):
                    if not any(r["job_key"] == row[0] for r in state["protected_unfinished_intervals"]):
                        check_completion(row[0])
                state["verified_complete_job_count"] = len(verified_complete)
                state["completion_verification_error_count"] = len(completion_errors)
                state["completion_verification_errors"] = [{"job_key": k, "error": v} for k, v in list(completion_errors.items())[:100]]
                state["updated_at"] = time.time()
                write_json(root / "batch-state.json", state)
                return jobs

            def guard():
                _guard(plan, frozen)
                if (root / "STOP").exists():
                    stopped.set()

            def plan_source(sid):
                record = json.loads(db.execute("SELECT record FROM sources WHERE source_id=?", (sid,)).fetchone()[0])
                member = plan["_protected"].get(sid)
                if member and record.get("source_sha256") != member["source_sha256"]:
                    raise ValueError("旧完成来源整视频摘要与新版扫描不一致")
                routes = {name: frozen[name]["path"] for name in ("geometry", "caption") if name in frozen}
                for route in member["routes"] if member else []:
                    routes.pop("geometry" if route == "handpose" else route, None)
                if not routes:
                    record["protected_by"] = {"manifest": frozen.get("protected_sources"), "member": member}
                    status = "protected"
                    db.execute("UPDATE sources SET annotation_claimed=1 WHERE source_id=?", (sid,))
                    claimed.add(sid)
                elif record["technical_failure"]:
                    status = "scan_failed"
                else:
                    result = dispatch.dispatch_once(record["qc_root"], config_path, ledger,
                        geometry_config=routes.get("geometry"), caption_config=routes.get("caption"),
                        max_workers=plan["max_annotation_workers"], launch=False)
                    target = root / "sources" / sid / "dispatch-result.json"
                    write_json(target, result)
                    record["dispatch_result"] = {"path": str(target), "sha256": file_digest(target)}
                    for item in result.get("overlap_pending", []):
                        for conflict in item.get("conflicts", []):
                            if conflict.get("job_key"):
                                db.execute("INSERT OR IGNORE INTO protected_jobs VALUES(?,?)", (conflict["job_key"], sid))
                                if conflict.get("state") in {"running", "failed", *dispatch.TERMINAL_STATES}:
                                    db.execute("UPDATE sources SET annotation_claimed=1 WHERE source_id=?", (sid,))
                                    claimed.add(sid)
                    status = "planned"
                db.execute("UPDATE sources SET state=?,record=?,updated=? WHERE source_id=?",
                           (status, json.dumps(record), time.time(), sid))
                db.execute("UPDATE dispatch_backoff SET next_retry_at=0,last_error='' WHERE source_id=?", (sid,))
                db.commit()

            def backoff(exc, sid=None):
                nonlocal dispatch_backoff_until
                attempts = 1
                if sid:
                    prior = db.execute("SELECT attempts FROM dispatch_backoff WHERE source_id=?", (sid,)).fetchone()
                    attempts += prior[0] if prior else 0
                delay = min(60., .5 * 2 ** min(attempts - 1, 7))
                dispatch_backoff_until = time.time() + delay
                if sid:
                    db.execute("INSERT INTO dispatch_backoff VALUES(?,?,?,?) ON CONFLICT(source_id) DO UPDATE SET attempts=excluded.attempts,next_retry_at=excluded.next_retry_at,last_error=excluded.last_error",
                               (sid, attempts, dispatch_backoff_until, str(exc)))
                    db.commit()
                state["dispatch_wait"] = {"reason": "sqlite_busy", "source_id": sid,
                                          "attempts": attempts, "next_retry_at": dispatch_backoff_until}

            def pump():
                nonlocal last_pump
                jobs = _job_progress(ledger, config_path)
                if not jobs["remaining"]:
                    last_pump = time.monotonic()
                    return
                # A hard crash retains its reservation and result directory. Do
                # not restart forever or turn a real failed result back to prepared.
                for job in jobs["jobs"]:
                    if (job["state"] == "running" and not any(r["job_key"] == job["job_key"] for r in jobs["active"])
                            and (db.execute("SELECT count FROM launch_attempts WHERE job_key=?", (job["job_key"],)).fetchone() or [0])[0] >= 3):
                        with dispatch._db(ledger) as shared:
                            shared.execute("UPDATE jobs SET state='failed',updated=? WHERE job_key=? AND state='running'",
                                           (time.time(), job["job_key"]))
                        write_json(ledger / "jobs" / job["job_key"] / "supervisor-failure.json",
                                   {"reason": "worker_crash_retry_exhausted", "quality_accuracy_claim": False})
                launched = dispatch.launch_pending(ledger, max_workers=plan["max_annotation_workers"], precheck_config=config_path)
                for item in launched:
                    key = item["job_key"]
                    db.execute("INSERT INTO launch_attempts VALUES(?,1) ON CONFLICT(job_key) DO UPDATE SET count=count+1", (key,))
                db.commit()
                last_pump = time.monotonic()

            try:
                progress()
                with ThreadPoolExecutor(max_workers=plan["workers"], thread_name_prefix="catalog-scan") as pool:
                    while True:
                        guard()
                        space = _storage(plan)["available"]
                        if not stopped.is_set() and space:
                            while ready and not stopped.is_set():
                                if time.time() < dispatch_backoff_until:
                                    break
                                guard()
                                if stopped.is_set() or not _storage(plan)["available"]:
                                    break
                                sid = ready.pop(0)
                                retry = db.execute("SELECT next_retry_at FROM dispatch_backoff WHERE source_id=?", (sid,)).fetchone()
                                if retry and retry[0] > time.time():
                                    ready.insert(0, sid)
                                    dispatch_backoff_until = retry[0]
                                    break
                                try:
                                    plan_source(sid)
                                except Exception as exc:
                                    if _sqlite_busy(exc):
                                        # The transaction rolled back or its stable job
                                        # keys were already committed. Reusing dispatch
                                        # safely reconciles either case; never mark a
                                        # source/model failed for a busy control DB.
                                        ready.insert(0, sid)
                                        backoff(exc, sid)
                                        break
                                    write_json(root / "sources" / sid / "dispatch-failure.json", {"type": type(exc).__name__, "error": str(exc)})
                                    db.execute("UPDATE sources SET state='dispatch_failed',updated=? WHERE source_id=?", (time.time(), sid))
                                    db.commit()
                            while pending and len(futures) < plan["workers"] and not stopped.is_set():
                                guard()
                                if stopped.is_set() or not _storage(plan)["available"]:
                                    break
                                sid = pending.pop(0)
                                futures[pool.submit(_scan_one, by_id[sid], root, config)] = sid
                            if (not stopped.is_set() and time.time() >= dispatch_backoff_until
                                    and time.monotonic() - last_pump >= poll_seconds and _storage(plan)["available"]):
                                try:
                                    pump()
                                except sqlite3.OperationalError as exc:
                                    if not _sqlite_busy(exc):
                                        raise
                                    backoff(exc)
                        if futures:
                            done, _ = wait(futures, timeout=min(1., poll_seconds), return_when=FIRST_COMPLETED)
                            for future in done:
                                sid = futures.pop(future)
                                try:
                                    record = future.result()
                                    db.execute("UPDATE sources SET state='scanned',record=?,updated=? WHERE source_id=?",
                                               (json.dumps(record), time.time(), sid))
                                    ready.append(sid)
                                except Exception as exc:
                                    directory = root / "sources" / sid
                                    directory.mkdir(parents=True, exist_ok=True)
                                    write_json(directory / "scan-failure.json", {"type": type(exc).__name__, "error": str(exc)})
                                    db.execute("UPDATE sources SET state='scan_failed',updated=? WHERE source_id=?", (time.time(), sid))
                                db.commit()
                        else:
                            stopped.wait(min(1., poll_seconds))
                        jobs = progress()
                        if stopped.is_set():
                            if not futures:
                                state.update(phase="interrupted", exit_status=143)
                                break
                        elif not pending and not futures and not ready and not jobs["remaining"]:
                            unfinished = state["protected_unfinished_intervals"]
                            counts = state["source_progress"]["counts"]
                            bad = any(counts.get(k, 0) for k in ("scan_failed", "dispatch_failed")) or jobs["failed_jobs"] or state["raw_scan_failure_count"]
                            attention = unfinished or jobs["stale_jobs"] or state["technical_hold_source_count"] or completion_errors
                            state.update(phase="attention_required" if attention else "finished_with_failures" if bad else "finished",
                                         exit_status=2 if attention else 1 if bad else 0,
                                         batch_complete=not attention and not bad,
                                         annotation_complete=not attention and not bad)
                            break
                        elif not state["storage"]["available"]:
                            state["phase"] = "waiting_for_storage"
                        else:
                            state["phase"] = "draining_annotations" if not pending and not futures else "running"
                        signature = digest({"counts": state["source_progress"]["counts"], "jobs": [(r["job_key"], r["state"], r["updated"]) for r in jobs["jobs"]]})
                        if signature != last_signature or jobs["active"] or state["shared_active_jobs"] or futures or not state["storage"]["available"]:
                            idle_since, last_signature = time.monotonic(), signature
                        elif (not stopped.is_set() and idle_since is not None
                              and time.monotonic() - idle_since >= plan["idle_timeout_s"]):
                            state.update(phase="attention_required", exit_status=2, idle_reason="no_source_or_annotation_progress")
                            break
                    # A STOP may leave genuine annotation workers running. Their
                    # reservations and claimed sources remain in both ledgers.
                progress()
            except BaseException as exc:
                failure = exc
                state.update(phase="failed", exit_status=1, error={"type": type(exc).__name__, "message": str(exc)})
            finally:
                state["finished_at"] = time.time()
                progress()
                write_json(root / "attempts" / (state["attempt_id"] + ".json"), state)
            if failure is not None:
                raise failure
            return state


def execute_plan(plan, *, poll_seconds=5., stop_event=None):
    """Record initialization failures too, but never overwrite another owner."""
    plan.pop("_owned_attempt", None)
    try:
        return _execute_plan(plan, poll_seconds=poll_seconds, stop_event=stop_event)
    except BaseException as exc:
        owned = plan.get("_owned_attempt")
        path = Path(plan["output"]) / "batch-state.json"
        if owned and path.is_file():
            state = json.loads(path.read_text())
            if state.get("attempt_id") == owned["attempt_id"] and state.get("batch_id") == plan["batch_id"]:
                state.update(phase="failed", exit_status=1, batch_complete=False, annotation_complete=False,
                             finished_at=time.time(), error={"type": type(exc).__name__, "message": str(exc)})
                write_json(path, state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "output", "dispatch-output"):
        parser.add_argument("--" + name, required=True)
    for name in ("geometry-config", "caption-config", "protected-sources"):
        parser.add_argument("--" + name)
    parser.add_argument("--expected-count", type=int, default=14664)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-annotation-workers", type=int, default=2)
    parser.add_argument("--min-free-gb", type=float, default=200.)
    parser.add_argument("--idle-timeout-s", type=float, default=600.)
    parser.add_argument("--execute", action="store_true")
    args = vars(parser.parse_args(argv))
    execute = args.pop("execute")
    stopped, previous = threading.Event(), {}
    try:
        plan = make_plan(**args)
        if not execute:
            print(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}, ensure_ascii=False, indent=2))
            return 0
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, lambda *_: stopped.set())
        result = execute_plan(plan, stop_event=stopped)
        print(json.dumps(result, ensure_ascii=False))
        return result["exit_status"]
    except (OSError, ValueError, RuntimeError) as exc:
        print("全库监督器失败：" + str(exc), file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
