"""显式自动派发：先验真和落回执，再用持久化区间预留避免重复送标。"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ..contracts import digest, file_digest
from ..store import write_json
from .admission import _existing_precheck_lock
from .output import derived_admission_record, source_frame_boundaries, write_jsonl
from .service import admission_verification_batch, load_snapshot, read_jsonl, verify_admission
from .settings import load_settings

# 终态：complete 全部片段成功；partial 成功片段可交付、其余只有确定性样本拒绝；
# rejected 没有成功片段且全部是确定性拒绝。三者都占位、不重派；failed 才需要显式重试。
DELIVERED_STATES = frozenset({"complete", "partial"})
TERMINAL_STATES = frozenset({"complete", "partial", "rejected"})


def _sample_rejected_leaf(row):
    """叶子失败的每条错误都必须是已登记的不可重试样本拒绝，才算确定性结局。"""
    from ..backends.common import is_sample_rejection

    errors = row.get("errors") or [row]
    return row.get("status") == "failed" and all(
        isinstance(error, dict) and is_sample_rejection(error) for error in errors
    )


def geometry_outcome(summary):
    """按片段分类几何运行；任何可重试失败、未完成或计数不一致都判 failed。"""
    failed = {"outcome": "failed", "succeeded_clips": 0, "rejected_clips": [], "rejected_seconds": 0.0}
    if (
        not isinstance(summary, dict)
        or not summary.get("finished_at")
        or summary.get("termination_reason") != "completed"
        or any(summary.get(k, 0) for k in ("incomplete", "not_started"))
    ):
        return failed
    sessions = summary.get("sessions") or {}
    leaves = {sid: row for sid, row in sessions.items() if not row.get("superseded_by_split")}
    if not leaves:
        return failed
    succeeded, rejected = [], []
    for sid, row in leaves.items():
        if row.get("status") == "succeeded":
            succeeded.append(sid)
        elif _sample_rejected_leaf(row):
            rejected.append(sid)
        else:
            return failed
    if summary.get("failed", 0) != len(rejected):
        return failed
    sources = summary.get("sources")
    if sources is None:
        # 旧摘要没有逐源状态时只信任全部成功。
        if rejected or summary.get("failed_sources", 0):
            return failed
    else:
        seen, failed_sources = set(), 0
        for source in sources.values():
            clips = source.get("clip_ids") or []
            if not clips or any(cid not in leaves or cid in seen for cid in clips):
                return failed
            seen.update(clips)
            good = sum(cid in succeeded for cid in clips)
            expected = "succeeded" if good == len(clips) else "partial_success" if good else "failed"
            if source.get("status") != expected:
                return failed
            failed_sources += expected == "failed"
        counts = summary.get("source_status_counts", {})
        if (
            seen != set(leaves)
            or summary.get("failed_sources", 0) != failed_sources
            or any(counts.get(k, 0) for k in ("incomplete", "not_started"))
        ):
            return failed
    details = []
    for sid in sorted(rejected):
        row, clip = leaves[sid], leaves[sid].get("clip") or {}
        codes = sorted({e.get("error_code") for e in (row.get("errors") or [row]) if isinstance(e, dict)})
        details.append({"clip_id": sid, "error_codes": codes,
                        **{k: clip.get(k) for k in ("start_s", "end_s", "source_frame_range")}})
    seconds = sum(
        d["end_s"] - d["start_s"]
        for d in details
        if isinstance(d.get("start_s"), (int, float)) and isinstance(d.get("end_s"), (int, float))
    )
    outcome = "complete" if not rejected else "partial" if succeeded else "rejected"
    return {"outcome": outcome, "succeeded_clips": len(succeeded), "rejected_clips": details,
            "rejected_seconds": seconds}


def _db(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "dispatch.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    # PRAGMA journal_mode on a newly created database does not consistently wait
    # on busy_timeout. Serialize only schema setup; source gap planning is still
    # protected by the SQLite write transaction shared by every dispatcher.
    with (root / ".schema.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (job_key TEXT PRIMARY KEY, source_sha TEXT NOT NULL, "
            "route TEXT NOT NULL, start_s REAL NOT NULL, end_s REAL NOT NULL, recipe TEXT NOT NULL, "
            "state TEXT NOT NULL, payload TEXT NOT NULL, pid INTEGER, pid_start TEXT, updated REAL NOT NULL)"
        )
        db.commit()
    return db


def _start(pid):
    try:
        # Linux start ticks prevent PID reuse; local macOS uses an OS process existence check.
        path = Path(f"/proc/{pid}/stat")
        if path.exists():
            fields = path.read_text().rsplit(")", 1)[1].split()
            if fields[0] in {"Z", "X", "x"}:
                return None
            return fields[19]
        os.kill(int(pid), 0)
        return "non-linux"
    except (OSError, ValueError, IndexError):
        return None


@contextmanager
def _job_lock(root, key):
    path = Path(root) / "locks" / (key + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _recipe(route, path):
    from ..config import load_config, source_version

    if route == "handpose":
        from ..model_versions import freeze_model_versions

        config = load_config(path)
        if not config["long_video"]["enabled"] or config["scheduler"] != "streaming":
            raise ValueError("自动几何派发必须显式配置 streaming 和 long_video")
        # Resolve model-asset fingerprints without starting any model.
        stages = freeze_model_versions(config["stages"])
        return digest(
            {
                "route": route,
                "stages": stages,
                "long_video": config["long_video"],
                "source_version": source_version(),
            }
        )
    from ..caption.service import PROMPT, quality_settings
    from ..caption.settings import load_settings as caption_settings

    return digest(
        {
            "route": route,
            "settings": quality_settings(caption_settings(path)),
            "prompt": PROMPT,
            "source_version": source_version(),
        }
    )


def _dispatch_receipt(output, snapshot, entries, recipes, config_sha, *, parents=None):
    identity = {"snapshot": str(snapshot), "entries": entries, "recipes": recipes}
    if parents is not None:
        identity["authorized_parents"] = parents
        identity["precheck_config_sha256"] = config_sha
    receipt = output / "receipts" / (digest(identity) + ".json")
    data = {
        "schema_version": "ego.precheck.dispatch-admission.v2",
        "verified_at": time.time(),
        "snapshot": str(snapshot),
        "precheck_config_sha256": config_sha,
        "recipes": recipes,
        "records": entries,
        "quality_accuracy_claim": False,
    }
    if parents is not None:
        data.update(authorized_parents=parents, admission_policy="technical_only")
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if any(saved.get(k) != v for k, v in data.items() if k != "verified_at"):
            raise ValueError("同身份的派发回执内容不一致")
    else:
        write_json(receipt, data)
        # A committed reservation may only reference a fully durable authorization.
        with receipt.open("rb") as stream:
            os.fsync(stream.fileno())
        descriptor = os.open(receipt.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return receipt


def _technical_dispatch_plan(db, output, parents, reports, recipes, config_path, config_sha, locks):
    """持有写事务后按源帧求差集；真正失败/运行/完成都继续占位。"""
    from .dispatch_view import DispatchView

    by_source = {report["source"]["source_id"]: report for report in reports}
    view, actual, overlap, planned = DispatchView(output), {}, [], []
    checked = {}
    for parent in parents:
        report = by_source[parent["source_id"]]
        mapping = source_frame_boundaries(report)
        lo, hi = parent["source_frame_range"]
        remaining = [(lo, hi)]
        claims = db.execute(
            "SELECT * FROM jobs WHERE source_sha=? AND route=? "
            "AND state <> 'superseded_unstarted' AND start_s < ? AND end_s > ?",
            (parent["source_sha256"], parent["route"], parent["end_s"], parent["start_s"]),
        ).fetchall()
        for row in claims:
            key = row["job_key"]
            if key not in checked:
                job = view.job(key)
                view.receipt(job)
                payload = job["payload"]
                if file_digest(payload["manifest"]) != payload["manifest_sha256"] or read_jsonl(
                    payload["manifest"]
                ) != [payload["entry"]]:
                    raise ValueError("已有占位清单与冻结准入不一致，未派发")
                checked[key] = payload
            payload = checked[key]
            entry = payload["entry"]
            frames = entry.get("source_frame_range")
            if (
                not isinstance(frames, list)
                or len(frames) != 2
                or any(type(v) is not int for v in frames)
                or frames[0] >= frames[1]
                or any(v not in mapping for v in frames)
                or mapping[frames[0]] != row["start_s"]
                or mapping[frames[1]] != row["end_s"]
            ):
                raise ValueError("已有占位与当前原片帧 PTS 不一致，不能安全求差集")
            a, b = frames
            active = row["pid"] and _start(row["pid"]) == row["pid_start"]
            refresh = (
                row["state"] in {"prepared", "stale_admission"}
                and not active
                and row["recipe"] == recipes[parent["route"]]
                and not payload.get("original_job_identity")
                and lo <= a < b <= hi
                and payload.get("precheck_config") == str(config_path)
                and payload.get("precheck_config_sha256") == config_sha
                and entry.get("admission_policy") == "technical_only"
            )
            if refresh:
                try:
                    # A dead PID can be cleared only after its full attempt history
                    # proves that no downstream work ever started.
                    _unstarted_reservation(output, {**dict(row), "pid": None})
                except (OSError, ValueError, KeyError, TypeError):
                    refresh = False
            if refresh:
                child = derived_admission_record(parent, report, a, b)
                actual[key] = child
            else:
                overlap.append(
                    {
                        "entry_id": parent["entry_id"],
                        "reason": "prior_interval_reservation",
                        "conflicts": [{"job_key": key, "state": row["state"], "source_frame_range": frames}],
                    }
                )
            remaining = [(x, y) for c, d in remaining for x, y in ((c, min(d, a)), (max(c, b), d)) if x < y]
        # Parents normally do not overlap, but repeated/duplicate manifest rows may not
        # reserve the same source frames twice within this transaction either.
        for sha, route, a, b in planned:
            if sha == parent["source_sha256"] and route == parent["route"]:
                remaining = [
                    (x, y) for c, d in remaining for x, y in ((c, min(d, a)), (max(c, b), d)) if x < y
                ]
        for a, b in remaining:
            child = derived_admission_record(parent, report, a, b)
            key = digest(
                [
                    child["source_sha256"],
                    child["route"],
                    child["start_s"],
                    child["end_s"],
                    recipes[child["route"]],
                ]
            )
            old = db.execute("SELECT * FROM jobs WHERE job_key=?", (key,)).fetchone()
            if old:
                try:
                    if old["state"] != "superseded_unstarted":
                        raise ValueError("旧任务身份仍受保护")
                    locks.enter_context(_job_lock(output, key))
                    _superseded_unstarted(output, dict(old))
                except (BlockingIOError, OSError, ValueError, KeyError, TypeError) as exc:
                    overlap.append(
                        {
                            "entry_id": child["entry_id"],
                            "reason": "immutable_prior_job_identity",
                            "conflicts": [{"job_key": key, "reason": str(exc)}],
                        }
                    )
                    continue
            actual[key] = child
            planned.append((child["source_sha256"], child["route"], a, b))
    return list(actual.values()), overlap


def dispatch_once(
    run_dir, config_path, output, *, geometry_config=None, caption_config=None, max_workers=2, launch=True
):
    """同一快照整批核验后才创建任何下游任务；失败留下可追溯的预留。"""
    if type(max_workers) is not int or not 1 <= max_workers <= 16:
        raise ValueError("max_workers 必须在 1 到 16 之间")
    configs = {
        r: str(Path(p).resolve())
        for r, p in (("handpose", geometry_config), ("caption", caption_config))
        if p
    }
    if not configs:
        raise ValueError("自动派发至少配置一种下游用途")
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config_sha = file_digest(config_path)
    config = load_settings(config_path)
    if config["schema_version"] != "ego.precheck.v2" or config["mode"] != "enforce":
        raise ValueError("自动区间派发仅接受 v2 enforce 配置")
    snapshot, reports, _ = load_snapshot(run_dir)
    entries = []
    with _existing_precheck_lock(snapshot), admission_verification_batch():
        hashes = {}
        for route in configs:
            manifest = snapshot / f"accepted.{route}.jsonl"
            hashes[route] = file_digest(manifest)
            for entry in read_jsonl(manifest):
                verify_admission(entry, route=route, config=config)
                entries.append(entry)
        latest, _, _ = load_snapshot(run_dir)
        if (
            latest != snapshot
            or file_digest(config_path) != config_sha
            or any(file_digest(snapshot / f"accepted.{route}.jsonl") != sha for route, sha in hashes.items())
        ):
            raise ValueError("整批验真期间快照、配置或清单发生变化，未派发")
        recipes = {route: _recipe(route, path) for route, path in configs.items()}
        downstream_sha = {route: file_digest(path) for route, path in configs.items()}
        technical = config.get("admission_policy") == "technical_only"
        # Legacy content-review receipts retain their existing identity. Technical
        # receipts are written after the transaction calculates the actual gaps.
        receipt = None if technical else _dispatch_receipt(output, snapshot, entries, recipes, config_sha)
        queued, overlap = [], []
        with ExitStack() as reservation_locks, _db(output) as db:
            db.execute("BEGIN IMMEDIATE")
            if technical:
                parents = entries
                entries, overlap = _technical_dispatch_plan(
                    db, output, parents, reports, recipes, config_path, config_sha, reservation_locks
                )
                if file_digest(config_path) != config_sha or any(
                    file_digest(path) != downstream_sha[route] for route, path in configs.items()
                ):
                    raise ValueError("区间求差集期间配置发生变化，未派发")
                receipt = _dispatch_receipt(output, snapshot, entries, recipes, config_sha, parents=parents)
            for entry in entries:
                route = entry["route"]
                key = digest(
                    [entry["source_sha256"], route, entry["start_s"], entry["end_s"], recipes[route]]
                )
                existing = db.execute("SELECT * FROM jobs WHERE job_key=?", (key,)).fetchone()
                if existing:
                    active_job = existing["pid"] and _start(existing["pid"]) == existing["pid_start"]
                    payload = json.loads(existing["payload"])
                    reopen = technical and existing["state"] == "superseded_unstarted"
                    if (
                        (existing["state"] in {"prepared", "running", "stale_admission"} or reopen)
                        and not active_job
                        and not payload.get("original_job_identity")
                    ):
                        proof_manifest = output / "jobs" / key / ("input-" + digest(entry)[:24] + ".jsonl")
                        if not proof_manifest.exists():
                            write_jsonl(proof_manifest, [entry])
                        if read_jsonl(proof_manifest) != [entry]:
                            raise ValueError("预存派发清单与当前准入记录不一致")
                        previous = dict(payload)
                        payload.update(
                            entry=entry,
                            manifest=str(proof_manifest),
                            manifest_sha256=file_digest(proof_manifest),
                            precheck_config=str(config_path),
                            precheck_config_sha256=config_sha,
                            receipt=str(receipt),
                            receipt_sha256=file_digest(receipt),
                            downstream_config=configs[route],
                            downstream_config_sha256=downstream_sha[route],
                        )
                        if reopen:
                            history = output / "jobs" / key / "reservation-history" / uuid.uuid4().hex
                            history.mkdir(parents=True, exist_ok=False)
                            old_result = output / "jobs" / key / "result.json"
                            archived = None
                            if old_result.is_file():
                                archived = history / "previous-result.json"
                                with archived.open("xb") as stream:
                                    stream.write(old_result.read_bytes())
                                    stream.flush()
                                    os.fsync(stream.fileno())
                            audit = history / "reservation.json"
                            write_json(
                                audit,
                                {
                                    "schema_version": "ego.precheck.dispatch-rereservation.v1",
                                    "job_key": key,
                                    "previous_row": dict(existing),
                                    "previous_payload_sha256": digest(previous),
                                    "previous_result": str(archived) if archived else None,
                                    "previous_result_sha256": file_digest(archived) if archived else None,
                                    "entry": entry,
                                    "receipt": str(receipt),
                                    "receipt_sha256": file_digest(receipt),
                                    "manifest": str(proof_manifest),
                                    "manifest_sha256": file_digest(proof_manifest),
                                    "precheck_config": str(config_path),
                                    "precheck_config_sha256": config_sha,
                                    "reason": "current_authorization_reuses_verified_unstarted_identity",
                                    "created_at": time.time(),
                                    "quality_accuracy_claim": False,
                                },
                            )
                            payload["reservation_history"] = [
                                *previous.get("reservation_history", []),
                                str(audit),
                            ]
                        db.execute(
                            "UPDATE jobs SET payload=?,state='prepared',pid=NULL,pid_start=NULL,updated=? WHERE job_key=?",
                            (json.dumps(payload), time.time(), key),
                        )
                        if reopen:
                            queued.append(key)
                    continue
                conflicts = db.execute(
                    "SELECT job_key,state FROM jobs WHERE source_sha=? AND route=? "
                    "AND state <> 'superseded_unstarted' AND start_s < ? AND end_s > ?",
                    (entry["source_sha256"], route, entry["end_s"], entry["start_s"]),
                ).fetchall()
                if conflicts:
                    overlap.append(
                        {
                            "entry_id": entry["entry_id"],
                            "reason": "prior_interval_reservation",
                            "conflicts": [dict(row) for row in conflicts],
                        }
                    )
                    continue
                job = output / "jobs" / key
                job.mkdir(parents=True, exist_ok=True)
                manifest = job / "input.jsonl"
                if not manifest.exists():
                    write_jsonl(manifest, [entry])
                if read_jsonl(manifest) != [entry]:
                    raise ValueError("预存派发清单与当前准入记录不一致")
                payload = {
                    "entry": entry,
                    "manifest": str(manifest),
                    "manifest_sha256": file_digest(manifest),
                    "precheck_config": str(config_path),
                    "precheck_config_sha256": config_sha,
                    "downstream_config": configs[route],
                    "downstream_config_sha256": downstream_sha[route],
                    "output": str(job / "annotations"),
                    "receipt": str(receipt),
                    "recipe": recipes[route],
                    "receipt_sha256": file_digest(receipt),
                }
                payload["max_workers"] = max_workers
                db.execute(
                    "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        entry["source_sha256"],
                        route,
                        entry["start_s"],
                        entry["end_s"],
                        recipes[route],
                        "prepared",
                        json.dumps(payload),
                        None,
                        None,
                        time.time(),
                    ),
                )
                queued.append(key)
    launched = launch_pending(output, max_workers=max_workers, precheck_config=config_path) if launch else []
    result = {
        "schema_version": "ego.precheck.dispatch.v2",
        "snapshot": str(snapshot),
        "new_reservations": queued,
        "overlap_pending": overlap,
        "launched": launched,
        "quality_accuracy_claim": False,
    }
    write_json(output / "latest-dispatch.json", result)
    return result


def launch_pending(output, *, max_workers=2, precheck_config=None):
    """只补位已有预留，不重读整个已验真批次；worker仍在执行前核对授权。"""
    output = Path(output).resolve()
    if type(max_workers) is not int or not 1 <= max_workers <= 16:
        raise ValueError("max_workers 必须在 1 到 16 之间")
    config_path = Path(precheck_config).resolve() if precheck_config else None
    config_sha = file_digest(config_path) if config_path else None
    launched = []
    with _db(output) as db:
        active_rows = [
            row
            for row in db.execute("SELECT * FROM jobs WHERE state='running'")
            if row["pid"] and _start(row["pid"]) == row["pid_start"]
        ]
        active, active_routes = len(active_rows), {row["route"] for row in active_rows}
        pending = db.execute(
            "SELECT * FROM jobs WHERE state IN ('prepared','running') ORDER BY updated"
        ).fetchall()
        for row in pending:
            if config_path:
                payload = json.loads(row["payload"])
                if (
                    payload.get("precheck_config") != str(config_path)
                    or payload.get("precheck_config_sha256") != config_sha
                ):
                    continue
            if row["state"] == "running" and row["pid"] and _start(row["pid"]) == row["pid_start"]:
                continue
            if active >= max_workers:
                continue
            if row["route"] in active_routes:
                continue
            # The worker claims the persistent job and file lock before doing work. Two dispatchers
            # may spawn a contender, but only one can ever create downstream tasks for this job.
            log = output / "jobs" / row["job_key"] / "worker.log"
            with log.open("ab") as stream:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "ego_pipeline",
                        "precheck-dispatch-worker",
                        "--output",
                        str(output),
                        "--job-key",
                        row["job_key"],
                    ],
                    stdout=stream,
                    stderr=stream,
                    start_new_session=True,
                )
            launched.append({"job_key": row["job_key"], "pid": child.pid})
            active += 1
            active_routes.add(row["route"])
    return launched


def retry_job(
    output,
    job_key,
    *,
    downstream_config=None,
    max_workers=None,
    launch=False,
    run_dir=None,
    precheck_config=None,
):
    """显式重试失败预留；保留原身份、输出和失败证据，绝不重新打开完成任务。"""
    output = Path(output).resolve()
    if not isinstance(job_key, str) or not re.fullmatch(r"[0-9a-f]{64}", job_key):
        raise ValueError("重试 job_key 必须是完整任务摘要")
    if not (output / "dispatch.sqlite").is_file():
        raise ValueError("派发账本不存在")
    if max_workers is not None and (type(max_workers) is not int or not 1 <= max_workers <= 16):
        raise ValueError("max_workers 必须在 1 到 16 之间")
    if bool(run_dir) != bool(precheck_config):
        raise ValueError("更新重试证明必须同时提供 run_dir 和 precheck_config")
    with _job_lock(output, job_key):
        with _db(output) as db:
            found = db.execute("SELECT * FROM jobs WHERE job_key=?", (job_key,)).fetchone()
        if found is None:
            raise ValueError("未登记的派发任务")
        original = dict(found)
        if original["state"] not in {"failed", "stale_admission"}:
            raise ValueError("只能显式重试 failed 或 stale_admission；complete 不能重新打开")
        previous = json.loads(original["payload"])
        old_entry, route = previous["entry"], original["route"]
        snapshot = load_snapshot(run_dir)[0] if run_dir else Path(old_entry["snapshot"]).resolve()
        with _existing_precheck_lock(snapshot), admission_verification_batch():
            checks = [("manifest", "manifest_sha256"), ("receipt", "receipt_sha256")]
            if not precheck_config:
                checks.append(("precheck_config", "precheck_config_sha256"))
            for path_key, hash_key in checks:
                if file_digest(previous[path_key]) != previous[hash_key]:
                    raise ValueError("旧重试证据已变化：" + path_key)
            if read_jsonl(previous["manifest"]) != [old_entry]:
                raise ValueError("重试清单不等于原获准区间")
            entry = old_entry
            precheck_path = Path(precheck_config or previous["precheck_config"]).resolve()
            precheck_sha = file_digest(precheck_path)
            if run_dir:
                fields = ("source_id", "source_sha256", "route", "start_s", "end_s", "source_frame_range")
                manifest_path = snapshot / f"accepted.{route}.jsonl"
                proof_sha = file_digest(manifest_path)
                matches = [
                    row
                    for row in read_jsonl(manifest_path)
                    if all(row.get(key) == old_entry.get(key) for key in fields)
                ]
                if len(matches) != 1:
                    raise ValueError("新快照必须有且仅有同源、同用途、同原始区间的通过记录")
                entry = matches[0]
            settings = load_settings(precheck_path)
            verify_admission(entry, route=route, config=settings)
            config_path = Path(downstream_config or previous["downstream_config"]).resolve()
            if downstream_config is None and file_digest(config_path) != previous["downstream_config_sha256"]:
                raise ValueError("原下游配置已变化；修正时须显式提供新的私有配置")
            config_sha = file_digest(config_path)
            recipe = _recipe(route, config_path)
            if file_digest(config_path) != config_sha:
                raise ValueError("重试验真期间下游配置发生变化")
            if file_digest(precheck_path) != precheck_sha or (
                run_dir and (load_snapshot(run_dir)[0] != snapshot or file_digest(manifest_path) != proof_sha)
            ):
                raise ValueError("重试验真期间预检证明发生变化")
            attempt = uuid.uuid4().hex
            history = output / "jobs" / job_key / "retry-history" / attempt
            history.mkdir(parents=True, exist_ok=False)
            frozen_config = history / ("downstream-config" + config_path.suffix)
            with frozen_config.open("xb") as stream:
                stream.write(config_path.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
            if file_digest(frozen_config) != config_sha:
                raise ValueError("冻结重试配置时文件发生变化")
            old_result = output / "jobs" / job_key / "result.json"
            archived_result = None
            if old_result.is_file():
                archived_result = history / "previous-result.json"
                with archived_result.open("xb") as stream:
                    stream.write(old_result.read_bytes())
                    stream.flush()
                    os.fsync(stream.fileno())
            original_identity = previous.get(
                "original_job_identity",
                {
                    "job_key": job_key,
                    "recipe": original["recipe"],
                    "source_sha256": original["source_sha"],
                    "route": route,
                    "start_s": original["start_s"],
                    "end_s": original["end_s"],
                },
            )
            retry_manifest = history / "input.jsonl"
            write_jsonl(retry_manifest, [entry])
            receipt = history / "retry-admission.json"
            write_json(
                receipt,
                {
                    "schema_version": "ego.precheck.dispatch-retry-admission.v2",
                    "verified_at": time.time(),
                    "snapshot": str(snapshot),
                    "records": [entry],
                    "precheck_config_sha256": precheck_sha,
                    "recipes": {route: recipe},
                    "previous_receipt": previous["receipt"],
                    "previous_receipt_sha256": previous["receipt_sha256"],
                    "original_job_identity": original_identity,
                    "attempt_recipe": recipe,
                    "quality_accuracy_claim": False,
                },
            )
            audit_path = history / "retry.json"
            write_json(
                audit_path,
                {
                    "schema_version": "ego.precheck.dispatch-retry.v1",
                    "attempt_id": attempt,
                    "job_key": job_key,
                    "previous_state": original["state"],
                    "previous_payload": previous,
                    "previous_result": str(archived_result) if archived_result else None,
                    "previous_result_sha256": file_digest(archived_result) if archived_result else None,
                    "original_job_identity": original_identity,
                    "attempt_recipe": recipe,
                    "downstream_config_input": str(config_path),
                    "downstream_config_sha256": config_sha,
                    "created_at": time.time(),
                },
            )
            payload = {
                **previous,
                "downstream_config": str(frozen_config),
                "downstream_config_sha256": config_sha,
                "entry": entry,
                "manifest": str(retry_manifest),
                "manifest_sha256": file_digest(retry_manifest),
                "precheck_config": str(precheck_path),
                "precheck_config_sha256": precheck_sha,
                "recipe": recipe,
                "receipt": str(receipt),
                "receipt_sha256": file_digest(receipt),
                "original_job_identity": original_identity,
                "attempt_recipe": recipe,
                "retry_history": [*previous.get("retry_history", []), str(audit_path)],
                "max_workers": max_workers or previous.get("max_workers", 2),
            }
            with _db(output) as db:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("SELECT * FROM jobs WHERE job_key=?", (job_key,)).fetchone()
                if (
                    current is None
                    or current["state"] != original["state"]
                    or current["payload"] != original["payload"]
                ):
                    raise ValueError("重试期间任务状态已变化，未重新派发")
                db.execute(
                    "UPDATE jobs SET recipe=?,state='prepared',payload=?,pid=NULL,pid_start=NULL,updated=? WHERE job_key=?",
                    (recipe, json.dumps(payload), time.time(), job_key),
                )
    launched = (
        launch_pending(output, max_workers=payload["max_workers"], precheck_config=precheck_path)
        if launch
        else []
    )
    return {
        "schema_version": "ego.precheck.dispatch-retry.v1",
        "job_key": job_key,
        "status": "prepared",
        "attempt_id": attempt,
        "history": str(audit_path),
        "original_job_identity": original_identity,
        "attempt_recipe": recipe,
        "output": payload["output"],
        "launched": launched,
    }


def _unstarted_reservation(output, row):
    """历史失效可以释放；真正进入下游的失败即使重试清掉了 PID 也不能释放。"""
    from .dispatch_view import DispatchView

    if row["pid"] is not None or row["state"] not in {"prepared", "stale_admission"}:
        raise ValueError("仅能替换 pid 为空的 prepared/stale_admission 预留")
    view = DispatchView(output)
    job = view.job(row["job_key"])
    view.receipt(job)  # Also verifies every retry receipt and archived failure hash.
    payload = job["payload"]
    manifest = Path(payload["manifest"]).resolve()
    if (
        not manifest.is_relative_to(job["directory"])
        or file_digest(manifest) != payload["manifest_sha256"]
        or read_jsonl(manifest) != [payload["entry"]]
    ):
        raise ValueError("旧预留清单与获准记录不一致")
    evidence = {
        "manifest": {"path": str(manifest), "sha256": file_digest(manifest)},
        "receipt": {"path": payload["receipt"], "sha256": payload["receipt_sha256"]},
        "results": [],
        "admission_files": [],
        "retry_audits": [],
    }

    def check_result(path, expected_sha=None, *, previous_state=None):
        path = Path(path)
        if expected_sha is not None and file_digest(path) != expected_sha:
            raise ValueError("旧执行结果摘要不一致")
        result = json.loads(path.read_text())
        # Older workers wrote stale_admission only before calling either downstream.
        explicitly_unstarted = result.get("annotation_started") is False
        historical_stale = (
            result.get("status") == "stale_admission" and result.get("annotation_started") is not True
        )
        if (
            result.get("summary")
            or not (explicitly_unstarted or historical_stale)
            or result.get("status") not in {"failed", "stale_admission"}
            or (previous_state is not None and result.get("status") != previous_state)
        ):
            raise ValueError("历史结果不能证明从未进入下游")
        evidence["results"].append(
            {
                "path": str(path),
                "sha256": file_digest(path),
                "annotation_started": False,
                "status": result["status"],
            }
        )

    history = payload.get("reservation_history", [])
    if not isinstance(history, list) or len(history) != len(set(history)):
        raise ValueError("重新预留审计链无效")
    for index, filename in enumerate(history):
        audit_path = Path(filename).resolve()
        archive = job["directory"] / "reservation-history"
        if (
            not audit_path.is_relative_to(archive)
            or audit_path.name != "reservation.json"
            or audit_path.parent.parent != archive
        ):
            raise ValueError("重新预留审计越过本作业目录")
        audit = json.loads(audit_path.read_text())
        prior = audit["previous_row"]
        prior_payload = json.loads(prior["payload"])
        if (
            audit.get("schema_version") != "ego.precheck.dispatch-rereservation.v1"
            or audit.get("job_key") != row["job_key"]
            or prior.get("job_key") != row["job_key"]
            or prior.get("state") != "superseded_unstarted"
            or prior.get("pid") is not None
            or audit.get("previous_payload_sha256") != digest(prior_payload)
            or prior_payload.get("reservation_history", []) != history[:index]
        ):
            raise ValueError("重新预留审计身份或历史不一致")
        if audit.get("previous_result"):
            archived = Path(audit["previous_result"]).resolve()
            if archived != audit_path.parent / "previous-result.json":
                raise ValueError("重新预留历史结果越过审计目录")
            check_result(archived, audit["previous_result_sha256"])
        evidence["retry_audits"].append({"path": str(audit_path), "sha256": file_digest(audit_path)})

    for filename in payload.get("retry_history", []):
        audit_path = Path(filename)
        audit = json.loads(audit_path.read_text())
        evidence["retry_audits"].append({"path": str(audit_path), "sha256": file_digest(audit_path)})
        if audit.get("previous_result"):
            check_result(
                audit["previous_result"],
                audit["previous_result_sha256"],
                previous_state=audit["previous_state"],
            )
        elif audit.get("previous_state") != "stale_admission":
            raise ValueError("失败重试缺少未启动结果证明")
    current_result = job["directory"] / "result.json"
    if current_result.exists():
        check_result(current_result)
    # A precheck-admissions receipt may be written before run_pipeline is entered.
    # Every other output file (including tasks, cache and run summaries) protects the reservation.
    annotations = job["annotations"]
    if annotations.exists():
        for path in annotations.rglob("*"):
            if path.is_symlink():
                raise ValueError("旧标注目录含符号链接，无法证明未启动")
            if path.is_dir():
                if path == annotations / "precheck-admissions":
                    continue
                raise ValueError("已存在实际任务或运行目录，保留旧区间保护")
            relative = path.relative_to(annotations)
            if (
                not path.is_file()
                or len(relative.parts) != 2
                or relative.parts[0] != "precheck-admissions"
                or path.suffix != ".json"
            ):
                raise ValueError("已存在实际任务或运行产物，保留旧区间保护")
            json.loads(path.read_text())
            evidence["admission_files"].append({"path": str(path), "sha256": file_digest(path)})
    if (job["directory"] / "supervisor-failure.json").exists():
        raise ValueError("存在监督器失败记录，不能证明从未进入下游")
    return evidence


def _superseded_unstarted(output, row):
    """只重用有完整撤回记录且从未启动过的同一任务身份。"""
    payload = json.loads(row["payload"])
    if row["state"] != "superseded_unstarted" or payload.get("original_job_identity"):
        raise ValueError("该旧任务身份不能重新预留")
    history = payload.get("retirement_history")
    if not isinstance(history, list) or not history:
        raise ValueError("缺少明确撤回审计，不能重新预留")
    root = output / "jobs" / row["job_key"] / "retirement-history"
    path = Path(history[-1]).resolve()
    if path.name != "retirement.json" or path.parent.parent != root:
        raise ValueError("撤回审计不属于本作业")
    audit = json.loads(path.read_text())
    previous = audit["previous_row"]
    previous_payload = json.loads(previous["payload"])
    expected_payload = {
        **previous_payload,
        "retirement_history": [*previous_payload.get("retirement_history", []), str(path)],
    }
    if (
        audit.get("schema_version") != "ego.precheck.dispatch-retirement.v1"
        or audit.get("job_key") != row["job_key"]
        or previous.get("state") not in {"prepared", "stale_admission"}
        or previous.get("pid") is not None
        or payload != expected_payload
        or audit.get("previous_payload_sha256") != digest(previous_payload)
        or any(
            previous.get(key) != row.get(key)
            for key in ("job_key", "source_sha", "route", "start_s", "end_s", "recipe")
        )
    ):
        raise ValueError("撤回审计与原始未启动任务身份不一致")
    return _unstarted_reservation(output, {**row, "state": "prepared"})


def retire_unstarted_reservations(output, run_dir, current_precheck_config):
    """显式替换新快照已撤销或重切分的未启动预留；不删除任何历史证据。"""
    from . import ROUTES
    from .output import admission_record
    from .service import analysis_identity, verify_source_identity
    from .settings import policy_key
    from .v2_policy import verify_artifacts

    output, config_path = Path(output).resolve(), Path(current_precheck_config).resolve()
    if not (output / "dispatch.sqlite").is_file():
        raise ValueError("派发账本不存在")
    config_sha = file_digest(config_path)
    config = load_settings(config_path)
    if config["schema_version"] != "ego.precheck.v2" or config["mode"] != "enforce":
        raise ValueError("替换旧预留仅接受 v2 enforce 当前证明")
    snapshot, reports, saved_config = load_snapshot(run_dir)
    retired, retained = [], []
    with _existing_precheck_lock(snapshot), admission_verification_batch():
        if (
            saved_config.get("schema_version") != "ego.precheck.v2"
            or saved_config.get("mode") != "enforce"
            or policy_key(saved_config) != policy_key(config)
        ):
            raise ValueError("当前快照与本轮规则配置不一致")
        paths = [
            snapshot / "config.json",
            snapshot / "reports.jsonl",
            *(snapshot / f"accepted.{route}.jsonl" for route in ROUTES),
        ]
        report_sources = {}
        expected = {route: [] for route in ROUTES}
        identity = analysis_identity(config)
        for report in reports:
            source, sid = report["source"], report["source"]["source_id"]
            if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid):
                raise ValueError("当前报告 source_id 无效")
            if sid in report_sources:
                raise ValueError("当前报告来源重复")
            report_path = snapshot / "reports" / (sid + ".json")
            if (
                json.loads(report_path.read_text()) != report
                or report.get("schema_version") != "ego.precheck.v2"
                or report.get("policy_key") != policy_key(config)
            ):
                raise ValueError("当前报告与索引或规则不一致")
            paths.append(report_path)
            verify_artifacts(report)
            sha = source.get("sha256")
            # Incomplete/error sources cannot authorize retirement. Other sources in this
            # partial snapshot remain absent, rather than being interpreted as withdrawn.
            analysis = report["analysis"]
            if (
                sha
                and analysis.get("status") == "complete"
                and analysis.get("coverage", {}).get("decode") == "full"
                and not analysis.get("media_invalid")
                and report.get("analysis_key") == digest({"source_sha256": sha, "recipe": identity})
            ):
                verify_source_identity(source["video_path"], sha)
                report_sources[sid] = report
            else:
                report_sources[sid] = None
            for route in ROUTES:
                expected[route].extend(
                    admission_record(report, route, snapshot, interval)
                    for interval in report["routes"][route]["intervals"]
                    if interval["decision"] == "pass"
                )
        hashes = {str(path): file_digest(path) for path in paths}
        current = []
        for route in ROUTES:
            entries = read_jsonl(snapshot / f"accepted.{route}.jsonl")
            if entries != expected[route]:
                raise ValueError("当前通过清单与完整报告不一致，未替换任何预留")
            for entry in entries:
                verify_admission(entry, route=route, config=config)
                current.append(entry)

        def unchanged():
            if (
                load_snapshot(run_dir)[0] != snapshot
                or file_digest(config_path) != config_sha
                or any(file_digest(path) != sha for path, sha in hashes.items())
            ):
                raise ValueError("整批验真期间当前证明发生变化，停止替换预留")

        unchanged()  # No state or audit files are written until the whole batch is verified.
        with _db(output) as db:
            candidates = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM jobs WHERE state IN ('prepared','stale_admission') ORDER BY job_key"
                )
            ]
        fields = ("source_id", "source_sha256", "route", "start_s", "end_s", "source_frame_range")
        recipe_cache = {}
        for row in candidates:
            old_payload = json.loads(row["payload"])
            old_entry = old_payload["entry"]
            report = report_sources.get(old_entry["source_id"])
            if not report or report["source"].get("sha256") != row["source_sha"]:
                retained.append(
                    {"job_key": row["job_key"], "reason": "source_not_verified_in_current_snapshot"}
                )
                continue
            # A different frozen batch is not launched by the current supervisor.
            # Keeping its reservation merely because the range matches would block
            # the new authorization forever. Retirement still requires never-started
            # evidence below and never applies to completed/running/real failures.
            current_scope = (
                old_payload.get("precheck_config") == str(config_path)
                and old_payload.get("precheck_config_sha256") == config_sha
                and old_entry.get("admission_policy") == config.get("admission_policy")
            )
            exact = any(
                all(entry.get(field) == old_entry.get(field) for field in fields) for entry in current
            )
            derived = False
            if current_scope and config.get("admission_policy") == "technical_only" and not exact:
                for parent in current:
                    if (
                        parent["source_id"] != old_entry["source_id"]
                        or parent["route"] != row["route"]
                        or parent["source_sha256"] != row["source_sha"]
                    ):
                        continue
                    try:
                        candidate = derived_admission_record(parent, report, *old_entry["source_frame_range"])
                        if all(candidate.get(field) == old_entry.get(field) for field in fields):
                            derived = True
                            break
                    except (ValueError, KeyError, TypeError):
                        continue
            if current_scope and (exact or derived):
                recipe_key = (row["route"], old_payload["downstream_config"])
                if recipe_key not in recipe_cache:
                    recipe_cache[recipe_key] = _recipe(*recipe_key)
                if (
                    row["recipe"] == recipe_cache[recipe_key]
                    and file_digest(old_payload["downstream_config"])
                    == old_payload["downstream_config_sha256"]
                ):
                    retained.append(
                        {
                            "job_key": row["job_key"],
                            "reason": "authorized_subinterval_still_admitted"
                            if derived
                            else "exact_interval_still_admitted",
                        }
                    )
                    continue
            try:
                with _job_lock(output, row["job_key"]):
                    evidence = _unstarted_reservation(output, row)
                    unchanged()
                    with _db(output) as db:
                        db.execute("BEGIN IMMEDIATE")
                        latest = db.execute(
                            "SELECT * FROM jobs WHERE job_key=?", (row["job_key"],)
                        ).fetchone()
                        if latest is None or dict(latest) != row:
                            raise ValueError("核对期间旧预留已变化")
                        attempt = uuid.uuid4().hex
                        history = output / "jobs" / row["job_key"] / "retirement-history" / attempt
                        history.mkdir(parents=True, exist_ok=False)
                        audit_path = history / "retirement.json"
                        audit = {
                            "schema_version": "ego.precheck.dispatch-retirement.v1",
                            "attempt_id": attempt,
                            "job_key": row["job_key"],
                            "previous_row": row,
                            "previous_payload_sha256": digest(json.loads(row["payload"])),
                            "current_snapshot": str(snapshot),
                            "current_precheck_config": str(config_path),
                            "current_precheck_config_sha256": config_sha,
                            "current_proof_sha256": hashes,
                            "reason": "exact_interval_no_longer_admitted",
                            "unstarted_evidence": evidence,
                            "created_at": time.time(),
                            "quality_accuracy_claim": False,
                        }
                        write_json(audit_path, audit)
                        payload = json.loads(row["payload"])
                        payload["retirement_history"] = [
                            *payload.get("retirement_history", []),
                            str(audit_path),
                        ]
                        db.execute(
                            "UPDATE jobs SET state='superseded_unstarted',payload=?,updated=? WHERE job_key=?",
                            (json.dumps(payload), time.time(), row["job_key"]),
                        )
                        retired.append({"job_key": row["job_key"], "history": str(audit_path)})
            except (BlockingIOError, OSError, ValueError, KeyError, TypeError) as exc:
                retained.append({"job_key": row["job_key"], "reason": str(exc)})
    return {
        "schema_version": "ego.precheck.dispatch-retirement.v1",
        "snapshot": str(snapshot),
        "retired": retired,
        "retained": retained,
        "quality_accuracy_claim": False,
    }


def run_worker(output, job_key):
    output = Path(output).resolve()
    try:
        with _job_lock(output, job_key):
            return _run_worker_locked(output, job_key)
    except BlockingIOError:
        return {"status": "already_running", "job_key": job_key}


def _run_worker_locked(output, job_key):
    with _db(output) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM jobs WHERE job_key=?", (job_key,)).fetchone()
        if row is None:
            raise ValueError("未登记的派发任务")
        if row["state"] in TERMINAL_STATES:
            return {"status": "already_" + row["state"], "job_key": job_key}
        if row["state"] not in {"prepared", "running"}:
            raise ValueError("任务状态不能直接启动；失败或失效任务须显式重试，替换预留不能启动")
        payload, route = json.loads(row["payload"]), row["route"]
        active_rows = [
            other
            for other in db.execute("SELECT * FROM jobs WHERE state='running' AND job_key<>?", (job_key,))
            if other["pid"] and _start(other["pid"]) == other["pid_start"]
        ]
        if len(active_rows) >= payload.get("max_workers", 2) or any(
            other["route"] == route for other in active_rows
        ):
            return {"status": "capacity_pending", "job_key": job_key}
        db.execute(
            "UPDATE jobs SET state='running',pid=?,pid_start=?,updated=? WHERE job_key=?",
            (os.getpid(), _start(os.getpid()), time.time(), job_key),
        )
    annotation_started, admission_phase = False, False
    try:
        for path_key, hash_key in (
            ("manifest", "manifest_sha256"),
            ("receipt", "receipt_sha256"),
            ("precheck_config", "precheck_config_sha256"),
            ("downstream_config", "downstream_config_sha256"),
        ):
            if file_digest(payload[path_key]) != payload[hash_key]:
                raise ValueError("派发输入或回执已变化：" + path_key)
        settings = load_settings(payload["precheck_config"])
        if read_jsonl(payload["manifest"]) != [payload["entry"]]:
            raise ValueError("派发清单内容不等于获准区间")
        admission_phase = True
        verify_admission(payload["entry"], route=route, config=settings)
        if _recipe(route, payload["downstream_config"]) != payload["recipe"]:
            raise ValueError("下游标注配方或模型资产发生变化")
        admission_phase = False
        if route == "caption":
            from ..caption.service import run_caption
            from ..caption.settings import load_settings as caption_settings

            config = caption_settings(payload["downstream_config"])
            config["precheck_config"] = payload["precheck_config"]
            annotation_started = True
            result = run_caption(payload["manifest"], payload["output"], config)
            if result.get("status") != "succeeded":
                raise RuntimeError("Caption 未完整成功，保留结果与失败证据")
        else:
            from ..config import load_config
            from ..pipeline import run_pipeline
            from .admission import read_admitted_sessions

            sessions, _ = read_admitted_sessions(
                payload["manifest"], payload["precheck_config"], output=payload["output"]
            )
            annotation_started = True
            result = run_pipeline(sessions, load_config(payload["downstream_config"]), payload["output"])
            delivery = geometry_outcome(result)
            if delivery["outcome"] == "failed":
                raise RuntimeError("几何未完整成功，保留部分结果与失败证据")
        state = "complete" if route == "caption" else delivery["outcome"]
        record = {"status": state, "summary": result, "annotation_started": True}
        if route != "caption":
            # 确定性样本拒绝重试无益：成功片段照常交付，拒绝片段与原因随结果登记。
            record["delivery"] = delivery
        write_json(output / "jobs" / job_key / "result.json", record)
    except BaseException as exc:
        state = "stale_admission" if admission_phase and not annotation_started else "failed"
        if not annotation_started:
            try:
                current, _, _ = load_snapshot(Path(payload["entry"]["snapshot"]).parent.parent)
                if str(current) != payload["entry"]["snapshot"]:
                    state = "stale_admission"
            except (OSError, ValueError, KeyError):
                pass
        write_json(
            output / "jobs" / job_key / "result.json",
            {
                "status": state,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "annotation_started": annotation_started,
            },
        )
        raise
    finally:
        with _db(output) as db:
            db.execute("UPDATE jobs SET state=?,updated=? WHERE job_key=?", (state, time.time(), job_key))
    return {"status": state, "job_key": job_key}
