"""派发结果只读回接：入口来自账本，网页参数不能指定文件路径。"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path

from ..contracts import digest, file_digest

JOB_KEY = re.compile(r"[0-9a-f]{64}")
BOUND_FIELDS = (
    "source_sha256",
    "route",
    "start_s",
    "end_s",
    "source_frame_range",
    "interval_id",
    "report_id",
    "report_sha256",
    "entry_id",
)
SOURCE_FIELDS = ("source_id", "source_sha256", "route", "start_s", "end_s", "source_frame_range")


def _json(path, limit=64 * 1024 * 1024):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("登记的结果文件缺失或超出只读查看大小限制")
    return json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _inside(root, filename):
    path = Path(filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("登记的结果路径越过作业目录")
    return path


class DispatchView:
    def __init__(self, root):
        self.root = Path(root).resolve() if root is not None else None
        self.receipt_cache = {}

    def _connect(self):
        if self.root is None:
            raise FileNotFoundError("尚未配置派发账本目录")
        database = _inside(self.root, self.root / "dispatch.sqlite")
        connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def job(self, key):
        if not isinstance(key, str) or not JOB_KEY.fullmatch(key):
            raise KeyError("派发作业编号无效")
        with self._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_key=?", (key,)).fetchone()
        if row is None:
            raise KeyError("当前派发账本中没有这条作业")
        value = dict(row)
        payload = json.loads(value["payload"])
        entry = payload["entry"]
        identity = payload.get("original_job_identity")
        original_recipe = value["recipe"]
        if identity is not None:
            if (
                not isinstance(identity, dict)
                or identity.get("job_key") != key
                or any(
                    identity.get(field) != entry.get(field)
                    for field in ("source_sha256", "route", "start_s", "end_s")
                )
                or payload.get("attempt_recipe") != value["recipe"]
                or payload.get("recipe") != value["recipe"]
            ):
                raise ValueError("重试原始身份或本次配方与账本不一致")
            original_recipe = identity.get("recipe")
        expected = digest(
            [entry["source_sha256"], value["route"], entry["start_s"], entry["end_s"], original_recipe]
        )
        if (
            expected != key
            or entry.get("route") != value["route"]
            or entry["source_sha256"] != value["source_sha"]
            or entry["start_s"] != value["start_s"]
            or entry["end_s"] != value["end_s"]
            or value["route"] not in {"caption", "handpose"}
        ):
            raise ValueError("作业账本与登记准入区间不一致")
        directory = _inside(self.root, self.root / "jobs" / key)
        annotations = _inside(directory, payload["output"])
        if annotations != directory / "annotations":
            raise ValueError("结果目录必须为登记作业内的 annotations")
        return {
            **value,
            "payload": payload,
            "entry": entry,
            "directory": directory,
            "annotations": annotations,
        }

    def listing(self, offset=0, limit=100):
        if self.root is None:
            return {"configured": False, "jobs": [], "total": 0, "read_only": True}
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("派发分页范围无效")
        with self._connect() as db:
            total = db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            keys = [
                row[0]
                for row in db.execute(
                    "SELECT job_key FROM jobs ORDER BY updated DESC,job_key LIMIT ? OFFSET ?", (limit, offset)
                )
            ]
        jobs = []
        for key in keys:
            try:
                job = self.job(key)
                entry = job["entry"]
                jobs.append(
                    {
                        "job_key": key,
                        "route": job["route"],
                        "state": job["state"],
                        "source_id": entry.get("source_session_id", entry.get("source_id")),
                        "interval_id": entry.get("interval_id"),
                        "start_s": entry["start_s"],
                        "end_s": entry["end_s"],
                        "source_frame_range": entry.get("source_frame_range"),
                        "updated_at": job["updated"],
                        "receipt_sha256": job["payload"].get("receipt_sha256"),
                        "details_url": "/api/dispatch/jobs/" + key,
                        "caption_url": "/dispatch/jobs/" + key + "/caption/"
                        if job["state"] == "complete" and job["route"] == "caption"
                        else None,
                    }
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                jobs.append({"job_key": key, "state": "invalid", "error": str(exc)})
        return {
            "configured": True,
            "read_only": True,
            "total": total,
            "offset": offset,
            "limit": limit,
            "jobs": jobs,
        }

    def receipt(self, job):
        payload, entry = job["payload"], job["entry"]
        if payload.get("original_job_identity") is not None:
            record = self._retry_receipt(job)
        else:
            path = _inside(self.root / "receipts", payload["receipt"])
            record = self._receipt_file(path, payload.get("receipt_sha256"))
        if not any(
            all(row.get(field) == entry.get(field) for field in BOUND_FIELDS)
            for row in record.get("records", [])
        ):
            raise ValueError("派发回执没有登记当前源、用途和精确区间")
        return {
            "verified": True,
            "sha256": payload["receipt_sha256"],
            "schema_version": record.get("schema_version"),
            "report_id": entry.get("report_id"),
            "report_sha256": entry.get("report_sha256"),
            "source_sha256": entry["source_sha256"],
            "interval_id": entry.get("interval_id"),
            "source_frame_range": entry.get("source_frame_range"),
            "note": "已核对送标时的冻结回执；不代表本次重新逐帧验证原片或完成标注后质检。",
        }

    def _receipt_file(self, path, expected_sha):
        signature = path.stat()
        cache_key = (str(path), signature.st_ino, signature.st_size, signature.st_mtime_ns, expected_sha)
        record = self.receipt_cache.get(cache_key)
        if record is None:
            if file_digest(path) != expected_sha:
                raise ValueError("派发回执摘要不一致")
            record = _json(path)
            self.receipt_cache[cache_key] = record
        return record

    def _retry_receipt(self, job):
        payload, entry = job["payload"], job["entry"]
        history = payload.get("retry_history")
        if (
            not isinstance(history, list)
            or not history
            or len(history) != len(set(history))
            or len(history) > 1000
        ):
            raise ValueError("重试必须提供非空、无重复的登记审计链")
        retry_root = job["directory"] / "retry-history"
        identity = payload["original_job_identity"]
        previous_recipe = identity["recipe"]
        previous_receipt = None
        for index, filename in enumerate(history):
            audit_path = _inside(retry_root, filename)
            attempt = audit_path.parent.name
            if audit_path.name != "retry.json" or not re.fullmatch(r"[0-9a-f]{32}", attempt):
                raise ValueError("重试审计必须位于本作业的固定 attempt 目录")
            if audit_path.parent.parent != retry_root:
                raise ValueError("重试审计层级无效")
            audit = _json(audit_path)
            previous = audit.get("previous_payload", {})
            old_entry = previous.get("entry", {})
            if (
                audit.get("schema_version") != "ego.precheck.dispatch-retry.v1"
                or audit.get("job_key") != job["job_key"]
                or audit.get("attempt_id") != attempt
                or audit.get("original_job_identity") != identity
                or audit.get("previous_state") not in {"failed", "stale_admission"}
                or previous.get("retry_history", []) != history[:index]
                or (
                    index > 0
                    and (
                        previous.get("original_job_identity") != identity
                        or previous.get("attempt_recipe") != previous_recipe
                    )
                )
                or any(old_entry.get(field) != entry.get(field) for field in SOURCE_FIELDS)
                or previous.get("recipe", identity["recipe"]) != previous_recipe
            ):
                raise ValueError("重试审计链与原源区间或前次配方不一致")
            old_receipt_path = Path(previous["receipt"]).resolve()
            if index == 0:
                _inside(self.root / "receipts", old_receipt_path)
            elif previous_receipt is None or old_receipt_path != previous_receipt:
                raise ValueError("重试回执未连续引用前一次登记回执")
            old_record = self._receipt_file(old_receipt_path, previous.get("receipt_sha256"))
            if not any(
                all(row.get(field) == old_entry.get(field) for field in BOUND_FIELDS)
                for row in old_record.get("records", [])
            ):
                raise ValueError("前次回执与审计中的准入记录不一致")
            if audit.get("previous_result"):
                archived = _inside(audit_path.parent, audit["previous_result"])
                if archived.name != "previous-result.json" or file_digest(archived) != audit.get(
                    "previous_result_sha256"
                ):
                    raise ValueError("历史失败结果归档摘要不一致")
            current_receipt = audit_path.parent / "retry-admission.json"
            if index + 1 == len(history):
                if Path(payload["receipt"]).resolve() != current_receipt:
                    raise ValueError("当前重试回执不属于最后一次登记 attempt")
                manifest = _inside(audit_path.parent, payload["manifest"])
                frozen = _inside(audit_path.parent, payload["downstream_config"])
                if (
                    manifest.name != "input.jsonl"
                    or file_digest(manifest) != payload.get("manifest_sha256")
                    or [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
                    != [entry]
                    or frozen.name != "downstream-config" + Path(audit["downstream_config_input"]).suffix
                    or file_digest(frozen) != payload.get("downstream_config_sha256")
                    or audit.get("downstream_config_sha256") != payload.get("downstream_config_sha256")
                    or audit.get("attempt_recipe") != payload["attempt_recipe"]
                ):
                    raise ValueError("当前重试的清单、冻结配置或配方证明不一致")
                record = self._receipt_file(current_receipt, payload["receipt_sha256"])
                if (
                    record.get("schema_version") != "ego.precheck.dispatch-retry-admission.v2"
                    or record.get("original_job_identity") != identity
                    or record.get("attempt_recipe") != payload["attempt_recipe"]
                    or record.get("recipes", {}).get(job["route"]) != payload["recipe"]
                    or record.get("precheck_config_sha256") != payload.get("precheck_config_sha256")
                    or record.get("previous_receipt") != previous["receipt"]
                    or record.get("previous_receipt_sha256") != previous["receipt_sha256"]
                ):
                    raise ValueError("重试回执身份或前次证明链不一致")
                return record
            previous_recipe, previous_receipt = audit.get("attempt_recipe"), current_receipt
        raise ValueError("重试证明链未指向当前登记回执")

    def caption(self, job, sid=None, run_id=None):
        from ..caption.review import load_result, load_run

        if job["route"] != "caption" or job["state"] != "complete":
            raise ValueError("该作业没有完整完成的 Caption 结果")
        self.receipt(job)
        root, entry = job["annotations"], job["entry"]
        _inside(root, root / "latest-run.json")
        run = load_run(root)
        if run_id is not None and run_id != run.get("run_id"):
            raise ValueError("回接只提供登记作业当前的完成批次")
        if run.get("status") != "succeeded":
            raise ValueError("Caption 运行尚未完整成功")
        results = {}
        for identifier in run["sessions"]:
            result = load_result(root, identifier)
            source = result["source"]
            requested = source.get("requested_interval", {})
            admission = source.get("admission", {})
            if (
                result.get("status") != "succeeded"
                or source.get("sha256") != entry["source_sha256"]
                or Path(source["video_path"]).resolve() != Path(entry["video_path"]).resolve()
                or any(requested.get(field) != entry[field] for field in ("start_s", "end_s"))
                or any(
                    admission.get(field) != entry.get(field)
                    for field in ("interval_id", "source_frame_range", "report_id", "report_sha256")
                )
            ):
                raise ValueError("Caption 结果与登记原片、准入区间或源帧范围不一致")
            results[identifier] = result
        if not results or (sid is not None and sid not in results):
            raise KeyError("该登记作业中没有这条 Caption 结果")
        return run, results.get(sid) if sid is not None else results

    def detail(self, key):
        job = self.job(key)
        output = {
            "job_key": key,
            "route": job["route"],
            "state": job["state"],
            "read_only": True,
            "source_id": job["entry"].get("source_session_id", job["entry"].get("source_id")),
            "interval": {
                field: job["entry"].get(field)
                for field in ("interval_id", "start_s", "end_s", "source_frame_range")
            },
            "post_annotation_qc": "not_checked",
            "post_annotation_qc_scope": "dispatch_summary_only",
            "quality_accuracy_claim": False,
        }
        try:
            output["receipt"] = self.receipt(job)
            record = _json(_inside(job["directory"], job["directory"] / "result.json"))
            output["result"] = record
            latest = job["annotations"] / "latest-run.json"
            if latest.is_file():
                output["summary"] = _json(_inside(job["annotations"], latest))
            if job["route"] == "caption" and job["state"] == "complete":
                self.caption(job)
                output.update(result_link_verified=True, caption_url="/dispatch/jobs/" + key + "/caption/")
            elif job["route"] == "handpose" and output.get("summary"):
                from .dispatch import geometry_outcome

                entry = job["entry"]
                partial = job["state"] in {"partial", "rejected"}
                delivery = geometry_outcome(output["summary"])
                rejected_ids = {row["clip_id"] for row in delivery["rejected_clips"]} if partial else set()
                leaves = {
                    sid: row
                    for sid, row in output["summary"].get("sessions", {}).items()
                    if not row.get("superseded_by_split") and row.get("clip")
                }
                # 覆盖核对包含确定性拒绝片段；可交付范围只列成功片段。
                clips = [
                    row["clip"]
                    for sid, row in leaves.items()
                    if row.get("status") == "succeeded" or sid in rejected_ids
                ]
                valid = bool(clips) and (
                    not partial
                    or (
                        delivery["outcome"] == job["state"]
                        and record.get("status") == job["state"]
                        and record.get("delivery") == delivery
                    )
                )
                for clip in clips:
                    frames = clip.get("source_frame_range", [])
                    valid = valid and (
                        len(frames) == 2
                        and all(type(v) is int for v in frames)
                        and entry["source_frame_range"][0]
                        <= frames[0]
                        < frames[1]
                        <= entry["source_frame_range"][1]
                        and all(
                            isinstance(clip.get(field), (float, int)) and math.isfinite(clip[field])
                            for field in ("start_s", "end_s")
                        )
                        and entry["start_s"] <= clip["start_s"] < clip["end_s"] <= entry["end_s"]
                        and clip.get("source_id") == output["source_id"]
                        and clip.get("source_fingerprint") == entry["source_sha256"]
                        and all(
                            clip.get("admission_interval", {}).get(field) == entry.get(field)
                            for field in ("interval_id", "entry_id", "start_s", "end_s", "source_frame_range")
                        )
                    )
                if valid:
                    ordered = sorted(clips, key=lambda clip: clip["source_frame_range"][0])
                    valid = (
                        ordered[0]["source_frame_range"][0] == entry["source_frame_range"][0]
                        and ordered[-1]["source_frame_range"][1] == entry["source_frame_range"][1]
                        and ordered[0]["start_s"] == entry["start_s"]
                        and ordered[-1]["end_s"] == entry["end_s"]
                        and all(
                            left["source_frame_range"][1] == right["source_frame_range"][0]
                            and left["end_s"] == right["start_s"]
                            for left, right in zip(ordered, ordered[1:])
                        )
                    )
                delivered = [
                    row["clip"] for sid, row in leaves.items() if row.get("status") == "succeeded"
                ]
                output.update(
                    result_link_verified=bool(valid),
                    verified_clip_ranges=delivered if valid else [],
                    rejected_clip_ranges=delivery["rejected_clips"] if valid and partial else [],
                    note="只核对派发来源、区间及摘要中的源帧范围；此摘要未关联独立手部质检记录，请在手部标注模块查看。",
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            output.update(result_link_verified=False, verification_error=str(exc))
        return output

    def review(self, job, sid, result, *, history=False):
        path = _inside(job["annotations"], job["annotations"] / "caption-reviews.sqlite")
        rows = []
        if path.is_file():
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
                rows = db.execute(
                    "SELECT revision,reviewer,created_at,segments,result_version FROM reviews "
                    "WHERE session_id=? AND result_version=? ORDER BY revision DESC LIMIT 100",
                    (sid, result["result_version"]),
                ).fetchall()
        records = [
            {
                "revision": row[0],
                "reviewer": row[1],
                "created_at": row[2],
                "segments": json.loads(row[3]),
                "result_version": row[4],
            }
            for row in rows
        ]
        if history:
            return records
        return (
            records[0]
            if records
            else {
                "revision": 0,
                "reviewer": None,
                "created_at": None,
                "segments": result["segments"],
                "result_version": result["result_version"],
            }
        )
