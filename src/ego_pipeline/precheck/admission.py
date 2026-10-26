"""显式消费原视频预检通过清单，整批验真后才生成几何会话。"""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..contracts import Session, digest, file_digest, validate_allowed_intervals
from ..store import write_json
from .service import admission_verification_batch, load_snapshot, read_jsonl, verify_admission
from .settings import load_settings


@contextmanager
def _existing_precheck_lock(snapshot):
    """与预检／复核共用写锁，但准入核验绝不创建缺失的预检目录。"""
    root = snapshot.parent.parent
    if (
        snapshot.parent.name != "runs"
        or not snapshot.is_dir()
        or not (snapshot / "config.json").is_file()
        or not (root / "latest.json").is_file()
    ):
        raise ValueError("预检批次目录不存在或布局无效，未提交标注")
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        lock_fd = os.open(
            ".precheck.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd
        )
    finally:
        os.close(directory_fd)
    with os.fdopen(lock_fd, "a+") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("预检锁必须为普通文件")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一预检输出目录正在被其他进程使用") from exc
        try:
            yield root
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def read_admitted_sessions(manifest, precheck_config, *, output=None):
    """返回已验证会话与提交回执；失败时不创建任务或输出目录。"""
    manifest = Path(manifest).resolve()
    config_path = Path(precheck_config).resolve()
    manifest_sha256, config_sha256 = file_digest(manifest), file_digest(config_path)
    config = load_settings(config_path)
    entries = read_jsonl(manifest)
    if not entries:
        raise ValueError("手部预检通过清单为空，未提交标注")
    seen, snapshots, schemas = set(), set(), set()
    for entry in entries:
        sid = entry.get("source_id")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid):
            raise ValueError("必须提供手部预检准入清单，source_id 无效")
        schema = entry.get("schema_version")
        schemas.add(schema)
        identifier = entry.get("entry_id")
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", identifier
        ):
            raise ValueError("预检通过清单的 entry_id 无效")
        if identifier in seen:
            raise ValueError(f"预检通过清单的标识重复：{identifier}")
        seen.add(identifier)
        if entry.get("route") != "handpose" or entry.get("decision") != "pass":
            raise ValueError("仅接受 handpose 用途的 pass 准入记录；待复核、排除和失败不能提交")
        snapshot = entry.get("snapshot")
        if not isinstance(snapshot, str) or not snapshot:
            raise ValueError("预检准入记录缺少当前 snapshot")
        snapshots.add(str(Path(snapshot).resolve()))
    if len(snapshots) != 1:
        raise ValueError("预检准入清单不能混合不同批次")
    if len(schemas) != 1 or schemas != {"ego.precheck.v2"}:
        raise ValueError("预检准入清单不能混合不同契约版本")
    snapshot = Path(next(iter(snapshots)))
    with _existing_precheck_lock(snapshot) as root, admission_verification_batch():
        return _verify_batch(
            manifest, config_path, manifest_sha256, config_sha256, config, entries, snapshot, root, output
        )


def _verify_batch(
    manifest, config_path, manifest_sha256, config_sha256, config, entries, snapshot, root, output
):
    records = []
    for entry in entries:
        verify_admission(entry, route="handpose", config=config)
        report_path = Path(entry["snapshot"]) / "reports" / (entry["source_id"] + ".json")
        report = json.loads(report_path.read_text())
        quality = report["routes"]["handpose"]
        if entry["schema_version"] == "ego.precheck.v2":
            parent = entry.get("admission_parent")
            identifier = parent["interval_id"] if parent else entry.get("interval_id")
            matched = [row for row in quality.get("intervals", []) if row.get("interval_id") == identifier]
            if len(matched) != 1 or matched[0].get("decision") != "pass":
                raise ValueError("准入区间缺少对应通过结论")
            quality = matched[0]
        records.append(
            {
                **entry,
                **(
                    {"technical_result_scope": "authorized_parent_interval"}
                    if entry.get("admission_parent")
                    else {}
                ),
                "report_path": str(report_path),
                "provenance": report["source"].get("provenance", {}),
                "technical_result": quality,
            }
        )
    if file_digest(manifest) != manifest_sha256 or file_digest(config_path) != config_sha256:
        raise ValueError("提交核验期间预检清单或配置已变化，未提交标注")
    latest, _, _ = load_snapshot(root)
    if latest.resolve() != snapshot:
        raise ValueError("提交核验期间预检批次已更新，旧通过清单失效，未提交标注")
    grouped = {}
    for record in records:
        grouped.setdefault(record["source_id"], []).append(record)
    session_inputs = []
    for source_records in grouped.values():
        record = source_records[0]
        metadata = record["provenance"].get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        tags = [metadata[key] for key in ("level1", "level2") if isinstance(metadata.get(key), str)]
        intervals = None
        if record["schema_version"] == "ego.precheck.v2":
            if any(
                row["video_path"] != record["video_path"] or row["source_sha256"] != record["source_sha256"]
                for row in source_records
            ):
                raise ValueError("同源准入区间的源身份不一致")
            intervals = sorted(
                (
                    {
                        key: row[key]
                        for key in ("entry_id", "interval_id", "start_s", "end_s", "source_frame_range")
                    }
                    for row in source_records
                ),
                key=lambda row: row["start_s"],
            )
            validate_allowed_intervals(intervals)
        session_inputs.append(
            {
                "session_id": record["source_id"],
                "video_path": record["video_path"],
                "tags": tags,
                "allowed_intervals": intervals,
            }
        )
    sessions = [Session(**item) for item in session_inputs]
    receipt_version = "v2"
    receipt = {
        "schema_version": "ego.handpose.precheck-admission." + receipt_version,
        "admission_id": uuid.uuid4().hex,
        "verified_at": time.time(),
        "route": "handpose",
        "verified": len(records),
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha256,
        "precheck_config": str(config_path),
        "precheck_config_sha256": config_sha256,
        "settings_key": digest(config),
        "records": records,
        "admission_policy": config["admission_policy"],
    }
    if output is not None:
        write_json(Path(output) / "precheck-admissions" / (receipt["admission_id"] + ".json"), receipt)
    return sessions, receipt
