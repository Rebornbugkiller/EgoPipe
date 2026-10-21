"""已分类原视频的本机元数据镜像；只管理清单，不下载或处理视频。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from .cluster import require_local_database
from .contracts import Session, file_digest

DEFAULT_DATABASE = "artifacts/source-catalog/catalog.sqlite"
SCHEMA_VERSION = "ego.source-catalog.sqlite.v1"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COLUMNS = ("import_id,video_id,source_key,source_uri,source_host,source_local_path,"
            "level1,level2,size_bytes,duration_sec,sample_fingerprint_sha256,metadata_json")
_SCHEMA = (
    "CREATE TABLE catalog_meta (schema_version TEXT NOT NULL)",
    "CREATE TABLE catalog_imports (import_id TEXT PRIMARY KEY, manifest_path TEXT NOT NULL, "
    "imported_at TEXT NOT NULL, row_count INTEGER NOT NULL, total_bytes INTEGER NOT NULL, "
    "total_duration_sec REAL NOT NULL)",
    "CREATE TABLE catalog_videos (import_id TEXT NOT NULL REFERENCES catalog_imports(import_id), "
    "video_id TEXT NOT NULL, source_key TEXT NOT NULL, source_uri TEXT NOT NULL, "
    "source_host TEXT NOT NULL, source_local_path TEXT NOT NULL, level1 TEXT NOT NULL, "
    "level2 TEXT NOT NULL, size_bytes INTEGER NOT NULL, duration_sec REAL NOT NULL, "
    "sample_fingerprint_sha256 TEXT NOT NULL, metadata_json TEXT NOT NULL, "
    "PRIMARY KEY(import_id,video_id), UNIQUE(import_id,source_key), UNIQUE(import_id,source_uri), "
    "UNIQUE(import_id,source_local_path))",
    "CREATE INDEX catalog_category ON catalog_videos(import_id,level1,level2,duration_sec)",
    "CREATE INDEX catalog_sample ON catalog_videos(import_id,sample_fingerprint_sha256)",
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _nonfinite(value):
    raise ValueError(f"JSON 不允许非有限数字：{value}")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 字段重复：{key}")
        result[key] = value
    return result


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"缺少非空文本字段：{key}")
    return value


def _validate(row):
    if not isinstance(row, dict):
        raise ValueError("每行必须是 JSON 对象")
    vid = _text(row, "video_id")
    if not _IDENTIFIER.fullmatch(vid):
        raise ValueError("video_id 不能直接用作合法的 session_id")
    key, uri = _text(row, "key"), _text(row, "source_uri")
    parsed = urlsplit(uri)
    if (parsed.scheme != "tos" or not parsed.netloc or parsed.query or parsed.fragment
            or parsed.username is not None or parsed.password is not None
            or parsed.path != "/" + key or key.startswith("/") or "\\" in key
            or any(part in {"", ".", ".."} for part in key.split("/"))):
        raise ValueError("source_uri 必须是与 key 一致的稳定 TOS 对象地址")
    local = _text(row, "source_local_path")
    if (not PurePosixPath(local).is_absolute() or "\x00" in local
            or any(part == ".." for part in local.split("/"))):
        raise ValueError("source_local_path 必须是原主机上的绝对路径")
    for name in ("source_host", "level1", "level2"):
        _text(row, name)
    size = row.get("size_bytes")
    if type(size) is not int or not 0 < size <= 2**63 - 1:
        raise ValueError("size_bytes 必须是正的 64 位整数")
    media = row.get("media_metadata")
    duration = media.get("duration_sec") if isinstance(media, dict) else None
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration) or duration <= 0):
        raise ValueError("media_metadata.duration_sec 必须是有限正数")
    sample = _text(row, "sample_fingerprint_sha256")
    if not _SHA256.fullmatch(sample):
        raise ValueError("sample_fingerprint_sha256 必须是抽帧 SHA256；它不是全文件指纹")
    if "crc64" in row and not isinstance(row["crc64"], str):
        raise ValueError("crc64 必须以字符串保存，避免无符号 64 位值丢失")
    _json(row)
    return (vid, key, uri, row["source_host"], local, row["level1"], row["level2"],
            size, float(duration), sample)


def _check_schema(connection, *, initialize=False):
    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables and initialize:
        for statement in _SCHEMA:
            connection.execute(statement)
        connection.execute("INSERT INTO catalog_meta VALUES (?)", (SCHEMA_VERSION,))
    elif "catalog_meta" not in tables:
        raise ValueError("此文件不是源视频目录数据库")
    else:
        rows = connection.execute("SELECT schema_version FROM catalog_meta").fetchall()
        if rows != [(SCHEMA_VERSION,)]:
            raise ValueError("源视频目录数据库版本不兼容")


@contextmanager
def _readonly(database):
    path = Path(database).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"目录数据库不存在：{path}")
    require_local_database(path)
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        _check_schema(connection)
        yield connection
    finally:
        connection.close()


def _snapshot(connection, import_id):
    if import_id is None:
        row = connection.execute(
            "SELECT import_id FROM catalog_imports ORDER BY imported_at DESC,import_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise ValueError("目录数据库没有成功导入的批次")
        import_id = row[0]
    if not isinstance(import_id, str) or not _SHA256.fullmatch(import_id):
        raise ValueError("import_id 必须是清单的完整 SHA256")
    row = connection.execute(
        "SELECT import_id,manifest_path,imported_at,row_count,total_bytes,total_duration_sec "
        "FROM catalog_imports WHERE import_id=?", (import_id,)
    ).fetchone()
    if row is None:
        raise ValueError("指定导入批次不存在")
    return dict(zip(("import_id", "manifest_path", "imported_at", "rows", "total_bytes",
                     "total_duration_sec"), row))


def import_catalog(manifest, database, *, expected_sha256=None):
    """原字节哈希标记一次快照；重复导入核验已有记录，不额外增加行。"""
    source, target = Path(manifest).expanduser().resolve(), Path(database).expanduser().resolve()
    if source == target:
        raise ValueError("数据库不能覆盖输入清单")
    if expected_sha256 is not None and (not isinstance(expected_sha256, str)
                                       or not _SHA256.fullmatch(expected_sha256)):
        raise ValueError("expected_sha256 必须是清单的完整小写 SHA256")
    payload = source.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and expected_sha256 != sha:
        raise ValueError("输入清单 SHA256 与指定值不符")
    records, ids, keys, uris, local_paths = [], set(), set(), set(), set()
    for number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=_nonfinite, object_pairs_hook=_pairs)
            fields = _validate(row)
            if fields[0] in ids or fields[1] in keys or fields[2] in uris or fields[4] in local_paths:
                raise ValueError("video_id、key、source_uri 或 source_local_path 在同一批次重复")
            ids.add(fields[0])
            keys.add(fields[1])
            uris.add(fields[2])
            local_paths.add(fields[4])
            records.append((sha, *fields, line))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"清单第 {number} 行无效：{exc}") from exc
    if not records:
        raise ValueError("源视频清单为空")
    records.sort(key=lambda value: value[2])
    total_bytes = sum(value[8] for value in records)
    total_duration = math.fsum(value[9] for value in records)
    if total_bytes > 2**63 - 1 or not math.isfinite(total_duration):
        raise ValueError("批次大小或时长超出数据库支持范围")
    require_local_database(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)
    connection = sqlite3.connect(target, timeout=30)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")
        _check_schema(connection, initialize=True)
        existing = connection.execute(
            "SELECT row_count,total_bytes,total_duration_sec FROM catalog_imports WHERE import_id=?", (sha,)
        ).fetchone()
        if existing is None:
            connection.execute("INSERT INTO catalog_imports VALUES (?,?,?,?,?,?)", (
                sha, str(source), datetime.now(timezone.utc).isoformat(), len(records), total_bytes, total_duration))
            connection.executemany(f"INSERT INTO catalog_videos({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", records)
        elif existing != (len(records), total_bytes, total_duration):
            raise ValueError("已有批次汇总与输入清单不一致")
        readback = connection.execute(
            f"SELECT {_COLUMNS} FROM catalog_videos WHERE import_id=? ORDER BY source_key", (sha,)
        ).fetchall()
        if readback != records:
            raise ValueError("数据库完整回读与输入元数据不一致")
        if file_digest(source) != sha:
            raise ValueError("导入期间输入清单发生变化")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {"database": str(target), "import_id": sha, "rows": len(records),
            "total_bytes": total_bytes, "total_duration_sec": total_duration,
            "already_imported": existing is not None, "verified": True}


def catalog_summary(database, *, import_id=None):
    """按导入快照汇总分类、时长和源文件规模，不访问原视频。"""
    with _readonly(database) as connection:
        snapshot = _snapshot(connection, import_id)
        groups = connection.execute(
            "SELECT level1,level2,count(*),sum(size_bytes),sum(duration_sec) FROM catalog_videos "
            "WHERE import_id=? GROUP BY level1,level2 ORDER BY level1,level2", (snapshot["import_id"],)
        ).fetchall()
        hosts = connection.execute(
            "SELECT source_host,count(*) FROM catalog_videos WHERE import_id=? "
            "GROUP BY source_host ORDER BY source_host", (snapshot["import_id"],)
        ).fetchall()
        if sum(row[2] for row in groups) != snapshot["rows"]:
            raise ValueError("批次行数与实际数据库记录不一致")
    return {**snapshot, "database": str(Path(database).expanduser().resolve()),
            "total_hours": snapshot["total_duration_sec"] / 3600,
            "categories": [dict(zip(("level1", "level2", "rows", "total_bytes", "total_duration_sec"), row))
                           for row in groups], "source_hosts": dict(hosts), "local_verified": False}


def _filters(level1, level2, min_duration_sec, max_duration_sec, limit):
    clauses, values = [], []
    for name, value in (("level1", level1), ("level2", level2)):
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} 筛选必须是非空文本")
            clauses.append(f"{name}=?")
            values.append(value)
    for name, value, operator in (("min_duration_sec", min_duration_sec, ">="),
                                   ("max_duration_sec", max_duration_sec, "<=")):
        if value is not None:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} 必须是有限非负数")
            clauses.append(f"duration_sec{operator}?")
            values.append(value)
    if min_duration_sec is not None and max_duration_sec is not None and min_duration_sec > max_duration_sec:
        raise ValueError("最小时长不能大于最大时长")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit 必须为正整数")
    return clauses, values


def export_catalog(database, output, *, format="sessions", import_id=None, level1=None, level2=None,
                   min_duration_sec=None, max_duration_sec=None, limit=None, verify_local=False):
    """筛选导出；默认仅声明 EFS 路径，verify_local 才检查当前机器可读性和大小。"""
    if format not in {"raw", "sessions", "precheck"}:
        raise ValueError("format 必须为 raw、sessions 或 precheck")
    path = Path(output).expanduser().absolute()
    sidecar = path.with_name(path.name + ".catalog.json")
    if path.exists() or path.is_symlink() or sidecar.exists() or sidecar.is_symlink():
        raise ValueError("导出文件或目录回执已经存在，拒绝覆盖")
    clauses, values = _filters(level1, level2, min_duration_sec, max_duration_sec, limit)
    with _readonly(database) as connection:
        snapshot = _snapshot(connection, import_id)
        query = "SELECT metadata_json FROM catalog_videos WHERE import_id=?"
        if clauses:
            query += " AND " + " AND ".join(clauses)
        query += " ORDER BY source_key"
        if limit is not None:
            query += " LIMIT ?"
            values.append(limit)
        raw_rows = [row[0] for row in connection.execute(query, (snapshot["import_id"], *values))]
    if not raw_rows:
        raise ValueError("筛选没有匹配的视频，未写出清单")
    identities, lines = [], []
    for raw in raw_rows:
        row = json.loads(raw, parse_constant=_nonfinite, object_pairs_hook=_pairs)
        _validate(row)
        identities.append({key: row.get(key) for key in (
            "video_id", "key", "source_uri", "source_host", "source_local_path", "level1", "level2",
            "size_bytes", "etag", "crc64", "sample_fingerprint_sha256")})
        if verify_local:
            video = Path(row["source_local_path"])
            if not video.is_file() or video.stat().st_size != row["size_bytes"]:
                raise ValueError(f"源文件缺失或大小与目录不符：{video}")
            with video.open("rb"):
                pass
        if format == "raw":
            lines.append(raw)
        elif format == "sessions":
            session = Session(session_id=row["video_id"], video_path=row["source_local_path"],
                              tags=[row["level1"], row["level2"]])
            lines.append(_json({"session_id": session.session_id, "video_path": session.video_path,
                                "tags": session.tags}))
        else:
            lines.append(_json({"source_id": row["video_id"], "video_path": row["source_local_path"],
                                "provenance": {"catalog_import_id": snapshot["import_id"], "metadata": row}}))
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    sha = hashlib.sha256(payload).hexdigest()
    result = {"database": str(Path(database).expanduser().resolve()), "import_id": snapshot["import_id"],
              "manifest_sha256": snapshot["import_id"], "output": str(path), "sidecar": str(sidecar),
              "format": format, "rows": len(lines), "sha256": sha, "export_sha256": sha,
              "local_verified": bool(verify_local),
              "local_verification_scope": "existence_readable_size_only" if verify_local else "not_checked",
              "filters": {"level1": level1, "level2": level2, "min_duration_sec": min_duration_sec,
                          "max_duration_sec": max_duration_sec, "limit": limit},
              "note": "原视频保留在 source_host 的声明路径；抽帧指纹不是全文件 SHA256。"}
    receipt = {**result, "schema_version": SCHEMA_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
               "records": identities}
    sidecar_payload = (_json(receipt) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for target, data in ((path, payload), (sidecar, sidecar_payload)):
            # O_EXCL prevents races with another exporter or a newly placed symlink.
            with target.open("xb") as stream:
                created.append(target)
                os.chmod(target, 0o600)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise
    return result
