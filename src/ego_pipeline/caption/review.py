"""Caption 人工修订：原模型结果只读，修订按结果版本独立保存。"""

from __future__ import annotations

import copy
import json
import math
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
VERSION = re.compile(r"[0-9a-f]{64}")
REVIEW_STATES = {"unreviewed", "accepted", "edited", "rejected"}


class ReviewConflict(ValueError):
    """页面仍使用旧模型结果或旧人工修订。"""


def _identifier(value, name):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} 无效")
    return value


def load_run(root, run_id=None):
    root = Path(root).resolve()
    path = root / "latest-run.json" if run_id is None else root / "runs" / (_identifier(run_id, "run_id") + ".json")
    if not path.resolve().is_relative_to(root):
        raise ValueError("批次路径超出当前目录")
    run = json.loads(path.read_text())
    if not isinstance(run, dict) or not isinstance(run.get("sessions"), dict):
        raise ValueError("Caption 批次格式无效")
    return run


def load_result(root, sid, run_id=None):
    root = Path(root).resolve()
    _identifier(sid, "session_id")
    run = load_run(root, run_id)
    if sid not in run["sessions"]:
        raise KeyError("当前批次没有这条视频")
    filename = run["sessions"][sid].get("report_path")
    if not isinstance(filename, str) or not filename:
        raise ValueError("该视频尚未生成 Caption 结果")
    path = Path(filename)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Caption 报告路径超出当前目录")
    result = json.loads(path.read_text())
    if (not isinstance(result, dict) or result.get("schema_version") != 1
            or not isinstance(result.get("source"), dict)
            or result["source"].get("session_id") != sid
            or not isinstance(result.get("result_version"), str)
            or not VERSION.fullmatch(result["result_version"])):
        raise ValueError("Caption 报告身份或格式无效")
    if result.get("status") == "failed" and result.get("segments") == [] and not all(
            key in result["source"] for key in ("start_s", "end_s")):
        return result
    _validate_segments(result.get("segments"), result["source"])
    return result


def annotation_bounds(source):
    """播放器原点仍是整源 start_s；人工动作范围使用本次请求区间。"""
    full_start, full_end = source["start_s"], source["end_s"]
    requested = source.get("requested_interval") or {"start_s": full_start, "end_s": full_end}
    if not isinstance(requested, dict):
        raise ValueError("标注区间格式无效")
    lo, hi = requested["start_s"], requested["end_s"]
    if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
            for t in (lo, hi, full_start, full_end)) or not full_start <= lo < hi <= full_end):
        raise ValueError("标注区间必须位于源视频范围内")
    return lo, hi


def _validate_segments(segments, source):
    if not isinstance(segments, list) or len(segments) > 100000:
        raise ValueError("动作列表格式或数量无效")
    lo, hi = annotation_bounds(source)
    ids = set()
    clean = []
    for row in segments:
        if not isinstance(row, dict):
            raise ValueError("动作必须是对象")
        sid = row.get("id")
        if not isinstance(sid, str) or not sid.strip() or len(sid) > 200 or sid in ids:
            raise ValueError("动作编号为空或重复")
        ids.add(sid)
        start, end = row.get("start_s"), row.get("end_s")
        if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
                for t in (start, end)) or not lo <= start < end <= hi):
            raise ValueError("动作时间必须位于源视频范围内，且起点小于终点")
        caption = row.get("caption")
        if not isinstance(caption, str) or not caption.strip() or len(caption) > 12000:
            raise ValueError("动作描述不能为空且最长 12000 字符")
        if not re.search(r"[A-Za-z]", caption):
            raise ValueError("动作描述需要英文正文")
        if row.get("review_status", "unreviewed") not in REVIEW_STATES:
            raise ValueError("动作复核状态无效")
        value = copy.deepcopy(row)
        value.update(start_s=float(start), end_s=float(end), caption=caption.strip(),
                     review_status=row.get("review_status", "unreviewed"))
        # 拒绝 NaN 或非 JSON 值，包括未使用的附加字段。
        json.dumps(value, allow_nan=False)
        clean.append(value)
    return sorted(clean, key=lambda s: (s["start_s"], s["end_s"], s["id"]))


@contextmanager
def _connect(root):
    path = Path(root).resolve() / "caption-reviews.sqlite"
    connection = sqlite3.connect(path, timeout=30)
    try:
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
            session_id TEXT NOT NULL, result_version TEXT NOT NULL, revision INTEGER NOT NULL,
            reviewer TEXT NOT NULL, created_at REAL NOT NULL, segments TEXT NOT NULL,
            PRIMARY KEY (session_id, result_version, revision))""")
        with connection:
            yield connection
    finally:
        connection.close()


def _record(row, result):
    if row is None:
        return {"result_version": result["result_version"], "revision": 0,
                "segments": copy.deepcopy(result["segments"]), "reviewer": None, "created_at": None}
    revision, reviewer, created_at, segments = row
    return {"result_version": result["result_version"], "revision": revision,
            "segments": json.loads(segments), "reviewer": reviewer, "created_at": created_at}


def get_review(root, sid, result_version, *, run_id=None):
    result = load_result(root, sid, run_id)
    if result_version != result["result_version"]:
        raise ReviewConflict("模型结果已更新，请刷新后重新复核")
    with _connect(root) as connection:
        row = connection.execute(
            "SELECT revision,reviewer,created_at,segments FROM reviews WHERE session_id=? AND result_version=? "
            "ORDER BY revision DESC LIMIT 1", (sid, result_version)).fetchone()
    return _record(row, result)


def save_review(root, sid, *, result_version, expected_revision, segments, reviewer, expected_run_id=None):
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("expected_revision 必须为非负整数")
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
        raise ValueError("请填写复核人，最长 100 字符")
    with _connect(root) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if expected_run_id is not None and load_run(root).get("run_id") != expected_run_id:
            raise ReviewConflict("标注批次已更新，旧批次页面不能覆盖当前批次；请刷新后重新复核")
        result = load_result(root, sid)
        if result_version != result["result_version"]:
            raise ReviewConflict("模型结果已更新，请刷新后重新复核")
        clean = _validate_segments(segments, result["source"])
        revision = connection.execute(
            "SELECT COALESCE(MAX(revision),0) FROM reviews WHERE session_id=? AND result_version=?",
            (sid, result_version)).fetchone()[0]
        if expected_revision != revision:
            raise ReviewConflict("人工修订已更新，请刷新后重新编辑；本次未覆盖任何内容")
        now = time.time()
        connection.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?)", (
            sid, result_version, revision + 1, reviewer.strip(), now,
            json.dumps(clean, ensure_ascii=False, allow_nan=False)))
    return {"result_version": result_version, "revision": revision + 1, "reviewer": reviewer.strip(),
            "created_at": now, "segments": clean}


def history(root, sid, result_version=None):
    _identifier(sid, "session_id")
    with _connect(root) as connection:
        sql = "SELECT result_version,revision,reviewer,created_at,segments FROM reviews WHERE session_id=?"
        parameters = [sid]
        if result_version is not None:
            sql += " AND result_version=?"
            parameters.append(result_version)
        rows = connection.execute(sql + " ORDER BY created_at,revision", parameters).fetchall()
    return [{"result_version": v, "revision": n, "reviewer": person, "created_at": created,
             "segments": json.loads(segments)} for v, n, person, created, segments in rows]


def export_result(root, sid, *, mode="reviewed", run_id=None):
    result = load_result(root, sid, run_id)
    if mode == "raw":
        return {**result, "export_kind": "raw", "review_revision": None}
    if mode != "reviewed":
        raise ValueError("导出类型必须为 raw 或 reviewed")
    review = get_review(root, sid, result["result_version"], run_id=run_id)
    return {**result, "export_kind": "reviewed", "segments": review["segments"],
            "review_revision": review["revision"], "reviewer": review["reviewer"],
            "reviewed_at": review["created_at"],
            "notice": "unreviewed 仍为模型候选，rejected 不应进入训练；edited 表示人工修改，按复核状态消费。"}
