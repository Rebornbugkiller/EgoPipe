"""源时间区间代数与技术可执行性；数值不参与准入。"""

from __future__ import annotations

import bisect
import json
import math
from fractions import Fraction
from pathlib import Path

from ..contracts import digest
from . import ROUTES

SCHEMA = "ego.precheck.v2"


def union(intervals):
    result = []
    for a, b in sorted((float(x[0]), float(x[1])) for x in intervals if x[1] > x[0]):
        if result and a <= result[-1][1] + 1e-9:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def intersection(left, right):
    return union(
        [[max(a, c), min(b, d)] for a, b in union(left) for c, d in union(right) if max(a, c) < min(b, d)]
    )


def subtract(left, right):
    result = union(left)
    for c, d in union(right):
        result = [[x, y] for a, b in result for x, y in ((a, min(b, c)), (max(a, d), b)) if y > x]
    return union(result)


def seconds(intervals):
    return sum(b - a for a, b in union(intervals))


def _rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def bounds(analysis):
    meta = analysis.get("metadata", {})
    start = meta.get("start_s", meta.get("first_timestamp_s", 0.0))
    end = meta.get("end_s")
    if not isinstance(start, (int, float)) or not math.isfinite(start):
        return None
    if end is None:
        end = start + (meta.get("duration_s") or 0.0)
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (start, end)) or end <= start:
        return None
    return float(start), float(end)


def _timeline(analysis, directory):
    name = analysis.get("frame_timeline_path")
    if name:
        path = (Path(directory) / name).resolve()
        if not path.is_relative_to(Path(directory).resolve()):
            raise ValueError("时间轴文件越过检测目录")
        values = list(_rows(path))
        return [r.get("timestamp_s", r.get("pts_s")) for r in values], [
            r.get("frame_index", r.get("source_frame_index", i)) for i, r in enumerate(values)
        ]
    return [], []


def localized_timestamp_gaps(analysis, directory, timestamp_gap_s=2.0):
    """完整、单调的逐帧档案可定位缺口；不能借局部记录认证未知时间轴。"""
    if (
        analysis.get("status") != "complete"
        or analysis.get("media_invalid")
        or analysis.get("coverage", {}).get("decode") != "full"
        or "timestamp_gap_requires_review" not in analysis.get("issues", [])
    ):
        return []
    span, name = bounds(analysis), analysis.get("frame_timeline_path")
    if not span or not name:
        return []
    root = Path(directory).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        return []
    try:
        rows = list(_rows(path))
    except (OSError, ValueError):
        return []
    if len(rows) != analysis.get("metadata", {}).get("frame_count") or not rows:
        return []
    times = []
    for i, row in enumerate(rows):
        stamp, index = row.get("timestamp_s"), row.get("frame_index")
        if (
            row.get("status", "valid") != "valid"
            or isinstance(stamp, bool)
            or not isinstance(stamp, (int, float))
            or not math.isfinite(stamp)
            or type(index) is not int
            or index != i
            or (times and stamp <= times[-1])
        ):
            return []
        times.append(stamp)
    if abs(times[0] - span[0]) > 1e-9 or times[-1] >= span[1]:
        return []
    actual = [(i - 1, i) for i in range(1, len(times)) if times[i] - times[i - 1] > timestamp_gap_s]
    recorded = [r for r in analysis.get("continuous_intervals", []) if r.get("reason") == "timestamp_gap"]
    if not actual or len(recorded) != len(actual):
        return []
    result = []
    for lo, hi in actual:
        matches = [
            r
            for r in recorded
            if r.get("start_s") == times[lo]
            and r.get("end_s") == times[hi]
            and r.get("frame_start") == lo
            and r.get("frame_end") == hi
            and r.get("scope", "all") == "all"
            and r.get("evidence_basis") == "decoded_frame_timestamps"
        ]
        if len(matches) != 1:
            return []
        result.append(matches[0])
    return result


def summarize(rows):
    durations = {
        state: seconds([[r["start_s"], r["end_s"]] for r in rows if r["decision"] == state])
        for state in ("pass", "exclude", "review", "error")
    }
    states = {r["decision"] for r in rows}
    state = (
        "partial"
        if "pass" in states and len(states) > 1
        else next(iter(states))
        if len(states) == 1
        else "review"
    )
    return {
        "decision": state,
        "reasons": sorted({v for r in rows for v in r["reasons"]}),
        "intervals": rows,
        "durations_s": durations,
        "validation_status": "engineering_only",
        "quality_accuracy_claim": False,
    }


def technical_timeline(analysis, directory):
    """技术准入只认逐帧、完整、单调且索引连续的真实时间轴。"""
    span, name = bounds(analysis), analysis.get("frame_timeline_path")
    if not span or not name:
        return [], []
    root = Path(directory).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        return [], []
    try:
        rows = list(_rows(path))
        metadata = analysis.get("metadata", {})
        if any(
            isinstance(metadata.get(key), bool)
            or not isinstance(metadata.get(key), (int, float))
            or not math.isfinite(metadata[key])
            for key in ("start_s", "end_s", "duration_s")
        ):
            return [], []
        if abs(metadata["duration_s"] - (span[1] - span[0])) > 1e-6:
            return [], []
        count = metadata.get("frame_count")
        if type(count) is not int or count <= 0 or count != len(rows):
            return [], []
        if analysis.get("coverage", {}).get("frame_timeline_rows", count) != count:
            return [], []
        times = []
        for i, row in enumerate(rows):
            stamp = row.get("timestamp_s")
            if (
                row.get("status", "valid") != "valid"
                or isinstance(stamp, bool)
                or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp)
                or type(row.get("frame_index")) is not int
                or row["frame_index"] != i
                or (times and stamp <= times[-1])
            ):
                return [], []
            pts, base = row.get("pts"), row.get("time_base")
            if type(pts) is not int or not isinstance(base, str):
                return [], []
            time_base = Fraction(base)
            if time_base <= 0 or abs(float(pts * time_base) - stamp) > 1e-6:
                return [], []
            times.append(stamp)
        if abs(times[0] - span[0]) > 1e-9 or times[-1] >= span[1]:
            return [], []
        last_duration = metadata.get("last_frame_duration_s")
        if (
            isinstance(last_duration, bool)
            or not isinstance(last_duration, (int, float))
            or not math.isfinite(last_duration)
            or last_duration <= 0
            or abs(times[-1] + last_duration - span[1]) > 1e-6
        ):
            return [], []
        return times, list(range(count))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError, OverflowError):
        return [], []


def _evaluate_technical(analysis, directory, config):
    span = bounds(analysis)
    if not span:
        decoded = analysis.get("metadata", {}).get("frame_count", 0) or 0
        interrupted = decoded > 0 or "decode_corrupt" in analysis.get("issues", [])
        state = "review" if interrupted else "exclude" if analysis.get("media_invalid") else "error"
        reason = "decode_interrupted_unknown_range" if interrupted else "unusable_media_timeline"
        return {
            route: {
                "decision": state,
                "reasons": [reason],
                "intervals": [],
                "durations_s": {},
                "validation_status": "engineering_only",
                "quality_accuracy_claim": False,
            }
            for route in ROUTES
        }
    times, ids = technical_timeline(analysis, directory)
    gaps = localized_timestamp_gaps(analysis, directory, config["interval_policy"]["timestamp_gap_s"])
    # Diagnostic negatives are not evidence of a broken media file.
    issues = list(analysis.get("issues", []))
    if gaps:
        issues = [x for x in issues if x != "timestamp_gap_requires_review"]
    elif times and any(
        b - a > config["interval_policy"]["timestamp_gap_s"] for a, b in zip(times, times[1:])
    ):
        issues.append("timestamp_gap_unlocalized")
    edges = sorted({span[0], span[1], *(t for gap in gaps for t in (gap["start_s"], gap["end_s"]))})
    result = {}
    for route in ROUTES:
        records = []
        for a, b in zip(edges, edges[1:]):
            reason, state = ["technical_checks_passed"], "pass"
            if "decode_corrupt" in issues and analysis.get("coverage", {}).get("decode") != "full":
                reason, state = ["decode_interrupted_unknown_range"], "review"
            elif analysis.get("media_invalid"):
                reason, state = ["invalid_media"], "exclude"
            elif analysis.get("status") != "complete":
                reason, state = issues or ["check_failed"], "error"
            elif analysis.get("coverage", {}).get("decode") != "full":
                reason, state = ["incomplete_decode"], "review"
            elif not times:
                reason, state = ["frame_timeline_unavailable"], "review"
            elif issues:
                reason, state = issues, "review"
            elif any(g["start_s"] < b and g["end_s"] > a for g in gaps):
                reason, state = ["timestamp_gap"], "review"
            source_range = None
            if times:
                lo, hi = bisect.bisect_left(times, a), bisect.bisect_left(times, b)
                source_range = [ids[lo], ids[hi] if hi < len(ids) else ids[-1] + 1]
            records.append(
                {
                    "interval_id": digest([route, a, b])[:24],
                    "start_s": a,
                    "end_s": b,
                    "source_frame_range": source_range,
                    "decision": state,
                    "reasons": reason,
                    "admission_basis": "technical",
                    "validation_status": "engineering_only",
                }
            )
        result[route] = summarize(records)
    return result


def evaluate(analysis, directory, config):
    return _evaluate_technical(analysis, directory, config)
