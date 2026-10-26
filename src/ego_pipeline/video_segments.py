"""按源 PTS 分段；只生成区间和索引，不裁视频、不猜测跨段相机连续性。"""

from __future__ import annotations

import bisect
import copy
import math
from typing import Any

from .contracts import digest, validate_allowed_intervals
from .media import VideoError, _validate_timestamps


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须是有限正数")
    return float(value)


def _timeline(index: dict[str, Any]) -> tuple[list[float], float, int]:
    if not isinstance(index, dict):
        raise VideoError("视频索引必须是对象")
    times = index.get("timestamps_s")
    if not isinstance(times, list) or any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in times):
        raise VideoError("timestamps_s 必须是源时间戳数值列表")
    _validate_timestamps(times)
    if type(index.get("frame_count")) is not int or index["frame_count"] != len(times):
        raise VideoError("索引帧数与时间轴长度不一致")
    end = index.get("end_s")
    if isinstance(end, bool) or not isinstance(end, (int, float)) or not math.isfinite(end) or end <= times[-1]:
        raise VideoError("索引结束时间必须完整覆盖末帧")
    source_range = index.get("source_frame_range", [0, len(times)])
    if (not isinstance(source_range, (list, tuple)) or len(source_range) != 2
            or any(type(x) is not int for x in source_range)
            or source_range[0] < 0 or source_range[1] - source_range[0] != len(times)):
        raise VideoError("source_frame_range 必须是与索引等长的源帧区间")
    return times, float(end), source_range[0]


def _range(index: dict[str, Any], segment: dict[str, Any]) -> tuple[int, int]:
    times, _, offset = _timeline(index)
    if not isinstance(segment, dict):
        raise VideoError("片段描述必须是对象")
    start, end = segment.get("frame_start"), segment.get("frame_end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(times):
        raise VideoError("片段帧区间必须是索引内非空的 [start,end)")
    if segment.get("source_frame_range", [offset + start, offset + end]) != [offset + start, offset + end]:
        raise VideoError("片段 source_frame_range 与源索引不一致")
    return start, end


def _segment(index: dict[str, Any], start: int, end: int, segment_id: str, depth: int) -> dict[str, Any]:
    times = index["timestamps_s"]
    offset = index.get("source_frame_range", [0, len(times)])[0]
    end_s = times[end] if end < len(times) else index["end_s"]
    return {
        "segment_id": segment_id,
        "frame_start": start,
        "frame_end": end,
        "source_frame_range": [offset + start, offset + end],
        "start_s": times[start],
        "end_s": end_s,
        "duration_s": end_s - times[start],
        "retry_depth": depth,
    }


def plan_video_segments(
    index: dict[str, Any], *, target_s: float = 120, max_s: float = 300,
    allowed_intervals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """从首帧起按真实时间切片，每帧恰好属于一段，短尾段也保留。"""
    target_s, max_s = _positive(target_s, "target_s"), _positive(max_s, "max_s")
    if target_s > max_s:
        raise ValueError("target_s 不能大于 max_s")
    times, video_end, offset = _timeline(index)
    if allowed_intervals is not None:
        validate_allowed_intervals(allowed_intervals)
        result = []
        for interval in allowed_intervals:
            lo, hi = (value - offset for value in interval["source_frame_range"])
            if not 0 <= lo < hi <= len(times):
                raise VideoError("获准源帧区间超出原片索引")
            end_s = times[hi] if hi < len(times) else video_end
            if (abs(times[lo] - interval["start_s"]) > 1e-6
                    or abs(end_s - interval["end_s"]) > 1e-6):
                raise VideoError("获准源帧区间与原片 PTS 不一致")
            window = segment_index(index, _segment(index, lo, hi, "admitted", 0))
            for part in plan_video_segments(window, target_s=target_s, max_s=max_s):
                result.append({**part, "frame_start": lo + part["frame_start"],
                    "frame_end": lo + part["frame_end"],
                    "segment_id": "admitted_" + digest(interval)[:16] + "." + part["segment_id"],
                    "admission_interval": copy.deepcopy(interval)})
        return result
    result = []
    start = 0
    while start < len(times):
        end = bisect.bisect_left(times, times[start] + target_s, lo=start + 1)
        end_s = times[end] if end < len(times) else video_end
        if end_s - times[start] > max_s:
            # 优先选不越过硬上限的已有帧边界，绝不按名义 FPS 算帧数。
            end = bisect.bisect_right(times, times[start] + max_s, lo=start + 1) - 1
            if end <= start:
                raise VideoError("单帧持续时间超过 max_s，无法在保留原时间轴时满足分段上限")
        result.append(_segment(index, start, end, f"segment_{len(result):06d}", 0))
        start = end
    return result


def segment_index(index: dict[str, Any], segment: dict[str, Any]) -> dict[str, Any]:
    """片段使用本地帧号，但保留源 PTS 和源帧区间；不携带整源时间轴。"""
    start, end = _range(index, segment)
    times, video_end, offset = _timeline(index)
    result = {k: copy.deepcopy(v) for k, v in index.items()
              if k not in {"timestamps_s", "full_timestamps_s", "motion_precheck"}}
    clip_times = times[start:end]
    clip_end = times[end] if end < len(times) else video_end
    result.update(
        timestamps_s=clip_times, frame_count=end - start, frame_start=0, frame_end=end - start,
        start_s=clip_times[0], end_s=clip_end, duration_s=clip_end - clip_times[0],
        source_frame_range=[offset + start, offset + end],
        source_video_path=index.get("source_video_path", index.get("video_path")),
        segment_id=segment.get("segment_id"), retry_depth=segment.get("retry_depth", 0),
    )
    # 预检只保留与本片段相交的报告；区间帧号随索引一起变成本地编号。
    if "motion_precheck" in index:
        report = copy.deepcopy(index["motion_precheck"])
        intervals = []
        for interval in report.get("intervals", []):
            lo, hi = max(start, interval["frame_start"]), min(end, interval["frame_end"])
            if lo < hi:
                row = dict(interval)
                row.update(frame_start=lo - start, frame_end=hi - start, start_s=times[lo],
                           end_s=times[hi] if hi < len(times) else video_end,
                           source_frame_range=[offset + lo, offset + hi])
                minimum = report.get("parameters", {}).get("min_static_s", 20.0)
                if row["state"] == "static_candidate" and row["end_s"] - row["start_s"] < minimum:
                    row["state"] = "uncertain"
                intervals.append(row)
        report["intervals"] = intervals
        report["counts"] = {state: sum(r["frame_end"] - r["frame_start"] for r in intervals
                                      if r["state"] == state)
                            for state in ("keep", "static_candidate", "uncertain")}
        result["motion_precheck"] = report
    return result


def hand_frame_ranges(index: dict[str, Any], *, window_s: float = 15) -> list[tuple[int, int]]:
    """按 PTS 生成手模型的连续本地帧批次，不重叠、不漏尾帧。"""
    window_s = _positive(window_s, "window_s")
    times, _, _ = _timeline(index)
    result = []
    start = 0
    while start < len(times):
        end = bisect.bisect_left(times, times[start] + window_s, lo=start + 1)
        result.append((start, end))
        start = end
    return result


def bisect_video_segment(
    index: dict[str, Any], segment: dict[str, Any], *, max_depth: int = 2,
) -> list[dict[str, Any]]:
    """容量失败后按源时间二等分；到达重试深度或仅一帧时返回空列表。"""
    if type(max_depth) is not int or not 0 <= max_depth <= 2:
        raise ValueError("max_depth 必须是 0 到 2 的整数")
    start, end = _range(index, segment)
    depth = segment.get("retry_depth", 0)
    if type(depth) is not int or depth < 0:
        raise ValueError("retry_depth 必须是非负整数")
    if depth >= max_depth or end - start < 2:
        return []
    times, video_end, _ = _timeline(index)
    end_s = times[end] if end < len(times) else video_end
    midpoint = (times[start] + end_s) / 2
    split = min(end - 1, max(start + 1, bisect.bisect_left(times, midpoint, start + 1, end)))
    parent = segment.get("segment_id", "segment")
    result = [_segment(index, lo, hi, f"{parent}.{number}", depth + 1)
              for number, (lo, hi) in enumerate(((start, split), (split, end)))]
    for child in result:
        child["parent_segment_id"] = parent
        if "admission_interval" in segment:
            child["admission_interval"] = copy.deepcopy(segment["admission_interval"])
    return result
