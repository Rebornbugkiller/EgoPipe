"""视频索引与按展示帧解码。所有时间均保留源 PTS，不擅自归零。"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Collection, Iterator, Mapping
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import av
import numpy as np

from .decoding import configure_decoder, validate_decoder_threads


class VideoError(ValueError):
    """视频损坏或不能建立可信时间轴。"""


def _timestamp(frame: av.VideoFrame) -> float:
    if frame.pts is None or frame.time_base is None:
        raise VideoError("视频帧没有 PTS 或 time_base，不能猜测原始时间戳")
    value = float(frame.pts * frame.time_base)
    if not math.isfinite(value):
        raise VideoError("视频包含非有限时间戳")
    return value


def _validate_timestamps(timestamps: list[float]) -> None:
    if not timestamps:
        raise VideoError("视频没有可解码的展示帧")
    if any(not math.isfinite(t) for t in timestamps):
        raise VideoError("时间轴包含非有限值")
    if any(b <= a for a, b in pairwise(timestamps)):
        raise VideoError("视频 PTS 必须严格递增；发现重复或倒序 PTS")


MOTION_PRECHECK_DEFAULTS = {
    "enabled": False,
    "max_side": 160,
    "min_static_s": 20.0,
    "static_mean_absdiff": 0.5,
    "static_max_absdiff": 4.0,
    "motion_mean_absdiff": 2.0,
    "motion_max_absdiff": 12.0,
    "min_stddev": 2.0,
    "max_gap_s": 0.25,
}


def validate_motion_precheck(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """预检阈值只用于候选报告；不能把低清像素静止当作没有有效动作。"""
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("motion_precheck 必须是对象")
    supplied = dict(config or {})
    if set(supplied) - set(MOTION_PRECHECK_DEFAULTS):
        raise ValueError(f"未知 motion_precheck 参数: {sorted(set(supplied) - set(MOTION_PRECHECK_DEFAULTS))}")
    result = {**MOTION_PRECHECK_DEFAULTS, **supplied}
    if type(result["enabled"]) is not bool:
        raise ValueError("motion_precheck.enabled 必须是布尔值")
    if type(result["max_side"]) is not int or not 8 <= result["max_side"] <= 512:
        raise ValueError("motion_precheck.max_side 必须是 8 到 512 的整数")
    for key in set(MOTION_PRECHECK_DEFAULTS) - {"enabled", "max_side"}:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"motion_precheck.{key} 必须是有限正数")
    if result["min_static_s"] < 20:
        raise ValueError("motion_precheck.min_static_s 不能小于 20 秒")
    for suffix in ("mean_absdiff", "max_absdiff"):
        if result[f"static_{suffix}"] >= result[f"motion_{suffix}"]:
            raise ValueError("静止候选阈值必须小于运动阈值")
    return result


class _MotionPrecheck:
    """逐帧比较低清灰度，只保留前一张图和每帧状态，不保存 RGB 视频。"""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.previous: np.ndarray | None = None
        self.previous_stddev = 0.0
        self.previous_time = 0.0
        self.states: list[int] = []  # 0=候选静止，1=不确定，2=必须保留。

    def add(self, frame: av.VideoFrame, timestamp: float) -> None:
        scale = min(1.0, self.config["max_side"] / max(frame.width, frame.height))
        gray = frame.reformat(width=max(1, round(frame.width * scale)),
                              height=max(1, round(frame.height * scale)), format="gray").to_ndarray()
        gray = gray.astype(np.int16)
        stddev = float(np.std(gray))
        state = 0 if stddev >= self.config["min_stddev"] else 1
        if self.previous is not None:
            delta = np.abs(gray - self.previous)
            mean, maximum = float(np.mean(delta)), int(np.max(delta))
            if mean >= self.config["motion_mean_absdiff"] or maximum >= self.config["motion_max_absdiff"]:
                state = 2
            elif (state == 1 or self.previous_stddev < self.config["min_stddev"]
                  or timestamp - self.previous_time > self.config["max_gap_s"]
                  or mean > self.config["static_mean_absdiff"] or maximum > self.config["static_max_absdiff"]):
                state = 1
            # 变化由两帧共同确定，两端都保护，避免一帧短动作落进静止区间。
            self.states[-1] = max(self.states[-1], state)
        self.states.append(state)
        self.previous, self.previous_stddev, self.previous_time = gray, stddev, timestamp

    def report(self, timestamps: list[float], end_s: float) -> dict[str, Any]:
        states = self.states.copy()
        start = 0
        while start < len(states):
            end = start + 1
            while end < len(states) and states[end] == states[start]:
                end += 1
            interval_end = timestamps[end] if end < len(states) else end_s
            if states[start] == 0 and (end - start < 2 or interval_end - timestamps[start] < self.config["min_static_s"]):
                states[start:end] = [1] * (end - start)
            start = end
        labels = {0: "static_candidate", 1: "uncertain", 2: "keep"}
        intervals = []
        start = 0
        while start < len(states):
            end = start + 1
            while end < len(states) and states[end] == states[start]:
                end += 1
            intervals.append({"frame_start": start, "frame_end": end, "start_s": timestamps[start],
                              "end_s": timestamps[end] if end < len(states) else end_s,
                              "state": labels[states[start]]})
            start = end
        return {"version": "ego.motion_precheck.v1", "parameters": dict(self.config),
                "policy": "report_only_no_frame_removal", "intervals": intervals,
                "counts": {label: states.count(code) for code, label in labels.items()}}


def index_video(
    path: str | Path, *, decoder_threads: int = 0, motion_precheck: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """解码建立准确索引；duration_s 是首帧开始至末帧结束的长度。"""
    validate_decoder_threads(decoder_threads)
    motion_config = validate_motion_precheck(motion_precheck)
    motion = _MotionPrecheck(motion_config) if motion_config["enabled"] else None
    source = Path(path).resolve()
    timestamps: list[float] = []
    last_duration = 0.0
    try:
        with av.open(str(source), options={"err_detect": "explode"}) as container:
            if not container.streams.video:
                raise VideoError("输入文件没有视频流")
            stream = container.streams.video[0]
            configure_decoder(stream, decoder_threads)
            if stream.time_base is None:
                raise VideoError("视频流没有 time_base")
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            width, height = stream.codec_context.width, stream.codec_context.height
            for frame in container.decode(stream):
                timestamps.append(_timestamp(frame))
                duration = getattr(frame, "duration", 0) or 0
                last_duration = float(duration * frame.time_base)
                if frame.width != width or frame.height != height:
                    raise VideoError("同一视频内分辨率发生变化，请先按变化点拆分")
                if motion is not None:
                    motion.add(frame, timestamps[-1])
            _validate_timestamps(timestamps)
            declared_frames = getattr(stream, "frames", 0)
            if declared_frames and declared_frames != len(timestamps):
                raise VideoError(f"视频解码不完整：声明 {declared_frames} 帧，实际解出 {len(timestamps)} 帧")
            if last_duration <= 0:
                intervals = [b - a for a, b in pairwise(timestamps)]
                last_duration = median(intervals) if intervals else (1 / fps if fps > 0 else 0)
            if not math.isfinite(last_duration) or last_duration <= 0:
                raise VideoError("无法确定末帧持续时间")
            end_s = timestamps[-1] + last_duration
            duration_s = end_s - timestamps[0]
            result = {
                "video_path": str(source),
                "width": width,
                "height": height,
                "frame_count": len(timestamps),
                "timestamps_s": timestamps,
                "start_s": timestamps[0],
                "end_s": end_s,
                "duration_s": duration_s,
                "fps": fps if fps > 0 else len(timestamps) / duration_s,
                "time_base": str(stream.time_base),
            }
            if motion is not None:
                result["motion_precheck"] = motion.report(timestamps, end_s)
            return result
    except (av.FFmpegError, OSError) as exc:
        raise VideoError(f"无法解析视频 {source.name}：{exc}") from exc


def write_index(index: dict[str, Any], path: str | Path) -> str:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return str(destination)


def read_index(path: str | Path) -> dict[str, Any]:
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_timestamps(result["timestamps_s"])
    if result["frame_count"] != len(result["timestamps_s"]):
        raise VideoError("索引帧数与时间轴长度不一致")
    return result


def iter_frames(
    video_path: str | Path,
    frame_start: int = 0,
    frame_end: int | None = None,
    *,
    timestamps_s: list[float] | None = None,
    selected_indices: Collection[int] | None = None,
    decoder_threads: int = 0,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """返回全局帧号、源时间戳、RGB 数组，区间为 [start, end)。

    timestamps_s 若提供必须是全视频索引。此时先 seek 到之前的关键帧，再用
    原始时间轴定位展示帧。没有索引则从头顺序解码，保证 B 帧、变帧率下帧号准确。
    selected_indices 只限制输出及 RGB 转换；区间内未选中帧仍参与 PTS 和连续性校验。
    decoder_threads=0 保留原线程策略；显式候选只改变解码执行线程。
    """
    validate_decoder_threads(decoder_threads)
    if not isinstance(frame_start, int) or frame_start < 0:
        raise ValueError("frame_start 必须是非负整数")
    if frame_end is not None and (not isinstance(frame_end, int) or frame_end < frame_start):
        raise ValueError("frame_end 必须是大于等于 frame_start 的整数")
    if timestamps_s is not None:
        _validate_timestamps(timestamps_s)
        if frame_end is None:
            frame_end = len(timestamps_s)
        if frame_start > len(timestamps_s) or frame_end > len(timestamps_s):
            raise VideoError("请求帧区间超出视频索引")
    selection = None if selected_indices is None else tuple(selected_indices)
    if selection is not None and any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < frame_start
        or (frame_end is not None and index >= frame_end)
        for index in selection
    ):
        raise ValueError("selected_indices 必须为请求帧区间内的整数")
    selected = None if selection is None else set(selection)
    if frame_end == frame_start:
        return
    expected = frame_start
    try:
        with av.open(str(video_path), options={"err_detect": "explode"}) as container:
            if not container.streams.video:
                raise VideoError("输入文件没有视频流")
            stream = container.streams.video[0]
            configure_decoder(stream, decoder_threads)
            if timestamps_s is not None and frame_start > 0:
                seek_pts = math.floor(timestamps_s[frame_start] / float(stream.time_base))
                container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            previous = -math.inf
            for decoded_idx, frame in enumerate(container.decode(stream)):
                timestamp = _timestamp(frame)
                if timestamp <= previous:
                    raise VideoError("解码结果 PTS 不严格递增")
                previous = timestamp
                if timestamps_s is None:
                    global_idx = decoded_idx
                else:
                    global_idx = bisect.bisect_left(timestamps_s, timestamp)
                    if global_idx == len(timestamps_s) or timestamps_s[global_idx] != timestamp:
                        raise VideoError("实际 PTS 与索引不一致，视频可能已被替换")
                if global_idx < frame_start:
                    continue
                if frame_end is not None and global_idx >= frame_end:
                    break
                if global_idx != expected:
                    raise VideoError(f"解码漏帧：需要第 {expected} 帧，实际为 {global_idx}")
                if selected is None or global_idx in selected:
                    yield global_idx, timestamp, frame.to_ndarray(format="rgb24")
                expected += 1
            if frame_end is not None and expected != frame_end:
                raise VideoError(f"视频提前结束：需要到第 {frame_end} 帧，实际到 {expected}")
            if selected and max(selected) >= expected:
                raise VideoError("选取帧超出实际视频范围")
    except (av.FFmpegError, OSError) as exc:
        raise VideoError(f"视频解码失败：{exc}") from exc


def read_frames(
    video_path: str | Path,
    frame_start: int,
    frame_end: int,
    *,
    timestamps_s: list[float] | None = None,
) -> list[tuple[int, float, np.ndarray]]:
    """小批次便利接口；长视频请使用 iter_frames 避免堆积解码帧。"""
    return list(iter_frames(video_path, frame_start, frame_end, timestamps_s=timestamps_s))


def sample_frame_indices(
    timestamps_s: list[float],
    start_s: float,
    end_s: float,
    sample_fps: float,
) -> list[int]:
    """按时间抽帧；保留全局帧号，变帧率视频也不会重复选择同一帧。"""
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps 必须是有限正数")
    lo = bisect.bisect_left(timestamps_s, start_s)
    hi = bisect.bisect_left(timestamps_s, end_s)
    if lo >= hi:
        return []
    chosen = {lo}
    for step in range(math.ceil((end_s - start_s) * sample_fps)):
        target = start_s + step / sample_fps
        if target >= end_s:
            break
        idx = bisect.bisect_left(timestamps_s, target, lo, hi)
        if idx < hi:
            chosen.add(idx)
    return sorted(chosen)


def caption_windows(
    index: dict[str, Any],
    window_s: float = 20,
    overlap_s: float = 2,
    sample_fps: float = 2,
) -> list[dict[str, Any]]:
    """生成覆盖视频的源 PTS 时间窗口，不额外生成完全被覆盖的尾窗口。"""
    if not all(math.isfinite(x) for x in (window_s, overlap_s, sample_fps)):
        raise ValueError("窗口参数必须是有限数值")
    if window_s <= 0 or not 0 <= overlap_s < window_s or sample_fps <= 0:
        raise ValueError("要求 window_s > overlap_s >= 0，sample_fps > 0")
    timestamps = index["timestamps_s"]
    _validate_timestamps(timestamps)
    start_s = timestamps[0]
    video_end = index.get("end_s", start_s + index["duration_s"])
    if not math.isfinite(video_end) or video_end <= timestamps[-1]:
        raise ValueError("视频结束时间必须完整覆盖末帧")
    result = []
    number = 0
    while True:
        start = start_s + number * (window_s - overlap_s)
        end = min(start + window_s, video_end)
        frame_start = bisect.bisect_left(timestamps, start)
        frame_end = bisect.bisect_left(timestamps, end)
        if frame_start < frame_end:
            result.append(
                {
                    "window_id": f"window_{number:06d}",
                    "start_s": start,
                    "end_s": end,
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "frame_indices": sample_frame_indices(timestamps, start, end, sample_fps),
                    "sample_fps": sample_fps,
                }
            )
        if end >= video_end:
            break
        number += 1
    return result
