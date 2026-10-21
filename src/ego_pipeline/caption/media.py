"""按源 PTS 制作短时 CFR 模型输入；代理只改变表示，不压缩时间。"""
from __future__ import annotations

import bisect
import math
import os
from fractions import Fraction
from pathlib import Path

import av

from ..contracts import file_digest
from ..media import iter_frames
from ..store import write_json


def plan_windows(index, settings):
    start, end = float(index["start_s"]), float(index["end_s"])
    timestamps = index["timestamps_s"]
    width, context = settings["window_s"], settings["context_s"]
    if not (math.isfinite(start) and math.isfinite(end) and start < end and timestamps):
        raise ValueError("Caption 需要非空且有效的源 PTS 索引")
    result = []
    for number in range(math.ceil((end - start) / width)):
        core_start, core_end = start + number * width, min(end, start + (number + 1) * width)
        if core_start >= core_end:
            continue
        context_start, context_end = max(start, core_start - context), min(end, core_end + context)
        first = max(0, bisect.bisect_right(timestamps, context_start) - 1)
        last = max(first + 1, bisect.bisect_left(timestamps, context_end))
        result.append({"window_id": f"window-{number:06d}", "core_start_s": core_start,
                       "core_end_s": core_end, "context_start_s": context_start,
                       "context_end_s": context_end, "frame_start": first, "frame_end": last})
    return result


def make_proxy(video_path, index, window, output_dir, *, fps, settings):
    """代理事件秒数用 start_s + seconds 回源；重复帧仅作为证据保存。"""
    start, end = float(window["context_start_s"]), float(window["context_end_s"])
    duration = end - start
    if (not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0
            or start < index["start_s"] or end > index["end_s"]):
        raise ValueError("代理窗口必须在源视频范围内，并提供有效采样率")
    options = settings["proxy"]
    timestamps = index["timestamps_s"]
    count = max(1, math.ceil(duration * fps - 1e-10))
    rows = []
    previous = None
    for proxy_index in range(count):
        proxy_time = proxy_index / fps
        target = start + proxy_time
        selected = min(len(timestamps) - 1, max(0, bisect.bisect_right(timestamps, target) - 1))
        actual = float(timestamps[selected])
        rows.append({"proxy_frame": proxy_index, "proxy_time_s": proxy_time,
                     "target_source_time_s": target, "source_frame": selected,
                     "source_pts_s": actual, "selection_error_s": target - actual,
                     "repeated_source_frame": selected == previous,
                     "source_gap": target - actual > options["max_gap_s"]})
        previous = selected
    selected_indices = {row["source_frame"] for row in rows}
    first, last = min(selected_indices), max(selected_indices) + 1
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination, temporary = output / "proxy.mp4", output / ".proxy.tmp.mp4"
    sampling_path = output / "sampling.json"
    scale = min(1.0, options["max_side"] / max(index["width"], index["height"]))
    width = max(2, math.floor(index["width"] * scale / 2) * 2)
    height = max(2, math.floor(index["height"] * scale / 2) * 2)
    source_iter = iter_frames(video_path, first, last, timestamps_s=timestamps,
                              selected_indices=selected_indices, decoder_threads=options["decoder_threads"])
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    # 短尾只能末端保持补齐；缩短末帧会改变 MP4 average_rate，使下游按平均帧率重建的时刻伸缩。
    model_duration = count / fps
    time_base = Fraction(1, 1_000_000)
    try:
        with av.open(str(temporary), mode="w", format="mp4", options={"movflags": "+faststart"}) as container:
            stream = container.add_stream(options["codec"], rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.time_base = time_base
            stream.codec_context.time_base = time_base
            stream.options = {"crf": str(options["crf"]), "preset": "veryfast", "bf": "0"}

            def mux(packets):
                for packet in packets:
                    packet.duration = max(1, round((1 / fps) / packet.time_base))
                    container.mux(packet)

            cached_index, cached_rgb = None, None
            for row in rows:
                if cached_index != row["source_frame"]:
                    cached_index, actual_pts, cached_rgb = next(source_iter)
                    if cached_index != row["source_frame"] or actual_pts != row["source_pts_s"]:
                        raise ValueError("代理取帧与源 PTS 索引不一致")
                frame = av.VideoFrame.from_ndarray(cached_rgb, format="rgb24")
                frame = frame.reformat(width=width, height=height, format="yuv420p")
                frame.pts = round(row["proxy_time_s"] / time_base)
                frame.time_base = time_base
                mux(stream.encode(frame))
            if next(source_iter, None) is not None:
                raise ValueError("代理解码返回了未规划的帧")
            mux(stream.encode(None))
        os.replace(temporary, destination)
    finally:
        source_iter.close()
        temporary.unlink(missing_ok=True)
    sampling = {"schema_version": 1, "time_basis": "source_pts_seconds",
                "source_start_s": start, "source_end_s": end, "source_duration_s": duration,
                "time_transform": {"source_offset_s": start, "scale": 1.0},
                "fps": float(fps), "frame_count": count, "width": width, "height": height,
                "model_duration_s": model_duration, "tail_padding_s": max(0.0, model_duration - duration),
                "nominal_grid_duration_s": model_duration,
                "last_source_frame_duration_s": duration - (count - 1) / fps,
                "has_source_gaps": any(row["source_gap"] for row in rows), "frames": rows}
    write_json(sampling_path, sampling)
    return {"path": str(destination), "start_s": start, "end_s": end,
            "duration_s": duration, "fps": float(fps), "frame_count": count,
            "sampling_path": str(sampling_path), "proxy_sha256": file_digest(destination),
            "has_source_gaps": sampling["has_source_gaps"], "model_duration_s": model_duration,
            "tail_padding_s": sampling["tail_padding_s"]}
