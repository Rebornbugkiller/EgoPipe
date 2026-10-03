"""将原始逐帧标注烧录到可直接播放的 MP4；预览不改变标注本身。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import av
import numpy as np

from .geometry import GeometryError, load_camera_track, load_hand_track
from .review import _captions, _json, _probe_video, _project_joints, _projection

EDGES = [(0, start) for start in (1, 5, 9, 13, 17)] + [
    (start + offset, start + offset + 1) for start in (1, 5, 9, 13, 17) for offset in range(3)
]
COLORS = ((106, 224, 173), (114, 180, 255))


def _font(path: str | Path | None, size: int):
    from PIL import ImageFont

    candidates = (
        [Path(path)]
        if path
        else [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Light.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    if path:
        raise FileNotFoundError(path)
    return ImageFont.load_default(size=size)


def _lines(draw, text: str, font, width: int) -> list[str]:
    lines, current = [], ""
    for character in text:
        if character == "\n" or (current and draw.textlength(current + character, font=font) > width):
            lines.append(current)
            current = "" if character == "\n" else character
        else:
            current += character
    if current:
        lines.append(current)
    return lines


def render_overlay(
    video_path: str | Path,
    camera_path: str | Path,
    hands_path: str | Path,
    calibration_path: str | Path,
    captions_path: str | Path | None,
    destination: str | Path,
    font_path: str | Path | None = None,
    synthetic: bool = False,
    clip: dict | None = None,
) -> str:
    """逐帧投影 21 点；保留原始帧间隔，输出播放时间从零开始，不包含音频。"""
    from PIL import Image, ImageDraw

    source = Path(video_path).resolve(strict=True)
    target = Path(destination).resolve()
    if target == source:
        raise ValueError("叠加视频不能覆盖源视频")
    camera, hands = load_camera_track(camera_path), load_hand_track(hands_path)
    if not len(camera.timestamps_s) or not np.array_equal(camera.timestamps_s, hands.timestamps_s):
        raise GeometryError("相机与手必须包含精确一致的非空时间轴")
    if clip is not None and (clip.get("start_s") != float(camera.timestamps_s[0])
            or clip.get("frame_end", 0) - clip.get("frame_start", 0) != len(camera.timestamps_s)
            or clip.get("coordinate_scope") != "independent_clip"):
        raise GeometryError("叠加片段来源与轨迹不一致")
    projection = _projection(_json(calibration_path), _probe_video(source))
    if not projection["enabled"]:
        raise GeometryError(projection["notice"])
    captions = _captions(captions_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name("." + target.stem + ".tmp.mp4")
    count = 0
    try:
        with av.open(str(source)) as decoded, av.open(str(temporary), "w") as encoded:
            stream = decoded.streams.video[0]
            output = encoded.add_stream("libx264", rate=stream.average_rate or 30)
            output.width, output.height = stream.width, stream.height
            output.pix_fmt = "yuv420p"
            output.options = {"crf": "19", "preset": "fast"}
            output.time_base = stream.time_base
            output.codec_context.time_base = stream.time_base
            font_size = max(14, round(stream.width / 58))
            font = _font(font_path, font_size)
            measure = ImageDraw.Draw(Image.new("RGB", (stream.width, 1)))
            caption_lines = [
                (segment, _lines(measure, segment["caption"], font, stream.width - 24))
                for segment in captions
            ]
            maximum_caption_lines = max(
                (
                    sum(
                        len(lines)
                        for segment, lines in caption_lines
                        if segment["start_s"] <= start < segment["end_s"]
                    )
                    for start in [segment["start_s"] for segment in captions]
                ),
                default=0,
            )
            scale_names = {
                "relative": "相对尺度",
                "metric_estimated": "模型估计米制",
                "metric_calibrated": "标定米制",
            }
            legend = _lines(
                measure,
                f"左手：绿色　右手：蓝色　相机：{scale_names[camera.scale_status]}　手：{scale_names[hands.scale_status]}",
                font,
                stream.width - 24,
            )
            line_height = int(font_size * 1.5)
            panel_height = (maximum_caption_lines + len(legend) + 1) * line_height + 16
            output.height = (stream.height + panel_height + 1) // 2 * 2
            first_pts = None
            if clip:
                decoded.seek(math.floor(clip["start_s"] / float(stream.time_base)),
                             stream=stream, backward=True, any_frame=False)
            for frame in decoded.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    raise GeometryError("源视频缺少 PTS")
                timestamp = float(frame.pts * frame.time_base)
                if clip and timestamp < camera.timestamps_s[0]:
                    continue
                if clip and count == len(hands.timestamps_s):
                    break
                if count >= len(hands.timestamps_s) or abs(timestamp - hands.timestamps_s[count]) > 1e-9:
                    raise GeometryError("视频帧与标注时间戳不一致，停止导出")
                if first_pts is None:
                    first_pts = frame.pts * frame.time_base
                picture = Image.fromarray(frame.to_ndarray(format="rgb24"))
                draw = ImageDraw.Draw(picture)
                points = _project_joints(hands.joints_camera[count], hands.valid[count], projection)
                thickness = max(2, stream.width // 500)
                for side in range(2):
                    for start, end in EDGES:
                        if points[side][start] is None or points[side][end] is None:
                            continue
                        a, b = np.asarray(points[side][start]), np.asarray(points[side][end])
                        # 补全骨架用分段线，避免与直接观测混淆。
                        steps = range(0, 10, 2) if hands.inferred[count, side] else (0,)
                        for step in steps:
                            lo, hi = (step / 10, (step + 1) / 10) if hands.inferred[count, side] else (0, 1)
                            draw.line(
                                [tuple(a + (b - a) * lo), tuple(a + (b - a) * hi)],
                                fill=COLORS[side],
                                width=thickness,
                            )
                    for point in points[side]:
                        if point is not None:
                            x, y = point
                            r = thickness + 1
                            draw.ellipse((x - r, y - r, x + r, y + r), fill=COLORS[side])
                panel = Image.new("RGB", (stream.width, output.height), (15, 22, 32))
                panel.paste(picture)
                picture, draw = panel, ImageDraw.Draw(panel)
                label = "SYNTHETIC" if synthetic else "MODEL PREDICTIONS"
                status = (
                    f"{label} | frame {count} | PTS {timestamp:.3f}s | "
                    f"camera {int(camera.valid[count])} | L {int(hands.valid[count, 0])} "
                    f"R {int(hands.valid[count, 1])}"
                )
                lines = [status, *legend]
                for segment, wrapped in caption_lines:
                    if segment["start_s"] <= timestamp < segment["end_s"]:
                        lines.extend(wrapped)
                y = stream.height + 4
                for text in lines:
                    draw.text((12, y + 3), text, font=font, fill="white")
                    y += line_height
                result = av.VideoFrame.from_ndarray(np.asarray(picture), format="rgb24")
                result.time_base = stream.time_base
                result.pts = round((frame.pts * frame.time_base - first_pts) / stream.time_base)
                for packet in output.encode(result):
                    encoded.mux(packet)
                count += 1
            if count != len(hands.timestamps_s):
                raise GeometryError("视频帧数与标注帧数不一致")
            for packet in output.encode():
                encoded.mux(packet)
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    target.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema_version": "ego.overlay.v1",
                "frame_count": count,
                "source_pts_start_s": float(hands.timestamps_s[0]),
                "audio_included": False,
                "synthetic": synthetic,
                "clip": clip,
                "timestamps": "source frame intervals preserved; playback starts at zero",
                "note": "逐帧模型投影预览；不是 3D 精度验证。原始数据在 NPZ/Parquet 中。",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(target)
