"""从同一原视频渲染原始/时序手部对照，严格保留选中帧的原始 PTS 间隔。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import load_hand_track
from ego_pipeline.overlay import COLORS, EDGES, _font
from ego_pipeline.review import _json, _probe_video, _project_joints, _projection


def render_comparison(
    source: Path, raw_path: Path, filtered_path: Path, calibration: Path, output: Path,
    start_s: float = 0, end_s: float | None = None, crop: tuple[int, int, int, int] | None = None,
) -> dict:
    """双栏相同画面、不同骨架；时间参数相对视频首帧，不改变输入文件。"""
    inputs = [p.resolve(strict=True) for p in (source, raw_path, filtered_path, calibration)]
    output = output.resolve()
    if output in inputs or output.exists() or output.with_suffix('.json').exists():
        raise ValueError("对照视频需要新文件名，不能覆盖输入或已有结果")
    if start_s < 0 or (end_s is not None and end_s <= start_s):
        raise ValueError("对照时间范围无效")
    raw, filtered = load_hand_track(raw_path), load_hand_track(filtered_path)
    if not np.array_equal(raw.timestamps_s, filtered.timestamps_s):
        raise ValueError("对照时间轴必须精确一致")
    if not len(raw.timestamps_s):
        raise ValueError("空轨迹无法回放")
    probe = _probe_video(source)
    projection = _projection(_json(calibration), probe)
    if not projection["enabled"]:
        raise ValueError(projection["notice"])
    box = crop or (0, 0, probe["width"], probe["height"])
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= probe["width"] and 0 <= y0 < y1 <= probe["height"]):
        raise ValueError("裁切框超出原图")
    width = 960
    height = round((y1 - y0) * width / (x1 - x0) / 2) * 2
    scale = width / (x1 - x0)
    footer = 70
    font = _font(None, 22)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.stem + ".partial.mp4")
    first, pts, snapshots = None, [], []
    started = time.perf_counter()
    try:
        with av.open(str(source)) as decoded, av.open(str(temporary), "w") as encoded:
            stream = decoded.streams.video[0]
            target = encoded.add_stream("libx264", rate=stream.average_rate or 30)
            target.width, target.height = 2 * width, height + footer
            target.pix_fmt = "yuv420p"
            target.options = {"crf": "19", "preset": "fast"}
            target.time_base = target.codec_context.time_base = stream.time_base
            for i, frame in enumerate(decoded.decode(stream)):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("视频缺少 PTS")
                timestamp = float(frame.pts * frame.time_base)
                if i >= len(raw.timestamps_s) or abs(raw.timestamps_s[i] - timestamp) > 1e-9:
                    raise ValueError("视频帧与标注 PTS 不一致")
                elapsed = timestamp - raw.timestamps_s[0]
                if elapsed < start_s:
                    continue
                if end_s is not None and elapsed >= end_s:
                    break
                first = frame.pts * frame.time_base if first is None else first
                base = Image.fromarray(frame.to_ndarray(format="rgb24")).crop(box).resize((width, height))
                canvas = Image.new("RGB", (2 * width, height + footer), (15, 22, 32))
                for column, (track, label) in enumerate(((raw, "原始逐帧预测"), (filtered, "时序处理候选"))):
                    panel = base.copy()
                    draw = ImageDraw.Draw(panel)
                    points = _project_joints(track.joints_camera[i], track.valid[i], projection)
                    for side in range(2):
                        xy = [None if p is None else ((p[0] - x0) * scale, (p[1] - y0) * scale)
                              for p in points[side]]
                        for a, b in EDGES:
                            if xy[a] is None or xy[b] is None:
                                continue
                            pa, pb = np.array(xy[a]), np.array(xy[b])
                            spans = [(k / 10, (k + 1) / 10) for k in range(0, 10, 2)] if track.inferred[i, side] else [(0, 1)]
                            for lo, hi in spans:
                                draw.line([tuple(pa + lo * (pb - pa)), tuple(pa + hi * (pb - pa))], fill=COLORS[side], width=2)
                        for point in xy:
                            if point is not None:
                                x, y = point
                                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=COLORS[side])
                    canvas.paste(panel, (column * width, 0))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((column * width + 12, height + 5), label, font=font, fill="white")
                    draw.text((column * width + 12, height + 36),
                              f"{elapsed:.3f}s | 帧 {i} | 原帧率 | 无真值，平滑不等于准确", font=font, fill="white")
                if len(pts) == 0 or (len(snapshots) < 6 and elapsed >= start_s + 10 * len(snapshots)):
                    snap = output.with_name(output.stem + f"-frame-{i:05d}.jpg")
                    canvas.save(snap, quality=90)
                    snapshots.append(snap.name)
                result = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
                result.time_base = stream.time_base
                result.pts = round((frame.pts * frame.time_base - first) / stream.time_base)
                for packet in target.encode(result):
                    encoded.mux(packet)
                pts.append(timestamp)
            if not pts:
                raise ValueError("该时间范围没有视频帧")
            if end_s is None and i + 1 != len(raw.timestamps_s):
                raise ValueError("视频结束但标注未完整覆盖")
            for packet in target.encode():
                encoded.mux(packet)
        # 重新解码产物，验证没有靠复制帧或重采样改变时间间隔。
        with av.open(str(temporary)) as decoded:
            actual = np.array([float(f.pts * f.time_base) for f in decoded.decode(video=0)])
        expected = np.array(pts) - pts[0]
        if len(actual) != len(expected) or not np.allclose(actual, expected, atol=1e-8, rtol=0):
            raise ValueError("对照视频输出帧数/PTS 校验失败")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    report = {
        "frame_count": len(pts), "source_first_pts_s": pts[0], "source_last_pts_s": pts[-1],
        "output_pts_max_error_s": float(np.max(np.abs(actual - expected))),
        "source_fps": probe["fps"], "crop_xyxy": list(box), "audio_included": False,
        "wall_seconds": time.perf_counter() - started,
        "input_sha256": dict(zip(("video", "raw_hands", "filtered_hands", "calibration"),
                                 (file_digest(p) for p in inputs))),
        "snapshots": snapshots, "note": "原始与候选使用相同源帧和固定内参；投影回放不是精度验证。",
    }
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "raw", "filtered", "calibration", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--crop", nargs=4, type=int)
    args = parser.parse_args()
    print(json.dumps(render_comparison(args.source, args.raw, args.filtered, args.calibration,
                                     args.output, args.start_s, args.end_s, args.crop), ensure_ascii=False))


if __name__ == "__main__":
    main()
