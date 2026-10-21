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
    timestamp_map: Path | None = None,
) -> dict:
    """双栏相同画面、不同骨架；时间参数相对视频首帧，不改变输入文件。"""
    inputs = [p.resolve(strict=True) for p in (source, raw_path, filtered_path, calibration)]
    if timestamp_map is not None:
        inputs.append(timestamp_map.resolve(strict=True))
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
    mapping, mapping_report = None, None
    if timestamp_map is not None:
        with np.load(timestamp_map, allow_pickle=False) as data:
            if not {"source_timestamps_s", "preview_timestamps_s"} <= set(data.files):
                raise ValueError("时间映射必须包含 source_timestamps_s 和 preview_timestamps_s")
            source_times = np.asarray(data["source_timestamps_s"])
            preview_times = np.asarray(data["preview_timestamps_s"])
        if any(value.shape != raw.timestamps_s.shape or value.dtype.kind not in "fi"
               or not np.isfinite(value).all() or np.any(np.diff(value) <= 0)
               for value in (source_times, preview_times)):
            raise ValueError("时间映射必须是与标注等长、有限且严格递增的一维时间轴")
        if not np.array_equal(source_times, raw.timestamps_s):
            raise ValueError("时间映射的原视频 PTS 与标注必须逐位一致")
        relative_error = float(np.max(np.abs(
            (source_times - source_times[0]) - (preview_times - preview_times[0])
        )))
        if relative_error > 2e-6:
            raise ValueError("时间映射改变了原视频相对间隔，最大误差不能超过 2 微秒")
        mapping = preview_times
        mapping_report = {
            "sha256": file_digest(inputs[-1]), "frame_count": len(source_times),
            "source_first_pts_s": float(source_times[0]), "preview_first_pts_s": float(preview_times[0]),
            "source_minus_preview_first_pts_s": float(source_times[0] - preview_times[0]),
            "relative_pts_max_error_s": relative_error, "relative_pts_tolerance_s": 2e-6,
            "decoded_preview_pts_max_error_s": 0.0,
        }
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
    first, pts, source_pts, snapshots = None, [], [], []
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
                if i >= len(raw.timestamps_s):
                    raise ValueError("视频帧数超过标注时间轴")
                expected_timestamp = raw.timestamps_s[i] if mapping is None else mapping[i]
                if abs(expected_timestamp - timestamp) > 1e-9:
                    raise ValueError("视频帧与标注 PTS 不一致")
                source_timestamp = float(raw.timestamps_s[i]) if mapping is not None else timestamp
                if mapping_report is not None:
                    mapping_report["decoded_preview_pts_max_error_s"] = max(
                        mapping_report["decoded_preview_pts_max_error_s"], abs(expected_timestamp - timestamp),
                    )
                elapsed = source_timestamp - raw.timestamps_s[0]
                if elapsed < start_s:
                    continue
                if end_s is not None and elapsed >= end_s:
                    if mapping is None:
                        break
                    # 映射即使只渲染中间几帧，也要核对完整预览，防止末尾掉帧被隐藏。
                    continue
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
                    text = f"{elapsed:.3f}s | 帧 {i} | 原帧率 | 无真值，平滑不等于准确"
                    if mapping is not None:
                        text = f"{elapsed:.3f}s | 源PTS {source_timestamp:.6f}s | 帧 {i} | 无真值"
                    draw.text((column * width + 12, height + 36), text, font=font, fill="white")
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
                source_pts.append(source_timestamp)
            if not pts:
                raise ValueError("该时间范围没有视频帧")
            if (end_s is None or mapping is not None) and i + 1 != len(raw.timestamps_s):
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
        "frame_count": len(pts), "source_first_pts_s": source_pts[0], "source_last_pts_s": source_pts[-1],
        "output_pts_max_error_s": float(np.max(np.abs(actual - expected))),
        "source_fps": probe["fps"], "crop_xyxy": list(box), "audio_included": False,
        "wall_seconds": time.perf_counter() - started,
        "input_sha256": dict(zip(("video", "raw_hands", "filtered_hands", "calibration", "timestamp_map"),
                                 (file_digest(p) for p in inputs))),
        "snapshots": snapshots, "note": "原始与候选使用相同源帧和固定内参；投影回放不是精度验证。",
    }
    if mapping_report is not None:
        report.update(timestamp_mapping=mapping_report, preview_first_pts_s=pts[0], preview_last_pts_s=pts[-1])
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "raw", "filtered", "calibration", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--crop", nargs=4, type=int)
    parser.add_argument("--timestamp-map", type=Path, help="显式原视频/归零预览 PTS 映射，不改变标注时间")
    args = parser.parse_args()
    print(json.dumps(render_comparison(args.source, args.raw, args.filtered, args.calibration,
                                     args.output, args.start_s, args.end_s, args.crop,
                                     timestamp_map=args.timestamp_map), ensure_ascii=False))


if __name__ == "__main__":
    main()
