"""投影位置的短程光流检查。图像纹理运动不等于真实关节位置。"""

import json
import time
from pathlib import Path

import av
import numpy as np

from ..review import _probe_video
from ..review import _projection as _shared_projection
from .metrics import metric


def projection_for_display(projection):
    """回放图例由页面自己定义；共享投影器的配色不属于测量契约。"""
    if not isinstance(projection, dict):
        return projection
    result = dict(projection)
    if result.get("enabled"):
        result["notice"] = "针孔投影已启用；虚线表示补全结果，颜色请见页面图例。"
    return result


def _projection(calibration, video):
    return projection_for_display(_shared_projection(calibration, video))


def hand_size(points):
    return max(float(np.linalg.norm(points[9] - points[0])), 1e-6)


def load_timestamp_map(source, track):
    """显式关联原视频 PTS 与抽出的回放片段；不改标注时间戳。"""
    if not source.get("timestamp_map_path"):
        return None
    with np.load(source["timestamp_map_path"], allow_pickle=False) as data:
        names = ("source_timestamps_s", "preview_timestamps_s", "source_frame_indices")
        if not set(names) <= set(data.files):
            raise ValueError("时间映射缺少源时间、回放时间或源帧号")
        result = {name: np.asarray(data[name]) for name in names}
    n = len(track.timestamps_s)
    if not n or any(value.shape != (n,) for value in result.values()):
        raise ValueError("时间映射帧数与标注不一致")
    for name in names[:2]:
        values = result[name]
        if values.dtype.kind not in "fi" or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError("时间映射必须为有限且严格递增的时间戳")
    if not np.array_equal(result["source_timestamps_s"], track.timestamps_s):
        raise ValueError("时间映射的源 PTS 与标注不一致")
    indices = result["source_frame_indices"]
    if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices[1:] <= indices[:-1]):
        raise ValueError("时间映射的源帧号必须为递增非负整数")
    offsets = result["source_timestamps_s"] - result["preview_timestamps_s"]
    if np.max(np.abs(offsets - offsets[0])) > 2e-6:
        raise ValueError("回放片段必须保持原视频的帧间时间差")
    return result


def project(xyz, projection):
    values = np.asarray(xyz, dtype=float)
    good = np.isfinite(values).all(axis=1) & (values[:, 2] > 0)
    out = np.full((len(values), 2), np.nan)
    k = projection["intrinsics"]
    out[good] = values[good, :2] / values[good, 2:3] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    return out if good.any() else None


def flow_compare(old, row, a, b, cfg, cv2):
    for previous, hand in zip(old["hands"], row["hands"], strict=True):
        hand["flow_state"] = "unobservable"
        if (
            previous["segment_id"] != hand["segment_id"]
            or not previous["valid"]
            or not hand["valid"]
            or previous["projected"] is None
            or hand["projected"] is None
        ):
            continue
        start = np.asarray(previous["projected"], dtype=np.float32)
        current = np.asarray(hand["projected"], dtype=np.float32)
        scale = hand_size(start)
        hand["flow_compute_reason"] = "projection_or_texture_unavailable"
        if (
            not np.isfinite(scale)
            or not np.isfinite(hand_size(current))
            or min(scale, hand_size(current)) < cfg["min_projection_span_px"]
        ):
            hand["flow_compute_reason"] = "projection_span_below_method_minimum"
            continue

        def inside(xy):
            return (
                np.isfinite(xy).all(axis=1)
                & (xy[:, 0] >= 0)
                & (xy[:, 0] < a.shape[1])
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < a.shape[0])
            )

        joints = np.flatnonzero(inside(start) & inside(current))
        if not len(joints):
            continue
        points = start[joints].reshape(-1, 1, 2)
        nxt, ok, eigen = cv2.calcOpticalFlowPyrLK(
            a,
            b,
            points,
            None,
            flags=cv2.OPTFLOW_LK_GET_MIN_EIGENVALS,
            minEigThreshold=cfg["flow_min_eigenvalue"],
        )
        if nxt is None:
            continue
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None)
        if back is None:
            continue
        start, end = points.reshape(-1, 2), nxt.reshape(-1, 2)
        good = (ok.ravel() == 1) & (back_ok.ravel() == 1)
        good &= eigen.ravel() >= cfg["flow_min_eigenvalue"]
        good &= np.linalg.norm(start - back.reshape(-1, 2), axis=1) <= cfg["flow_fb_px"]
        good &= np.isfinite(end).all(axis=1)
        good &= (end[:, 0] >= 0) & (end[:, 0] < b.shape[1]) & (end[:, 1] >= 0) & (end[:, 1] < b.shape[0])
        hand["flow_reliable_joints"] = joints[good].tolist()
        if not good.any():
            continue
        movement = current[joints] - start
        observed = end - start
        residuals = np.linalg.norm(movement - observed, axis=1) / scale
        hand["flow_state"] = "checked"
        hand["flow_residuals_normalized"] = [None] * 21
        for joint, value in zip(joints[good], residuals[good], strict=True):
            hand["flow_residuals_normalized"][int(joint)] = float(value)
        metric(hand, "flow_residual", residuals[good], joints[good])
        metric(hand, "flow_observed_motion", np.linalg.norm(observed[good], axis=1) / scale, joints[good])
        metric(hand, "flow_projected_motion", np.linalg.norm(movement[good], axis=1) / scale, joints[good])
        hand["flow_compute_reason"] = None


def stream_inspect_video(source, track, rows, cfg, result, timestamp_map=None):
    """逐帧读写，只持有相邻灰度图；完整时间轴确认后才发布这些观测。"""
    started = time.monotonic()
    result.update(
        aligned_frames=0,
        image_frames=0,
        flow_pairs=0,
        errors=[],
        detected_break_frames=[],
        projection={"enabled": False},
        timeline_status="incomplete",
        cut_method={
            "name": "gray_histogram_l1_and_mean_difference",
            "version": "1",
            "histogram_bins": 32,
            "histogram_l1_min": 1.0,
            "pixel_difference_min": 30.0,
        },
    )
    iterator = iter(rows)
    cv2 = None
    try:
        metadata = _probe_video(source["video_path"])
        result["video"] = metadata
        calibration = (
            json.loads(Path(source["calibration_path"]).read_text())
            if source.get("calibration_path")
            else None
        )
        projection = _projection(calibration, metadata)
        result["projection"] = projection
        try:
            import cv2
        except Exception as exc:
            result["errors"].append(f"optical_flow_unavailable: {type(exc).__name__}: {exc}")
        previous = None
        offset = source.get("clip", {}).get("frame_start", 0) if timestamp_map is None else 0
        if timestamp_map is not None:
            result["timestamp_mapping"] = {
                "source_to_media_offset_s": float(
                    timestamp_map["source_timestamps_s"][0] - timestamp_map["preview_timestamps_s"][0]
                ),
                "kind": "explicit_source_preview_pts",
            }
        n = len(track.timestamps_s)
        with av.open(source["video_path"]) as container:
            stream = container.streams.video[0]
            for source_index, frame in enumerate(container.decode(stream)):
                if source_index < offset:
                    continue
                i = source_index - offset
                if i >= n:
                    if source.get("clip"):
                        if (
                            frame.pts is None
                            or frame.time_base is None
                            or abs(float(frame.pts * frame.time_base) - source["clip"]["end_s"]) > 1e-6
                        ):
                            raise ValueError("虚拟片段终点与下一源帧 PTS 不一致")
                        break
                    raise ValueError("视频帧数多于标注；部分轨迹必须声明 clip")
                row = next(iterator)
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("视频缺少真实 PTS")
                t = float(frame.pts * frame.time_base)
                expected = (
                    row["timestamp_s"] if timestamp_map is None else timestamp_map["preview_timestamps_s"][i]
                )
                if abs(t - expected) > 1e-6:
                    raise ValueError(f"时间轴不匹配：源帧 {source_index}")
                if frame.width != metadata["width"] or frame.height != metadata["height"]:
                    raise ValueError("视频分辨率中途变化")
                duration = (
                    float(frame.duration * frame.time_base) if frame.duration and frame.duration > 0 else None
                )
                row["source_duration_s"] = duration
                row["source_end_s"] = row["timestamp_s"] + duration if duration is not None else None
                # 不能把下一帧的 PTS 当作当前帧已观察到的持续时间。
                if duration is not None:
                    row["end_s"] = row["source_end_s"]
                result["aligned_frames"] += 1
                if not projection["enabled"]:
                    row["image_status"] = "projection_unavailable"
                    yield row
                    continue
                for h, hand in enumerate(row["hands"]):
                    uv = project(track.joints_camera[i, h], projection) if hand["valid"] else None
                    hand["projected"] = (
                        [[float(v) if np.isfinite(v) else None for v in xy] for xy in uv]
                        if uv is not None
                        else None
                    )
                    hand["projectable"] = (
                        np.isfinite(uv).all(axis=1).tolist() if uv is not None else [False] * 21
                    )
                    hand["projection_state"] = "annotation_missing" if not hand["valid"] else "nonprojectable"
                    if uv is not None:
                        inside = (
                            (uv[:, 0] >= 0)
                            & (uv[:, 0] < frame.width)
                            & (uv[:, 1] >= 0)
                            & (uv[:, 1] < frame.height)
                        )
                        hand["projection_state"] = "in_frame" if inside.any() else "outside_image"
                if cfg["max_image_frames"] is not None and result["image_frames"] >= cfg["max_image_frames"]:
                    row["image_status"] = "limit_not_checked"
                    previous = None
                elif cv2 is None:
                    row["image_status"] = "flow_unavailable"
                else:
                    gray = cv2.cvtColor(frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)
                    try:
                        row["image_status"] = "checked"
                        result["image_frames"] += 1
                        if previous is not None:
                            old, old_gray = previous
                            hist_a = np.histogram(old_gray, bins=32, range=(0, 256))[0] / old_gray.size
                            hist_b = np.histogram(gray, bins=32, range=(0, 256))[0] / gray.size
                            cut = (
                                np.abs(hist_a - hist_b).sum() > 1
                                and np.abs(gray.astype(float) - old_gray).mean() > 30
                            )
                            if cut:
                                result["detected_break_frames"].append(i)
                            elif row["timestamp_s"] - old["timestamp_s"] <= cfg["max_gap_s"]:
                                flow_compare(old, row, old_gray, gray, cfg, cv2)
                                result["flow_pairs"] += 1
                        previous = row, gray
                    except Exception as exc:
                        row["image_status"] = "check_failed"
                        row["image_error"] = f"{type(exc).__name__}: {exc}"
                        previous = None
                yield row
        if result["aligned_frames"] != n:
            raise ValueError("视频帧数少于标注")
        result["timeline_status"] = "aligned"
    except Exception as exc:
        result["errors"].append(f"video_check_failed: {type(exc).__name__}: {exc}")
        result["timeline_status"] = "failed"
    finally:
        result["elapsed_s"] = time.monotonic() - started


def inspect_video(source, track, rows, cfg, timestamp_map=None):
    """小窗口调用的兼容函数；生产写盘消费 stream_inspect_video。"""
    result = {}
    for _ in stream_inspect_video(source, track, rows, cfg, result, timestamp_map):
        pass
    return result
