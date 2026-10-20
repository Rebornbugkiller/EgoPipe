"""独立进程执行全片解码与采样分析；所有输出只写入专用尝试目录。"""
from __future__ import annotations

import io
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import av
import numpy as np
from PIL import Image

from ..store import write_json
from . import ANALYZER_VERSION, SCHEMA_VERSION
from .vision import HandDetector, gray, hand_regions, motion, quality, ratio, resize


class CountingReader(io.BufferedReader):
    def __init__(self, path):
        super().__init__(io.FileIO(path, "rb"))
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def numeric(value, default=None):
    try:
        if isinstance(value, str) and "/" in value:
            a, b = value.split("/")
            n = float(a) / float(b)
        else:
            n = float(value)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError, ZeroDivisionError):
        return default


def display_info(stream):
    rotation = numeric(stream.get("tags", {}).get("rotate"), 0.)
    issues = []
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            rotation = numeric(side["rotation"])
        if "displaymatrix" in side:
            # Non-orthogonal/mirrored matrices need an explicitly supported transform.
            try:
                rows = [[int(x) for x in line.split(":", 1)[1].split()]
                        for line in side["displaymatrix"].strip().splitlines()]
                mat = np.asarray(rows, dtype=float)
                angle = math.radians(rotation or 0)
                expected = np.asarray([[math.cos(angle), -math.sin(angle)],
                                       [math.sin(angle), math.cos(angle)]])
                if (mat.shape != (3, 3) or not np.allclose(mat[:2, :2] / 65536, expected, atol=.002)
                        or np.any(mat[:2, 2] != 0) or np.any(mat[2, :2] != 0) or mat[2, 2] != 1073741824):
                    issues.append("unsupported_display_matrix")
            except (ValueError, IndexError):
                issues.append("unsupported_display_matrix")
    if rotation is None or abs(rotation / 90 - round(rotation / 90)) > 1e-5:
        issues.append("unsupported_rotation")
        rotation = 0.
    sar_raw = stream.get("sample_aspect_ratio", "1:1")
    sar = numeric(sar_raw.replace(":", "/") if isinstance(sar_raw, str) else sar_raw)
    if sar_raw in (None, "N/A", "0:1"):
        sar = 1.
    if sar is None or not .1 <= sar <= 10:
        issues.append("unsupported_sample_aspect_ratio")
        sar = 1.
    if stream.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
        issues.append("hdr_requires_color_validation")
    return {"rotation_ccw_deg": rotation, "sample_aspect_ratio": sar,
            "coordinate_space": "display_pixels", "transform_order": ["square_pixels", "rotate_ccw"],
            "color_transfer": stream.get("color_transfer", "unspecified_assumed_sdr")}, issues


def display_pixels(rgb, info, max_pixels):
    h, w = rgb.shape[:2]
    width = max(1, round(w * info["sample_aspect_ratio"]))
    if width * h > max_pixels:
        raise RuntimeError("pixel_budget_exceeded")
    if width != w:
        rgb = np.asarray(Image.fromarray(rgb).resize((width, h)))
    return np.ascontiguousarray(np.rot90(rgb, int(round(info["rotation_ccw_deg"] / 90)) % 4))


def aggregate(report):
    frames = [f for f in report["samples"] if f["uniform"]]
    pairs = report["motion_pairs"]
    metrics = report["metrics"]
    denominators = report["denominators"]
    for key in ("black", "overexposed", "blur", "low_information"):
        metrics[key + "_ratio"] = ratio(sum(f["quality"][key] for f in frames), len(frames))
        denominators[key + "_ratio"] = {"kind": "uniform_frames", "count": len(frames)}
    for name, key in (("blockiness_mean", "blockiness"), ("border_ratio_mean", "border_ratio")):
        metrics[name] = ratio(sum(f["quality"][key] for f in frames), len(frames))
        denominators[name] = {"kind": "uniform_frames", "count": len(frames)}
    for key in ("freeze", "static", "scene_change", "tracking_failure", "shake", "operation_active"):
        valid = [p[key] for p in pairs if p[key] is not None]
        metrics[key + "_ratio"] = ratio(sum(valid), len(valid))
        denominators[key + "_ratio"] = {"kind": "measurable_contiguous_pairs", "count": len(valid)}
    if report["hand_status"] == "complete":
        hands = [h for f in frames for h in f["hands"]]
        for name, count in {
            "hand_visible_ratio": sum(bool(f["hands"]) for f in frames),
            "hand_usable_ratio": sum(any(h["usable"] for h in f["hands"]) for f in frames),
            "single_hand_ratio": sum(len(f["hands"]) == 1 for f in frames),
            "two_hands_ratio": sum(len(f["hands"]) == 2 for f in frames),
        }.items():
            metrics[name] = ratio(count, len(frames))
            denominators[name] = {"kind": "uniform_frames", "count": len(frames)}
        for key in ("small", "edge", "blur", "dark", "overexposed"):
            metrics["hand_" + key + "_ratio"] = ratio(sum(h[key] for h in hands), len(hands))
            denominators["hand_" + key + "_ratio"] = {"kind": "detected_hand_instances", "count": len(hands)}
    report["coverage"].update(sampled_frames=len(report["samples"]), uniform_frames=len(frames),
                              motion_pairs=len(pairs),
                              observed_motion_intervals=[[p["start_s"], p["end_s"]] for p in pairs],
                              quality="sampled", motion="short_windows_only",
                              unobserved_between_samples="unknown_no_continuity_interpolation")
    # Distribution is sample counts, never an assertion of continuous valid seconds.
    start = report["metadata"].get("start_s", 0)
    duration = report["metadata"].get("duration_s", 0)
    report["distribution"] = []
    for i in range(3):
        selected = [f for f in frames if min(2, int(3 * (f["timestamp_s"] - start) / max(duration, 1e-9))) == i]
        report["distribution"].append({"part": ["beginning", "middle", "end"][i],
            "uniform_frames": len(selected),
            "hand_usable_ratio": ratio(sum(any(h["usable"] for h in f["hands"]) for f in selected), len(selected))
            if report["hand_status"] == "complete" else None})


def analyze(path, output, cfg):
    output = Path(output)
    report = {"schema_version": SCHEMA_VERSION, "analyzer_version": ANALYZER_VERSION,
              "status": "complete", "media_invalid": False, "issues": [], "risks": [],
              "metadata": {}, "metrics": {}, "denominators": {}, "samples": [], "motion_pairs": [],
              "evidence": [], "hand_status": "unavailable", "coverage": {"decode": "incomplete"},
              "cost": {"decode_bytes_read": None, "probe_bytes_read": None,
                       "bytes_scope": "PyAV read bytes; ffprobe/physical disk IO not measured"}}
    detector = None
    started, cpu = time.monotonic(), time.process_time()
    children_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        if Path(path).stat().st_size == 0:
            report.update(media_invalid=True, issues=["empty_file"])
            return report
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                               capture_output=True, timeout=min(60., cfg["timeout_s"]))
        if probe.returncode:
            message = probe.stderr.decode(errors="replace").lower()
            if any(s in message for s in ("invalid data", "moov atom not found", "error reading header")):
                report.update(media_invalid=True, issues=["unreadable_container"])
            else:
                report.update(status="error", issues=["probe_failed"])
            return report
        if len(probe.stdout) > 2 * 1024 * 1024:
            raise RuntimeError("metadata_budget_exceeded")
        info = json.loads(probe.stdout)
        streams = [s for s in info["streams"] if s["codec_type"] == "video"
                   and not s.get("disposition", {}).get("attached_pic")]
        if not streams:
            report.update(media_invalid=True, issues=["no_video_stream"])
            return report
        stream_info = streams[0]
        if len(streams) > 1:
            report["issues"].append("multiple_video_streams")
        display, issues = display_info(stream_info)
        report["issues"].extend(issues)
        declared = numeric(stream_info.get("duration"))
        fps = numeric(stream_info.get("avg_frame_rate"), 0.)
        if fps <= 0:
            report["issues"].append("invalid_declared_fps")
        if stream_info.get("field_order", "progressive") not in {"progressive", "unknown"}:
            report["issues"].append("interlaced_requires_validation")
        report["metadata"] = {"codec": stream_info.get("codec_name"), "pixel_format": stream_info.get("pix_fmt"),
            "coded_width": stream_info["width"], "coded_height": stream_info["height"],
            "declared_duration_s": declared, "fps": fps, "display": display,
            "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
            "selected_stream_index": stream_info["index"]}
        try:
            import cv2

            cv2.setNumThreads(1)
            report["opencv_version"] = cv2.__version__
        except (ImportError, OSError):
            cv2 = None
            report["risks"].append("optical_flow_unavailable")
        if cfg["model_path"]:
            try:
                detector = HandDetector(cfg)
                report["hand_status"] = "complete"
                report["model"] = {"name": "mediapipe_hand_landmarker", "sha256": cfg["model_sha256"],
                                   "mode": "IMAGE", "device": "CPU", "version": detector.mp.__version__}
            except Exception as exc:
                report["hand_status"] = "error"
                report["issues"].append("hand_detector_failed:" + type(exc).__name__)
        first = previous_time = None
        count, last_duration, last_uniform, last_burst = 0, 0., -1, None
        gaps = []
        previous = None
        source_size = (stream_info["width"], stream_info["height"])
        with CountingReader(path) as reader:
            try:
                with av.open(reader, options={"err_detect": "explode"}) as container:
                    stream = container.streams[stream_info["index"]]
                    stream.codec_context.thread_count = 1
                    for frame in container.decode(stream):
                        count += 1
                        if frame.pts is None or frame.time_base is None:
                            report["issues"].append("missing_frame_timestamp")
                            continue
                        stamp = float(frame.pts * frame.time_base)
                        if not math.isfinite(stamp):
                            report["issues"].append("invalid_frame_timestamp")
                            continue
                        if first is None:
                            first = stamp
                        if previous_time is not None:
                            gap = stamp - previous_time
                            if gap <= 0:
                                report["issues"].append("nonmonotonic_timestamps")
                                continue
                            if gap > max(2., 10 / max(fps, 1)):
                                report["risks"].append("timestamp_gap")
                                report["issues"].append("timestamp_gap_requires_review")
                            if len(gaps) < 10000:
                                gaps.append(gap)
                        previous_time = stamp
                        last_duration = float((getattr(frame, "duration", 0) or 0) * frame.time_base)
                        if (frame.width, frame.height) != source_size:
                            report["issues"].append("resolution_changed")
                        if frame.width * frame.height > cfg["max_pixels"]:
                            raise RuntimeError("pixel_budget_exceeded")
                        offset = max(0., stamp - first)
                        slot = math.floor((offset + 1e-8) / cfg["sample_interval_s"])
                        uniform = slot > last_uniform
                        burst_id = math.floor(offset / cfg["burst_interval_s"])
                        within = offset - burst_id * cfg["burst_interval_s"]
                        burst_slot = (burst_id, math.floor((within + 1e-8) * cfg["burst_fps"]))
                        burst = within < cfg["burst_seconds"] and burst_slot != last_burst
                        if not (uniform or burst):
                            continue
                        if uniform:
                            last_uniform = slot
                        if burst:
                            last_burst = burst_slot
                        if len(report["samples"]) >= cfg["max_samples"]:
                            report["coverage"]["sample_limit_reached"] = True
                            continue  # Decode continues to EOF, but no pass on truncated sampling.
                        rgb = display_pixels(frame.to_ndarray(format="rgb24"), display, cfg["max_pixels"])
                        report["metadata"].update(width=rgb.shape[1], height=rgb.shape[0])
                        sample = {"frame_index": count - 1, "timestamp_s": stamp, "offset_s": offset,
                                  "pts": frame.pts, "time_base": str(frame.time_base), "uniform": uniform,
                                  "burst_id": burst_id if burst else None, "quality": quality(rgb, cfg), "hands": []}
                        if detector is not None and report["hand_status"] == "complete":
                            try:
                                sample["hands"] = hand_regions(rgb, detector.detect(resize(rgb, cfg["max_side"])), cfg)
                            except Exception as exc:
                                report["hand_status"] = "error"
                                report["issues"].append("hand_detector_failed:" + type(exc).__name__)
                        image = resize(gray(rgb), cfg["max_side"])
                        if previous is not None and burst and previous[1]["burst_id"] == burst_id:
                            old, old_sample = previous
                            delta = stamp - old_sample["timestamp_s"]
                            if 0 < delta <= cfg["motion_gap_s"] and old.shape == image.shape:
                                pair = motion(old, image, old_sample["hands"], sample["hands"],
                                              [rgb.shape[1], rgb.shape[0]], delta, cfg, cv2)
                                pair.update(start_s=old_sample["timestamp_s"], end_s=stamp)
                                report["motion_pairs"].append(pair)
                        previous = (image, sample)
                        index = len(report["samples"])
                        # Deterministic reservoir: evidence covers late content too; metrics retain every sample.
                        target = index if index < cfg["max_evidence"] else ((index * 2654435761) % (index + 1))
                        if target < cfg["max_evidence"]:
                            filename = f"evidence-{target:03d}.jpg"
                            Image.fromarray(resize(rgb, 960)).save(output / filename, quality=85)
                            record = {"path": filename, "sample_index": index, "timestamp_s": stamp,
                                      "offset_s": offset, "frame_index": count - 1}
                            if target == len(report["evidence"]):
                                report["evidence"].append(record)
                            else:
                                report["evidence"][target] = record
                        report["samples"].append(sample)
                    report["coverage"]["decode"] = "full"
            finally:
                report["cost"]["decode_bytes_read"] = reader.bytes_read
        if first is None or previous_time is None:
            report.update(media_invalid=True, issues=report["issues"] + ["no_decoded_frames"])
            return report
        if last_duration <= 0:
            last_duration = median(gaps) if gaps else (1 / fps if fps > 0 else 0.)
        if last_duration <= 0:
            report["issues"].append("unknown_last_frame_duration")
        duration = previous_time + last_duration - first
        report["metadata"].update(frame_count=count, start_s=first, end_s=previous_time + last_duration,
                                  duration_s=duration, last_frame_duration_s=last_duration)
        expected_count = numeric(stream_info.get("nb_frames"))
        if expected_count is not None and expected_count != count:
            report["issues"].append("declared_frame_count_mismatch")
        if declared is not None and abs(duration - declared) > max(.1, 2 / max(fps, 1)):
            report["issues"].append("declared_duration_mismatch")
        report["metrics"].update({k: report["metadata"].get(k) for k in ("duration_s", "fps", "width", "height")})
        aggregate(report)
        return report
    except av.error.InvalidDataError:
        report.update(media_invalid=True, issues=report["issues"] + ["decode_corrupt"])
        return report
    except Exception as exc:
        report.update(status="error", issues=report["issues"] + ["analysis_failed:" + type(exc).__name__])
        return report
    finally:
        if detector is not None:
            try:
                detector.close()
            except Exception:
                report["status"] = "error"
                report["issues"].append("hand_detector_close_failed")
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["issues"] = sorted(set(report["issues"]))
        report["risks"] = sorted(set(report["risks"]))
        report["cost"].update(wall_seconds=time.monotonic() - started,
            cpu_seconds=time.process_time() - cpu + usage.ru_utime + usage.ru_stime
            - children_cpu.ru_utime - children_cpu.ru_stime,
            cpu_scope="analysis_worker_and_ffprobe_child", gpu_seconds=None,
            gpu_scope="not_measured; CPU_delegate_requested", device="CPU")


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    destination = Path(sys.argv[2])
    result = analyze(request["video_path"], destination, request["analysis"])
    write_json(destination / "analysis.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
