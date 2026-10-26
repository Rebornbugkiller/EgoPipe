"""独立进程执行全量媒体扫描和原始数值记录。"""

from __future__ import annotations

import io
import json
import math
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np
from PIL import Image

from ..store import write_json
from . import ANALYZER_VERSION, SCHEMA_VERSION
from .observations import METRICS, ObservationStreams
from .vision import gray, quality, resize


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
    rotation = numeric(stream.get("tags", {}).get("rotate"), 0.0)
    issues = []
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            rotation = numeric(side["rotation"])
        if "displaymatrix" in side:
            # Non-orthogonal/mirrored matrices need an explicitly supported transform.
            try:
                rows = [
                    [int(x) for x in line.split(":", 1)[1].split()]
                    for line in side["displaymatrix"].strip().splitlines()
                ]
                mat = np.asarray(rows, dtype=float)
                angle = math.radians(rotation or 0)
                expected = np.asarray(
                    [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
                )
                if (
                    mat.shape != (3, 3)
                    or not np.allclose(mat[:2, :2] / 65536, expected, atol=0.002)
                    or np.any(mat[:2, 2] != 0)
                    or np.any(mat[2, :2] != 0)
                    or mat[2, 2] != 1073741824
                ):
                    issues.append("unsupported_display_matrix")
            except (ValueError, IndexError):
                issues.append("unsupported_display_matrix")
    if rotation is None or abs(rotation / 90 - round(rotation / 90)) > 1e-5:
        issues.append("unsupported_rotation")
        rotation = 0.0
    sar_raw = stream.get("sample_aspect_ratio", "1:1")
    sar = numeric(sar_raw.replace(":", "/") if isinstance(sar_raw, str) else sar_raw)
    if sar_raw in (None, "N/A", "0:1"):
        sar = 1.0
    if sar is None or not 0.1 <= sar <= 10:
        issues.append("unsupported_sample_aspect_ratio")
        sar = 1.0
    if stream.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
        issues.append("hdr_requires_color_validation")
    return {
        "rotation_ccw_deg": rotation,
        "sample_aspect_ratio": sar,
        "coordinate_space": "display_pixels",
        "transform_order": ["square_pixels", "rotate_ccw"],
        "color_transfer": stream.get("color_transfer", "unspecified_assumed_sdr"),
    }, issues


def display_pixels(rgb, info, max_pixels):
    h, w = rgb.shape[:2]
    width = max(1, round(w * info["sample_aspect_ratio"]))
    if width * h > max_pixels:
        raise RuntimeError("pixel_budget_exceeded")
    if width != w:
        rgb = np.asarray(Image.fromarray(rgb).resize((width, h)))
    return np.ascontiguousarray(np.rot90(rgb, int(round(info["rotation_ccw_deg"] / 90)) % 4))


def _controller_matches(controller):
    from .service import process_identity

    pid = controller.get("pid")
    if type(pid) is not int or pid <= 1 or os.getppid() != pid:
        return False
    current = process_identity(pid)
    return (
        current is not None
        and current["state"] not in {"Z", "X", "x"}
        and current["mode"] == controller.get("mode")
        and (
            current["mode"] != "linux_start_ticks"
            or bool(controller.get("start_ticks"))
            and current["start_ticks"] == controller["start_ticks"]
        )
    )


def _terminate_owned_group():
    """只允许独立分析会话终止自己的组；校验失败绝不碰其他进程。"""
    pid = os.getpid()
    if os.getpgid(0) == pid and os.getsid(0) == pid:
        os.killpg(pid, signal.SIGKILL)
    os._exit(71)


@contextmanager
def controller_guard(controller, destination):
    """父控制器消失即停止本组；独立 worker 锁挡住重启后的短暂重叠。"""
    if controller is None:
        yield
        return
    if not hasattr(os, "getpgid") or not hasattr(os, "getsid"):
        raise RuntimeError("绑定控制器的分析只支持 POSIX 独立会话")
    pid = os.getpid()
    if os.getpgid(0) != pid or os.getsid(0) != pid:
        raise RuntimeError("绑定控制器的分析必须拥有独立进程组和会话")
    import fcntl

    from .service import process_identity

    # Do not perform source/model work, or trust a newly observed parent, before this check.
    if not isinstance(controller, dict) or not _controller_matches(controller):
        _terminate_owned_group()
    stopped = threading.Event()

    def watch():
        while not stopped.wait(0.1):
            if not _controller_matches(controller):
                # No filesystem writes here: a blocked EFS write must not delay termination.
                _terminate_owned_group()

    watcher = threading.Thread(target=watch, name="analysis-controller-watch", daemon=True)
    watcher.start()
    execution = {
        "schema_version": "ego.precheck.worker-execution.v1",
        "controller": controller,
        "worker": process_identity(pid),
        "worker_pid": pid,
        "pgid": pid,
        "sid": pid,
        "guard": "controller_identity_watch_and_worker_owned_lock",
        "status": "waiting_for_source_lock",
        "started_at": time.time(),
        "unsettled_cost": "unknown_if_controller_exits",
    }
    path = Path(destination) / "worker-execution.json"
    lock = None
    try:
        write_json(path, execution)
        lock = (Path(destination).parent / ".analyzer.lock").open("a+")
        while True:
            if not _controller_matches(controller):
                _terminate_owned_group()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                stopped.wait(0.05)
        execution.update(status="active", source_lock_acquired_at=time.time())
        write_json(path, execution)
        yield
        execution.update(status="complete", finished_at=time.time())
        write_json(path, execution)
    finally:
        # Keep the watcher alive until all analysis/output writes have finished.
        if lock is not None:
            lock.close()
        stopped.set()
        watcher.join(timeout=0.5)


def analyze(
    path,
    output,
    cfg,
    *,
    schema_version=SCHEMA_VERSION,
    interval_policy=None,
    admission_policy="technical_only",
):
    if schema_version != SCHEMA_VERSION or admission_policy != "technical_only":
        raise ValueError("旧内容预检执行路径已退役")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    interval_policy = interval_policy or {"timestamp_gap_s": 2.0}
    started, cpu = time.monotonic(), time.process_time()
    children_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {
        "schema_version": SCHEMA_VERSION,
        "admission_policy": "technical_only",
        "analyzer_version": ANALYZER_VERSION,
        "measurement_schema": "ego.raw_metrics.v1",
        "status": "complete",
        "media_invalid": False,
        "issues": [],
        "metadata": {},
        "metrics": {},
        "samples": [],
        "evidence": [],
        "coverage": {"decode": "incomplete"},
        "continuous_intervals": [],
        "observations_path": "observations.jsonl",
        "frame_timeline_path": "frame-timeline.jsonl",
        "metrics_path": "metrics.parquet",
        "metric_computation_status": "not_started",
        "metric_errors": [],
        "metric_definitions": METRICS,
        "measurement_recipe": {**cfg, "method_revision": "raw-pixels-v1"},
        "cost": {},
    }
    streams = ObservationStreams(output)
    first = previous_time = previous_index = previous_gray = None
    last_duration = 0.0
    count = sampled = measured = 0
    last_slot = -1
    reader = None
    try:
        if Path(path).stat().st_size == 0:
            report.update(media_invalid=True, issues=["empty_file"])
            return report
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True,
            timeout=min(60.0, cfg["timeout_s"]),
        )
        if probe.returncode:
            report.update(media_invalid=True, issues=["invalid_media_header"])
            return report
        info = json.loads(probe.stdout)
        videos = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        if len(videos) != 1:
            report.update(media_invalid=True, issues=["video_stream_count_unsupported"])
            return report
        stream_info = videos[0]
        display, display_issues = display_info(stream_info)
        report["issues"].extend(display_issues)
        fps = numeric(stream_info.get("avg_frame_rate"))
        report["metadata"].update(
            coded_width=stream_info["width"],
            coded_height=stream_info["height"],
            fps=fps,
            display=display,
            selected_stream_index=stream_info["index"],
            width=stream_info["width"],
            height=stream_info["height"],
        )
        with CountingReader(path) as reader:
            with av.open(reader, options={"err_detect": "explode"}) as container:
                stream = container.streams[stream_info["index"]]
                stream.codec_context.thread_count = 1
                for frame in container.decode(stream):
                    if time.monotonic() - started > cfg["timeout_s"]:
                        raise TimeoutError("analysis_timeout")
                    index = count
                    count += 1
                    valid = frame.pts is not None and frame.time_base is not None
                    stamp = float(frame.pts * frame.time_base) if valid else None
                    valid = valid and math.isfinite(stamp)
                    state = "valid" if valid else "missing_timestamp"
                    if valid and previous_time is not None and stamp <= previous_time:
                        state = "nonmonotonic_timestamp"
                    if state != "valid":
                        report["issues"].append(state)
                        previous_gray = None
                        streams.frame(
                            {
                                "frame_index": index,
                                "timestamp_s": stamp,
                                "pts": frame.pts,
                                "time_base": str(frame.time_base) if frame.time_base else None,
                                "duration_s": None,
                                "status": state,
                            },
                            {
                                "sampled": False,
                                "measurement_state": "unavailable",
                                "measurement_reason": state,
                                "pair_state": "unavailable",
                                "pair_reason": state,
                            },
                        )
                        continue
                    if first is None:
                        first = stamp
                    dt = None if previous_time is None else stamp - previous_time
                    if dt is not None and dt > interval_policy["timestamp_gap_s"]:
                        report["issues"].append("timestamp_gap_requires_review")
                        report["continuous_intervals"].append(
                            {
                                "start_s": previous_time,
                                "end_s": stamp,
                                "reason": "timestamp_gap",
                                "scope": "all",
                                "status": "unknown",
                                "frame_start": previous_index,
                                "frame_end": index,
                                "evidence_basis": "decoded_frame_timestamps",
                            }
                        )
                        previous_gray = None
                    duration = float((getattr(frame, "duration", 0) or 0) * frame.time_base)
                    last_duration = duration
                    if frame.width != stream_info["width"] or frame.height != stream_info["height"]:
                        report["issues"].append("resolution_changed")
                    slot = math.floor((stamp - first + 1e-8) / cfg["sample_interval_s"])
                    is_sample = slot > last_slot
                    if is_sample:
                        last_slot = slot
                        sampled += 1
                    measured_row = {
                        "sampled": is_sample,
                        "source_width": frame.width,
                        "source_height": frame.height,
                        "measurement_state": "not_sampled",
                        "measurement_reason": "not_sampled",
                        "pair_state": "unavailable",
                        "pair_reason": "no_contiguous_previous_frame",
                        "pair_start_frame_index": previous_index,
                        "pair_start_s": previous_time,
                        "dt_s": dt,
                    }
                    pixels_ready = False
                    try:
                        rgb = display_pixels(frame.to_ndarray(format="rgb24"), display, cfg["max_pixels"])
                        report["metadata"].update(width=rgb.shape[1], height=rgb.shape[0])
                        native = gray(rgb)
                        small = resize(native, cfg["continuous_max_side"])
                        measured_row.update(difference_width=small.shape[1], difference_height=small.shape[0])
                        if previous_gray is not None and previous_gray.shape == small.shape:
                            delta = np.abs(small.astype(np.float32) - previous_gray.astype(np.float32))
                            measured_row.update(
                                mean_gray_difference=float(delta.mean()),
                                max_gray_difference=float(delta.max()),
                                pair_state="measured",
                                pair_reason=None,
                            )
                        previous_gray = small
                        pixels_ready = True
                        if is_sample:
                            q = quality(rgb, cfg)
                            size = q.pop("measurement_size")
                            q.pop("native_size")
                            measured_row.update(
                                q,
                                measurement_width=size[0],
                                measurement_height=size[1],
                                measurement_state="measured",
                                measurement_reason=None,
                            )
                            measured += 1
                    except Exception as exc:
                        reason = type(exc).__name__
                        measured_row.update(
                            measurement_state="failed" if is_sample else "not_sampled",
                            measurement_reason=reason,
                        )
                        if not pixels_ready:
                            measured_row.update(pair_state="unavailable", pair_reason=reason)
                            previous_gray = None
                        report["metric_errors"].append({"frame_index": index, "reason": reason})
                    streams.frame(
                        {
                            "frame_index": index,
                            "timestamp_s": stamp,
                            "pts": frame.pts,
                            "time_base": str(frame.time_base),
                            "duration_s": duration if duration > 0 else None,
                            "status": "valid",
                        },
                        measured_row,
                    )
                    previous_time = stamp
                    previous_index = index
                report["coverage"]["decode"] = "full"
        if not count or first is None:
            report.update(media_invalid=True, issues=[*report["issues"], "no_decoded_frames"])
            return report
        if not last_duration or last_duration <= 0:
            report["issues"].append("last_frame_duration_unavailable")
        report["metadata"].update(
            frame_count=count,
            start_s=first,
            end_s=previous_time + last_duration,
            duration_s=previous_time + last_duration - first,
            last_frame_duration_s=last_duration,
        )
        expected = numeric(stream_info.get("nb_frames"))
        if expected is not None and expected != count:
            report["issues"].append("declared_frame_count_mismatch")
        return report
    except Exception as exc:
        report["status"] = "error"
        report["issues"].append("analysis_timeout" if isinstance(exc, TimeoutError) else "decode_corrupt")
        report["error_type"] = type(exc).__name__
        return report
    finally:
        streams.close()
        report["metric_summary"] = streams.summary()
        report["metrics"] = {name: v["mean"] for name, v in streams.summary().items()}
        report["metrics"].update(
            {k: report["metadata"].get(k) for k in ("duration_s", "fps", "width", "height")}
        )
        report["coverage"].update(
            frame_timeline_rows=streams.timeline_count,
            sampled_frames=sampled,
            measured_sample_frames=measured,
            quality="sampled",
            motion="consecutive_frame_pairs",
            unobserved_between_samples="unknown_no_interpolation",
        )
        report["metric_computation_status"] = (
            "unavailable"
            if first is None
            else "partial"
            if sampled != measured or report["metric_errors"]
            else "complete"
        )
        report["cost"].update(
            wall_seconds=time.monotonic() - started,
            cpu_seconds=time.process_time() - cpu,
            decode_bytes_read=reader.bytes_read if reader is not None else None,
            cpu_scope="analysis_worker_and_ffprobe_child",
            device="CPU",
            gpu_seconds=0.0,
        )
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["cost"]["cpu_seconds"] += (
            child.ru_utime + child.ru_stime - children_cpu.ru_utime - children_cpu.ru_stime
        )


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    destination = Path(sys.argv[2])
    with controller_guard(request.get("controller"), destination):
        result = analyze(
            request["video_path"],
            destination,
            request["analysis"],
            schema_version=request.get("schema_version", SCHEMA_VERSION),
            interval_policy=request.get("interval_policy"),
            admission_policy=request.get("admission_policy", "technical_only"),
        )
        write_json(destination / "analysis.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
