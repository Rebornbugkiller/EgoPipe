#!/usr/bin/env python3
"""逐帧比较默认/4线程解码；纯 CPU、常量内存、聚合检查点，不读取源路径映射。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from ego_pipeline.decoding import configure_decoder


class BudgetExpired(Exception):
    pass


class ComparisonFailed(Exception):
    pass


def write_checkpoint(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise BudgetExpired


def compare_video(path, deadline, row):
    """两个解码器交替前进；任一时刻只保留当前两张 BGR，不做像素摘要。"""
    check_deadline(deadline)
    before = path.stat()
    previous = None
    with av.open(str(path), options={"err_detect": "explode"}) as baseline, \
            av.open(str(path), options={"err_detect": "explode"}) as candidate:
        if not baseline.streams.video or not candidate.streams.video:
            raise ComparisonFailed("missing_video")
        left, right = baseline.streams.video[0], candidate.streams.video[0]
        configure_decoder(right, 4)
        streams = [iter(baseline.decode(left)), iter(candidate.decode(right))]
        while True:
            check_deadline(deadline)
            frames = [next(stream, None) for stream in streams]
            check_deadline(deadline)
            if all(frame is None for frame in frames):
                break
            if any(frame is None for frame in frames):
                raise ComparisonFailed("frame_count_mismatch")
            times = []
            for frame in frames:
                if frame.pts is None or frame.time_base is None:
                    raise ComparisonFailed("missing_pts")
                times.append(Fraction(frame.pts) * Fraction(frame.time_base))
            if times[0] != times[1] or (previous is not None and times[0] <= previous):
                raise ComparisonFailed("pts_mismatch_or_not_increasing")
            previous = times[0]
            pixels = [frame.to_ndarray(format="bgr24") for frame in frames]
            if pixels[0].shape != pixels[1].shape or not np.array_equal(*pixels):
                raise ComparisonFailed("pixel_mismatch")
            row["compared_frames"] += 1
            if row["compared_frames"] == 1:
                row.update(width=frames[0].width, height=frames[0].height,
                           first_pts_s=float(times[0]))
            row["last_pts_s"] = float(times[0])
            del pixels, frames
        if not row["compared_frames"]:
            raise ComparisonFailed("empty_video")
        if left.frames and left.frames != row["compared_frames"]:
            raise ComparisonFailed("declared_frame_count_mismatch")
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ComparisonFailed("input_changed_during_comparison")


def run(manifest, output, budget_seconds=120, *, compare=compare_video):
    if isinstance(budget_seconds, bool) or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 120:
        raise ValueError("budget_seconds 必须在 0–120 秒之间")
    manifest, output = Path(manifest), Path(output)
    if output.exists():
        raise FileExistsError("检查点已存在；请使用独立输出文件")
    started = time.monotonic()
    deadline = started + budget_seconds
    content = manifest.read_bytes()
    sessions = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not sessions or any(not isinstance(row, dict) or not isinstance(row.get("video_path"), str)
                           for row in sessions):
        raise ValueError("清单必须包含非空 video_path 记录")
    result = {"schema_version": 1, "status": "running", "total_sessions": len(sessions),
              "completed_sessions": 0, "compared_frames": 0, "current_session": None,
              "sessions": [], "manifest_sha256": hashlib.sha256(content).hexdigest(),
              "budget_seconds": budget_seconds, "baseline_decoder_threads": 0,
              "candidate_decoder_threads": 4, "pixel_format": "bgr24", "gpu_calls": 0,
              "all_arrays_equal": None, "wall_s": 0.0}
    write_checkpoint(output, result)
    for number, session in enumerate(sessions):
        row = {"ordinal": number, "status": "running", "compared_frames": 0}
        result["current_session"] = row
        session_started = time.monotonic()
        try:
            check_deadline(deadline)
            path = Path(session["video_path"])
            if not path.is_absolute():
                path = manifest.parent / path
            compare(path, deadline, row)
            check_deadline(deadline)
        except BudgetExpired:
            result["status"] = row["status"] = "incomplete"
            row["reason"] = "budget_expired"
        except Exception as exc:
            result["status"] = row["status"] = "failed"
            row["error_type"] = type(exc).__name__
            # 仅自有枚举原因进入报告；FFmpeg/OSError 原文可能带私有路径。
            if isinstance(exc, ComparisonFailed):
                row["reason"] = str(exc)
        else:
            row["status"] = "passed"
            result["sessions"].append(row)
            result["completed_sessions"] += 1
            result["compared_frames"] += row["compared_frames"]
            result["current_session"] = None
        row["wall_s"] = time.monotonic() - session_started
        result["wall_s"] = time.monotonic() - started
        write_checkpoint(output, result)
        if result["status"] != "running":
            break
    if result["completed_sessions"] == len(sessions):
        result["status"], result["all_arrays_equal"] = "passed", True
    elif (result["status"] == "failed" and result["current_session"].get("reason") in {
            "pixel_mismatch", "pts_mismatch_or_not_increasing", "frame_count_mismatch"}):
        result["all_arrays_equal"] = False
    result["wall_s"] = time.monotonic() - started
    write_checkpoint(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, choices=(90, 120), default=120)
    args = parser.parse_args()
    # 每帧检查之外，POSIX 定时器也中断等待。原生调用须回到 Python 才能响应信号。
    def expired(_signal, _frame):
        raise BudgetExpired
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.budget_seconds)
    try:
        result = run(args.manifest, args.output, args.budget_seconds)
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if isinstance(exc, BudgetExpired) and args.output.exists():
            checkpoint = json.loads(args.output.read_text())
            checkpoint.update(status="incomplete", all_arrays_equal=None,
                              stop_reason="budget_expired", wall_s=args.budget_seconds)
            write_checkpoint(args.output, checkpoint)
        print(json.dumps({"status": "incomplete" if isinstance(exc, BudgetExpired) else "failed",
                          "error_type": type(exc).__name__, "gpu_calls": 0}))
        return 2 if isinstance(exc, BudgetExpired) else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({key: result[key] for key in ("status", "total_sessions", "completed_sessions",
                                                  "compared_frames", "wall_s", "all_arrays_equal")}))
    return {"passed": 0, "incomplete": 2, "failed": 1}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
