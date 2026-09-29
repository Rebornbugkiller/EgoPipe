"""CPU-only：600帧decoder4/prefetch2日志回调ABBA；不加载任何模型。"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MODES = ("original", "native", "native", "original")
AVAILABLE_MODES = ("original", "native", "flush")


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_request(requests):
    spec = importlib.util.spec_from_file_location("_decoder_logging_micro",
                                                Path(__file__).with_name("benchmark_feed_micro.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = module._validate_request(requests)
    if "feed_mode" in request or any(request.get(k) for k in ("synthetic", "imported", "imported_hands_path")):
        raise ValueError("只接受固定真实请求，拒绝feed_mode或导入结果")
    return request


def iter_frames_flush(request, *, decoder_threads=4):
    """独立CPU候选：原解码顺序，关闭容器前释放未完成帧线程，不读更多视频。"""
    from ego_pipeline.backends.common import BackendError, dependency, local_file, timeline
    from ego_pipeline.decoding import configure_decoder, validate_decoder_threads

    validate_decoder_threads(decoder_threads)
    times, start, end = timeline(request)
    av = dependency("av")
    path = local_file(request["video_path"], "video_path")
    count = 0
    with av.open(str(path), options={"err_detect": "explode"}) as container:
        if not container.streams.video:
            raise BackendError("文件没有视频流")
        stream = container.streams.video[0]
        configure_decoder(stream, decoder_threads)
        try:
            if stream.time_base is None:
                raise BackendError("视频没有 time_base")
            if start:
                container.seek(math.floor(times[0] / float(stream.time_base)), stream=stream,
                               backward=True, any_frame=False)
            for frame in container.decode(video=0):
                if frame.pts is None or frame.time_base is None:
                    raise BackendError("视频帧没有原始 PTS")
                timestamp = float(frame.pts * frame.time_base)
                if timestamp < times[0]:
                    continue
                if count == len(times):
                    break
                if timestamp != times[count]:
                    raise BackendError("视频 PTS 与请求索引不一致；拒绝漏帧、补帧或隐式改时间轴")
                index = start + count
                count += 1
                yield index, frame.to_ndarray(format="bgr24")
        finally:
            # 不调用decode(None)或继续demux；只清理已打开codec的内部帧队列。
            stream.codec_context.flush_buffers()
    if count != end - start:
        raise BackendError(f"解码帧数不足：需要 {end - start}，实际 {count}；拒绝补帧")


def decode_hashes(request, mode, *, av_module=None, frame_factory=None, progress_path=None):
    """返回逐帧像素与原PTS摘要；路径和像素内容不进入聚合。"""
    import numpy as np

    from ego_pipeline.backends.prefetch import BoundedPrefetch

    if mode not in AVAILABLE_MODES:
        raise ValueError("logging mode只能是original/native/flush")
    if av_module is None:
        import av as av_module
    if frame_factory is None:
        from ego_pipeline.backends.common import iter_video_frames
        frame_factory = iter_frames_flush if mode == "flush" else iter_video_frames
    before_level = av_module.logging.get_level()
    if mode == "native":
        # 用FFmpeg原生日志，保留stderr；不吞掉日志，不放松err_detect或PTS校验。
        av_module.logging.restore_default_callback()
    started = time.monotonic()
    records = []
    result = {"status": "running", "mode": mode, "decoder_threads": 4, "prefetch_frames": 2,
              "av_version": av_module.__version__, "logging_level_before": before_level,
              "frames": 0, "pixel_pts_sha256": None, "per_frame": records}
    if progress_path:
        write_json(progress_path, result)
    with BoundedPrefetch(lambda: frame_factory(request, decoder_threads=4), 2) as frames:
        for index, bgr in frames:
            position = len(records)
            if index != request["frame_start"] + position or position >= 600:
                raise ValueError("解码帧号不等于固定600帧请求")
            image = np.asarray(bgr)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("解码输出不是uint8三通道BGR")
            record = {"index": index, "pts_hex": float(request["timestamps_s"][position]).hex(),
                      "shape": list(image.shape), "dtype": image.dtype.str,
                      "pixel_sha256": hashlib.sha256(image.tobytes(order="C")).hexdigest()}
            records.append(record)
            result["frames"] = len(records)
            if progress_path and (len(records) % 32 == 0 or len(records) >= 590):
                write_json(progress_path, result)
    if len(records) != 600:
        raise ValueError("解码未完成600帧，拒绝补帧")
    result.update(status="complete", wall_seconds=time.monotonic() - started,
                  prepare_seconds=frames.prepare_s, wait_seconds=frames.wait_s,
                  peak_prefetch_frames=frames.peak_queued,
                  pixel_pts_sha256=hashlib.sha256(json.dumps(records, sort_keys=True,
                                        separators=(",", ":")).encode()).hexdigest(),
                  prefetch_thread_stopped=not frames.thread.is_alive())
    if progress_path:
        write_json(progress_path, result)
    return result


def worker(request_path, output, mode):
    output = Path(output)
    # C层计时线程能在Python GIL被原生调用持有时打印栈，不依赖Python后台writer。
    faulthandler.enable(file=sys.stderr)
    faulthandler.dump_traceback_later(5, repeat=True, file=sys.stderr)
    try:
        request = validate_request(json.loads(Path(request_path).read_text()))
        result = decode_hashes(request, mode, progress_path=output / "result.json")
        return 0 if result["status"] == "complete" else 2
    except BaseException as exc:
        state = {}
        try:
            state = json.loads((output / "result.json").read_text())
        except (OSError, ValueError):
            pass
        state.update(status="failed", mode=mode, error_type=type(exc).__name__, error=str(exc))
        write_json(output / "result.json", state)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


def run_suite(request_path, output, *, timeout_seconds=15, total_seconds=75, modes=MODES):
    if (not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 15
            or not math.isfinite(total_seconds) or not 0 < total_seconds <= 75):
        raise ValueError("单进程最多15秒，总预算最多75秒")
    if not 1 <= len(modes) <= 5 or any(mode not in AVAILABLE_MODES for mode in modes):
        raise ValueError("最多5个独立进程，每个模式须为original/native/flush")
    # 先验证输入；原源路径只保留原请求文件，不复制进聚合。
    request = validate_request(json.loads(Path(request_path).read_text()))
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"status": "running", "scope": "cpu_decoder_logging_only", "gpu_calls": 0,
              "result_cache_hits": 0, "modes": list(modes), "trials": [], "pixel_pts_equal": False,
              "request_sha256": hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
              "per_process_budget_seconds": timeout_seconds, "total_budget_seconds": total_seconds}
    write_json(root / "comparison.json", report)
    for number, mode in enumerate(modes):
        remaining = total_seconds - (time.monotonic() - started)
        if remaining <= 0:
            report["status"] = "deadline_reached"
            break
        trial = root / f"{number}-{mode}"
        trial.mkdir()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        # original=新进程导入PyAV本来的日志行为；native在导入后明确恢复FFmpeg回调。
        env.pop("PYAV_LOGGING", None)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--request", str(request_path),
                   "--output", str(trial), "--mode", mode]
        before = time.monotonic()
        with (trial / "stderr.log").open("wb") as stderr, (trial / "stdout.log").open("wb") as stdout:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
            timed_out = False
            try:
                code = process.wait(timeout=min(timeout_seconds, remaining))
            except subprocess.TimeoutExpired:
                timed_out = True
                # 只杀本次Popen拥有且仍未退出的独立进程组，不按名称查杀。
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                code = process.wait(timeout=1)
        result = {}
        try:
            result = json.loads((trial / "result.json").read_text())
        except (OSError, ValueError):
            pass
        row = {"index": number, "mode": mode, "wall_seconds": time.monotonic() - before,
               "pid": process.pid, "returncode": code, "timed_out": timed_out,
               "status": "timeout" if timed_out else (result.get("status", "failed") if code == 0 else "failed"),
               "frames": result.get("frames", 0), "pixel_pts_sha256": result.get("pixel_pts_sha256"),
               "av_version": result.get("av_version"), "logging_level_before": result.get("logging_level_before"),
               "prepare_seconds": result.get("prepare_seconds"), "wait_seconds": result.get("wait_seconds"),
               "error_type": result.get("error_type"), "owned_process_exited": process.poll() is not None}
        report["trials"].append(row)
        write_json(root / "comparison.json", report)
    if len(report["trials"]) == len(modes):
        complete = all(row["status"] == "complete" and row["frames"] == 600 for row in report["trials"])
        report["pixel_pts_equal"] = complete and len({row["pixel_pts_sha256"] for row in report["trials"]}) == 1
        report["status"] = "complete" if report["pixel_pts_equal"] else "not_passed"
    report["wall_seconds"] = time.monotonic() - started
    report["note"] = ("独立CPU诊断，不调用模型、不算推理产出；每帧像素和原PTS摘要严格相等。"
                      "超时保留faulthandler stderr和已处理帧数；单独解码通过也不能排除模型进程交互。"
                      "native恢复FFmpeg stderr日志，没有静音或放松严格解码异常；"
                      "flush仅在已有codec关闭前调用flush_buffers，不再读取视频包。")
    write_json(root / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=AVAILABLE_MODES, default="original")
    parser.add_argument("--modes", nargs="+", choices=AVAILABLE_MODES, default=list(MODES))
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(args.request, args.output, args.mode))
    report = run_suite(args.request, args.output, modes=args.modes)
    print(json.dumps({key: report[key] for key in ("status", "pixel_pts_equal", "wall_seconds")}, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "complete" else 2)


if __name__ == "__main__":
    main()
