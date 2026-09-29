"""对照 caption 请求构建的 CPU 开销；拦截 HTTP，不调用模型，不计视频产能。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path


def measure(case: dict) -> dict:
    from ego_pipeline import caption
    from ego_pipeline.config import source_version
    from ego_pipeline.media import sample_frame_indices

    index = json.loads(Path(case["index_path"]).read_text())
    start, end = case["start_s"], case["end_s"]
    indices = sample_frame_indices(index["timestamps_s"], start, end, 2)
    selected = set(indices)
    original = caption.iter_frames
    digest = hashlib.sha256()
    yielded, selected_count, payloads = 0, 0, []

    def frames(*args, **kwargs):
        nonlocal yielded, selected_count
        for idx, timestamp, rgb in original(*args, **kwargs):
            yielded += 1
            if idx in selected:
                selected_count += 1
                digest.update(struct.pack("!qd", idx, timestamp))
                digest.update(rgb.tobytes())
            yield idx, timestamp, rgb

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": '{"segments":[],"boundary_ambiguous":false}'}}]}).encode()

    def intercept(request, **kwargs):
        payloads.append({"sha256": hashlib.sha256(request.data).hexdigest(), "bytes": len(request.data)})
        return Response()

    caption.iter_frames = frames
    caption.urllib.request.urlopen = intercept
    config = {**case["caption_config"], "api_key_env": None}
    request = {"video_path": index["video_path"], "full_timestamps_s": index["timestamps_s"]}
    started = time.perf_counter()
    _, sampled = caption.VLLMCaptioner(config)._infer(request, start, end, 2)
    elapsed = time.perf_counter() - started
    assert len(payloads) == 1 and sampled == indices and selected_count == len(indices)
    return {"case": case["case"], "resolution": case["resolution"], "fps": index["fps"],
            "window_seconds": end - start, "sample_count": len(indices), "rgb_converted_frames": yielded,
            "selected_rgb_pts_sha256": digest.hexdigest(), "request": payloads[0],
            "seconds": elapsed, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "code_version": source_version(), "model_called": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--candidate-src", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(measure(json.loads(args.measure.read_text())), ensure_ascii=False))
        return
    if any(x is None for x in [args.run_root, args.baseline_src, args.candidate_src, args.output]):
        parser.error("需要 run-root、baseline-src、candidate-src 和 output")
    args.output.mkdir(parents=True, exist_ok=False)
    by_resolution = {}
    caption_config = None
    for wave in sorted((args.run_root / "waves").glob("wave_*")):
        run_file = wave / "output/latest-run.json"
        if run_file.exists() and caption_config is None:
            caption_config = json.loads(run_file.read_text())["config"]["stages"]["caption"]
        for path in sorted((wave / "output/tasks").glob("*/*/success.json")):
            row = json.loads(path.read_text())
            if row.get("status") != "succeeded" or row.get("task", {}).get("stage") != "index":
                continue
            index_path = Path(row["artifacts"]["index"]["path"])
            index = json.loads(index_path.read_text())
            resolution = f"{index['width']}x{index['height']}"
            if index["duration_s"] >= 56:
                by_resolution.setdefault(resolution, (index_path, index))
    if not by_resolution or caption_config is None:
        raise ValueError("没有可用的真实视频索引与 caption 配置")
    cases = []
    for resolution, (path, index) in sorted(by_resolution.items()):
        for offset in (0, 36):
            case = {"case": f"{resolution}-offset{offset}", "resolution": resolution,
                    "index_path": str(path), "start_s": index["start_s"] + offset,
                    "end_s": index["start_s"] + offset + 20, "caption_config": caption_config}
            case_path = args.output / f"case-{len(cases):02d}.json"
            case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")
            cases.append(case_path)
    started = time.time()
    rows = []
    for variant in ("baseline", "candidate", "candidate", "baseline"):
        for case in cases:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1",
                   "PYTHONPATH": str(args.baseline_src if variant == "baseline" else args.candidate_src),
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--measure", str(case)],
                                    env=env, capture_output=True, text=True, timeout=180, check=True)
            row = {**json.loads(result.stdout), "variant": variant, "order": len(rows)}
            rows.append(row)
            with (args.output / "runs.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    comparisons = []
    for case in sorted({row["case"] for row in rows}):
        chosen = [row for row in rows if row["case"] == case]
        old = statistics.mean(row["seconds"] for row in chosen if row["variant"] == "baseline")
        new = statistics.mean(row["seconds"] for row in chosen if row["variant"] == "candidate")
        comparisons.append({"case": case, "baseline_seconds": old, "candidate_seconds": new,
                            "speed_ratio": old / new,
                            "rgb_and_pts_identical": len({row["selected_rgb_pts_sha256"] for row in chosen}) == 1,
                            "request_bytes_identical": len({row["request"]["sha256"] for row in chosen}) == 1})
    report = {"kind": "caption_request_preparation_cpu_only", "started_at": started,
              "finished_at": time.time(), "wall_seconds": time.time() - started,
              "model_called": False, "cases": comparisons, "runs": rows,
              "note": "只比较真实视频的请求构建；HTTP被拦截，没有模型推理，不计端到端或完整视频吞吐。"}
    (args.output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not all(row["rgb_and_pts_identical"] and row["request_bytes_identical"] for row in comparisons):
        raise RuntimeError("前后模型输入不一致，禁止当作等价优化")


if __name__ == "__main__":
    main()
