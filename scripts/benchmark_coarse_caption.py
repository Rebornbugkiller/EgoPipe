"""准备或有界运行本机粗任务字幕研究；默认只准备，不调用模型。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ego_pipeline.coarse_caption import CoarseCaptioner, coarse_windows
from ego_pipeline.config import source_version
from ego_pipeline.contracts import file_digest
from ego_pipeline.media import read_index


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def prepare(index_path, config_path, window_s):
    index = read_index(index_path)
    config = json.loads(config_path.read_text())
    source = config.get("stages", {}).get("caption", config)
    # 只复用当前本机模型和传输配置；正式细字幕的 2fps/20s 等设置不带入研究。
    keys = ("model", "model_revision", "base_url", "max_image_edge", "max_tokens", "timeout_s", "decoder_threads")
    captioner = CoarseCaptioner({**{key: source[key] for key in keys if key in source}, "window_s": window_s})
    request = {"video_index": index, "video_path": index["video_path"],
               "full_timestamps_s": index["timestamps_s"]}
    return captioner, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="已核验的完整原视频索引；本入口不重新索引")
    parser.add_argument("--caption-config", type=Path, required=True, help="当前本机服务的 caption 或完整管线配置")
    parser.add_argument("--output", type=Path, required=True, help="新的独立研究目录")
    parser.add_argument("--window-seconds", type=float, default=240)
    parser.add_argument("--seconds", type=float, default=600, help="含准备与请求的独立进程硬截止，最多 14400 秒")
    parser.add_argument("--execute", action="store_true", help="显式调用已有本机模型；否则仅准备计划")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.seconds <= 14400:
        parser.error("seconds 必须大于 0 且不超过 14400")
    if args.worker:
        captioner, request = prepare(args.index, args.caption_config, args.window_seconds)
        result = captioner.research(request, seconds=args.seconds,
            on_window=lambda row: write(args.output / "windows" / (row["window"]["window_id"] + ".json"), row))
        write(args.output / "coarse-tasks.json", result)
        return 0 if result["status"] == "complete" else 1
    began = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "windows").mkdir()
    captioner, request = prepare(args.index, args.caption_config, args.window_seconds)
    windows = coarse_windows(request["video_index"], captioner.window_s)
    preparation = time.perf_counter() - began
    write(args.output / "preparation.json", {"research_only": True, "model_called": False,
        "model": captioner.model, "base_url": captioner.base_url, "window_seconds": captioner.window_s,
        "model_revision": captioner.config.get("model_revision"), "code_version": source_version(),
        "input_index_sha256": file_digest(args.index), "source_config_sha256": file_digest(args.caption_config),
        "overlap_seconds": 20, "sample_fps": .2, "max_images": 64, "task_max_seconds": 900,
        "planned_windows": windows, "preparation_seconds": preparation,
        "note": "粗任务不接生产，不删除静止片段、不启动细caption、不改变几何任务。"})
    if not args.execute:
        print(json.dumps({"status": "prepared", "model_called": False, "windows": len(windows),
                          "output": str(args.output.resolve())}, ensure_ascii=False))
        return 0
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--index", str(args.index.resolve()),
        "--caption-config", str(args.caption_config.resolve()), "--output", str(args.output.resolve()),
        "--window-seconds", str(args.window_seconds), "--seconds", str(args.seconds)]
    deadline = False
    remaining = args.seconds - (time.perf_counter() - began)
    returncode = None
    with (args.output / "worker.log").open("w") as log:
        if remaining <= 0:
            deadline = True
        else:
            try:
                returncode = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=remaining, check=False).returncode
            except subprocess.TimeoutExpired:
                # subprocess.run 已终止并回收本子进程；外部既有 vLLM 服务从不终止。
                deadline = True
    report = {"status": "deadline" if deadline else "complete" if returncode == 0 else "failed",
        "research_only": True, "worker_returncode": returncode, "preparation_seconds": preparation,
        "total_wall_seconds": time.perf_counter() - began, "budget_seconds": args.seconds,
        "retained_window_records": len(list((args.output / "windows").glob("*.json"))),
        "complete_labeled_video_hours": 0, "geometry_affected": False,
        "service_request_completion_unknown": deadline,
        "note": "仅新增粗caption成本；外部本机服务不由研究入口管理，截止时在途服务请求完成情况未知。"}
    write(args.output / "benchmark.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
