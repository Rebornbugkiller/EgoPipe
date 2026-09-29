#!/usr/bin/env python3
"""从已 probe 的清单抽取连续片段；只做编码拷贝，原文件不变。"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path


def prepare(inventory_path: Path, output: Path, count: int, seed: int, workers: int) -> dict:
    inventory = json.loads(inventory_path.read_text())
    candidates = [x for x in inventory["probed"] if not x.get("error_type") and x["duration_s"] >= 60]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    # 小概率格式也进入样本，报告中按原始分辨率/帧率分层，不能混称全是 30fps。
    unusual = [x for x in candidates if x["avg_frame_rate"] != "60000/1001" or x["width"] != 1920]
    normal = [x for x in candidates if x not in unusual]
    chosen = (normal[:14] + unusual + normal[14:])[:count]
    output.mkdir(parents=True, exist_ok=True)
    clips = output / "clips"
    clips.mkdir(exist_ok=True)

    def one(pair):
        i, source = pair
        # 首波 14 条 60 秒用于检查七张几何卡并发，其余以 3 分钟为主。
        length = 60 if i < 14 else 600 if i in {28, 42} else 300 if i % 7 == 0 else 180
        length = min(length, source["duration_s"] - 2)
        offset = (source["duration_s"] - length - 1) * random.Random(seed + i).uniform(0.1, 0.9)
        sid = f"sample_{i:04d}_{hashlib.sha256(source['path'].encode()).hexdigest()[:10]}"
        target, partial = clips / f"{sid}.mp4", clips / f".{sid}.part.mp4"
        started = time.time()
        try:
            if not target.is_file():
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss",
                        str(offset),
                        "-i",
                        source["path"],
                        "-t",
                        str(length),
                        "-map",
                        "0:v:0",
                        "-c:v",
                        "copy",
                        "-an",
                        "-avoid_negative_ts",
                        "make_zero",
                        "-movflags",
                        "+faststart",
                        str(partial),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=900,
                )
                partial.replace(target)
            probe = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration,size:stream=width,height,avg_frame_rate,nb_frames",
                        "-of",
                        "json",
                        str(target),
                    ],
                    timeout=60,
                )
            )
            video = probe["streams"][0]
            return {
                "session_id": sid,
                "video_path": str(target.resolve()),
                "source_path": source["path"],
                "requested_source_offset_s": offset,
                "requested_duration_s": length,
                "duration_s": float(probe["format"]["duration"]),
                "size_bytes": target.stat().st_size,
                "source_metadata": source,
                "clip_metadata": video,
                "warmup": i < 14,
                "preparation_s": time.time() - started,
                "seek_mode": "keyframe stream copy; source offset is requested, not claimed frame-exact",
            }
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {
                "session_id": sid,
                "source_path": source["path"],
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, enumerate(chosen)))
    good = [x for x in rows if not x.get("error_type")]
    (output / "sample_sources.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "created_at": time.time(),
                "samples": rows,
                "note": "每条来自不同源视频；不降帧。片段内完整运行 SLAM，不跨独立片段拼轨迹。",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    with (output / "sessions.jsonl").open("w") as f:
        for row in good:
            f.write(
                json.dumps(
                    {
                        "session_id": row["session_id"],
                        "video_path": row["video_path"],
                        "tags": ["real", "overnight", "warmup" if row["warmup"] else "steady"],
                    }
                )
                + "\n"
            )
    summary = {
        "prepared": len(good),
        "failed": len(rows) - len(good),
        "video_hours": sum(x["duration_s"] for x in good) / 3600,
        "bytes": sum(x["size_bytes"] for x in good),
        "source_count": len(good),
    }
    (output / "preparation.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=84)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(prepare(args.inventory, args.output, args.count, args.seed, args.workers)), flush=True)
