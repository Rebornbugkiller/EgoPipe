#!/usr/bin/env python3
"""从原视频准备固定、无重复的 caption 对照区间；不切分或修改源视频。"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.media import index_video
from ego_pipeline.store import write_json

STRATA = ("clear", "occlusion", "small_object", "fast_motion", "repetition", "window_boundary", "idle", "other")


def prepare(manifest, output, *, count=40, seconds=30, seed=20261021):
    if type(count) is not int or count < 1:
        raise ValueError("片段数量必须为正整数")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("片段秒数必须为有限正数")
    output = Path(output).resolve()
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    if output.exists() or summary_path.exists():
        raise FileExistsError("固定对照清单或摘要已存在，拒绝覆盖")
    source = Path(manifest).resolve()
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("视频清单为空")
    candidates = defaultdict(list)
    seen = set()
    source_cache = {}
    for index, row in enumerate(rows):
        video = Path(row["video_path"]).expanduser()
        video = (video if video.is_absolute() else source.parent / video).resolve()
        if not video.is_file():
            raise ValueError(f"视频不存在：{video}")
        if str(video) not in source_cache:
            stat = video.stat()
            sha = file_digest(video)
            indexed = index_video(video)
            if (stat.st_size, stat.st_mtime_ns) != (video.stat().st_size, video.stat().st_mtime_ns):
                raise ValueError("选片过程中源视频发生变化")
            source_cache[str(video)] = sha, indexed
        sha, indexed = source_cache[str(video)]
        if row.get("source_sha256") and row["source_sha256"] != sha:
            raise ValueError("输入清单的源指纹与视频不符")
        start = max(float(indexed["start_s"]), float(row.get("start_s", indexed["start_s"])))
        end = min(float(indexed["end_s"]), float(row.get("end_s", indexed["end_s"])))
        if not math.isfinite(start) or not math.isfinite(end) or start >= end:
            raise ValueError("选片区间无效或不在源时间轴内")
        tags = row.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError("视频标签必须为字符串列表")
        supplied = row.get("pilot_stratum")
        if supplied is not None and supplied not in STRATA + ("unclassified",):
            raise ValueError("未知 pilot_stratum；请使用预定义场景标签")
        stratum = supplied or next((tag for tag in STRATA if tag in tags), "unclassified")
        sid = str(row.get("session_id") or row.get("source_id") or row.get("id") or f"source-{index}")
        origin = float(indexed["start_s"])
        first = math.ceil((start - origin - 1e-8) / seconds)
        last = math.floor((end - origin + 1e-8) / seconds)
        for offset in range(first, last):
            lo = origin + offset * seconds
            hi = min(end, lo + seconds)
            key = (sha, round(lo, 9), round(hi, 9))
            if key in seen:
                continue
            seen.add(key)
            unique = digest({"sha256": sha, "start_s": lo, "end_s": hi})
            candidates[stratum].append({"session_id": "caption-pilot-" + unique[:24],
                                        "source_session_id": sid, "video_path": str(video),
                                        "source_sha256": sha, "start_s": lo, "end_s": hi,
                                        "pilot_stratum": stratum,
                                        "tags": list(dict.fromkeys(tags + ["caption-pilot"]))})
    available = sum(len(items) for items in candidates.values())
    if available < count:
        raise ValueError(f"只有 {available} 个不重复的完整 {seconds:g} 秒区间，需要 {count} 个；未写入清单")
    generator = random.Random(seed)
    for items in candidates.values():
        generator.shuffle(items)
    chosen = []
    order = [key for key in STRATA + ("unclassified",) if key in candidates]
    while len(chosen) < count:
        for key in order:
            if candidates[key]:
                chosen.append(candidates[key].pop())
            if len(chosen) == count:
                break
    summary = {"schema_version": 1, "seed": seed, "requested_count": count, "count": len(chosen),
               "seconds_per_interval": seconds, "source_time_basis": "original_pts_seconds",
               "manifest_sha256": file_digest(source), "candidate_intervals": available,
               "unique_source_videos": len({row["source_sha256"] for row in chosen}),
               "strata": {key: sum(row["pilot_stratum"] == key for row in chosen) for key in order},
               "strata_verified": "input_labels_only",
               "note": "未自动判断清晰/遮挡等场景；unclassified 需人工分层确认，不能将随机片段冒充代表性验收。"}
    output.parent.mkdir(parents=True, exist_ok=True)
    # 创建式写入，避免并发准备任务覆盖同一份固定样本。
    with output.open("x") as stream:
        for row in chosen:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(summary_path, summary)
    return {"manifest": str(output), "summary_path": str(summary_path), **summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.manifest, args.output, count=args.count, seconds=args.seconds, seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(f"caption 样本准备失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
