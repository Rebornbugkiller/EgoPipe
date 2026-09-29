"""CPU阶段将固定MP4准备到节点本地盘，核验后生成微基准本地请求。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ego_pipeline.cache import stage_local
from ego_pipeline.contracts import file_digest, read_sessions
from ego_pipeline.store import write_json


def stage(samples: Path, cache: Path):
    started = time.monotonic()
    state = json.loads((samples / "private/preparation-state.json").read_text())
    if state.get("status") != "complete" or state.get("clip_count") != 24 or state.get("source_count") != 12:
        raise ValueError("24片段、12源的CPU校验尚未完整结束")
    if not state.get("all_pixels_equal") or not state.get("all_pts_mapping_exact"):
        raise ValueError("逐帧像素或PTS映射未通过")
    metadata = {row["session_id"]: row for row in json.loads((samples / "private/source-map.json").read_text())}
    rows = []
    for session in read_sessions(samples / "manifest.jsonl"):
        proof = metadata[session.session_id]
        # 对官方256裁切、batch32、2上下文、prefetch1按同一保守公式预检。
        item = 3 * 256 * 256 * 4 + 4096
        minimum = 2 * (32 * item + 2 * int(proof["width"]) * int(proof["height"]) * 3 * 2) + 32 * (item - 4096) * 2 + 2 * 32 * 16384
        if minimum > (1 << 30) // 7:
            raise ValueError("短测样本超过固定1GiB节点准备队列预算；GPU轮次不会启动")
        path = stage_local(session.video_path, proof["clip_sha256"], str(cache))
        rows.append({"session_id": session.session_id, "sha256": proof["clip_sha256"], "local_path": path})
    request = json.loads((samples / "private/micro-request.json").read_text())
    fingerprint = file_digest(request["video_path"])
    request["video_path"] = stage_local(request["video_path"], fingerprint, str(cache))
    request["video_sha256"] = fingerprint
    write_json(cache / "micro-local-request.json", request)
    write_json(cache / "input-manifest.json", rows)
    report = {"status": "verified", "clips": len(rows), "gpu_calls": 0,
              "wall_seconds": time.monotonic() - started, "local_mp4_bytes": sum(p.stat().st_size for p in cache.glob("*.mp4"))}
    write_json(cache / "input-stage-summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.samples, args.cache)))


if __name__ == "__main__":
    main()
