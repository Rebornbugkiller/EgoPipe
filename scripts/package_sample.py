#!/usr/bin/env python3
"""打包一条成功结果供下载；携带样例视频，不携带源数据目录或运行日志。"""

import argparse
import json
import shutil
from pathlib import Path

from ego_pipeline.contracts import file_digest
from ego_pipeline.review import create_review
from ego_pipeline.store import artifact, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run = json.loads((Path(args.run_dir) / "latest-run.json").read_text())
    result = run["sessions"][args.session_id]
    if result["status"] != "succeeded":
        raise ValueError("只能打包成功完成的会话")
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    provenance = json.loads(Path(artifact(result, "provenance")).read_text())
    # 长视频切出来的片段首帧 PTS 通常不为 0，必须把 clip 一起交给回放页，
    # 否则 create_review 的「轨迹首帧必须等于源视频首帧」校验会直接拒掉尾部片段。
    clip = provenance["session"].get("clip")
    sources = {
        "source.mp4": provenance["session"]["video_path"],
        "camera.npz": result["task"]["inputs"]["camera_path"],
        "calibration.json": result["task"]["inputs"]["calibration_path"],
        "hands.npz": artifact(result, "hands"),
        "labels.npz": artifact(result, "labels"),
        "labels.parquet": artifact(result, "parquet"),
        "quality.json": artifact(result, "quality"),
    }
    for name, source in sources.items():
        shutil.copyfile(source, destination / name)
    create_review(
        video_path=destination / "source.mp4",
        camera_path=destination / "camera.npz",
        hands_path=destination / "hands.npz",
        calibration_path=destination / "calibration.json",
        output_dir=destination / "review",
        synthetic=result.get("synthetic", False),
        clip=clip,
    )
    # 便携包用相对视频引用，避免 ZIP 或 Windows 解包破坏符号链接。
    link = destination / "review/source.mp4"
    link.unlink()
    html = destination / "review/index.html"
    html.write_text(html.read_text().replace('src="./source.mp4"', 'src="../source.mp4"'))
    stages = {
        name: {key: cfg[key] for key in ("backend", "model_revision", "asset_fingerprints") if key in cfg}
        for name, cfg in provenance["stage_configs"].items()
    }
    manifest = {
        "schema_version": "ego.portable_sample.v1",
        "session_id": args.session_id,
        "frame_count": provenance["frame_count"],
        "video_hours": provenance["video_hours"],
        "code_version": provenance["code_version"],
        "models": stages,
        "synthetic": result.get("synthetic", False),
        # 有 clip 时，camera/hands 的时间轴只覆盖源视频的 [start_s, end_s)，
        # 回放页据此定位；这是局部坐标片段，不与相邻片段连续。
        "clip": clip,
        "sha256": {name: file_digest(destination / name) for name in sources},
        "note": "独立模型预测样例；只保留样例相对文件名，未包含原视频目录或运行日志。",
    }
    write_json(destination / "manifest.json", manifest)
    print(json.dumps({"status": "packaged", "frame_count": manifest["frame_count"], "files": len(sources)}))


if __name__ == "__main__":
    main()
