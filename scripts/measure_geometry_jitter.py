"""只读量测手、投影与相机抖动；输出为代理指标，不宣称真值精度。"""

import argparse
import json
from pathlib import Path

from ego_pipeline.backends.common import camera_parameters
from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import load_camera_track, load_hand_track
from ego_pipeline.temporal_metrics import camera_metrics, hand_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=Path, required=True)
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {k: p for k in ("hands", "camera", "calibration") if (p := getattr(args, k))}
    if args.output.exists() or args.output.resolve() in [p.resolve() for p in inputs.values()]:
        raise ValueError("输出必须是新文件")
    calibration = camera_parameters({"calibration": json.loads(args.calibration.read_text())}) if args.calibration else None
    hands = load_hand_track(args.hands)
    report = {"schema_version": "ego.geometry-jitter.v1", "is_ground_truth": False,
              "hands": hand_metrics(hands, calibration), "input_sha256": {k: file_digest(p) for k, p in inputs.items()},
              "interpretation": "运动与噪声混合的代理；白位置噪声二阶/一阶RMS比为sqrt(3)，只适用于均匀采样。"}
    if args.camera:
        camera = load_camera_track(args.camera)
        report["camera"] = camera_metrics(camera)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
