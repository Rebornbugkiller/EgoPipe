"""命令行入口，默认不启动网络服务或下载模型。"""

from __future__ import annotations

import argparse
import functools
import http.server
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from .config import load_config
from .contracts import read_sessions
from .store import artifact, write_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ego 视频标注、恢复与评测")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="只读检查本机依赖，不下载权重")
    demo = sub.add_parser("demo", help="生成明确标注的合成工程样例")
    demo.add_argument("--output", required=True)
    demo.add_argument("--seconds", type=int, default=4)
    inspect = sub.add_parser("inspect", help="解码视频并输出原始 PTS 索引")
    inspect.add_argument("video")
    inspect.add_argument("--output", required=True)
    run = sub.add_parser("run", help="运行/恢复会话清单中的任务")
    run.add_argument("--manifest", required=True)
    run.add_argument("--config")
    run.add_argument("--output", required=True)
    report = sub.add_parser("report", help="汇总成本与生产吞吐预测")
    report.add_argument("--run-dir", required=True)
    report.add_argument("--output", required=True)
    review = sub.add_parser("review", help="生成视频与手部投影的本地回放页")
    review.add_argument("--run-dir", required=True)
    review.add_argument("--session-id", required=True)
    review.add_argument("--output", required=True)
    review.add_argument("--serve", action="store_true")
    review.add_argument("--port", type=int, default=8765)
    review.add_argument("--overlay", action="store_true", help="另存逐帧骨架和字幕 MP4，需要 review 依赖")
    review.add_argument("--font", help="叠加字幕使用的中文字体路径")
    caption_review = sub.add_parser("caption-review", help="只用源视频和 captions.json 生成双语字幕回放")
    caption_review.add_argument("--video", required=True, help="与字幕源 PTS 对应的视频")
    caption_review.add_argument("--captions", required=True, help="源 PTS 时间轴上的 captions.json")
    caption_review.add_argument("--output", required=True, help="回放目录")
    caption_review.add_argument("--serve", action="store_true", help="在本机启动 HTTP 回放服务")
    caption_review.add_argument("--port", type=int, default=8765)
    evaluation = sub.add_parser("evaluate", help="对齐时间轴后，与外部参考标注比较绝对误差")
    evaluation.add_argument("--kind", choices=("camera", "hands"), required=True)
    evaluation.add_argument("--prediction", required=True)
    evaluation.add_argument("--reference", required=True)
    evaluation.add_argument("--rigid-align", action="store_true", help="仅相机：SE(3) 对齐，不估计缩放")
    evaluation.add_argument("--output", required=True)
    compare = sub.add_parser("compare", help="汇总多次配置试跑的报告，不自动判定精度优胜")
    compare.add_argument("reports", nargs="+")
    compare.add_argument("--output", required=True)
    smooth = sub.add_parser("smooth-hands", help="对已有手部预测做独立时序处理，保留原始标签")
    smooth.add_argument("--hands", required=True, help="原始 hands.npz")
    smooth.add_argument("--output", required=True, help="必须尚不存在的独立输出目录")
    smooth.add_argument("--config", help="仅时序参数的 JSON/YAML 文件")
    smooth.add_argument("--camera", help="可选 camera.npz，同时导出处理后的 57D NPZ/Parquet")
    return parser


def _serve_review(output: str, port: int) -> None:
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", port),
        functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(output).resolve())),
    )
    print(f"回放地址：http://127.0.0.1:{port}，按 Ctrl+C 停止", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "doctor":
            data = {
                "python": sys.version.split()[0],
                "packages": {
                    m: importlib.util.find_spec(m) is not None
                    for m in ("numpy", "av", "pyarrow", "ray", "torch", "geocalib", "wilor")
                },
                "executables": {c: shutil.which(c) for c in ("ffmpeg", "ffprobe", "nvidia-smi")},
                "note": "本检查不验证 GPU 模型正确性，不下载或接受模型许可。",
            }
            print(json.dumps(data, ensure_ascii=False, indent=2))
        elif args.command == "demo":
            from .demo import generate_demo

            print(generate_demo(args.output, args.seconds))
        elif args.command == "inspect":
            from .media import index_video

            write_json(args.output, index_video(args.video))
            print(Path(args.output).resolve())
        elif args.command == "smooth-hands":
            import yaml

            from .operators import smooth_hands

            parameters = yaml.safe_load(Path(args.config).read_text()) if args.config else None
            if parameters is not None and not isinstance(parameters, dict):
                raise ValueError("时序参数必须为 JSON/YAML 对象")
            print(smooth_hands(args.hands, args.output, parameters, args.camera))
        elif args.command == "run":
            from .pipeline import run_pipeline

            result = run_pipeline(read_sessions(args.manifest), load_config(args.config), args.output)
            print(
                f"完成：成功 {result['succeeded']}，失败 {result['failed']}，缓存复用 {result['cached_tasks']}"
            )
            print(Path(args.output).resolve() / "latest-run.json")
            return 1 if (result["failed"] or result.get("failed_sources") or result.get("incomplete")
                         or result.get("not_started") or result.get("termination_reason", "completed") != "completed") else 0
        elif args.command == "report":
            from .report import save_report

            for path in save_report(args.run_dir, args.output):
                print(path)
        elif args.command == "evaluate":
            from .evaluation import hand_errors
            from .geometry import load_camera_track, load_hand_track, trajectory_errors

            if args.kind == "camera":
                value = trajectory_errors(
                    load_camera_track(args.prediction),
                    load_camera_track(args.reference),
                    rigid_align=args.rigid_align,
                )
            else:
                if args.rigid_align:
                    raise ValueError("手部绝对误差评测不允许对齐，省略 --rigid-align")
                value = hand_errors(load_hand_track(args.prediction), load_hand_track(args.reference))
            write_json(args.output, value)
            print(json.dumps(value, ensure_ascii=False, indent=2))
        elif args.command == "compare":
            reports = [
                {"source": str(Path(p).resolve()), **json.loads(Path(p).read_text())} for p in args.reports
            ]
            write_json(
                args.output,
                {
                    "runs": reports,
                    "note": "比较同一输入样本、真值和硬件条件；没有真值的自检指标不等于精度排名。",
                },
            )
            print(Path(args.output).resolve())
        elif args.command == "caption-review":
            from .review import create_caption_review

            print(create_caption_review(args.video, args.captions, args.output))
            if args.serve:
                _serve_review(args.output, args.port)
        elif args.command == "review":
            from .review import create_review

            run = json.loads((Path(args.run_dir) / "latest-run.json").read_text())
            result = run["sessions"][args.session_id]
            if result["status"] != "succeeded":
                raise ValueError("该会话没有完成的导出结果")
            provenance = json.loads(Path(artifact(result, "provenance")).read_text())
            path = create_review(
                video_path=provenance["session"]["video_path"],
                camera_path=result["task"]["inputs"]["camera_path"],
                hands_path=artifact(result, "hands"),
                captions_path=artifact(result, "captions"),
                calibration_path=result["task"]["inputs"]["calibration_path"],
                output_dir=args.output,
                synthetic=result.get("synthetic", False),
                clip=provenance["session"].get("clip"),
            )
            print(path)
            if args.overlay:
                from .overlay import render_overlay

                print(
                    render_overlay(
                        video_path=provenance["session"]["video_path"],
                        camera_path=result["task"]["inputs"]["camera_path"],
                        hands_path=artifact(result, "hands"),
                        calibration_path=result["task"]["inputs"]["calibration_path"],
                        captions_path=artifact(result, "captions"),
                        destination=Path(args.output) / "overlay.mp4",
                        font_path=args.font,
                        clip=provenance["session"].get("clip"),
                        synthetic=result.get("synthetic", False),
                    )
                )
            if args.serve:
                _serve_review(args.output, args.port)
        return 0
    except KeyboardInterrupt:
        print("已停止；成功任务下次运行会复用。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
