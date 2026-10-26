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
    catalog = sub.add_parser("catalog", help="保存已分类、去重的原始数据索引并导出运行清单")
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    catalog_import = catalog_sub.add_parser("import", help="按 JSONL 文件 SHA256 幂等导入元数据")
    catalog_import.add_argument("--manifest", required=True)
    catalog_import.add_argument("--expected-sha256", help="预期的完整 JSONL SHA256，防止用错版本")
    catalog_summary = catalog_sub.add_parser("summary", help="查看批次、分类、时长和源文件规模")
    catalog_export = catalog_sub.add_parser("export", help="按分类和时长导出，不启动视频处理")
    for command in (catalog_import, catalog_summary, catalog_export):
        command.add_argument("--db", default="artifacts/source-catalog/catalog.sqlite",
                             help="本机 SQLite 路径，默认 artifacts/source-catalog/catalog.sqlite")
    for command in (catalog_summary, catalog_export):
        command.add_argument("--import-id", help="指定导入批次 SHA256，默认最新成功导入")
    catalog_export.add_argument("--output", required=True, help="新的 JSONL 文件，不覆盖已有文件")
    catalog_export.add_argument("--format", choices=("sessions", "precheck", "raw"), default="sessions")
    catalog_export.add_argument("--level1", help="一级分类，沿用原清单")
    catalog_export.add_argument("--level2", help="二级分类，沿用原清单")
    catalog_export.add_argument("--min-duration-sec", type=float)
    catalog_export.add_argument("--max-duration-sec", type=float)
    catalog_export.add_argument("--limit", type=int)
    catalog_export.add_argument("--verify-local", action="store_true",
                                help="在视频所在节点核对所有选中文件存在且大小一致")
    caption = sub.add_parser("caption", help="独立生成英文动作与起止时间，可恢复失败窗口")
    caption.add_argument("--manifest", required=True, help="视频会话或 caption 准入 JSONL")
    caption.add_argument("--config", required=True, help="独立 caption YAML/JSON 配置")
    caption.add_argument("--output", required=True)
    caption_eval = sub.add_parser("caption-evaluate", help="用人工真值比较 caption 模型，不自行生成真值")
    caption_eval.add_argument("--prediction", action="append", required=True, help="caption 输出目录，可重复")
    caption_eval.add_argument("--gold", help="人工动作区间与各版本复核记录 JSON")
    caption_eval.add_argument("--output", required=True)
    hand_qc = sub.add_parser("hand-qc", help="量化已有手部与相机标注，不修改源数据")
    hand_qc.add_argument("--manifest", required=True, help="含 id、video_path、hands_path 的 JSONL")
    hand_qc.add_argument("--config", help="手部质检 JSON/YAML 配置")
    hand_qc.add_argument("--output", required=True)
    hand_qc_web = sub.add_parser("hand-qc-web", help="打开标注后量化、回放与条件选数工作台")
    hand_qc_web.add_argument("--run-dir", required=True)
    hand_qc_web.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost"))
    hand_qc_web.add_argument("--port", type=int, default=8766)
    hand_qc_web.add_argument("--precheck-dir", help="同时加载已有原始视频预检结果")
    hand_qc_web.add_argument("--dispatch-dir", help="本次小批共享派发账本与下游结果目录")
    hand_qc_web.add_argument("--analysis-root", help="显式允许读取预检证据的分析分片根目录")
    precheck = sub.add_parser("precheck", help="检查媒体技术条件并记录原始数值，不启动标注")
    inputs = precheck.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", help="递归扫描本地 MP4 目录")
    inputs.add_argument("--manifest", help="JSONL 视频清单，最少包含 video_path")
    precheck.add_argument("--config", help="独立预检 JSON/YAML 配置")
    precheck.add_argument("--output", required=True)
    precheck.add_argument("--force", action="store_true", help="重新检测，不复用指标缓存")
    precheck_verify = sub.add_parser("precheck-verify", help="提交前核对分用途技术通过清单")
    precheck_verify.add_argument("--manifest", required=True)
    precheck_verify.add_argument("--route", choices=("handpose", "caption"), required=True)
    precheck_verify.add_argument("--config", required=True)
    dispatch = sub.add_parser("precheck-dispatch", help="验真当前v2区间清单并自动派发；账本防止重复送标")
    dispatch.add_argument("--run-dir", required=True)
    dispatch.add_argument("--config", required=True)
    dispatch.add_argument("--output", required=True)
    dispatch.add_argument("--geometry-config")
    dispatch.add_argument("--caption-config")
    dispatch.add_argument("--max-workers", type=int, default=2)
    dispatch.add_argument("--prepare-only", action="store_true", help="保存准入回执与预留，不启动下游")
    dispatch_worker = sub.add_parser("precheck-dispatch-worker", help=argparse.SUPPRESS)
    dispatch_worker.add_argument("--output", required=True)
    dispatch_worker.add_argument("--job-key", required=True)
    dispatch_retry = sub.add_parser("precheck-dispatch-retry", help="显式重试失败预留，追加审计并保留原输出")
    dispatch_retry.add_argument("--output", required=True)
    dispatch_retry.add_argument("--job-key", required=True)
    dispatch_retry.add_argument("--downstream-config", help="新的私有下游配置；旧文件不改写")
    dispatch_retry.add_argument("--run-dir", help="显式换成当前预检快照，须与 --precheck-config 同时指定")
    dispatch_retry.add_argument("--precheck-config")
    dispatch_retry.add_argument("--max-workers", type=int)
    dispatch_retry.add_argument("--execute", action="store_true", help="登记重试后启动已获准的待执行预留")
    dispatch_retire = sub.add_parser("precheck-dispatch-retire", help="验真新快照后显式替换从未启动的旧区间预留")
    dispatch_retire.add_argument("--output", required=True)
    dispatch_retire.add_argument("--run-dir", required=True)
    dispatch_retire.add_argument("--config", required=True)
    precheck_web = sub.add_parser("precheck-web", help="打开技术检查、量化指标与条件选数工作台")
    precheck_web.add_argument("--run-dir", help="含 latest.json 的预检输出目录；也可仅加载 --caption-dir")
    precheck_web.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost"))
    precheck_web.add_argument("--port", type=int, default=8766)
    precheck_web.add_argument("--hand-qc-dir", help="手部标注质检目录；默认使用预检目录下的 hand-qc")
    precheck_web.add_argument("--caption-dir", help="独立 caption 结果目录，可单独加载")
    precheck_web.add_argument("--dispatch-dir", help="本次小批共享派发账本与下游结果目录")
    precheck_web.add_argument("--analysis-root", help="显式允许读取预检证据的分析分片根目录")
    demo = sub.add_parser("demo", help="生成明确标注的合成工程样例")
    demo.add_argument("--output", required=True)
    demo.add_argument("--seconds", type=int, default=4)
    inspect = sub.add_parser("inspect", help="解码视频并输出原始 PTS 索引")
    inspect.add_argument("video")
    inspect.add_argument("--output", required=True)
    run = sub.add_parser("run", help="运行/恢复会话清单中的任务")
    run.add_argument("--manifest", required=True)
    run.add_argument("--config")
    run.add_argument("--precheck-config", help="当前预检配置；设置后只接受并全量核验 handpose 通过清单")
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
    review.add_argument("--overlay", action="store_true", help="另存逐帧骨架 MP4，需要 review 依赖")
    review.add_argument("--font", help="叠加图注使用的中文字体路径")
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
    smooth.add_argument("--calibration", help="相机内参 JSON；joint_solve 必填")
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
        if args.command == "catalog":
            from .source_catalog import catalog_summary, export_catalog, import_catalog

            if args.catalog_command == "import":
                result = import_catalog(args.manifest, args.db, expected_sha256=args.expected_sha256)
            elif args.catalog_command == "summary":
                result = catalog_summary(args.db, import_id=args.import_id)
            else:
                result = export_catalog(
                    args.db, args.output, format=args.format, import_id=args.import_id,
                    level1=args.level1, level2=args.level2, min_duration_sec=args.min_duration_sec,
                    max_duration_sec=args.max_duration_sec, limit=args.limit, verify_local=args.verify_local,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "caption":
            from .caption.service import run_caption
            from .caption.settings import load_settings

            result = run_caption(args.manifest, args.output, load_settings(args.config))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["status"] == "succeeded" else 1
        elif args.command == "caption-evaluate":
            from .caption.evaluation import evaluate

            print(json.dumps(evaluate(args.prediction, args.gold, args.output), ensure_ascii=False, indent=2))
        elif args.command == "precheck":
            from .precheck.service import run_precheck
            from .precheck.settings import load_settings

            result = run_precheck(input_dir=args.input_dir, manifest=args.manifest,
                                 output=args.output, config=load_settings(args.config), force=args.force)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if any(r["error"] for r in result["routes"].values()) else 0
        elif args.command == "precheck-verify":
            from .precheck.service import read_jsonl, verify_admission
            from .precheck.settings import load_settings

            config = load_settings(args.config)
            entries = read_jsonl(args.manifest)
            for entry in entries:
                verify_admission(entry, route=args.route, config=config)
            print(json.dumps({"verified": len(entries), "route": args.route}, ensure_ascii=False))
        elif args.command == "precheck-web":
            from .precheck.web import serve

            serve(args.run_dir, args.host, args.port, args.hand_qc_dir, args.caption_dir,
                  **({"dispatch_dir": args.dispatch_dir} if args.dispatch_dir else {}),
                  **({"analysis_root": args.analysis_root} if args.analysis_root else {}))
        elif args.command == "precheck-dispatch":
            from .precheck.dispatch import dispatch_once

            print(json.dumps(dispatch_once(args.run_dir, args.config, args.output,
                geometry_config=args.geometry_config, caption_config=args.caption_config,
                max_workers=args.max_workers, launch=not args.prepare_only), ensure_ascii=False, indent=2))
        elif args.command == "precheck-dispatch-worker":
            from .precheck.dispatch import run_worker

            print(json.dumps(run_worker(args.output, args.job_key), ensure_ascii=False))
        elif args.command == "precheck-dispatch-retry":
            from .precheck.dispatch import retry_job

            print(json.dumps(retry_job(args.output, args.job_key, downstream_config=args.downstream_config,
                run_dir=args.run_dir, precheck_config=args.precheck_config,
                max_workers=args.max_workers, launch=args.execute), ensure_ascii=False, indent=2))
        elif args.command == "precheck-dispatch-retire":
            from .precheck.dispatch import retire_unstarted_reservations

            print(json.dumps(retire_unstarted_reservations(args.output, args.run_dir, args.config),
                             ensure_ascii=False, indent=2))
        elif args.command == "hand-qc":
            from .hand_qc.service import run as run_hand_qc
            from .hand_qc.settings import load as load_hand_qc

            result = run_hand_qc(args.manifest, args.output, load_hand_qc(args.config))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["statuses"].get("failed") or result["statuses"].get("partial") else 0
        elif args.command == "hand-qc-web":
            from .precheck.web import serve

            serve(args.precheck_dir, args.host, args.port, args.run_dir,
                  **({"dispatch_dir": args.dispatch_dir} if args.dispatch_dir else {}),
                  **({"analysis_root": args.analysis_root} if args.analysis_root else {}))
        elif args.command == "doctor":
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
            print(smooth_hands(args.hands, args.output, parameters, args.camera, args.calibration))
        elif args.command == "run":
            from .pipeline import run_pipeline

            config = load_config(args.config)
            if args.precheck_config:
                from .precheck.admission import read_admitted_sessions

                sessions, _ = read_admitted_sessions(args.manifest, args.precheck_config, output=args.output)
            else:
                sessions = read_sessions(args.manifest)
            result = run_pipeline(sessions, config, args.output)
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
