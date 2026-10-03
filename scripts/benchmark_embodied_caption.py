"""有界对照旧字幕与双语语义字幕；只跑字幕，保留失败窗口和实际成本。"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from ego_pipeline.caption import _http_error_details
from ego_pipeline.config import load_config, source_version
from ego_pipeline.contracts import digest, file_digest, read_sessions
from ego_pipeline.media import caption_windows, index_video
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.store import artifact, write_json
from ego_pipeline.streaming import make_task

PHASE_END_SECONDS = {"short": 1200, "diagnostic": 3300, "sustained": 6300}


def audit_caption(value, start, end):
    """结构审计，不把模型文字或自评当成真值。"""
    segments = sorted(value.get("segments", []), key=lambda x: (x["start_s"], x["end_s"]))
    cursor, gaps, overlaps = start, [], []
    for segment in segments:
        left, right = segment["start_s"], segment["end_s"]
        if left > cursor + 1e-6:
            gaps.append([cursor, left])
        if left < cursor - 1e-6:
            overlaps.append([left, min(cursor, right)])
        cursor = max(cursor, right)
    if cursor < end - 1e-6:
        gaps.append([cursor, end])
    return {"segment_count": len(segments), "gaps": gaps, "overlaps": overlaps,
            "outside_source": sum(s["start_s"] < start or s["end_s"] > end + 1e-6 for s in segments),
            "bilingual_segments": sum(bool(s.get("caption_zh") and s.get("caption_en")) for s in segments),
            "uncertain_segments": sum(bool(s.get("boundary_ambiguous") or s.get("uncertain")) for s in segments),
            "skill_counts": {key: sum(s.get("skill") == key for s in segments)
                             for key in sorted({s["skill"] for s in segments if "skill" in s})},
            "accuracy": None, "note": "结构审计；没有独立人工真值，不输出准确率。"}


def request_costs(root):
    """从实际发送记录统计所有调用，包括解析失败与超时前已发出的请求。"""
    rows = [json.loads(p.read_text()) for p in sorted((Path(root) / "http").glob("request-*.json"))]
    bodies = [r.get("response") for r in rows if isinstance(r.get("response"), dict)]
    usage = [body["usage"] for body in bodies if isinstance(body.get("usage"), dict)]
    lengths, malformed, illegal = 0, 0, 0
    from ego_pipeline.skill_vocab import SKILL_SET

    for row in rows:
        response = row.get("response")
        if not isinstance(response, dict):
            malformed += row["status"] == "received"
            continue
        choices = response.get("choices", [])
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            malformed += 1
            continue
        choice = choices[0]
        lengths += choice.get("finish_reason") == "length"
        try:
            body = json.loads(choice["message"]["content"])
        except (KeyError, ValueError, TypeError):
            malformed += 1
            continue
        if isinstance(body, dict):
            segments = body.get("segments", [])
            if isinstance(segments, list):
                illegal += sum(not isinstance(s.get("skill"), str) or s["skill"] not in SKILL_SET
                               for s in segments if isinstance(s, dict) and "skill" in s)
    counts = {key: [u[key] for u in usage if isinstance(u.get(key), (int, float))
                    and not isinstance(u[key], bool) and math.isfinite(u[key]) and u[key] >= 0]
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    inflight = [r for r in rows if r["status"] == "running"]
    return {"requests": len(rows), "http_seconds": sum(r.get("elapsed_s", 0) for r in rows),
            "http_seconds_is_lower_bound": bool(inflight),
            "inflight_seconds_observed": sum(max(0, time.time() - r["started_at"]) for r in inflight),
            "frames": sum(part.get("type") == "image_url" for r in rows
                          for m in r["payload"].get("messages", []) if isinstance(m.get("content"), list)
                          for part in m["content"]),
            "token_usage": ({key: sum(values) if values else None for key, values in counts.items()}
                             if any(counts.values()) else None),
            "requests_without_usage": len(rows) - len(usage), "truncated_responses": lengths,
            "invalid_json_responses": malformed, "illegal_skill_segments": illegal,
            "unfinished_http_records": sum(r["status"] == "running" for r in rows)}


class RequestAudit:
    """记录真正发送的提示、参数、图像摘要与响应，过滤凭据和图像载荷。"""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.number = 0

    def wrap(self, original):
        audit = self

        def opened(client, request, timeout_s):
            audit.number += 1
            path = audit.root / f"request-{audit.number:06d}.json"
            payload = json.loads(request.data)
            for message in payload.get("messages", []):
                if not isinstance(message.get("content"), list):
                    continue
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        part["image_url"] = {"sha256": hashlib.sha256(url.encode()).hexdigest(),
                                             "encoded_bytes": len(url)}
            record = {"started_at": time.time(), "payload": payload, "status": "running"}
            write_json(path, record)
            began = time.monotonic()
            try:
                response = original(client, request, timeout_s)
            except Exception as exc:
                record.update(status="failed", elapsed_s=time.monotonic() - began,
                              error_type=type(exc).__name__, error=str(exc), **_http_error_details(exc))
                write_json(path, record)
                raise

            class Response:
                def __enter__(self):
                    response.__enter__()
                    return self

                def __exit__(self, *args):
                    return response.__exit__(*args)

                def read(self):
                    try:
                        body = response.read()
                        try:
                            record["response"] = json.loads(body)
                        except (ValueError, UnicodeError):
                            record["response_text"] = body.decode("utf-8", errors="replace")
                        record.update(status="received", elapsed_s=time.monotonic() - began)
                        write_json(path, record)
                        return body
                    except Exception as exc:
                        record.update(status="failed", elapsed_s=time.monotonic() - began,
                                      error_type=type(exc).__name__, error=str(exc))
                        write_json(path, record)
                        raise

            return Response()

        return opened


def prepare_input(spec, root):
    root.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    video = Path(spec["video_path"])
    fingerprint = file_digest(video)
    cached = None
    for index_path in spec.get("index_candidates", []):
        try:
            path = Path(index_path)
            value = json.loads(path.read_text())
            old = Path(value["video_path"])
            if not old.exists() or not old.samefile(video):
                continue
            prepared_path = path.parent / "input.json"
            if prepared_path.exists():
                # 本工具只有在完整索引成功后才写入 input.json；复测复用同源且哈希验证的索引。
                previous = json.loads(prepared_path.read_text())
                valid = (previous["source_sha256"] == fingerprint
                         and Path(previous["video_path"]).samefile(video)
                         and previous["index_sha256"] == file_digest(path))
            else:
                state = json.loads((path.parent.parent / "state.json").read_text())
                valid = (state["status"] == "succeeded"
                         and state["task"]["inputs"]["fingerprints"]["video_path"] == fingerprint
                         and state["artifacts"]["index"]["sha256"] == file_digest(path))
            if valid:
                cached = value
                break
        except (OSError, ValueError, KeyError, TypeError):
            continue  # 旧索引没有足够证据或已损坏时完整重建，不能跳过样本。
    index = cached or index_video(video, decoder_threads=4)
    index["video_path"] = str(video.resolve())
    write_json(root / "index.json", index)
    record = {"video_path": str(video.resolve()), "source_sha256": fingerprint,
              "index_sha256": file_digest(root / "index.json"), "index_reused": cached is not None,
              "reused_index_path": str(path.resolve()) if cached is not None else None,
              "wall_seconds": time.monotonic() - began, "duration_s": index["duration_s"]}
    write_json(root / "input.json", record)
    return record


def run_variant(spec, root):
    from ego_pipeline.caption import VLLMCaptioner, merge_captions
    from ego_pipeline.embodied_caption import is_embodied
    from ego_pipeline.review import create_caption_review

    root.mkdir(parents=True, exist_ok=False)
    index_path = Path(spec["input_root"]) / "index.json"
    input_info = json.loads((Path(spec["input_root"]) / "input.json").read_text())
    index = json.loads(index_path.read_text())
    config = load_config()
    config.update(task_key_version=2, max_retries=1, retry_backoff_s=1)
    cfg = {**config["stages"]["caption"], **spec["caption_config"]}
    config["stages"]["caption"] = cfg
    config["_run_root"] = str(root)
    session = {"session_id": spec["session_id"], "video_path": input_info["video_path"]}
    current = {"session": session, "fingerprints": {"video_path": input_info["source_sha256"]},
               "index": index, "index_path": str(index_path),
               "upstream": {"index": input_info["index_sha256"]}}
    runner, began, rows = OperatorRunner(str(root / "store"), config), time.monotonic(), []
    original = VLLMCaptioner._open_request
    VLLMCaptioner._open_request = RequestAudit(root / "http").wrap(original)
    write_json(root / "config.json", cfg)
    version = source_version()

    def execute(stage, extra=None, allow_failure=False):
        if time.time() >= spec["deadline_epoch"]:
            raise TimeoutError("字幕对照已到当前阶段截止时间")
        task = make_task(session["session_id"], stage, current, config, version, extra)
        result = runner.run(task.to_dict())
        rows.append(result)
        write_json(root / "progress.json", {"rows": rows, "wall_seconds": time.monotonic() - began})
        if result["status"] != "succeeded" and not allow_failure:
            raise RuntimeError(f"{stage}: {result.get('error_type')}: {result.get('error')}")
        return task, result

    report = {"session_id": session["session_id"], "variant": spec["variant"],
              "started_at": time.time(), "status": "running", "synthetic": False,
              "source_sha256": input_info["source_sha256"], "model_revision": cfg.get("model_revision")}
    write_json(root / "result.json", report)
    try:
        if is_embodied(cfg):
            task, result = execute("caption_plan")
            current["caption_plan_path"] = artifact(result, "caption_plan")
            current["upstream"]["caption_plan"] = task.key
            windows = json.loads(Path(current["caption_plan_path"]).read_text())["windows"]
        else:
            windows = caption_windows(index, cfg["window_s"], cfg["overlap_s"], cfg["sample_fps"])
        current["caption_paths"] = []
        failed_windows = []
        for window in windows:
            task, result = execute("caption", {"window": window, "frame_start": window["frame_start"],
                                                "frame_end": window["frame_end"]}, allow_failure=True)
            if result["status"] != "succeeded":
                failed_windows.append(window["window_id"])
                continue
            current["caption_paths"].append(artifact(result, "captions"))
            current["upstream"]["caption_" + window["window_id"]] = task.key
        if failed_windows:
            report["failed_windows"] = failed_windows
            if not current["caption_paths"]:
                raise RuntimeError("所有字幕窗口均失败，保留请求与失败记录")
            captions = merge_captions(current["caption_paths"], root / "partial-captions.json",
                                      source_id=session["session_id"])
        elif is_embodied(cfg):
            _, result = execute("caption_export")
            captions = artifact(result, "captions")
            report["tasks_path"] = artifact(result, "tasks")
        else:
            captions = merge_captions(current["caption_paths"], root / "captions.json",
                                      source_id=session["session_id"])
        value = json.loads(Path(captions).read_text())
        report.update(status="partial" if failed_windows else "complete", captions_path=captions,
                      audit=audit_caption(value, index["start_s"], index["end_s"]),
                      duration_s=index["duration_s"])
        report["review"] = create_caption_review(session["video_path"], captions, root / "review",
                                                 video_index=index)
        duration = index["duration_s"]
        count = min(12, max(1, int(duration / 20)))
        starts = [index["start_s"] + max(0, duration - 20) * i / max(1, count - 1) for i in range(count)]
        write_json(root / "review-samples.json", {"source_sha256": input_info["source_sha256"],
            "intervals": [[left, min(left + 20, index["end_s"])] for left in starts],
            "checks": ["漏动作与编造", "左右手", "skill 与描述", "中英文物体及去向", "时间边界"],
            "review_status": "not_independently_annotated"})
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    finally:
        VLLMCaptioner._open_request = original
        runner.close()
        report.update(wall_seconds=time.monotonic() - began, stage_records=rows, costs=request_costs(root))
        write_json(root / "result.json", report)
    return report


def subprocess_case(spec, output, deadline):
    spec = {**spec, "deadline_epoch": deadline}
    spec_path = output.with_suffix(".spec.json")
    write_json(spec_path, spec)
    remaining = deadline - time.time()
    if remaining <= 0:
        return {"status": "not_started", "reason": "phase_deadline", "output": str(output)}
    with output.with_suffix(".log").open("w") as log:
        try:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(spec_path),
                                     "--output", str(output)], stdout=log, stderr=subprocess.STDOUT,
                                    timeout=remaining, check=False)
        except subprocess.TimeoutExpired:
            return {"status": "deadline", "output": str(output), "costs": request_costs(output),
                    "service_request_completion_unknown": True}
    result_path = output / ("input.json" if spec.get("prepare_input") else "result.json")
    if result_path.exists():
        return {"status": "complete", **json.loads(result_path.read_text()), "output": str(output)}
    return {"status": "failed", "returncode": result.returncode, "output": str(output)}


def comparison_page(root, rows):
    by_case = {}
    for row in rows:
        by_case.setdefault((row["phase"], row["session_id"]), {})[row["variant"]] = row
    body = []
    for (phase, sid), variants in by_case.items():
        cells = []
        for name in ("legacy", "embodied_v2"):
            row = variants.get(name, {})
            review = row.get("review")
            if review:
                relative = Path(review).relative_to(root).as_posix()
                cell = f'<iframe title="{name}" src="{html.escape(relative, quote=True)}"></iframe>'
            else:
                cell = f'<p>{html.escape(str(row.get("error", row.get("status", "未运行"))))}</p>'
            cells.append(f'<section><h3>{name}</h3>{cell}</section>')
        body.append(f'<h2>{html.escape(phase + " / " + sid)}</h2><div class="pair">{"".join(cells)}</div>')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Qwen 标注对照</title>'
            '<style>body{font-family:system-ui;background:#101721;color:#eee;margin:24px}'
            '.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}iframe{width:100%;height:650px;border:0}'
            '@media(max-width:900px){.pair{grid-template-columns:1fr}}</style><h1>Qwen 标注对照</h1>'
            '<p>左侧旧标注，右侧语义双语标注。各样本使用相同源视频；结构通过不代表语义正确。</p>'
            + ''.join(body) + '</html>')
    (root / "comparison.html").write_text(page)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-manifests", type=Path, help="short/diagnostic/sustained 对应清单的 JSON")
    parser.add_argument("--caption-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, action="append", default=[])
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        spec = json.loads(args.worker.read_text())
        result = (prepare_input(spec, args.output) if spec.get("prepare_input")
                  else run_variant(spec, args.output))
        return 0 if result.get("status", "complete") == "complete" else 1
    if not args.phase_manifests or not args.caption_config or not 1 <= args.seconds <= 7200:
        parser.error("需要 phase-manifests、caption-config，seconds 必须为 1–7200")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    supervisor_deadline = float(os.environ.get("EGO_RUN_DEADLINE", started + args.seconds))
    # 用监督器原始开始时间计阶段预算，服务启动和此前等待不被抹掉。
    state_path = os.environ.get("EGO_CAPTION_GATE_STATE")
    if state_path:
        started = json.loads(Path(state_path).read_text())["started_at"]
    deadline = min(started + args.seconds, supervisor_deadline - 30)
    settings = json.loads(args.caption_config.read_text())
    base = settings.get("stages", {}).get("caption", settings)
    if not base.get("model_revision"):
        raise ValueError("实测必须固定 model_revision")
    phases = json.loads(args.phase_manifests.read_text())
    if set(phases) - set(PHASE_END_SECONDS):
        raise ValueError("未知实测阶段")
    indices = [str(path.resolve()) for directory in args.index_root for path in directory.rglob("index.json")]
    rows, preparations = [], []
    config_digest = digest(base)
    summary = {"kind": "embodied_caption_comparison", "started_at": started, "deadline": deadline,
               "budget_seconds": args.seconds, "source_version": source_version(), "config_digest": config_digest,
               "model_revision": base["model_revision"], "rows": rows, "preparations": preparations,
               "accuracy": None, "complete_pipeline_video_hours": 0}
    write_json(root / "base-caption-config.json", base)
    for phase, offset in PHASE_END_SECONDS.items():
        if phase not in phases:
            continue
        phase_deadline = min(deadline, started + offset)
        for session in read_sessions(phases[phase]):
            stem = phase + "-" + session.session_id
            input_root = root / (stem + "-input")
            prepared = subprocess_case({"prepare_input": True, "video_path": session.video_path,
                                        "index_candidates": indices}, input_root, phase_deadline)
            preparations.append({"phase": phase, "session_id": session.session_id, **prepared})
            for variant in ("legacy", "embodied_v2"):
                if prepared["status"] != "complete":
                    result = {"status": "not_started", "reason": "input_unavailable"}
                else:
                    cfg = {**base, "mode": variant, "decoder_threads": 4,
                           "max_tokens": 4096 if variant == "embodied_v2" else base.get("max_tokens", 2048)}
                    # 给后运行的候选保留至少一半剩余时间，避免基线耗尽整阶段。
                    variant_deadline = (time.time() + max(0, phase_deadline - time.time()) / 2
                                        if variant == "legacy" else phase_deadline)
                    result = subprocess_case({"input_root": str(input_root), "session_id": session.session_id,
                                              "variant": variant, "caption_config": cfg},
                                             root / (stem + "-" + variant), variant_deadline)
                rows.append({"phase": phase, "session_id": session.session_id, "variant": variant, **result})
                summary["wall_seconds"] = time.time() - started
                write_json(root / "benchmark.json", summary)
            comparison_page(root, rows)
    summary.update(finished_at=time.time(), wall_seconds=time.time() - started,
                   status="complete" if all(r["status"] == "complete" for r in rows) else "partial")
    write_json(root / "benchmark.json", summary)
    return 0  # 独立样本失败已记录，不把它误当服务崩溃重启。


if __name__ == "__main__":
    raise SystemExit(main())
