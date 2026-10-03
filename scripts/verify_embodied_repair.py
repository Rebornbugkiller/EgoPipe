"""修复版候选复测：默认只核验/准备，执行必须置于有身份和截止时间的监督器内。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ego_pipeline.attempt_budget import new_attempt_budget
from ego_pipeline.caption import VLLMCaptioner, merge_captions
from ego_pipeline.config import load_config, source_version
from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.review import create_caption_review
from ego_pipeline.store import artifact, write_json
from ego_pipeline.streaming import make_task, run_lock

_spec = importlib.util.spec_from_file_location(
    "_repair_benchmark", Path(__file__).with_name("benchmark_embodied_caption.py"))
benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark)
PHASES = ("short", "diagnostic", "sustained")
PHASE_FRACTIONS = {"short": 0.25, "diagnostic": 0.60, "sustained": 1.0}


def script_versions():
    """实验驱动代码单独留证，不把它混进生产任务缓存身份。"""
    paths = [Path(__file__).resolve(), Path(benchmark.__file__).resolve()]
    return {path.name: file_digest(path) for path in paths}


def verified_input(directory):
    """完整核验源文件和索引，只复用已有索引，绝不偷偷重新解码。"""
    directory = Path(directory).resolve()
    info = json.loads((directory / "input.json").read_text())
    index_path = directory / "index.json"
    index = json.loads(index_path.read_text())
    video = Path(info["video_path"]).resolve()
    if (not video.samefile(index["video_path"])
            or file_digest(video) != info["source_sha256"]
            or file_digest(index_path) != info["index_sha256"]):
        raise ValueError(f"输入或索引哈希不匹配：{directory}")
    return {**info, "input_root": str(directory), "video_path": str(video)}


def prepare(prior_results, caption_config, output):
    settings = json.loads(Path(caption_config).read_text())
    cfg = settings.get("stages", {}).get("caption", settings)
    if cfg.get("mode") != "embodied_v2" or not cfg.get("model_revision"):
        raise ValueError("复测必须显式 embodied_v2，且固定 model_revision")
    samples = []
    for phase in PHASES:
        for path in sorted(Path(prior_results).glob(f"{phase}-*-input")):
            info = verified_input(path)
            samples.append({"phase": phase, "session_id": path.name[len(phase) + 1:-6], **info})
    if not samples:
        raise ValueError("未找到首轮已验证 input/index，prepare 不会解码替代数据")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"kind": "embodied_repair_candidate_only", "prepared_at": time.time(),
                "source_version": source_version(), "script_sha256": script_versions(), "caption_config": cfg,
                "config_digest": digest(cfg), "samples": samples, "accuracy": None,
                "policy": "同修复版 store 恢复；不复用首轮提示词不同的 plan 或动作结果"}
    write_json(output / "prepared.json", manifest)
    return manifest


def supervisor_budget(saved=None):
    """没有外层预算和匹配身份就拒绝执行；重新进入不能刷新期限。"""
    try:
        state_path = Path(os.environ["EGO_CAPTION_GATE_STATE"])
        expected = os.environ["EGO_CAPTION_GATE_ROUND_ID"]
        run_deadline = float(os.environ["EGO_RUN_DEADLINE"])
        gate_deadline = float(os.environ["EGO_CAPTION_GATE_DEADLINE"])
        state = json.loads(state_path.read_text())
        started = float(state["started_at"])
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise ValueError("execute 需要外层 EGO_RUN_DEADLINE 和完整 caption gate 身份") from exc
    if (not state_path.is_absolute() or not expected or state.get("round_id") != expected
            or state.get("deadline") != run_deadline
            or state.get("caption_gate_deadline") != gate_deadline
            or state.get("status") not in {"starting", "running"}
            or not all(math.isfinite(x) for x in (started, run_deadline, gate_deadline))
            or not started < gate_deadline <= run_deadline):
        raise ValueError("监督器身份、截止或运行状态不匹配")
    value = {"round_id": expected, "started_at": started, "deadline": gate_deadline,
             "run_deadline": run_deadline, "gate_state": str(state_path)}
    if saved is not None and value != saved:
        raise ValueError("恢复必须沿用原监督器身份与截止；不能重置总预算")
    if time.time() >= gate_deadline:
        raise TimeoutError("修复版复测已到原始截止时间")
    return value


def all_costs(case_root):
    values = [benchmark.request_costs(path) for path in sorted((Path(case_root) / "workers").glob("*"))]
    keys = ("requests", "http_seconds", "inflight_seconds_observed", "frames", "requests_without_usage",
            "truncated_responses", "invalid_json_responses", "illegal_skill_segments", "unfinished_http_records")
    total = {key: sum(value[key] for value in values) for key in keys}
    total["http_seconds_is_lower_bound"] = any(v["http_seconds_is_lower_bound"] for v in values)
    usage = [v["token_usage"] for v in values if v["token_usage"] is not None]
    total["token_usage"] = ({key: sum(u[key] for u in usage if u[key] is not None)
                             if any(u[key] is not None for u in usage) else None
                             for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
                            if usage else None)
    return total


def materialize_partial(case_root, spec):
    """进程被截止终止后，也能从成功提交点汇总已完成动作；不发模型请求。"""
    rows = []
    for progress in sorted((case_root / "workers").glob("*/progress.json")):
        rows.extend(json.loads(progress.read_text()).get("rows", []))
    paths = {artifact(row, "captions") for row in rows
             if row.get("stage", row.get("task", {}).get("stage")) == "caption"
             and row.get("status") == "succeeded"}
    if not paths:
        return {}
    captions = merge_captions(sorted(paths), case_root / "partial-captions.json", source_id=spec["session_id"])
    index = json.loads((Path(spec["input_root"]) / "index.json").read_text())
    return {"partial_captions_path": captions,
            "partial_audit": benchmark.audit_caption(json.loads(Path(captions).read_text()),
                                                       index["start_s"], index["end_s"])}


def run_worker(spec, worker_root):
    budget = supervisor_budget(spec["budget"])
    deadline = spec["deadline_epoch"]
    if (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline) or deadline > budget["deadline"]):
        raise ValueError("worker 阶段截止不能超过原监督器截止")
    if time.time() >= deadline:
        raise TimeoutError("worker 启动前已到当前阶段截止")
    if source_version() != spec["source_version"]:
        raise ValueError("准备后源码变化，请在新目录重新 prepare，不能污染恢复缓存")
    worker_root = Path(worker_root)
    worker_root.mkdir(parents=True, exist_ok=False)
    case_root = Path(spec["case_root"])
    info = verified_input(spec["input_root"])
    index_path = Path(spec["input_root"]) / "index.json"
    index = json.loads(index_path.read_text())
    config = load_config()
    config.update(task_key_version=2, max_retries=1, retry_backoff_s=1, _run_root=str(case_root))
    config["stages"]["caption"] = {**config["stages"]["caption"], **spec["caption_config"]}
    session = {"session_id": spec["session_id"], "video_path": info["video_path"]}
    current = {"session": session, "fingerprints": {"video_path": info["source_sha256"]},
               "index": index, "index_path": str(index_path),
               "upstream": {"index": info["index_sha256"]}, "caption_paths": []}
    runner = OperatorRunner(str(case_root / "store"), config)
    budgets_path = case_root / "attempt-budgets.json"
    budgets = json.loads(budgets_path.read_text()) if budgets_path.exists() else {}
    checkpoint_path = case_root / "recovery-checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else None
    if checkpoint and (checkpoint["source_version"] != spec["source_version"]
                       or checkpoint["config_digest"] != digest(spec["caption_config"])):
        runner.close()
        raise ValueError("恢复 checkpoint 的源码或配置不同，不能混用")
    expected = checkpoint["succeeded_task_keys"] if checkpoint else []
    checked, rows, succeeded = [], [], []
    audit = benchmark.RequestAudit(worker_root / "http")
    original = VLLMCaptioner._open_request
    VLLMCaptioner._open_request = audit.wrap(original)
    began = time.monotonic()
    report = {"session_id": spec["session_id"], "status": "running", "worker_id": worker_root.name,
              "started_at": time.time(), "synthetic": False, "recovery_expected_keys": expected,
              "script_sha256": script_versions()}
    write_json(worker_root / "result.json", report)

    def execute(stage, extra=None, allow_failure=False):
        if time.time() >= spec["deadline_epoch"]:
            raise TimeoutError("已到当前阶段原始截止，停止新增任务")
        task = make_task(session["session_id"], stage, current, config, spec["source_version"], extra)
        if task.key not in budgets:
            budgets[task.key] = new_attempt_budget(runner.store, task, 2)
            write_json(budgets_path, budgets)
        before = audit.number
        result = runner.run(task.to_dict(), attempt_budget=budgets[task.key])
        rows.append(result)
        write_json(worker_root / "progress.json", {"rows": rows, "wall_seconds": time.monotonic() - began})
        if task.key in expected:
            passed = result.get("cached") is True and audit.number == before
            checked.append({"task_key": task.key, "stage": stage, "cached": result.get("cached"),
                            "new_http_requests": audit.number - before, "passed": passed})
            if not passed:
                raise RuntimeError("恢复检查失败：已成功任务被重新推理")
        if result["status"] == "succeeded":
            succeeded.append(task.key)
        elif not allow_failure:
            raise RuntimeError(f"{stage}: {result.get('error_type')}: {result.get('error')}")
        return task, result

    try:
        task, result = execute("caption_plan")
        current["caption_plan_path"] = artifact(result, "caption_plan")
        current["upstream"]["caption_plan"] = task.key
        windows = json.loads(Path(current["caption_plan_path"]).read_text())["windows"]
        failed, completed = [], 0
        for window in windows:
            task, result = execute("caption", {"window": window, "frame_start": window["frame_start"],
                                                "frame_end": window["frame_end"]}, allow_failure=True)
            if result["status"] != "succeeded":
                failed.append(window["window_id"])
                continue
            current["caption_paths"].append(artifact(result, "captions"))
            current["upstream"]["caption_" + window["window_id"]] = task.key
            completed += 1
            if spec.get("controlled_stop") and not expected and completed == 2 and completed < len(windows):
                write_json(checkpoint_path, {"succeeded_task_keys": succeeded, "worker_id": worker_root.name,
                    "completed_windows": completed, "reason": "第二个成功动作窗后正常退出；未杀模型进程",
                    "source_version": spec["source_version"], "config_digest": digest(spec["caption_config"])})
                report.update(status="controlled_interrupt", stop_kind="clean_checkpoint", completed_windows=completed)
                return report
        report["failed_windows"] = failed
        if failed:
            report["status"] = "partial" if current["caption_paths"] else "failed"
        else:
            _, result = execute("caption_export")
            captions = artifact(result, "captions")
            report.update(status="complete", captions_path=captions, tasks_path=artifact(result, "tasks"),
                audit=benchmark.audit_caption(json.loads(Path(captions).read_text()), index["start_s"], index["end_s"]),
                review=create_caption_review(session["video_path"], captions, worker_root / "review", video_index=index))
        if set(expected) != {row["task_key"] for row in checked}:
            raise RuntimeError("恢复检查未覆盖原先所有成功任务")
    except Exception as exc:
        report.update(status="partial" if current["caption_paths"] else "failed",
                      error_type=type(exc).__name__, error=str(exc))
    finally:
        VLLMCaptioner._open_request = original
        runner.close()
        report.update(wall_seconds=time.monotonic() - began, stage_records=rows,
                      recovery_checks=checked, costs=benchmark.request_costs(worker_root))
        write_json(worker_root / "result.json", report)
    return report


def launch_worker(spec, worker_root):
    spec_path = worker_root.with_suffix(".spec.json")
    write_json(spec_path, spec)
    remaining = spec["deadline_epoch"] - time.time()
    if remaining <= 0:
        return {"status": "not_started", "reason": "phase_deadline"}
    with worker_root.with_suffix(".log").open("w") as log:
        try:
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(spec_path),
                "--output", str(worker_root)], stdout=log, stderr=subprocess.STDOUT, timeout=remaining, check=False)
        except subprocess.TimeoutExpired:
            costs = benchmark.request_costs(worker_root)
            result = {"status": "deadline", "costs": costs,
                      "service_request_completion_unknown": bool(costs["unfinished_http_records"]),
                      "unfinished_http_policy": "保留未完成 HTTP 原记录；服务端是否完成未知"}
            worker_root.mkdir(parents=True, exist_ok=True)
            write_json(worker_root / "parent-outcome.json", result)
            return result
    result_path = worker_root / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    return {"status": "failed", "returncode": process.returncode, "reason": "worker 没有写入结果"}


def execute_prepared(output):
    output = Path(output).resolve()
    manifest = json.loads((output / "prepared.json").read_text())
    if manifest["source_version"] != source_version() or manifest["config_digest"] != digest(manifest["caption_config"]):
        raise ValueError("源码或配置和 prepare 不一致，请使用新输出目录")
    if manifest["script_sha256"] != script_versions():
        raise ValueError("复测驱动代码和 prepare 不一致，请使用新输出目录")
    counts = {phase: sum(s["phase"] == phase for s in manifest["samples"]) for phase in PHASES}
    if counts != {"short": 12, "diagnostic": 1, "sustained": 1}:
        raise ValueError(f"完整复测要求 12 短片 + 10/30 分钟各1条，当前 {counts}")
    budget_path = output / "execution-budget.json"
    budget = supervisor_budget(json.loads(budget_path.read_text()) if budget_path.exists() else None)
    write_json(budget_path, budget)
    summary = {"kind": manifest["kind"], "budget": budget, "source_version": manifest["source_version"],
               "config_digest": manifest["config_digest"], "script_sha256": script_versions(),
               "rows": [], "accuracy": None,
               "note": "恢复缓存核验单独计数，不视为重新推理质量通过；不重跑旧基线"}
    with run_lock(output):
        for sample in manifest["samples"]:
            case_root = output / (sample["phase"] + "-" + sample["session_id"])
            case_root.mkdir(exist_ok=True)
            (case_root / "workers").mkdir(exist_ok=True)
            phase_deadline = budget["started_at"] + (budget["deadline"] - budget["started_at"]) * PHASE_FRACTIONS[sample["phase"]]
            spec = {**sample, "case_root": str(case_root), "budget": budget,
                    "source_version": manifest["source_version"], "caption_config": manifest["caption_config"],
                    "deadline_epoch": phase_deadline, "controlled_stop": sample["phase"] != "short"}
            # 完成样本也不重做；其证据保留在原worker中。
            previous = json.loads((case_root / "result.json").read_text()) if (case_root / "result.json").exists() else None
            if previous and previous["status"] == "complete":
                result = previous
            else:
                attempts = []
                for _ in range(2):
                    worker_root = case_root / "workers" / (str(time.time_ns()) + "-" + uuid.uuid4().hex[:8])
                    result = launch_worker(spec, worker_root)
                    attempts.append({"worker_root": str(worker_root), **result})
                    if result["status"] != "controlled_interrupt":
                        break
                    spec["controlled_stop"] = False
                result = {**result, "attempts_this_invocation": attempts}
            if result["status"] != "complete":
                try:
                    result.update(materialize_partial(case_root, spec))
                except Exception as exc:
                    result["partial_merge_error"] = f"{type(exc).__name__}: {exc}"
            result.update(phase=sample["phase"], session_id=sample["session_id"], costs=all_costs(case_root))
            write_json(case_root / "result.json", result)
            summary["rows"].append(result)
            write_json(output / "verification.json", summary)
        summary.update(finished_at=time.time(), status="complete" if all(r["status"] == "complete" for r in summary["rows"]) else "partial")
        write_json(output / "verification.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-results", type=Path)
    parser.add_argument("--caption-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="仅在外层有界监督器中执行候选推理")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        result = run_worker(json.loads(args.worker.read_text()), args.output)
        return 0 if result["status"] in {"complete", "controlled_interrupt"} else 1
    elif args.execute:
        result = execute_prepared(args.output)
        return 0 if result["status"] == "complete" else 1
    elif args.prior_results and args.caption_config:
        prepare(args.prior_results, args.caption_config, args.output)
    else:
        parser.error("默认 prepare 需要 --prior-results 和 --caption-config；执行需要 --execute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
