#!/usr/bin/env python3
"""准备长视频实验配方并记账；prepare/dry-run 不启动模型，run 必须显式调用。"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from ego_pipeline.config import load_config
from ego_pipeline.contracts import file_digest, read_sessions

STAGES = {"baseline": 30 * 60, "segment_sweep": 40 * 60, "execution_abba": 60 * 60,
          "long_run": 90 * 60, "report": 20 * 60}
TOTAL_SECONDS = 4 * 60 * 60
ABBA = ("abba_A1", "abba_B1", "abba_B2", "abba_A2")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _replace_argument(argv, option, value):
    if argv.count(option) != 1 or argv.index(option) + 1 >= len(argv):
        raise ValueError(f"driver template 必须包含一次 {option} 参数")
    result = argv.copy()
    result[result.index(option) + 1] = str(value)
    return result


def _command(spec, config_path, manifest_path, output_path, code):
    result = copy.deepcopy(spec)
    argv = result.get("argv")
    if not isinstance(argv, list) or not argv or any(not isinstance(x, str) for x in argv):
        raise ValueError("command.argv 必须是非空字符串数组")
    for option, value in (("--config", config_path), ("--manifest", manifest_path), ("--output", output_path)):
        argv = _replace_argument(argv, option, value)
    entries = [i for i, value in enumerate(argv) if Path(value).name == "run_throughput_pipeline.py"]
    if len(entries) != 1:
        raise ValueError("driver template 必须调用一次 run_throughput_pipeline.py")
    argv[entries[0]] = str(code / "scripts/run_throughput_pipeline.py")
    result["argv"] = argv
    result["cwd"] = str(code)
    result.setdefault("env", {})["PYTHONPATH"] = str(code / "src")
    return result


def _code_snapshot(code):
    code = Path(code)
    paths = list((code / "src/ego_pipeline").rglob("*.py"))
    if not paths:
        raise ValueError("code_root 缺少 ego_pipeline 源码")
    paths += [code / "scripts" / name for name in ("bounded_gpu_run.py", "overnight_benchmark.py",
                                                   "run_throughput_pipeline.py", "start_caption_vllm.sh",
                                                   "benchmark_long_video.py")]
    return {str(path): file_digest(path) for path in sorted(paths)}


def _check_frozen(root, plan):
    for relative, expected in plan["frozen_files"].items():
        if file_digest(Path(root) / relative) != expected:
            raise ValueError("冻结配方或清单已变化，拒绝复用实验身份")
    if _code_snapshot(plan["code_root"]) != plan["code_files"]:
        raise ValueError("冻结源码已变化，需重新准备独立实验")
    for path, expected in plan.get("source_files", {}).items():
        stat = Path(path).stat()
        if {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns} != expected:
            raise ValueError("源文件大小或修改时间已变化，拒绝复用输入身份")


def prepare(base, manifest, root, *, candidate=None, driver_template=None, service_template=None,
            code_root=None, python=None, cpu_budget=64, cpu_placement="balanced-numa", disable_thp=True,
            phase_manifests=None, dry_run=False):
    """冻结输入清单和独立配置；A/B 固定分段，长度扫描单独标为算法语义比较。"""
    if cpu_budget != 64 or type(cpu_budget) is not int:
        raise ValueError("本轮 cpu_budget 固定为 64")
    if cpu_placement not in ("first", "balanced-numa") or type(disable_thp) is not bool:
        raise ValueError("cpu_placement 必须为 first/balanced-numa，disable_thp 必须是布尔值")
    base, manifest, root = Path(base).resolve(), Path(manifest).resolve(), Path(root).resolve()
    if root.exists():
        raise FileExistsError("实验目录已经存在，不能覆盖旧预算或旧结果")
    code = Path(code_root or Path(__file__).parents[1]).resolve()
    interpreter = str(python or sys.executable)
    baseline = load_config(base)
    candidate_cfg = load_config(candidate) if candidate else copy.deepcopy(baseline)
    sessions = read_sessions(manifest)
    if not sessions:
        raise ValueError("实验清单不能为空")
    identities = [session.session_id for session in sessions]
    if len(set(identities)) != len(identities):
        raise ValueError("实验清单 session_id 不能重复")
    normalized_manifest = "".join(json.dumps(session.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
                                  for session in sessions)
    source_set_id = hashlib.sha256(normalized_manifest.encode()).hexdigest()
    selection = _read(phase_manifests) if isinstance(phase_manifests, (str, Path)) else phase_manifests or {}
    if not isinstance(selection, dict) or set(selection) - (set(STAGES) - {"report"}):
        raise ValueError("phase_manifests 只接受 baseline/segment_sweep/execution_abba/long_run 清单映射")
    selected_manifests, manifest_files, selected_sessions = {}, {}, sessions.copy()
    selection_parent = Path(phase_manifests).resolve().parent if isinstance(phase_manifests, (str, Path)) else Path.cwd()
    for phase in set(STAGES) - {"report"}:
        if phase in selection:
            path = Path(selection[phase]).expanduser()
            path = path if path.is_absolute() else selection_parent / path
            phase_sessions = read_sessions(path)
            selected_sessions.extend(phase_sessions)
            content = "".join(json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for s in phase_sessions)
            relative = f"manifests/{phase}.jsonl"
            manifest_files[relative] = content
        else:
            phase_sessions, content, relative = sessions, normalized_manifest, "manifest.jsonl"
        selected_manifests[phase] = {"path": str(root / relative), "sessions": len(phase_sessions),
                                     "input_manifest_id": hashlib.sha256(content.encode()).hexdigest(),
                                     "uses_default_manifest": phase not in selection}
    template = _read(driver_template) if driver_template else {
        "argv": [interpreter, str(code / "scripts/run_throughput_pipeline.py"), "--config", "{config}",
                 "--manifest", "{manifest}", "--output", "{output}"],
        "cwd": str(code), "env": {"PYTHONPATH": str(code / "src")}, "cpu_budget": cpu_budget,
    }
    if template.get("cpu_budget", cpu_budget) != cpu_budget:
        raise ValueError("driver template CPU 预算与实验不一致")
    service = _read(service_template) if service_template else None
    if service and service.get("cpu_budget", cpu_budget) != cpu_budget:
        raise ValueError("service template CPU 预算与实验不一致")
    files, recipes = {}, {}
    definitions = [("baseline", "baseline", None, "A")]
    definitions += [(f"segment_{length}", "segment_sweep", length, "A") for length in (60, 120, 300)]
    definitions += [(name, "execution_abba", 120, name[5]) for name in ABBA]
    definitions += [("long_run_120", "long_run", 120, "B")]
    for name, phase, length, variant in definitions:
        run_root = root / "runs" / name
        cfg = copy.deepcopy(candidate_cfg if variant == "B" else baseline)
        cfg.update(scheduler="streaming", task_store_root=None, cache_dir=str(run_root / "video-cache"))
        # 独立任务产物，避免 A/B 从上一轮的成功结果中读缓存。
        cfg["ray_temp_dir"] = "/tmp/elv-" + _hash(str(run_root))[:12]
        cfg["long_video"].update(enabled=length is not None, target_s=length or 120, max_s=300,
                                 hand_chunk_s=15, max_split_depth=2)
        cfg["streaming"].update(deadline_epoch=None, admission_deadline_epoch=None,
                                 deadline_after_s=None, stop_admission_after_s=None)
        # 不改阈值/模型精度；B 的模型配置必须由调用方提供，不能自动推断优化。
        if length is not None:
            cfg["long_video"]["motion_precheck"] = {"enabled": True}
        config_path = run_root / "pipeline-config.json"
        phase_manifest = selected_manifests[phase]
        command = _command(template, config_path, phase_manifest["path"], run_root / "output", code)
        command["cpu_budget"] = cpu_budget
        mutable_environment = {"TMPDIR": run_root / "tmp", "YOLO_CONFIG_DIR": run_root / "yolo",
                               "MPLCONFIGDIR": run_root / "mpl", "EGO_MODEL_LOAD_GATE_DIR": run_root / "load-gates"}
        for stage in cfg["stages"].values():
            if stage.get("backend") in {"resident_command", "command"}:
                stage.setdefault("env", {})["PYTHONPATH"] = str(code / "src")
                argv = stage.get("argv", [])
                if "-m" not in argv or argv[argv.index("-m") + 1:argv.index("-m") + 2] != ["ego_pipeline.backends.bridge"]:
                    raise ValueError("模型命令必须通过 ego_pipeline.backends.bridge 模块执行，避免引用旧源码")
            if "env" in stage:
                for key, path in mutable_environment.items():
                    if key in stage["env"]:
                        stage["env"][key] = str(path)
            bridge = stage.get("model_assets", {}).get("bridge_config")
            if bridge:
                original_bridge = Path(bridge).resolve()
                bridge_config = _read(original_bridge)
                if not isinstance(bridge_config, dict):
                    raise ValueError("bridge_config 必须是 JSON 对象")
                if "load_gate_dir" in bridge_config:
                    bridge_config["load_gate_dir"] = str(run_root / "load-gates")
                frozen_bridge = run_root / "models" / (_hash(str(original_bridge))[:16] + ".json")
                files[str(frozen_bridge.relative_to(root))] = bridge_config
                stage["model_assets"]["bridge_config"] = str(frozen_bridge)
                stage.pop("asset_fingerprints", None)
                if "argv" in stage:
                    stage["argv"] = [str(frozen_bridge) if value == bridge else value for value in stage["argv"]]
            if "load_gate_dir" in stage:
                stage["load_gate_dir"] = str(run_root / "load-gates")
        for key, path in mutable_environment.items():
            if key in command.setdefault("env", {}):
                command["env"][key] = str(path)
        cfg["resident_policy"]["load_gate_dir"] = str(run_root / "load-gates")
        files[str(config_path.relative_to(root))] = cfg
        files[str((run_root / "command.json").relative_to(root))] = command
        if service:
            own_service = copy.deepcopy(service)
            argv = own_service.get("argv", [])
            entries = [i for i, value in enumerate(argv) if Path(value).name == "start_caption_vllm.sh"]
            if len(entries) != 1:
                raise ValueError("service template 必须调用一次 start_caption_vllm.sh")
            argv[entries[0]] = str(code / "scripts/start_caption_vllm.sh")
            own_service["cwd"] = str(code)
            service_env = own_service.setdefault("env", {})
            service_env["PYTHONPATH"] = str(code / "src")
            for key, path in mutable_environment.items():
                if key in service_env:
                    service_env[key] = str(path)
            temporary_root = service_env.get("CAPTION_LOCAL_ROOT", "/mnt/data") if service_env.get("CAPTION_LOCAL_ONLY") == "1" else "/tmp"
            service_env["CAPTION_TMPDIR"] = str(Path(temporary_root) / ("elvc-" + _hash(str(run_root))[:12]))
            files[str((run_root / "service-command.json").relative_to(root))] = own_service
        recipes[name] = {"stage": phase, "variant": variant, "target_s": length,
                         "max_run_s": STAGES[phase] // (3 if phase == "segment_sweep" else 4 if phase == "execution_abba" else 1),
                         "comparison": "fixed_partition_execution" if name in ABBA else "partition_semantics",
                         "source_set_id": phase_manifest["input_manifest_id"],
                         "manifest": phase_manifest["path"],
                         "partition_id": _hash({"manifest": phase_manifest["input_manifest_id"], "target_s": length,
                                                "max_s": 300, "max_split_depth": 2}),
                         "run_root": str(run_root), "command_json": str(run_root / "command.json"),
                         "service_command_json": str(run_root / "service-command.json") if service else None}
    source_files = {}
    for session in selected_sessions:
        for key, value in session.to_dict().items():
            if key.endswith("_path") and value is not None:
                stat = Path(value).stat()
                source_files[value] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    code_files = _code_snapshot(code)
    plan = {"version": "ego.long_video_experiment.v1", "gpu_calls": 0, "recipes": recipes,
            "source_set_id": source_set_id, "manifest_sessions": len(sessions), "abba_order": list(ABBA),
            "phase_manifests": selected_manifests,
            "stage_budget_s": dict(STAGES), "total_budget_s": TOTAL_SECONDS,
            "base_sha256": file_digest(base), "candidate_sha256": file_digest(candidate) if candidate else None,
            "candidate_is_control": candidate is None or candidate_cfg == baseline, "cpu_budget": cpu_budget, "python": interpreter,
            "cpu_placement": cpu_placement, "disable_thp": disable_thp,
            "source_files": source_files, "code_files": code_files, "code_tree_sha256": _hash(code_files),
            "code_root": str(code), "bounded_supervisor": str(code / "scripts/bounded_gpu_run.py"),
            "quality_claim": "分段长度改变属于算法语义比较；只有固定分段 ABBA 可评估执行加速。",
            "input_policy": "源可直接引用可读的 EFS 路径；prepare 仅校验清单/stat，不预拷贝。运行时本地缓存的复制和校验计入总耗时。",
            "completion_policy": "限时观察不保证整清单完成；基线30分钟、长度扫描每轮800秒、ABBA每轮900秒、长跑90分钟。截止或部分完成不晋级。",
            "selection_guidance": "默认所有阶段共用输入；可用 phase_manifests 选较小诊断/ABBA清单和长跑清单。长度扫描三轮同清单，ABBA四轮同清单；不自动裁片或放宽预算。",
            "automation_limit": "prepare 不启动作业；每次 run 需显式调用。root 应放节点本地盘，源视频只要求可读，不要求预先复制。"}
    if dry_run:
        return plan
    root.mkdir(parents=True, exist_ok=False)
    # 原清单中的相对路径在新目录下会变义，冻结成已解析的绝对源路径。
    (root / "manifest.jsonl").write_text(normalized_manifest)
    for relative, content in manifest_files.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content)
    for relative, value in files.items():
        _write(root / relative, value)
    for row in recipes.values():
        for name in ("tmp", "yolo", "mpl", "load-gates"):
            (Path(row["run_root"]) / name).mkdir(exist_ok=True)
    plan["frozen_files"] = {relative: file_digest(root / relative) for relative in files}
    plan["frozen_files"]["manifest.jsonl"] = file_digest(root / "manifest.jsonl")
    plan["frozen_files"].update({relative: file_digest(root / relative) for relative in manifest_files})
    _write(root / "plan.json", plan)
    _write(root / "budget.json", {"total_budget_s": TOTAL_SECONDS, "stage_budget_s": dict(STAGES),
                                  "started_at": None, "deadline": None, "attempts": [], "active": None})
    return plan


@contextmanager
def _budget(root):
    root = Path(root)
    with (root / ".budget.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        budget = _read(root / "budget.json")
        yield budget
        _write(root / "budget.json", budget)


def gpu_is_idle():
    """首版只接受整机无 compute 进程；不按用户名或宽松 PID 白名单放行。"""
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    if result.stdout.strip():
        raise RuntimeError("GPU 有 compute 进程，拒绝启动；不停止、不接管其他作业")


def reserve(root, recipe, *, clock=time.time, idle_check=gpu_is_idle):
    """预留一次运行，首次预留启动不可重置的四小时墙钟；尚不启动进程。"""
    root = Path(root).resolve()
    plan = _read(root / "plan.json")
    if recipe not in plan["recipes"]:
        raise ValueError("未知实验配方")
    _check_frozen(root, plan)
    row = plan["recipes"][recipe]
    with _budget(root) as budget:
        if budget["active"] is not None:
            raise RuntimeError("已有未收口运行，先记录完成或失败；不能重置计时")
        if any(a["recipe"] == recipe for a in budget["attempts"]):
            raise ValueError("配方已经执行或预留；失败也保留，不允许覆盖后只挑成功结果")
        if recipe in ABBA:
            used = [a["recipe"] for a in budget["attempts"] if a["recipe"] in ABBA]
            if used != list(ABBA[:len(used)]) or recipe != ABBA[len(used)]:
                raise ValueError("固定分段执行实验必须按 A1/B1/B2/A2 顺序")
        idle_check()
        now = float(clock())
        if budget["started_at"] is None:
            budget.update(started_at=now, deadline=now + TOTAL_SECONDS)
        spent = sum(a.get("elapsed_s", 0) for a in budget["attempts"] if a["stage"] == row["stage"])
        remaining = min(budget["deadline"] - STAGES["report"] - now,
                        STAGES[row["stage"]] - spent, row["max_run_s"])
        if remaining < 31:
            raise RuntimeError("总预算或阶段预算已用完（保留30秒清理余量）")
        attempt = {"recipe": recipe, "stage": row["stage"], "reserved_at": now,
                   "deadline": now + remaining, "status": "reserved", "elapsed_s": 0}
        budget["attempts"].append(attempt)
        budget["active"] = recipe
        return {**attempt, "absolute_suite_deadline": budget["deadline"],
                "run_argv": [plan["python"], str(Path(plan["code_root"]) / "scripts/benchmark_long_video.py"), "run", "--root", str(root),
                             "--recipe", recipe],
                "note": "尚未启动；run 会再次检查空闲并按剩余绝对预算调用 bounded_gpu_run。"}


def record(root, recipe, *, clock=time.time, startup_error=None):
    """按监督器记录收口；失败、等待、服务启动和清理时间都计入，绝不只算成功算子。"""
    root = Path(root).resolve()
    plan = _read(root / "plan.json")
    state_path = Path(plan["recipes"][recipe]["run_root"]) / "supervisor" / "state.json"
    state = _read(state_path) if state_path.exists() else None
    if state is not None and ("finished_at" not in state or not state.get("owned_processes_stopped")):
        raise RuntimeError("监督器还未完成或自有进程未确认退出，不能收口预算")
    if state is None and startup_error is None:
        raise ValueError("缺少监督器完成记录；未启动失败需显式提供 startup_error")
    with _budget(root) as budget:
        if budget["active"] != recipe:
            raise ValueError("只能收口当前 active 配方")
        attempt = budget["attempts"][-1]
        now = float(clock())
        if now < attempt["reserved_at"]:
            raise RuntimeError("墙钟倒退，拒绝低估实验成本")
        success = bool(state and state.get("returncode") == 0 and state.get("owned_processes_stopped"))
        attempt.update(status="completed" if success else "failed", finished_at=now,
                       elapsed_s=now - attempt["reserved_at"], startup_error=startup_error,
                       supervisor_state=str(state_path) if state else None,
                       total_cost_policy="reservation_to_cleanup_includes_failures",
                       over_budget=now > attempt["deadline"] or now > budget["deadline"])
        budget["active"] = None
        return copy.deepcopy(attempt)


def run(root, recipe, *, clock=time.time, idle_check=gpu_is_idle, supervisor=None):
    """只在显式调用时运行；复用现有监督器的进程归属、采样、清理和截止机制。"""
    root = Path(root).resolve()
    plan = _read(root / "plan.json")
    if Path(__file__).resolve() != Path(plan["code_root"]) / "scripts/benchmark_long_video.py":
        raise ValueError("请使用 code_root/scripts/benchmark_long_video.py 运行，避免导入旧监督器")
    budget = _read(root / "budget.json")
    if budget["active"] is None:
        reserve(root, recipe, clock=clock, idle_check=idle_check)
    elif budget["active"] != recipe:
        raise RuntimeError("另一个配方仍在运行")
    # 全程持有运行锁，防止两个 run 命令复用同一份预留。
    with (root / ".run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = _read(root / "budget.json")
        attempt = budget["attempts"][-1]
        row = plan["recipes"][recipe]
        try:
            idle_check()
            _check_frozen(root, plan)
            seconds = math.floor(min(attempt["deadline"], budget["deadline"]) - clock()) - 30
            if seconds < 1:
                raise RuntimeError("实验剩余时间不足，拒绝启动")
            args = SimpleNamespace(run_root=str(Path(row["run_root"]) / "supervisor"),
                                   command_json=row["command_json"], service_command_json=row["service_command_json"],
                                   health_url="http://127.0.0.1:8000/health", seconds=min(seconds, 7200),
                                   cpu_budget=plan["cpu_budget"], cpu_placement=plan["cpu_placement"],
                                   disable_thp=plan["disable_thp"],
                                   drain_seconds=min(60, seconds // 4), resource_log=None,
                                   caption_startup_timeout_s=min(480, seconds))
            if supervisor is None:
                from bounded_gpu_run import supervise

                supervisor = supervise
            result = supervisor(args)
        except BaseException as exc:
            record(root, recipe, clock=clock, startup_error=f"{type(exc).__name__}: {exc}")
            raise
        record(root, recipe, clock=clock)
        return result


def evaluate_abba(rows):
    """只对同源、固定分段、质量过关且成本完整的 ABBA 给晋级建议。"""
    if len(rows) != 4 or [r.get("recipe") for r in rows] != list(ABBA):
        raise ValueError("需要按 A1/B1/B2/A2 排列的四条记录")
    reasons = []
    for field in ("source_set_id", "partition_id"):
        if not rows[0].get(field) or len({r.get(field) for r in rows}) != 1:
            reasons.append(f"{field}_mismatch")
    for row in rows:
        if row.get("candidate_is_control"):
            reasons.append("candidate_is_control")
        if any(row.get(key) is not True for key in ("complete", "quality_passed", "all_costs_included")):
            reasons.append("incomplete_failed_quality_or_cost_evidence")
        for key in ("completed_video_seconds", "total_wall_seconds"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                reasons.append("invalid_timing_or_completed_duration")
    if reasons:
        return {"promote": False, "reasons": sorted(set(reasons)), "comparison": "fixed_partition_execution"}
    if any(not math.isclose(row["completed_video_seconds"], rows[0]["completed_video_seconds"],
                            rel_tol=0, abs_tol=1e-9) for row in rows[1:]):
        return {"promote": False, "reasons": ["completed_workload_mismatch"],
                "comparison": "fixed_partition_execution"}
    rates = [r["completed_video_seconds"] / r["total_wall_seconds"] for r in rows]
    wall = [r["total_wall_seconds"] for r in rows]
    a, b = [wall[0], wall[3]], [wall[1], wall[2]]
    paired = [1 - b[0] / a[0], 1 - b[1] / a[1]]
    gain = 1 - statistics.median(b) / statistics.median(a)
    spread = abs(a[0] - a[1]) / statistics.median(a)
    if gain < 0.05:
        reasons.append("median_wall_reduction_below_5_percent")
    if min(paired) <= 0:
        reasons.append("paired_wall_reductions_not_both_positive")
    if gain <= spread:
        reasons.append("reduction_not_above_a_wall_repeat_spread")
    return {"promote": not reasons, "reasons": reasons, "paired_wall_time_reductions": paired,
            "median_wall_time_reduction": gain, "a_wall_time_repeat_spread": spread,
            "throughput_video_hours_per_wall_hour": rates, "comparison": "fixed_partition_execution"}


def evaluate_experiment(root, metrics):
    """把质量/覆盖报告接到持久账本；测得墙钟不得小于完整预留到清理成本。"""
    root = Path(root)
    plan, budget = _read(root / "plan.json"), _read(root / "budget.json")
    values = {row["recipe"]: copy.deepcopy(row) for row in metrics}
    attempts = {row["recipe"]: row for row in budget["attempts"]}
    rows = []
    for name in ABBA:
        row = values.get(name, {"recipe": name})
        attempt = attempts.get(name)
        recipe = plan["recipes"][name]
        # partition_id 必须来自实际完成区间；不要用计划身份覆盖自适应拆分的差异。
        row["input_manifest_id"] = recipe["source_set_id"]
        row["candidate_is_control"] = plan["candidate_is_control"]
        row["all_costs_included"] = attempt is not None and attempt.get("status") in {"completed", "failed"}
        row["complete"] = bool(row.get("complete") is True and attempt and attempt["status"] == "completed"
                               and not attempt.get("over_budget"))
        if attempt:
            reported = row.get("total_wall_seconds", 0)
            if not isinstance(reported, (int, float)) or isinstance(reported, bool) or not math.isfinite(reported):
                reported = 0
            row["total_wall_seconds"] = max(reported, attempt["elapsed_s"])
        rows.append(row)
    return {**evaluate_abba(rows), "costed_rows": rows,
            "all_attempt_seconds": sum(a.get("elapsed_s", 0) for a in budget["attempts"]),
            "failed_attempt_seconds": sum(a.get("elapsed_s", 0) for a in budget["attempts"]
                                          if a["status"] == "failed"),
            "suite_started_at": budget["started_at"], "suite_deadline": budget["deadline"],
            "active": budget["active"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prepare_parser = sub.add_parser("prepare")
    for name in ("base", "manifest", "root"):
        prepare_parser.add_argument("--" + name, required=True, type=Path)
    for name in ("candidate", "driver-template", "service-template", "code-root", "phase-manifests"):
        prepare_parser.add_argument("--" + name, type=Path)
    prepare_parser.add_argument("--python")
    prepare_parser.add_argument("--cpu-budget", type=int, choices=(64,), default=64)
    prepare_parser.add_argument("--cpu-placement", choices=("first", "balanced-numa"), default="balanced-numa")
    prepare_parser.add_argument("--inherit-thp", dest="disable_thp", action="store_false", default=True)
    prepare_parser.add_argument("--dry-run", action="store_true")
    for mode in ("reserve", "run", "record"):
        child = sub.add_parser(mode)
        child.add_argument("--root", required=True, type=Path)
        child.add_argument("--recipe", required=True)
        if mode == "record":
            child.add_argument("--startup-error")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--results", required=True, type=Path)
    evaluation.add_argument("--root", required=True, type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    result = evaluate_experiment(args["root"], _read(args["results"])) if mode == "evaluate" else globals()[mode](**args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
