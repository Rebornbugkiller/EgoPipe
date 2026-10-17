#!/usr/bin/env python3
"""核验单机/双机试验账本，只导出不含源路径与逐样本清单的聚合报告。"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from ego_pipeline.contracts import Task, file_digest

STAGES = {"index", "calibration", "camera", "hands", "hand_temporal", "export"}
MODEL_STAGES = {"calibration", "camera", "hands"}
NON_REAL = {"imported", "synthetic", "mock", "demo"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
MIN_SOURCES, MIN_HOURS = 8, 10 / 60
METRIC_FIELDS = (
    "model_load_seconds", "load_wall_s", "decode_work_s", "decode_wait_s", "rectify_wall_s",
    "detection_wall_s", "crop_work_sum_s", "crop_wait_wall_s", "reconstruction_wall_s",
    "geometry_wall_s", "write_wall_s", "backend_wall_seconds", "backend_cpu_seconds",
)


def number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if not isinstance(value, bool) and math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def distribution(values: list[float]) -> dict:
    return {"samples": len(values), "sum": sum(values), "mean": mean(values) if values else None,
            "p50": quantile(values, 0.5), "p95": quantile(values, 0.95), "max": max(values) if values else None}


def read_dict(path: Path, warnings: Counter, label: str, *, optional: bool = False) -> dict:
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("not object")
        return value
    except (OSError, ValueError):
        if not optional or path.exists():
            warnings[f"unreadable_{label}"] += 1
        return {}


def node_from_metadata(preparation: dict, supervisor: dict, run: dict, warnings: Counter) -> str:
    """只认记录中的显式节点 ID；旧 preparation.node 继续可用，不从目录名猜节点。"""
    config = run.get("config")
    cluster = config.get("cluster") if isinstance(config, dict) else None
    values = [preparation.get("node"), preparation.get("node_id"), supervisor.get("node_id"),
              cluster.get("node_id") if isinstance(cluster, dict) else None]
    nodes = set()
    for value in values:
        if value is None or value == "":
            continue
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
            nodes.add(value)
        else:
            warnings["invalid_node_metadata"] += 1
    if len(nodes) > 1:
        warnings["conflicting_node_metadata"] += 1
        return "unspecified"
    return next(iter(nodes), "unspecified")


def json_lines(path: Path, warnings: Counter, label: str):
    if not path.exists():
        return
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("not object")
                    yield value
                except ValueError:
                    warnings[f"malformed_{label}"] += 1
    except OSError:
        warnings[f"unreadable_{label}"] += 1


def stage_of(record: dict) -> str:
    task = record.get("task")
    stage = task.get("stage", record.get("stage")) if isinstance(task, dict) else record.get("stage")
    return stage if stage in STAGES else "unknown"


def error_category(record: dict) -> str:
    text = str(record.get("error", "")).lower()
    kind = record.get("error_type")
    if any(term in text for term in ("finish_reason=length", "finish_reason: length", "截断", "token limit")):
        return "truncated"
    if any(term in text for term in ("时间", "time range", "out of range", "outside the window")):
        return "invalid_time_range"
    if kind in {"TimeoutError", "TimeoutExpired", "ReadTimeout", "ConnectTimeout"} or "timed out" in text:
        return "timeout"
    if kind in {"HTTPError", "ConnectionError", "URLError", "RemoteDisconnected"}:
        return "network_or_service"
    if kind in {"ValueError", "TypeError", "JSONDecodeError"}:
        return "invalid_response"
    return "other"


class Ledger:
    """success.json 是唯一提交点；索引、模型产物和导出全部核验内容摘要。"""

    def __init__(self, output: Path, warnings: Counter):
        self.output, self.warnings = output.resolve(), warnings
        self.commits: dict[str, dict] = {}
        self.attempts: dict[tuple[str, str], dict] = {}
        self.verified: dict[str, str | None] = {}
        self.file_evidence: dict[tuple, bool] = {}
        self.verified_bytes = 0
        for path in sorted((output / "tasks").glob("*/*/attempts/*/state.json")):
            value = read_dict(path, warnings, "attempt")
            key, attempt = value.get("task_key"), value.get("attempt_id")
            if (isinstance(key, str) and isinstance(attempt, str) and isinstance(value.get("task"), dict)
                    and isinstance(value["task"].get("session_id"), str)
                    and key == path.parents[2].name and attempt == path.parent.name):
                self.attempts[key, attempt] = value
            else:
                warnings["invalid_attempt_identity"] += 1
        for path in sorted((output / "tasks").glob("*/*/success.json")):
            value = read_dict(path, warnings, "commit")
            key, attempt = value.get("task_key"), value.get("attempt_id")
            if (key == path.parent.name and isinstance(attempt, str) and value.get("status") == "succeeded"
                    and isinstance(value.get("task"), dict) and isinstance(value["task"].get("session_id"), str)):
                self.commits[key] = value
                self.attempts[key, attempt] = value
            else:
                warnings["invalid_commit_identity"] += 1

    def verify(self, key: str) -> str | None:
        if key in self.verified:
            return self.verified[key]
        issue = self._verify(key)
        self.verified[key] = issue
        if issue:
            self.warnings[issue] += 1
        return issue

    def _verify(self, key: str) -> str | None:
        record = self.commits.get(key)
        if not record:
            return "missing_success_commit"
        try:
            if not SHA256.fullmatch(key) or Task.from_dict(record["task"]).key != key:
                return "invalid_task_key"
            if not isinstance(record.get("artifacts"), dict) or not record["artifacts"]:
                return "missing_artifacts"
            if any(not isinstance(record["task"].get(name), dict) for name in ("inputs", "config", "upstream")):
                return "invalid_task_structure"
            start, finish = number(record.get("started_at")), number(record.get("finished_at"))
            if start is None or finish is None or finish < start:
                return "invalid_task_time"
            owned = self.output / "tasks" / key[:2] / key / "attempts" / record["attempt_id"] / "output"
            for item in record["artifacts"].values():
                path = Path(item["path"]).resolve()
                if not path.is_relative_to(owned.resolve()) or not path.is_file():
                    return "artifact_outside_attempt_or_missing"
                stat = path.stat()
                evidence = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, item["sha256"])
                if stat.st_size != item["size_bytes"] or not SHA256.fullmatch(item["sha256"]):
                    return "artifact_size_or_digest_invalid"
                if evidence not in self.file_evidence:
                    self.file_evidence[evidence] = file_digest(path) == item["sha256"]
                    if self.file_evidence[evidence]:
                        self.verified_bytes += stat.st_size
                if not self.file_evidence[evidence]:
                    return "artifact_hash_mismatch"
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return "invalid_commit_or_artifact"
        return None

    def graph(self, key: str) -> tuple[list[dict], str | None]:
        nodes, visiting, done = [], set(), set()

        def visit(current):
            if current in visiting:
                return "upstream_cycle"
            if current in done:
                return None
            issue = self.verify(current)
            if issue:
                return issue
            visiting.add(current)
            record = self.commits[current]
            upstream = record["task"].get("upstream", {})
            if not isinstance(upstream, dict):
                return "invalid_upstream"
            for dependency in upstream.values():
                if not isinstance(dependency, str):
                    return "invalid_upstream"
                issue = visit(dependency)
                if issue:
                    return issue
                if self.commits[dependency]["finished_at"] > record["finished_at"]:
                    return "upstream_finished_after_consumer"
            visiting.remove(current)
            done.add(current)
            nodes.append(record)
            return None

        issue = visit(key)
        return nodes, issue


def sample_info(export: dict, graph: list[dict], warnings: Counter) -> tuple[dict, str | None]:
    sid = export["task"]["session_id"]
    stages = {stage_of(row) for row in graph}
    if not {"index", "export", *MODEL_STAGES}.issubset(stages):
        return {}, "incomplete_dependency_graph"
    if any(row["task"]["session_id"] != sid for row in graph):
        return {}, "upstream_session_mismatch"
    inputs = export["task"].get("inputs", {})
    fingerprint = inputs.get("fingerprints", {}).get("video_path", "")
    if not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint):
        return {}, "missing_content_identity"
    index_rows = [row for row in graph if stage_of(row) == "index"]
    if len(index_rows) != 1:
        return {}, "ambiguous_index"
    try:
        index_path = index_rows[0]["artifacts"]["index"]["path"]
        if Path(inputs["index_path"]).resolve() != Path(index_path).resolve():
            return {}, "index_reference_mismatch"
        index = read_dict(Path(index_path), warnings, "index")
        duration, fps = number(index.get("duration_s")), number(index.get("fps"))
        count, width, height = index.get("frame_count"), index.get("width"), index.get("height")
        times = index["timestamps_s"]
        if (duration is None or duration <= 0 or fps is None or fps <= 0
                or any(type(value) is not int or value <= 0 for value in (count, width, height))
                or not isinstance(times, list) or len(times) != count
                or any(number(value) is None for value in times)
                or any(b <= a for a, b in zip(times, times[1:]))
                or times[-1] - times[0] >= duration):
            return {}, "invalid_index_timing_or_geometry"
        for row in graph:
            other = row["task"].get("inputs", {}).get("fingerprints", {}).get("video_path")
            if other is not None and other != fingerprint:
                return {}, "upstream_source_mismatch"
        config = export["task"].get("config", {})
        if config.get("hand_temporal", {}).get("enabled") and "hand_temporal" not in stages:
            return {}, "missing_temporal_commit"
        hand_chunks = sorted((row["task"]["inputs"]["frame_start"], row["task"]["inputs"]["frame_end"])
                             for row in graph if stage_of(row) == "hands")
        if (not hand_chunks or hand_chunks[0][0] != 0 or hand_chunks[-1][1] != count
                or any(a >= b for a, b in hand_chunks)
                or any(a[1] != b[0] for a, b in zip(hand_chunks, hand_chunks[1:]))):
            return {}, "incomplete_hand_frame_coverage"
        for stage, field, artifact_name in (("camera", "camera_path", "camera"),
                                             ("calibration", "calibration_path", "calibration")):
            records = [row for row in graph if stage_of(row) == stage]
            if len(records) != 1 or Path(inputs[field]).resolve() != Path(records[0]["artifacts"][artifact_name]["path"]).resolve():
                return {}, "upstream_artifact_reference_mismatch"
        for stage, field, artifact_name in (("hands", "hand_paths", "hands"),):
            paths = [str(Path(row["artifacts"][artifact_name]["path"]).resolve())
                     for row in graph if stage_of(row) == stage]
            if sorted(paths) != sorted(str(Path(path).resolve()) for path in inputs[field]):
                return {}, "upstream_artifact_reference_mismatch"
    except (TypeError, KeyError, ValueError):
        return {}, "invalid_index_or_hand_dependencies"
    return {"identity": fingerprint, "hours": duration / 3600, "frames": count, "fps": fps,
            "resolution": f"{width}x{height}", "fps_group": f"{fps:.6g}"}, None


def telemetry(root: Path, start: float, end: float, warnings: Counter) -> dict:
    points = {}
    for row in json_lines(root / "resources.jsonl", warnings, "telemetry"):
        timestamp = number(row.get("timestamp"))
        if timestamp is not None and start <= timestamp <= end:
            points[timestamp] = row
    groups = defaultdict(lambda: {"utilization_percent": [], "memory_used_mib": [], "times": [],
                                  "free_fraction": []})
    errors = 0
    for timestamp, row in sorted(points.items()):
        errors += bool(row.get("gpu_error"))
        items = row.get("gpus", [])
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            index = number(item.get("index"))
            if index is None or index != int(index) or not 0 <= index < 8:
                continue
            group = groups[int(index)]
            group["times"].append(timestamp)
            utilization, memory = number(item.get("utilization_percent")), number(item.get("memory_used_mib"))
            if utilization is not None and 0 <= utilization <= 100:
                group["utilization_percent"].append(utilization)
            if memory is not None and memory >= 0:
                group["memory_used_mib"].append(memory)
                total = number(item.get("memory_total_mib"))
                if total is not None and total > 0:
                    group["free_fraction"].append((total - memory) / total)
    gpus = []
    for index in range(8):
        group = groups[index]
        times = group["times"]
        gpus.append({"index": index, "samples": len(times),
                     "utilization_percent": distribution(group["utilization_percent"]),
                     "memory_used_mib": distribution(group["memory_used_mib"]),
                     "minimum_observed_free_fraction": min(group["free_fraction"])
                     if group["free_fraction"] else None,
                     "max_sample_gap_s": max((b - a for a, b in zip(times, times[1:])), default=None)})
    return {"snapshots": len(points), "error_snapshots": errors, "gpus": gpus,
            "note": "每秒采样的算术均值/分位数；缺失不补零；显存峰值只代表采样到的峰值。"}


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    result, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop > max(start, end):
            result += stop - max(start, end)
        end = max(end, stop)
    return result


def runtime_summary(output: Path, start: float, end: float, warnings: Counter) -> dict:
    scheduler_wait, worker_wait = [], []
    worker_restarts = 0
    for row in json_lines(output / "runtime/executor-events.jsonl", warnings, "executor_events"):
        stamp = number(row.get("time"))
        if stamp is None or not start <= stamp <= end:
            continue
        if row.get("event") == "submitted":
            value = number(row.get("scheduler_wait_s"))
            if value is not None and value >= 0:
                scheduler_wait.append(value)
        if row.get("event") == "completed":
            value = number((row.get("execution") or {}).get("queue_wait_s"))
            if value is not None and value >= 0:
                worker_wait.append(value)
        worker_restarts += row.get("event") == "worker_restarted"
    services = defaultdict(list)
    for path in (output / "runtime").rglob("lifecycle.jsonl"):
        for row in json_lines(path, warnings, "lifecycle"):
            if row.get("service_id"):
                services[row["service_id"]].append(row)
    lifetime, busy, idle, startup = [], [], [], []
    requests, loads, load_seconds, failed, censored = 0, 0.0, 0.0, 0, 0
    load_samples = 0
    for rows in services.values():
        rows = sorted((row for row in rows if number(row.get("unix_s")) is not None), key=lambda x: x["unix_s"])
        starts = [r["unix_s"] for r in rows if r.get("event") == "started"]
        stops = [r["unix_s"] for r in rows if r.get("event") == "stopped"]
        ready = [r["unix_s"] for r in rows if r.get("event") == "ready"]
        if not starts or min(starts) > end or (stops and max(stops) < start):
            continue
        beginning, finish = max(start, min(starts)), min(end, max(stops) if stops else end)
        lifetime.append(max(0, finish - beginning))
        censored += not stops
        available = max(beginning, min(ready)) if ready else finish
        startup.append(max(0, available - beginning))
        pending, intervals = {}, []
        for row in rows:
            stamp, event = row["unix_s"], row.get("event")
            request_id = row.get("request_id")
            if event == "request_started":
                pending[request_id] = stamp
                requests += start <= stamp <= end
            if event in {"request_succeeded", "request_failed"}:
                began = pending.pop(request_id, stamp)
                intervals.append((max(available, began), min(finish, stamp)))
                if start <= stamp <= end:
                    failed += event == "request_failed"
                    metrics = row.get("metrics", {})
                    metrics = metrics if isinstance(metrics, dict) else {}
                    count = number(metrics.get("model_loads"))
                    if count is not None:
                        loads += count
                        load_seconds += number(metrics.get("model_load_seconds")) or 0
                        load_samples += 1
        intervals.extend((max(available, stamp), finish) for stamp in pending.values())
        occupied = merge_intervals([(a, b) for a, b in intervals if b > a])
        busy.append(occupied)
        idle.append(max(0, finish - available - occupied))
    evictions = Counter()
    for path in (output / "runtime").rglob("pool.jsonl"):
        for row in json_lines(path, warnings, "pool_events"):
            stamp = number(row.get("unix_s"))
            if stamp is not None and start <= stamp <= end and row.get("event") == "evicted":
                reason = row.get("reason")
                allowed = {"memory_budget", "dead_service", "request_failed", "measured_peak_exceeded_budget"}
                evictions[reason if reason in allowed else "other"] += 1
    return {"scheduler_wait_s": distribution(scheduler_wait), "worker_queue_wait_s": distribution(worker_wait),
            "worker_restarts": worker_restarts, "resident_service_count": len(lifetime),
            "service_lifetime_s": distribution(lifetime), "service_busy_s": distribution(busy),
            "service_idle_s": distribution(idle), "service_startup_s": distribution(startup),
            "services_without_stop_event": censored, "service_requests": requests, "failed_service_requests": failed,
            "resident_model_loads_observed": loads if load_samples else None,
            "resident_model_load_seconds_observed": load_seconds if load_samples else None,
            "requests_with_load_metrics": load_samples, "evictions": dict(evictions),
            "note": "服务生命周期与空闲是各服务秒数之和；缺停止事件按观察截止截断。"
                    "失败请求未返回计时的加载次数未知，服务启动数不等于模型加载数。"}


def collect_round(root: Path, label: str, warnings: Counter, now: float) -> tuple[dict, list[dict], str | None]:
    supervisor = read_dict(root / "state.json", warnings, "supervisor")
    run = read_dict(root / "output/latest-run.json", warnings, "pipeline")
    preparation = read_dict(root / "preparation.json", warnings, "preparation", optional=True)
    start = number(supervisor.get("started_at"))
    if start is None:
        raise ValueError(f"{label} 缺少监督器 started_at，不能估算墙钟")
    end = number(supervisor.get("finished_at"))
    ended = end is not None
    end = end if ended else now
    pipeline_start = number(run.get("started_at"))
    pipeline_end = number(run.get("finished_at"))
    if end <= start:
        raise ValueError(f"{label} 监督器时间范围无效")
    if pipeline_start is None:
        pipeline_start = number(supervisor.get("driver_started_at")) or start
        warnings["pipeline_start_inferred"] += 1
    if pipeline_end is None:
        pipeline_end = min(end, number(supervisor.get("driver_finished_at")) or end)
    if pipeline_end < pipeline_start:
        raise ValueError(f"{label} 管线时间范围无效")
    ledger = Ledger(root / "output", warnings)
    manifest = {row.get("session_id"): row for row in json_lines(root / "manifest.jsonl", warnings, "manifest")
                if isinstance(row.get("session_id"), str)}
    latest = run.get("sessions", {})
    if not isinstance(latest, dict):
        latest = {}
        warnings["invalid_pipeline_sessions"] += 1
    latest = {sid: value for sid, value in latest.items() if isinstance(value, dict)}
    by_session = defaultdict(list)
    exports = defaultdict(list)
    stage_rows = defaultdict(list)
    for row in ledger.attempts.values():
        timestamp = number(row.get("started_at"))
        if timestamp is None or not pipeline_start <= timestamp <= end:
            continue
        by_session[row.get("task", {}).get("session_id")].append(row)
        stage = stage_of(row)
        stage_rows[stage].append(row)
    for key, row in ledger.commits.items():
        if stage_of(row) == "export":
            sid = row["task"]["session_id"]
            finish = number(row.get("finished_at"))
            selected = latest.get(sid, {}).get("task_key") == key
            if finish is not None and finish <= end and (finish >= pipeline_start or selected):
                exports[sid].append(row)
    sids = set(manifest) | set(latest) | set(by_session) | set(exports)
    sids.discard(None)
    statuses, excluded = Counter(), Counter()
    accepted, verified_exports, complete_hours = [], 0, 0.0
    for sid in sids:
        complete = sorted(exports[sid], key=lambda row: row["finished_at"], reverse=True)
        if complete:
            export = complete[0]
            graph, issue = ledger.graph(export["task_key"])
            info, index_issue = sample_info(export, graph, warnings) if not issue else ({}, None)
            issue = issue or index_issue
            if issue:
                statuses["incomplete"] += 1
                excluded[issue] += 1
                continue
            statuses["succeeded"] += 1
            verified_exports += 1
            complete_hours += info["hours"]
            tags = export["task"].get("inputs", {}).get("session", {}).get("tags", [])
            if "synthetic" in tags or latest.get(sid, {}).get("synthetic"):
                excluded["synthetic"] += 1
                continue
            if any(row["task"].get("config", {}).get("backend") in NON_REAL
                   for row in graph if stage_of(row) in MODEL_STAGES):
                excluded["imported_or_mock_upstream"] += 1
                continue
            if any(not row["task"].get("config", {}).get("backend")
                   for row in graph if stage_of(row) in MODEL_STAGES):
                excluded["missing_backend_evidence"] += 1
                continue
            if any(row["started_at"] < pipeline_start or row.get("cached") for row in graph):
                excluded["cached_or_prior_run_upstream"] += 1
                continue
            result = latest.get(sid, {})
            if result.get("cached") and not result.get("recovered_after_worker_death"):
                excluded["cached_export"] += 1
                continue
            # 只在内存中保留内容指纹；聚合 JSON 与 Markdown 永不包含样本身份或路径。
            accepted.append(info)
        else:
            status = latest.get(sid, {}).get("status")
            if status in {"failed", "incomplete", "not_started"}:
                statuses[status] += 1
            elif by_session[sid]:
                status = "failed" if any(r.get("status") == "failed" for r in by_session[sid]) else "incomplete"
                statuses[status] += 1
            else:
                statuses["not_started"] += 1
    stage_totals = {}
    for stage, rows in sorted(stage_rows.items()):
        counts, finished, unfinished, task_counts = Counter(), [], [], Counter()
        metrics = defaultdict(list)
        loads = []
        for row in rows:
            status = row.get("status")
            status = status if status in {"succeeded", "failed"} else "incomplete"
            if status != "incomplete" and (number(row.get("finished_at")) is None or row["finished_at"] > end):
                status = "incomplete"
            if status == "succeeded":
                committed = ledger.commits.get(row["task_key"], {})
                if ledger.verify(row["task_key"]) or committed.get("attempt_id") != row.get("attempt_id"):
                    status = "invalid_commit"
            counts[status] += 1
            task_counts[row["task_key"]] += 1
            elapsed = number(row.get("elapsed_s"))
            if status == "incomplete":
                unfinished.append(max(0, end - row["started_at"]))
            elif elapsed is not None and elapsed >= 0:
                finished.append(elapsed)
            task_metrics = row.get("metrics", {})
            task_metrics = task_metrics if isinstance(task_metrics, dict) and status != "incomplete" else {}
            for name in METRIC_FIELDS:
                value = number(task_metrics.get(name))
                if value is not None and value >= 0:
                    metrics[name].append(value)
            value = number(task_metrics.get("model_loads", task_metrics.get("models_loaded_this_request")))
            if value is not None and value >= 0:
                loads.append(value)
        stage_totals[stage] = {"attempts": len(rows), "statuses": dict(counts),
                               "retry_attempts": sum(max(0, value - 1) for value in task_counts.values()),
                               "worker_elapsed_s": distribution(finished),
                               "incomplete_elapsed_observation_s": distribution(unfinished),
                               "model_loads_observed": sum(loads) if loads else None,
                               "attempts_with_load_metrics": len(loads),
                               "metrics": {name: distribution(values) for name, values in metrics.items()}}
    natural = (ended and supervisor.get("status") == "finished" and supervisor.get("returncode") == 0
               and supervisor.get("owned_processes_stopped") is True
               and run.get("termination_reason", "completed") == "completed"
               and number(run.get("finished_at")) is not None
               and not statuses["incomplete"] and not statuses["not_started"])
    node = node_from_metadata(preparation, supervisor, run, warnings)
    version = run.get("code_version")
    version = version if isinstance(version, str) and re.fullmatch(r"[A-Za-z0-9.+_-]{1,128}", version) else None
    return {"label": label, "node": node, "code_version": version,
            "supervisor_started_at": start, "supervisor_finished_at": end if ended else None,
            "observation_end": end, "supervisor_wall_s": end - start,
            "pipeline_started_at": pipeline_start, "pipeline_finished_at": pipeline_end,
            "pipeline_wall_s": pipeline_end - pipeline_start, "natural_completion": natural,
            "owned_processes_stopped": supervisor.get("owned_processes_stopped") is True,
            "statuses": {name: statuses[name] for name in ("succeeded", "failed", "incomplete", "not_started")},
            "verified_complete_exports": verified_exports, "verified_complete_video_hours": complete_hours,
            "fresh_real_complete_computations": len(accepted), "fresh_real_complete_video_hours": sum(x["hours"] for x in accepted),
            "excluded_from_real_fresh": dict(excluded),
            "stages": stage_totals,
            "verification": {"checked_commits": len(ledger.verified), "valid_commits": sum(x is None for x in ledger.verified.values()),
                             "artifact_files_hashed": len(ledger.file_evidence), "verified_artifact_bytes": ledger.verified_bytes},
            "gpu": telemetry(root, start, end, warnings),
            "runtime": runtime_summary(root / "output", pipeline_start, end, warnings)}, accepted, run.get("run_id")


def build_summary(roots: list[Path], *, now: float | None = None) -> dict:
    warnings = Counter()
    rounds, samples, seen_paths, seen_runs = [], [], set(), set()
    duplicate_rounds = 0
    for root in roots:
        root = Path(root).resolve()
        if root in seen_paths:
            duplicate_rounds += 1
            continue
        seen_paths.add(root)
        row, accepted, run_id = collect_round(root, f"round_{len(rounds) + 1}", warnings,
                                              now if now is not None else time.time())
        if run_id and run_id in seen_runs:
            duplicate_rounds += 1
            continue
        if run_id:
            seen_runs.add(run_id)
        rounds.append(row)
        samples.extend(accepted)
    if not rounds:
        raise ValueError("至少需要一个有效实验目录")
    unique = {}
    for sample in samples:
        identity = sample["identity"]
        if identity in unique and any(unique[identity][key] != sample[key]
                                      for key in ("hours", "frames", "resolution", "fps_group")):
            warnings["same_content_inconsistent_index"] += 1
        unique.setdefault(identity, sample)
    fresh_hours, unique_hours = sum(x["hours"] for x in samples), sum(x["hours"] for x in unique.values())
    pipeline_wall = max(r["pipeline_finished_at"] for r in rounds) - min(r["pipeline_started_at"] for r in rounds)
    supervisor_wall = max(r["observation_end"] for r in rounds) - min(r["supervisor_started_at"] for r in rounds)
    conditions = defaultdict(lambda: {"computations": 0, "video_hours": 0.0, "frames": 0,
                                      "unique_sources": 0, "unique_video_hours": 0.0})
    for sample in samples:
        condition = conditions[sample["resolution"], sample["fps_group"]]
        condition["computations"] += 1
        condition["video_hours"] += sample["hours"]
        condition["frames"] += sample["frames"]
    for sample in unique.values():
        condition = conditions[sample["resolution"], sample["fps_group"]]
        condition["unique_sources"] += 1
        condition["unique_video_hours"] += sample["hours"]
    reasons = []
    if not all(r["natural_completion"] for r in rounds):
        reasons.append("not_all_rounds_naturally_completed_and_cleaned")
    if len(unique) < MIN_SOURCES or unique_hours < MIN_HOURS - 1e-12:
        reasons.append("fewer_than_8_unique_sources_or_10_minutes")
    versions = {r["code_version"] for r in rounds}
    if None in versions or len(versions) != 1:
        reasons.append("missing_or_mixed_code_versions")
    if warnings["same_content_inconsistent_index"]:
        reasons.append("inconsistent_content_identity")
    if pipeline_wall <= 0 or supervisor_wall <= 0:
        reasons.append("invalid_common_wall_time")
    observed = fresh_hours / (pipeline_wall / 3600) if pipeline_wall > 0 else None
    net = unique_hours / (pipeline_wall / 3600) if pipeline_wall > 0 else None
    all_cost = unique_hours / (supervisor_wall / 3600) if supervisor_wall > 0 else None
    available = not reasons and bool(net)
    projection = {"available": available, "blocked_reasons": reasons,
                  "fresh_recomputation_video_hours_per_pipeline_wall_hour": observed,
                  "unique_video_hours_per_pipeline_wall_hour": net,
                  "unique_video_hours_per_supervisor_wall_hour": all_cost,
                  "estimated_100h_pipeline_wall_hours": 100 / net if available else None,
                  "estimated_100h_with_20_percent_reserve_hours": 100 / net / 0.8 if available else None,
                  "estimated_100h_including_round_setup_cleanup_hours": 100 / all_cost if available else None,
                  "scope": "仅对应本测试集的分辨率/原生帧率混合与短片长度，非稳定生产工期或精度验收。",
                  "mixed_condition_wall_not_allocated": len(conditions) > 1,
                  "fps_conversion": "不把约60fps实测直接折算成30fps；需同条件单独测量。"}
    counts = Counter()
    for row in rounds:
        counts.update(row["statuses"])
    return {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
            "round_count": len(rounds), "duplicate_round_inputs_ignored": duplicate_rounds,
            "rounds": rounds, "statuses": dict(counts),
            "wall": {"pipeline_common_wall_s": pipeline_wall, "supervisor_common_wall_s": supervisor_wall,
                     "method": "共同墙钟=max(结束)-min(开始)，双机不累加两个节点墙钟。"},
            "totals": {"fresh_real_complete_computations": len(samples), "fresh_real_complete_video_hours": fresh_hours,
                       "unique_real_sources": len(unique), "unique_real_video_hours": unique_hours,
                       "recomputed_sources": len(samples) - len(unique), "recomputed_video_hours": fresh_hours - unique_hours},
            "conditions": [{"resolution": resolution, "native_fps": fps, **value}
                           for (resolution, fps), value in sorted(conditions.items())],
            "projection": projection, "warnings": {k: v for k, v in warnings.items() if v},
            "notes": ["成功提交和所有上游产物均核验哈希及大小；仅新执行的完整真实模型链路计入计算吞吐。",
                      "成功、失败、执行中未完成、未启动分开统计；失败与未完成成本仍保留在共同墙钟。",
                      "唯一源按输入视频内容SHA256去重，表示独立片段内容，不冒充上游长视频文件数。",
                      "内容指纹只用于服务器内去重，报告不输出源路径、样本名、命令、错误原文或逐样本清单。",
                      "阶段 worker 时间和重叠准备计时不能相加冒充端到端墙钟。",
                      "未完成观察秒是账本开始至观察截止的跨度，进程死亡后也可能保留running，不是实际计算秒。",
                      "8条且10分钟是工程外推门槛，不是统计置信度；各条件共享并行墙钟，不作虚假分摊。"]}


def fmt(value: Any, digits: int = 2) -> str:
    return "未知" if value is None else f"{value:.{digits}f}"


def markdown(report: dict) -> str:
    total, wall, projection = report["totals"], report["wall"], report["projection"]
    lines = ["# GPU 管线完整吞吐聚合报告", "", f"统计轮数：{report['round_count']}。共同管线墙钟 "
             f"{fmt(wall['pipeline_common_wall_s'] / 60)} 分钟；含服务启动和清理的共同墙钟 "
             f"{fmt(wall['supervisor_common_wall_s'] / 60)} 分钟。双机按首台开始至末台结束计时，不累加两台耗时。", "",
             f"新执行完整产出 {total['fresh_real_complete_computations']} 条 / "
             f"{fmt(total['fresh_real_complete_video_hours'], 6)} 视频小时；去重后 "
             f"{total['unique_real_sources']} 个源 / {fmt(total['unique_real_video_hours'], 6)} 小时。"
             f"重复重算 {total['recomputed_sources']} 次 / {fmt(total['recomputed_video_hours'], 6)} 小时。", "",
             "| 状态 | 数量 |", "|---|---:|"]
    for status, name in [("succeeded", "已核验完整成功"), ("failed", "失败"), ("incomplete", "未完成"),
                         ("not_started", "未启动")]:
        lines.append(f"| {name} | {report['statuses'].get(status, 0)} |")
    lines += ["", "缓存、导入、合成及证据不完整的产出不进入上述真实重算吞吐，排除数按轮列出。", "",
              "| 实测条件 | 原生 fps | 完整计算数 | 视频小时 | 唯一源 |", "|---|---:|---:|---:|---:|"]
    for condition in report["conditions"]:
        lines.append(f"| {condition['resolution']} | {condition['native_fps']} | {condition['computations']} | "
                     f"{fmt(condition['video_hours'], 6)} | {condition['unique_sources']} |")
    lines += ["", "不同分辨率/fps只分列产出，不拆分它们共享的并行墙钟。", "",
              f"真实计算吞吐：{fmt(projection['fresh_recomputation_video_hours_per_pipeline_wall_hour'], 6)} "
              "视频小时/墙钟小时；去重净新增吞吐："
              f"{fmt(projection['unique_video_hours_per_pipeline_wall_hour'], 6)}。"]
    if projection["available"]:
        lines += ["", f"本测试集条件下处理100视频小时约 {fmt(projection['estimated_100h_pipeline_wall_hours'])} "
                  f"墙钟小时；保留20%余量约 {fmt(projection['estimated_100h_with_20_percent_reserve_hours'])} 小时。"
                  f"若照搬每轮服务启动/清理开销，约 {fmt(projection['estimated_100h_including_round_setup_cleanup_hours'])} 小时。",
                  "只给短片测试集的条件估计，不作为稳定生产工期、长视频SLAM表现或精度承诺。"]
    else:
        lines += ["", "本轮不提供100小时工期外推。原因：" + "、".join(projection["blocked_reasons"]) + "。"]
    for row in report["rounds"]:
        lines += ["", f"## {row['label']}（{row['node']}）", "",
                  f"自然完成并清理：{'是' if row['natural_completion'] else '否'}；"
                  f"管线 {fmt(row['pipeline_wall_s'] / 60)} 分钟，监督器 {fmt(row['supervisor_wall_s'] / 60)} 分钟。",
                  f"排除计数：`{json.dumps(row['excluded_from_real_fresh'], ensure_ascii=False)}`。", "",
                  "| 阶段 | 尝试 | 状态计数 | 重试 | worker累计秒 | 未完成观察秒 | 已观察模型加载 |",
                  "|---|---:|---|---:|---:|---:|---:|"]
        for stage, detail in row["stages"].items():
            lines.append(f"| {stage} | {detail['attempts']} | {json.dumps(detail['statuses'])} | "
                         f"{detail['retry_attempts']} | {fmt(detail['worker_elapsed_s']['sum'])} | "
                         f"{fmt(detail['incomplete_elapsed_observation_s']['sum'])} | "
                         f"{fmt(detail['model_loads_observed'], 0)} |")
        lines += ["", "| 阶段调用计时（秒） | 权重加载 | 解码工作 | 裁切工作合计 | 等待裁切 | 检测调用 | 重建调用 | 写出 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        fields = ("model_load_seconds", "decode_work_s", "crop_work_sum_s", "crop_wait_wall_s",
                  "detection_wall_s", "reconstruction_wall_s", "write_wall_s")
        for stage, detail in row["stages"].items():
            if detail["metrics"]:
                values = [fmt(detail["metrics"].get(field, {}).get("sum")) for field in fields]
                lines.append(f"| {stage} | " + " | ".join(values) + " |")
        lines += ["", "这些计时有重叠，裁切工作秒还会跨线程累加；检测/重建含传输与结果同步，不是纯CUDA核时间。"]
        runtime = row["runtime"]
        lines += ["", f"就绪队列等待均值/P95：{fmt(runtime['scheduler_wait_s']['mean'])}/"
                  f"{fmt(runtime['scheduler_wait_s']['p95'])} 秒；worker队列等待均值："
                  f"{fmt(runtime['worker_queue_wait_s']['mean'])} 秒。",
                  f"常驻服务 {runtime['resident_service_count']} 个；已观察模型加载 "
                  f"{fmt(runtime['resident_model_loads_observed'], 0)} 次；生命周期合计 "
                  f"{fmt(runtime['service_lifetime_s']['sum'])} 服务秒，空闲合计 "
                  f"{fmt(runtime['service_idle_s']['sum'])} 服务秒；驱逐 {sum(runtime['evictions'].values())} 次。",
                  "", "| GPU | 利用率平均/P50/P95 % | 显存平均/P50/P95/峰值 MiB | 采样数 |",
                  "|---|---:|---:|---:|"]
        for gpu in row["gpu"]["gpus"]:
            util, memory = gpu["utilization_percent"], gpu["memory_used_mib"]
            lines.append(f"| {gpu['index']} | {' / '.join(fmt(util[k]) for k in ('mean', 'p50', 'p95'))} | "
                         f"{' / '.join(fmt(memory[k]) for k in ('mean', 'p50', 'p95', 'max'))} | {gpu['samples']} |")
    lines += ["", "## 口径与限制", ""] + [f"- {note}" for note in report["notes"]]
    lines += ["- 约60fps与30fps不作简单倍率换算；单独测量后再估计。",
              "- 模型失败时缺失的加载计时保留未知；GPU缺样不补零；瞬时满载不代表完整吞吐达标。"]
    if report["warnings"]:
        lines += ["", "审计提示计数：`" + json.dumps(report["warnings"], ensure_ascii=False) + "`。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_summary(args.run_root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aggregate.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (args.output / "SUMMARY.md").write_text(markdown(report))
    print(json.dumps({"rounds": report["round_count"], "totals": report["totals"],
                      "projection_available": report["projection"]["available"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
