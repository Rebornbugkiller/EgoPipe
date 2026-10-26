"""不可变技术扫描快照与来源准入；原始量化不参与准入。"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path

from ..contracts import digest, file_digest
from ..store import write_json
from . import ROUTES, SCHEMA_VERSION


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def interval_cost_report(reports, batch_cost):
    attempts = {}
    for report in reports:
        ledger = Path(report["analysis_dir"]).resolve().parent.parent / "attempt-ledger"
        for path in ledger.glob("*.json"):
            record = json.loads(path.read_text())
            if record.get("source", {}).get("source_id") == report["source"]["source_id"]:
                attempts[str(path.resolve())] = record
    costs = [r.get("cost") or {} for r in attempts.values()]

    def total(key):
        values = [r.get(key) for r in costs]
        return sum(values) if all(type(v) in (int, float) and math.isfinite(v) for v in values) else None

    return {
        "schema_version": "ego.precheck.cost.v3",
        "scope": "recorded_attempts_for_snapshot_sources",
        "attempts": len(attempts),
        "attempt_records": sorted(attempts),
        "batch": batch_cost,
        "reading": {key: total(key) for key in ("hash_bytes_read", "decode_bytes_read")},
        "compute": {
            key: total(key) for key in ("worker_cpu_seconds", "worker_wall_seconds", "controller_cpu_seconds")
        },
        "unmeasured": ["physical_disk_io", "ffprobe_read_bytes"],
        "money": None,
    }


def admission_record(report, route, snapshot, interval=None):
    result = {
        "schema_version": report.get("schema_version", SCHEMA_VERSION),
        "source_id": report["source"]["source_id"],
        "video_path": report["source"]["video_path"],
        "source_sha256": report["source"]["sha256"],
        "route": route,
        "decision": "pass",
        "report_id": report["report_id"],
        "analysis_key": report["analysis_key"],
        "technical_key": report["technical_key"],
        "policy_key": report["policy_key"],
        "rules_revision": report["rules_revision"],
        "snapshot": str(snapshot),
        "report_path": str(snapshot / "reports" / (report["source"]["source_id"] + ".json")),
    }
    if "admission_policy" in report:
        result["admission_policy"] = report["admission_policy"]
    if interval is not None:
        source_id = report["source"]["source_id"]
        result.update(
            {
                k: interval[k]
                for k in (
                    "interval_id",
                    "start_s",
                    "end_s",
                    "source_frame_range",
                    "admission_basis",
                    "validation_status",
                )
            }
        )
        result.update(
            entry_id="qc-"
            + digest([result["source_sha256"], route, interval["start_s"], interval["end_s"]])[:40],
            source_session_id=source_id,
            report_sha256=file_digest(result["report_path"]),
            source_catalog=report["source"].get("provenance", {}),
        )
    return result


PARENT_FIELDS = ("entry_id", "interval_id", "start_s", "end_s", "source_frame_range")


def source_frame_boundaries(report):
    """把已归档的源帧号映射回真实 PTS；派发求差集不自行估算帧率。"""
    from .intervals import technical_timeline

    times, frames = technical_timeline(report["analysis"], report["analysis_dir"])
    end = report["analysis"].get("metadata", {}).get("end_s")
    if (
        not times
        or len(times) != len(frames)
        or any(type(v) is not int or v < 0 for v in frames)
        or frames != list(range(frames[0], frames[-1] + 1))
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in times)
        or any(b <= a for a, b in zip(times, times[1:]))
        or isinstance(end, bool)
        or not isinstance(end, (int, float))
        or not math.isfinite(end)
        or end <= times[-1]
    ):
        raise ValueError("派生准入需要完整、连续帧号和单调真实 PTS 档案")
    return {**dict(zip(frames, times)), frames[-1] + 1: end}


def derived_admission_record(parent, report, frame_start, frame_end):
    """在当前 technical pass 内收窄授权；原报告保留父区间，不伪造检测结论。"""
    if (
        parent.get("admission_policy") != "technical_only"
        or report.get("admission_policy") != "technical_only"
        or parent.get("decision") != "pass"
        or parent.get("admission_basis") != "technical"
        or "admission_parent" in parent
    ):
        raise ValueError("只有明确 technical_only 父通过区间可以派生子准入")
    bounds = parent["source_frame_range"]
    if (
        type(frame_start) is not int
        or type(frame_end) is not int
        or not isinstance(bounds, list)
        or len(bounds) != 2
        or any(type(v) is not int for v in bounds)
        or not bounds[0] <= frame_start < frame_end <= bounds[1]
    ):
        raise ValueError("派生准入必须是父区间内非空的整数源帧子集")
    mapping = source_frame_boundaries(report)
    if (
        any(value not in mapping for value in (*bounds, frame_start, frame_end))
        or mapping[bounds[0]] != parent["start_s"]
        or mapping[bounds[1]] != parent["end_s"]
    ):
        raise ValueError("父准入或派生边界与归档源帧 PTS 不一致")
    result = copy.deepcopy(parent)
    if [frame_start, frame_end] == bounds:
        return result
    start, end = mapping[frame_start], mapping[frame_end]
    result.update(
        start_s=start,
        end_s=end,
        source_frame_range=[frame_start, frame_end],
        interval_id=digest([parent["route"], start, end])[:24],
        entry_id="qc-" + digest([parent["source_sha256"], parent["route"], start, end])[:40],
        admission_parent={key: copy.deepcopy(parent[key]) for key in PARENT_FIELDS},
    )
    return result


def pending_record(report, route, snapshot, mode):
    """排队状态与原质检结论分开；report 模式的候选通过也尚未获准标注。"""
    source, outcome = report["source"], report["routes"][route]
    return {
        "schema_version": SCHEMA_VERSION,
        "source_id": source["source_id"],
        "video_path": source["video_path"],
        "source_sha256": source.get("sha256"),
        "route": route,
        "decision": outcome["decision"],
        "reasons": outcome["reasons"],
        "technical_result": outcome,
        "report_id": report["report_id"],
        "analysis_key": report["analysis_key"],
        "technical_key": report["technical_key"],
        "policy_key": report["policy_key"],
        "rules_revision": report["rules_revision"],
        "snapshot": str(snapshot),
        "report_path": str(snapshot / "reports" / (source["source_id"] + ".json")),
        "mode": mode,
        "workflow_status": "pending",
        "annotation_eligible": False,
        "requires_manual_confirmation": False,
    }


def publish(snapshot, reports, config, batch_cost):
    return publish_intervals(snapshot, reports, config, batch_cost)


def publish_intervals(snapshot, reports, config, batch_cost):
    """v2只发布逐区间pass，不向旧整片清单伪装部分通过。"""
    from .intervals import seconds

    policy = config["admission_policy"]
    if policy != "technical_only":
        raise ValueError("旧内容准入已退役，请使用新版技术扫描配置")
    if any(report.get("admission_policy") != policy for report in reports):
        raise ValueError("报告与发布配置准入策略不一致；旧报告不能重新解释为技术通过")
    snapshot = Path(snapshot)
    snapshot.mkdir(parents=True, exist_ok=False)
    (snapshot / "reports").mkdir()
    write_json(snapshot / "config.json", config)
    for report in reports:
        from .v2_policy import archive_artifacts

        report.setdefault("analysis_artifacts", archive_artifacts(report))
        write_json(snapshot / "reports" / (report["source"]["source_id"] + ".json"), report)
    write_jsonl(snapshot / "reports.jsonl", reports)
    stats, workflow, duration_stats, csv_rows = {}, {}, {}, []
    for route in ROUTES:
        stats[route] = {s: 0 for s in ("pass", "partial", "exclude", "review", "error")}
        candidates, pending = [], []
        state_rows = {s: [] for s in ("exclude", "review", "error")}
        durations = {s: 0.0 for s in ("pass", "exclude", "review", "error")}
        for report in reports:
            outcome = report["routes"][route]
            stats[route][outcome["decision"]] += 1
            if not outcome["intervals"]:
                missing = {
                    **pending_record(report, route, snapshot, config["mode"]),
                    "schema_version": "ego.precheck.v2",
                }
                pending.append(missing)
                if outcome["decision"] in state_rows:
                    state_rows[outcome["decision"]].append(missing)
            for interval in outcome["intervals"]:
                row = {
                    **pending_record(report, route, snapshot, config["mode"]),
                    **interval,
                    "schema_version": "ego.precheck.v2",
                }
                if interval["decision"] == "pass":
                    candidates.append(admission_record(report, route, snapshot, interval))
                if interval["decision"] != "pass" or config["mode"] != "enforce":
                    pending.append(row)
                if interval["decision"] in state_rows:
                    state_rows[interval["decision"]].append(row)
                csv_rows.append(
                    {
                        "source_id": report["source"]["source_id"],
                        "route": route,
                        **{
                            k: interval.get(k)
                            for k in (
                                "interval_id",
                                "start_s",
                                "end_s",
                                "decision",
                                "admission_basis",
                            )
                        },
                        "reasons": ";".join(interval["reasons"]),
                        "validation_status": "engineering_only",
                    }
                )
            for state in ("pass", "exclude", "review", "error"):
                durations[state] += seconds(
                    [[r["start_s"], r["end_s"]] for r in outcome["intervals"] if r["decision"] == state]
                )
        accepted = candidates if config["mode"] == "enforce" else []
        for kind, values in (
            ("candidates", candidates),
            ("accepted", accepted),
            ("pending", pending),
            *state_rows.items(),
        ):
            write_jsonl(snapshot / f"{kind}.{route}.jsonl", values)
        workflow[route] = {"eligible": len(accepted), "pending": len(pending), "unit": "source_interval"}
        duration_stats[route] = durations
    with (snapshot / "summary.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        fields = list(csv_rows[0]) if csv_rows else ["source_id", "route", "decision"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    summary = {
        "schema_version": "ego.precheck.v2",
        "mode": config["mode"],
        "sources": len(reports),
        "admission_policy": policy,
        "routes": stats,
        "workflow": workflow,
        "durations_s": duration_stats,
        "cost": batch_cost,
        "production_gate_integrated": False,
        "quality_accuracy_claim": False,
        "validation_status": "technical_only",
        "measurement_schema": "ego.raw_metrics.v1",
        "snapshot": str(snapshot),
    }
    write_json(snapshot / "summary.json", summary)
    write_json(
        snapshot / "technical.json",
        {
            "admission_policy": policy,
            "technical_revision": config["technical_revision"],
            "interval_policy": config["interval_policy"],
        },
    )
    write_json(snapshot / "cost.json", interval_cost_report(reports, batch_cost))
    (snapshot / "index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8">'
        "<title>原始视频技术扫描与量化</title><h1>原始视频技术扫描与量化 v2</h1>"
        "<p>技术准入与原始数值分开记录。请在统一工作台按自定义条件选数。</p>"
        '<a href="summary.csv">区间清单 CSV</a><br><a href="summary.json">批次汇总</a></html>'
    )
    return summary
