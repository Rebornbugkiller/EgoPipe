"""用完整人工标注比较 caption；没有人工真值时只报告未验证。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

from ..store import write_json


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _interval(event):
    start, end = event.get("start_s"), event.get("end_s")
    if not _number(start) or not _number(end) or end <= start:
        raise ValueError("人工事件或模型事件时间无效")
    return float(start), float(end)


def _iou(a, b):
    a0, a1 = _interval(a)
    b0, b1 = _interval(b)
    return max(0.0, min(a1, b1) - max(a0, b0)) / (max(a1, b1) - min(a0, b0))


def _p95(values):
    if not values:
        return None
    ordered = sorted(values)
    position = .95 * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _load_run(root):
    root = Path(root).resolve()
    run = json.loads((root / "latest-run.json").read_text())
    reports = {}
    for sid, entry in run.get("sessions", {}).items():
        filename = entry.get("report_path")
        if not filename:
            continue
        path = Path(filename)
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("caption 报告必须位于运行目录内")
        report = json.loads(path.read_text())
        if report.get("source", {}).get("session_id") != sid:
            raise ValueError("caption 报告归属与运行清单不一致")
        reports[sid] = report
    return root, run, reports


def _service_cost(root, run):
    frozen = run.get("runtime_attestation") or run.get("service_metrics")
    expected_model = run.get("model", {})
    warning = None
    record = run.get("service_metrics") or frozen
    record = record if isinstance(record, dict) else None
    identity = ("model_id", "revision", "processor_revision", "base_url", "pid", "server_start_ticks",
                "started_at", "runtime_revision", "runtime_content_sha256")
    if isinstance(frozen, dict) and record is not None:
        if any(frozen.get(key) is None or record.get(key) != frozen[key] for key in identity):
            return None, "unverified", "运行结束成本与首次绑定的模型服务实例不符"
    filename = run.get("service_accounting_path")
    if filename and record is not None:
        path = Path(filename).expanduser()
        path = path if path.is_absolute() else root / path
        try:
            latest = json.loads(path.read_text())
            if any(record.get(key) is None or latest.get(key) != record[key] for key in identity):
                warning = "服务成本文件已指向其他服务实例，拒绝跨实例套用成本"
            else:
                record = latest
        except (OSError, ValueError, TypeError) as exc:
            warning = f"无法刷新服务成本：{type(exc).__name__}"
    elif record is None and (root / "service-accounting.json").is_file():
        # 没有运行开始时绑定的服务实例记录，不能凭同目录文件推定归属。
        warning = "存在成本文件，但运行未绑定原服务实例"
    if record is None:
        return None, "unverified", warning or "没有已绑定的服务占用记录"
    if (record.get("model_id") != expected_model.get("id")
            or record.get("revision") != expected_model.get("revision")
            or record.get("processor_revision") != expected_model.get("processor_revision")
            or record.get("base_url") != str(expected_model.get("base_url", "")).rstrip("/")
            or record.get("runtime_revision") != expected_model.get("runtime_revision")
            or not record.get("runtime_content_sha256")):
        return None, "unverified", "成本记录与本轮模型、权重或运行时不匹配"
    if (expected_model.get("runtime_content_sha256") is not None
            and record["runtime_content_sha256"] != expected_model["runtime_content_sha256"]):
        return None, "unverified", "成本记录的完整运行时摘要与本轮不匹配"
    if warning:
        return None, "unverified", warning
    if record.get("status") not in {"stopped", "exited", "failed"}:
        return None, "unverified", "服务尚未退出，GPU 成本未完整结算"
    started, finished = record.get("started_at"), record.get("finished_at")
    hours = record.get("gpu_hours")
    if (not _number(started) or not _number(finished) or finished < started
            or not _number(hours) or hours < 0):
        return None, "unverified", "服务成本记录时间或 GPU 小时无效"
    return hours, "verified", None


def _one(root, golden):
    root, run, reports = _load_run(root)
    reasons = []
    total = accepted = edited = rejected = gold_total = 0
    matched = set()
    boundary = []
    errors = {"object": 0, "hand": 0, "hallucination": 0}
    session_metrics = []
    expected = {row["session_id"]: row for row in golden.get("sessions", [])}
    if not golden.get("human_verified"):
        reasons.append("缺少 human_verified=true 的人工真值")
    if not expected:
        reasons.append("没有人工标注会话")
    if set(reports) != set(expected):
        reasons.append("模型结果与人工真值会话集合不同")
    for sid, gold in expected.items():
        report = reports.get(sid)
        if report is None:
            reasons.append(f"{sid}: 缺少模型结果")
            continue
        if report.get("status") != "succeeded":
            reasons.append(f"{sid}: 模型结果尚未完整完成")
        if gold.get("full_video_reviewed") is not True:
            reasons.append(f"{sid}: 未确认已检查整个区间及漏动作")
        source = report.get("source", {})
        if source.get("sha256") != gold.get("source_sha256"):
            reasons.append(f"{sid}: 源视频指纹不匹配")
            continue
        interval = source.get("requested_interval") or {"start_s": source.get("start_s"),
                                                        "end_s": source.get("end_s")}
        for name in ("start_s", "end_s"):
            if name in gold and interval.get(name) != gold[name]:
                reasons.append(f"{sid}: 人工标注的源区间不匹配")
        review = gold.get("reviews", {}).get(report.get("result_version"))
        if not review or review.get("complete") is not True:
            reasons.append(f"{sid}: 缺少当前模型版本的完整人工复核")
            continue
        events = gold.get("events", [])
        event_map = {row["id"]: row for row in events}
        if len(event_map) != len(events):
            raise ValueError("人工事件编号重复")
        for event in events:
            _interval(event)
        segments = report.get("segments", [])
        segment_map = {row["id"]: row for row in segments}
        decisions = review.get("decisions", [])
        decision_map = {row["segment_id"]: row for row in decisions}
        if len(segment_map) != len(segments) or len(decision_map) != len(decisions):
            raise ValueError("模型片段或人工复核编号重复")
        if set(decision_map) != set(segment_map):
            reasons.append(f"{sid}: 人工复核没有逐条覆盖当前模型片段")
            continue
        gold_total += len(events)
        local_matches = set()
        for segment_id, segment in segment_map.items():
            _interval(segment)
            decision = decision_map[segment_id]
            status = decision.get("status")
            if status not in {"accepted", "edited", "rejected"}:
                raise ValueError("人工评测 status 必须为 accepted/edited/rejected")
            mistakes = decision.get("errors", [])
            if not isinstance(mistakes, list) or set(mistakes) - set(errors):
                raise ValueError("人工错误类型仅支持 object/hand/hallucination")
            total += 1
            accepted += status == "accepted"
            edited += status == "edited"
            rejected += status == "rejected"
            for kind in set(mistakes):
                errors[kind] += 1
            target_id = decision.get("gold_event_id")
            if target_id is not None and target_id not in event_map:
                raise ValueError("人工复核指向未知真值事件")
            if status in {"accepted", "edited"} and target_id is not None:
                target = event_map[target_id]
                if _iou(segment, target) >= .5:
                    matched.add((sid, target_id))
                    local_matches.add(target_id)
                start, end = _interval(segment)
                gold_start, gold_end = _interval(target)
                boundary.extend([abs(start - gold_start), abs(end - gold_end)])
        session_metrics.append({"session_id": sid, "gold_events": len(events),
                                "matched_events_iou_0_5": len(local_matches),
                                "missing_event_ids": sorted(set(event_map) - local_matches)})
    if any(entry.get("status") != "succeeded" for entry in run.get("sessions", {}).values()):
        reasons.append("运行中仍有失败或部分完成的会话")
    gpu_hours, cost_status, cost_warning = _service_cost(root, run)
    verified = not reasons
    return {"root": str(root), "run_id": run.get("run_id"),
            "source_intervals": {sid: {"sha256": report.get("source", {}).get("sha256"),
                                        **(report.get("source", {}).get("requested_interval") or
                                           {name: report.get("source", {}).get(name) for name in ("start_s", "end_s")})}
                                 for sid, report in reports.items()},
            "verification_status": "verified" if verified else "unverified",
            "unverified_reasons": reasons, "prediction_segments": total,
            "directly_accepted": accepted, "edited": edited, "rejected": rejected,
            "direct_acceptance_rate": accepted / total if verified and total else None,
            "gold_events": gold_total,
            "event_recall_iou_0_5": len(matched) / gold_total if verified and gold_total else None,
            "missed_events": gold_total - len(matched) if verified else None,
            "error_counts": errors, "boundary_median_s": median(boundary) if verified and boundary else None,
            "boundary_p95_s": _p95(boundary) if verified else None,
            "gpu_hours": gpu_hours, "cost_verification_status": cost_status,
            "cost_warning": cost_warning, "sessions": session_metrics}


def evaluate(predictions, gold=None, output=None):
    """比较运行根目录；gold 是显式人工 JSON，不接受模型自评分替代人工。"""
    if not predictions:
        raise ValueError("至少需要一个 caption 运行目录")
    golden = json.loads(Path(gold).read_text()) if gold else {}
    if not isinstance(golden, dict) or golden.get("schema_version", 1) != 1:
        raise ValueError("人工真值必须为 schema_version=1 的 JSON 对象")
    rows = golden.get("sessions", [])
    if not isinstance(rows, list) or len({row["session_id"] for row in rows}) != len(rows):
        raise ValueError("人工真值会话必须唯一")
    runs = [_one(root, golden) for root in predictions]
    if len({json.dumps(row["source_intervals"], sort_keys=True) for row in runs}) > 1:
        for row in runs:
            row["verification_status"] = "unverified"
            row["unverified_reasons"].append("多个模型没有处理同一组源视频和原始时间区间")
    rankable = [row for row in runs if row["verification_status"] == "verified"
                and row["direct_acceptance_rate"] is not None and row["event_recall_iou_0_5"] is not None
                and row["boundary_median_s"] is not None]
    ranked = sorted(rankable, key=lambda row: (-row["direct_acceptance_rate"],
                                               -row["event_recall_iou_0_5"], row["boundary_median_s"],
                                               row["boundary_p95_s"],
                                               row["gpu_hours"] if row["gpu_hours"] is not None else math.inf))
    complete = len(ranked) == len(runs)
    ambiguous_cost = False
    unresolved_ranking = False

    def quality(row):
        return (row["direct_acceptance_rate"], row["event_recall_iou_0_5"],
                row["boundary_median_s"], row["boundary_p95_s"])

    if complete and ranked:
        top = [row for row in ranked if quality(row) == quality(ranked[0])]
        ambiguous_cost = len(top) > 1 and any(row["gpu_hours"] is None for row in top)
        unresolved_ranking = any(quality(a) == quality(b) and (a["gpu_hours"] is None or b["gpu_hours"] is None)
                                 for i, a in enumerate(ranked) for b in ranked[i + 1:])
    result = {"schema_version": 1, "verification_status": "verified" if complete else "unverified",
              "selection_status": ("unverified_cost_tiebreak" if ambiguous_cost else
                                   ("verified" if complete else "unverified")),
              "runs": runs, "ranking": [row["root"] for row in ranked] if complete and not unresolved_ranking else [],
              "ranking_complete": complete and not unresolved_ranking,
              "recommended_root": ranked[0]["root"] if complete and ranked and not ambiguous_cost else None,
              "selection_order": ["direct_acceptance_rate", "event_recall_iou_0_5",
                                  "boundary_median_s", "boundary_p95_s", "gpu_hours"],
              "note": "人工完整复核才可排名；工程通过和格式通过不代表语义准确或达到 SOTA。"}
    if output is not None:
        write_json(output, result)
    return result
