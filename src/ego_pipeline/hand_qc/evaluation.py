"""复核记录和独立人工区间评估；没有完整人工审核不计算召回率。"""

import copy
import json
import math
import sqlite3
import time
from collections import defaultdict

from ..contracts import digest
from ..store import write_json
from .metrics import LABELS, events_from_frames
from .review_policy import POLICY_VERSION
from .service import json_text, open_run, read_jsonl
from .settings import load, validate


def validate_review(body, reports, run_id):
    if not isinstance(body, dict) or body.get("run_id") != run_id:
        raise ValueError("复核必须绑定当前批次")
    sid = body.get("source_id")
    if sid not in reports or reports[sid]["status"] == "failed":
        raise ValueError("没有可复核的记录")
    if not isinstance(body.get("reviewer"), str) or not body["reviewer"].strip():
        raise ValueError("需要复核人")
    if len(body["reviewer"]) > 200 or len(str(body.get("notes", ""))) > 10000:
        raise ValueError("复核文本过长")
    elapsed = body.get("elapsed_s", 0)
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("复核耗时无效")
    if "adjudicated" in body and type(body["adjudicated"]) is not bool:
        raise ValueError("adjudicated 必须为布尔值")
    report = reports[sid]

    def interval(item):
        a, b = item.get("start_s"), item.get("end_s")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, b)):
            raise ValueError("区间必须为有限秒数")
        if not report["start_s"] <= a < b <= report["end_s"] + 1e-6:
            raise ValueError("复核区间超出源标注范围")

    if body.get("kind") == "event":
        if body.get("decision") not in ("confirmed", "false_positive", "uncertain"):
            raise ValueError("未知复核结论")
        if body.get("event_id") not in {e["event_id"] for e in report["events"]}:
            raise ValueError("事件不属于此记录")
    elif body.get("kind") == "audit":
        interval(body)
        if type(body.get("complete")) is not bool or not isinstance(body.get("issues"), list):
            raise ValueError("区间审核需注明 complete 和 issues")
        for issue in body["issues"]:
            if not isinstance(issue, dict) or issue.get("type") not in LABELS or issue.get("side") not in ("left", "right"):
                raise ValueError("人工问题类型或左右手无效")
            interval(issue)
            if issue["start_s"] < body["start_s"] or issue["end_s"] > body["end_s"]:
                raise ValueError("问题必须位于本次完整审核区间内")
            joints = issue.get("joint_indices", [])
            if not isinstance(joints, list) or any(type(j) is not int or not 0 <= j < 21 for j in joints):
                raise ValueError("关节索引必须在 0 到 20 之间")
    else:
        raise ValueError("kind 必须为 event 或 audit")
    return body


def save_review(snapshot, reports, body):
    run_id = json.loads((snapshot / "provenance.json").read_text())["run_id"]
    validate_review(body, reports, run_id)
    with sqlite3.connect(snapshot / "frames.sqlite", timeout=15) as db:
        cursor = db.execute("INSERT INTO reviews(created_s,payload) VALUES(?,?)", (time.time(), json_text(body)))
        seq = cursor.lastrowid
    return {"saved": True, "seq": seq}


def history(snapshot):
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        return [{**json.loads(payload), "seq": seq, "created_s": created}
                for seq, created, payload in db.execute("SELECT seq,created_s,payload FROM reviews ORDER BY seq")]


def latest_reviews(rows):
    latest = {}
    for row in rows:
        identity = row.get("event_id") if row["kind"] == "event" else (row["start_s"], row["end_s"])
        latest[row["kind"], row["source_id"], identity, row["reviewer"]] = row
    return list(latest.values())


def resolved_reviews(rows):
    groups = defaultdict(list)
    for row in latest_reviews(rows):
        identity = row.get("event_id") if row["kind"] == "event" else (row["start_s"], row["end_s"])
        groups[row["kind"], row["source_id"], identity].append(row)
    resolved, conflicts = [], []
    for key, entries in groups.items():
        adjudicated = [e for e in entries if e.get("adjudicated")]
        if adjudicated:
            resolved.append(adjudicated[-1])
            continue
        def signature(e):
            if e["kind"] == "event":
                return e["decision"]
            return json_text({"complete": e["complete"], "issues": sorted(e["issues"], key=json_text)})
        if len({signature(e) for e in entries}) > 1:
            conflicts.append({"source_id": key[1], "identity": key[2], "reviewers": [e["reviewer"] for e in entries]})
        else:
            resolved.append(entries[-1])
    return resolved, conflicts


def compatible(event, issue):
    if event["type"] != issue["type"] or event["side"] != issue["side"]:
        return False
    overlap = min(event["end_s"], issue["end_s"]) - max(event["start_s"], issue["start_s"])
    if overlap <= 0 or overlap < .5 * min(event["end_s"] - event["start_s"], issue["end_s"] - issue["start_s"]):
        return False
    a, b = event.get("joint_indices", []), issue.get("joint_indices", [])
    return not a or not b or bool(set(a) & set(b))


def score_audits(reports, audits):
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    audited_s = 0.
    for audit in audits:
        if not audit["complete"]:
            continue
        audited_s += audit["end_s"] - audit["start_s"]
        events = [dict(e, start_s=max(e["start_s"], audit["start_s"]), end_s=min(e["end_s"], audit["end_s"]))
                  for e in reports[audit["source_id"]]["events"]
                  if e["start_s"] < audit["end_s"] and e["end_s"] > audit["start_s"]]
        issues = audit["issues"]
        # 最大二分匹配，避免多个自动报警重复认领一个人工问题。
        owners = {}
        def match(ei, visited):
            for j, issue in enumerate(issues):
                if j in visited or not compatible(events[ei], issue):
                    continue
                visited.add(j)
                if j not in owners or match(owners[j], visited):
                    owners[j] = ei
                    return True
            return False
        for i in range(len(events)):
            match(i, set())
        matched = set(owners.values())
        for i, event in enumerate(events):
            counts[event["type"]]["tp" if i in matched else "fp"] += 1
        for j, issue in enumerate(issues):
            if j not in owners:
                counts[issue["type"]]["fn"] += 1
    result = {}
    for kind, c in counts.items():
        result[kind] = {**c, "precision": c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None,
                        "recall": c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None}
    return {"per_type": result, "audited_duration_s": audited_s,
            "matching": "每个人工审核窗口内按类型、左右手、关节及较短区间至少 50% 重叠作一对一匹配"}


def rethreshold(snapshot, reports, cfg, source_ids=None):
    updated = copy.deepcopy(reports)
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        for sid, report in updated.items():
            if source_ids is not None and sid not in source_ids:
                continue
            frames = [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM frames WHERE source_id=? ORDER BY frame_index", (sid,))]
            report["events"] = events_from_frames(sid, frames, cfg)
    return updated


def calibrate_thresholds(snapshot, reports, audits, cfg):
    """只使用 calibration 组；网格选择不能读取 validation 人工结论。"""
    selected = [a for a in audits if a["complete"] and
                reports[a["source_id"]]["source"].get("split") == "calibration"]
    sid_set = {a["source_id"] for a in selected}
    recordings = {reports[sid]["recording_id"] for sid in sid_set}
    frozen = copy.deepcopy(cfg)
    sweeps, calibrated_types = {}, []
    for kind, threshold in cfg["thresholds"].items():
        positives = sum(issue["type"] == kind for a in selected for issue in a["issues"])
        if len(recordings) < 2 or positives < 5:
            sweeps[kind] = {"status": "insufficient_evidence", "positive_events": positives,
                            "calibration_recordings": len(recordings)}
            continue
        candidates = []
        for factor in (.5, .75, 1., 1.5, 2.):
            candidate = copy.deepcopy(cfg)
            candidate["thresholds"][kind] = threshold * factor
            scored = score_audits(rethreshold(snapshot, reports, candidate, sid_set), selected)["per_type"]
            score = scored.get(kind, {"tp": 0, "fp": 0, "fn": positives, "precision": None, "recall": 0.})
            p, r = score["precision"] or 0., score["recall"] or 0.
            candidates.append({"threshold": threshold * factor, **score,
                               "f1": 2 * p * r / (p + r) if p + r else 0.})
        best = max(candidates, key=lambda c: (c["f1"], c["precision"] or 0., c["threshold"]))
        frozen["thresholds"][kind] = best["threshold"]
        calibrated_types.append(kind)
        sweeps[kind] = {"status": "development_calibrated", "candidates": candidates,
                        "selected_threshold": best["threshold"], "positive_events": positives}
    evidence = {"scope": "calibration_split_only", "audit_digest": digest(selected),
                "recording_ids": sorted(recordings), "calibrated_types": calibrated_types,
                "minimum_positive_events_per_type": 5, "minimum_calibration_recordings": 2,
                "selection": "最高事件 F1；同分取较高命中率，再取较高阈值",
                "independent_validation_completed": False}
    frozen["calibration_evidence"] = evidence
    frozen["rule_revision"] = "development-" + digest(evidence)[:12] if calibrated_types else cfg["rule_revision"]
    return {"status": "development_only" if calibrated_types else "insufficient_evidence",
            "sweeps": sweeps, "evidence": evidence}, frozen


def evaluate(root, labels=None, output=None, *, calibrate=False, threshold_config=None):
    snapshot, reports = open_run(root)
    run_id = json.loads((snapshot / "provenance.json").read_text())["run_id"]
    records = history(snapshot)
    if labels:
        records += read_jsonl(labels)
    for row in records:
        validate_review(row, reports, run_id)
    resolved, conflicts = resolved_reviews(records)
    audits = [r for r in resolved if r["kind"] == "audit"]
    # 完整审核窗口允许重复复核，但不能重叠重复计数。
    for sid in reports:
        windows = sorted((r["start_s"], r["end_s"]) for r in audits if r["source_id"] == sid)
        if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
            raise ValueError("人工审核区间重叠；请合并窗口，避免重复统计")
    recordings = defaultdict(set)
    hashes = defaultdict(set)
    for report in reports.values():
        split = report["source"].get("split", "unassigned")
        if split != "unassigned":
            recordings[report.get("recording_id", report["source_id"])].add(split)
            fingerprint = report["source_fingerprints"].get("video_path", {}).get("sha256")
            if fingerprint:
                hashes[fingerprint].add(split)
    if any(len(v) > 1 for v in [*recordings.values(), *hashes.values()]):
        raise ValueError("同一录制会话或同一视频出现在校准组和验收组，禁止泄漏评估")
    cfg = load(snapshot / "config.json")
    if threshold_config:
        candidate = load(threshold_config)
        if any(candidate[k] != cfg[k] for k in cfg if k not in ("thresholds", "rule_revision", "calibration_evidence")):
            raise ValueError("缓存重评只允许修改阈值、规则版本和校准证据；检测参数变化必须重跑")
        cfg = validate(candidate)
        reports = rethreshold(snapshot, reports, cfg)
    splits = {}
    for split in ("calibration", "validation", "unassigned"):
        selected = [a for a in audits if reports[a["source_id"]]["source"].get("split", "unassigned") == split]
        splits[split] = score_audits(reports, selected)
    event_reviews = [r for r in resolved if r["kind"] == "event"]
    decisions = {d: sum(r["decision"] == d for r in event_reviews)
                 for d in ("confirmed", "false_positive", "uncertain")}
    judged = decisions["confirmed"] + decisions["false_positive"]
    total_hands = sum(r.get("coverage", {}).get("coordinate_frames", 0) * 2 for r in reports.values())
    summary = json.loads((snapshot / "summary.json").read_text())
    result = {
        "run_id": run_id, "is_ground_truth": False, "calibrated": False,
        "review_policy_version": POLICY_VERSION,
        "evaluated_rule_revision": cfg["rule_revision"], "evaluated_config_sha256": digest(cfg),
        "label_digest": digest(records), "conflicts": conflicts, "splits": splits,
        "event_reviews": decisions, "reviewed_event_precision": decisions["confirmed"] / judged if judged else None,
        "review_elapsed_s": sum(r.get("elapsed_s", 0) for r in latest_reviews(records)),
        "unobservable_hand_fraction": sum(r.get("coverage", {}).get("unobservable_hand_frames", 0)
                                          for r in reports.values()) / total_hands if total_hands else None,
        "processing_seconds_per_video_hour": summary["processing_seconds_per_video_hour"],
        "limitations": ["光流仅表示投影附近的纹理运动，不证明关节可见或位置正确", "未报警区域须完整人工审核才能估计召回率", "指标是问题事件检出效果，不是三维精度",
                        "未完成独立人工校准，当前阈值只用于候选排序", "复核分歧未仲裁前不计入准确性统计"],
    }
    if calibrate:
        if not output:
            raise ValueError("校准需要指定评估报告输出路径")
        calibration, frozen = calibrate_thresholds(snapshot, reports, audits, cfg)
        result["calibration"] = calibration
        # 不足样本时不生成看似已冻结的生产配置。
        if calibration["status"] == "development_only":
            config_path = str(output) + ".config.json"
            write_json(config_path, frozen)
            result["development_config_path"] = config_path
    if output:
        write_json(output, result)
    return result
