"""分用途准入；缺测、异常和未校准都不能自动放行。"""
from __future__ import annotations

import math

from . import ROUTES


def decision(state, *reasons):
    return {"decision": state, "reasons": list(reasons)}


def evaluate_policy(analysis, rules):
    result = {}
    for route in ROUTES:
        if analysis.get("status") != "complete":
            result[route] = decision("error", "check_failed")
        elif analysis.get("media_invalid"):
            result[route] = decision("exclude", "invalid_media", *analysis.get("issues", []))
        elif analysis.get("hand_status") == "error":
            result[route] = decision("error", "hand_detector_failed")
        elif analysis.get("coverage", {}).get("decode") != "full":
            result[route] = decision("review", "incomplete_decode")
        elif analysis.get("coverage", {}).get("sample_limit_reached"):
            result[route] = decision("review", "incomplete_sampling")
        elif analysis.get("issues"):
            result[route] = decision("review", *analysis["issues"])
        elif route == "handpose" and analysis.get("hand_status") != "complete":
            result[route] = decision("review", "hand_detector_unavailable")
        elif not rules["calibrated"]:
            result[route] = decision("review", "rules_uncalibrated")
        else:
            failed, missing = [], []
            groups = [rules["common"], rules[route]]
            if not any(groups):
                missing.append("route_rules_missing")
            for group in groups:
                for metric, bounds in group.items():
                    value = analysis.get("metrics", {}).get(metric)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        missing.append("metric_unavailable:" + metric)
                    elif value < bounds.get("min", -math.inf) or value > bounds.get("max", math.inf):
                        failed.append("policy:" + metric)
            result[route] = (decision("review", *sorted(set(missing))) if missing else
                             decision("exclude", *sorted(set(failed))) if failed else
                             decision("pass", "calibrated_rules_passed"))
    return result


def reviewable(report, route):
    a = report["analysis"]
    return (a.get("status") == "complete" and not a.get("media_invalid")
            and a.get("coverage", {}).get("decode") == "full"
            and not a.get("coverage", {}).get("sample_limit_reached") and not a.get("issues")
            and a.get("hand_status") != "error"
            and (route != "handpose" or a.get("hand_status") == "complete"))


def review_kind(review):
    """旧复核记录默认是人工；AI 判断必须显式留下类型。"""
    kind = review.get("review_kind", "human")
    if not isinstance(kind, str) or kind not in {"ai", "human"}:
        raise ValueError("review_kind 必须为 ai 或 human")
    return kind


def apply_reviews(reports, reviews):
    indexed = {r["report_id"]: r for r in reports}
    for review in reviews:
        kind = review_kind(review)
        if review["decision"] == "review" and kind != "ai":
            raise ValueError("只有 AI 质检可以留下待人工复核建议")
        report = indexed.get(review["report_id"])
        if report is None:  # Old source/rule/analysis versions stay in history, never apply to new reports.
            continue
        route = review["route"]
        if (report["source"]["sha256"] != review["source_sha256"]
                or report["rules_revision"] != review["rules_revision"]):
            continue
        current = report["routes"][route]
        prior_review = current.get("review")
        if kind == "ai" and prior_review and review_kind(prior_review) == "human":
            # AI 重检仍留在历史；已经作出的人工结论只由后续人工更新。
            continue
        if review["decision"] == "pass" and not reviewable(report, route):
            continue
        if kind == "ai" and review["decision"] == "review":
            if current["decision"] in {"error", "exclude"}:
                report["routes"][route] = {
                    **current, "reasons": list(dict.fromkeys([*current["reasons"], "ai_review"])),
                    "review": {**review, "review_kind": kind},
                }
                continue
        report["routes"][route] = {
            **decision(review["decision"], "ai_review" if kind == "ai" else "manual_review"),
            "review": {**review, "review_kind": kind},
        }


def deduplicate(reports):
    groups = {}
    for report in reports:
        if report["source"].get("sha256"):
            groups.setdefault(report["source"]["sha256"], []).append(report)
    for group in groups.values():
        for report in group:
            report["duplicate_group"] = [r["source"]["source_id"] for r in group]
        for route in ROUTES:
            candidates = sorted((r for r in group if r["routes"][route]["decision"] == "pass"),
                                key=lambda r: r["source"]["source_id"])
            if not candidates:
                continue
            representative = candidates[0]
            for report in candidates[1:]:
                report["routes"][route] = {**decision("exclude", "exact_duplicate"),
                    "duplicate_of": representative["source"]["source_id"],
                    "representative_report_id": representative["report_id"]}
