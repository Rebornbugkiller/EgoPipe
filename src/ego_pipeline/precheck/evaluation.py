"""用人工标签验收误筛与费用；不调参、不启动下游推理。"""
from __future__ import annotations

from pathlib import Path

from ..store import write_json
from . import ROUTES
from .service import load_snapshot, read_jsonl
from .settings import number


def save_evaluation(root, labels_path, destination):
    destination = Path(destination).resolve()
    _, reports, config = load_snapshot(root)
    protected = {Path(labels_path).resolve(), *(Path(r["source"]["video_path"]).resolve() for r in reports)}
    if config["analysis"]["model_path"]:
        protected.add(Path(config["analysis"]["model_path"]).resolve())
    if destination in protected or destination.is_relative_to(Path(root).resolve()):
        raise ValueError("评估输出必须位于预检账本目录之外，且不能覆盖源文件、模型或人工标签")
    result = evaluate(root, labels_path)
    write_json(destination, result)
    return result


def interval_seconds(intervals, duration):
    if not isinstance(intervals, list):
        raise ValueError("effective_intervals 必须是原片起点相对秒数区间数组")
    previous = 0.
    total = 0.
    for pair in intervals:
        if (not isinstance(pair, list) or len(pair) != 2 or not all(number(v) for v in pair)
                or pair[0] < previous or pair[1] <= pair[0] or pair[1] > duration + 1e-6):
            raise ValueError("有效操作区间必须有序、不重叠，且在原片时长内")
        total += pair[1] - pair[0]
        previous = pair[1]
    return total


def evaluate(root, labels_path):
    _, reports, config = load_snapshot(root)
    labels = read_jsonl(labels_path)
    if not labels:
        raise ValueError("人工标签为空")
    indexed = {r["source"]["source_id"]: r for r in reports}
    seen, assignments, by_content = set(), {}, {}
    route_results = {route: {split: {"videos": 0, "worthwhile_videos": 0, "false_excluded_videos": 0,
        "held_worthwhile_videos": 0, "bad_passed_videos": 0, "effective_seconds": 0.,
        "false_excluded_effective_seconds": 0., "held_effective_seconds": 0.}
        for split in ("tune", "eval")} for route in ROUTES}
    money_rows = []
    for label in labels:
        sid = label.get("source_id")
        if sid in seen or sid not in indexed:
            raise ValueError("标签 source_id 重复或不在当前预检批次中")
        seen.add(sid)
        report = indexed[sid]
        sha = report["source"].get("sha256")
        if not sha or label.get("source_sha256") != sha:
            raise ValueError("人工标签源指纹不匹配")
        split, group = label.get("split"), label.get("group_id")
        if split not in {"tune", "eval"} or not isinstance(group, str) or not group:
            raise ValueError("标签必须提供 tune/eval split 和同源录制 group_id")
        for key in ("group:" + group, "sha:" + sha):
            if key in assignments and assignments[key] != split:
                raise ValueError("同一录制／重复内容不能跨调参集与验收集")
            assignments[key] = split
        duration = report["analysis"].get("metadata", {}).get("duration_s")
        if not number(duration, positive=True):
            # Corrupt sources can have human-measured duration, never guessed from failed decode.
            duration = label.get("duration_s")
            if not number(duration, positive=True):
                raise ValueError("无法解码的视频需在人工标签中提供 duration_s")
        for route in ROUTES:
            truth = label.get("routes", {}).get(route)
            if not isinstance(truth, dict) or type(truth.get("worthwhile")) is not bool:
                raise ValueError("每种用途必须标注 worthwhile 布尔值和 effective_intervals")
            seconds = interval_seconds(truth.get("effective_intervals"), duration)
            if truth["worthwhile"] != (seconds > 0):
                raise ValueError("值得标注的内容必须有有效操作区间；无效内容应为空区间")
            key = (sha, route)
            signature = (truth["worthwhile"], truth["effective_intervals"], split)
            if key in by_content and by_content[key]["truth"] != signature:
                raise ValueError("完全重复内容的人工标签冲突")
            state = report["routes"][route]["decision"]
            # Removing aliases is not content loss if the selected representative actually passes.
            if "duplicate_of" in report["routes"][route]:
                representative = indexed.get(report["routes"][route]["duplicate_of"])
                if representative and representative["routes"][route]["decision"] == "pass":
                    state = "retained_duplicate"
            stats = route_results[route][split]
            stats["videos"] += 1
            stats["worthwhile_videos"] += int(truth["worthwhile"])
            stats["false_excluded_videos"] += int(truth["worthwhile"] and state == "exclude")
            stats["held_worthwhile_videos"] += int(truth["worthwhile"] and state in {"review", "error"})
            stats["bad_passed_videos"] += int(not truth["worthwhile"] and state == "pass")
            item = by_content.setdefault(key, {"truth": signature, "seconds": seconds, "states": []})
            item["states"].append(state)
        money_rows.append((label.get("cost"), report))
    for (_, route), item in by_content.items():
        stats = route_results[route][item["truth"][2]]
        states = item["states"]
        stats["effective_seconds"] += item["seconds"]
        if "pass" in states or "retained_duplicate" in states:
            continue
        key = "held_effective_seconds" if any(s in {"review", "error"} for s in states) else "false_excluded_effective_seconds"
        stats[key] += item["seconds"]
    for groups in route_results.values():
        for stats in groups.values():
            total = stats["effective_seconds"]
            loss = stats["false_excluded_effective_seconds"]
            held = stats["held_effective_seconds"]
            stats["false_exclusion_rate"] = loss / total if total else None
            stats["held_effective_rate"] = held / total if total else None
            stats["unavailable_effective_rate"] = (loss + held) / total if total else None
            stats["five_percent_target_met_on_sample"] = loss / total <= .05 if total else None
    splits = {s: len({label["source_sha256"] for label in labels if label["split"] == s}) for s in ("tune", "eval")}
    return {"routes": route_results, "unique_content_by_split": splits,
        "minimum_pilot_size_met": all(v >= 100 for v in splits.values()),
        "unlabelled_videos": len(reports) - len(labels), "money": evaluate_cost(money_rows, config["mode"]),
        "production_accuracy_claim": False,
        "notes": ["时长指标按完整 SHA-256 去重；条数指标保留所有来源。",
                  "同源转码／裁切依赖人工 group_id；本工具不自动识别。",
                  "5% 为此验收样本的点估计；未计算总体置信界，不能保证生产误筛率。",
                  "暂缓有效内容单列；不能把暂缓比例当作永久误筛为零的收益。"]}


def evaluate_cost(rows, mode):
    currencies, bases = set(), set()
    avoided, overhead = 0., 0.
    reasons = []
    for cost, report in rows:
        if not isinstance(cost, dict):
            reasons.append("missing_cost")
            continue
        currency, basis = cost.get("currency"), cost.get("basis")
        if not isinstance(currency, str) or not currency or basis not in {"measured", "estimated"}:
            raise ValueError("费用需要 currency 和 measured/estimated basis")
        currencies.add(currency)
        bases.add(basis)
        for key in ("compute", "read", "review", "scheduling"):
            value = cost.get("overhead", {}).get(key)
            if value is None:
                reasons.append("missing_overhead:" + key)
            elif not number(value):
                raise ValueError("费用必须是非负有限数，未知费用不要填零")
            else:
                overhead += value
        for route in ("handpose", "caption", "lite"):
            item = cost.get("downstream", {}).get(route)
            if (not isinstance(item, dict) or not number(item.get("amount"))
                    or type(item.get("actually_avoided")) is not bool):
                reasons.append("missing_downstream:" + route)
                continue
            if item["actually_avoided"]:
                target = "caption" if route == "lite" else route
                if (mode != "enforce" or report["routes"][target]["decision"] == "pass"
                        or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
                    reasons.append("avoided_cost_unverified:" + route)
                else:
                    avoided += item["amount"]
    if len(currencies) != 1:
        reasons.append("unknown_or_mixed_currency")
    if reasons:
        return {"status": "unknown", "net_saving": None, "reasons": sorted(set(reasons))}
    return {"status": "measured" if bases == {"measured"} else "estimated", "currency": next(iter(currencies)),
            "actually_avoided": avoided, "overhead": overhead, "net_saving": avoided - overhead,
            "scope": "user-supplied costs must include retries, previous failed checks and all reviews"}
