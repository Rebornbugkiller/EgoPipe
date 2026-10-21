"""不可变批次快照和本地报告；latest.json 只在整批发布成功后切换。"""
from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from ..store import write_json
from . import ROUTES, SCHEMA_VERSION


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def admission_record(report, route, snapshot):
    return {"schema_version": SCHEMA_VERSION, "source_id": report["source"]["source_id"],
        "video_path": report["source"]["video_path"], "source_sha256": report["source"]["sha256"],
        "route": route, "decision": "pass", "report_id": report["report_id"],
        "analysis_key": report["analysis_key"], "policy_key": report["policy_key"],
        "rules_revision": report["rules_revision"], "snapshot": str(snapshot),
        "report_path": str(snapshot / "reports" / (report["source"]["source_id"] + ".json"))}


def pending_record(report, route, snapshot, mode):
    """排队状态与原质检结论分开；report 模式的候选通过也尚未获准标注。"""
    source, outcome = report["source"], report["routes"][route]
    return {"schema_version": SCHEMA_VERSION, "source_id": source["source_id"],
        "video_path": source["video_path"], "source_sha256": source.get("sha256"),
        "route": route, "decision": outcome["decision"], "reasons": outcome["reasons"],
        "quality_decision": outcome, "report_id": report["report_id"],
        "analysis_key": report["analysis_key"], "policy_key": report["policy_key"],
        "rules_revision": report["rules_revision"], "snapshot": str(snapshot),
        "report_path": str(snapshot / "reports" / (source["source_id"] + ".json")),
        "mode": mode, "workflow_status": "pending", "annotation_eligible": False,
        "requires_manual_confirmation": False}


def publish(snapshot, reports, config, batch_cost):
    snapshot = Path(snapshot)
    snapshot.mkdir(parents=True, exist_ok=False)
    (snapshot / "reports").mkdir()
    write_json(snapshot / "config.json", config)
    for report in reports:
        write_json(snapshot / "reports" / (report["source"]["source_id"] + ".json"), report)
    write_jsonl(snapshot / "reports.jsonl", reports)
    stats = {route: {state: 0 for state in ("pass", "exclude", "review", "error")} for route in ROUTES}
    rows, html_rows = [], []
    for report in reports:
        source = report["source"]
        row = {"source_id": source["source_id"], "video_path": source["video_path"],
               "sha256": source.get("sha256"), "duration_s": report["analysis"].get("metadata", {}).get("duration_s")}
        for route in ROUTES:
            outcome = report["routes"][route]
            stats[route][outcome["decision"]] += 1
            row[route] = outcome["decision"]
            row[route + "_reasons"] = ";".join(outcome["reasons"])
        rows.append(row)
        images = []
        for e in report["analysis"].get("evidence", []):
            path = Path(report["analysis_dir"]) / e["path"]
            relative = Path(os.path.relpath(path, snapshot))
            images.append(f'<figure><img loading="lazy" src="{quote(str(relative))}"><figcaption>'
                          f'原片 {e["timestamp_s"]:.3f}s</figcaption></figure>')
        html_rows.append('<section><h2>' + html.escape(Path(source["video_path"]).name) + '</h2><p>'
                         + html.escape(" | ".join(f'{route}: {row[route]} ({row[route + "_reasons"]})' for route in ROUTES))
                         + '</p><a href="reports/' + quote(source["source_id"]) + '.json">完整报告</a>'
                         + '<details><summary>证据截图</summary>' + ''.join(images) + '</details></section>')
    with (snapshot / "summary.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    workflow = {}
    for route in ROUTES:
        candidates = [admission_record(r, route, snapshot) for r in reports if r["routes"][route]["decision"] == "pass"]
        accepted = candidates if config["mode"] == "enforce" else []
        pending = [pending_record(r, route, snapshot, config["mode"]) for r in reports
                   if config["mode"] != "enforce" or r["routes"][route]["decision"] != "pass"]
        write_jsonl(snapshot / f"candidates.{route}.jsonl", candidates)
        write_jsonl(snapshot / f"accepted.{route}.jsonl", accepted)
        write_jsonl(snapshot / f"pending.{route}.jsonl", pending)
        workflow[route] = {"eligible": len(accepted), "pending": len(pending)}
        for state in ("exclude", "review", "error"):
            write_jsonl(snapshot / f"{state}.{route}.jsonl",
                        [r for r in reports if r["routes"][route]["decision"] == state])
    summary = {"schema_version": SCHEMA_VERSION, "mode": config["mode"], "sources": len(reports),
               "routes": stats, "workflow": workflow, "cost": batch_cost, "production_gate_integrated": False,
               "quality_accuracy_claim": False, "snapshot": str(snapshot)}
    write_json(snapshot / "summary.json", summary)
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Ego 原始视频预检</title>'
            '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px}'
            'section{border-top:1px solid #ddd;padding:16px 0}figure{display:inline-block;margin:8px}'
            'img{width:280px;max-height:210px;object-fit:contain}p{overflow-wrap:anywhere}</style>'
            '<h1>Ego 原始视频预检</h1><p>完整解码与抽样质检分别记录。候选指标不代表真实操作时长。'
            'report 模式不会发布通过清单；下游仍须验证准入记录。</p>' + ''.join(html_rows) + '</html>')
    (snapshot / "index.html").write_text(page, encoding="utf-8")
    return summary
