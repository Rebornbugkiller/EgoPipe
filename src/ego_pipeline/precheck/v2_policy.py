"""技术证据归档、精确去重与提交验真。"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from ..contracts import digest, file_digest
from . import ROUTES
from .intervals import SCHEMA, _timeline, intersection, subtract, summarize
from .settings import policy_key


def archive_artifacts(report):
    directory = Path(report["analysis_dir"]).resolve()
    analysis = report["analysis"]
    complete = analysis.get("status") == "complete" and analysis.get("coverage", {}).get("decode") == "full"
    if complete and not analysis.get("frame_timeline_path"):
        raise ValueError("完整技术报告必须声明逐帧时间轴档案")
    names = [
        "analysis.json",
        *(
            analysis.get(k)
            for k in ("frame_timeline_path", "observations_path", "metrics_path")
            if analysis.get(k)
        ),
    ]
    files = {}
    for name in names:
        p = (directory / name).resolve()
        if not p.is_relative_to(directory):
            raise ValueError("检测档案路径越界")
        if not p.is_file():
            if complete or name != "analysis.json":
                raise ValueError("检测档案缺失：" + name)
            continue
        files[name] = file_digest(p)
    return {"directory": str(directory), "files": files}


def verify_artifacts(report):
    from .service import verify_source_identity

    artifact = report.get("analysis_artifacts")
    if not artifact:
        raise ValueError("报告缺少技术归档摘要")
    root = Path(artifact["directory"]).resolve()
    for name, sha in artifact["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root):
            raise ValueError("归档证据路径越界")
        verify_source_identity(str(p), sha)


def _slice(report, route, row, a, b):
    times, ids = _timeline(report["analysis"], report["analysis_dir"])
    mapping = dict(zip(times, ids))
    mapping[report["analysis"]["metadata"]["end_s"]] = ids[-1] + 1
    if a not in mapping or b not in mapping:
        raise ValueError("复核与去重区间必须位于源帧边界")
    return {
        **copy.deepcopy(row),
        "start_s": a,
        "end_s": b,
        "source_frame_range": [mapping[a], mapping[b]],
        "interval_id": digest([route, a, b])[:24],
    }


def deduplicate_intervals(reports):
    groups = {}
    for report in reports:
        sha = report["source"].get("sha256")
        if sha:
            groups.setdefault(sha, []).append(report)
    for group in groups.values():
        for report in group:
            report["duplicate_group"] = sorted(r["source"]["source_id"] for r in group)
        for route in ROUTES:
            representatives = []
            for report in sorted(group, key=lambda r: r["source"]["source_id"]):
                result = []
                for row in report["routes"][route]["intervals"]:
                    if row["decision"] != "pass":
                        result.append(row)
                        continue
                    remaining = [[row["start_s"], row["end_s"]]]
                    for a, b, representative in representatives:
                        duplicate = intersection(remaining, [[a, b]])
                        for lo, hi in duplicate:
                            part = _slice(report, route, row, lo, hi)
                            part.update(
                                decision="exclude",
                                reasons=["exact_duplicate"],
                                duplicate_of=representative["source"]["source_id"],
                                representative_report_id=representative["report_id"],
                            )
                            result.append(part)
                        remaining = subtract(remaining, [[a, b]])
                    for a, b in remaining:
                        result.append(_slice(report, route, row, a, b))
                        representatives.append((a, b, report))
                report["routes"][route] = summarize(sorted(result, key=lambda r: r["start_s"]))


def verify_interval_admission(entry, *, route, config):
    from .output import admission_record
    from .service import load_snapshot, technical_identity, verify_source_identity

    if (
        config.get("schema_version") != SCHEMA
        or config["mode"] != "enforce"
        or route not in ROUTES
        or entry.get("route") != route
        or entry.get("decision") != "pass"
        or entry.get("policy_key") != policy_key(config)
    ):
        raise ValueError("区间准入用途、版本或规则不匹配")
    sid = entry.get("source_id")
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid):
        raise ValueError("source_id 无效")
    snapshot = Path(entry["snapshot"]).resolve()
    root = snapshot.parent.parent
    latest, reports, saved = load_snapshot(root)
    if latest != snapshot or saved.get("schema_version") != SCHEMA or saved["mode"] != "enforce":
        raise ValueError("区间清单不是当前 enforce 快照")
    strategy = config["admission_policy"]
    if saved.get("admission_policy") != strategy:
        raise ValueError("区间准入策略已改变，需重新预检")
    report = next((r for r in reports if r["source"]["source_id"] == sid), None)
    if not report or file_digest(snapshot / "reports" / (sid + ".json")) != entry.get("report_sha256"):
        raise ValueError("区间报告内容摘要不一致")
    if report != json.loads((snapshot / "reports" / (sid + ".json")).read_text()):
        raise ValueError("报告索引与报告文件不一致")
    if report.get("admission_policy") != strategy:
        raise ValueError("区间报告准入策略不一致")
    verify_artifacts(report)
    if "admission_parent" in entry:
        from .output import derived_admission_record

        reference = entry["admission_parent"]
        parent_fields = ("entry_id", "interval_id", "start_s", "end_s", "source_frame_range")
        if not isinstance(reference, dict) or set(reference) != set(parent_fields):
            raise ValueError("派生准入必须精确引用父区间")
        parents = [
            r
            for r in report["routes"][route]["intervals"]
            if r["interval_id"] == reference["interval_id"] and r["decision"] == "pass"
        ]
        if len(parents) != 1:
            raise ValueError("派生准入父区间当前未获准标注")
        parent = admission_record(report, route, snapshot, parents[0])
        if reference != {k: parent[k] for k in parent_fields}:
            raise ValueError("派生准入父区间被修改")
        verify_interval_admission(parent, route=route, config=config)
        frame_range = entry.get("source_frame_range")
        if (
            not isinstance(frame_range, list)
            or len(frame_range) != 2
            or entry != derived_admission_record(parent, report, *frame_range)
        ):
            raise ValueError("派生准入范围、用途或证据版本被修改")
        return True
    matching = [
        r for r in report["routes"][route]["intervals"] if r["interval_id"] == entry.get("interval_id")
    ]
    if len(matching) != 1 or matching[0]["decision"] != "pass":
        raise ValueError("该区间当前未获准标注")
    expected = admission_record(report, route, snapshot, matching[0])
    if any(entry.get(k) != value for k, value in expected.items()):
        raise ValueError("区间准入范围、用途或证据版本被修改")
    key = digest({"source_sha256": entry["source_sha256"], "recipe": technical_identity(config)})
    if key != report.get("technical_key") or key != entry.get("technical_key"):
        raise ValueError("技术扫描配方已改变，需重新预检")
    verify_source_identity(entry["video_path"], entry["source_sha256"])
    return True
