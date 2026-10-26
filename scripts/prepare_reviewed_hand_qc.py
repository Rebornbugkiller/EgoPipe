#!/usr/bin/env python3
"""把已完成的长视频标注提交转成可追溯的手部质检清单；不运行模型或改写标签。"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import uuid
from pathlib import Path

import numpy as np

from ego_pipeline.contracts import Task, digest, file_digest, validate_allowed_intervals
from ego_pipeline.geometry import load_camera_track, load_hand_track
from ego_pipeline.precheck.settings import load_settings
from ego_pipeline.store import TaskStore
from ego_pipeline.video_segments import segment_index

IMPORT_SCHEMA = "ego.reviewed_hand_qc_import.v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def local_path(value):
    require(isinstance(value, str) and Path(value).is_absolute(), "证据和产物必须使用绝对本地路径")
    path = Path(value).resolve()
    require(path.is_file(), f"缺少证据或产物：{path}")
    return path


def submitted_settings(path, expected_key):
    """Only the current technical recipe can authorize new imports."""
    config = load_settings(path)
    require(digest(config) == expected_key, "准入回执与提交时的冻结配置身份不一致")
    return config


class Evidence:
    def __init__(self):
        self.stamps = {}
        self.hashes = {}

    def watch(self, path):
        path = Path(path).resolve()
        s = path.stat()
        stamp = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        require(path not in self.stamps or self.stamps[path] == stamp, f"准备期间文件发生变化：{path}")
        self.stamps[path] = stamp
        return path

    def sha(self, path):
        path = self.watch(path)
        if path not in self.hashes:
            self.hashes[path] = file_digest(path)
        self.watch(path)
        return self.hashes[path]

    def json(self, path):
        path = self.watch(path)
        value = json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(
            ValueError(f"JSON 不允许 {x}")))
        self.sha(path)
        self.watch(path)
        return value

    def unchanged(self):
        for path in list(self.stamps):
            self.watch(path)


def admitted_sources(path, evidence):
    receipt = evidence.json(path)
    require(receipt.get("schema_version") == "ego.handpose.precheck-admission.v2",
            "只接受新版技术准入回执；旧内容预检结果已退役")
    return admitted_interval_sources(receipt, evidence)


def admitted_interval_sources(receipt, evidence):
    """核对提交时的 v2 区间证明，不把后来的复核状态倒写到历史提交。"""
    require(receipt.get("route") == "handpose"
            and re.fullmatch(r"[0-9a-f]{32}", receipt.get("admission_id", "")) is not None
            and timestamp(receipt.get("verified_at")), "v2 准入回执身份无效")
    records = receipt.get("records")
    require(isinstance(records, list) and records and type(receipt.get("verified")) is int
            and receipt["verified"] == len(records), "v2 准入回执数量不一致")
    config_path, manifest = local_path(receipt["precheck_config"]), local_path(receipt["manifest"])
    require(evidence.sha(config_path) == receipt.get("precheck_config_sha256")
            and evidence.sha(manifest) == receipt.get("manifest_sha256"), "v2 准入清单或配置已变化")
    config = submitted_settings(config_path, receipt.get("settings_key"))
    require(config["mode"] == "enforce" and digest(config) == receipt.get("settings_key"),
            "v2 准入配置不一致")
    entries = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    require(len(entries) == len(records), "v2 清单和回执数量不一致")
    by_id, seen, snapshots = {}, set(), set()
    for entry, record in zip(entries, records, strict=True):
        sid, eid = record.get("source_id"), record.get("entry_id")
        require(isinstance(sid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid)
                and isinstance(eid, str) and eid and eid not in seen, "v2 准入标识无效或重复")
        seen.add(eid)
        require(all(record.get(k) == v for k, v in entry.items())
                and record.get("schema_version") == "ego.precheck.v2"
                and record.get("route") == "handpose" and record.get("decision") == "pass",
                "v2 准入记录不一致")
        snapshot = Path(record["snapshot"]).resolve()
        snapshots.add(snapshot)
        report_path = local_path(record["report_path"])
        require(report_path == (snapshot / "reports" / (sid + ".json")).resolve()
                and evidence.sha(report_path) == record.get("report_sha256"), "v2 准入报告身份不一致")
        report = evidence.json(report_path)
        require(evidence.json(snapshot / "config.json") == config, "v2 快照配置不一致")
        source = report["source"]
        parent = record.get("admission_parent")
        target_id = parent.get("interval_id") if isinstance(parent, dict) else record.get("interval_id")
        matches = [item for item in report["routes"]["handpose"].get("intervals", [])
                   if item.get("interval_id") == target_id]
        require(len(matches) == 1 and matches[0].get("decision") == "pass"
                and matches[0] == record.get("technical_result"), "v2 获准父区间与报告不一致")
        if parent is not None:
            from ego_pipeline.precheck.output import PARENT_FIELDS, admission_record, derived_admission_record

            require(isinstance(parent, dict) and set(parent) == set(PARENT_FIELDS), "v2 父区间引用无效")
            authorized = admission_record(report, "handpose", snapshot, matches[0])
            require(parent == {key: authorized[key] for key in PARENT_FIELDS}, "v2 父区间引用与报告不一致")
            archive = report.get("analysis_artifacts", {})
            archive_root = Path(archive.get("directory", "")).resolve()
            require(bool(archive.get("files")), "v2 派生区间缺少源帧证据")
            for name, sha in archive["files"].items():
                artifact = (archive_root / name).resolve()
                require(artifact.is_relative_to(archive_root) and evidence.sha(artifact) == sha,
                        "v2 派生区间源帧证据已变化")
            frames = record.get("source_frame_range")
            require(isinstance(frames, list) and len(frames) == 2, "v2 子区间源帧范围无效")
            require(entry == derived_admission_record(authorized, report, *frames)
                    and record.get("technical_result_scope") == "authorized_parent_interval",
                    "v2 派生送标区间超出父授权或证据不一致")
        else:
            require(all(matches[0].get(k) == record.get(k)
                        for k in ("start_s", "end_s", "source_frame_range")), "v2 获准区间与报告不一致")
        require(source["source_id"] == sid and source["video_path"] == record["video_path"]
                and source["sha256"] == record.get("source_sha256")
                and report["report_id"] == record.get("report_id")
                and report["analysis_key"] == record.get("analysis_key")
                # The stored receipt/report bind the submission-time policy. Recomputing
                # its code hash here would invalidate real results after every release.
                and report["policy_key"] == record.get("policy_key")
                and report["rules_revision"] == record.get("rules_revision") == config["technical_revision"]
                and source.get("provenance", {}) == record.get("provenance", {})
                and record.get("validation_status") == "engineering_only", "v2 源或策略身份不一致")
        video = local_path(record["video_path"])
        require(evidence.sha(video) == source["sha256"], "原片已变化，不能导入标注")
        proof = by_id.setdefault(sid, {"record": record, "records": [], "report": report,
            "video": str(video), "admission_basis": "technical",
            "report_sha256": evidence.sha(report_path)})
        require(proof["record"]["source_sha256"] == record["source_sha256"]
                and proof["report_sha256"] == record["report_sha256"], "v2 同源区间身份不一致")
        proof["records"].append(record)
    require(len(snapshots) == 1, "v2 准入回执不能混合快照")
    for proof in by_id.values():
        proof["allowed_intervals"] = sorted(({key: record[key] for key in
            ("entry_id", "interval_id", "start_s", "end_s", "source_frame_range")}
            for record in proof["records"]), key=lambda row: row["start_s"])
        validate_allowed_intervals(proof["allowed_intervals"])
    return receipt, by_id


class CommittedTasks:
    def __init__(self, root, evidence):
        require(Path(root).is_dir(), "任务账本目录不存在")
        self.store, self.evidence = TaskStore(root), evidence
        self.cache, self.visiting = {}, set()

    def get(self, key, *, stage=None, session_id=None):
        if key not in self.cache:
            require(key not in self.visiting, "任务依赖存在循环")
            self.visiting.add(key)
            raw = self.evidence.json(self.store.directory(key) / "success.json")
            task = Task.from_dict(raw["task"])
            require(task.key == key and raw.get("task_key") == key and raw.get("status") == "succeeded",
                    "成功提交的任务键或状态不一致")
            attempt = raw.get("attempt_id", "")
            require(re.fullmatch(r"[0-9a-f]{32}", attempt) is not None, "成功提交缺少有效尝试编号")
            own_output = (self.store.directory(key) / "attempts" / attempt / "output").resolve()
            for info in raw["artifacts"].values():
                artifact = local_path(info["path"])
                require(artifact.is_relative_to(own_output), "产物不在成功尝试目录内")
                self.evidence.watch(artifact)
            verified = self.store.lookup(key, verify=True)
            require(verified is not None and verified == raw, "任务产物哈希校验失败或提交发生变化")
            for dependency in task.upstream.values():
                self.get(dependency)
            self.cache[key] = raw, task
            self.visiting.remove(key)
        raw, task = self.cache[key]
        require((stage is None or task.stage == stage) and (session_id is None or task.session_id == session_id),
                "上游任务类型或会话不匹配")
        return raw, task

    def artifact(self, key, name, *, stage=None, session_id=None):
        raw, _ = self.get(key, stage=stage, session_id=session_id)
        require(name in raw["artifacts"], f"成功任务缺少 {name} 产物")
        return str(local_path(raw["artifacts"][name]["path"]))


def same_path(actual, expected):
    require(local_path(actual) == local_path(expected), "任务输入没有绑定对应上游提交产物")


def clip_row(cid, sid, result, plan, proof, receipt, receipt_path, tasks, evidence, run_root, summary):
    committed, task = tasks.get(result["task_key"], stage="export", session_id=cid)
    require(result.get("attempt_id") == committed["attempt_id"]
            and result.get("artifacts") == committed["artifacts"], "运行摘要不是当前成功导出提交")
    inputs, upstream = task.inputs, task.upstream
    provenance_path = tasks.artifact(task.key, "provenance")
    provenance = evidence.json(provenance_path)
    clip = inputs["session"]["clip"]
    if "records" in proof:
        candidates = [record for record in proof["records"]
                      if record["interval_id"] == clip.get("admission_interval", {}).get("interval_id")]
        require(len(candidates) == 1, "标注片段没有对应的区间准入证明")
        record = candidates[0]
        require(record["source_frame_range"][0] <= clip["frame_start"] < clip["frame_end"]
                <= record["source_frame_range"][1]
                and record["start_s"] <= clip["start_s"] < clip["end_s"] <= record["end_s"],
                "标注片段超出获准区间")
        proof = {**proof, "record": record, "admission_basis": "technical"}
    require(clip == result.get("clip") == provenance["session"]["clip"]
            and provenance["session"] == inputs["session"] and clip["clip_id"] == cid
            and clip["source_id"] == sid and clip["coordinate_scope"] == "independent_clip"
            and clip["coordinate_segment_id"] == cid and clip["calibration_group_id"] == sid
            and clip["source_fingerprint"] == proof["record"]["source_sha256"]
            and clip == plan["clips"][cid], "导出片段和原片计划不一致")
    require(provenance["upstream"] == upstream and provenance["code_version"] == task.code_version
            and provenance["input_fingerprints"] == inputs["fingerprints"]
            and inputs["fingerprints"]["video_path"] == proof["record"]["source_sha256"],
            "导出来源指纹或上游记录不一致")
    same_path(inputs["session"]["video_path"], proof["video"])
    index_path = tasks.artifact(upstream["index"], "index", stage="index", session_id=cid)
    calibration_path = tasks.artifact(upstream["calibration"], "calibration", stage="calibration", session_id=sid)
    camera_path = tasks.artifact(upstream["camera"], "camera", stage="camera", session_id=cid)
    for name, expected in (("index_path", index_path), ("calibration_path", calibration_path),
                           ("camera_path", camera_path)):
        same_path(inputs[name], expected)
    require(provenance["calibration"] == evidence.json(calibration_path), "导出内参与成功标定产物不一致")
    _, index_task = tasks.get(upstream["index"])
    source_index_path = tasks.artifact(index_task.upstream["source_index"], "index", stage="index", session_id=sid)
    same_path(index_task.inputs["source_index_path"], source_index_path)
    same_path(plan["source_index_path"], source_index_path)
    require(index_task.inputs["session"]["clip"] == clip, "片段索引输入不一致")
    source_index, index = evidence.json(source_index_path), evidence.json(index_path)
    expected_index = segment_index(source_index, clip)
    require(index == expected_index, "片段索引没有保留完整原片 PTS 或帧区间")
    _, calibration_task = tasks.get(upstream["calibration"])
    require(calibration_task.upstream["index"] == index_task.upstream["source_index"], "标定未绑定同一原片索引")
    same_path(calibration_task.inputs["index_path"], source_index_path)
    _, camera_task = tasks.get(upstream["camera"])
    require(camera_task.inputs["session"]["clip"] == clip
            and camera_task.upstream["index"] == upstream["index"]
            and camera_task.upstream["calibration"] == upstream["calibration"], "相机上游不属于当前片段")
    for name, expected in (("index_path", index_path), ("calibration_path", calibration_path)):
        same_path(camera_task.inputs[name], expected)
    hand_keys = sorted((k for k in upstream if k.startswith("hands_")), key=lambda k: int(k[6:]))
    expected_hands, next_frame = [], 0
    for key in hand_keys:
        raw_path = tasks.artifact(upstream[key], "hands", stage="hands", session_id=cid)
        _, hand_task = tasks.get(upstream[key])
        require(hand_task.inputs["session"]["clip"] == clip and int(key[6:]) == next_frame
                and hand_task.inputs["frame_start"] == next_frame
                and hand_task.upstream["index"] == upstream["index"]
                and hand_task.upstream["calibration"] == upstream["calibration"], "手部批次上游或帧区间不连续")
        end = hand_task.inputs["frame_end"]
        require(type(end) is int and end > next_frame
                and np.array_equal(load_hand_track(raw_path).timestamps_s, index["timestamps_s"][next_frame:end]),
                "原始手部批次 PTS 与片段索引不一致")
        for name, expected in (("index_path", index_path), ("calibration_path", calibration_path)):
            same_path(hand_task.inputs[name], expected)
        expected_hands.append(raw_path)
        next_frame = end
    require(next_frame == index["frame_count"] and inputs["hand_paths"] == expected_hands, "原始手部批次覆盖不完整")
    temporal = upstream["hand_temporal"]
    filtered_stage = tasks.artifact(temporal, "hands", stage="hand_temporal", session_id=cid)
    _, temporal_task = tasks.get(temporal)
    require(temporal_task.inputs["hand_paths"] == expected_hands
            and temporal_task.upstream == {k: v for k, v in upstream.items()
                                          if k in {"index", "calibration"} or k.startswith("hands_")},
            "平滑任务没有绑定当前片段原始结果")
    same_path(temporal_task.inputs["index_path"], index_path)
    same_path(temporal_task.inputs["calibration_path"], calibration_path)
    same_path(inputs["hand_temporal_path"], filtered_stage)
    same_path(inputs["hand_temporal_provenance_path"], tasks.artifact(temporal, "provenance"))
    require(provenance["hand_temporal"] == evidence.json(tasks.artifact(temporal, "provenance"))
            and provenance["exported_hand_variant"] == "filtered" and provenance["hand_temporal"]["enabled"] is True,
            "导出没有保留平滑方案来源")
    hands_path, raw_path = tasks.artifact(task.key, "hands"), tasks.artifact(task.key, "hands_raw")
    filtered, raw = load_hand_track(hands_path), load_hand_track(raw_path)
    camera = load_camera_track(camera_path)
    require(len(filtered.timestamps_s) > 0 and all(np.array_equal(t, index["timestamps_s"])
            for t in (filtered.timestamps_s, raw.timestamps_s, camera.timestamps_s)),
            "raw、filtered、相机和索引时间轴必须逐位相同")
    require(np.array_equal(filtered.valid, raw.valid) and np.array_equal(filtered.inferred, raw.inferred)
            and (filtered.scale_status, filtered.scale_id) == (raw.scale_status, raw.scale_id),
            "平滑结果改变了有效性或尺度契约")
    metadata = proof["record"].get("provenance", {}).get("metadata", {})
    source_status = summary["sources"][sid]["status"]
    return {"id": cid, "recording_id": sid, "video_id": metadata.get("video_id", sid), "video_path": proof["video"],
            "hands_path": hands_path, "raw_hands_path": raw_path, "calibration_path": calibration_path,
            "camera_path": camera_path, "clip": clip,
            "category": [metadata[k] for k in ("level1", "level2") if metadata.get(k)],
            "source_provenance": proof["record"].get("provenance", {}),
            "provenance": proof["record"].get("provenance", {}),
            "import_id": proof["record"].get("provenance", {}).get("catalog_import_id"),
            "source_sha256": proof["record"]["source_sha256"],
            "precheck_admission": {"schema_version": receipt["schema_version"], "receipt_path": str(receipt_path),
                "receipt_sha256": evidence.sha(receipt_path), "admission_id": receipt["admission_id"],
                "verified_at": receipt["verified_at"], "snapshot": proof["record"]["snapshot"],
                "settings_key": receipt["settings_key"], "scope": "technical_at_submission",
                "source_id": sid, "source_sha256": proof["record"]["source_sha256"],
                "report_id": proof["record"]["report_id"], "report_path": proof["record"]["report_path"],
                "report_sha256": proof["report_sha256"], "admission_basis": "technical",
                **{k: proof["record"][k] for k in ("entry_id", "interval_id", "start_s", "end_s",
                    "source_frame_range", "admission_basis", "validation_status")
                   if k in proof["record"]}},
            "annotation_import": {"schema_version": IMPORT_SCHEMA, "run_dir": str(run_root),
                "run_id": summary["run_id"], "task_key": task.key, "attempt_id": committed["attempt_id"],
                "export_provenance_path": provenance_path, "export_provenance_sha256": evidence.sha(provenance_path),
                "batch_finished": True, "source_status": source_status,
                "source_complete": source_status == "succeeded" and ("allowed_intervals" not in proof
                    or sum(r["source_frame_range"][1] - r["source_frame_range"][0]
                           for r in proof["allowed_intervals"]) == source_index["frame_count"]),
                "processing_scope": "admitted_intervals" if "allowed_intervals" in proof else "full_source",
                "admitted_intervals_complete": source_status == "succeeded",
                "batch_status": "complete" if all(s["status"] == "succeeded"
                    for s in summary["sources"].values()) else "partial",
                "is_ground_truth": False, "annotation_quality_accepted": False}}


def prepare(run_dir, admission_receipt, output):
    run_root, receipt_path = Path(run_dir).resolve(), local_path(str(Path(admission_receipt).absolute()))
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("质检输入清单已存在，拒绝覆盖")
    evidence = Evidence()
    receipt, admitted = admitted_sources(receipt_path, evidence)
    summary = evidence.json(run_root / "latest-run.json")
    require(summary.get("scheduler") == "long_video" and summary.get("termination_reason") == "completed"
            and timestamp(summary.get("started_at")) and timestamp(summary.get("finished_at"))
            and summary["finished_at"] >= summary["started_at"], "仅支持完整结束的 long_video 运行")
    require(receipt["verified_at"] <= summary["started_at"],
            "质检准入必须在几何任务启动之前核验")
    require(set(summary["sources"]) == set(admitted), "几何原片集合与准入回执不一致")
    tasks = CommittedTasks(summary.get("config", {}).get("task_store_root") or run_root, evidence)
    rows, leaves = [], set()
    for sid in sorted(admitted):
        source = summary["sources"][sid]
        require(source.get("source_id") == sid and isinstance(source.get("clip_ids", []), list), "原片摘要无效")
        if not source.get("clip_ids"):
            require(source["status"] != "succeeded", "成功原片缺少叶子片段")
            continue
        plan = evidence.json(run_root / "source-plans" / (sid + ".json"))
        require(plan["source_id"] == sid and plan["fingerprints"]["video_path"]
                == admitted[sid]["record"]["source_sha256"], "原片计划与准入指纹不一致")
        plan["clips"] = {clip["clip_id"]: clip for clip in plan["segments"]}
        require(len(plan["clips"]) == len(plan["segments"])
                and set(source["clip_ids"]) == set(plan["clips"])
                and len(source["clip_ids"]) == len(set(source["clip_ids"])), "最终叶子片段集合不一致")
        full_index = evidence.json(local_path(plan["source_index_path"]))
        allowed = admitted[sid].get("allowed_intervals")
        if allowed is None:
            next_source_frame = 0
            for clip in sorted(plan["segments"], key=lambda c: c["frame_start"]):
                require(clip["frame_start"] == next_source_frame, "原片叶子计划存在重叠或漏帧")
                segment_index(full_index, clip)
                next_source_frame = clip["frame_end"]
            require(next_source_frame == full_index["frame_count"], "原片叶子计划未完整覆盖原片")
        else:
            require(plan.get("allowed_intervals") == allowed, "片段计划的区间白名单与准入不一致")
            checked = 0
            for interval in allowed:
                next_source_frame = interval["source_frame_range"][0]
                children = sorted((clip for clip in plan["segments"]
                    if clip.get("admission_interval") == interval), key=lambda clip: clip["frame_start"])
                for clip in children:
                    require(clip["frame_start"] == next_source_frame
                            and clip["frame_end"] <= interval["source_frame_range"][1],
                            "获准区间叶子计划存在重叠、漏帧或越界")
                    segment_index(full_index, clip)
                    next_source_frame = clip["frame_end"]
                    checked += 1
                require(next_source_frame == interval["source_frame_range"][1], "获准区间叶子计划覆盖不足")
            require(checked == len(plan["segments"]), "原片计划含未获准片段")
        for cid in sorted(source["clip_ids"], key=lambda k: plan["clips"][k]["frame_start"]):
            require(cid not in leaves, "不同原片重复引用同一叶子片段")
            leaves.add(cid)
            result = summary["sessions"].get(cid, {})
            require(not result.get("superseded_by_split"), "最终叶子片段仍被标为已替换")
            if result.get("status") != "succeeded":
                require(source["status"] != "succeeded", "成功原片包含未成功片段")
                continue
            rows.append(clip_row(cid, sid, result, plan, admitted[sid], receipt, receipt_path,
                                 tasks, evidence, run_root, summary))
    require(rows, "没有可验证的成功叶子片段，未生成质检清单")
    evidence.unchanged()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        evidence.unchanged()
        os.link(temporary, output)  # Atomic create without replacing a concurrently created manifest.
    finally:
        temporary.unlink(missing_ok=True)
    return {"output": str(output), "clips": len(rows), "source_videos": len({r["video_id"] for r in rows}),
            "batch_status": rows[0]["annotation_import"]["batch_status"], "annotation_quality_accepted": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--admission-receipt", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args.run_dir, args.admission_receipt, args.output), ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"无法准备手部质检清单：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
