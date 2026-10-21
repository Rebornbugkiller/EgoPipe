"""批处理和不可变批次存储。源文件只读，逐帧数据按时间索引查询。"""

import importlib.metadata
import json
import math
import re
import sqlite3
import time
import uuid
from collections import Counter
from pathlib import Path

from ..contracts import digest, file_digest
from ..geometry import load_hand_track
from ..store import write_json
from . import READABLE_SCHEMAS, SCHEMA, VERSION
from .metrics import coordinate_frames, events_from_frames
from .settings import validate
from .vision import inspect_video, load_timestamp_map

INPUT_PATHS = ("video_path", "hands_path", "calibration_path", "camera_path", "raw_hands_path", "timestamp_map_path")
OPTIONAL_GEOMETRY_PATHS = ("camera_path", "raw_hands_path")


def capabilities(report):
    """旧快照只在响应中补能力声明，绝不改写历史文件。"""
    return report.get("geometry", {}).get("capabilities", {
        "camera_pose": False, "world_fusion": False,
        "raw_comparison": False, "distance_statistics": False,
    })


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_jsonl(path):
    def reject(value):
        raise ValueError(f"JSON 不允许 {value}")
    rows = [json.loads(line, parse_constant=reject) for line in Path(path).read_text().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("JSONL 每行必须是对象")
    return rows


def collect(manifest):
    rows, seen = read_jsonl(manifest), set()
    if not rows:
        raise ValueError("质检清单为空")
    for row in rows:
        sid = row.get("id")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid) or sid in seen:
            raise ValueError("清单 id 必须唯一且只含字母、数字、点、下划线、短横线")
        seen.add(sid)
        for key in INPUT_PATHS:
            value = row.get(key)
            if value is None and key not in ("video_path", "hands_path"):
                continue
            if not isinstance(value, str) or not value or "://" in value:
                raise ValueError(f"{key} 必须为本地路径")
            row[key] = str((Path(manifest).resolve().parent / Path(value).expanduser()).resolve())
        if row.get("split", "unassigned") not in ("calibration", "validation", "unassigned"):
            raise ValueError("split 只能是 calibration、validation 或 unassigned")
        if "recording_id" in row and (not isinstance(row["recording_id"], str) or not row["recording_id"]):
            raise ValueError("recording_id 必须为非空字符串")
    return rows


def fingerprints(source, keys=("video_path", "hands_path", "calibration_path", "timestamp_map_path")):
    return {key: {"path": source[key], "sha256": file_digest(source[key]),
                  "size_bytes": Path(source[key]).stat().st_size,
                  "mtime_ns": Path(source[key]).stat().st_mtime_ns}
            for key in keys if source.get(key)}


def optional_fingerprints(source):
    result, errors = {}, []
    for key in OPTIONAL_GEOMETRY_PATHS:
        if source.get(key):
            try:
                result.update(fingerprints(source, (key,)))
            except (OSError, ValueError) as exc:
                errors.append({"capability": key, "message": str(exc)})
    return result, errors


def init_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
          CREATE TABLE frames(source_id TEXT, frame_index INTEGER, timestamp_s REAL, payload TEXT,
                              PRIMARY KEY(source_id,frame_index));
          CREATE INDEX frame_time ON frames(source_id,timestamp_s);
          CREATE TABLE reviews(seq INTEGER PRIMARY KEY AUTOINCREMENT, created_s REAL, payload TEXT);
        """)


def run(manifest, output, config=None, progress=None):
    cfg = validate(config)
    sources = collect(manifest)
    root = Path(output).resolve()
    # 防止输出路径是源文件所在目录的替代路径；每次只写新批次。
    for source in sources:
        if any(Path(source[key]) == root or Path(source[key]).is_relative_to(root)
               for key in INPUT_PATHS if source.get(key)):
            raise ValueError("输入文件不能位于质检输出目录内")
    run_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    snapshot = root / "hand-qc-runs" / run_id
    snapshot.mkdir(parents=True, exist_ok=False)
    init_db(snapshot / "frames.sqlite")
    write_json(snapshot / "config.json", cfg)
    packages = {}
    for name in ("numpy", "av", "opencv-contrib-python"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    provenance = {"schema_version": SCHEMA, "version": VERSION, "run_id": run_id,
                  "manifest_sha256": file_digest(manifest), "config_sha256": digest(cfg),
                  "code_sha256": digest({p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")}),
                  "packages": packages, "is_ground_truth": False, "calibrated": False}
    write_json(snapshot / "provenance.json", provenance)
    reports = []
    started = time.monotonic()
    for index, source in enumerate(sources):
        if progress:
            progress({"phase": "检查视频", "source_id": source["id"], "completed": index, "total": len(sources)})
        item_started = time.monotonic()
        report = {"source_id": source["id"], "source": source, "run_id": run_id, "schema_version": SCHEMA,
                  "status": "failed", "errors": [], "events": [], "coverage": {},
                  "source_fingerprints": {}, "is_ground_truth": False, "calibrated": False}
        frames = []
        try:
            before = fingerprints(source)
            optional_before, optional_errors = optional_fingerprints(source)
            report["source_fingerprints"] = {**before, **optional_before}
            report["recording_id"] = source.get("recording_id", before["video_path"]["sha256"])
            track = load_hand_track(source["hands_path"])
            timestamp_map = load_timestamp_map(source, track)
            clip = source.get("clip")
            if clip and timestamp_map is not None:
                raise ValueError("clip 与回放时间映射不能同时声明")
            if clip:
                if (not isinstance(clip, dict) or clip.get("coordinate_scope") != "independent_clip" or
                        type(clip.get("frame_start")) is not int or clip["frame_start"] < 0 or
                        type(clip.get("frame_end")) is not int or
                        clip["frame_end"] - clip["frame_start"] != len(track.timestamps_s) or
                        not len(track.timestamps_s) or clip.get("start_s") != float(track.timestamps_s[0]) or
                        not isinstance(clip.get("end_s"), (int, float)) or not math.isfinite(clip["end_s"]) or
                        clip["end_s"] <= float(track.timestamps_s[-1])):
                    raise ValueError("虚拟片段契约不匹配")
            offset = clip["frame_start"] if clip else 0
            breaks = source.get("break_frames", [])
            frames = coordinate_frames(track, cfg, offset, breaks)
            image = inspect_video(source, track, frames, cfg, timestamp_map)
            report["vision"] = image
            if image["timeline_status"] == "aligned" and image["detected_break_frames"]:
                revised = coordinate_frames(track, cfg, offset, sorted(set(breaks + image["detected_break_frames"])))
                for original, fresh in zip(frames, revised, strict=True):
                    for hand, corrected in zip(original["hands"], fresh["hands"], strict=True):
                        visual_metrics = {k: v for k, v in hand["metrics"].items()
                                          if k in ("flow_residual", "freeze_motion")}
                        hand.update(segment_id=corrected["segment_id"],
                                    metrics={**corrected["metrics"], **visual_metrics},
                                    flags=corrected["flags"])
            if image["timeline_status"] != "aligned":
                # 错帧时撤回全部图像证据，仍保留只依赖标注的诊断。
                frames = coordinate_frames(track, cfg, offset, breaks)
                for frame in frames:
                    frame["image_status"] = "timeline_unavailable"
            if clip:
                frames[-1]["end_s"] = clip["end_s"]
            if timestamp_map is not None:
                for i, frame in enumerate(frames):
                    frame["source_frame_index"] = int(timestamp_map["source_frame_indices"][i])
                    frame["video_timestamp_s"] = float(timestamp_map["preview_timestamps_s"][i])
            from .geometry_view import enrich_frames

            geometry_source = dict(source)
            if image["timeline_status"] == "aligned":
                geometry_source["break_frames"] = sorted(set(breaks + image["detected_break_frames"]))
            report["geometry"] = enrich_frames(geometry_source, track, frames, cfg)
            final_optional, final_errors = optional_fingerprints(source)
            changed_optional = [key for key in OPTIONAL_GEOMETRY_PATHS
                                if optional_before.get(key) != final_optional.get(key)]
            if changed_optional:
                # 可选输入在检查期间变化，仅撤回扩展几何；已有手部诊断仍有效。
                for key in changed_optional:
                    geometry_source.pop(key, None)
                report["geometry"] = enrich_frames(geometry_source, track, frames, cfg)
            geometry_errors = report["geometry"].setdefault("errors", [])
            for error in optional_errors + final_errors:
                if error not in geometry_errors:
                    geometry_errors.append(error)
            report["geometry"]["errors"].extend(
                {"capability": key, "message": "可选输入在检查期间变化，已撤回对应能力"}
                for key in sorted(set(changed_optional)))
            if report["geometry"]["errors"]:
                report["geometry"]["status"] = "partial"
            report["scale_status"] = track.scale_status
            report["scale_id"] = track.scale_id
            report["start_s"], report["end_s"] = frames[0]["timestamp_s"], frames[-1]["end_s"]
            image_counts = Counter(frame["image_status"] for frame in frames)
            hand_counts = Counter(hand["projection_state"] for frame in frames for hand in frame["hands"])
            report["coverage"] = {
                "coordinate_frames": len(frames), "image_frame_states": dict(image_counts),
                "hand_projection_states": dict(hand_counts),
                "valid_hand_frames": int(track.valid.sum()), "inferred_hand_frames": int(track.inferred.sum()),
                "flow_checked_hand_pairs": sum(h["flow_state"] == "checked" for f in frames for h in f["hands"]),
                "unobservable_hand_frames": sum(h["flow_state"] != "checked"
                                               for f in frames for h in f["hands"]),
                "unchecked_intervals": unchecked_intervals(frames),
            }
            report["events"] = events_from_frames(source["id"], frames, cfg)
            report["errors"].extend(image["errors"])
            report["status"] = "complete" if image_counts.get("checked", 0) == len(frames) else "partial"
            if report["geometry"].get("errors"):
                report["status"] = "partial"
            if fingerprints(source) != before:
                raise ValueError("source_changed_during_check")
        except Exception as exc:
            report["status"] = "failed"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            report["events"] = []
            report.pop("geometry", None)
            frames = []
        report["elapsed_s"] = time.monotonic() - item_started
        with sqlite3.connect(snapshot / "frames.sqlite") as db:
            db.executemany("INSERT INTO frames VALUES(?,?,?,?)",
                           ((source["id"], f["frame_index"], f["timestamp_s"], json_text(f)) for f in frames))
        reports.append(report)
        write_json(snapshot / "reports.json", reports)
        if progress:
            progress({"phase": "视频检查已结束", "source_id": source["id"], "completed": index + 1,
                      "total": len(sources), "source_status": report["status"]})
    counts = Counter(r["status"] for r in reports)
    duration = sum(r.get("end_s", 0) - r.get("start_s", 0) for r in reports if r["status"] != "failed")
    elapsed = time.monotonic() - started
    summary = {"schema_version": SCHEMA, "run_id": run_id, "snapshot": str(snapshot), "sources": len(reports),
               "statuses": dict(counts), "events": sum(len(r["events"]) for r in reports),
               "elapsed_s": elapsed, "video_duration_s": duration,
               "processing_seconds_per_video_hour": elapsed * 3600 / duration if duration else None,
               "is_ground_truth": False, "calibrated": False,
               "note": "complete 仅表示执行完整，不表示标注合格；阈值未完成人工校准。"}
    write_json(snapshot / "summary.json", summary)
    write_json(root / "hand-qc-latest.json", {"run_id": run_id})
    return summary


def unchecked_intervals(frames):
    intervals = []
    for frame in frames:
        state = frame["image_status"]
        if state == "checked":
            continue
        if intervals and intervals[-1]["state"] == state and intervals[-1]["last_frame"] == frame["frame_index"] - 1:
            intervals[-1].update(end_s=frame["end_s"], last_frame=frame["frame_index"])
        else:
            intervals.append({"state": state, "start_s": frame["timestamp_s"], "end_s": frame["end_s"],
                              "first_frame": frame["frame_index"], "last_frame": frame["frame_index"]})
    return intervals


def open_run(root):
    root = Path(root).resolve()
    if (root / "summary.json").is_file() and (root / "frames.sqlite").is_file():
        snapshot = root
    else:
        run_id = json.loads((root / "hand-qc-latest.json").read_text())["run_id"]
        if not re.fullmatch(r"[A-Za-z0-9-]+", run_id):
            raise ValueError("批次标识无效")
        snapshot = root / "hand-qc-runs" / run_id
    provenance = json.loads((snapshot / "provenance.json").read_text())
    if provenance.get("schema_version") not in READABLE_SCHEMAS:
        raise ValueError("此批次使用旧版质检格式，请用当前配置重新运行；历史文件保留在原目录")
    reports = json.loads((snapshot / "reports.json").read_text())
    for report in reports:
        report["schema_version"] = provenance["schema_version"]
        report["capabilities"] = capabilities(report)
    return snapshot, {r["source_id"]: r for r in reports}


def frame_window(snapshot, sid, start, end, limit=2000):
    if not all(math.isfinite(v) for v in (start, end)) or end <= start or end - start > 30:
        raise ValueError("帧查询窗口必须在 0 到 30 秒内")
    with sqlite3.connect(Path(snapshot) / "frames.sqlite") as db:
        rows = db.execute("SELECT payload FROM frames WHERE source_id=? AND timestamp_s>=? AND timestamp_s<? "
                          "ORDER BY frame_index LIMIT ?", (sid, start, end, limit + 1)).fetchall()
    return {"frames": [json.loads(row[0]) for row in rows[:limit]], "truncated": len(rows) > limit}


def exact_frame(snapshot, sid, *, index=None, timestamp=None):
    if (index is None) == (timestamp is None):
        raise ValueError("请选择帧号或时间")
    with sqlite3.connect(Path(snapshot) / "frames.sqlite") as db:
        if index is not None:
            if type(index) is not int or index < 0:
                raise ValueError("帧号无效")
            row = db.execute("SELECT payload FROM frames WHERE source_id=? AND frame_index=?", (sid, index)).fetchone()
        else:
            if not math.isfinite(timestamp):
                raise ValueError("时间必须为有限秒数")
            row = db.execute("SELECT payload FROM frames WHERE source_id=? AND timestamp_s<=? ORDER BY timestamp_s DESC LIMIT 1",
                             (sid, timestamp)).fetchone()
    if row is None:
        raise ValueError("该时间或帧号没有标注帧")
    result = json.loads(row[0])
    if timestamp is not None and not result["timestamp_s"] <= timestamp < result["end_s"]:
        raise ValueError("时间超出可用帧范围")
    return result
