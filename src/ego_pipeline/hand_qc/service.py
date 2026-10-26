"""批处理和不可变批次存储。源文件只读，逐帧数据按时间索引查询。"""

import importlib.metadata
import json
import math
import re
import shutil
import sqlite3
import time
import uuid
from collections import Counter
from pathlib import Path

from ..contracts import digest, file_digest
from ..geometry import load_hand_track
from ..store import write_json
from . import READABLE_SCHEMAS, SCHEMA, VERSION
from .metrics import iter_coordinate_frames
from .settings import validate
from .storage import init_db, iter_frames, write_frames
from .vision import load_timestamp_map, stream_inspect_video

INPUT_PATHS = (
    "video_path",
    "hands_path",
    "calibration_path",
    "camera_path",
    "raw_hands_path",
    "timestamp_map_path",
)
OPTIONAL_GEOMETRY_PATHS = ("camera_path", "raw_hands_path")


def capabilities(report):
    """返回已提交量化批次的几何能力声明。"""
    return report.get("geometry", {}).get(
        "capabilities",
        {
            "camera_pose": False,
            "world_fusion": False,
            "raw_comparison": False,
            "distance_statistics": False,
        },
    )


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_jsonl(path):
    def reject(value):
        raise ValueError(f"JSON 不允许 {value}")

    rows = [
        json.loads(line, parse_constant=reject)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("JSONL 每行必须是对象")
    return rows


def collect(manifest):
    rows, seen = read_jsonl(manifest), set()
    if not rows:
        raise ValueError("质检清单为空")
    for row in rows:
        sid = row.get("id")
        if (
            not isinstance(sid, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid)
            or sid in seen
        ):
            raise ValueError("清单 id 必须唯一且只含字母、数字、点、下划线、短横线")
        seen.add(sid)
        for key in INPUT_PATHS:
            value = row.get(key)
            if value is None and key not in ("video_path", "hands_path"):
                continue
            if not isinstance(value, str) or not value or "://" in value:
                raise ValueError(f"{key} 必须为本地路径")
            row[key] = str((Path(manifest).resolve().parent / Path(value).expanduser()).resolve())
        if "recording_id" in row and (not isinstance(row["recording_id"], str) or not row["recording_id"]):
            raise ValueError("recording_id 必须为非空字符串")
    return rows


def fingerprints(source, keys=("video_path", "hands_path", "calibration_path", "timestamp_map_path")):
    return {
        key: {
            "path": source[key],
            "sha256": file_digest(source[key]),
            "size_bytes": Path(source[key]).stat().st_size,
            "mtime_ns": Path(source[key]).stat().st_mtime_ns,
        }
        for key in keys
        if source.get(key)
    }


def optional_fingerprints(source):
    result, errors = {}, []
    for key in OPTIONAL_GEOMETRY_PATHS:
        if source.get(key):
            try:
                result.update(fingerprints(source, (key,)))
            except (OSError, ValueError) as exc:
                errors.append({"capability": key, "message": str(exc)})
    return result, errors


def run(manifest, output, config=None, progress=None):
    cfg = validate(config)
    sources = collect(manifest)
    root = Path(output).resolve()
    # 防止输出路径是源文件所在目录的替代路径；每次只写新批次。
    for source in sources:
        if any(
            Path(source[key]) == root or Path(source[key]).is_relative_to(root)
            for key in INPUT_PATHS
            if source.get(key)
        ):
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
    provenance = {
        "schema_version": SCHEMA,
        "version": VERSION,
        "run_id": run_id,
        "manifest_sha256": file_digest(manifest),
        "config_sha256": digest(cfg),
        "code_sha256": digest({p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")}),
        "packages": packages,
        "is_ground_truth": False,
    }
    write_json(snapshot / "provenance.json", provenance)
    reports = []
    started = time.monotonic()
    for index, source in enumerate(sources):
        if progress:
            progress(
                {"phase": "检查视频", "source_id": source["id"], "completed": index, "total": len(sources)}
            )
        item_started = time.monotonic()
        report = {
            "source_id": source["id"],
            "source": source,
            "run_id": run_id,
            "schema_version": SCHEMA,
            "status": "failed",
            "errors": [],
            "coverage": {},
            "source_fingerprints": {},
            "is_ground_truth": False,
        }
        stage = snapshot / (".staging-" + source["id"])
        try:
            before = fingerprints(source)
            optional_before, optional_errors = optional_fingerprints(source)
            report["source_fingerprints"] = {**before, **optional_before}
            report["recording_id"] = source.get("recording_id", before["video_path"]["sha256"])
            declared_sha = source.get("source_sha256") or source.get("provenance", {}).get("source_sha256")
            if declared_sha is not None and (
                not isinstance(declared_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_sha)
            ):
                raise ValueError("source_sha256 必须为整视频 SHA-256")
            if (
                declared_sha
                and not source.get("timestamp_map_path")
                and declared_sha != before["video_path"]["sha256"]
            ):
                raise ValueError("整视频来源 SHA-256 与当前媒体不匹配")
            track = load_hand_track(source["hands_path"])
            timestamp_map = load_timestamp_map(source, track)
            clip = source.get("clip")
            if clip and timestamp_map is not None:
                raise ValueError("clip 与回放时间映射不能同时声明")
            if clip and (
                not isinstance(clip, dict)
                or clip.get("coordinate_scope") != "independent_clip"
                or type(clip.get("frame_start")) is not int
                or clip["frame_start"] < 0
                or type(clip.get("frame_end")) is not int
                or clip["frame_end"] - clip["frame_start"] != len(track.timestamps_s)
                or not len(track.timestamps_s)
                or clip.get("start_s") != float(track.timestamps_s[0])
                or type(clip.get("end_s")) not in (float, int)
                or not math.isfinite(clip["end_s"])
                or clip["end_s"] <= float(track.timestamps_s[-1])
            ):
                raise ValueError("虚拟片段契约不匹配")
            offset = clip["frame_start"] if clip else 0
            breaks = list(source.get("break_frames", []))
            if timestamp_map is not None:
                import numpy as np

                breaks = sorted(
                    set(
                        breaks
                        + (np.flatnonzero(np.diff(timestamp_map["source_frame_indices"]) != 1) + 1).tolist()
                    )
                )
            # 先在未发布的分片中保存图像观测，完整核对时间轴后才能合并到正式数值。
            stage.mkdir()
            init_db(stage / "frames.sqlite")
            image = {}
            observed = stream_inspect_video(
                source, track, iter_coordinate_frames(track, cfg, offset, breaks), cfg, image, timestamp_map
            )
            write_frames(stage, source["id"], observed, cfg["row_group_size"])
            report["vision"] = image
            geometry_source = dict(source)
            if image["timeline_status"] == "aligned":
                geometry_source["break_frames"] = sorted(set(breaks + image["detected_break_frames"]))
            from .geometry_view import prepare_geometry

            source_indices = timestamp_map["source_frame_indices"] if timestamp_map is not None else None
            metadata, attach = prepare_geometry(
                geometry_source, track, cfg, source_frame_indices=source_indices
            )
            report["geometry"] = metadata
            final_optional, final_errors = optional_fingerprints(source)
            changed_optional = [
                key for key in OPTIONAL_GEOMETRY_PATHS if optional_before.get(key) != final_optional.get(key)
            ]
            for key in changed_optional:
                geometry_source.pop(key, None)
            if changed_optional:
                metadata, attach = prepare_geometry(
                    geometry_source, track, cfg, source_frame_indices=source_indices
                )
                report["geometry"] = metadata
            geometry_errors = metadata.setdefault("errors", [])
            for error in optional_errors + final_errors:
                if error not in geometry_errors:
                    geometry_errors.append(error)
            geometry_errors.extend(
                {"capability": key, "message": "可选输入在检查期间变化，已撤回对应能力"}
                for key in changed_optional
            )
            if geometry_errors:
                metadata["status"] = "partial"
            image_counts = Counter()
            hand_counts = Counter()
            flow_count = 0
            unchecked = []

            def final_rows():
                nonlocal flow_count
                visual = iter_frames(stage, source["id"]) if image["timeline_status"] == "aligned" else None
                for i, row in enumerate(
                    iter_coordinate_frames(track, cfg, offset, geometry_source.get("break_frames", breaks))
                ):
                    row["coordinate_unit"] = "relative_unit" if track.scale_status == "relative" else "m"
                    if visual is None:
                        row["image_status"] = "timeline_unavailable"
                    else:
                        seen = next(visual)
                        for key in ("image_status", "source_duration_s", "source_end_s"):
                            row[key] = seen.get(key)
                        if seen.get("source_end_s") is not None:
                            row["end_s"] = seen["source_end_s"]
                        for hand, observation in zip(row["hands"], seen["hands"], strict=True):
                            for key in (
                                "projected",
                                "projectable",
                                "projection_state",
                                "flow_state",
                                "flow_reliable_joints",
                                "flow_compute_reason",
                            ):
                                hand[key] = observation.get(key)
                            for name in ("flow_residual", "flow_observed_motion", "flow_projected_motion"):
                                hand["metrics"][name] = observation["metrics"][name]
                                item = hand["metrics"][name]
                                reason = (
                                    observation.get("flow_compute_reason")
                                    or "projection_texture_or_continuity_unavailable"
                                )
                                item["reasons"] = [None if good else reason for good in item["valid"]]
                    if clip and i == len(track.timestamps_s) - 1:
                        row["end_s"] = min(row["end_s"], clip["end_s"])
                    if timestamp_map is not None:
                        row["source_frame_index"] = int(timestamp_map["source_frame_indices"][i])
                        row["video_timestamp_s"] = float(timestamp_map["preview_timestamps_s"][i])
                    attach(row)
                    image_counts[row["image_status"]] += 1
                    hand_counts.update(h["projection_state"] for h in row["hands"])
                    flow_count += sum(h["flow_state"] == "checked" for h in row["hands"])
                    if row["image_status"] != "checked":
                        state = row["image_status"]
                        if (
                            unchecked
                            and unchecked[-1]["state"] == state
                            and unchecked[-1]["last_frame"] == i - 1
                            and abs(unchecked[-1]["end_s"] - row["timestamp_s"]) <= 1e-6
                        ):
                            unchecked[-1].update(end_s=row["end_s"], last_frame=i)
                        else:
                            unchecked.append(
                                {
                                    "state": state,
                                    "start_s": row["timestamp_s"],
                                    "end_s": row["end_s"],
                                    "first_frame": i,
                                    "last_frame": i,
                                }
                            )
                    report.setdefault("start_s", row["timestamp_s"])
                    report["end_s"] = row["end_s"]
                    yield row
                # 在正式 Parquet 提交和 SQLite 登记前完成来源验真。
                if fingerprints(source) != before:
                    raise ValueError("source_changed_during_check")
                if optional_fingerprints(source)[0] != final_optional:
                    raise ValueError("optional_source_changed_during_write")

            report["metrics_path"] = write_frames(
                snapshot, source["id"], final_rows(), cfg["row_group_size"], before["hands_path"]["sha256"]
            )
            report["scale_status"], report["scale_id"] = track.scale_status, track.scale_id
            report["coverage"] = {
                "coordinate_frames": len(track.timestamps_s),
                "image_frame_states": dict(image_counts),
                "hand_projection_states": dict(hand_counts),
                "valid_hand_frames": int(track.valid.sum()),
                "inferred_hand_frames": int(track.inferred.sum()),
                "flow_checked_hand_pairs": flow_count,
                "unobservable_hand_frames": len(track.timestamps_s) * 2 - flow_count,
                "unchecked_intervals": unchecked,
            }
            report["metric_method_version"] = "coordinate-metrics-v4"
            report["errors"].extend(image["errors"])
            report["status"] = (
                "complete"
                if image_counts.get("checked", 0) == len(track.timestamps_s) and not geometry_errors
                else "partial"
            )
            provenance_source = source.get("provenance", {})
            report["identity"] = {
                "import_id": source.get("import_id")
                or provenance_source.get("import_id")
                or provenance_source.get("catalog_import_id"),
                "video_id": source.get("video_id") or provenance_source.get("metadata", {}).get("video_id"),
                "source_sha256": source.get("source_sha256")
                or provenance_source.get("source_sha256")
                or (before["video_path"]["sha256"] if timestamp_map is None else None),
                "annotation_sha256": before["hands_path"]["sha256"],
            }
        except Exception as exc:
            report["status"] = "failed"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            report.pop("geometry", None)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        report["elapsed_s"] = time.monotonic() - item_started
        reports.append(report)
        write_json(snapshot / "reports.json", reports)
        if progress:
            progress(
                {
                    "phase": "视频检查已结束",
                    "source_id": source["id"],
                    "completed": index + 1,
                    "total": len(sources),
                    "source_status": report["status"],
                }
            )
    counts = Counter(r["status"] for r in reports)
    duration = sum(r.get("end_s", 0) - r.get("start_s", 0) for r in reports if r["status"] != "failed")
    elapsed = time.monotonic() - started
    summary = {
        "schema_version": SCHEMA,
        "run_id": run_id,
        "snapshot": str(snapshot),
        "sources": len(reports),
        "statuses": dict(counts),
        "elapsed_s": elapsed,
        "video_duration_s": duration,
        "processing_seconds_per_video_hour": elapsed * 3600 / duration if duration else None,
        "is_ground_truth": False,
        "note": "状态只表示量化执行与覆盖；不提供质量等级或默认训练屏蔽。",
    }
    write_json(snapshot / "summary.json", summary)
    write_json(root / "hand-qc-latest.json", {"run_id": run_id})
    return summary


def unchecked_intervals(frames):
    intervals = []
    for frame in frames:
        state = frame["image_status"]
        if state == "checked":
            continue
        if (
            intervals
            and intervals[-1]["state"] == state
            and intervals[-1]["last_frame"] == frame["frame_index"] - 1
            and abs(intervals[-1]["end_s"] - frame["timestamp_s"]) <= 1e-6
        ):
            intervals[-1].update(end_s=frame["end_s"], last_frame=frame["frame_index"])
        else:
            intervals.append(
                {
                    "state": state,
                    "start_s": frame["timestamp_s"],
                    "end_s": frame["end_s"],
                    "first_frame": frame["frame_index"],
                    "last_frame": frame["frame_index"],
                }
            )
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
        raise ValueError("旧质检格式已退役或批次已清理，请运行新版量化")
    reports = json.loads((snapshot / "reports.json").read_text())
    for report in reports:
        report["schema_version"] = provenance["schema_version"]
        report["capabilities"] = capabilities(report)
    return snapshot, {r["source_id"]: r for r in reports}


def frame_window(snapshot, sid, start, end, limit=2000, *, detail="full", metric=None):
    if not all(math.isfinite(v) for v in (start, end)) or end <= start or end - start > 30:
        raise ValueError("帧查询窗口必须在 0 到 30 秒内")
    if detail not in {"full", "playback"}:
        raise ValueError("帧窗口 detail 必须为 full 或 playback")
    if metric is not None and (not isinstance(metric, str) or not re.fullmatch(r"[a-z_]{1,64}", metric)):
        raise ValueError("曲线指标名称无效")
    metric_names = None if detail == "full" else (() if metric is None else (metric,))
    rows = []
    for row in iter_frames(snapshot, sid, start=start, end=end, metric_names=metric_names):
        rows.append(row)
        if len(rows) > limit:
            break
    return {"frames": rows[:limit], "truncated": len(rows) > limit, "detail": detail}


def exact_frame(snapshot, sid, *, index=None, timestamp=None):
    if (index is None) == (timestamp is None):
        raise ValueError("请选择帧号或时间")
    with sqlite3.connect(Path(snapshot) / "frames.sqlite") as db:
        if index is not None:
            if type(index) is not int or index < 0:
                raise ValueError("帧号无效")
            row = db.execute(
                "SELECT timestamp_s,end_s FROM frames WHERE source_id=? AND frame_index=?", (sid, index)
            ).fetchone()
        else:
            if not math.isfinite(timestamp):
                raise ValueError("时间必须为有限秒数")
            row = db.execute(
                "SELECT timestamp_s,end_s FROM frames WHERE source_id=? AND timestamp_s<=? ORDER BY timestamp_s DESC LIMIT 1",
                (sid, timestamp),
            ).fetchone()
    if row is None or timestamp is not None and not row[0] <= timestamp < row[1]:
        raise ValueError("该时间或帧号没有标注帧")
    return next(iter_frames(snapshot, sid, start=row[0], end=row[1]))


def iter_metric_rows(snapshot, source_id, columns=None):
    return iter_frames(snapshot, source_id, columns=columns)
