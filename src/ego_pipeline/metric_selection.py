"""固定批次的量化条件选数。数值测量不是质量裁决；本模块不修改标注或生成 mask。"""
from __future__ import annotations

import csv
import json
import math
import mimetypes
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import digest, file_digest

SCHEMA = "ego.metric_selection.v1"
MAX_BODY = 1024 * 1024
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
OPERATORS = {"lt", "lte", "gt", "gte", "eq", "ne", "between", "is_missing"}
AGGREGATES = {"min", "max", "mean", "p05", "p50", "p95", "p99", "count"}
UI_ROOT = Path(__file__).parent
RAW_METRICS = {
    "brightness_mean": "gray_0_255", "brightness_std": "gray_0_255",
    "dark_pixel_ratio": "ratio", "bright_pixel_ratio": "ratio",
    "laplacian_variance": "gray_squared",
    "blockiness": "gray_0_255", "mean_gray_difference": "gray_0_255",
    "max_gray_difference": "gray_0_255", "dt_s": "s",
}

GEOMETRY_METRICS = {
    "camera_speed": "track_unit/s", "camera_angular_speed_deg_s": "deg/s",
    "camera_acceleration": "track_unit/s^2", "camera_left": "track_unit", "camera_right": "track_unit",
    "left_right": "track_unit", "wrist_speed": "track_unit/s", "wrist_acceleration": "track_unit/s^2",
    "wrist_angular_speed_deg_s": "deg/s", "wrist_world_speed": "track_unit/s",
    "projection_rmse_px": "px", "detection_score": "model_score",
}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json_text(value), encoding="utf-8")
    temporary.replace(path)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def checked_id(value, label="编号"):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(label + "不合法")
    return value


def contained(path, root):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError("量化产物路径越出配置目录")
    return resolved


def signature(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def identity(report, stage):
    source = report.get("source", {})
    provenance = source.get("provenance", {})
    catalog = provenance.get("source_catalog", {})
    metadata = provenance.get("metadata", {})
    # Explicit original-source identity takes precedence over a preview video's fingerprint.
    declared = report.get("identity", {})
    import_id = declared.get("import_id") or source.get("import_id") or provenance.get("import_id") or provenance.get("catalog_import_id") or catalog.get("import_id")
    video_id = declared.get("video_id") or source.get("video_id") or provenance.get("video_id") or metadata.get("video_id") or catalog.get("video_id")
    video_id = video_id or source.get("source_id") or report.get("source_id") or source.get("id")
    sha = declared.get("source_sha256") or source.get("source_sha256") or report.get("source_sha256")
    sha = sha or (source.get("sha256") if stage == "raw" else None)
    if not sha and stage == "post":
        sha = report.get("source_fingerprints", {}).get("video_path", {}).get("sha256")
    return {"import_id": import_id, "video_id": video_id, "source_sha256": sha}


def annotation_hash(report):
    return (report.get("identity", {}).get("annotation_sha256") or report.get("annotation_sha256")
            or report.get("source_fingerprints", {}).get("hands_path", {}).get("sha256"))


@dataclass
class Snapshot:
    stage: str
    run_id: str
    path: Path
    root: Path
    reports: list
    files: dict
    fingerprint: str

    def verify(self):
        for path, before in self.files.items():
            if signature(path) != tuple(before):
                raise ValueError("选数期间输入批次发生变化")


def normalize_query(body):
    if not isinstance(body, dict):
        raise ValueError("选数请求必须为对象")
    allowed = {"raw_run_id", "post_run_id", "target", "conditions", "name", "details_scope"}
    if set(body) - allowed:
        raise ValueError("未知选数参数：" + ", ".join(sorted(set(body) - allowed)))
    query = {key: body.get(key) for key in ("raw_run_id", "post_run_id")}
    for key, value in query.items():
        if value is not None:
            checked_id(value, key)
    if not any(query.values()):
        raise ValueError("至少选择一个初筛或标注后批次")
    query["target"] = body.get("target", "video")
    if query["target"] not in {"video", "frame", "interval"}:
        raise ValueError("target 必须为 video、frame 或 interval")
    query["details_scope"] = body.get("details_scope", "conditions")
    if query["details_scope"] not in {"conditions", "all"}:
        raise ValueError("details_scope 必须为 conditions 或 all")
    conditions = body.get("conditions", [])
    if not isinstance(conditions, list) or len(conditions) > 32:
        raise ValueError("条件必须为数组，最多 32 条")
    query["conditions"] = []
    for original in conditions:
        if not isinstance(original, dict):
            raise ValueError("每个条件必须为对象")
        allowed = {"stage", "level", "metric", "op", "value", "min", "max", "side", "elements",
                   "reducer", "aggregate", "variant", "unit", "scale_id"}
        if set(original) - allowed:
            raise ValueError("条件包含未知字段")
        item = {**original}
        if item.get("stage") not in {"raw", "post"} or not query[item["stage"] + "_run_id"]:
            raise ValueError("条件所需批次未选择")
        item.setdefault("level", "frame")
        if item["level"] not in {"video", "frame"}:
            raise ValueError("条件 level 必须为 video 或 frame")
        metric = item.get("metric")
        if not isinstance(metric, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{0,95}", metric):
            raise ValueError("指标名称不合法")
        item.setdefault("op", "between")
        if item["op"] not in OPERATORS:
            raise ValueError("不支持的数值运算符")
        if item["op"] == "between":
            if not any(key in item for key in ("min", "max")):
                raise ValueError("数值范围至少提供一个边界")
            for key in ("min", "max"):
                if key in item and not finite(item[key]):
                    raise ValueError("数值边界必须有限")
            if item.get("min", -math.inf) > item.get("max", math.inf):
                raise ValueError("数值范围下限大于上限")
        elif item["op"] != "is_missing" and not finite(item.get("value")):
            raise ValueError("比较值必须为有限数值")
        if item.get("side") not in {None, "left", "right", "camera"}:
            raise ValueError("side 必须为 left、right 或 camera")
        elements = item.get("elements")
        if elements is not None and (not isinstance(elements, list) or not elements
                or any(type(x) is not int or not 0 <= x <= 255 for x in elements)
                or len(set(elements)) != len(elements)):
            raise ValueError("elements 必须是无重复的非负整数数组")
        if item.get("reducer") not in {None, "any", "all"}:
            raise ValueError("reducer 必须为 any 或 all")
        if item.get("level") == "frame" and elements is not None and len(elements) > 1 and not item.get("reducer"):
            raise ValueError("多个元素必须明确选择 any 或 all")
        if item.get("level") == "video":
            item.setdefault("aggregate", "mean")
            if item["aggregate"] not in AGGREGATES:
                raise ValueError("未知视频汇总方式")
        if item.get("variant", "exported") not in {"exported", "raw"}:
            raise ValueError("variant 必须为 exported 或 raw")
        item.setdefault("variant", "exported")
        for key in ("unit", "scale_id"):
            if item.get(key) is not None and (not isinstance(item[key], str) or len(item[key]) > 200):
                raise ValueError(key + "必须为短字符串")
        query["conditions"].append(item)
    return query


def compare(value, condition):
    if condition["op"] == "is_missing":
        return value is None
    if not finite(value):
        return False
    op = condition["op"]
    if op == "between":
        return condition.get("min", -math.inf) <= value <= condition.get("max", math.inf)
    expected = condition["value"]
    return {"lt": lambda: value < expected, "lte": lambda: value <= expected,
            "gt": lambda: value > expected, "gte": lambda: value >= expected,
            "eq": lambda: value == expected, "ne": lambda: value != expected}[op]()


def scale_metadata(row, kind, unit):
    scale = row.get("_scales", {}).get(kind) or {}
    status, scale_id = scale.get("status"), scale.get("id")
    if unit and unit.startswith("track_unit"):
        suffix = unit[len("track_unit"):]
        unit = ("relative_unit" if status == "relative" else "m" if status else "track_unit") + suffix
    dimensioned = bool(unit and (unit.startswith("relative_unit") or unit.startswith("m/") or unit == "m"))
    scope = row.get("_source_id") or "unidentified"
    group = scale_id or ("unshared:" + scope if dimensioned else None)
    return {"unit": unit, "scale_id": scale_id if dimensioned else None,
            "scale_status": status if dimensioned else None, "scale_group": group if dimensioned else None}


def geometry_values(row, condition):
    name = condition["metric"]
    if name not in GEOMETRY_METRICS:
        return None
    geometry = row.get("geometry") or {}
    hand_data = geometry if condition.get("variant", "exported") == "exported" else geometry.get("raw") or {}
    output = []
    def add(side, value, kind="hand", reason_key=None):
        if condition.get("side") not in {None, side}:
            return
        metadata = scale_metadata(row, kind, GEOMETRY_METRICS[name])
        if condition.get("unit") is not None and metadata["unit"] != condition["unit"]:
            return
        if condition.get("scale_id") is not None and metadata["scale_id"] != condition["scale_id"]:
            return
        reason = None if finite(value) else (geometry.get("missing_reasons") or {}).get(reason_key)
        if not finite(value) and reason is None:
            reason = "raw_variant_unavailable" if not hand_data and condition.get("variant") == "raw" else "not_computable"
        output.append({"side": side, "element_id": 0, "value": value if finite(value) else None,
                       "reason": reason, **metadata})
    if name.startswith("camera_") and name not in {"camera_left", "camera_right"}:
        camera = geometry.get("camera") or {}
        add("camera", camera.get(name[len("camera_"):]), "camera", "camera." + name[len("camera_"):])
    elif name in {"camera_left", "camera_right", "left_right"}:
        side = "left" if name == "camera_left" else "right" if name == "camera_right" else None
        add(side, hand_data.get("distances", {}).get(name), reason_key="distances." + name)
    elif name.startswith("wrist_"):
        for side in ("left", "right"):
            add(side, hand_data.get("motion", {}).get(side + "_" + name[len("wrist_"):]),
                reason_key="motion." + side + "_" + name[len("wrist_"):])
    else:
        for index, side in enumerate(("left", "right")):
            values = hand_data.get("diagnostics", {}).get(name) or []
            add(side, values[index] if index < len(values) else None)
    return output


def metric_values(row, condition):
    """Return values with explicit entity/unit identity; no implicit inferred exclusion."""
    stage, name = condition["stage"], condition["metric"]
    output = []
    if row is None:
        return output
    if stage == "raw":
        values = row.get("metrics", row.get("quality", row))
        value = values.get(name) if isinstance(values, dict) else None
        if isinstance(value, dict):
            value = value.get("value")
        unit = row.get("_metric_definitions", {}).get(name, {}).get("unit", RAW_METRICS.get(name))
        if condition.get("unit") not in {None, unit} or condition.get("scale_id") is not None:
            return output
        output.append({"side": None, "element_id": None, "value": value if finite(value) else None,
                       "unit": unit,
                       "scale_id": None, "reason": row.get(name + "_reason", row.get("measurement_reason")) if not finite(value) else None})
        return output
    direct = geometry_values(row, condition)
    if direct is not None:
        return direct
    variant = condition.get("variant", "exported")
    frame = row
    if variant == "raw":
        frame = row.get("raw", row.get("variants", {}).get("raw", row.get("geometry", {}).get("raw")))
        if not isinstance(frame, dict):
            return output
    holders = []
    if condition.get("side") in {None, "camera"}:
        camera = frame.get("camera", frame.get("geometry", {}).get("camera", {}))
        if isinstance(camera, dict):
            holders.append(("camera", camera))
    hands = frame.get("hands", [])
    if isinstance(hands, dict):
        hands = [{**value, "side": side} for side, value in hands.items()]
    for index, hand in enumerate(hands):
        side = hand.get("side", ("left", "right")[index] if index < 2 else "unknown")
        if condition.get("side") in (None, side):
            holders.append((side, hand))
    # Scalar geometry metrics are also made queryable by their explicit names.
    geometry = frame.get("geometry", {})
    if isinstance(geometry, dict):
        holders.append((condition.get("side"), geometry))
    for side, holder in holders:
        item = holder.get("metrics", {}).get(name)
        if item is None and name in holder:
            item = holder[name]
        if item is None:
            continue
        if finite(item):
            item = {"values": [item], "element_ids": [None], "unit": None}
        if not isinstance(item, dict):
            continue
        values = item.get("values")
        if values is None:
            values = [item.get("value")]
        ids = item.get("element_ids", item.get("joint_indices", list(range(len(values)))))
        if len(ids) != len(values):
            raise ValueError("指标元素与数值长度不一致")
        valid = item.get("valid", item.get("computable", [True] * len(values)))
        if isinstance(valid, bool):
            valid = [valid] * len(values)
        if len(valid) != len(values):
            raise ValueError("指标可计算掩码长度不一致")
        unit = item.get("unit")
        metadata = scale_metadata(row, "camera" if side == "camera" else "hand", unit)
        unit = metadata["unit"]
        scale_id = item.get("scale_id") or holder.get("scale_id") or metadata["scale_id"]
        reasons = item.get("reasons") or [None] * len(values)
        for element, value, usable, reason in zip(ids, values, valid, reasons, strict=True):
            if condition.get("elements") is not None and element not in condition["elements"]:
                continue
            if condition.get("unit") is not None and unit != condition["unit"]:
                continue
            if condition.get("scale_id") is not None and scale_id != condition["scale_id"]:
                continue
            output.append({"side": side, "element_id": element,
                           "value": value if usable and finite(value) else None,
                           **metadata, "scale_id": scale_id, "reason": reason if not usable or not finite(value) else None})
    return output


def condition_match(values, condition):
    if not values:
        return condition["op"] == "is_missing"
    results = [compare(item["value"], condition) for item in values]
    # A multi-element frame condition must never silently mean "take the max".
    if len(results) > 1 and not condition.get("reducer"):
        raise ValueError("多关节或多只手条件必须明确指定 reducer=any 或 all")
    return all(results) if condition.get("reducer") == "all" else any(results)


def aggregate_values(values, aggregate):
    present = [item["value"] for item in values if finite(item["value"])]
    groups = {(item.get("unit"), item.get("scale_status"), item.get("scale_group", item.get("scale_id")))
              for item in values if finite(item["value"])}
    if len(groups) > 1:
        raise ValueError("不同单位或尺度身份不能混合汇总，请明确 unit/scale_id 或分组筛选")
    if aggregate == "count":
        return len(present)
    if not present:
        return None
    array = np.asarray(present, dtype=np.float64)
    if aggregate == "min":
        return float(array.min())
    if aggregate == "max":
        return float(array.max())
    if aggregate == "mean":
        return float(array.mean())
    return float(np.percentile(array, int(aggregate[1:])))


class _StreamingAggregate:
    """Exact aggregates with disk-backed quantiles, bounded value buffers."""
    def __init__(self, folder, aggregate):
        self.aggregate = aggregate
        self.path = Path(folder) / "values.f64"
        self.stream = self.path.open("wb") if aggregate.startswith("p") else None
        self.buffer = []
        self.count = self.observed = 0
        self.total = self.correction = 0.0
        self.minimum = self.maximum = None
        self.group = None

    def add(self, item):
        self.observed += 1
        value = item.get("value")
        if not finite(value):
            return
        group = (item.get("unit"), item.get("scale_status"), item.get("scale_group", item.get("scale_id")))
        if self.group is not None and group != self.group:
            raise ValueError("不同单位或尺度身份不能混合汇总，请明确 unit/scale_id 或分组筛选")
        self.group = group
        self.count += 1
        adjusted = value - self.correction
        combined = self.total + adjusted
        self.correction = (combined - self.total) - adjusted
        self.total = combined
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        if self.stream:
            self.buffer.append(value)
            if len(self.buffer) >= 4096:
                self.flush()

    def flush(self):
        if self.buffer:
            self.stream.write(np.asarray(self.buffer, dtype=np.float64).tobytes())
            self.buffer.clear()

    def finish(self):
        if self.stream:
            self.flush()
            self.stream.close()
            self.stream = None
        if self.aggregate == "count":
            return self.count
        if not self.count:
            return None
        if self.aggregate == "mean":
            return self.total / self.count
        if self.aggregate == "min":
            return self.minimum
        if self.aggregate == "max":
            return self.maximum
        array = np.memmap(self.path, dtype=np.float64, mode="r+", shape=(self.count,))
        value = float(np.percentile(array, int(self.aggregate[1:]), overwrite_input=True))
        del array
        return value

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None


def all_measurements(joined):
    """Export complete selected-frame values without applying any quality decision."""
    from .hand_qc.metrics import METRIC_DEFINITIONS
    result = []
    for stage, row in joined.items():
        if row is None:
            continue
        names = RAW_METRICS if stage == "raw" else {**METRIC_DEFINITIONS, **GEOMETRY_METRICS}
        for name in names:
            condition = {"stage": stage, "metric": name, "variant": "exported"}
            result.append({"stage": stage, "metric": name, "variant": "exported",
                           "values": metric_values(row, condition)})
    return result


class _RowsWriter:
    """Append-only results with sparse byte-offset indexes; no per-value SQLite rows."""
    def __init__(self, root, db, selection_id):
        self.root, self.db, self.selection_id = root, db, selection_id
        self.streams = {}
        self.counts = defaultdict(int)

    def write(self, kind, value):
        if kind not in self.streams:
            self.streams[kind] = (self.root / (kind + ".jsonl")).open("wb")
        stream = self.streams[kind]
        count = self.counts[kind]
        if count % 512 == 0:
            self.db.execute("INSERT INTO row_chunks VALUES(?,?,?,?,?)",
                            (self.selection_id, kind, count, stream.tell(), 0))
        stream.write((json_text({k: v for k, v in value.items() if not k.startswith("_")}) + "\n").encode())
        self.counts[kind] += 1

    def close(self):
        for stream in self.streams.values():
            stream.close()
        for kind in ("videos", "frames", "intervals"):
            (self.root / (kind + ".jsonl")).touch(exist_ok=True)
        self.db.commit()


class MetricSelectionStore:
    def __init__(self, raw_root=None, post_root=None, output_root=None):
        self.roots = {stage: Path(root).resolve() if root is not None else None
                      for stage, root in (("raw", raw_root), ("post", post_root))}
        base = self.roots["raw"] or self.roots["post"]
        self.output = Path(output_root).resolve() if output_root is not None else (base / "metric-selections" if base else None)
        self.csrf = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metric-selection")
        self.futures = {}
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
            with self._db() as db:
                db.executescript("""CREATE TABLE IF NOT EXISTS selections(
                    id TEXT PRIMARY KEY, query_hash TEXT, status TEXT, created REAL, updated REAL,
                    progress TEXT, manifest TEXT, error TEXT);
                    CREATE TABLE IF NOT EXISTS row_chunks(
                    selection_id TEXT, kind TEXT, first_row INTEGER, byte_offset INTEGER, unused INTEGER,
                    PRIMARY KEY(selection_id,kind,first_row));""")
                db.execute("UPDATE selections SET status='interrupted',error='服务重启，选择任务未完成' "
                           "WHERE status IN ('queued','running')")

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _db(self):
        if self.output is None:
            raise ValueError("尚未配置量化结果目录")
        db = sqlite3.connect(self.output / "selections.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def _run_dirs(self, stage):
        root = self.roots[stage]
        if root is None or not root.is_dir():
            return []
        folder = root / ("runs" if stage == "raw" else "hand-qc-runs")
        paths = list(folder.iterdir()) if folder.is_dir() else []
        if (root / ("reports.jsonl" if stage == "raw" else "reports.json")).is_file() or (stage == "raw" and (root / "raw-reports.jsonl").is_file()):
            paths.append(root)
        return sorted((path for path in paths if path.is_dir() and not path.is_symlink()
                       and ID_PATTERN.fullmatch(path.name)), key=lambda p: p.name, reverse=True)

    def snapshot(self, stage, run_id, *, metadata_only=False):
        checked_id(run_id)
        root = self.roots[stage]
        if root is None:
            raise ValueError("未配置该类量化目录")
        found = next((p for p in self._run_dirs(stage) if p.name == run_id), None)
        if found is None:
            raise FileNotFoundError("批次不存在或已清理")
        path = contained(found, root)
        report_path = path / ("reports.jsonl" if stage == "raw" else "reports.json")
        if stage == "raw" and not report_path.exists():
            report_path = path / "raw-reports.jsonl"
        report_path = contained(report_path, root)
        report_before = signature(report_path)
        reports = ([json.loads(line) for line in report_path.read_text().splitlines() if line.strip()]
                   if stage == "raw" else json.loads(report_path.read_text()))
        if not isinstance(reports, list):
            raise ValueError("批次报告格式错误")
        if stage == "raw" and any(r.get("analysis", {}).get("measurement_schema") != "ego.raw_metrics.v1"
                                  for r in reports):
            raise ValueError("该批次不是新版 raw 数值结果，旧结果已退役")
        if stage == "post" and any(r.get("schema_version") != "ego.hand_qc.v4" for r in reports):
            raise ValueError("该批次不是 v4 完整量化结果，旧结果已退役")
        report_path = contained(report_path, root)
        files = {str(report_path): signature(report_path)}
        hashes = {report_path.name: file_digest(report_path)}
        for name in ("provenance.json", "config.json", "summary.json"):
            if (path / name).is_file():
                safe_path = contained(path / name, root)
                files[str(safe_path)] = signature(safe_path)
                hashes[name] = file_digest(safe_path)
        for report in ([] if metadata_only else reports):
            if stage == "raw":
                folder = contained(report.get("analysis_dir", path), root)
                relative = report.get("analysis", {}).get("metrics_path")
                artifacts = [contained(folder / relative, root)] if relative else []
            else:
                artifacts = [contained(path / "frames.sqlite", path)]
                if report.get("metrics_path"):
                    artifacts.append(contained(path / report["metrics_path"], path))
            for artifact in artifacts:
                if not artifact.is_file():
                    raise ValueError("新版量化分片缺失")
                label = str(artifact.relative_to(root))
                before = signature(artifact)
                # Content hashing runs in the background job. Here only freeze file identity,
                # so submitting a large batch does not read every Parquet file on the HTTP thread.
                hashes[label] = list(before)
                files[str(artifact)] = before
        if signature(report_path) != report_before:
            raise ValueError("固定批次时报告发生变化")
        return Snapshot(stage, run_id, path, root, reports, files, digest(hashes))

    def catalog(self):
        runs, metrics = [], {}
        for stage in ("raw", "post"):
            for path in self._run_dirs(stage):
                try:
                    snapshot = self.snapshot(stage, path.name, metadata_only=True)
                except (OSError, ValueError, TypeError):
                    continue
                runs.append({"stage": stage, "run_id": path.name, "sources": len(snapshot.reports),
                             "fingerprint": snapshot.fingerprint})
                for report in snapshot.reports:
                    for entry in self._report_catalog(report, stage):
                        key = (stage, entry["name"])
                        metrics.setdefault(key, {"stage": stage, **entry, "available_runs": [], "definitions_by_run": {}})
                        if path.name not in metrics[key]["available_runs"]:
                            metrics[key]["available_runs"].append(path.name)
                            metrics[key]["definitions_by_run"][path.name] = entry
        return {"schema_version": SCHEMA, "runs": runs,
                "metrics": sorted(metrics.values(), key=lambda x: (x["stage"], x["name"])),
                "csrf_token": self.csrf, "operators": sorted(OPERATORS), "aggregates": sorted(AGGREGATES),
                "notice": "只按用户条件选数；不生成质量等级或训练 mask。"}

    def _report_catalog(self, report, stage):
        if stage == "raw":
            definitions = report.get("analysis", {}).get("metric_definitions") or {
                name: {"unit": unit, "scope": "frame"} for name, unit in RAW_METRICS.items()}
            definitions = {**definitions, "dt_s": {"unit": "s", "scope": "frame_pair", "method": "consecutive_source_pts_difference"}}
            return [{"name": name, **definition, "measurement_recipe": report.get("analysis", {}).get("measurement_recipe")}
                    for name, definition in definitions.items()]
        catalog = report.get("metric_catalog")
        if isinstance(catalog, dict):
            return [{"name": name, **meta} for name, meta in catalog.items()]
        if isinstance(catalog, list):
            return catalog
        result = {}
        from .hand_qc.metrics import METRIC_DEFINITIONS
        for name, item in METRIC_DEFINITIONS.items():
            result[name] = {"name": name, **item, "scope": item.get("element_kind", "joint")}
        measured = report.get("geometry", {}).get("measurement_catalog", {})
        for name, unit in GEOMETRY_METRICS.items():
            result[name] = {"name": name, "unit": unit, "scope": "frame", **measured.get(name, {})}
        return list(result.values())

    def _rows(self, report, stage, snapshot):
        if stage == "post":
            from .hand_qc.storage import iter_frames
            path = snapshot.path if snapshot is not None else self._post_snapshot_for(report)
            paths = [path / "frames.sqlite"]
            if report.get("metrics_path"):
                paths.append(contained(path / report["metrics_path"], path))
            before = {str(p): signature(p) for p in paths if p.is_file()}
            if snapshot is not None:
                for p, value in before.items():
                    snapshot.files.setdefault(p, value)
            for row in iter_frames(path, report["source_id"]):
                row["_source_id"] = report["source_id"]
                row["_scales"] = {"hand": report.get("geometry", {}).get("hand_scale") or
                    {"status": report.get("scale_status"), "id": report.get("scale_id")},
                    "camera": report.get("geometry", {}).get("camera_scale")}
                yield row
            if any(signature(p) != value for p, value in before.items()):
                raise ValueError("选数期间标注后量化文件变化")
            return
        root = snapshot.root if snapshot is not None else self.roots["raw"]
        directory = contained(report.get("analysis_dir", snapshot.path if snapshot else root), root)
        metrics_path = report.get("analysis", {}).get("metrics_path")
        if not metrics_path:
            return
        path = contained(directory / metrics_path, root)
        before = signature(path)
        if snapshot is not None:
            snapshot.files.setdefault(str(path), before)
        parquet = pq.ParquetFile(path)
        gap_starts = {gap.get("frame_end") for gap in report.get("analysis", {}).get("continuous_intervals", [])
                      if gap.get("reason") == "timestamp_gap"}
        for batch in parquet.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if "timestamp_s" not in row and "source_timestamp_s" in row:
                    row["timestamp_s"] = row["source_timestamp_s"]
                if "source_frame_index" not in row and "frame_index" in row:
                    row["source_frame_index"] = row["frame_index"]
                row["_break_before"] = row.get("source_frame_index") in gap_starts
                row["_metric_definitions"] = report.get("analysis", {}).get("metric_definitions", {})
                yield row
        if signature(path) != before:
            raise ValueError("选数期间原始量化文件变化")

    def _post_snapshot_for(self, report):
        run_id = report.get("run_id")
        for p in self._run_dirs("post"):
            if p.name == run_id:
                return p
        raise ValueError("无法定位标注后批次")

    def submit(self, body):
        query = normalize_query(body)
        snapshots = {stage: self.snapshot(stage, run_id) for stage, run_id in
                     (("raw", query["raw_run_id"]), ("post", query["post_run_id"])) if run_id}
        from .hand_qc.metrics import METRIC_DEFINITIONS
        for condition in query["conditions"]:
            available = RAW_METRICS if condition["stage"] == "raw" else {**METRIC_DEFINITIONS, **GEOMETRY_METRICS}
            if condition["metric"] not in available:
                raise ValueError("未知量化指标：" + condition["metric"])
            if condition["stage"] == "raw" and (condition.get("side") is not None or condition.get("elements") is not None):
                raise ValueError("raw 画面指标没有左右手或关节维度")
            if condition["stage"] == "raw":
                units = {report.get("analysis", {}).get("metric_definitions", {}).get(condition["metric"], {}).get(
                    "unit", RAW_METRICS[condition["metric"]]) for report in snapshots["raw"].reports}
                if condition.get("scale_id") is not None:
                    raise ValueError("raw 画面指标没有尺度编号")
                if condition.get("unit") is not None and condition["unit"] not in units:
                    raise ValueError("限定单位与 raw 指标定义不一致")
            if condition["variant"] == "raw" and condition["metric"] not in GEOMETRY_METRICS:
                raise ValueError("该指标没有 raw 轨迹量化，请选择 exported")
            if condition["stage"] == "post" and condition.get("elements") is not None:
                definition = METRIC_DEFINITIONS.get(condition["metric"], {"elements": [0]})
                if not set(condition["elements"]).issubset(definition["elements"]):
                    raise ValueError("所选元素不属于该指标")
        inputs = {stage: {"run_id": snap.run_id, "fingerprint": snap.fingerprint} for stage, snap in snapshots.items()}
        frozen = {"schema_version": SCHEMA, "query": query, "inputs": inputs}
        selection_id = digest(frozen)[:32]
        with self.lock, self._db() as db:
            old = db.execute("SELECT status FROM selections WHERE id=?", (selection_id,)).fetchone()
            if old and old["status"] in {"queued", "running", "succeeded"}:
                return self.get(selection_id)
            waiting = db.execute("SELECT count(*) FROM selections WHERE status IN ('queued','running')").fetchone()[0]
            if waiting >= 8:
                raise RuntimeError("选数队列已满，请稍后再试")
            now = time.time()
            db.execute("INSERT OR REPLACE INTO selections VALUES(?,?,?,?,?,?,?,?)",
                       (selection_id, digest(frozen), "queued", now, now, json_text({"completed_sources": 0}),
                        json_text(frozen), None))
            db.commit()
            self.futures[selection_id] = self.executor.submit(self._execute, selection_id, query, snapshots, frozen)
        return self.get(selection_id)

    def get(self, selection_id):
        checked_id(selection_id, "选择编号")
        with self._db() as db:
            row = db.execute("SELECT * FROM selections WHERE id=?", (selection_id,)).fetchone()
        if row is None:
            raise FileNotFoundError("选数结果不存在")
        result = {key: row[key] for key in ("id", "query_hash", "status", "created", "updated", "error")}
        result["progress"] = json.loads(row["progress"])
        result["snapshot"] = json.loads(row["manifest"])
        if result["status"] == "succeeded":
            result["downloads"] = {kind: f"/api/metrics/selections/{selection_id}/export?kind={kind}"
                                   for kind in ("manifest", "videos", "frames", "intervals", "details", "csv")}
        return result

    def _update(self, selection_id, status, progress=None, manifest=None, error=None):
        with self._db() as db:
            before = db.execute("SELECT progress,manifest FROM selections WHERE id=?", (selection_id,)).fetchone()
            db.execute("UPDATE selections SET status=?,updated=?,progress=?,manifest=?,error=? WHERE id=?",
                       (status, time.time(), json_text(progress) if progress is not None else before["progress"],
                        json_text(manifest) if manifest is not None else before["manifest"], error, selection_id))

    def _group_sources(self, snapshots):
        groups = {stage: defaultdict(list) for stage in snapshots}
        for stage, snapshot in snapshots.items():
            declared_sources = {}
            for report in snapshot.reports:
                ident = identity(report, stage)
                video_id, sha = ident["video_id"], ident["source_sha256"]
                if not isinstance(video_id, str) or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                    raise ValueError("输入缺少可靠 video_id 或整视频 SHA-256")
                if len(snapshots) > 1 and not ident["import_id"]:
                    raise ValueError("联合筛选必须有 import_id，不能猜测批次身份")
                source_key = (ident["import_id"], video_id)
                if source_key in declared_sources and declared_sources[source_key] != sha:
                    raise ValueError("同一导入批次和 video_id 存在多个源 SHA-256，拒绝含糊来源")
                declared_sources[source_key] = sha
                groups[stage][(ident["import_id"], video_id, sha)].append(report)
        if len(groups) > 1:
            raw_by_video = {(k[0], k[1]): k[2] for k in groups["raw"]}
            post_by_video = {(k[0], k[1]): k[2] for k in groups["post"]}
            for key in raw_by_video.keys() & post_by_video.keys():
                if raw_by_video[key] != post_by_video[key]:
                    raise ValueError("相同 video_id 的整视频摘要不一致，拒绝联合筛选")
            common_videos = {k[1] for k in groups["raw"]} & {k[1] for k in groups["post"]}
            for video_id in common_videos:
                if not any(k in groups["post"] for k in groups["raw"] if k[1] == video_id):
                    raise ValueError("相同 video_id 的导入批次或源摘要不同")
        keys = set.intersection(*(set(group) for group in groups.values())) if len(groups) > 1 else set(next(iter(groups.values())))
        return groups, sorted(keys, key=lambda k: (str(k[0]), k[1], k[2]))

    def _video_matches(self, reports, snapshots, conditions):
        summaries = []
        for condition in conditions:
            if condition["level"] != "video":
                continue
            with tempfile.TemporaryDirectory(prefix="metric-aggregate-", dir=self.output) as folder:
                aggregate = _StreamingAggregate(folder, condition["aggregate"])
                try:
                    with sqlite3.connect(Path(folder) / "seen.sqlite") as db:
                        db.execute("CREATE TABLE seen(frame_index INTEGER PRIMARY KEY)")
                        for report in reports[condition["stage"]]:
                            for row in self._rows(report, condition["stage"], snapshots[condition["stage"]]):
                                index = row.get("source_frame_index", row.get("frame_index"))
                                if type(index) is not int:
                                    raise ValueError("视频汇总缺少原始帧索引")
                                try:
                                    db.execute("INSERT INTO seen VALUES(?)", (index,))
                                except sqlite3.IntegrityError as exc:
                                    raise ValueError("视频汇总存在重叠源帧，请使用不重叠批次") from exc
                                for item in metric_values(row, condition):
                                    aggregate.add(item)
                    value = aggregate.finish()
                    summaries.append({"condition": condition, "value": value, "observed_values": aggregate.observed,
                                      "computable_values": aggregate.count,
                                      "missing_values": aggregate.observed - aggregate.count})
                finally:
                    aggregate.close()
            if not compare(value, condition):
                return False, summaries
        return True, summaries

    def _joined_frames(self, reports, snapshots):
        base_stage = "post" if "post" in reports else "raw"
        raw = None
        raw_iter = None
        if base_stage == "post" and "raw" in reports:
            # One original raw identity may have multiple report references; they must agree.
            if len(reports["raw"]) != 1:
                raise ValueError("同一源视频存在多个 raw 记录，必须先消除歧义")
        with tempfile.TemporaryDirectory(prefix="metric-frame-join-", dir=self.output) as folder:
            with sqlite3.connect(Path(folder) / "seen.sqlite") as db:
                db.execute("CREATE TABLE seen(frame_index INTEGER PRIMARY KEY)")
                for report in reports[base_stage]:
                    if base_stage == "post" and "raw" in reports:
                        raw_iter = iter(self._rows(reports["raw"][0], "raw", snapshots["raw"]))
                        raw = next(raw_iter, None)
                    for row in self._rows(report, base_stage, snapshots[base_stage]):
                        index = row.get("source_frame_index", row.get("frame_index"))
                        stamp = row.get("timestamp_s")
                        if type(index) is not int or index < 0 or not finite(stamp):
                            raise ValueError("量化帧缺少有效原始帧号或 PTS")
                        if raw_iter is not None:
                            while raw is not None and raw.get("source_frame_index", -1) < index:
                                raw = next(raw_iter, None)
                            matched_raw = raw if raw is not None and raw.get("source_frame_index") == index else None
                            if matched_raw is not None and abs(matched_raw["timestamp_s"] - stamp) > 1e-6:
                                raise ValueError("raw 与标注后相同源帧的 PTS 不一致")
                        else:
                            matched_raw = row if base_stage == "raw" else None
                        try:
                            db.execute("INSERT INTO seen VALUES(?)", (index,))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError("重叠原始帧具有多个记录，请使用不重叠批次") from exc
                        yield ({base_stage: row, "raw": matched_raw} if base_stage == "post" else {"raw": row}), report

    def _execute(self, selection_id, query, snapshots, frozen):
        root = self.output / selection_id
        writer = None
        try:
            root.mkdir(exist_ok=True)
            for path in root.iterdir():
                if path.is_file():
                    path.unlink()
            groups, keys = self._group_sources(snapshots)
            self._update(selection_id, "running", {"completed_sources": 0, "total_sources": len(keys), "phase": "hash_inputs"})
            input_artifacts = []
            for stage, snapshot in snapshots.items():
                for path in snapshot.files:
                    input_artifacts.append({"stage": stage, "path": str(Path(path).relative_to(snapshot.root)),
                                            "sha256": file_digest(path), "size_bytes": Path(path).stat().st_size})
                snapshot.verify()
            with self._db() as db:
                db.execute("DELETE FROM row_chunks WHERE selection_id=?", (selection_id,))
                writer = _RowsWriter(root, db, selection_id)
                missing_count = 0
                for number, key in enumerate(keys):
                    source_reports = {stage: group[key] for stage, group in groups.items()}
                    passed, summaries = self._video_matches(source_reports, snapshots, query["conditions"])
                    if not passed:
                        db.commit()
                        self._update(selection_id, "running", {"completed_sources": number + 1, "total_sources": len(keys),
                                                               "missing_observations": missing_count})
                        continue
                    ident = {"import_id": key[0], "video_id": key[1], "source_sha256": key[2]}
                    frame_conditions = [c for c in query["conditions"] if c["level"] == "frame"]
                    frame_count = 0
                    active = None
                    iterate_frames = frame_conditions or query["target"] != "video"
                    frames = self._joined_frames(source_reports, snapshots) if iterate_frames else ()
                    for joined, report in frames:
                        main = joined.get("post", joined.get("raw"))
                        details = []
                        frame_passed = True
                        for c in frame_conditions:
                            values = metric_values(joined.get(c["stage"]), c)
                            if not values or all(x["value"] is None for x in values):
                                missing_count += 1
                            if not condition_match(values, c):
                                frame_passed = False
                                break
                            details.append({"stage": c["stage"], "metric": c["metric"], "variant": c["variant"],
                                            "values": values, "matched_entities": [[v.get("side"), v.get("element_id")] for v in values if compare(v.get("value"), c)]})
                        if not frame_passed:
                            if active is not None:
                                writer.write("intervals", active)
                                active = None
                            continue
                        index = main.get("source_frame_index", main.get("frame_index"))
                        stamp = main["timestamp_s"]
                        duration = main.get("source_duration_s", main.get("duration_s"))
                        end = stamp + duration if finite(duration) and duration > 0 else None
                        segment = main.get("segment_id")
                        if segment is None:
                            segment = {h.get("side"): h.get("segment_id") for h in main.get("hands", [])}
                            camera = (main.get("geometry") or {}).get("camera") or {}
                            if camera:
                                segment["camera"] = camera.get("segment_id")
                        condition_entities = [(d["stage"], d["metric"], tuple(tuple(v) for v in d["matched_entities"])) for d in details]
                        merge_values_present = all(finite(v["value"]) for d in details for v in d["values"])
                        if query["details_scope"] == "all":
                            details = all_measurements(joined)
                        record = {**ident, "source_id": report.get("source_id", report.get("source", {}).get("source_id")),
                                  "annotation_sha256": annotation_hash(report), "source_frame_index": index,
                                  "timestamp_s": stamp, "end_s": end, "segment_id": segment,
                                  "coordinate_scope": report.get("source", {}).get("clip", {}).get("coordinate_scope", "source"),
                                  "measurements": details}
                        writer.write("frames", record)
                        frame_count += 1
                        entities = condition_entities
                        merge_key = digest({"source_id": record["source_id"], "segment": segment, "entities": entities,
                                            "annotation": record["annotation_sha256"], "scope": record["coordinate_scope"]})
                        merge_allowed = (finite(end) and merge_values_present)
                        break_before = (bool(((main.get("geometry") or {}).get("camera") or {}).get("break_before"))
                                        or bool((joined.get("raw") or {}).get("_break_before")))
                        if (active is not None and not break_before and merge_allowed and active.get("_merge_allowed") and active["_merge_key"] == merge_key
                                and active["source_frame_range"][1] == index and finite(active["end_s"])
                                and abs(active["end_s"] - stamp) <= 1e-6):
                            active["source_frame_range"][1] = index + 1
                            active["end_s"] = end
                            active["frame_count"] += 1
                        else:
                            if active is not None:
                                writer.write("intervals", active)
                            active = {**ident, "source_id": record["source_id"], "annotation_sha256": record["annotation_sha256"],
                                      "source_frame_range": [index, index + 1], "start_s": stamp, "end_s": end,
                                      "segment_id": segment, "entities": entities, "frame_count": 1,
                                      "coordinate_scope": record["coordinate_scope"], "_merge_key": merge_key, "_merge_allowed": merge_allowed}
                    if active is not None:
                        writer.write("intervals", active)
                    if frame_count or (not frame_conditions and query["target"] == "video"):
                        writer.write("videos", {**ident, "selected_frames": frame_count if iterate_frames else None, "summaries": summaries,
                                                "source_ids": {s: [r.get("source_id", r.get("source", {}).get("source_id")) for r in rs]
                                                               for s, rs in source_reports.items()},
                                                "annotation_sha256": sorted({annotation_hash(r) for rs in source_reports.values()
                                                                            for r in rs if annotation_hash(r)})})
                    writer.streams.get("frames") and writer.streams["frames"].flush()
                    db.commit()
                    self._update(selection_id, "running", {"completed_sources": number + 1, "total_sources": len(keys),
                                                           "matched_frames": writer.counts["frames"],
                                                           "matched_videos": writer.counts["videos"],
                                                           "missing_observations": missing_count})
                writer.close()
                counts = {kind: writer.counts[kind] for kind in ("videos", "frames", "intervals")}
                writer = None
            for snapshot in snapshots.values():
                snapshot.verify()
            counts["metric_values"] = self._detail_exports(root)
            artifacts = {path.name: {"sha256": file_digest(path), "size_bytes": path.stat().st_size}
                         for path in root.iterdir() if path.is_file()}
            manifest = {**frozen, "selection_id": selection_id, "counts": counts,
                        "artifacts": artifacts, "semantics": {"condition_join": "AND", "missing_numeric": "no_match",
                        "raw_sampling": "observed_frames_only", "intervals": "source_contiguous_half_open",
                        "inferred_default": "included", "training_mask_generated": False,
                        "details_scope": query["details_scope"],
                        "details_variants": (["exported"] if query["details_scope"] == "all" else
                            sorted({c["variant"] for c in query["conditions"] if c["level"] == "frame"})),
                        "video_summary_only_materializes_frames": False},
                        "input_artifacts": input_artifacts,
                        "input_sources": [{"stage": stage, "source": identity(r, stage), "annotation_sha256": annotation_hash(r)}
                                          for stage, snap in snapshots.items() for r in snap.reports]}
            write_json(root / "manifest.json", manifest)
            self._update(selection_id, "succeeded", {"completed_sources": len(keys), "total_sources": len(keys),
                                                     "missing_observations": missing_count, **counts}, manifest)
        except Exception as exc:
            if writer is not None:
                writer.close()
            self._update(selection_id, "failed", error=str(exc))

    @staticmethod
    def _detail_exports(root):
        schema = pa.schema([("import_id", pa.string()), ("video_id", pa.string()), ("source_sha256", pa.string()),
                            ("source_id", pa.string()), ("source_frame_index", pa.int64()), ("timestamp_s", pa.float64()),
                            ("stage", pa.string()), ("metric", pa.string()), ("variant", pa.string()), ("side", pa.string()),
                            ("element_id", pa.int32()), ("value", pa.float64()), ("unit", pa.string()), ("scale_id", pa.string()),
                            ("scale_status", pa.string()), ("scale_group", pa.string()), ("reason", pa.string())])
        fields = schema.names
        count = 0
        with (root / "details.csv").open("w", encoding="utf-8-sig", newline="") as stream, pq.ParquetWriter(
                root / "details.parquet", schema, compression="zstd") as parquet:
            csv_writer = csv.DictWriter(stream, fieldnames=fields)
            csv_writer.writeheader()
            batch = []
            with (root / "frames.jsonl").open() as frames:
                for line in frames:
                    frame = json.loads(line)
                    for measurement in frame["measurements"]:
                        for item in measurement["values"]:
                            row = {key: frame.get(key) for key in fields[:6]}
                            row.update(stage=measurement["stage"], metric=measurement["metric"], variant=measurement["variant"], **item)
                            csv_writer.writerow(row)
                            batch.append(row)
                            count += 1
                            if len(batch) >= 4096:
                                parquet.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=4096)
                                batch = []
            if batch:
                parquet.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=4096)
        return count

    def rows(self, selection_id, *, kind=None, offset=0, limit=200):
        state = self.get(selection_id)
        if state["status"] != "succeeded":
            raise ValueError("选数结果尚未完整提交")
        kind = kind or {"video": "videos", "frame": "frames", "interval": "intervals"}[state["snapshot"]["query"]["target"]]
        if kind not in {"videos", "frames", "intervals"} or type(offset) is not int or offset < 0:
            raise ValueError("分页参数不合法")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("分页大小须为 1–1000")
        with self._db() as db:
            chunk = db.execute("SELECT first_row,byte_offset FROM row_chunks WHERE selection_id=? AND kind=? "
                               "AND first_row<=? ORDER BY first_row DESC LIMIT 1", (selection_id, kind, offset)).fetchone()
        path = self.output / selection_id / (kind + ".jsonl")
        result = []
        with path.open("rb") as stream:
            start = 0
            if chunk:
                start = chunk["first_row"]
                stream.seek(chunk["byte_offset"])
            for _ in range(offset - start):
                if not stream.readline():
                    break
            for _ in range(limit):
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                row.pop("_merge_key", None)
                row.pop("_merge_allowed", None)
                result.append(row)
        total = state["snapshot"]["counts"].get(kind, 0)
        return {"selection_id": selection_id, "kind": kind, "offset": offset, "limit": limit,
                "total": total, "rows": result, "next_offset": offset + len(result) if offset + len(result) < total else None}

    def export_path(self, selection_id, kind):
        state = self.get(selection_id)
        if state["status"] != "succeeded":
            raise ValueError("选数结果尚未完整提交")
        names = {"manifest": "manifest.json", "videos": "videos.jsonl", "frames": "frames.jsonl",
                 "intervals": "intervals.jsonl", "details": "details.parquet", "csv": "details.csv"}
        if kind not in names:
            raise ValueError("未知导出类型")
        return contained(self.output / selection_id / names[kind], self.output)


def _send(handler, status, value, mime="application/json; charset=utf-8", extra=None):
    body = value if isinstance(value, bytes) else (value.encode() if isinstance(value, str) else json_text(value).encode())
    handler.send_response(status)
    handler.send_header("Content-Type", mime)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    for key, value in (extra or {}).items():
        handler.send_header(key, value)
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def handle_metrics(handler, store):
    """Call before legacy API dispatch; returns False for unrelated URLs.

    This endpoint has its own same-origin check and CSRF token. It does not accept
    filesystem paths from a request. Store roots are supplied by the host server.
    """
    url = urlsplit(handler.path)
    if url.path not in {"/metrics", "/metrics/", "/metrics-ui.js", "/metrics-ui.css"} and not url.path.startswith("/api/metrics/"):
        return False
    try:
        hosts = handler.headers.get_all("Host", [])
        if len(hosts) != 1 or not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", hosts[0]):
            _send(handler, 403, {"error": "仅接受本机 Host"})
            return True
        origins = handler.headers.get_all("Origin", [])
        if origins and (len(origins) != 1 or origins[0] != "http://" + hosts[0]):
            _send(handler, 403, {"error": "拒绝跨来源请求"})
            return True
        if handler.command in {"GET", "HEAD"}:
            if url.path in {"/metrics", "/metrics/", "/metrics-ui.js", "/metrics-ui.css"}:
                name = "metrics_ui.html" if url.path in {"/metrics", "/metrics/"} else url.path[1:].replace("-", "_")
                file = UI_ROOT / name
                mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                _send(handler, 200, file.read_bytes(), mime + ("; charset=utf-8" if mime.startswith("text/") else ""),
                      {"Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
                       "frame-ancestors 'self'; object-src 'none'"})
                return True
            if url.path == "/api/metrics/catalog":
                _send(handler, 200, store.catalog())
                return True
            match = re.fullmatch(r"/api/metrics/selections/([A-Za-z0-9_.-]+)(?:/(rows|export))?", url.path)
            if not match:
                raise FileNotFoundError("未知量化接口")
            sid, action = match.groups()
            args = parse_qs(url.query)
            if action == "rows":
                allowed = {"kind", "offset", "limit"}
                if set(args) - allowed or any(len(v) != 1 for v in args.values()):
                    raise ValueError("重复或未知分页参数")
                _send(handler, 200, store.rows(sid, kind=args.get("kind", [None])[0],
                                               offset=int(args.get("offset", [0])[0]), limit=int(args.get("limit", [200])[0])))
            elif action == "export":
                if set(args) != {"kind"} or len(args["kind"]) != 1:
                    raise ValueError("导出需要唯一 kind")
                path = store.export_path(sid, args["kind"][0])
                handler.send_response(200)
                handler.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                handler.send_header("Content-Length", str(path.stat().st_size))
                handler.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
                handler.send_header("X-Content-Type-Options", "nosniff")
                handler.end_headers()
                if handler.command != "HEAD":
                    with path.open("rb") as stream:
                        while block := stream.read(1024 * 1024):
                            handler.wfile.write(block)
            else:
                if args:
                    raise ValueError("未知状态参数")
                _send(handler, 200, store.get(sid))
            return True
        if handler.command == "POST" and url.path == "/api/metrics/selections":
            if not secrets.compare_digest(handler.headers.get("X-Metrics-CSRF", ""), store.csrf):
                _send(handler, 403, {"error": "选数 CSRF 校验失败"})
                return True
            lengths = handler.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isdigit() or not 0 < int(lengths[0]) <= MAX_BODY:
                raise ValueError("请求体大小不合法")
            if handler.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                raise ValueError("请求必须使用 application/json")
            raw = handler.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError("请求体不完整")
            body = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("JSON含非有限数")))
            _send(handler, 202, store.submit(body))
            return True
        _send(handler, 405, {"error": "不支持的量化操作"})
    except FileNotFoundError as exc:
        _send(handler, 404, {"error": str(exc)})
    except (ValueError, TypeError, KeyError) as exc:
        _send(handler, 400, {"error": str(exc)})
    except (OSError, RuntimeError) as exc:
        _send(handler, 409, {"error": str(exc)})
    return True
