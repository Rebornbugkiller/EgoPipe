"""v4: Parquet 完整数值与轻量 SQLite 索引。"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .metrics import METHOD_VERSION, METRIC_DEFINITIONS

F = pa.float64()
INT64 = pa.int64()
B = pa.bool_()
S = pa.string()


def fixed(kind, n):
    return pa.list_(kind, n)


HAND_GEOMETRY = pa.struct(
    [
        ("valid", fixed(B, 2)),
        ("inferred", fixed(B, 2)),
        ("joints_camera", fixed(fixed(fixed(F, 3), 21), 2)),
        ("wrist_rotations_camera", fixed(fixed(fixed(F, 3), 3), 2)),
        ("world_joints", fixed(fixed(fixed(F, 3), 21), 2)),
        ("distances", pa.struct([(k, F) for k in ("camera_left", "camera_right", "left_right")])),
        (
            "motion",
            pa.struct(
                [
                    (f"{h}_{k}", F)
                    for h in ("left", "right")
                    for k in ("speed", "angular_speed_deg_s", "world_speed", "acceleration")
                ]
            ),
        ),
        ("diagnostics", pa.struct([(k, fixed(F, 2)) for k in ("projection_rmse_px", "detection_score")])),
    ]
)
CAMERA = pa.struct(
    [
        ("valid", B),
        ("segment_id", INT64),
        ("position", fixed(F, 3)),
        ("rotation", fixed(fixed(F, 3), 3)),
        ("euler_xyz_deg", fixed(F, 3)),
        ("euler_singular", B),
        ("speed", F),
        ("angular_speed_deg_s", F),
        ("acceleration", F),
        ("break_before", B),
    ]
)
GEOMETRY = pa.struct(
    list(HAND_GEOMETRY)
    + [pa.field("camera", CAMERA), pa.field("raw", HAND_GEOMETRY), pa.field("missing_reasons", pa.map_(S, S))]
)


def schema():
    fields = [
        ("frame_index", INT64),
        ("source_frame_index", INT64),
        ("timestamp_s", F),
        ("end_s", F),
        ("video_timestamp_s", F),
        ("source_duration_s", F),
        ("source_end_s", F),
        ("coordinate_unit", S),
        ("scale_status", S),
        ("scale_id", S),
        ("image_status", S),
        ("geometry", GEOMETRY),
    ]
    for side in ("left", "right"):
        for k, kind in [
            ("valid", B),
            ("inferred", B),
            ("reason", INT64),
            ("reason_source", S),
            ("segment_id", INT64),
            ("projection_state", S),
            ("flow_state", S),
            ("flow_compute_reason", S),
            ("projected", fixed(fixed(F, 2), 21)),
            ("projectable", fixed(B, 21)),
            ("positive_depth", fixed(B, 21)),
            ("flow_reliable_joints", pa.list_(INT64)),
        ]:
            fields.append((f"{side}__{k}", kind))
        for name, definition in METRIC_DEFINITIONS.items():
            n = len(definition["elements"])
            for suffix, kind in [("values", F), ("valid", B), ("reasons", S)]:
                fields.append((f"{side}__{name}__{suffix}", fixed(kind, n)))
    return pa.schema(
        fields, metadata={b"method_version": METHOD_VERSION.encode(), b"schema_version": b"ego.hand_qc.v4"}
    )


def init_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS frames(source_id TEXT,frame_index INTEGER,timestamp_s REAL,end_s REAL,
            parquet_path TEXT,row_group INTEGER,row_index INTEGER,PRIMARY KEY(source_id,frame_index));
        CREATE INDEX IF NOT EXISTS frame_time ON frames(source_id,timestamp_s);
        CREATE TABLE IF NOT EXISTS row_groups(source_id TEXT,parquet_path TEXT,row_group INTEGER,
            frame_start INTEGER,frame_end INTEGER,time_start REAL,time_end REAL,row_count INTEGER,
            PRIMARY KEY(source_id,row_group));
        CREATE TABLE IF NOT EXISTS metric_catalog(name TEXT PRIMARY KEY,definition TEXT);
        CREATE TABLE IF NOT EXISTS metric_summaries(source_id TEXT,side TEXT,metric TEXT,summary TEXT,
            PRIMARY KEY(source_id,side,metric));
        """)
        db.executemany(
            "INSERT OR REPLACE INTO metric_catalog VALUES(?,?)",
            [(k, json.dumps(v)) for k, v in METRIC_DEFINITIONS.items()],
        )


def encode(frame):
    row = {
        k: frame.get(k)
        for k in (
            "frame_index",
            "source_frame_index",
            "timestamp_s",
            "end_s",
            "video_timestamp_s",
            "source_duration_s",
            "source_end_s",
            "coordinate_unit",
            "scale_status",
            "scale_id",
            "image_status",
            "geometry",
        )
    }
    for hand in frame.get("hands", []):
        side = hand["side"]
        for key in (
            "valid",
            "inferred",
            "reason",
            "reason_source",
            "segment_id",
            "projection_state",
            "flow_state",
            "flow_compute_reason",
            "projected",
            "projectable",
            "positive_depth",
            "flow_reliable_joints",
        ):
            row[f"{side}__{key}"] = hand.get(key)
        for name in METRIC_DEFINITIONS:
            item = hand.get("metrics", {}).get(name, {})
            for suffix in ("values", "valid", "reasons"):
                row[f"{side}__{name}__{suffix}"] = item.get(suffix)

    def normalize(value, dtype):
        # Parquet's fixed-size-list encoding cannot round-trip a null parent list.
        # A fixed vector of null elements preserves missingness without fake zeroes.
        if pa.types.is_fixed_size_list(dtype):
            value = [None] * dtype.list_size if value is None else value
            return [normalize(v, dtype.value_type) for v in value]
        if pa.types.is_struct(dtype):
            value = value or {}
            return {field.name: normalize(value.get(field.name), field.type) for field in dtype}
        return value

    return {field.name: normalize(row.get(field.name), field.type) for field in schema()}


def decode(row, metric_names=None):
    frame = {
        k: row.get(k)
        for k in (
            "frame_index",
            "source_frame_index",
            "timestamp_s",
            "end_s",
            "video_timestamp_s",
            "source_duration_s",
            "source_end_s",
            "coordinate_unit",
            "scale_status",
            "scale_id",
            "image_status",
            "geometry",
        )
    }
    geometry = frame.get("geometry")
    if geometry:

        def fix_geometry(g):
            if not g or not any(v is not None for v in g.get("valid", [])):
                return None
            for key in ("joints_camera", "world_joints", "wrist_rotations_camera"):
                if g.get(key) is not None:
                    g[key] = [
                        values
                        if g["valid"][h] and any(x is not None for sub in values for x in sub)
                        else None
                        for h, values in enumerate(g[key])
                    ]
                    if not any(value is not None for value in g[key]):
                        g[key] = None
            return g

        fix_geometry(geometry)
        geometry["raw"] = fix_geometry(geometry.get("raw"))
        geometry["missing_reasons"] = dict(geometry.get("missing_reasons") or [])
        if geometry.get("camera", {}).get("valid") is None:
            geometry["camera"] = None
        if not any(v is not None for v in geometry.get("valid", [])):
            frame["geometry"] = None
    if frame["video_timestamp_s"] is None:
        frame.pop("video_timestamp_s")
    frame["hands"] = []
    for side in ("left", "right"):
        hand = {"side": side, "metrics": {}}
        for key in (
            "valid",
            "inferred",
            "reason",
            "reason_source",
            "segment_id",
            "projection_state",
            "flow_state",
            "flow_compute_reason",
            "projected",
            "projectable",
            "positive_depth",
            "flow_reliable_joints",
        ):
            hand[key] = row.get(f"{side}__{key}")
        for name, definition in METRIC_DEFINITIONS.items():
            if metric_names is not None and name not in metric_names:
                continue
            values = row.get(f"{side}__{name}__values") or [None] * len(definition["elements"])
            good = [v for v in values if v is not None and math.isfinite(v)]
            item = {
                **definition,
                "element_ids": definition["elements"],
                "values": values,
                "valid": [bool(v) for v in (row.get(f"{side}__{name}__valid") or [False] * len(values))],
                "reasons": row.get(f"{side}__{name}__reasons") or ["not_computable"] * len(values),
                "method_version": METHOD_VERSION,
                "value": max(good) if good else None,
                "joint_indices": [definition["elements"][values.index(max(good))]] if good else [],
            }
            item.update(
                coordinate_space=definition.get("coordinate_space", "camera"),
                scale_status=frame.get("scale_status"),
                scale_id=frame.get("scale_id"),
            )
            if name == "bone_length":
                item["unit"] = frame.get("coordinate_unit") or "track_unit"
            if definition["element_kind"] == "bone":
                from ..hand_temporal import PARENTS

                item["bone_edges"] = [[int(PARENTS[k]), k] for k in definition["elements"]]
            hand["metrics"][name] = item
        if hand.get("projected") is not None and not any(
            v is not None for xy in hand["projected"] for v in xy
        ):
            hand["projected"] = None
        if "flow_residual" in hand["metrics"]:
            hand["flow_residuals_normalized"] = hand["metrics"]["flow_residual"]["values"]
        frame["hands"].append(hand)
    return frame


def write_frames(snapshot, source_id, frames, row_group_size=4096, annotation_sha256=None):
    """分片完成后才登记；中断文件不能被回放查询读到。"""
    snapshot = Path(snapshot)
    folder = snapshot / "metrics" / source_id / (annotation_sha256 or "unversioned")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "frames.parquet"
    temporary = target.with_suffix(".parquet.tmp")
    writer = pq.ParquetWriter(temporary, schema(), compression="zstd")
    summaries = {}
    try:
        batch = []

        def flush():
            if not batch:
                return
            writer.write_table(
                pa.Table.from_pylist([encode(f) for f in batch], schema=schema()),
                row_group_size=row_group_size,
            )
            batch.clear()

        for frame in frames:
            batch.append(frame)
            for hand in frame.get("hands", []):
                for name, item in hand.get("metrics", {}).items():
                    key = (hand["side"], name)
                    summary = summaries.setdefault(
                        key, {"total_elements": 0, "valid_elements": 0, "min": None, "max": None, "sum": 0.0}
                    )
                    for value in item.get("values", []):
                        summary["total_elements"] += 1
                        if value is None or not math.isfinite(value):
                            continue
                        summary["valid_elements"] += 1
                        summary["min"] = value if summary["min"] is None else min(summary["min"], value)
                        summary["max"] = value if summary["max"] is None else max(summary["max"], value)
                        summary["sum"] += value
            if len(batch) >= row_group_size:
                flush()
        flush()
        writer.close()
        os.replace(temporary, target)
    except BaseException:
        writer.close()
        temporary.unlink(missing_ok=True)
        raise
    relative = str(target.relative_to(snapshot))
    # 登记本身也按 row group 读取轻量列，不把全视频索引列表攒在内存里。
    parquet = pq.ParquetFile(target)
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        for group in range(parquet.num_row_groups):
            rows = parquet.read_row_group(group, columns=["frame_index", "timestamp_s", "end_s"]).to_pylist()
            db.executemany(
                "INSERT INTO frames VALUES(?,?,?,?,?,?,?)",
                (
                    (source_id, f["frame_index"], f["timestamp_s"], f["end_s"], relative, group, j)
                    for j, f in enumerate(rows)
                ),
            )
            db.execute(
                "INSERT INTO row_groups VALUES(?,?,?,?,?,?,?,?)",
                (
                    source_id,
                    relative,
                    group,
                    rows[0]["frame_index"],
                    rows[-1]["frame_index"] + 1,
                    rows[0]["timestamp_s"],
                    max(r["end_s"] for r in rows),
                    len(rows),
                ),
            )
        for (side, name), summary in summaries.items():
            count = summary["valid_elements"]
            summary["mean"] = summary.pop("sum") / count if count else None
            db.execute(
                "INSERT INTO metric_summaries VALUES(?,?,?,?)",
                (source_id, side, name, json.dumps(summary, allow_nan=False)),
            )
    return str(target.relative_to(snapshot))


def iter_frames(snapshot, source_id, *, start=None, end=None, columns=None, metric_names=None):
    snapshot = Path(snapshot)
    clauses = ["source_id=?"]
    params = [source_id]
    if start is not None:
        clauses.append("time_end>?")
        params.append(start)
    if end is not None:
        clauses.append("time_start<?")
        params.append(end)
    with sqlite3.connect((snapshot / "frames.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        groups = db.execute(
            "SELECT parquet_path,row_group FROM row_groups WHERE "
            + " AND ".join(clauses)
            + " ORDER BY frame_start",
            params,
        ).fetchall()
    for relative, group in groups:
        path = (snapshot / relative).resolve()
        if not path.is_relative_to(snapshot.resolve()):
            raise ValueError("Parquet 不在批次目录内")
        read_columns = None if columns is None else list(dict.fromkeys(["timestamp_s", *columns]))
        if columns is None and metric_names is not None:
            # Playback needs geometry and one plotted metric, not every repeated
            # joint/bone definition. The complete stored values stay untouched.
            excluded = tuple(
                f"{side}__{name}__"
                for side in ("left", "right")
                for name in METRIC_DEFINITIONS
                if name not in metric_names
            )
            read_columns = [name for name in schema().names if not name.startswith(excluded)]
        table = pq.ParquetFile(path).read_row_group(group, columns=read_columns)
        # Filter in Arrow before constructing Python objects. A six-second
        # playback window must not materialize all 4096 rows of a row group.
        if start is not None:
            table = table.filter(pc.greater_equal(table["timestamp_s"], start))
        if end is not None:
            table = table.filter(pc.less(table["timestamp_s"], end))
        for row in table.to_pylist():
            yield decode(row, metric_names=metric_names) if columns is None else row
