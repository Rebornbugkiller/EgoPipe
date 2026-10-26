"""有界写入 raw 数值与真实帧时间轴，不派生内容判断。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

METRICS = {
    "brightness_mean": {"unit": "gray_0_255", "scope": "frame", "method": "display_native_gray_mean"},
    "brightness_std": {"unit": "gray_0_255", "scope": "frame", "method": "display_native_gray_std"},
    "dark_pixel_ratio": {"unit": "ratio", "scope": "frame", "method": "gray_lte_configured_threshold"},
    "bright_pixel_ratio": {"unit": "ratio", "scope": "frame", "method": "gray_gte_configured_threshold"},
    "laplacian_variance": {
        "unit": "gray_squared",
        "scope": "frame",
        "method": "five_point_laplacian_variance",
    },
    "blockiness": {
        "unit": "gray_0_255",
        "scope": "frame",
        "method": "max_nonnegative_native_8_16_grid_boundary_minus_interior",
    },
    "mean_gray_difference": {
        "unit": "gray_0_255",
        "scope": "frame_pair",
        "method": "consecutive_scaled_gray_absolute_difference",
    },
    "max_gray_difference": {
        "unit": "gray_0_255",
        "scope": "frame_pair",
        "method": "consecutive_scaled_gray_absolute_difference",
    },
}
SCHEMA = pa.schema(
    [
        ("source_frame_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("timestamp_s", pa.float64()),
        ("pts", pa.int64()),
        ("time_base", pa.string()),
        ("duration_s", pa.float64()),
        ("sampled", pa.bool_()),
        ("measurement_state", pa.string()),
        ("measurement_reason", pa.string()),
        ("pair_state", pa.string()),
        ("pair_reason", pa.string()),
        ("pair_start_frame_index", pa.int64()),
        ("pair_start_s", pa.float64()),
        ("dt_s", pa.float64()),
        ("source_width", pa.int64()),
        ("source_height", pa.int64()),
        ("measurement_width", pa.int64()),
        ("measurement_height", pa.int64()),
        ("difference_width", pa.int64()),
        ("difference_height", pa.int64()),
        *[(name, pa.float64()) for name in METRICS],
        *[(name + "_reason", pa.string()) for name in METRICS],
    ]
)


class ObservationStreams:
    def __init__(self, output, policy=None):
        self.output = Path(output)
        self.timeline = (self.output / "frame-timeline.jsonl").open("x", encoding="utf-8")
        self.observations = (self.output / "observations.jsonl").open("x", encoding="utf-8")
        self.writer = pq.ParquetWriter(self.output / "metrics.parquet.tmp", SCHEMA, compression="zstd")
        self.buffer = []
        self.timeline_count = 0
        self.sample_count = 0
        self.errors = []
        self.stats = {name: {"count": 0, "sum": 0.0, "min": None, "max": None} for name in METRICS}

    def frame(self, row, metrics):
        self.timeline.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.timeline_count += 1
        full = {name: None for name in SCHEMA.names}
        full.update(row)
        full.update(metrics)
        full["source_frame_index"] = row["frame_index"]
        full.pop("status", None)
        for name in METRICS:
            if full[name] is None:
                scope = METRICS[name]["scope"]
                fallback = full["pair_reason"] if scope == "frame_pair" else full["measurement_reason"]
                full[name + "_reason"] = full[name + "_reason"] or fallback or "insufficient_spatial_extent"

        if full["sampled"]:
            self.sample_count += 1
            sample = {
                "frame_index": row["frame_index"],
                "source_frame_index": row["frame_index"],
                "timestamp_s": row.get("timestamp_s"),
                "kind": "sampled",
                "metrics": {k: full[k] for k in METRICS},
                "measurement_state": full["measurement_state"],
                "measurement_reason": full["measurement_reason"],
                "metric_reasons": {k: full[k + "_reason"] for k in METRICS if full[k] is None},
            }
            self.observations.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
        for name in METRICS:
            v = full[name]
            if v is not None and np.isfinite(v):
                st = self.stats[name]
                st["count"] += 1
                st["sum"] += v
                st["min"] = v if st["min"] is None else min(st["min"], v)
                st["max"] = v if st["max"] is None else max(st["max"], v)
        self.buffer.append(full)
        if len(self.buffer) >= 4096:
            self.flush()

    def flush(self):
        if self.buffer:
            self.writer.write_table(pa.Table.from_pylist(self.buffer, schema=SCHEMA), row_group_size=4096)
            self.buffer.clear()

    def close(self):
        self.flush()
        self.writer.close()
        self.timeline.close()
        self.observations.close()
        (self.output / "metrics.parquet.tmp").replace(self.output / "metrics.parquet")

    def summary(self):
        return {
            name: {
                "count": v["count"],
                "mean": v["sum"] / v["count"] if v["count"] else None,
                "min": v["min"],
                "max": v["max"],
            }
            for name, v in self.stats.items()
        }
