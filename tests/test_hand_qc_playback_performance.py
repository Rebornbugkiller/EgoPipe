"""Playback transports less data without changing stored measurements or PTS."""

import gzip
import json
import urllib.request

import pytest
from test_hand_qc import dataset, track
from test_hand_qc_geometry_web import http_api

from ego_pipeline.contracts import file_digest
from ego_pipeline.hand_qc import storage
from ego_pipeline.hand_qc.metrics import coordinate_frames
from ego_pipeline.hand_qc.service import frame_window, open_run, run
from ego_pipeline.hand_qc.settings import validate


@pytest.mark.parametrize("metric", ["bone_length", "wrist_residual", "flow_residual", "camera_speed", None])
def test_compact_window_preserves_geometry_selected_metric_and_exact_time(tmp_path, metric):
    manifest, _, _ = dataset(tmp_path / "input", n=6, vfr=True)
    run(manifest, tmp_path / "out")
    snapshot, _ = open_run(tmp_path / "out")
    hashes = {str(p): file_digest(p) for p in snapshot.rglob("*") if p.is_file()}
    full = frame_window(snapshot, "sample", 0, 2)
    compact = frame_window(snapshot, "sample", 0, 2, detail="playback", metric=metric)
    assert compact["detail"] == "playback" and not compact["truncated"]
    assert len(compact["frames"]) == len(full["frames"]) == 6
    for expected, actual in zip(full["frames"], compact["frames"], strict=True):
        assert {k: v for k, v in actual.items() if k != "hands"} == {
            k: v for k, v in expected.items() if k != "hands"
        }
        for a, b in zip(expected["hands"], actual["hands"], strict=True):
            assert {k: v for k, v in a.items() if k not in {"metrics", "flow_residuals_normalized"}} == {
                k: v for k, v in b.items() if k not in {"metrics", "flow_residuals_normalized"}
            }
            assert b["metrics"] == ({metric: a["metrics"][metric]} if metric in a["metrics"] else {})
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 2
    assert hashes == {str(p): file_digest(p) for p in snapshot.rglob("*") if p.is_file()}


def test_arrow_slices_before_python_conversion_and_projects_unused_metrics(tmp_path, monkeypatch):
    storage.init_db(tmp_path / "frames.sqlite")
    rows = coordinate_frames(track([i / 10 for i in range(20)]), validate())
    storage.write_frames(tmp_path, "sample", rows, 4096)
    sizes, columns = [], []
    original = storage.pq.ParquetFile

    class Table:
        def __init__(self, table):
            self.table = table

        def __getitem__(self, key):
            return self.table[key]

        def filter(self, mask):
            return Table(self.table.filter(mask))

        def to_pylist(self):
            sizes.append(self.table.num_rows)
            return self.table.to_pylist()

    class Reader:
        def __init__(self, *args, **kwargs):
            self.reader = original(*args, **kwargs)

        def read_row_group(self, index, **kwargs):
            columns.append(kwargs.get("columns"))
            return Table(self.reader.read_row_group(index, **kwargs))

    monkeypatch.setattr(storage.pq, "ParquetFile", Reader)
    result = frame_window(tmp_path, "sample", 0.5, 0.7, detail="playback", metric="wrist_residual")
    assert [r["frame_index"] for r in result["frames"]] == [5, 6]
    assert sizes == [2]  # The other 18 rows never become Python dicts.
    assert "left__wrist_residual__values" in columns[0]
    assert "left__bone_length__values" not in columns[0]


def test_window_http_compression_is_negotiated_and_decodes_to_identical_values(tmp_path):
    manifest, _, _ = dataset(tmp_path / "input", n=6, vfr=True)
    run(manifest, tmp_path / "out")
    with http_api(tmp_path / "out") as (base, get):
        path = "/api/frames?id=sample&start=0&end=2&detail=playback&metric=bone_length"
        plain = get(path)
        with urllib.request.urlopen(
            urllib.request.Request(base + path, headers={"Accept-Encoding": "gzip"})
        ) as response:
            wire = response.read()
            assert response.headers["Content-Encoding"] == "gzip"
            assert response.headers["Vary"] == "Accept-Encoding"
            assert int(response.headers["Content-Length"]) == len(wire)
            assert json.loads(gzip.decompress(wire)) == plain
            assert len(wire) < len(gzip.decompress(wire)) / 2
        with urllib.request.urlopen(
            urllib.request.Request(base + path, headers={"Accept-Encoding": "gzip;q=0"})
        ) as response:
            assert response.headers.get("Content-Encoding") is None
            assert json.load(response) == plain
        full = get("/api/frame?id=sample&frame=3")
        assert "bone_ratio" in full["hands"][0]["metrics"]
        assert full["source_frame_index"] == 3


@pytest.mark.parametrize("kwargs", [{"detail": "bad"}, {"detail": "playback", "metric": "../bad"}])
def test_invalid_playback_query_is_rejected_before_reading_storage(tmp_path, kwargs):
    with pytest.raises(ValueError):
        frame_window(tmp_path, "missing", 0, 1, **kwargs)
