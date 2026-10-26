"""量化分片的时序上下文、缺测和只读窗口边界。"""

import json
import sqlite3

import av
import numpy as np
import pytest
from test_hand_qc import dataset, track

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import CameraTrack, save_camera_track
from ego_pipeline.hand_qc import storage
from ego_pipeline.hand_qc.geometry_view import prepare_geometry
from ego_pipeline.hand_qc.metrics import coordinate_frames, iter_coordinate_frames
from ego_pipeline.hand_qc.service import exact_frame, open_run, run
from ego_pipeline.hand_qc.settings import validate


def test_rowgroup_boundary_keeps_derivatives_and_exact_reads_only_matching_group(tmp_path, monkeypatch):
    times = np.array([0, 0.04, 0.11, 0.19, 0.3, 0.34, 0.43, 0.55, 0.62, 0.7, 0.77])
    hands = track(times)
    hands.scale_status = "relative"
    hands.scale_id = "one-session"
    hands.joints_camera[..., 0] += times[:, None, None] ** 2
    camera = CameraTrack(
        times,
        np.column_stack([times**2, np.zeros((len(times), 2))]),
        np.tile(np.eye(3), (len(times), 1, 1)),
        np.ones(len(times), bool),
        np.zeros(len(times), int),
        "relative",
        "one-session",
    )
    source = {"camera_path": str(save_camera_track(tmp_path / "camera.npz", camera)), "break_frames": [8]}
    cfg = validate({"max_gap_s": 1.0, "row_group_size": 4})
    _, attach = prepare_geometry(source, hands, cfg)
    storage.init_db(tmp_path / "frames.sqlite")
    storage.write_frames(
        tmp_path, "one", (attach(r) for r in iter_coordinate_frames(hands, cfg, break_frames=[8])), 4
    )
    # 行组两侧的导数都消费完整轨迹的相邻真PTS，不能把第4帧当新轨迹。
    for index in (3, 4, 5):
        row = exact_frame(tmp_path, "one", index=index)
        assert row["geometry"]["motion"]["left_acceleration"] == pytest.approx(2.0)
        assert row["geometry"]["camera"]["acceleration"] == pytest.approx(2.0)
        assert row["hands"][0]["metrics"]["bone_length"]["unit"] == "relative_unit"
        assert row["hands"][0]["metrics"]["bone_length"]["scale_id"] == "one-session"
    for index in (7, 8):
        row = exact_frame(tmp_path, "one", index=index)
        assert row["geometry"]["motion"]["left_acceleration"] is None
        assert row["geometry"]["camera"]["acceleration"] is None
        assert "camera.acceleration" in row["geometry"]["missing_reasons"]
    calls = []
    original = storage.pq.ParquetFile

    class Reader:
        def __init__(self, *a, **kw):
            self.reader = original(*a, **kw)

        def read_row_group(self, index, **kw):
            calls.append(index)
            return self.reader.read_row_group(index, **kw)

    monkeypatch.setattr(storage.pq, "ParquetFile", Reader)
    assert exact_frame(tmp_path, "one", index=5)["frame_index"] == 5
    assert calls == [1]


def test_failed_generator_never_registers_partial_file(tmp_path):
    storage.init_db(tmp_path / "frames.sqlite")

    def interrupted():
        yield from iter(coordinate_frames(track([0.0, 0.05]), validate()))
        raise RuntimeError("source changed before publication")

    with pytest.raises(RuntimeError, match="source changed"):
        storage.write_frames(tmp_path, "one", interrupted(), 1)
    with sqlite3.connect(tmp_path / "frames.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM row_groups").fetchone()[0] == 0
    assert not list(tmp_path.rglob("*.parquet"))
    assert not list(tmp_path.rglob("*.tmp"))


def test_source_identity_and_frame_duration_are_not_sampling_assumptions(tmp_path):
    manifest, source, _ = dataset(tmp_path / "input", n=6, vfr=True)
    source.update(
        video_id="video-1",
        source_sha256=file_digest(source["video_path"]),
        provenance={"catalog_import_id": "official-import"},
    )
    manifest.write_text(json.dumps(source) + "\n")
    run(manifest, tmp_path / "out", {"row_group_size": 2})
    snapshot, reports = open_run(tmp_path / "out")
    assert reports["sample"]["identity"]["import_id"] == "official-import"
    assert reports["sample"]["identity"]["source_sha256"] == source["source_sha256"]
    with av.open(source["video_path"]) as media:
        durations = [float(f.duration * f.time_base) if f.duration else None for f in media.decode(video=0)]
    for i, duration in enumerate(durations):
        row = exact_frame(snapshot, "sample", index=i)
        assert row["source_duration_s"] == duration
        assert (
            row["source_end_s"] == pytest.approx(row["timestamp_s"] + duration)
            if duration is not None
            else row["source_end_s"] is None
        )
    source["source_sha256"] = "0" * 64
    manifest.write_text(json.dumps(source) + "\n")
    assert run(manifest, tmp_path / "wrong")["statuses"] == {"failed": 1}


def test_discontinuous_original_frame_indices_break_derivative_context(tmp_path):
    manifest, source, hands = dataset(tmp_path / "input", n=6)
    mapping = tmp_path / "mapping.npz"
    np.savez(
        mapping,
        source_timestamps_s=hands.timestamps_s,
        preview_timestamps_s=hands.timestamps_s,
        source_frame_indices=np.array([100, 101, 110, 111, 112, 113]),
    )
    source["timestamp_map_path"] = str(mapping)
    manifest.write_text(json.dumps(source) + "\n")
    run(manifest, tmp_path / "out")
    snapshot, _ = open_run(tmp_path / "out")
    before = exact_frame(snapshot, "sample", index=1)
    after = exact_frame(snapshot, "sample", index=2)
    assert after["source_frame_index"] == 110
    assert before["hands"][0]["segment_id"] != after["hands"][0]["segment_id"]
    assert before["geometry"]["motion"]["left_acceleration"] is None
    assert after["geometry"]["motion"]["left_speed"] is None
    assert after["hands"][0]["metrics"]["finger_residual"]["values"] == [None] * 20
