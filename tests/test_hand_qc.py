"""手部质检的证据边界、媒体对齐、源保护与人工评估。"""

import json
from fractions import Fraction

import av
import numpy as np
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import HandTrack, save_hand_track
from ego_pipeline.hand_qc.metrics import coordinate_frames
from ego_pipeline.hand_qc.service import frame_window, open_run, run
from ego_pipeline.hand_qc.settings import validate
from ego_pipeline.hand_temporal import PARENTS


def track(times):
    n = len(times)
    joints = np.zeros((n, 2, 21, 3))
    joints[:, :, 0] = [[-0.12, -0.08, 0.7], [0.12, -0.08, 0.7]]
    for j in range(1, 21):
        finger = (j - 1) // 4
        joints[:, :, j] = joints[:, :, PARENTS[j]] + [
            (0.003 * (finger - 2)),
            0.05 if PARENTS[j] == 0 else 0.025,
            0.001,
        ]
    return HandTrack(
        np.asarray(times),
        joints,
        np.tile(np.eye(3), (n, 2, 1, 1)),
        np.ones((n, 2), bool),
        np.zeros((n, 2), bool),
    )


def pixels(hand):
    return hand[:, :2] / hand[:, 2:3] * 500 + [160, 120]


def dataset(tmp_path, *, n=12, vfr=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / "source.mp4"
    rng = np.random.default_rng(91)
    texture = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.roll(texture, i * 2, axis=1), format="rgb24")
            frame.pts = 30 + i * 2 - i % 2 if vfr else i
            frame.time_base = Fraction(1, 20)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(video)) as container:
        times = [float(f.pts * f.time_base) for f in container.decode(video=0)]
    hands = track(times)
    save_hand_track(tmp_path / "hands.npz", hands)
    (tmp_path / "calibration.json").write_text(
        json.dumps({"camera": {"width": 320, "height": 240, "fx": 500, "fy": 500, "cx": 160, "cy": 120}})
    )
    row = {
        "id": "sample",
        "video_path": str(video),
        "hands_path": str(tmp_path / "hands.npz"),
        "calibration_path": str(tmp_path / "calibration.json"),
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")

    return manifest, row, hands


def test_full_joint_metrics_are_not_argmax_only():
    hands = track(np.arange(8) / 20)
    hands.joints_camera[3, 0, 8, 0] += 0.025
    hands.joints_camera[3, 0, 12, 0] += 0.07
    rows = coordinate_frames(hands, validate())
    m = rows[3]["hands"][0]["metrics"]["finger_residual"]
    assert len(m["values"]) == 20
    assert m["values"][7] > 0 and m["values"][11] > m["values"][7]
    assert "events" not in rows[3] and "flags" not in rows[3]["hands"][0]


def test_parquet_roundtrip_and_hash_preservation(tmp_path):
    manifest, source, hands = dataset(tmp_path)
    before = {k: file_digest(source[k]) for k in ("video_path", "hands_path", "calibration_path")}
    result = run(manifest, tmp_path / "out", {"row_group_size": 4})
    assert result["schema_version"] == "ego.hand_qc.v4"
    snapshot, reports = open_run(tmp_path / "out")
    assert reports["sample"]["status"] in ("complete", "partial")
    frames = frame_window(snapshot, "sample", 0, 1)["frames"]
    assert len(frames) == 12
    assert len(frames[3]["hands"][0]["metrics"]["bone_length"]["values"]) == 20
    assert frames[0]["hands"][0]["metrics"]["finger_residual"]["values"] == [None] * 20
    import sqlite3

    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        assert "payload" not in [r[1] for r in db.execute("PRAGMA table_info(frames)")]
        assert db.execute("SELECT COUNT(*) FROM row_groups").fetchone()[0] == 3
    assert {k: file_digest(source[k]) for k in before} == before


def test_old_threshold_config_rejected():
    with pytest.raises(ValueError, match="退役"):
        validate({"thresholds": {"bone_change": 0.2}})


def test_project_retains_other_joints():
    from ego_pipeline.hand_qc.vision import project

    xyz = np.ones((21, 3))
    xyz[8, 2] = -1
    uv = project(xyz, {"intrinsics": {"fx": 1, "fy": 1, "cx": 0, "cy": 0}})
    assert np.isfinite(uv[7]).all() and np.isnan(uv[8]).all()


def test_actual_bone_ratio_and_degenerate_reference_remain_quantitative():
    hands = track([0.0, 0.05, 0.1])
    rows = coordinate_frames(hands, validate())
    xyz = hands.joints_camera[1, 0]
    expected = np.linalg.norm(xyz[1:] - xyz[PARENTS[1:]], axis=1) / np.linalg.norm(xyz[9] - xyz[0])
    np.testing.assert_allclose(rows[1]["hands"][0]["metrics"]["bone_ratio"]["values"], expected)
    hands.joints_camera[:, :, 9] = hands.joints_camera[:, :, 0]
    rows = coordinate_frames(hands, validate())
    ratio = rows[1]["hands"][0]["metrics"]["bone_ratio"]
    assert ratio["values"] == [None] * 20
    assert ratio["reasons"] == ["degenerate_palm_reference"] * 20
    assert rows[1]["hands"][0]["metrics"]["wrist_residual"]["values"] == [None]


def test_lk_keeps_each_computable_joint_without_whole_hand_minimum():
    from types import SimpleNamespace

    from ego_pipeline.hand_qc.vision import flow_compare

    hands = track([0.0, 0.05])
    rows = coordinate_frames(hands, validate())
    for row in rows:
        for hand in row["hands"]:
            hand["projected"] = pixels(hands.joints_camera[0, 0]).tolist()
    calls = []

    def lk(a, b, points, initial, **kwargs):
        calls.append(points)
        n = len(points)
        if len(calls) % 2:
            moved = points.copy()
            moved[7, 0, 0] += 2
            moved[12, 0, 0] += 7
            good = np.zeros((n, 1), np.uint8)
            good[[7, 12]] = 1
            return moved, good, np.ones((n, 1), np.float32)
        return calls[-2].copy(), np.ones((n, 1), np.uint8), None

    fake = SimpleNamespace(calcOpticalFlowPyrLK=lk, OPTFLOW_LK_GET_MIN_EIGENVALS=8)
    gray = np.zeros((240, 320), np.uint8)
    flow_compare(rows[0], rows[1], gray, gray, validate(), fake)
    measurement = rows[1]["hands"][0]["metrics"]["flow_residual"]
    assert measurement["values"][7] > 0
    assert measurement["values"][12] > measurement["values"][7]
    assert measurement["values"][6] is None
    assert measurement["valid"].count(True) == 2
