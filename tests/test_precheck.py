"""真实解码、原始量化、来源缓存与技术准入回归。"""

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.precheck import analyzer, intervals, service
from ego_pipeline.precheck.settings import policy_key, validate_settings


def video(path, *, black=False, frames=40, vfr=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.time_base = Fraction(1, 10)
        rng = np.random.default_rng(9)
        texture = rng.integers(25, 220, (64, 96, 3), dtype=np.uint8)
        for i in range(frames):
            pixels = np.zeros_like(texture) if black else np.roll(texture, i, axis=1)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = (30 + i * 2 - i % 2) if vfr else i
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def settings(**changes):
    return validate_settings({"analysis": {"timeout_s": 30.0, **changes}})


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def calibrated(mode="enforce"):
    config = settings()
    config["mode"] = mode
    return config


def analyze(path, tmp_path, **changes):
    directory = tmp_path / "analysis"
    directory.mkdir()
    return analyzer.analyze(path, directory, settings(**changes)["analysis"])


@pytest.mark.parametrize("black", [False, True])
def test_full_decode_quantifies_content_without_content_admission(tmp_path, black):
    path = video(tmp_path / "source.mp4", black=black)
    before = file_digest(path)
    report = analyze(path, tmp_path)
    assert report["coverage"]["decode"] == "full" and report["metadata"]["frame_count"] == 40
    assert report["coverage"]["sampled_frames"] == 4
    assert not any(key in report["metrics"] for key in ("black_ratio", "blur_ratio", "hand_usable_ratio"))
    assert intervals.evaluate(report, tmp_path / "analysis", settings())["handpose"]["decision"] == "pass"
    rows = pq.read_table(tmp_path / "analysis" / "metrics.parquet").to_pylist()
    assert len(rows) == 40 and sum(row["sampled"] for row in rows) == 4
    assert rows[1]["brightness_mean"] is None and rows[1]["dt_s"] == pytest.approx(0.1)
    if black:
        assert rows[0]["dark_pixel_ratio"] == 1 and rows[1]["mean_gray_difference"] == 0
    assert file_digest(path) == before


def test_measurement_failure_does_not_block_technical_admission(tmp_path, monkeypatch):
    monkeypatch.setattr(
        analyzer, "quality", lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic numeric failure"))
    )
    report = analyze(video(tmp_path / "source.mp4"), tmp_path)
    assert report["metric_computation_status"] == "partial" and not report["issues"]
    assert intervals.evaluate(report, tmp_path / "analysis", settings())["handpose"]["decision"] == "pass"
    rows = pq.read_table(tmp_path / "analysis" / "metrics.parquet").to_pylist()
    assert rows[0]["brightness_mean"] is None and rows[0]["measurement_reason"]


def test_vfr_keeps_source_pts_and_frame_durations(tmp_path):
    report = analyze(video(tmp_path / "source.mp4", vfr=True), tmp_path)
    rows = pq.read_table(tmp_path / "analysis" / "metrics.parquet").to_pylist()
    assert report["metadata"]["start_s"] == 3 and rows[0]["timestamp_s"] == 3
    assert {round(row["dt_s"], 1) for row in rows if row["dt_s"] is not None} == {0.1, 0.3}
    assert all(float(Fraction(row["time_base"]) * row["pts"]) == row["timestamp_s"] for row in rows)


@pytest.mark.parametrize("contents", [b"", b"not media"])
def test_invalid_media_cannot_pass(tmp_path, contents):
    path = tmp_path / "bad.mp4"
    path.write_bytes(contents)
    report = analyze(path, tmp_path)
    assert report["media_invalid"]
    assert intervals.evaluate(report, tmp_path / "analysis", settings())["handpose"]["decision"] != "pass"


@pytest.mark.parametrize(
    "config",
    [
        {"semantic": {"enabled": False}},
        {"analysis": {"model_path": None}},
        {"rules": {}},
        {"admission_policy": "content_review"},
        {"analysis": {"burst_seconds": 1}},
    ],
)
def test_retired_configuration_is_rejected(config):
    with pytest.raises(ValueError, match="移除|退役|迁移"):
        validate_settings(config)


def test_measurement_recipe_is_separate_from_technical_identity():
    one = settings()
    two = settings(sample_interval_s=2, dark_threshold=30, max_side=320)
    assert service.analysis_identity(one) != service.analysis_identity(two)
    assert service.technical_identity(one) == service.technical_identity(two)
    assert policy_key(one) == policy_key(two)


def test_service_cache_source_and_observation_artifacts_are_verified(tmp_path):
    video(tmp_path / "source.mp4")
    root = tmp_path / "output"
    config = calibrated()
    service.run_precheck(input_dir=tmp_path, output=root, config=config)
    snapshot, reports, _ = service.load_snapshot(root)
    report = reports[0]
    entries = service.read_jsonl(snapshot / "accepted.handpose.jsonl")
    assert entries
    assert service.verify_admission(entries[0], route="handpose", config=config)
    changed = settings(max_side=320)
    changed["mode"] = "enforce"
    assert service.verify_admission(entries[0], route="handpose", config=changed)
    (Path(report["analysis_dir"]) / "metrics.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        service.verify_admission(entries[0], route="handpose", config=config)


def test_source_replacement_during_scan_cannot_publish_cache_or_admission(tmp_path, monkeypatch):
    path = video(tmp_path / "source.mp4")
    root = tmp_path / "output"
    config = calibrated()

    def worker(source, config, directory):
        result = analyzer.analyze(source["video_path"], directory, config["analysis"])
        from ego_pipeline.store import write_json

        write_json(directory / "analysis.json", result)
        path.write_bytes(path.read_bytes() + b"changed during synthetic scan")
        return result, 0.1, 0.1

    monkeypatch.setattr(service, "execute_analysis", worker)
    service.run_precheck(input_dir=tmp_path, output=root, config=config)
    snapshot, reports, _ = service.load_snapshot(root)
    assert reports[0]["analysis"]["issues"] == ["source_changed_during_check"]
    assert not service.read_jsonl(snapshot / "accepted.handpose.jsonl")
    assert not list((root / "cache").rglob("success.json"))
