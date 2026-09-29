from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "check_decoder_pixels", Path(__file__).parents[1] / "scripts/check_decoder_pixels.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def manifest(tmp_path, count=1):
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps({"session_id": f"s{i}", "video_path": "private-input.mp4"}) + "\n"
                            for i in range(count)))
    return path


def test_real_pixels_and_nonzero_variable_pts_compare_without_prepass(tmp_path):
    path = tmp_path / "private-input.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=60)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 60)
        stream.options = {"bf": "2", "g": "12"}
        for index, pts in enumerate((20, 21, 23, 24, 27, 29)):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 30, np.uint8), format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 60)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    output = tmp_path / "checkpoint.json"
    result = check.run(manifest(tmp_path), output, 10)
    assert result["status"] == "passed"
    assert result["all_arrays_equal"] is True
    assert result["compared_frames"] == 6
    assert result["sessions"][0]["first_pts_s"] > 0
    assert "private-input" not in output.read_text()


def test_session_checkpoint_survives_budget_stop(tmp_path):
    output = tmp_path / "checkpoint.json"
    calls = []

    def compare(path, deadline, row):
        assert path == tmp_path / "private-input.mp4"
        calls.append(row["ordinal"])
        if row["ordinal"] == 1:
            checkpoint = json.loads(output.read_text())
            assert checkpoint["completed_sessions"] == 1
            row["compared_frames"] = 2
            raise check.BudgetExpired
        row["compared_frames"] = 6

    result = check.run(manifest(tmp_path, 3), output, 10, compare=compare)
    assert result["status"] == "incomplete"
    assert result["all_arrays_equal"] is None
    assert result["completed_sessions"] == 1
    assert result["compared_frames"] == 6
    assert result["current_session"]["compared_frames"] == 2
    assert calls == [0, 1]
    assert json.loads(output.read_text()) == result


def test_error_text_does_not_expose_path_and_is_not_called_pixel_mismatch(tmp_path):
    output = tmp_path / "checkpoint.json"

    def broken(*_):
        raise OSError("cannot open /private/source/root/video.mp4")

    result = check.run(manifest(tmp_path), output, 10, compare=broken)
    assert result["status"] == "failed"
    assert result["all_arrays_equal"] is None
    assert result["current_session"]["error_type"] == "OSError"
    assert "/private/source" not in output.read_text()


def test_pixel_mismatch_stops_following_sessions(tmp_path):
    def mismatch(*_):
        raise check.ComparisonFailed("pixel_mismatch")

    result = check.run(manifest(tmp_path, 2), tmp_path / "out.json", 10, compare=mismatch)
    assert result["status"] == "failed"
    assert result["all_arrays_equal"] is False
    assert result["completed_sessions"] == 0


def test_existing_checkpoint_is_not_overwritten(tmp_path):
    output = tmp_path / "checkpoint.json"
    output.write_text("old evidence")
    with pytest.raises(FileExistsError):
        check.run(manifest(tmp_path), output, 10)
    assert output.read_text() == "old evidence"
