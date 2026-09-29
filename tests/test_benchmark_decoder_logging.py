from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_wilor_feed import request

from ego_pipeline.backends import common

spec = importlib.util.spec_from_file_location("benchmark_decoder_logging", Path(__file__).parents[1] /
                                            "scripts" / "benchmark_decoder_logging.py")
logging_micro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logging_micro)


def test_native_logging_changes_callback_only_not_pixels_pts_or_decoder_config(tmp_path):
    restored, calls = [], []
    av = SimpleNamespace(__version__="cpu-mock", logging=SimpleNamespace(
        get_level=lambda: None, restore_default_callback=lambda: restored.append(True)))
    def frames(req, *, decoder_threads):
        calls.append(decoder_threads)
        for index in range(req["frame_start"], req["frame_end"]):
            yield index, np.full((2, 4, 3), index % 256, dtype=np.uint8)
    req = request(tmp_path, count=600, start=13)
    old = logging_micro.decode_hashes(req, "original", av_module=av, frame_factory=frames)
    native = logging_micro.decode_hashes(req, "native", av_module=av, frame_factory=frames,
                                          progress_path=tmp_path / "progress.json")
    assert restored == [True] and calls == [4, 4]
    assert old["pixel_pts_sha256"] == native["pixel_pts_sha256"]
    assert old["per_frame"] == native["per_frame"]
    assert old["frames"] == native["frames"] == 600
    assert old["prefetch_thread_stopped"] and native["prefetch_thread_stopped"]
    assert old["logging_level_before"] is None
    assert old["av_version"] == native["av_version"] == "cpu-mock"
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "complete"


def fake_container(monkeypatch, tmp_path, *, bad=False):
    video = tmp_path / "fake.mp4"
    video.touch()
    events, decoded = [], []
    codec = SimpleNamespace(thread_count=0, flush_buffers=lambda: events.append("flush"))
    stream = SimpleNamespace(codec_context=codec, thread_type="SLICE", time_base=Fraction(1, 60))
    class Container:
        streams = SimpleNamespace(video=[stream])
        def __enter__(self):
            return self
        def __exit__(self, *_):
            events.append("container_close")
        def decode(self, *, video):
            assert video == 0
            for index in range(650):
                decoded.append(index)
                yield SimpleNamespace(pts=index + int(bad and index == 11), time_base=Fraction(1, 60),
                                      to_ndarray=lambda *, format, index=index: np.full((2, 4, 3), index % 256,
                                                                                     dtype=np.uint8))
    def open_video(path, *, options):
        assert path == str(video) and options == {"err_detect": "explode"}
        return Container()
    monkeypatch.setattr(common, "dependency", lambda name: SimpleNamespace(open=open_video))
    req = {"video_path": str(video), "frame_start": 0, "frame_end": 600,
           "timestamps_s": [float(index * Fraction(1, 60)) for index in range(600)]}
    return req, events, decoded, codec, stream


def test_flush_candidate_preserves_pixels_and_does_not_drain_remaining_video(tmp_path, monkeypatch):
    req, events, decoded, codec, stream = fake_container(monkeypatch, tmp_path)
    old = list(common.iter_video_frames(req, decoder_threads=4))
    old_decoded = decoded.copy()
    decoded.clear()
    events.clear()
    flushed = list(logging_micro.iter_frames_flush(req, decoder_threads=4))
    assert old_decoded == decoded == list(range(601))  # 跟旧实现相同，没继续解余下49帧。
    assert events == ["flush", "container_close"]
    assert codec.thread_count == 4 and stream.thread_type == "AUTO"
    for a, b in zip(old, flushed):
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])


def test_flush_still_raises_bad_pts_and_runs_before_container_close(tmp_path, monkeypatch):
    req, events, decoded, *_ = fake_container(monkeypatch, tmp_path, bad=True)
    with pytest.raises(common.BackendError, match="PTS"):
        list(logging_micro.iter_frames_flush(req, decoder_threads=4))
    assert events == ["flush", "container_close"]
    assert decoded == list(range(12))


def test_suite_rejects_unbounded_diagnostics_before_running_process(tmp_path):
    with pytest.raises(ValueError, match="最多15秒"):
        logging_micro.run_suite("unused", tmp_path / "out", timeout_seconds=16)
    with pytest.raises(ValueError, match="最多75秒"):
        logging_micro.run_suite("unused", tmp_path / "out", total_seconds=76)
    with pytest.raises(ValueError, match="最多5个"):
        logging_micro.run_suite("unused", tmp_path / "out", modes=["original"] * 6)


@pytest.mark.parametrize("mode", ["original", "native", "flush"])
def test_short_or_wrong_numbered_decode_is_not_marked_complete(tmp_path, mode):
    av = SimpleNamespace(__version__="cpu-mock", logging=SimpleNamespace(
        get_level=lambda: None, restore_default_callback=lambda: None))
    def too_short(req, *, decoder_threads):
        yield 0, np.zeros((1, 1, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="未完成600"):
        logging_micro.decode_hashes(request(tmp_path, count=600), mode, av_module=av, frame_factory=too_short)
