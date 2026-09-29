from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego_pipeline.backends import common
from ego_pipeline.backends.common import BackendError, iter_video_frames
from ego_pipeline.backends.prefetch import BoundedPrefetch
from ego_pipeline.media import index_video


def fake_video(monkeypatch, tmp_path, *, available=4, decode_error=None, flush_error=None):
    events = []

    class Frames:
        def __init__(self):
            self.count = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.count == available:
                if decode_error:
                    raise decode_error
                raise StopIteration
            index = self.count
            self.count += 1
            events.append(("decode", index))
            return SimpleNamespace(pts=index, time_base=Fraction(1, 60),
                                   to_ndarray=lambda **_: np.full((2, 2, 3), index, dtype=np.uint8))

        def close(self):
            events.append("iterator.close")

    def flush():
        events.append("flush")
        if flush_error:
            raise flush_error

    stream = SimpleNamespace(time_base=Fraction(1, 60),
                             codec_context=SimpleNamespace(flush_buffers=flush))

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append("container.close")

        def decode(self, **_):
            return Frames()

    path = tmp_path / "video.mp4"
    path.touch()
    monkeypatch.setattr(common, "dependency", lambda _: SimpleNamespace(open=lambda *a, **kw: Container()))
    request = {"video_path": str(path), "timestamps_s": [0, 1 / 60], "frame_start": 0, "frame_end": 2}
    return request, events


@pytest.mark.parametrize("value", [0, 1, "true", None, [], {}])
def test_flush_flag_requires_real_bool_before_open(value):
    with pytest.raises(BackendError, match="decoder_flush_on_close"):
        list(iter_video_frames({}, decoder_flush_on_close=value))


def test_flush_candidate_stops_at_requested_frame_and_closes_before_container(tmp_path, monkeypatch):
    request, events = fake_video(monkeypatch, tmp_path)
    rows = list(iter_video_frames(request, selected={0}, decoder_flush_on_close=True))
    assert [index for index, _ in rows] == [0]
    assert events == [("decode", 0), ("decode", 1), "flush", "iterator.close", "container.close"]
    events.clear()
    list(iter_video_frames(request))
    assert events == [("decode", 0), ("decode", 1), ("decode", 2), "container.close"]


def test_flush_also_runs_on_generator_cancellation(tmp_path, monkeypatch):
    request, events = fake_video(monkeypatch, tmp_path)
    frames = iter_video_frames(request, decoder_flush_on_close=True)
    next(frames)
    frames.close()
    assert events == [("decode", 0), "flush", "iterator.close", "container.close"]


@pytest.mark.parametrize("kind", ["pts", "missing", "decode"])
def test_original_decoder_failure_is_preserved_when_flush_also_fails(tmp_path, monkeypatch, kind):
    decode_error = OSError("corrupt packet") if kind == "decode" else None
    request, events = fake_video(monkeypatch, tmp_path, available=1 if kind != "pts" else 4,
                                 decode_error=decode_error, flush_error=RuntimeError("flush broke"))
    if kind == "pts":
        request["timestamps_s"][1] += 0.0001
    with pytest.raises(OSError if kind == "decode" else BackendError) as caught:
        list(iter_video_frames(request, decoder_flush_on_close=True))
    if decode_error:
        assert caught.value is decode_error
    else:
        assert ("PTS" if kind == "pts" else "解码帧数不足") in str(caught.value)
    assert caught.value.decoder_cleanup_errors == [
        {"operation": "decoder.flush_buffers", "type": "RuntimeError", "message": "flush broke"}]
    assert events[-3:] == ["flush", "iterator.close", "container.close"]


@pytest.mark.parametrize("cancel", [False, True])
def test_flush_failure_never_reports_success(tmp_path, monkeypatch, cancel):
    request, events = fake_video(monkeypatch, tmp_path, flush_error=RuntimeError("flush broke"))
    frames = iter_video_frames(request, decoder_flush_on_close=True)
    with pytest.raises(BackendError, match="收尾失败") as caught:
        if cancel:
            next(frames)
            frames.close()
        else:
            list(frames)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert events[-3:] == ["flush", "iterator.close", "container.close"]


@pytest.fixture
def hevc_video(tmp_path):
    if "libx265" not in av.codecs_available:
        pytest.skip("当前 PyAV 没有 libx265；真实 HEVC 测试不可用")
    path = tmp_path / "bframes-hevc.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx265", rate=60)
        stream.width = stream.height = 96
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 60)
        stream.options = {"x265-params": "pools=1:frame-threads=1:log-level=error:bframes=3:keyint=12"}
        yy, xx = np.indices((96, 96))
        for index in range(48):
            rgb = np.stack(((xx * 3 + index * 7) % 256, (yy + index * 13) % 256,
                            (xx + yy + index * 17) % 256), axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 60)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path, index_video(path)["timestamps_s"]


@pytest.mark.parametrize("start,end", [(0, 32), (7, 31), (0, 48)])
@pytest.mark.parametrize("prefetch", [0, 2])
def test_real_hevc_truncated_and_eof_pixels_pts_survive_flush(hevc_video, start, end, prefetch):
    path, times = hevc_video
    request = {"video_path": str(path), "timestamps_s": times[start:end],
               "frame_start": start, "frame_end": end}
    expected = list(iter_video_frames(request, decoder_threads=4))

    def factory():
        return iter_video_frames(request, decoder_threads=4, decoder_flush_on_close=True)

    for _ in range(2):
        if prefetch:
            with BoundedPrefetch(factory, prefetch) as frames:
                actual = list(frames)
            assert not frames.thread.is_alive()
        else:
            actual = list(factory())
        assert [index for index, _ in actual] == list(range(start, end))
        assert [times[index] for index, _ in actual] == request["timestamps_s"]
        for (_, left), (_, right) in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(left, right)
