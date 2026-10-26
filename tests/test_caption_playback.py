"""播放缓存必须保持原 PTS，全帧、源身份和失败发布边界可验证。"""
import threading
import time
from fractions import Fraction

import av
import numpy as np
import pytest

from ego_pipeline.caption import playback
from ego_pipeline.contracts import file_digest
from ego_pipeline.media import index_video


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "original.mp4"
    tb = Fraction(1, 1000)
    pts = [12500, 12600, 12850, 13200]
    durations = dict(zip(pts, [100, 250, 350, 100], strict=True))
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = stream.codec_context.time_base = tb
        stream.options = {"bf": "0"}

        def mux(packets):
            for packet in packets:
                timestamp = round(packet.pts * packet.time_base / tb)
                packet.duration = round(durations[timestamp] * tb / packet.time_base)
                output.mux(packet)

        for i, timestamp in enumerate(pts):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 50, np.uint8), format="rgb24")
            frame.pts, frame.time_base = timestamp, tb
            mux(stream.encode(frame))
        mux(stream.encode(None))
    index = index_video(path)
    return {"video_path": str(path), "sha256": file_digest(path),
            "start_s": index["start_s"], "end_s": index["end_s"]}


def wait(cache, source, wanted="ready"):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        state = cache.request(source)
        if state["state"] == wanted:
            return state
        if state["state"] == "failed":
            pytest.fail(state["error"])
        time.sleep(.01)
    pytest.fail("预览缓存未在测试期限内完成")


def test_full_vfr_nonzero_pts_cache_preserves_frames_and_original(tmp_path, source, monkeypatch):
    src = playback.Source.read(source)
    original = src.path.read_bytes()
    before = src.path.stat()
    cache = tmp_path / "cache"
    media, metadata = playback.build_preview(src, cache)
    with av.open(str(src.path)) as video:
        expected = [float(f.pts * f.time_base) - source["start_s"] for f in video.decode(video=0)]
    with av.open(str(media)) as video:
        actual = [float(f.pts * f.time_base) for f in video.decode(video=0)]
        assert video.streams.video[0].codec_context.name == "h264"
    assert actual == pytest.approx(expected, abs=1e-6)
    assert len(actual) == 4 and actual == pytest.approx([0, .1, .35, .7])
    assert metadata["frame_count"] == 4
    assert metadata["time_transform"] == {"scale": 1., "source_offset_s": 12.5}
    assert metadata["duration_s"] == pytest.approx(.8)
    assert metadata["preview_sha256"] == file_digest(media)
    assert metadata["is_annotation_input"] is False and metadata["audio"] is False
    assert metadata["elapsed_s"] >= 0
    assert metadata["recipe"]["decoder_threads"] == 2
    assert metadata["recipe"]["encoder_threads"] == 4
    assert 2 * (metadata["recipe"]["decoder_threads"] + metadata["recipe"]["encoder_threads"]) <= 12
    assert src.path.read_bytes() == original and src.path.stat() == before
    monkeypatch.setattr(playback, "_encode", lambda *_: pytest.fail("有效缓存不应再次编码"))
    assert playback.build_preview(src, cache) == (media, metadata)


def test_changed_source_never_publishes_preview(tmp_path, source, monkeypatch):
    src = playback.Source.read(source)
    encode = playback._encode

    def changed(*args):
        result = encode(*args)
        src.path.write_bytes(src.path.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(playback, "_encode", changed)
    with pytest.raises(ValueError, match="发生变化"):
        playback.build_preview(src, tmp_path / "cache")
    assert not (tmp_path / "cache" / src.key).exists()
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_wrong_source_sha_and_encoder_failure_never_publish(tmp_path, source, monkeypatch):
    src = playback.Source.read({**source, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="指纹不一致"):
        playback.build_preview(src, tmp_path / "bad-sha")
    assert not (tmp_path / "bad-sha" / src.key).exists()
    src = playback.Source.read(source)

    def fail(*_):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(playback, "_encode", fail)
    with pytest.raises(RuntimeError, match="encoder failed"):
        playback.build_preview(src, tmp_path / "bad-encoder")
    assert not (tmp_path / "bad-encoder" / src.key).exists()


def test_request_is_async_deduplicated_and_ready_media_tamper_rejected(tmp_path, source):
    started, release = threading.Event(), threading.Event()
    calls = []

    def builder(src, root):
        calls.append(src.key)
        started.set()
        assert release.wait(5)
        return playback.build_preview(src, root)

    cache = playback.PlaybackCache(tmp_path / "cache", workers=1, builder=builder)
    assert cache.request(source)["state"] == "preparing"
    assert started.wait(2)
    for _ in range(5):
        assert cache.request(source)["state"] == "preparing"
    assert len(calls) == 1
    release.set()
    ready = wait(cache, source)
    assert len(calls) == 1
    ready["path"].write_bytes(b"tampered")
    assert cache.request(source)["state"] == "failed"


def test_bounded_queue_distinguishes_unaccepted_work_and_runs_at_most_two(tmp_path, source):
    release = threading.Event()
    active = 0
    maximum = 0
    lock = threading.Lock()
    both = threading.Event()

    def builder(*_):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            if active == 2:
                both.set()
        release.wait(5)
        with lock:
            active -= 1
        raise RuntimeError("test job finished")

    cache = playback.PlaybackCache(tmp_path / "cache", workers=2, max_queued=1, builder=builder)
    one = source
    two = {**source, "sha256": "2" * 64}
    assert cache.request(one)["queued"]
    # 等第一项被取走再放第二项，确保这个测试不依赖线程调度快慢。
    end = time.monotonic() + 2
    while cache.queue.qsize() and time.monotonic() < end:
        time.sleep(.001)
    assert cache.request(two)["queued"]
    assert both.wait(2)
    third = cache.request({**source, "sha256": "3" * 64})
    fourth = cache.request({**source, "sha256": "4" * 64})
    assert third["queued"] is True
    assert fourth["state"] == "preparing" and fourth["queue_full"] is True and fourth["queued"] is False
    assert maximum == 2
    release.set()
    cache.queue.join()


def test_source_change_while_queued_and_corrupt_cached_file_are_rejected(tmp_path, source):
    cache = playback.PlaybackCache(tmp_path / "cache", workers=1)
    ready = wait(cache, source)
    original = playback.Source.read(source)
    original.path.write_bytes(original.path.read_bytes() + b"changed")
    assert cache.request(source)["state"] == "failed"
    with pytest.raises(ValueError, match="发生变化"):
        playback.build_preview(original, tmp_path / "another")
    assert ready["path"].exists()  # 已有原缓存保留，源漂移时接口不可放行。


@pytest.mark.parametrize(("rotation", "sample_aspect_ratio"), [
    (90, Fraction(1)), (0, Fraction(2)), (90, Fraction(2)),
])
def test_preview_preserves_container_rotation_and_pixel_aspect_ratio(tmp_path, rotation, sample_aspect_ratio):
    """Default preview must display the same upright shape as the original MP4."""
    path = tmp_path / "display-geometry.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"bf": "0"}
        stream.sample_aspect_ratio = sample_aspect_ratio
        if rotation:
            if not hasattr(stream, "set_display_rotation"):
                pytest.skip("This PyAV cannot construct a rotated MP4 fixture")
            stream.set_display_rotation(rotation)
        for number in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), number * 50, np.uint8), format="rgb24")
            frame.pts, frame.time_base = 12500 + number * 100, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    index = index_video(path)
    sha256 = file_digest(path)
    source = playback.Source.read({"video_path": str(path), "sha256": sha256,
                                   "start_s": index["start_s"], "end_s": index["end_s"]})
    with av.open(str(path)) as original:
        original_stream = original.streams.video[0]
        original_sar = original_stream.sample_aspect_ratio or Fraction(1)
        original_frames = list(original.decode(original_stream))
        assert original_sar == sample_aspect_ratio
        assert original_frames[0].rotation == rotation
    media, _ = playback.build_preview(source, tmp_path / "cache")
    with av.open(str(media)) as preview:
        preview_stream = preview.streams.video[0]
        preview_sar = preview_stream.sample_aspect_ratio or Fraction(1)
        preview_frames = list(preview.decode(preview_stream))
    assert len(preview_frames) == len(original_frames) == 4
    assert preview_sar == original_sar
    assert [frame.rotation for frame in preview_frames] == [rotation] * len(preview_frames)
    assert (Fraction(preview_frames[0].width, preview_frames[0].height) * preview_sar
            == Fraction(original_frames[0].width, original_frames[0].height) * original_sar)
    assert [float(frame.pts * frame.time_base) for frame in preview_frames] == pytest.approx([0, .1, .2, .3])
    assert file_digest(path) == sha256
