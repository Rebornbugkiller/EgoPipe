from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego_pipeline.backends.common import BackendError, iter_video_frames
from ego_pipeline.decoding import configure_decoder
from ego_pipeline.media import index_video


def test_default_decoder_does_not_mutate_existing_codec_policy():
    stream = SimpleNamespace(codec_context=SimpleNamespace(thread_count=3), thread_type="SLICE")
    configure_decoder(stream)
    assert stream.codec_context.thread_count == 3
    assert stream.thread_type == "SLICE"
    configure_decoder(stream, 4)
    assert stream.codec_context.thread_count == 4
    assert stream.thread_type == "AUTO"


@pytest.mark.parametrize("value", [-1, 5, 16, True, 4.0, "4", None])
def test_invalid_thread_limit_is_rejected_before_opening_video(value):
    with pytest.raises(BackendError, match="decoder_threads"):
        list(iter_video_frames({}, decoder_threads=value))


def make_bframe_video(path, variable_rate):
    # 真实 H.264 B 帧和非均匀 PTS，覆盖帧间线程解码带来的延迟与重排。
    timestamps = np.cumsum([0] + ([1, 2, 1] * 15 if variable_rate else [1] * 45))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=60)
        stream.width = stream.height = 96
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 60)
        stream.options = {"bf": "2", "g": "12", "sc_threshold": "0", "b_strategy": "0"}
        yy, xx = np.indices((96, 96))
        for number, pts in enumerate(timestamps):
            rgb = np.stack(((xx * 3 + number * 7) % 256, (yy + number * 13) % 256,
                            (xx + yy + number * 17) % 256), axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = int(pts), Fraction(1, 60)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
    return index_video(path)["timestamps_s"]


@pytest.mark.parametrize("variable_rate", [False, True])
@pytest.mark.parametrize("start,end", [(0, 46), (7, 31), (39, 46)])
def test_threaded_decode_preserves_every_pixel_pts_seek_and_selection(tmp_path, variable_rate, start, end):
    video = tmp_path / "bframes.mp4"
    times = make_bframe_video(video, variable_rate)
    req = {"video_path": str(video), "timestamps_s": times[start:end],
           "frame_start": start, "frame_end": end}
    baseline = list(iter_video_frames(req))
    for threads in (1, 2, 4):
        candidate = list(iter_video_frames(req, decoder_threads=threads))
        assert [row[0] for row in candidate] == list(range(start, end))
        for expected, actual in zip(baseline, candidate):
            assert expected[0] == actual[0]
            np.testing.assert_array_equal(expected[1], actual[1])
    indices = {start, end - 1}
    selected = list(iter_video_frames(req, selected=indices, decoder_threads=4))
    assert [row[0] for row in selected] == sorted(indices)
    for index, image in selected:
        np.testing.assert_array_equal(image, baseline[index - start][1])
    bad_times = req["timestamps_s"].copy()
    bad_times[1] += 0.0001
    with pytest.raises(BackendError, match="PTS"):
        list(iter_video_frames({**req, "timestamps_s": bad_times}, decoder_threads=4))
    with pytest.raises(BackendError, match="解码帧数不足"):
        list(iter_video_frames({**req, "timestamps_s": times + [times[-1] + 1],
                                "frame_start": 0, "frame_end": len(times) + 1}, decoder_threads=4))
