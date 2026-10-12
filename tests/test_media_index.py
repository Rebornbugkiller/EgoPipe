from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.media import (
    VideoError,
    index_video,
    iter_frames,
    read_frames,
    read_index,
    write_index,
)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("真实视频测试需要 FFmpeg")
    path = tmp_path_factory.mktemp("media") / "vfr.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10:duration=2",
            "-vf",
            "select='not(eq(n,3)+eq(n,7))',setpts=PTS+3/TB",
            "-vsync",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_real_vfr_pts_and_exact_seek(video, tmp_path):
    index = index_video(video)
    assert index["frame_count"] == 18
    assert index["timestamps_s"][0] == pytest.approx(3.0)
    assert len(set(np.round(np.diff(index["timestamps_s"]), 8))) == 2
    assert index["end_s"] == pytest.approx(5.0)
    assert index["duration_s"] == pytest.approx(2.0)
    decoded_all = list(iter_frames(video))
    decoded_seek = read_frames(video, 4, 13, timestamps_s=index["timestamps_s"])
    assert [frame[0] for frame in decoded_seek] == list(range(4, 13))
    for actual, reference in zip(decoded_seek, decoded_all[4:13]):
        assert actual[:2] == reference[:2]
        np.testing.assert_array_equal(actual[2], reference[2])
    path = write_index(index, tmp_path / "index.json")
    assert read_index(path) == index


def test_selected_rgb_matches_full_decode_with_vfr_nonzero_pts_and_b_frames(video):
    import av

    with av.open(str(video)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
    index = index_video(video)
    selected = {4, 8, 12}
    reference = [row for row in iter_frames(video) if row[0] in selected]
    actual = list(
        iter_frames(video, 4, 13, timestamps_s=index["timestamps_s"], selected_indices=selected)
    )
    assert len(actual) == len(reference) == len(selected)
    for picked, original in zip(actual, reference):
        assert picked[:2] == original[:2]
        np.testing.assert_array_equal(picked[2], original[2])


@pytest.mark.parametrize("selected", [{-1}, {3}, {1.5}, {True}, {"1"}, [1, True], [1, 1.0]])
def test_selected_indices_reject_invalid_type_or_requested_range(video, selected):
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, 0, 3, selected_indices=selected))


def test_selected_indices_reject_before_start_and_after_eof(video):
    index = index_video(video)
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, 4, 13, timestamps_s=index["timestamps_s"], selected_indices={3}))
    with pytest.raises(ValueError, match="selected_indices"):
        list(iter_frames(video, timestamps_s=index["timestamps_s"], selected_indices={18}))
    with pytest.raises(VideoError, match="选取帧超出实际视频范围"):
        list(iter_frames(video, selected_indices={18}))


def mock_video_frames(monkeypatch, points):
    from ego_pipeline import media

    converted = []
    stream = SimpleNamespace(time_base=Fraction(1, 10))

    def pixels(number):
        def convert(format):
            assert format == "rgb24"
            converted.append(number)
            return np.full((2, 2, 3), number, dtype=np.uint8)

        return convert

    frames = [
        SimpleNamespace(pts=pts, time_base=Fraction(1, 10), to_ndarray=pixels(number))
        for number, pts in enumerate(points)
    ]

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, stream):
            return iter(frames)

    monkeypatch.setattr(media.av, "open", lambda *args, **kwargs: Container())
    return converted


@pytest.mark.parametrize("selected", [None, {0, 2}, set()])
def test_only_selected_frames_convert_to_rgb(monkeypatch, selected):
    converted = mock_video_frames(monkeypatch, [0, 1, 2, 3])
    rows = list(iter_frames("unused.mp4", 0, 4, selected_indices=selected))
    expected = list(range(4)) if selected is None else sorted(selected)
    assert converted == expected
    assert [row[0] for row in rows] == expected


@pytest.mark.parametrize(
    "points,error",
    [
        ([0, None, 2], "没有 PTS"),
        ([0, 0, 2], "严格递增"),
        ([0, 3, 2], "PTS 与索引不一致"),
        ([0, 2], "解码漏帧"),
        ([0, 1], "提前结束"),
    ],
)
def test_unselected_frames_still_validate_pts_and_continuity(monkeypatch, points, error):
    converted = mock_video_frames(monkeypatch, points)
    with pytest.raises(VideoError, match=error):
        list(
            iter_frames(
                "unused.mp4", 0, 3, timestamps_s=[0.0, 0.1, 0.2], selected_indices={0}
            )
        )
    assert converted == [0]

def test_invalid_video_and_frame_range(tmp_path, video):
    broken = tmp_path / "bad.mp4"
    broken.write_bytes(b"this is not a video")
    with pytest.raises(VideoError, match="无法解析视频"):
        index_video(broken)
    with pytest.raises(VideoError, match="提前结束"):
        read_frames(video, 16, 30)
    index = index_video(video)
    with pytest.raises(VideoError, match="超出视频索引"):
        read_frames(video, 0, 999, timestamps_s=index["timestamps_s"])


@pytest.mark.parametrize("points,error", [([0, 0], "严格递增"), ([0, None], "没有 PTS")])
def test_index_rejects_untrustworthy_pts(monkeypatch, points, error):
    from ego_pipeline import media

    stream = SimpleNamespace(
        time_base=Fraction(1, 10), average_rate=10, codec_context=SimpleNamespace(width=4, height=4)
    )
    frames = [
        SimpleNamespace(pts=pts, time_base=Fraction(1, 10), duration=1, width=4, height=4) for pts in points
    ]

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, stream):
            return iter(frames)

    monkeypatch.setattr(media.av, "open", lambda *args, **kwargs: Container())
    with pytest.raises(VideoError, match=error):
        index_video("unused.mp4")
