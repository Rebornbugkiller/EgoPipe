from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego_pipeline.media import index_video, validate_motion_precheck


def mocked_video(monkeypatch, pixels, ticks=None, last_duration=1):
    from ego_pipeline import media

    converted = []
    ticks = list(range(len(pixels))) if ticks is None else ticks
    stream = SimpleNamespace(time_base=Fraction(1, 10), average_rate=10, frames=len(pixels),
                             codec_context=SimpleNamespace(width=1920, height=1080))
    frames = []
    for number, (image, tick) in enumerate(zip(pixels, ticks)):
        def reformat(*, width, height, format, image=image, number=number):
            assert (width, height, format) == (160, 90, "gray")
            converted.append(number)
            return SimpleNamespace(to_ndarray=lambda: image)

        frames.append(SimpleNamespace(pts=tick, time_base=Fraction(1, 10), duration=last_duration,
                                      width=1920, height=1080, reformat=reformat))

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


def texture():
    return np.tile(np.arange(160, dtype=np.uint8), (90, 1))


def expanded_states(report):
    return [r["state"] for r in report["intervals"] for _ in range(r["frame_start"], r["frame_end"])]


def test_default_and_disabled_index_keep_old_shape_without_pixel_conversion(monkeypatch):
    converted = mocked_video(monkeypatch, [texture()] * 3)
    original = index_video("unused.mp4")
    assert "motion_precheck" not in original
    assert index_video("unused.mp4", motion_precheck={"enabled": False}) == original
    assert converted == []


def test_real_pyav_resize_preserves_index_with_nonzero_vfr_pts(tmp_path):
    path = tmp_path / "motion.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height = 192, 108
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 10)
        for number in range(30):
            image = np.tile(np.arange(192, dtype=np.uint8), (108, 1))
            image[20:40, number:number + 20] = 255
            frame = av.VideoFrame.from_ndarray(np.repeat(image[:, :, None], 3, axis=2), format="rgb24")
            frame.pts, frame.time_base = 30 + number * 2 - number % 2, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    baseline = index_video(path)
    candidate = index_video(path, motion_precheck={"enabled": True})
    report = candidate.pop("motion_precheck")
    assert candidate == baseline
    assert baseline["start_s"] == 3.0
    assert sum(report["counts"].values()) == 30
    assert report["counts"]["keep"] > 0


def test_every_frame_is_checked_and_nonzero_vfr_source_pts_are_untouched(monkeypatch):
    ticks = [30]
    for i in range(240):
        ticks.append(ticks[-1] + (1 if i % 2 else 2))
    converted = mocked_video(monkeypatch, [texture()] * len(ticks), ticks)
    baseline = index_video("unused.mp4")
    result = index_video("unused.mp4", motion_precheck={"enabled": True})
    report = result.pop("motion_precheck")
    assert result == baseline
    assert converted == list(range(len(ticks)))
    assert report["counts"]["static_candidate"] == len(ticks)
    assert report["policy"] == "report_only_no_frame_removal"
    assert report["intervals"][0]["start_s"] == 3.0


def test_single_frame_local_action_interrupts_candidate_and_keeps_tail(monkeypatch):
    static = texture()
    action = static.copy()
    action[40, 50] += 80
    frames = [static] * 650
    frames[300] = action
    mocked_video(monkeypatch, frames, list(range(30, 680)))
    result = index_video("unused.mp4", motion_precheck={"enabled": True})
    report = result["motion_precheck"]
    states = expanded_states(report)
    assert states[299:302] == ["keep"] * 3
    assert states[0] == states[-1] == "static_candidate"
    assert sum(report["counts"].values()) == result["frame_count"] == 650
    assert all(r["end_s"] - r["start_s"] >= 20 for r in report["intervals"] if r["state"] == "static_candidate")
    assert report["intervals"][-1]["frame_end"] == 650


def test_sub_twenty_second_still_video_is_uncertain(monkeypatch):
    mocked_video(monkeypatch, [texture()] * 199)
    report = index_video("unused.mp4", motion_precheck={"enabled": True})["motion_precheck"]
    assert report["counts"] == {"static_candidate": 0, "uncertain": 199, "keep": 0}


def test_twenty_second_still_video_is_candidate(monkeypatch):
    mocked_video(monkeypatch, [texture()] * 200)
    report = index_video("unused.mp4", motion_precheck={"enabled": True})["motion_precheck"]
    assert report["counts"]["static_candidate"] == 200


def test_dark_or_low_texture_frames_and_pts_gaps_are_uncertain(monkeypatch):
    mocked_video(monkeypatch, [np.zeros((90, 160), dtype=np.uint8)] * 210)
    report = index_video("unused.mp4", motion_precheck={"enabled": True})["motion_precheck"]
    assert report["counts"]["uncertain"] == 210
    mocked_video(monkeypatch, [texture()] * 210, list(range(100)) + list(range(150, 260)))
    report = index_video("unused.mp4", motion_precheck={"enabled": True})["motion_precheck"]
    assert expanded_states(report)[99:101] == ["uncertain", "uncertain"]


@pytest.mark.parametrize("config", [[], {"enabled": 1}, {"unknown": 1}, {"max_side": 1024},
                                    {"min_static_s": 19}, {"max_gap_s": float("nan")},
                                    {"static_max_absdiff": 20}, {"motion_mean_absdiff": True}])
def test_invalid_config_is_rejected(config):
    with pytest.raises(ValueError):
        validate_motion_precheck(config)
