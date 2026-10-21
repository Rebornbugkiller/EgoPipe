import numpy as np
import pytest

from ego_pipeline.backends import geocalib, sampled_frames
from ego_pipeline.backends.common import BackendError, iter_video_frames
from ego_pipeline.backends.sampled_frames import iter_sampled_video_frames


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("start,end", [(0, 46), (7, 31), (41, 46)])
def test_sampled_seek_matches_same_decoder_pixels_order_and_pts(tmp_path, variable, start, end):
    from test_geocalib_decoder_threads import make_video

    video = tmp_path / "bframes.mp4"
    timestamps = make_video(video, variable)
    request = {"video_path": str(video), "timestamps_s": timestamps[start:end],
               "frame_start": start, "frame_end": end}
    indices = set(np.linspace(start, end - 1, min(end - start, 8), dtype=int).tolist())
    for threads in (0, 4):
        reference = list(iter_video_frames(request, selected=indices, decoder_threads=threads))
        for flush in (False, True):
            candidate = list(iter_sampled_video_frames(
                request, indices, decoder_threads=threads, decoder_flush_on_close=flush,
            ))
            assert [index for index, _ in candidate] == sorted(indices)
            for (_, expected), (_, actual) in zip(reference, candidate):
                assert expected.dtype == actual.dtype and expected.shape == actual.shape
                assert expected.tobytes() == actual.tobytes()
    bad_request = dict(request, timestamps_s=list(request["timestamps_s"]))
    bad_request["timestamps_s"][0] += 0.0001
    with pytest.raises(BackendError, match="PTS"):
        list(iter_sampled_video_frames(bad_request, indices))


def test_geocalib_optional_seek_preserves_actual_model_inputs(tmp_path, monkeypatch):
    from test_geocalib_decoder_threads import install_cpu_model, make_video

    video = tmp_path / "bframes.mp4"
    timestamps = make_video(video, True)
    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"CPU test only")
    calls = []
    install_cpu_model(monkeypatch, calls)
    request = {"video_path": str(video), "timestamps_s": timestamps,
               "frame_start": 0, "frame_end": len(timestamps)}
    for enabled in (False, True):
        backend = geocalib.GeoCalibBackend({"weights": str(weights), "device": "cpu",
                                          "decoder_threads": 4, "sampled_seek": enabled})
        backend.run({**request, "output_dir": str(tmp_path / str(enabled))})
    assert calls[0][0].tobytes() == calls[1][0].tobytes()
    assert calls[0][1] == calls[1][1]


def test_geocalib_rejects_non_boolean_seek_before_model(tmp_path):
    with pytest.raises(BackendError, match="sampled_seek"):
        geocalib.GeoCalibBackend({"sampled_seek": "true"}).run({
            "timestamps_s": [0.0, 0.1], "frame_start": 0, "frame_end": 2,
            "output_dir": str(tmp_path),
        })


@pytest.mark.parametrize("value", [0, 1, "true", None, [], {}, np.bool_(True)])
def test_sampled_decoder_rejects_non_boolean_flush_before_open(monkeypatch, value):
    def unexpected(*args, **kwargs):
        pytest.fail("非法清理配置不应打开视频")

    monkeypatch.setattr(sampled_frames, "iter_video_frames", unexpected)
    with pytest.raises(BackendError, match="decoder_flush_on_close"):
        list(iter_sampled_video_frames({}, {0}, decoder_flush_on_close=value))


@pytest.mark.parametrize("configured", [None, False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_sampled_decoder_preserves_legacy_default_forwards_flush_and_closes_iterator(monkeypatch, configured, cancel):
    calls, closed = [], []

    class Frames:
        def __init__(self, index):
            self.index, self.done = index, False

        def __iter__(self):
            return self

        def __next__(self):
            if self.done:
                raise StopIteration
            self.done = True
            return self.index, np.full((2, 2, 3), self.index, np.uint8)

        def close(self):
            closed.append(self.index)

    def read(request, *, decoder_threads=0, decoder_flush_on_close=False):
        index = request["frame_start"]
        calls.append((index, decoder_threads, decoder_flush_on_close))
        return Frames(index)

    monkeypatch.setattr(sampled_frames, "iter_video_frames", read)
    request = {"timestamps_s": [0, .1, .2, .3], "frame_start": 0, "frame_end": 4}
    kwargs = {} if configured is None else {"decoder_flush_on_close": configured}
    frames = iter_sampled_video_frames(request, {0, 3}, decoder_threads=4, **kwargs)
    if cancel:
        assert next(frames)[0] == 0
        frames.close()
        assert closed == [0]
    else:
        assert [index for index, _ in frames] == [0, 3]
        assert closed == [0, 3]
    expected = configured is True
    assert calls == [(index, 4, expected) for index in closed]
