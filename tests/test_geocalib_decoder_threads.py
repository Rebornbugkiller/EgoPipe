from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego_pipeline.backends import geocalib
from ego_pipeline.backends.common import BackendError, iter_video_frames
from ego_pipeline.media import index_video


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def float(self):
        return Tensor(self.values.astype(np.float32))

    def __truediv__(self, divisor):
        return Tensor(self.values / divisor)

    def to(self, device):
        assert device == "cpu"
        return self


def install_cpu_model(monkeypatch, calls):
    """捕获真正解码后的输入张量，不加载权重或调用GPU。"""
    torch = SimpleNamespace(from_numpy=Tensor, inference_mode=nullcontext)
    monkeypatch.setattr(geocalib, "dependency", lambda name: torch if name == "torch" else None)

    class Model:
        def calibrate(self, inputs, **kwargs):
            calls.append((inputs.values.copy(), kwargs))
            return {"camera": SimpleNamespace(f=np.array([[50, 51]]), c=np.array([[48, 48]]))}

    monkeypatch.setattr(geocalib.GeoCalibBackend, "_load", lambda self: Model())


def make_video(path, variable):
    times = np.cumsum([0] + ([1, 2, 1] * 15 if variable else [1] * 45))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=60)
        stream.width = stream.height = 96
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 60)
        stream.options = {"bf": "2", "g": "12", "sc_threshold": "0", "b_strategy": "0"}
        yy, xx = np.indices((96, 96))
        for number, timestamp in enumerate(times):
            rgb = np.stack(((xx * 7 + number * 11) % 256, (yy * 3 + number * 13) % 256,
                            (xx + yy + number * 19) % 256), axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = int(timestamp), Fraction(1, 60)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
    return index_video(path)["timestamps_s"]


@pytest.mark.parametrize("value", [-1, 5, 16, True, 4.0, "4", None])
def test_geocalib_rejects_invalid_threads_before_model_or_decode(value, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("非法线程配置不应解码或导入模型")

    monkeypatch.setattr(geocalib, "iter_video_frames", unexpected)
    monkeypatch.setattr(geocalib, "dependency", unexpected)
    with pytest.raises(BackendError, match="decoder_threads"):
        geocalib.GeoCalibBackend({"decoder_threads": value}).run({
            "timestamps_s": [0.0, 0.1], "frame_start": 0, "frame_end": 2,
            "output_dir": str(tmp_path),
        })


@pytest.mark.parametrize("configured", [0, 1, 2, 4])
def test_geocalib_threads_only_come_from_model_config(configured, tmp_path, monkeypatch):
    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"cpu-test-placeholder")
    calls, reads = [], []
    install_cpu_model(monkeypatch, calls)

    def read(request, selected, **kwargs):
        reads.append(kwargs)
        return ((index, np.full((96, 96, 3), index, dtype=np.uint8)) for index in sorted(selected))

    monkeypatch.setattr(geocalib, "iter_video_frames", read)
    config = {"weights": str(weights), "device": "cpu"}
    if configured:
        config["decoder_threads"] = configured
    request = {"timestamps_s": np.arange(16) / 60, "frame_start": 0, "frame_end": 16,
               "decoder_threads": 99, "output_dir": str(tmp_path)}
    geocalib.GeoCalibBackend(config).run(request)
    assert reads == ([{"decoder_threads": configured}] if configured else [{}])
    assert calls[0][0].shape == (8, 3, 96, 96)
    assert calls[0][1] == {"camera_model": "pinhole", "shared_intrinsics": True}


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("start,end", [(0, 46), (7, 31), (38, 46), (41, 46)])
def test_geocalib_real_decode_preserves_samples_pixels_pts_and_model_order(
    tmp_path, monkeypatch, variable, start, end
):
    video = tmp_path / "bframes.mp4"
    timestamps = make_video(video, variable)
    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"cpu-test-placeholder")
    calls, reads = [], []
    install_cpu_model(monkeypatch, calls)
    request = {"video_path": str(video), "timestamps_s": timestamps[start:end],
               "frame_start": start, "frame_end": end, "decoder_threads": 99}

    def capture(req, *, selected, **kwargs):
        rows = list(iter_video_frames(req, selected=selected, **kwargs))
        reads.append([(index, timestamps[index], image.copy()) for index, image in rows])
        yield from rows

    monkeypatch.setattr(geocalib, "iter_video_frames", capture)
    for threads in (0, 4):
        config = {"weights": str(weights), "device": "cpu", "decoder_threads": threads}
        backend = geocalib.GeoCalibBackend(config)
        backend.run({**request, "output_dir": str(tmp_path / str(threads))})

    indices = np.linspace(start, end - 1, min(end - start, 8), dtype=int).tolist()
    assert [row[0] for row in reads[0]] == indices
    assert [row[0] for row in reads[1]] == indices
    for old, new in zip(reads[0], reads[1]):
        assert old[:2] == new[:2]
        np.testing.assert_array_equal(old[2], new[2])
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    assert calls[0][1] == calls[1][1] == {"camera_model": "pinhole", "shared_intrinsics": True}
    assert len(calls) == 2


def test_geocalib_still_rejects_wrong_pts_between_unselected_frames(tmp_path, monkeypatch):
    video = tmp_path / "bframes.mp4"
    timestamps = make_video(video, True)
    timestamps[1] += 0.0001  # 默认8个采样帧不包含1；仍必须检查它。
    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"cpu-test-placeholder")
    calls = []
    install_cpu_model(monkeypatch, calls)
    with pytest.raises(BackendError, match="PTS"):
        geocalib.GeoCalibBackend({"weights": str(weights), "device": "cpu", "decoder_threads": 4}).run({
            "video_path": str(video), "timestamps_s": timestamps, "frame_start": 0,
            "frame_end": len(timestamps), "output_dir": str(tmp_path / "output"),
        })
    assert calls == []


def test_geocalib_seed_is_applied_only_when_configured(tmp_path, monkeypatch):
    """给 seed 时推理前设种子；不给就完全不动全局随机状态。"""
    video = tmp_path / "seeded.mp4"
    timestamps = make_video(video, False)
    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"cpu-test-placeholder")
    calls = []
    installed = {}
    install_cpu_model(monkeypatch, calls)

    torch = geocalib.dependency("torch")

    def record(name):
        def call(value):
            installed[name] = value
        return call

    torch.manual_seed = record("manual_seed")
    torch.cuda = SimpleNamespace(manual_seed_all=record("manual_seed_all"))

    def request():
        return {"video_path": str(video), "timestamps_s": timestamps, "frame_start": 0,
                "frame_end": len(timestamps), "output_dir": str(tmp_path / "output")}

    geocalib.GeoCalibBackend({"weights": str(weights), "device": "cpu"}).run(request())
    assert installed == {}, "未配置 seed 时不应触碰全局随机状态"

    geocalib.GeoCalibBackend({"weights": str(weights), "device": "cpu", "seed": 12345}).run(request())
    assert installed == {"manual_seed": 12345, "manual_seed_all": 12345}
