from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.backends import droid
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.prepared_frames import PreparedFrameCache, cache_settings


def test_cache_spills_and_replays_exact_order_pixels_intrinsics_without_aliases(tmp_path):
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    intrinsics = np.array([200, 201, 2, 1], dtype=np.float32)
    size = pixels.nbytes + intrinsics.nbytes
    with PreparedFrameCache([10.0, 10.03, 10.08], directory=tmp_path,
                            memory_bytes=size, max_bytes=size * 3) as cache:
        for index, timestamp in enumerate(cache.timestamps):
            cache.append(index, timestamp, pixels + index, intrinsics)
        pixels[:] = 0
        intrinsics[:] = 0
        cache.seal()
        rows = list(cache.replay())
        assert [row[0] for row in rows] == [0, 1, 2]
        for index, image, matrix in rows:
            assert image.tobytes() == (np.arange(36, dtype=np.uint8).reshape(3, 4, 3) + index).tobytes()
            assert matrix.tobytes() == np.array([200, 201, 2, 1], dtype=np.float32).tobytes()
            image[:] = 0
            matrix[:] = 0
        assert list(cache.replay())[0][1][0, 0, 1] == 1
        assert cache.metrics["prepared_cache_memory_peak_bytes"] == size
        assert cache.metrics["prepared_cache_spilled_frames"] == 2
        assert cache.metrics["prepared_cache_spill_bytes"] == size * 2
    assert cache.metrics["prepared_cache_cleaned"] is True
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["partial", "order", "pts", "budget", "corrupt"])
def test_cache_rejects_bad_or_incomplete_data_and_cleans(tmp_path, failure):
    with pytest.raises(BackendError):
        with PreparedFrameCache([0.0, 0.1], directory=tmp_path,
                                memory_bytes=0, max_bytes=32 if failure == "budget" else 4096) as cache:
            image = np.zeros((3, 4, 3), np.uint8)
            matrix = np.ones(4, np.float32)
            cache.append(1 if failure == "order" else 0, 0.01 if failure == "pts" else 0.0,
                         image, matrix)
            if failure != "partial":
                cache.append(1, 0.1, image, matrix)
            cache.seal()
            if failure == "corrupt":
                with (cache.directory / "frames.bin").open("r+b") as stream:
                    stream.write(b"bad")
            list(cache.replay())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("config", [
    {"prepared_frame_cache": "true"},
    {"prepared_frame_cache": True, "prepared_frame_cache_memory_bytes": -1},
    {"prepared_frame_cache": True, "prepared_frame_cache_max_bytes": True},
])
def test_cache_configuration_is_explicit_and_bounded(config):
    # 默认开启；只有显式 false 才关掉，非法类型仍然拒绝。
    settings = cache_settings({})
    assert settings is not None and settings["max_bytes"] > 0
    assert cache_settings({"prepared_frame_cache": False}) is None
    with pytest.raises(BackendError):
        cache_settings(config)


def test_cache_budget_sizes_to_request_and_skips_oversized_videos(tmp_path):
    # 未显式给上限时按本次实际占用定容，短片段不会被默认上限挡住。
    settings = cache_settings({}, frames=100, frame_bytes=1000)
    assert settings["max_bytes"] >= 100 * 1000
    # 超出默认上限的整条长视频直接放弃缓存，让两遍解码继续跑而不是失败。
    assert cache_settings({}, frames=10**9, frame_bytes=1000) is None
    # 显式目录仍然要校验存在性。
    explicit = cache_settings({"prepared_frame_cache_dir": str(tmp_path)})
    assert explicit["directory"] == str(tmp_path)
    with pytest.raises(BackendError):
        cache_settings({"prepared_frame_cache_dir": str(tmp_path / "missing")})


@pytest.mark.parametrize("failure", [None, "track", "terminate", "initialization", "budget"])
def test_droid_cache_uses_one_decode_and_cleans_on_model_errors(tmp_path, monkeypatch, failure):
    from test_backends import fake_torch, request

    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"CPU test only")
    directory = tmp_path / "cache"
    directory.mkdir()
    invocations, observed = [], []

    class Model:
        def __init__(self, args):
            if failure == "initialization":
                raise RuntimeError("initialization failed")
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.load_weights(args.weights)
            self.first = []

        def load_weights(self, filename):
            self.net = object()

        def track(self, index, image, intrinsics):
            if failure == "track":
                raise RuntimeError("track failed")
            self.first.append((index, image.array.copy(), intrinsics.array.copy()))
            # 模拟模型原地修改输入，第二遍也必须重放修改前的像素。
            image.array[:] = 255
            intrinsics.array[:] = 0
            self.video.counter.value += 1

        def terminate(self, frames):
            rows = list(frames)
            if failure == "terminate":
                raise RuntimeError("terminate failed")
            for before, after in zip(self.first, rows):
                assert before[0] == after[0]
                assert before[1].tobytes() == after[1].array.tobytes()
                assert before[2].tobytes() == after[2].array.tobytes()
            observed.append(len(rows))
            return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(3)])

    def read(req):
        invocations.append(1)
        yield from ((i, np.full((100, 100, 3), i, np.uint8)) for i in range(3))

    modules = {"droid": SimpleNamespace(Droid=Model), "torch": fake_torch(),
               "cv2": SimpleNamespace(resize=lambda image, size: image)}
    monkeypatch.setattr(droid, "dependency", lambda name: modules[name])
    monkeypatch.setattr(droid, "iter_video_frames", read)
    backend = droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 32,
                                  "prepared_frame_cache": True, "prepared_frame_cache_dir": str(directory),
                                  "prepared_frame_cache_memory_bytes": 0,
                                  "prepared_frame_cache_max_bytes": 1 if failure == "budget" else 1 << 20})
    if failure is None:
        backend.run(request(tmp_path))
        assert invocations == [1] and observed == [3]
        assert backend.last_metrics["track_decoded_frames"] == 3
        assert backend.last_metrics["terminate_decoded_frames"] == 0
        assert backend.last_metrics["prepared_cache_replayed_frames"] == 3
    else:
        with pytest.raises((RuntimeError, BackendError)):
            backend.run(request(tmp_path))
    assert backend.last_metrics["prepared_cache_cleaned"] is True
    assert not list(directory.iterdir())


def test_droid_real_bframes_vfr_cache_equals_two_decode_inputs_and_camera_arrays(tmp_path, monkeypatch):
    from test_backends import fake_torch
    from test_pipeline_decoder_limits import make_bframe_video

    from ego_pipeline.backends.common import iter_video_frames

    video = tmp_path / "video.mp4"
    times = make_bframe_video(video, True)
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"CPU test only")
    passes, artifacts, decode_calls = [], [], []

    class Model:
        def __init__(self, args):
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.load_weights(args.weights)
            self.first = []

        def load_weights(self, filename):
            self.net = object()

        def track(self, index, image, intrinsics):
            self.first.append((index, image.array.copy(), intrinsics.array.copy()))
            self.video.counter.value += 1

        def terminate(self, frames):
            passes.extend([self.first, [(i, image.array.copy(), matrix.array.copy())
                                       for i, image, matrix in frames]])
            return np.tile([0, 0, 0, 0, 0, 0, 1], (len(times), 1))

    def read(req, **options):
        decode_calls.append(options)
        return iter_video_frames(req, **options)

    modules = {"droid": SimpleNamespace(Droid=Model), "torch": fake_torch(),
               "cv2": SimpleNamespace(resize=lambda image, size: image)}
    monkeypatch.setattr(droid, "dependency", lambda name: modules[name])
    monkeypatch.setattr(droid, "iter_video_frames", read)
    camera = {"width": 96, "height": 96, "fx": 500, "fy": 501, "cx": 48, "cy": 47,
              "distortion_model": "pinhole", "distortion": []}
    request = {"video_path": str(video), "timestamps_s": times, "frame_start": 0,
               "frame_end": len(times), "calibration": {"camera": camera}}
    for enabled in (False, True):
        backend = droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 128,
                                      "target_pixels": 96 * 96, "decoder_threads": 4,
                                      "prepared_frame_cache": enabled,
                                      "prepared_frame_cache_dir": str(tmp_path),
                                      "prepared_frame_cache_memory_bytes": 96 * 96 * 3 + 16})
        artifacts.append(backend.run({**request, "output_dir": str(tmp_path / str(enabled))}))
    assert len(decode_calls) == 3
    assert len(passes) == 4
    for frames in passes[1:]:
        assert len(frames) == len(times)
        for expected, actual in zip(passes[0], frames):
            assert expected[0] == actual[0]
            assert expected[1].tobytes() == actual[1].tobytes()
            assert expected[2].tobytes() == actual[2].tobytes()
    with np.load(artifacts[0]["camera"], allow_pickle=False) as expected:
        with np.load(artifacts[1]["camera"], allow_pickle=False) as actual:
            assert expected.files == actual.files
            for field in expected.files:
                assert expected[field].tobytes() == actual[field].tobytes()
    assert not list(tmp_path.glob("droid-prepared-*"))
