from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.backends import wilor
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.prefetch import BoundedPrefetch


def fake_backend(monkeypatch, config, *, crop_hook=None, model_hook=None):
    main_thread = threading.get_ident()
    calls = {"models": [], "detector": [], "decode_threads": [], "loads": 0}

    class Dataset:
        def __init__(self, cfg, frame, boxes, sides, **kwargs):
            assert kwargs["fp16"] is False
            self.frame, self.sides = int(frame[0, 0, 0]), sides

        def __getitem__(self, item):
            side = int(self.sides[item])
            if crop_hook:
                crop_hook(self.frame, side)
            return {"box_center": np.array([50, 50]), "box_size": np.array(100),
                    "identity": np.array(self.frame * 2 + side)}

    def model(batch):
        assert threading.get_ident() == main_thread
        ids = list(batch["identity"])
        calls["models"].append(ids)
        if model_hook:
            model_hook(ids)
        n = len(ids)
        # 不同帧/左右手的预测各异，可查错位和跨请求污染。
        points = np.broadcast_to(np.arange(63).reshape(21, 3) / 1000, (n, 21, 3)).copy()
        points[:, :, 0] += np.array(ids)[:, None] / 10000
        projected = points[:, :, :2] / (points[:, :, 2:3] + 1) * 5
        return {"pred_keypoints_3d": points, "pred_keypoints_2d": projected,
                "pred_cam": np.ones((n, 3)), "pred_mano_params": {
                    "global_orient": np.tile(np.eye(3), (n, 1, 1, 1)),
                    "hand_pose": np.tile(np.eye(3), (n, 15, 1, 1)), "betas": np.zeros((n, 10))}}

    def detector(frames, **kwargs):
        assert threading.get_ident() == main_thread
        frames = frames if isinstance(frames, list) else [frames]
        calls["detector"].append((len(frames), kwargs))
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=np.array([[0, 0, 100, 100], [0, 0, 100, 100]]), conf=np.array([0.9, 0.95]),
            cls=np.array([0.0, 1.0]))) for _ in frames]

    backend = wilor.WiLoRBackend(config)

    def load():
        if backend.model is None:
            backend.model, backend.detector = model, detector
            backend.model_load_count += 1
            calls["loads"] += 1

    monkeypatch.setattr(backend, "_load", load)
    modules = {
        "torch": SimpleNamespace(inference_mode=nullcontext, utils=SimpleNamespace(data=SimpleNamespace(
            default_collate=lambda rows: {key: np.stack([r[key] for r in rows]) for key in rows[0]}))),
        "wilor.datasets.vitdet_dataset": SimpleNamespace(ViTDetDataset=Dataset),
        "wilor.utils": SimpleNamespace(recursive_to=lambda value, device: value),
    }
    monkeypatch.setattr(wilor, "dependency", modules.__getitem__)

    def decode(req):
        calls["decode_threads"].append(threading.get_ident())
        for i in range(req["frame_start"], req["frame_end"]):
            yield i, np.full((100, 100, 3), i, dtype=np.uint8)

    monkeypatch.setattr(wilor, "iter_video_frames", decode)
    return backend, calls


def request(root, n=9, start=0):
    return {"timestamps_s": (np.arange(start, start + n) / 59.94).tolist(),
            "frame_start": start, "frame_end": start + n, "output_dir": str(root),
            "calibration": {"camera": {"width": 100, "height": 100, "fx": 500,
                                       "fy": 500, "cx": 50, "cy": 50}}}


def arrays(result):
    with np.load(result["hands"], allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def assert_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_prefetch_early_stop_is_bounded_and_closes_source():
    closed, at_capacity = threading.Event(), threading.Event()
    generated = []

    def source():
        try:
            for i in range(10000):
                generated.append(i)
                if len(generated) == 3:
                    at_capacity.set()
                yield i
        finally:
            closed.set()

    with BoundedPrefetch(source, 2) as prefetch:
        assert at_capacity.wait(1)
        assert len(generated) == 3  # 两个排队，至多一个正在准备。
    assert closed.is_set()
    assert not prefetch.thread.is_alive()
    assert prefetch.queue.empty()


def test_prefetch_source_exception_propagates_and_stops_thread():
    def source():
        yield 1
        raise ValueError("broken decoder")

    prefetch = BoundedPrefetch(source, 1)
    with pytest.raises(ValueError, match="broken decoder"), prefetch:
        assert next(prefetch) == 1
        next(prefetch)
    assert not prefetch.thread.is_alive()


def test_double_buffer_preserves_raw_arrays_pts_and_aba_state(tmp_path, monkeypatch):
    config = {"batch_size": 3, "crop_workers": 4}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / "serial")))
    expected_batches = calls["models"].copy()
    calls["models"].clear()
    config.update(prefetch_frames=2, double_buffer=True)
    first_a = arrays(backend.run(request(tmp_path / "a")))
    assert calls["models"] == expected_batches
    arrays(backend.run(request(tmp_path / "b", n=4, start=20)))
    second_a = arrays(backend.run(request(tmp_path / "a-again")))
    assert_equal(baseline, first_a)
    assert_equal(first_a, second_a)
    assert calls["loads"] == 1
    assert backend.last_metrics["models_loaded_this_request"] == 0
    assert backend.last_metrics["peak_pending_crops"] <= 6
    assert backend.last_metrics["peak_prefetch_frames"] <= 2
    assert calls["decode_threads"][0] == threading.get_ident()
    assert all(x != threading.get_ident() for x in calls["decode_threads"][1:])
    metrics = json.loads((tmp_path / "a-again" / "wilor-metrics.json").read_text())
    assert metrics["reconstruction_batches"] == 6
    assert metrics["model_load_count"] == 1


def test_next_batch_crops_run_during_current_gpu_reconstruction(tmp_path, monkeypatch):
    gpu_started, next_ready = threading.Event(), threading.Event()

    def crop(frame, side):
        if frame == 1:
            assert gpu_started.wait(2), "下一批的裁切必须能等到前一批 GPU 启动，而不死锁"
            next_ready.set()

    def model(ids):
        if ids == [0, 1]:
            gpu_started.set()
            assert next_ready.wait(2), "GPU 工作期间没有下一批 CPU 裁切"

    backend, _ = fake_backend(monkeypatch, {"batch_size": 2, "crop_workers": 4,
                                          "double_buffer": True, "prefetch_frames": 2},
                              crop_hook=crop, model_hook=model)
    backend.run(request(tmp_path, n=2))
    assert next_ready.is_set()


def test_failed_crop_cancels_decoder_and_crops(tmp_path, monkeypatch):
    def broken(*_):
        raise ValueError("crop failure")

    backend, _ = fake_backend(monkeypatch, {"batch_size": 2, "crop_workers": 4,
                                          "double_buffer": True, "prefetch_frames": 1}, crop_hook=broken)
    with pytest.raises(ValueError, match="crop failure"):
        backend.run(request(tmp_path, n=100))
    assert not any(t.name == "wilor-decode-prefetch" for t in threading.enumerate())
    assert not Path(tmp_path / "hands.npz").exists()


@pytest.mark.parametrize("size", [1, 4, 8])
def test_detection_candidates_use_fixed_preprocess_and_preserve_mapping(tmp_path, monkeypatch, size):
    config = {"batch_size": 3, "crop_workers": 4, "double_buffer": True, "prefetch_frames": 2,
              "detector_fixed_size": 640}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / "baseline")))
    calls["detector"].clear()
    config["detector_batch_size"] = size
    candidate = arrays(backend.run(request(tmp_path / "candidate")))
    assert_equal(baseline, candidate)
    assert all(n <= size and cfg["rect"] is False and cfg["imgsz"] == 640
               for n, cfg in calls["detector"])


@pytest.mark.parametrize("config", [
    {"detector_batch_size": 4}, {"detector_batch_size": 2}, {"detector_fixed_size": 630},
    {"prefetch_frames": -1}, {"prefetch_frames": True}, {"double_buffer": True},
])
def test_invalid_preparation_config_is_rejected(tmp_path, monkeypatch, config):
    backend, _ = fake_backend(monkeypatch, config)
    with pytest.raises(BackendError):
        backend.run(request(tmp_path))


def test_decoder_threads_are_configured_without_changing_batches_or_request_override(tmp_path, monkeypatch):
    config = {"batch_size": 3, "crop_workers": 4, "double_buffer": True, "prefetch_frames": 2}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / "baseline")))
    expected_batches = calls["models"].copy()
    calls["models"].clear()
    original_decode = wilor.iter_video_frames
    observed_threads = []

    def decode(req, *, decoder_threads=0):
        observed_threads.append(decoder_threads)
        return original_decode(req)

    monkeypatch.setattr(wilor, "iter_video_frames", decode)
    config["decoder_threads"] = 4
    candidate = arrays(backend.run({**request(tmp_path / "candidate"), "decoder_threads": 16}))
    assert_equal(baseline, candidate)
    assert calls["models"] == expected_batches
    assert observed_threads == [4]
    assert backend.last_metrics["decoder_threads"] == 4
    assert backend.last_metrics["decoder_thread_type"] == "AUTO"
    assert backend.last_metrics["model_load_count"] == 1


def test_invalid_decoder_threads_fail_before_loading_model(tmp_path, monkeypatch):
    backend, calls = fake_backend(monkeypatch, {"decoder_threads": 16})
    with pytest.raises(BackendError, match="decoder_threads"):
        backend.run(request(tmp_path))
    assert calls["loads"] == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_decoder_flush_uses_only_config_and_preserves_arrays(tmp_path, monkeypatch, enabled):
    config = {"batch_size": 3, "crop_workers": 4, "double_buffer": True, "prefetch_frames": 2}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / "baseline")))
    expected_batches = calls["models"].copy()
    calls["models"].clear()
    original_decode, options = wilor.iter_video_frames, []

    def decode(req, **kwargs):
        options.append(kwargs)
        return original_decode(req)

    monkeypatch.setattr(wilor, "iter_video_frames", decode)
    config["decoder_flush_on_close"] = enabled
    candidate = arrays(backend.run({**request(tmp_path / "candidate"), "decoder_flush_on_close": not enabled}))
    assert_equal(baseline, candidate)
    assert calls["models"] == expected_batches
    assert options == ([{"decoder_flush_on_close": True}] if enabled else [{}])
    assert backend.last_metrics["decoder_flush_on_close"] is enabled


@pytest.mark.parametrize("invalid", [0, 1, "true", None])
def test_invalid_decoder_flush_fails_before_model_load(tmp_path, monkeypatch, invalid):
    backend, calls = fake_backend(monkeypatch, {"decoder_flush_on_close": invalid})
    with pytest.raises(BackendError, match="decoder_flush_on_close"):
        backend.run(request(tmp_path))
    assert calls["loads"] == 0


def test_prefetch_end_waits_for_source_close():
    closing, release, consumed = threading.Event(), threading.Event(), threading.Event()

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            closing.set()
            assert release.wait(2)

    with BoundedPrefetch(Source, 1) as frames:
        assert closing.wait(1)

        def consume():
            assert list(frames) == []
            consumed.set()

        consumer = threading.Thread(target=consume)
        consumer.start()
        try:
            assert not consumed.wait(0.05)
        finally:
            release.set()
            consumer.join(2)
        assert consumed.is_set()


@pytest.mark.parametrize("cancel", [False, True])
def test_prefetch_close_failure_reaches_consumer_or_cancel_close(cancel):
    reached = threading.Event()
    failure = RuntimeError("close failure")

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            reached.set()
            if cancel:
                return 1
            raise StopIteration

        def close(self):
            raise failure

    with pytest.raises(RuntimeError, match="close failure") as caught:
        with BoundedPrefetch(Source, 1) as frames:
            if cancel:
                assert reached.wait(1)
            else:
                list(frames)
    assert caught.value is failure
    assert frames.cleanup_error is failure
    assert not frames.thread.is_alive()


def test_prefetch_cleanup_keeps_primary_failure_without_python311_notes():
    class LegacyError(ValueError):
        def __getattribute__(self, name):
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    original, cleanup = LegacyError("decode corrupt"), RuntimeError("close broke")

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            raise original

        def close(self):
            raise cleanup

    with pytest.raises(LegacyError, match="decode corrupt") as caught:
        with BoundedPrefetch(Source, 1) as frames:
            list(frames)
    assert caught.value is original
    assert original.prefetch_cleanup_error is cleanup
    assert not frames.thread.is_alive()


def test_prefetch_cancel_cleanup_does_not_replace_consumer_failure():
    original, cleanup = ValueError("crop broke"), RuntimeError("decoder close broke")
    entered = threading.Event()

    def source():
        try:
            while True:
                entered.set()
                yield 1
        finally:
            raise cleanup

    with pytest.raises(ValueError, match="crop broke") as caught:
        with BoundedPrefetch(source, 1) as frames:
            assert entered.wait(1)
            raise original
    assert caught.value is original
    assert original.prefetch_cleanup_error is cleanup
    assert not frames.thread.is_alive()


def test_shared_crop_pool_preserves_arrays_and_request_bound(tmp_path, monkeypatch):
    config = {'batch_size': 3, 'crop_workers': 4, 'double_buffer': True, 'prefetch_frames': 2}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / 'private')))
    config['crop_pool'] = {'workers': 4, 'capacity': 8, 'processes_per_node': 8,
                           'cpu_budget': 64, 'other_cpu_reserve': 32}
    first = arrays(backend.run(request(tmp_path / 'shared-a')))
    arrays(backend.run(request(tmp_path / 'shared-b', n=4, start=20)))
    again = arrays(backend.run(request(tmp_path / 'shared-a2')))
    assert_equal(baseline, first)
    assert_equal(first, again)
    assert calls['loads'] == 1
    assert backend.last_metrics['peak_pending_crops'] <= 6
    assert backend.last_metrics['crop_pool'] == config['crop_pool']
