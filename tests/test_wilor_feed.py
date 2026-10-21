from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.backends import wilor
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.feed import ByteBudget, FeedCancelled, FeedRuntime


def request(root, count=9, start=0):
    return {"timestamps_s": (np.arange(start, start + count) / 59.94).tolist(),
            "frame_start": start, "frame_end": start + count, "output_dir": str(root),
            "calibration": {"camera": {"width": 100, "height": 100, "fx": 500,
                                       "fy": 500, "cx": 50, "cy": 50}}}


def arrays(result):
    with np.load(result["hands"], allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def equal(left, right):
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def backend(monkeypatch, *, feed=True, crop_hook=None, model_hook=None, config_overrides=None):
    calls = {"loads": 0, "models": [], "threads": [], "concurrent_gpu": 0, "peak_gpu": 0,
             "crop_threads": set(), "guard_calls": 0}
    lock = threading.Lock()
    config = {"batch_size": 3, "crop_workers": 4, "prefetch_frames": 1,
              "cooperative_feed": feed, "double_buffer": True}
    config.update(config_overrides or {})
    result = wilor.WiLoRBackend(config)

    class Dataset:
        def __init__(self, cfg, frame, boxes, sides, **kwargs):
            assert kwargs["fp16"] is False
            self.frame, self.sides = int(frame[0, 0, 0]), sides

        def __getitem__(self, item):
            side = int(self.sides[item])
            calls["crop_threads"].add(threading.get_ident())
            if crop_hook:
                crop_hook(self.frame, side)
            return {"box_center": np.array([50, 50]), "box_size": np.array(100),
                    "identity": np.array(self.frame * 2 + side)}

    def enter():
        with lock:
            calls["threads"].append(threading.get_ident())
            calls["concurrent_gpu"] += 1
            calls["peak_gpu"] = max(calls["peak_gpu"], calls["concurrent_gpu"])

    def leave():
        with lock:
            calls["concurrent_gpu"] -= 1

    def model(batch):
        enter()
        try:
            ids = list(batch["identity"])
            calls["models"].append(ids)
            if model_hook:
                model_hook(ids)
            count = len(ids)
            points = np.broadcast_to(np.arange(63).reshape(21, 3) / 1000, (count, 21, 3)).copy()
            points[:, :, 0] += np.array(ids)[:, None] / 10000
            projected = points[:, :, :2] / (points[:, :, 2:3] + 1) * 5
            return {"pred_keypoints_3d": points, "pred_keypoints_2d": projected,
                    "pred_cam": np.ones((count, 3)), "pred_mano_params": {
                        "global_orient": np.tile(np.eye(3), (count, 1, 1, 1)),
                        "hand_pose": np.tile(np.eye(3), (count, 15, 1, 1)), "betas": np.zeros((count, 10))}}
        finally:
            leave()

    def detector(frame, **kwargs):
        enter()
        try:
            assert not isinstance(frame, list)
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=np.array([[0, 0, 100, 100], [0, 0, 100, 100]]),
                conf=np.array([0.9, 0.95]), cls=np.array([0.0, 1.0])))]
        finally:
            leave()

    def load():
        if result.model is None:
            result.model, result.detector = model, detector
            result.model_load_count += 1
            calls["loads"] += 1

    def guard():
        calls["guard_calls"] += 1
        return nullcontext()

    monkeypatch.setattr(result, "_load", load)
    monkeypatch.setattr(result, "_gpu_guard", guard)
    modules = {"torch": SimpleNamespace(inference_mode=nullcontext,
               utils=SimpleNamespace(data=SimpleNamespace(default_collate=lambda rows: {
                   key: np.stack([row[key] for row in rows]) for key in rows[0]}))),
               "wilor.datasets.vitdet_dataset": SimpleNamespace(ViTDetDataset=Dataset),
               "wilor.utils": SimpleNamespace(recursive_to=lambda value, device: value)}
    monkeypatch.setattr(wilor, "dependency", modules.__getitem__)
    monkeypatch.setattr(wilor, "iter_video_frames", lambda req: (
        (i, np.full((100, 100, 3), i % 256, dtype=np.uint8))
        for i in range(req["frame_start"], req["frame_end"])))
    return result, calls


def test_feed_aba_matches_old_arrays_and_loads_once(tmp_path, monkeypatch):
    old, old_calls = backend(monkeypatch, feed=False)
    expected = arrays(old.run(request(tmp_path / "old")))
    candidate, calls = backend(monkeypatch)
    try:
        first, metrics = candidate.run_with_metrics(request(tmp_path / "first"))
        candidate.run(request(tmp_path / "b", count=4, start=20))
        second, metrics2 = candidate.run_with_metrics(request(tmp_path / "second"))
        equal(expected, arrays(first))
        equal(expected, arrays(second))
        assert calls["loads"] == 1
        assert calls["models"][:6] == old_calls["models"]
        assert calls["models"][-6:] == old_calls["models"]
        assert len(set(calls["threads"])) == 1
        assert calls["peak_gpu"] == 1
        assert metrics["models_loaded_this_request"] == 1
        assert metrics2["models_loaded_this_request"] == 0
        assert metrics["feed_context_id"] != metrics2["feed_context_id"]
        assert metrics["feed_queue_bytes_in_use"] == 0
        assert len(calls["crop_threads"]) <= 4
    finally:
        candidate.close()


@pytest.mark.parametrize("shared,cooperative", [(False, True), (True, True), (True, False)])
def test_two_requests_overlap_without_mixing_batches(tmp_path, monkeypatch, shared, cooperative):
    blocked, second_gpu = threading.Event(), threading.Event()

    def crop(frame, side):
        if frame == 0:
            blocked.set()
            assert second_gpu.wait(2)

    def model(ids):
        if min(ids) >= 40:
            second_gpu.set()

    overrides = {'crop_workers': 8, 'crop_pool': {'workers': 8, 'capacity': 64,
        'processes_per_node': 8, 'cpu_budget': 128, 'other_cpu_reserve': 64}} if shared else {}
    candidate, calls = backend(monkeypatch, feed=cooperative, crop_hook=crop,
                               model_hook=model, config_overrides=overrides)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(candidate.run_with_metrics, request(tmp_path / "a"))
            assert blocked.wait(2)
            second = pool.submit(candidate.run_with_metrics, request(tmp_path / "b", start=20))
            a, ma = first.result(timeout=5)
            b, mb = second.result(timeout=5)
        assert calls["peak_gpu"] == 1
        if cooperative:
            assert ma["feed_peak_contexts"] == mb["feed_peak_contexts"] == 2
        assert all(max(batch) < 18 or min(batch) >= 40 for batch in calls["models"])
        if cooperative:
            assert json.loads((tmp_path / "a" / "wilor-metrics.json").read_text())["feed_context_id"] == ma["feed_context_id"]
            assert json.loads((tmp_path / "b" / "wilor-metrics.json").read_text())["feed_context_id"] == mb["feed_context_id"]
        baseline, _ = backend(monkeypatch, feed=False)
        equal(arrays(a), arrays(baseline.run(request(tmp_path / "a-old"))))
        equal(arrays(b), arrays(baseline.run(request(tmp_path / "b-old", start=20))))
    finally:
        candidate.close()


@pytest.mark.parametrize("crop_batches", [1, 2])
def test_failed_request_cancels_its_work_and_other_request_survives(tmp_path, monkeypatch, crop_batches):
    def broken(frame, side):
        if frame == 0:
            raise ValueError("bad crop")

    candidate, _ = backend(monkeypatch, crop_hook=broken,
                           config_overrides={"feed_crop_batches": crop_batches, "prefetch_frames": 2})
    try:
        with ThreadPoolExecutor(2) as pool:
            bad = pool.submit(candidate.run, request(tmp_path / "bad"))
            good = pool.submit(candidate.run, request(tmp_path / "good", start=20))
            with pytest.raises(ValueError, match="bad crop"):
                bad.result(timeout=5)
            assert good.result(timeout=5)["hands"]
        assert not (tmp_path / "bad" / "hands.npz").exists()
        assert candidate._feed.budget.used == 0
        candidate.run(request(tmp_path / "recovered", start=30))
    finally:
        candidate.close()
    assert not any(t.name.startswith("wilor-feed-") for t in threading.enumerate())


def test_budget_backpressure_cancel_and_oversize():
    budget, cancel = ByteBudget(10), threading.Event()
    lease = budget.acquire(8, cancel)
    with pytest.raises(BackendError, match="单项"):
        budget.acquire(11, cancel)
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(budget.acquire, 5, cancel)
        time.sleep(0.02)
        assert not waiting.done()
        cancel.set()
        with pytest.raises(FeedCancelled):
            waiting.result(timeout=1)
    lease.release()
    lease.release()
    assert budget.used == 0 and budget.peak == 8


@pytest.mark.parametrize("config", [
    {"max_concurrent_requests": 3}, {"feed_ready_batches": 5}, {"crop_workers": 2},
    {"feed_queue_bytes": 0},
])
def test_rejects_unbounded_feed_configuration(config):
    with pytest.raises(BackendError):
        FeedRuntime(config)


def test_pinned_inputs_reused_only_after_dma_and_metadata_stays_cpu():
    from ego_pipeline.backends.feed import PinnedBatchPool

    events, allocations, moved, current_waits = [], [], [], []

    class Tensor:
        def __init__(self, value, device="cpu"):
            self.value, self.device = np.asarray(value), device
            self.shape, self.dtype = self.value.shape, self.value.dtype

        def __len__(self):
            return len(self.value)

        def __getitem__(self, index):
            return Tensor(self.value[index], self.device)

        def numel(self):
            return self.value.size

        def element_size(self):
            return self.value.itemsize

        def copy_(self, other):
            np.copyto(self.value, other.value)

        def to(self, device, non_blocking=False):
            assert non_blocking
            moved.append(self)
            return Tensor(self.value.copy(), device)

    class Event:
        def __init__(self, **kwargs):
            self.synchronized = False
            events.append(self)

        def record(self, *args):
            pass

        def synchronize(self):
            self.synchronized = True

        def elapsed_time(self, other):
            return 0.5

    def empty(shape, *, dtype, device, pin_memory):
        assert pin_memory and device == "cpu"
        allocations.append(shape)
        return Tensor(np.empty(shape, dtype=dtype))

    torch = SimpleNamespace(is_tensor=lambda value: isinstance(value, Tensor), empty=empty,
                            cuda=SimpleNamespace(Event=Event, Stream=lambda **kwargs: object(),
                                stream=lambda stream: nullcontext(), current_stream=lambda device:
                                    SimpleNamespace(wait_event=current_waits.append)))
    budget, cancel = ByteBudget(10000), threading.Event()
    pool = PinnedBatchPool(torch, "cuda", 3, 1, 1000, budget)
    image = Tensor(np.ones((2, 3, 2, 2), dtype=np.float32))
    center = Tensor(np.zeros((2, 2), dtype=np.float32))
    slot, batch = pool.prepare({"img": image, "box_center": center}, cancel)
    metrics = {"h2d_enqueue_s": 0.0, "h2d_cuda_ms": 0.0}
    device_batch, copy_events = pool.transfer((slot, batch), metrics)
    assert device_batch["box_center"] is center
    assert len(moved) == 1 and device_batch["img"].device == "cuda"
    assert current_waits == [copy_events[1]]
    with ThreadPoolExecutor(1) as executor:
        waiting = executor.submit(pool.prepare, {"img": image, "box_center": center}, cancel)
        time.sleep(0.02)
        assert not waiting.done()
        pool.release(slot, copy_events, metrics)
        slot2, batch2 = waiting.result(timeout=1)
    assert copy_events[1].synchronized
    assert len(allocations) == 1
    assert metrics["h2d_cuda_ms"] == 0.5
    pool.release(slot2)
    pool.close()
    assert budget.used == 0


def test_gpu_exception_does_not_poison_consumer(tmp_path, monkeypatch):
    def fail_one(ids):
        if min(ids) < 10:
            raise RuntimeError("fake CUDA failure")

    candidate, _ = backend(monkeypatch, model_hook=fail_one)
    try:
        with pytest.raises(RuntimeError, match="fake CUDA failure"):
            candidate.run(request(tmp_path / "bad"))
        assert candidate.run(request(tmp_path / "good", start=20))["hands"]
        assert candidate._feed.budget.used == 0
    finally:
        candidate.close()


def test_4k_two_context_budget_fails_before_any_task_gpu(tmp_path, monkeypatch):
    candidate, calls = backend(monkeypatch)
    candidate.config.update(feed_queue_bytes=(1 << 30) // 7, batch_size=32)
    req = request(tmp_path)
    req["calibration"]["camera"].update(width=3840, height=2160)
    try:
        with pytest.raises(BackendError, match="准备队列预算不足"):
            candidate.run(req)
        assert calls["threads"] == []  # 只可加载；不能已开始解码/检测后才卡住。
    finally:
        candidate.close()


def test_third_context_waits_and_close_rejects_new_work():
    runtime = FeedRuntime({"crop_workers": 4})
    entered, release = threading.Event(), threading.Event()

    def enter_third():
        with runtime.context():
            entered.set()
            release.wait(1)

    try:
        with ThreadPoolExecutor(1) as executor:
            with runtime.context(), runtime.context():
                waiting = executor.submit(enter_third)
                assert not entered.wait(0.03)
            assert entered.wait(1)
            release.set()
            waiting.result(timeout=1)
        assert runtime.peak_contexts == 2
    finally:
        runtime.close()
    with pytest.raises(FeedCancelled):
        with runtime.context():
            pass


@pytest.mark.parametrize("value", [0, 3, True, 2.0, "2", None])
def test_rejects_invalid_feed_crop_batches_before_starting_threads(value):
    before = {thread.ident for thread in threading.enumerate()}
    with pytest.raises(BackendError, match="feed_crop_batches"):
        FeedRuntime({"feed_crop_batches": value})
    assert {thread.ident for thread in threading.enumerate()} == before


def test_feed_crop_batches_default_remains_one():
    runtime = FeedRuntime({})
    try:
        assert runtime.crop_batches == 1
        assert runtime.snapshot()["feed_crop_batches"] == 1
    finally:
        runtime.close()


def test_two_crop_batches_keep_two_context_batch32_order_and_bounded_bytes(tmp_path, monkeypatch):
    options = {"batch_size": 32, "prefetch_frames": 2, "feed_crop_batches": 2,
               "max_concurrent_requests": 2, "feed_ready_batches": 2, "feed_queue_bytes": 256 << 20}
    old, old_calls = backend(monkeypatch, feed=False, config_overrides=options)
    expected_a = arrays(old.run(request(tmp_path / "old-a", count=40)))
    expected_b = arrays(old.run(request(tmp_path / "old-b", count=40, start=80)))
    blocked, second_gpu = threading.Event(), threading.Event()

    def crop(frame, side):
        if frame == 0:
            blocked.set()
            assert second_gpu.wait(5)

    def model(ids):
        if min(ids) >= 160:
            second_gpu.set()

    candidate, calls = backend(monkeypatch, crop_hook=crop, model_hook=model, config_overrides=options)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(candidate.run_with_metrics, request(tmp_path / "a", count=40))
            assert blocked.wait(2)
            second = pool.submit(candidate.run_with_metrics, request(tmp_path / "b", count=40, start=80))
            (a, ma), (b, mb) = first.result(timeout=8), second.result(timeout=8)
        equal(expected_a, arrays(a))
        equal(expected_b, arrays(b))
        assert calls["peak_gpu"] == 1
        assert candidate._feed.peak_contexts == 2
        assert candidate._feed.budget.used == 0
        assert 0 < candidate._feed.budget.peak <= 256 << 20
        assert len(calls["crop_threads"]) <= 4
        assert [batch for batch in calls["models"] if min(batch) < 160] == old_calls["models"][:3]
        assert [batch for batch in calls["models"] if min(batch) >= 160] == old_calls["models"][3:]
        for metrics in (ma, mb):
            assert metrics["crop_capacity"] == metrics["peak_pending_crops"] == 64
            assert metrics["feed_crop_batches"] == 2
            assert metrics["feed_queue_bytes_limit"] == 256 << 20
            assert metrics["peak_prefetch_frames"] <= 2
            assert metrics["feed_minimum_queue_bytes"] <= 256 << 20
    finally:
        candidate.close()


def test_two_crop_batches_minimum_accounts_for_all_context_pending_crops(tmp_path, monkeypatch):
    batch, pixels, frame_bytes = 32, 256 * 256 * 3 * 4, 1920 * 1080 * 3 * 2
    expected = 2 * (batch * 2 * (pixels + 4096) + 3 * frame_bytes) + batch * pixels * 2 + 2 * batch * 16384
    options = {"batch_size": batch, "prefetch_frames": 2, "feed_crop_batches": 2,
               "max_concurrent_requests": 2, "feed_ready_batches": 2, "feed_queue_bytes": expected - 1}
    candidate, calls = backend(monkeypatch, config_overrides=options)
    req = request(tmp_path)
    req["calibration"]["camera"].update(width=1920, height=1080)
    try:
        with pytest.raises(BackendError, match=f"保守最低 {expected}"):
            candidate.run(req)
        assert calls["models"] == [] and calls["threads"] == []
        assert candidate._feed.budget.used == 0
    finally:
        candidate.close()
    assert 216 * (1 << 20) < expected < 256 << 20


def test_two_crop_batches_reject_4k_with_384mib_budget(tmp_path, monkeypatch):
    candidate, calls = backend(monkeypatch, config_overrides={
        "batch_size": 32, "prefetch_frames": 2, "feed_crop_batches": 2, "feed_queue_bytes": 384 << 20})
    req = request(tmp_path)
    req["calibration"]["camera"].update(width=3840, height=2160)
    try:
        with pytest.raises(BackendError, match="准备队列预算不足"):
            candidate.run(req)
        assert calls["models"] == [] and calls["threads"] == []
        assert candidate._feed.budget.used == 0
    finally:
        candidate.close()


def test_two_crop_batches_external_cancel_reclaims_its_leases_and_other_context_finishes(tmp_path, monkeypatch):
    blocked, second_started, release = threading.Event(), threading.Event(), threading.Event()

    def crop(frame, side):
        if frame == 0:
            blocked.set()
            assert release.wait(5)
        if frame >= 80:
            second_started.set()

    candidate, calls = backend(monkeypatch, crop_hook=crop, config_overrides={
        "batch_size": 32, "prefetch_frames": 2, "feed_crop_batches": 2, "feed_queue_bytes": 256 << 20})
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(candidate.run, request(tmp_path / "cancelled", count=40))
            assert blocked.wait(2)
            second = pool.submit(candidate.run, request(tmp_path / "successful", count=40, start=80))
            assert second_started.wait(2)
            with candidate._feed.lock:
                first_context = candidate._feed.active[min(candidate._feed.active)]
            first_context.cancel.set()
            release.set()
            with pytest.raises(FeedCancelled):
                first.result(timeout=8)
            assert second.result(timeout=8)["hands"]
        assert not (tmp_path / "cancelled" / "hands.npz").exists()
        assert candidate._feed.budget.used == 0
        assert candidate._feed.budget.peak <= 256 << 20
        assert calls["peak_gpu"] == 1
        assert candidate.run(request(tmp_path / "after-cancel", count=4, start=160))["hands"]
        assert candidate._feed.budget.used == 0
    finally:
        release.set()
        candidate.close()
    assert not any(thread.name.startswith("wilor-feed-") for thread in threading.enumerate())
