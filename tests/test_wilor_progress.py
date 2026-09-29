from __future__ import annotations

import json
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_wilor_prefetch import arrays, assert_equal, fake_backend, request

from ego_pipeline.backends import progress
from ego_pipeline.backends.common import BackendError


def await_snapshot(path, predicate=lambda _: True, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = json.loads(path.read_text())
        except FileNotFoundError:
            time.sleep(.005)
            continue
        if predicate(value):
            return value
        time.sleep(.005)
    raise AssertionError("没有观察到预期快照")


def test_background_writer_keeps_refreshing_while_caller_is_blocked(tmp_path):
    path = tmp_path / "progress.json"
    metrics = {"detector_calls": 7, "reconstruction_batches": 1}
    with progress.ProgressRecorder(path, .01) as observer:
        observer.attach(metrics)
        observer.phase("main", "reconstruction_call", 60)
        observer.phase("decode", "prepared_frame", 62)
        first = await_snapshot(path, lambda v: v["detector_calls"] == 7)
        second = await_snapshot(path, lambda v: v["sequence"] > first["sequence"])
        assert second["channels"]["main"]["last_frame"] == 60
        assert second["channels"]["decode"]["last_frame"] == 62
        assert second["channels"]["main"]["elapsed_s"] > first["channels"]["main"]["elapsed_s"]
        assert second["pid"] > 0
    assert not observer.thread.is_alive()
    final = json.loads(path.read_text())
    assert final["status"] == "complete"
    assert metrics["progress_writer_stopped"] is True
    assert not list(tmp_path.glob("*.tmp"))


def test_failure_is_recorded_and_original_exception_is_preserved(tmp_path):
    path = tmp_path / "progress.json"
    with pytest.raises(ValueError, match="original"), progress.ProgressRecorder(path, .01):
        raise ValueError("original")
    final = json.loads(path.read_text())
    assert final["status"] == "failed"
    assert final["error_type"] == "ValueError"
    assert "original" not in path.read_text()
    assert not any(t.name == "wilor-progress" for t in threading.enumerate())


def test_failed_writes_are_reported_without_raising_into_model(tmp_path, monkeypatch):
    def fail(*_):
        raise PermissionError("private/source/should/not/be/logged")

    monkeypatch.setattr(progress, "atomic_json", fail)
    metrics = {"detector_calls": 1}
    with pytest.warns(RuntimeWarning, match="PermissionError"):
        with progress.ProgressRecorder(tmp_path / "progress.json", .01) as observer:
            observer.attach(metrics)
            observer.phase("main", "detection")
            time.sleep(.03)
    assert metrics["progress_write_errors"] >= 2
    assert metrics["progress_last_write_error_type"] == "PermissionError"
    assert metrics["progress_writer_stopped"] is True


def test_warnings_as_errors_do_not_escape_observation(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("unavailable")

    monkeypatch.setattr(progress, "atomic_json", fail)
    metrics = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with progress.ProgressRecorder(tmp_path / "progress.json", .01) as observer:
            observer.attach(metrics)
            time.sleep(.02)
    assert metrics["progress_write_errors"] >= 1
    assert metrics["progress_writer_stopped"] is True


def test_runtime_threads_read_already_imported_modules_without_changing_them(monkeypatch):
    monkeypatch.setitem(progress.sys.modules, "torch", SimpleNamespace(
        get_num_threads=lambda: 8, get_num_interop_threads=lambda: 1))
    monkeypatch.setitem(progress.sys.modules, "cv2", SimpleNamespace(getNumThreads=lambda: 4))
    assert progress._runtime_threads() == {
        "torch.get_num_threads": 8, "torch.get_num_interop_threads": 1, "cv2.getNumThreads": 4,
    }


def test_slow_writer_does_not_hold_model_caller_past_close_budget(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = progress.atomic_json

    def blocked(*args):
        entered.set()
        release.wait(3)
        return original(*args)

    monkeypatch.setattr(progress, "atomic_json", blocked)
    metrics = {}
    observer = progress.ProgressRecorder(tmp_path / "progress.json", .01)
    before = time.monotonic()
    try:
        with pytest.warns(RuntimeWarning, match="未在 1 秒内退出"), observer:
            observer.attach(metrics)
            assert entered.wait(.5)
        assert time.monotonic() - before < 2
        assert metrics["progress_writer_stopped"] is False
    finally:
        release.set()
        observer.thread.join(timeout=1)
    assert not observer.thread.is_alive()


def test_atomic_replacement_leaves_previous_snapshot_and_removes_temp_on_error(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    path.write_text('{"old": true}')

    def fail(*_):
        raise OSError("replace")

    monkeypatch.setattr(progress.os, "replace", fail)
    with pytest.raises(OSError):
        progress.atomic_json(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert len(list(tmp_path.iterdir())) == 1


def test_optional_long_stage_stack_contains_only_basenames(tmp_path):
    observer = progress.ProgressRecorder(tmp_path / "progress.json", .01, stacks=True)
    observer.phase("main", "detection")
    observer.channels["main"]["started_monotonic"] -= 6
    snapshot = observer.snapshot()
    stack = snapshot["channels"]["main"]["python_stack"]
    assert 1 <= len(stack) <= 3
    assert all(Path(item["file"]).name == item["file"] for item in stack)
    assert all(set(item) == {"file", "function", "line"} for item in stack)
    assert "thread_ident" not in snapshot["channels"]["main"]


def test_wilor_progress_is_opt_in_and_preserves_all_arrays_and_batches(tmp_path, monkeypatch):
    config = {"batch_size": 3, "crop_workers": 4, "double_buffer": True, "prefetch_frames": 2}
    backend, calls = fake_backend(monkeypatch, config)
    baseline = arrays(backend.run(request(tmp_path / "off")))
    batches = calls["models"].copy()
    calls["models"].clear()
    config["progress_interval_s"] = .01
    observed = arrays(backend.run(request(tmp_path / "on")))
    assert_equal(baseline, observed)
    assert calls["models"] == batches
    assert not (tmp_path / "off" / "wilor-progress.json").exists()
    snapshot = json.loads((tmp_path / "on" / "wilor-progress.json").read_text())
    assert snapshot["status"] == "complete"
    assert snapshot["detector_calls"] == 9
    assert snapshot["reconstruction_batches"] == 6
    assert snapshot["channels"]["decode"]["last_frame"] == 8
    assert snapshot["channels"]["main"]["stage"] == "complete"
    assert backend.last_metrics["progress_writer_stopped"] is True
    assert not any(t.name == "wilor-progress" for t in threading.enumerate())


def test_wilor_blocked_detector_retains_live_progress(tmp_path, monkeypatch):
    config = {"batch_size": 3, "crop_workers": 4, "prefetch_frames": 2, "progress_interval_s": .01}
    backend, _ = fake_backend(monkeypatch, config)
    backend._load()
    detector = backend.detector
    seen = []

    def blocked(*args, **kwargs):
        path = tmp_path / "wilor-progress.json"
        first = await_snapshot(path, lambda v: v["channels"].get("gpu", {}).get("stage") == "detection")
        second = await_snapshot(path, lambda v: v["sequence"] > first["sequence"])
        seen.append(second)
        return detector(*args, **kwargs)

    backend.detector = blocked
    backend.run(request(tmp_path, n=2))
    assert len(seen) == 2
    assert seen[0]["channels"]["main"]["stage"] == "detection_call"
    assert seen[0]["channels"]["decode"]["last_frame"] == 1


@pytest.mark.parametrize("broken_stage", ["crop", "reconstruction"])
def test_failed_wilor_keeps_failure_stage_before_cleanup(tmp_path, monkeypatch, broken_stage):
    def fail(*_):
        raise RuntimeError("model operation failed")

    config = {"batch_size": 3, "crop_workers": 4, "prefetch_frames": 2, "progress_interval_s": .01}
    backend, _ = fake_backend(monkeypatch, config,
                              crop_hook=fail if broken_stage == "crop" else None,
                              model_hook=fail if broken_stage == "reconstruction" else None)
    with pytest.raises(RuntimeError, match="model operation failed"):
        backend.run(request(tmp_path))
    snapshot = json.loads((tmp_path / "wilor-progress.json").read_text())
    assert snapshot["status"] == "failed"
    assert snapshot["failure"]["error_type"] == "RuntimeError"
    assert any(v["stage"] == broken_stage for v in snapshot["failure"]["channels"].values())
    assert not (tmp_path / "hands.npz").exists()


@pytest.mark.parametrize("interval", [-1, True, float("nan"), float("inf"), "2"])
def test_invalid_progress_interval_rejected_before_model_load(tmp_path, monkeypatch, interval):
    backend, calls = fake_backend(monkeypatch, {"progress_interval_s": interval})
    with pytest.raises(BackendError, match="progress_interval_s"):
        backend.run(request(tmp_path))
    assert calls["loads"] == 0
