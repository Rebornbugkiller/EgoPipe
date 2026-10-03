import json
import threading
import time
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline import caption
from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.store import TaskStore, write_json


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.on_sleep = lambda: None

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds
        self.on_sleep()


def gate(tmp_path, monkeypatch, *, deadline=1100, clock=None):
    path = tmp_path / "service-state.json"
    state = {"round_id": "current-round", "caption_gate_deadline": deadline, "status": "running",
             "caption_recovery_status": "starting", "caption_generations": [{"status": "starting"}]}
    write_json(path, state)
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(path))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "current-round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    if clock is not None:
        monkeypatch.setattr(caption, "time", clock)
    return path, state


def mark_ready(path, state):
    state["caption_recovery_status"] = "ready"
    state["caption_generations"][-1]["status"] = "ready"
    write_json(path, state)


def test_disabled_gate_keeps_original_timeout(monkeypatch):
    monkeypatch.delenv("EGO_CAPTION_GATE_STATE", raising=False)
    assert caption._wait_service_ready(123) == 123


def test_cold_restart_waits_seventy_seconds_without_http_retry(tmp_path, monkeypatch):
    clock = Clock()
    path, state = gate(tmp_path, monkeypatch, clock=clock)

    def recover():
        if clock.now >= 1070:
            mark_ready(path, state)

    clock.on_sleep = recover
    remaining = caption._wait_service_ready(90)
    assert clock.now == 1070
    assert remaining == 20


@pytest.mark.parametrize("initial", ["missing", "corrupt", "old_round", "old_deadline", "old_generation"])
def test_unknown_or_stale_state_never_counts_as_ready_and_can_recover(tmp_path, monkeypatch, initial):
    clock = Clock()
    path, state = gate(tmp_path, monkeypatch, clock=clock)
    old = {**state, "caption_recovery_status": "ready", "caption_generations": [{"status": "ready"}]}
    if initial == "missing":
        path.unlink()
    elif initial == "corrupt":
        path.write_text("{half-written")
    else:
        if initial == "old_round":
            old["round_id"] = "previous-round"
        elif initial == "old_deadline":
            old["caption_gate_deadline"] -= 1
        else:
            old["caption_generations"][-1]["status"] = "failed"
        write_json(path, old)
    clock.on_sleep = lambda: mark_ready(path, state)
    assert caption._wait_service_ready(10) == pytest.approx(9.75)
    assert clock.now == 1000.25


@pytest.mark.parametrize("status", ["exhausted", "cleanup_blocked", "deadline"])
@pytest.mark.parametrize("round_status", ["running", "caption_unavailable"])
def test_recovery_terminal_state_is_permanent_and_does_not_wait(tmp_path, monkeypatch, status, round_status):
    clock = Clock()
    path, state = gate(tmp_path, monkeypatch, clock=clock)
    state["caption_recovery_status"] = status
    state["status"] = round_status
    write_json(path, state)
    with pytest.raises(caption.CaptionServiceUnavailable, match="无法继续恢复"):
        caption._wait_service_ready(10)
    assert clock.now == 1000


def test_unavailable_round_is_terminal_even_if_legacy_state_claims_ready(tmp_path, monkeypatch):
    clock = Clock()
    path, state = gate(tmp_path, monkeypatch, clock=clock)
    mark_ready(path, state)
    state["status"] = "caption_unavailable"
    write_json(path, state)
    with pytest.raises(caption.CaptionServiceUnavailable, match="所属轮次已经结束"):
        caption._wait_service_ready(10)
    assert clock.now == 1000


def test_unrelated_terminal_round_cannot_fail_current_request(tmp_path, monkeypatch):
    clock = Clock()
    path, state = gate(tmp_path, monkeypatch, clock=clock)
    write_json(path, {**state, "round_id": "previous-round", "status": "caption_unavailable",
                      "caption_recovery_status": "exhausted"})
    clock.on_sleep = lambda: mark_ready(path, state)
    assert caption._wait_service_ready(10) == pytest.approx(9.75)
    assert clock.now == 1000.25


@pytest.mark.parametrize("round_deadline, request_timeout, expected_time, error", [
    (1001, 10, 1001, caption.CaptionServiceUnavailable),
    (1100, 1, 1001, TimeoutError),
])
def test_unknown_state_wait_is_bounded_by_round_and_request(tmp_path, monkeypatch, round_deadline,
                                                         request_timeout, expected_time, error):
    clock = Clock()
    path, _ = gate(tmp_path, monkeypatch, deadline=round_deadline, clock=clock)
    path.write_text("not json")
    with pytest.raises(error):
        caption._wait_service_ready(request_timeout)
    assert clock.now == expected_time


def fake_caption_http(monkeypatch, call):
    monkeypatch.setattr(caption, "iter_frames", lambda *_, **__: iter([
        (0, 0, np.zeros((2, 2, 3), dtype=np.uint8)), (1, .5, np.zeros((2, 2, 3), dtype=np.uint8)),
    ]))
    monkeypatch.setattr(caption, "_jpeg_data_url", lambda *_: "data:image/jpeg;base64,fixture")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps({"segments": []}),
            }}]}).encode()

    def urlopen(request, **kwargs):
        call(request, **kwargs)
        return Response()

    monkeypatch.setattr(caption.urllib.request, "urlopen", urlopen)


def test_service_recovery_wait_keeps_geometry_running_and_successful_window_cached(tmp_path, monkeypatch):
    path, state = gate(tmp_path, monkeypatch, deadline=time.time() + 30)
    mark_ready(path, state)
    waiting, geometry_finished = threading.Event(), threading.Event()
    http_calls = []

    def recover_after_geometry(seconds):
        waiting.set()
        assert geometry_finished.wait(3), "caption 等待阻塞了其他几何槽"
        mark_ready(path, state)

    monkeypatch.setattr(caption, "time", SimpleNamespace(time=time.time, monotonic=time.monotonic,
                                                       sleep=recover_after_geometry))

    def http(request, **kwargs):
        http_calls.append(request)
        if len(http_calls) == 1:
            state["caption_recovery_status"] = "starting"
            state["caption_generations"].append({"status": "starting"})
            write_json(path, state)
            raise urllib.error.URLError("simulated service death")
        assert geometry_finished.is_set()
        assert state["caption_recovery_status"] == "ready"

    fake_caption_http(monkeypatch, http)
    client = caption.VLLMCaptioner({"timeout_s": 10})

    def execute(self, task, output):
        if task.stage == "caption":
            client._infer({"video_path": "unused", "full_timestamps_s": [0, .5]}, 0, 1, 2)
        else:
            assert waiting.wait(3)
            geometry_finished.set()
        value = output / "result.json"
        value.write_text("{}")
        return {"result": str(value)}, {}

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    config = load_config()
    config.update(scheduler="streaming", max_retries=2, retry_backoff_s=0)
    root = tmp_path / "output"
    executor = StreamingExecutor(str(root), config)
    task = Task("sample", "caption", {}, {})
    geometry = Task("sample", "camera", {}, {}, resources=Resources(gpus=1))
    try:
        executor.submit(task)
        executor.submit(geometry)
        results = [executor.wait_one(5), executor.wait_one(5)]
        assert all(result["status"] == "succeeded" for result in results)
        assert len(http_calls) == 2  # 只有死亡时的当前请求失败，恢复期未向 HTTP 连续重试。
        records = [row for row in TaskStore(root).records() if row["task_key"] == task.key]
        assert len(records) == 2 and sum(row["status"] == "failed" for row in records) == 1
        # 状态变化只在运行期读取，不进入任务键；已提交窗口直接命中。
        key = task.key
        monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "different-runtime-round")
        executor.submit(task)
        assert executor.wait_one(5)["cached"]
        assert task.key == key and len(http_calls) == 2
    finally:
        geometry_finished.set()
        executor.close()


def test_http_retry_budget_is_still_three_attempts_total(tmp_path, monkeypatch):
    path, state = gate(tmp_path, monkeypatch, deadline=time.time() + 30)
    mark_ready(path, state)
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError("temporary error")

    fake_caption_http(monkeypatch, fail)
    client = caption.VLLMCaptioner({"timeout_s": 10})

    def execute(self, task, output):
        return client._infer({"video_path": "unused", "full_timestamps_s": [0, .5]}, 0, 1, 2)

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    config = load_config()
    config.update(max_retries=2, retry_backoff_s=0)
    runner = OperatorRunner(str(tmp_path / "output"), config)
    try:
        result = runner.run(Task("sample", "caption", {}, {}).to_dict())
        assert result["status"] == "failed"
        assert len(calls) == len(runner.store.records()) == 3
    finally:
        runner.close()


@pytest.mark.parametrize("round_status", ["running", "caption_unavailable"])
def test_exhausted_service_does_not_spend_http_or_outer_retry_budget(tmp_path, monkeypatch, round_status):
    path, state = gate(tmp_path, monkeypatch, deadline=time.time() + 30)
    state["caption_recovery_status"] = "exhausted"
    state["status"] = round_status
    write_json(path, state)

    def unexpected_http(*args, **kwargs):
        pytest.fail("恢复耗尽后不应发送 HTTP")

    fake_caption_http(monkeypatch, unexpected_http)
    client = caption.VLLMCaptioner({"timeout_s": 10})

    def execute(self, task, output):
        return client._infer({"video_path": "unused", "full_timestamps_s": [0, .5]}, 0, 1, 2)

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    config = load_config()
    config.update(max_retries=2, retry_backoff_s=0)
    runner = OperatorRunner(str(tmp_path / "output"), config)
    try:
        result = runner.run(Task("sample", "caption", {}, {}).to_dict())
        assert result["status"] == "failed" and result["error_type"] == "CaptionServiceUnavailable"
        assert len(runner.store.records()) == 1
    finally:
        runner.close()
