import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from ego_pipeline import long_video, streaming, task_identity
from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import write_json


def settings(long_enabled=True):
    config = load_config()
    config.update(scheduler="streaming", max_retries=0, retry_backoff_s=0, task_key_version=2)
    config["long_video"].update(enabled=long_enabled, target_s=.5, hand_chunk_s=.2)
    config["streaming"].update(active_sessions=2, deadline_after_s=10)
    return config


def test_long_video_hashes_model_quality_once_per_run_not_per_dispatch(tmp_path, monkeypatch):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    weights = tmp_path / "fixture-weights.bin"
    weights.write_bytes(b"CPU imported backend; this asset tests task identity only")
    config = settings()
    config["stages"]["camera"]["weights"] = str(weights)
    calls = Counter()
    original = task_identity.file_digest

    def observed(path):
        calls[str(path)] += 1
        return original(path)

    monkeypatch.setattr(task_identity, "file_digest", observed)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 4 and result["task_count"] > 20
    assert calls[str(weights)] == 1
    assert "_logical_stage_config" not in config
    assert result["config"]["_logical_stage_config"]["camera"]["weights"] == {
        "content_sha256": original(weights),
    }
    # 执行并发变化仍复用相同语义身份；再次运行只在准备阶段重读一次。
    config["streaming"]["active_sessions"] = 1
    resumed = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert resumed["succeeded"] == 4 and resumed["cached_tasks"] == resumed["task_count"]
    assert calls[str(weights)] == 2


@pytest.mark.parametrize("long_enabled", [False, True])
def test_scheduler_does_not_submit_caption_until_gate_ready_but_geometry_progresses(
    tmp_path, monkeypatch, long_enabled,
):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=1))
    path = tmp_path / "gate.json"
    deadline = time.time() + 30
    state = {"round_id": "this-round", "status": "running", "caption_gate_deadline": deadline,
             "caption_recovery_status": "starting", "caption_generations": [{"status": "starting"}]}
    write_json(path, state)
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(path))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "this-round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    blocked, geometry_completed = threading.Event(), threading.Event()
    original_gate = streaming.make_caption_ready_gate

    def observed_gate():
        ready = original_gate()

        def checked():
            result = ready()
            if not result:
                blocked.set()
            return result

        return checked

    monkeypatch.setattr(streaming, "make_caption_ready_gate", observed_gate)
    monkeypatch.setattr(long_video, "make_caption_ready_gate", observed_gate)
    original_execute, original_submit = OperatorRunner._execute, StreamingExecutor.submit
    caption_submissions = []

    def execute(self, task, output):
        result = original_execute(self, task, output)
        if task.stage == "camera":
            assert blocked.wait(2), "调度器没有在派窗前检查就绪门"
            geometry_completed.set()
            state["caption_recovery_status"] = "ready"
            state["caption_generations"] = [{"status": "ready"}]
            write_json(path, state)
        return result

    def submit(self, task):
        if task.stage == "caption":
            assert blocked.is_set() and geometry_completed.is_set()
            assert json.loads(path.read_text())["caption_recovery_status"] == "ready"
            caption_submissions.append(task.key)
        return original_submit(self, task)

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    monkeypatch.setattr(StreamingExecutor, "submit", submit)
    result = run_pipeline(sessions, settings(long_enabled), tmp_path / "run", lambda _: None)
    assert result["termination_reason"] == "completed" and result["failed"] == 0
    assert result["succeeded"] == (2 if long_enabled else 1)
    assert len(caption_submissions) == 1


@pytest.mark.parametrize("kind", ["missing", "malformed", "non_object", "old_round", "old_deadline",
                                 "old_generation", "bad_generations", "expired", "finished"])
def test_shared_gate_rejects_unready_state_then_recovers_without_request_budget(
    tmp_path, monkeypatch, kind,
):
    path = tmp_path / "gate.json"
    state = {"round_id": "this-round", "status": "running", "caption_gate_deadline": 1100,
             "caption_recovery_status": "ready", "caption_generations": [{"status": "ready"}]}
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(path))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "this-round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", "1100")
    now = [1000., 0.]  # 从启动时的 monotonic=0 开始也不能短暂误判 ready。
    monkeypatch.setattr(streaming, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[1]))
    bad = {**state}
    if kind == "old_round":
        bad["round_id"] = "old-round"
    elif kind == "old_deadline":
        bad["caption_gate_deadline"] = 1099
    elif kind == "old_generation":
        bad["caption_generations"] = [{"status": "failed"}]
    elif kind == "bad_generations":
        bad["caption_generations"] = [None]
    elif kind == "expired":
        now[0] = 1100.
    elif kind == "finished":
        bad["status"] = "finished"
    if kind == "malformed":
        path.write_text("{partial")
    elif kind != "missing":
        write_json(path, [] if kind == "non_object" else bad)
    ready = streaming.make_caption_ready_gate()
    assert ready() is False
    write_json(path, state)
    now[:] = [1000., .26]
    assert ready() is True


def test_shared_gate_is_disabled_without_environment(monkeypatch):
    monkeypatch.delenv("EGO_CAPTION_GATE_STATE", raising=False)
    assert streaming.make_caption_ready_gate()() is True
