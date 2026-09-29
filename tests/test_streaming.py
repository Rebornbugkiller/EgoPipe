import json
import threading
import time
from concurrent.futures import Future
from dataclasses import replace

import numpy as np
import pytest

from ego_pipeline.async_executor import StreamingExecutor, _SlotRunner
from ego_pipeline.attempt_budget import new_attempt_budget
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import TaskStore, artifact
from ego_pipeline.streaming import make_task, run_lock


class SimulatedActorDeath(BaseException):
    pass


class _ImmediateRemote:
    def __init__(self, function):
        self.function = function

    def remote(self, *args):
        future = Future()
        try:
            future.set_result(self.function(*args))
        except BaseException as exc:
            future.set_exception(RuntimeError(f"Ray actor died: {exc}"))
        return future


class _FakeActor:
    def __init__(self, *args):
        self.runner = _SlotRunner(*args)
        self.run = _ImmediateRemote(self.runner.run)
        self.close = _ImmediateRemote(self.runner.close)


class _FakeActorType:
    def options(self, **kwargs):
        return self

    def remote(self, *args):
        return _FakeActor(*args)


class _FakeRay:
    def __init__(self):
        self.killed = []

    def wait(self, refs, num_returns=1, timeout=None):
        return refs[:num_returns], refs[num_returns:]

    def get(self, future):
        return future.result()

    def kill(self, actor, no_restart=True):
        self.killed.append(actor)
        actor.runner.close()


def fake_ray_executor(root, config):
    executor = StreamingExecutor(str(root), config)
    executor.ray, executor.actor_type, executor.placement = _FakeRay(), _FakeActorType(), None
    executor.local_gpus = config["streaming"]["geometry_slots"]
    return executor


def settings():
    config = load_config()
    config.update(scheduler="streaming", hand_chunk_frames=5, retry_backoff_s=0, max_retries=0)
    config["stages"]["hand_temporal"]["enabled"] = True
    return config


def sessions(tmp_path):
    source = read_sessions(generate_demo(tmp_path / "input", seconds=1))[0]
    return [replace(source, session_id=name) for name in ("slow", "fast")]


def test_fast_session_exports_before_slow_camera_and_caption_overlaps(tmp_path, monkeypatch):
    original = OperatorRunner._execute
    times, hand_order = {}, []
    mutex = threading.Lock()
    fast_exported = threading.Event()

    def observed(self, task, output):
        key = (task.session_id, task.stage)
        with mutex:
            times.setdefault(key, {})["start"] = time.monotonic()
            if task.stage == "hands":
                hand_order.append(task.session_id)
        if task.session_id == "slow" and task.stage == "camera":
            fast_exported.wait(3)
        if task.stage == "hands" and task.inputs["frame_start"] == 0:
            time.sleep(0.08)  # 首块更慢，强制乱序完成。
        if task.stage == "hand_temporal":
            starts = [float(np.load(path)["timestamps_s"][0]) for path in task.inputs["hand_paths"]]
            assert starts == sorted(starts) and len(starts) == 6
        result = original(self, task, output)
        times[key]["end"] = time.monotonic()
        if task.session_id == "fast" and task.stage == "export":
            fast_exported.set()
        return result

    monkeypatch.setattr(OperatorRunner, "_execute", observed)
    config = settings()
    result = run_pipeline(sessions(tmp_path), config, tmp_path / "out", lambda _: None)
    assert result["succeeded"] == 2 and result["failed"] == 0
    assert times[("fast", "export")]["end"] < times[("slow", "camera")]["end"]
    assert times[("slow", "caption")]["start"] < times[("slow", "camera")]["end"]
    assert set(hand_order[:4]) == {"slow", "fast"}
    assert result["peak_in_flight"] <= config["streaming"]["in_flight"]
    for value in result["sessions"].values():
        with np.load(artifact(value, "labels")) as labels:
            assert labels["features_57d"].shape == (30, 57)
            assert np.all(np.diff(labels["timestamps_s"]) > 0)


def test_successes_resume_across_scheduler_capacity_changes(tmp_path):
    source = sessions(tmp_path)
    config = settings()
    root = tmp_path / "out"
    first = run_pipeline(source, config, root, lambda _: None)
    config["streaming"].update(cpu_slots=2, in_flight=3, active_sessions=1)
    second = run_pipeline(source, config, root, lambda _: None)
    assert second["succeeded"] == 2
    assert second["cached_tasks"] == first["task_count"] == second["task_count"]
    assert {k: v["task_key"] for k, v in first["sessions"].items()} == {k: v["task_key"] for k, v in second["sessions"].items()}


def test_barrier_and_streaming_preserve_task_keys(tmp_path):
    source = sessions(tmp_path)
    config = settings()
    config["scheduler"] = "barrier"
    first = run_pipeline(source, config, tmp_path / "out", lambda _: None)
    config["scheduler"] = "streaming"
    second = run_pipeline(source, config, tmp_path / "out", lambda _: None)
    assert first["succeeded"] == second["succeeded"] == 2
    assert second["cached_tasks"] == first["task_count"] == second["task_count"]


def test_caption_error_isolated_and_successful_geometry_reused(tmp_path, monkeypatch):
    source = sessions(tmp_path)
    original = OperatorRunner._execute
    executions = []

    def fail_one(self, task, output):
        executions.append((task.session_id, task.stage))
        if task.stage == "caption" and task.session_id == "slow":
            raise ValueError("模型响应截断")
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", fail_one)
    root = tmp_path / "out"
    first = run_pipeline(source, settings(), root, lambda _: None)
    assert first["succeeded"] == 1 and first["failed"] == 1
    assert ("slow", "camera") in executions and ("slow", "hands") in executions
    executions.clear()
    second = run_pipeline(source, settings(), root, lambda _: None)
    assert second["succeeded"] == 1 and executions == [("slow", "caption")]


def test_run_directory_exclusive_lock_and_release(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="已有调度器"):
            with run_lock(tmp_path):
                pass
    with run_lock(tmp_path):
        owner = json.loads((tmp_path / "driver.lock").read_text())
        assert owner["pid"] > 0


def test_deadline_separates_not_started_and_incomplete(tmp_path, monkeypatch):
    source = sessions(tmp_path)
    original = OperatorRunner._execute

    def slow(self, task, output):
        if task.stage == "index":
            time.sleep(0.2)
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", slow)
    config = settings()
    config["streaming"].update(active_sessions=1, deadline_after_s=0.1)
    result = run_pipeline(source, config, tmp_path / "out", lambda _: None)
    assert result["succeeded"] == result["failed"] == 0
    assert result["incomplete"] == result["not_started"] == 1
    assert result["termination_reason"] == "deadline"
    time.sleep(0.25)  # local 调试线程不可抢占；真实压测另有进程硬截止。


def test_commit_before_worker_death_does_not_repeat_task(tmp_path, monkeypatch):
    calls = []

    def die_after_commit(self, task_dict, submitted_at, attempt_budget=None):
        task = Task.from_dict(task_dict)
        calls.append(task.key)
        store = TaskStore(tmp_path)
        attempt, directory = store.begin(task)
        path = directory / "value.txt"
        path.write_text("completed")
        store.commit(task, attempt, {"value": str(path)}, 0)
        raise RuntimeError("worker lost after commit")

    monkeypatch.setattr(_SlotRunner, "run", die_after_commit)
    executor = StreamingExecutor(str(tmp_path), settings())
    task = Task("session", "test", {}, {})
    try:
        executor.submit(task)
        result = executor.wait_one(1)
        assert result["status"] == "succeeded" and result["recovered_after_worker_death"]
        assert calls == [task.key]
        assert all(slot.worker is None and slot.stages == set() for slot in executor.slots)
    finally:
        executor.close()


def test_geometry_stages_share_one_pool_and_cpu_budget(tmp_path, monkeypatch):
    release = threading.Event()

    def block(self, task_dict, submitted_at, attempt_budget=None):
        release.wait(2)
        task = Task.from_dict(task_dict)
        return {"task_key": task.key, "status": "succeeded"}

    monkeypatch.setattr(_SlotRunner, "run", block)
    config = settings()
    config["streaming"].update(geometry_slots=2, cpu_budget=8)
    executor = StreamingExecutor(str(tmp_path), config)
    a = Task("one", "hands", {}, {}, resources=Resources(cpus=3, gpus=1))
    b = Task("two", "camera", {}, {}, resources=Resources(cpus=3, gpus=1))
    c = Task("three", "calibration", {}, {}, resources=Resources(cpus=1, gpus=1))
    try:
        executor.submit(a)
        executor.submit(b)
        assert executor.capacity(c) == 0
        assert executor.used_cpus == 6
        assert sum(slot.busy for slot in executor.slots) == 2
        release.set()
        executor.wait_one(2)
        assert executor.capacity(c) == 1
    finally:
        release.set()
        executor.close()


def test_export_task_key_ignores_runtime_fields_and_completion_order():
    context = {"session": {"session_id": "one"}, "fingerprints": {}, "upstream": {"hands_0": "a"},
               "hand_paths": ["first", "second"], "caption_paths": ["window"]}
    first = make_task("one", "export", context, settings(), "test")
    context.update(pending={"key"}, finished_at=123, worker_pid=42, state="running")
    second = make_task("one", "export", context, settings(), "test")
    assert first.key == second.key


def test_config_rejects_invalid_limits(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"streaming": {"cpu_slots": 0}}))
    with pytest.raises(ValueError, match="cpu_slots"):
        load_config(path)


@pytest.mark.parametrize("death_at", [2, 3])
def test_actor_and_operator_retries_share_attempt_budget(tmp_path, monkeypatch, death_at):
    calls = []

    def fail_then_die(self, task, output):
        calls.append(task.key)
        if len(calls) == death_at:
            raise SimulatedActorDeath("process exited")
        raise OSError("temporary read error")

    monkeypatch.setattr(OperatorRunner, "_execute", fail_then_die)
    config = settings()
    config["max_retries"] = 2
    executor = fake_ray_executor(tmp_path, config)
    task = Task("session", "test", {}, {})
    try:
        executor.submit(task)
        result = None
        while result is None:
            result = executor.wait_one(1)
        assert result["status"] == "failed"
        assert len(calls) == len(TaskStore(tmp_path).records()) == 3
        assert len(executor.ray.killed) == 1
        if death_at == 3:
            assert all(slot.worker is None and slot.stages == set() for slot in executor.slots)
            assert result["attempt_budget_exhausted"]
        # 手动再次提交是新一轮；旧失败保留，但不能永久耗尽整个任务。
        executor.submit(task)
        assert executor.wait_one(1)["status"] == "failed"
        assert len(calls) == len(TaskStore(tmp_path).records()) == 6
    finally:
        executor.close()


def test_committed_actor_death_discards_handle_before_next_task(tmp_path, monkeypatch):
    original = _SlotRunner.run
    seen = []

    def execute(self, task, output):
        path = output / "value.txt"
        path.write_text("done")
        return {"value": str(path)}, {}

    def commit_and_die(self, task, submitted, attempt_budget=None):
        seen.append(id(self))
        result = original(self, task, submitted, attempt_budget)
        if task["session_id"] == "first":
            raise SimulatedActorDeath("after success")
        return result

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    monkeypatch.setattr(_SlotRunner, "run", commit_and_die)
    config = settings()
    config["streaming"]["cpu_slots"] = 1
    executor = fake_ray_executor(tmp_path, config)
    try:
        executor.submit(Task("first", "test", {}, {}))
        result = executor.wait_one(1)
        assert result["status"] == "succeeded" and result["recovered_after_worker_death"]
        assert len(executor.ray.killed) == 1
        assert all(slot.worker is None and not slot.stages for slot in executor.slots)
        executor.submit(Task("second", "test", {}, {}))
        assert executor.wait_one(1)["status"] == "succeeded"
        assert seen[0] != seen[1]
    finally:
        executor.close()


def test_affinity_uses_live_snapshot_and_cache_does_not_load_models(tmp_path, monkeypatch):
    snapshots = iter([[], ["hands"], ["camera"]])

    def run(self, task, submitted, attempt_budget=None):
        return {"task_key": Task.from_dict(task).key, "status": "succeeded", "cached": True,
                "execution": {"resident_active_stages": next(snapshots)}}

    monkeypatch.setattr(_SlotRunner, "run", run)
    config = settings()
    config["streaming"]["geometry_slots"] = 1
    executor = StreamingExecutor(str(tmp_path), config)
    slot = next(slot for slot in executor.slots if slot.kind == "geometry")
    try:
        for index, expected in enumerate((set(), {"hands"}, {"camera"})):
            executor.submit(Task(f"session-{index}", "hands", {}, {}, resources=Resources(gpus=1)))
            executor.wait_one(1)
            assert slot.stages == expected
    finally:
        executor.close()


def test_preparation_failure_with_budget_is_persisted_without_nested_lock(tmp_path, monkeypatch):
    runner = OperatorRunner(str(tmp_path), settings())
    original = runner.store.lookup
    calls = []

    def fail_lookup_once(key, *args, **kwargs):
        calls.append(key)
        if len(calls) == 1:
            raise ValueError("invalid preparation metadata")
        return original(key, *args, **kwargs)

    monkeypatch.setattr(runner.store, "lookup", fail_lookup_once)
    task = Task("session", "test", {}, {})
    result = runner.run(task.to_dict(), attempt_budget=new_attempt_budget(runner.store, task, 1))
    assert result["status"] == "failed" and "persistence_error" not in result
    assert len(runner.store.records()) == 1


def test_fast_caption_does_not_reset_geometry_stage_rotation(tmp_path, monkeypatch):
    """GPU任务较慢时，多次CPU/caption完成不能把待处理的手任务挤回队尾。"""
    import ego_pipeline.streaming as streaming

    geometry_submissions = []

    class ControlledExecutor:
        # 使用真实算子及产物，但由测试控制完成事件顺序，不依赖线程调度时机。
        def __init__(self, root, config):
            self.runner = OperatorRunner(root, config)
            self.pending = []

        def capacity(self, task=None):
            if task is None:
                return 8 - len(self.pending)
            kind = StreamingExecutor.kind(task)
            count = sum(StreamingExecutor.kind(old) == kind for old, _ in self.pending)
            return max(0, {"geometry": 1, "caption": 2, "cpu": 4}[kind] - count)

        def submit(self, task):
            if task.resources.gpus:
                geometry_submissions.append((task.session_id, task.stage))
            self.pending.append((task, self.runner.run(task.to_dict())))
            return task.key

        def wait_one(self, timeout_s=None):
            if not self.pending:
                return None
            # CPU索引和caption比GPU先返回，模拟两者持续插入完成事件。
            order = {"index": 0, "caption": 1}
            chosen = min(range(len(self.pending)), key=lambda i: order.get(self.pending[i][0].stage, 2))
            return self.pending.pop(chosen)[1]

        def close(self):
            self.runner.close()

    monkeypatch.setattr(streaming, "make_executor", ControlledExecutor)
    config = settings()
    config["streaming"].update(geometry_slots=1, active_sessions=2)
    for stage in ("calibration", "camera", "hands"):
        config["stages"][stage]["resources"]["gpus"] = 1
    result = run_pipeline(sessions(tmp_path), config, tmp_path / "out", lambda _: None)
    assert result["succeeded"] == 2
    assert [stage for _, stage in geometry_submissions[:3]] == ["calibration", "camera", "hands"]
