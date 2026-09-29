"""持久化、Actor 退出和资源调度的故障注入。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task
from ego_pipeline.executor import RayExecutor
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.store import TaskStore, artifact


class CountingRunner(OperatorRunner):
    def __init__(self, root, *, failures=0):
        super().__init__(str(root), {**load_config(), "retry_backoff_s": 0, "lock_timeout_s": 0.1})
        self.calls = 0
        self.failures = failures

    def _execute(self, task, output):
        self.calls += 1
        if self.calls <= self.failures:
            raise OSError("推理阶段瞬时错误")
        path = output / "data.txt"
        path.write_text(task.session_id)
        return {"data": str(path)}, {}


def make_task(name="sample", stage="camera", **resources):
    return Task(name, stage, {}, {}, resources=Resources(**resources))


@pytest.mark.parametrize("operation", ["lock", "lookup", "begin"])
def test_persistence_entrypoint_retries_before_executing_model(tmp_path, monkeypatch, operation):
    runner = CountingRunner(tmp_path)
    original = getattr(runner.store, operation)
    calls = 0

    def flaky(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("模拟瞬时 EFS 入口错误")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.store, operation, flaky)
    result = runner.run(make_task().to_dict())
    assert result["status"] == "succeeded"
    assert runner.calls == 1
    assert calls == 2


def test_lookup_io_error_does_not_turn_cache_into_miss(tmp_path, monkeypatch):
    from ego_pipeline import store

    runner = CountingRunner(tmp_path)
    task = make_task()
    runner.run(task.to_dict())
    original = store.file_digest
    calls = 0

    def flaky(path):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("EFS hash read 暂时失败")
        return original(path)

    monkeypatch.setattr(store, "file_digest", flaky)
    result = runner.run(task.to_dict())
    assert result["cached"] is True
    assert runner.calls == 1


def test_failed_logging_does_not_escape_retry(tmp_path, monkeypatch):
    runner = CountingRunner(tmp_path, failures=1)
    original = runner.store.fail
    calls = 0

    def flaky(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("写失败日志暂时出错")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.store, "fail", flaky)
    result = runner.run(make_task().to_dict())
    assert result["status"] == "succeeded"
    assert runner.calls == 2
    assert sorted(record["status"] for record in TaskStore(tmp_path).records()) == ["failed", "succeeded"]


@pytest.mark.parametrize("mirror", ["state.json", "latest.json", "success.json"])
def test_committed_success_is_not_reexecuted_after_metadata_error(tmp_path, monkeypatch, mirror):
    from ego_pipeline import store

    runner = CountingRunner(tmp_path)
    original = store.write_json

    def failing_mirror(path, value):
        if Path(path).name == mirror and value.get("status") == "succeeded":
            if mirror == "success.json":
                original(path, value)  # 提交点已 rename，再模拟目录 fsync 报错。
            raise OSError("提交后的镜像/目录 IO 失败")
        return original(path, value)

    monkeypatch.setattr(store, "write_json", failing_mirror)
    task = make_task()
    result = runner.run(task.to_dict())
    assert result["status"] == "succeeded"
    assert "persistence_warning" in result
    assert runner.calls == 1
    assert runner.run(task.to_dict())["cached"] is True
    assert runner.calls == 1
    assert TaskStore(tmp_path).records()[0]["status"] == "succeeded"


def test_persistent_io_failure_returns_failure_and_allows_next_task(tmp_path, monkeypatch):
    runner = CountingRunner(tmp_path)
    original = runner.store.begin

    def fail_one_session(task):
        if task.session_id == "bad":
            raise OSError("该任务的 EFS 目录持续不可写")
        return original(task)

    monkeypatch.setattr(runner.store, "begin", fail_one_session)
    bad = runner.run(make_task("bad").to_dict())
    good = runner.run(make_task("good").to_dict())
    assert bad["status"] == "failed" and "persistence_error" in bad
    assert good["status"] == "succeeded"
    assert runner.calls == 1


def test_exhausted_model_attempts_have_durable_failure(tmp_path):
    runner = CountingRunner(tmp_path, failures=9)
    result = runner.run(make_task().to_dict())
    assert result["status"] == "failed"
    assert runner.calls == 3
    records = TaskStore(tmp_path).records()
    assert len(records) == 3
    assert all(record["status"] == "failed" for record in records)


def test_malformed_success_artifact_map_is_cache_miss(tmp_path):
    store = TaskStore(tmp_path)
    task = make_task()
    directory = store.directory(task.key)
    directory.mkdir(parents=True)
    (directory / "success.json").write_text(
        json.dumps(
            {
                "task_key": task.key,
                "status": "succeeded",
                "artifacts": [],
            }
        )
    )
    assert store.lookup(task.key) is None


def executor_without_ray(root, nodes):
    executor = RayExecutor.__new__(RayExecutor)
    executor.root = str(root)
    executor.config = {**load_config(), "max_in_flight": 16, "max_retries": 0, "retry_backoff_s": 0}
    executor.ray = SimpleNamespace(nodes=lambda: nodes)
    return executor


def node(cpus=16, gpus=8, memory_gb=32, alive=True):
    return {"Alive": alive, "Resources": {"CPU": cpus, "GPU": gpus, "memory": memory_gb * 1024**3}}


def test_concurrency_respects_per_node_memory_and_combined_resources(tmp_path):
    executor = executor_without_ray(tmp_path, [node(), node(), node(memory_gb=1000, alive=False)])
    assert executor._concurrency(make_task(gpus=1, memory_gb=8), 100) == 8
    assert executor._concurrency(make_task(cpus=10, gpus=1, memory_gb=1), 100) == 2
    with pytest.raises(RuntimeError, match="没有存活 Ray 节点"):
        executor._concurrency(make_task(gpus=9), 100)
    with pytest.raises(RuntimeError, match="没有存活 Ray 节点"):
        executor._concurrency(make_task(memory_gb=40), 100)


def test_impossible_resources_are_durable_task_failures(tmp_path):
    executor = executor_without_ray(tmp_path, [node(memory_gb=1)])
    results = executor.map([make_task("a", memory_gb=2), make_task("b", memory_gb=2)])
    assert [result["status"] for result in results] == ["failed", "failed"]
    assert len(TaskStore(tmp_path).records()) == 2


class FakeRay:
    """只模拟 Actor 死亡事件；正常任务仍走真实 OperatorRunner 和持久化。"""

    def __init__(self, runner, *, data_failure=False):
        self.runner = runner
        self.created = 0
        self.killed = []
        self.data_failure = data_failure
        self.data = SimpleNamespace(from_items=self.from_items)

    def nodes(self):
        return [node(cpus=2, gpus=0)]

    def remote(self, cls):
        outer = self

        class ActorType:
            def options(self, **kwargs):
                return self

            def remote(self, root, config):
                outer.created += 1
                return SimpleNamespace(run=SimpleNamespace(remote=lambda data: json.dumps(data)))

        return ActorType()

    def wait(self, refs, num_returns):
        return refs[:num_returns], refs[num_returns:]

    def get(self, ref):
        data = json.loads(ref)
        if data["session_id"] == "bad":
            raise RuntimeError("模拟 Actor 多次死亡，Ray 已耗尽重试")
        return self.runner.run(data)

    def kill(self, actor, no_restart):
        self.killed.append(actor)

    def from_items(self, items, **kwargs):
        outer = self

        class Dataset:
            def map_batches(self, *args, **kwargs):
                return self

            def take_all(self):
                assert outer.data_failure
                # 批处理在一个任务成功提交后失败，恢复不能重新计算成功任务。
                outer.runner.run(json.loads(items[0]["task_json"]))
                raise RuntimeError("Data 批次中某个 Actor 持续退出")

        return Dataset()


def test_actor_exhaustion_does_not_cancel_other_tasks(tmp_path):
    runner = CountingRunner(tmp_path)
    executor = executor_without_ray(tmp_path, [])
    executor.ray = FakeRay(runner)
    tasks = [make_task("bad"), make_task("good1"), make_task("good2")]
    results = executor.map(tasks)
    assert [result["status"] for result in results] == ["failed", "succeeded", "succeeded"]
    assert runner.calls == 2
    assert executor.ray.created == 3  # 坏 Actor 后新建一个，继续队列。
    assert len(TaskStore(tmp_path).records()) == 3


def test_data_failure_recovers_individually_and_reuses_committed_results(tmp_path):
    pytest.importorskip("ray.data")
    runner = CountingRunner(tmp_path)
    executor = executor_without_ray(tmp_path, [])
    executor.ray = FakeRay(runner, data_failure=True)
    tasks = [
        make_task("good1", stage="hands"),
        make_task("bad", stage="hands"),
        make_task("good2", stage="hands"),
    ]
    results = executor.map(tasks)
    assert [result["status"] for result in results] == ["succeeded", "failed", "succeeded"]
    assert results[0]["cached"] is True
    assert runner.calls == 2
    assert Path(artifact(results[2], "data")).read_text() == "good2"


@pytest.mark.skipif(
    os.environ.get("EGO_RUN_RAY_TESTS") != "1", reason="用 EGO_RUN_RAY_TESTS=1 启用本机 Ray 进程测试"
)
def test_real_ray_actor_death_and_data_recovery(tmp_path, monkeypatch):
    ray = pytest.importorskip("ray")
    from ego_pipeline import executor as module

    class CrashRunner(OperatorRunner):
        def __init__(self, root):
            super().__init__(str(root), {**load_config(), "max_retries": 0, "retry_backoff_s": 0})

        def _execute(self, task, output):
            if task.session_id == "bad":
                os._exit(19)
            path = output / "data.txt"
            path.write_text(task.session_id)
            return {"data": str(path)}, {}

    class CrashActor:
        def __init__(self, root, config):
            self.runner = CrashRunner(root)

        def run(self, task):
            return self.runner.run(task)

        def __call__(self, batch):
            return {
                "result_json": [json.dumps(self.run(json.loads(str(item)))) for item in batch["task_json"]]
            }

    monkeypatch.setattr(module, "_ActorRunner", CrashActor)
    monkeypatch.setattr(module, "_DataRunner", CrashActor)
    owns_ray = not ray.is_initialized()
    if owns_ray:
        project = Path(__file__).resolve().parents[1]
        ray.init(
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=100 * 1024**2,
            runtime_env={
                "env_vars": {"PYTHONPATH": os.pathsep.join([str(project / "src"), str(project / "tests")])}
            },
        )
    try:
        config = {**load_config(), "max_retries": 0, "max_in_flight": 2, "retry_backoff_s": 0}
        for stage in ("camera", "hands"):
            executor = RayExecutor(str(tmp_path / stage), config)
            tasks = [
                make_task("bad", stage=stage, memory_gb=0.05),
                make_task("good1", stage=stage, memory_gb=0.05),
                make_task("good2", stage=stage, memory_gb=0.05),
            ]
            results = executor.map(tasks)
            assert [result["status"] for result in results] == ["failed", "succeeded", "succeeded"]
            assert Path(artifact(results[-1], "data")).read_text() == "good2"
            if stage == "hands":

                def forbid_fallback(*args, **kwargs):
                    raise AssertionError("正常 Ray Data 执行不应进入恢复路径")

                monkeypatch.setattr(executor, "_map_actors", forbid_fallback)
                clean_results = executor.map([make_task("clean", stage=stage, memory_gb=0.05)])
                assert clean_results[0]["status"] == "succeeded"
    finally:
        if owns_ray:
            ray.shutdown()
