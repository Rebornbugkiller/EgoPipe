"""本地顺序执行与 Ray 常驻 Actor / Data 批处理执行。"""

from __future__ import annotations

import json
import math
from collections import deque
from typing import Any

from .contracts import Task, canonical_json
from .store import TaskStore


class _AsyncAPI:
    def _asynchronous(self):
        from .async_executor import StreamingExecutor

        if not hasattr(self, "_async"):
            self._async = StreamingExecutor(self.root, self.config)
        return self._async

    def submit(self, task: Task) -> str:
        return self._asynchronous().submit(task)

    def wait_one(self, timeout_s: float | None = None) -> dict[str, Any] | None:
        return self._asynchronous().wait_one(timeout_s)

    def capacity(self, task: Task | None = None) -> int:
        return self._asynchronous().capacity(task)

    def mark_ready(self, task: Task) -> None:
        self._asynchronous().mark_ready(task)


class LocalExecutor(_AsyncAPI):
    def __init__(self, root: str, config: dict[str, Any]):
        from .operators import OperatorRunner

        self.root, self.config = root, config
        self.runner = OperatorRunner(root, config)

    def map(self, tasks: list[Task]) -> list[dict[str, Any]]:
        return [self.runner.run(task.to_dict()) for task in tasks]

    def close(self) -> None:
        if hasattr(self, "_async"):
            self._async.close()
        self.runner.close()


class _ActorRunner:
    def __init__(self, root: str, config: dict[str, Any]):
        from .operators import OperatorRunner

        self.runner = OperatorRunner(root, config)

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        return self.runner.run(task)


class _DataRunner(_ActorRunner):
    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        return {
            "result_json": [canonical_json(self.run(json.loads(str(item)))) for item in batch["task_json"]]
        }


class RayExecutor(_AsyncAPI):
    def __init__(self, root: str, config: dict[str, Any]):
        try:
            import ray
            import ray.data  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Ray 未安装；运行 pip install 'ego-data-pipeline[ray]' 或 uv sync --extra ray"
            ) from exc
        self.ray = ray
        self.root, self.config = root, config
        self.owns_ray = not ray.is_initialized()
        if self.owns_ray:
            options = {"address": config.get("ray_address"), "ignore_reinit_error": True}
            if config.get("ray_address") is None:
                options["include_dashboard"] = False
                if config.get("ray_temp_dir"):
                    options["_temp_dir"] = config["ray_temp_dir"]
                if config.get("ray_num_cpus"):
                    options["num_cpus"] = config["ray_num_cpus"]
                if config.get("ray_object_store_gb"):
                    options["object_store_memory"] = int(config["ray_object_store_gb"] * 1024**3)
            ray.init(**options)

    def _concurrency(self, task: Task, count: int) -> int:
        nodes = [node for node in self.ray.nodes() if node.get("Alive")]
        slots = 0
        memory_bytes = task.resources.memory_gb * 1024**3
        for node in nodes:
            capacity = node.get("Resources", {})
            limits = [math.floor(capacity.get("CPU", 0) / task.resources.cpus)]
            if task.resources.gpus:
                limits.append(math.floor(capacity.get("GPU", 0) / task.resources.gpus))
            if memory_bytes:
                limits.append(math.floor(capacity.get("memory", 0) / memory_bytes))
            slots += max(0, min(limits))
        size = min(count, self.config["max_in_flight"], slots)
        if task.stage in {"caption_plan", "caption", "caption_export"}:
            size = min(size, self.config["streaming"]["caption_slots"])
        if size < 1:
            raise RuntimeError(
                f"没有存活 Ray 节点能同时容纳 {task.stage} 的 CPU/GPU/内存需求：{task.resources}"
            )
        return size

    def _failed(self, task: Task, error: Exception) -> dict[str, Any]:
        try:
            return TaskStore(self.root).record_failure(task, error)
        except Exception as exc:
            return {
                "task_key": task.key,
                "session_id": task.session_id,
                "stage": task.stage,
                "status": "failed",
                "cached": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "persistence_error": f"无法打开任务账本：{type(exc).__name__}: {exc}",
            }

    def map(self, tasks: list[Task]) -> list[dict[str, Any]]:
        if not tasks:
            return []
        first = tasks[0]
        if any(t.resources != first.resources or t.stage != first.stage for t in tasks):
            raise ValueError("一次执行必须具有相同算子与资源声明")
        try:
            size = self._concurrency(first, len(tasks))
        except Exception as exc:
            return [self._failed(task, exc) for task in tasks]
        options = {
            "num_cpus": first.resources.cpus,
            "num_gpus": first.resources.gpus,
            "memory": int(first.resources.memory_gb * 1024**3),
        }
        if first.stage in {"hands", "caption_plan", "caption", "caption_export"}:
            from ray.data import ActorPoolStrategy

            try:
                dataset = self.ray.data.from_items(
                    [{"task_json": canonical_json(task.to_dict())} for task in tasks],
                    override_num_blocks=min(len(tasks), size * 4),
                )
                output = dataset.map_batches(
                    _DataRunner,
                    fn_constructor_args=(self.root, self.config),
                    batch_size=1,
                    batch_format="numpy",
                    compute=ActorPoolStrategy(size=size),
                    max_restarts=self.config["max_retries"],
                    max_task_retries=self.config["max_retries"],
                    **options,
                )
                results = [json.loads(row["result_json"]) for row in output.take_all()]
                by_key = {result["task_key"]: result for result in results}
                return [by_key[task.key] for task in tasks]
            except Exception:
                # Data 中一个进程持续崩溃会终止整批迭代。只进行一次按任务恢复，
                # 已提交任务通过账本复用，剩余任务各自耗尽重试也不取消其他任务。
                return self._map_actors(tasks, size, options)
        return self._map_actors(tasks, size, options)

    def _map_actors(self, tasks: list[Task], size: int, options: dict[str, Any]) -> list[dict[str, Any]]:
        # 有状态的轨迹任务每次交给一个 Actor，任务内部不分帧分发。
        try:
            actor_type = self.ray.remote(_ActorRunner).options(
                max_restarts=self.config["max_retries"],
                max_task_retries=self.config["max_retries"],
                **options,
            )
        except Exception as exc:
            return [self._failed(task, exc) for task in tasks]
        actors = []
        pending: dict[Any, tuple[int, Any]] = {}
        results: list[Any] = [None] * len(tasks)
        remaining = deque(range(len(tasks)))

        def discard(actor: Any) -> None:
            if actor is not None:
                try:
                    self.ray.kill(actor, no_restart=True)
                except Exception:
                    pass  # 节点已离线时清理失败不能覆盖任务结果。

        def submit(actor: Any = None) -> None:
            while remaining:
                i = remaining.popleft()
                try:
                    if actor is None:
                        actor = actor_type.remote(self.root, self.config)
                        actors.append(actor)
                    pending[actor.run.remote(tasks[i].to_dict())] = (i, actor)
                    return
                except Exception as exc:
                    results[i] = self._failed(tasks[i], exc)
                    discard(actor)
                    actor = None

        try:
            for _ in range(size):
                submit()
            while pending:
                try:
                    ready, _ = self.ray.wait(list(pending), num_returns=1)
                except Exception as exc:
                    for i, _ in pending.values():
                        results[i] = self._failed(tasks[i], exc)
                    for i in remaining:
                        results[i] = self._failed(tasks[i], exc)
                    return results
                ref = ready[0]
                i, actor = pending.pop(ref)
                try:
                    results[i] = self.ray.get(ref)
                except Exception as exc:
                    results[i] = self._failed(tasks[i], exc)
                    discard(actor)
                    actor = None
                submit(actor)
            return results
        finally:
            for actor in actors:
                discard(actor)

    def close(self) -> None:
        if hasattr(self, "_async"):
            self._async.close()
        if self.owns_ray:
            self.ray.shutdown()


def make_executor(root: str, config: dict[str, Any]) -> LocalExecutor | RayExecutor:
    if config.get("scheduler") == "streaming":
        from .async_executor import StreamingExecutor

        return StreamingExecutor(root, config)
    return RayExecutor(root, config) if config["executor"] == "ray" else LocalExecutor(root, config)
