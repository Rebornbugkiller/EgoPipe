"""单机有界异步工作槽：三个几何阶段共用 GPU 池。"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .attempt_budget import exhausted_result, new_attempt_budget, remaining_attempts
from .contracts import Task
from .scheduling_limits import in_flight_room, split_in_flight
from .store import TaskStore


class _SlotRunner:
    def __init__(self, root: str, config: dict[str, Any], slot_id: str):
        from .operators import OperatorRunner

        config = deepcopy(config)
        policy = config.setdefault("resident_policy", {})
        policy["runtime_dir"] = str(Path(root) / "runtime" / str(config.get("cluster", {}).get("node_id") or "") / slot_id)
        self.runner = OperatorRunner(root, config)

    def run(self, task: dict[str, Any], submitted_at: float,
            attempt_budget: dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.time()
        result = self.runner.run(task, attempt_budget=attempt_budget)
        return {
            **result,
            "execution": {
                "submitted_at": submitted_at,
                "worker_started_at": started,
                "worker_finished_at": time.time(),
                "queue_wait_s": max(0, started - submitted_at),
                "worker_pid": os.getpid(),
                "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if task.get("resources", {}).get("gpus", 0) else [],
                "resident_active_stages": self.runner.resident_stages(),
            },
        }

    def preload(self, stages: list[str]) -> dict[str, Any]:
        return self.runner.preload(stages)

    def close(self) -> None:
        self.runner.close()


@dataclass
class _Slot:
    name: str
    kind: str
    worker: Any = None
    pool: ThreadPoolExecutor | None = None
    active: dict[str, str] = field(default_factory=dict)
    generation: int = 0

    @property
    def busy(self) -> bool:
        return bool(self.active)
    stages: set[str] = field(default_factory=set)


class StreamingExecutor:
    """submit 不隐藏排队；capacity 为零时，调度器保留就绪任务。"""

    def __init__(self, root: str, config: dict[str, Any]):
        self.root, self.config = root, config
        self.options = config["streaming"]
        self.store = TaskStore(root)
        self.pending: dict[Any, tuple[Task, _Slot, int, float, int]] = {}
        self.ready_at: dict[str, float] = {}
        self.ready_tasks: dict[str, Task] = {}
        self.attempt_budgets: dict[str, dict[str, Any]] = {}
        self.slots = [
            _Slot(f"{kind}-{i}", kind)
            for kind, count in (
                ("geometry", self.options["geometry_slots"]),
                ("cpu", self.options["cpu_slots"]),
            )
            for i in range(count)
        ]
        self.closed = False
        self.ray = None
        self.owns_ray = False
        self.events = Path(root) / "runtime" / str(config.get("cluster", {}).get("node_id") or "") / "executor-events.jsonl"
        self.events.parent.mkdir(parents=True, exist_ok=True)
        if config["executor"] == "ray":
            import ray
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            self.ray = ray
            self.owns_ray = not ray.is_initialized()
            if self.owns_ray:
                kwargs: dict[str, Any] = {
                    "address": config.get("ray_address"), "ignore_reinit_error": True,
                }
                if config.get("ray_address") is None:
                    kwargs.update(include_dashboard=False, num_cpus=self.options["cpu_budget"])
                    if any(stage.get("resources", {}).get("gpus", 0) for stage in config["stages"].values()):
                        kwargs["num_gpus"] = self.options["geometry_slots"]
                    if config.get("ray_temp_dir"):
                        kwargs["_temp_dir"] = config["ray_temp_dir"]
                    if config.get("ray_object_store_gb"):
                        kwargs["object_store_memory"] = int(config["ray_object_store_gb"] * 1024**3)
                ray.init(**kwargs)
            node_id = ray.get_runtime_context().get_node_id()
            self.placement = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            local = next(n for n in ray.nodes() if n["NodeID"] == node_id)
            self.local_gpus = int(local.get("Resources", {}).get("GPU", 0))
            self.actor_type = ray.remote(_SlotRunner)

    def _event(self, event: str, **values: Any) -> None:
        with self.events.open("a") as stream:
            stream.write(json.dumps({"time": time.time(), "event": event, **values}) + "\n")

    @staticmethod
    def kind(task: Task) -> str:
        return "geometry" if task.resources.gpus else "cpu"

    @property
    def used_cpus(self) -> float:
        shared = self.config.get("geometry", {}).get("shared_crop_cpus", 0)
        counts = {}
        for task, slot, *_ in self.pending.values():
            if task.stage == "hands" and slot.kind == "geometry":
                counts[slot.name] = counts.get(slot.name, 0) + 1
        return (sum(task.resources.cpus for task, *_ in self.pending.values())
                - shared * sum(max(0, count - 1) for count in counts.values()))

    def _cpu_fits(self, slot: _Slot, task: Task) -> bool:
        shared = self.config.get("geometry", {}).get("shared_crop_cpus", 0)
        increment = task.resources.cpus
        if task.stage == "hands" and slot.kind == "geometry" and set(slot.active.values()) == {"hands"}:
            increment -= shared
        return self.used_cpus + increment <= self.options["cpu_budget"] - self.options["fingerprint_slots"]

    def capacity(self, task: Task | None = None) -> int:
        if self.closed:
            return 0
        tasks = [entry[0] for entry in self.pending.values()]
        if task is None:
            if split_in_flight(self.options):
                return sum(min(in_flight_room(self.options, tasks, kind),
                               sum(self._room(s, None) for s in self.slots if s.kind == kind))
                           for kind in ("cpu", "geometry"))
            return min(in_flight_room(self.options, tasks, "cpu"),
                       sum(self._room(slot, None) for slot in self.slots))
        if task.resources.gpus > 1:
            raise ValueError("单个几何任务最多使用一张 GPU")
        if task.resources.cpus > self.options["cpu_budget"] - self.options["fingerprint_slots"]:
            raise ValueError("任务 CPU 需求超过扣除指纹线程后的预算")
        kind = self.kind(task)
        available = in_flight_room(self.options, tasks, kind)
        if kind == "geometry" and self.ray is not None and self.local_gpus != self.options["geometry_slots"]:
            raise ValueError("本机 Ray GPU 数必须等于 geometry_slots；geometry_slots 表示物理卡槽数")
        return max(0, min(available, sum(self._room(s, task) for s in self._stage_slots(task.stage, kind)
                                         if self._cpu_fits(s, task))))

    def _stage_slots(self, stage: str, kind: str) -> list[_Slot]:
        """限制轻阶段在哪些共享槽加载；这些槽仍可执行其他几何任务。"""
        slots = [slot for slot in self.slots if slot.kind == kind]
        if kind == "geometry":
            limit = self.options.get("geometry_stage_slots", {}).get(stage, len(slots))
            slots = slots[:limit]
        return slots

    def _room(self, slot: _Slot, task: Task | None) -> int:
        if task is not None and task.stage == "hands" and slot.name in self._draining_slots():
            return 0
        if not slot.active:
            return 1
        cooperative = self.config.get("resident_policy", {}).get("cooperative_feed", False)
        if (cooperative and slot.kind == "geometry" and set(slot.active.values()) == {"hands"}
                and (task is None or task.stage == "hands")):
            return max(0, 2 - len(slot.active))
        return 0

    def _draining_slots(self) -> set[str]:
        """独占阶段等待时暂缓向至多两个槽补手任务，保证它们能排到空槽。"""
        if not self.config.get("resident_policy", {}).get("cooperative_feed", False):
            return set()
        reserved = set()
        waiting = sorted((task for task in self.ready_tasks.values()
                          if task.resources.gpus and task.stage != "hands"),
                         key=lambda task: self.ready_at[task.key])
        for task in waiting:
            candidates = [slot for slot in self._stage_slots(task.stage, "geometry")
                          if slot.name not in reserved and
                          (not slot.active or set(slot.active.values()) == {"hands"})]
            if candidates:
                slot = min(candidates, key=lambda s: (len(s.active), task.stage not in s.stages, s.name))
                reserved.add(slot.name)
            if len(reserved) >= 2:
                break
        return reserved

    def preload(self, stages: list[str] | None = None) -> list[Any]:
        """异步启动所有几何工作槽；调用者在统一预热预算内等待完成。"""
        refs = []
        for slot in self.slots:
            if slot.kind != "geometry":
                continue
            requested = [stage for stage in (stages or ["calibration", "camera", "hands"])
                         if slot in self._stage_slots(stage, "geometry")]
            if not requested:
                continue
            self._start_worker(slot)
            if self.ray is not None:
                refs.append(slot.worker.preload.remote(requested))
            else:
                refs.append(slot.pool.submit(slot.worker.preload, requested))
        return refs

    def _start_worker(self, slot: _Slot) -> None:
        if slot.worker is not None:
            return
        if self.ray is not None:
            # CPU 由本执行器按运行任务计数，而不是每个空闲常驻 Actor 预留。
            # 每个物理卡槽由一个 Actor 独占；双请求共享该 Actor 的 GPU。
            slot.worker = self.actor_type.options(
                num_cpus=0, num_gpus=1 if slot.kind == "geometry" else 0,
                max_restarts=0, max_task_retries=0,
                max_concurrency=2 if slot.kind == "geometry" and self.config.get("resident_policy", {}).get("cooperative_feed") else 1,
                scheduling_strategy=self.placement,
            ).remote(self.root, self.config, slot.name)
        else:
            slot.worker = _SlotRunner(self.root, self.config, slot.name)
            slot.pool = ThreadPoolExecutor(max_workers=2 if slot.kind == "geometry" and self.config.get("resident_policy", {}).get("cooperative_feed") else 1, thread_name_prefix=slot.name)
        self._event("slot_started", slot=slot.name, kind=slot.kind)

    def _kill_actor(self, slot: _Slot) -> None:
        if slot.worker is not None:
            try:
                self.ray.kill(slot.worker, no_restart=True)
            except Exception as exc:
                self._event("actor_cleanup_error", slot=slot.name, error_type=type(exc).__name__, error=str(exc))
            slot.worker = None
        slot.stages.clear()
        slot.generation += 1

    def _discard_worker(self, slot: _Slot) -> None:
        if self.ray is not None:
            self._kill_actor(slot)
        else:
            if slot.worker is not None:
                slot.worker.close()
                slot.worker = None
            if slot.pool is not None:
                slot.pool.shutdown(wait=True, cancel_futures=True)
                slot.pool = None
            slot.stages.clear()
            slot.generation += 1

    def _dispatch(self, task: Task, slot: _Slot, retries: int, submitted: float) -> None:
        self._start_worker(slot)
        slot.active[task.key] = task.stage
        budget = self.attempt_budgets[task.key]
        if self.ray is not None:
            ref = slot.worker.run.remote(task.to_dict(), submitted, budget)
        else:
            assert slot.pool is not None
            ref = slot.pool.submit(slot.worker.run, task.to_dict(), submitted, budget)
        self.pending[ref] = (task, slot, retries, submitted, slot.generation)

    def submit(self, task: Task) -> str:
        if any(old.key == task.key for old, *_ in self.pending.values()):
            raise ValueError(f"任务已在执行：{task.key}")
        if not self.capacity(task):
            raise RuntimeError("执行槽已满；请先消费 wait_one 完成事件")
        eligible = self._stage_slots(task.stage, self.kind(task))
        slots = [s for s in eligible if self._room(s, task) and self._cpu_fits(s, task)]
        slot = min(slots, key=lambda s: (len(s.active), task.stage not in s.stages, len(s.stages), s.name))
        submitted = time.time()
        self.attempt_budgets[task.key] = new_attempt_budget(self.store, task, self.config["max_retries"] + 1)
        ready_at = self.ready_at.pop(task.key, submitted)
        self.ready_tasks.pop(task.key, None)
        self._dispatch(task, slot, 0, submitted)
        self._event("submitted", task_key=task.key, session_id=task.session_id, stage=task.stage,
                    slot=slot.name, in_flight=len(self.pending), cpu_reserved=self.used_cpus,
                    eligible_slots=[s.name for s in eligible], resident_reuse_expected=task.stage in slot.stages,
                    ready_at=ready_at, scheduler_wait_s=max(0, submitted - ready_at))
        return task.key

    def mark_ready(self, task: Task) -> None:
        if task.key not in self.ready_at:
            self._event("ready", task_key=task.key, session_id=task.session_id, stage=task.stage)
        self.ready_at.setdefault(task.key, time.time())
        self.ready_tasks[task.key] = task

    def forget_ready_session(self, session_id: str) -> None:
        for key, task in list(self.ready_tasks.items()):
            if task.session_id == session_id:
                self.ready_tasks.pop(key)
                self.ready_at.pop(key, None)

    def wait_one(self, timeout_s: float | None = None) -> dict[str, Any] | None:
        if not self.pending:
            return None
        if self.ray is not None:
            ready, _ = self.ray.wait(list(self.pending), num_returns=1, timeout=timeout_s)
        else:
            done, _ = wait(self.pending, timeout=timeout_s, return_when=FIRST_COMPLETED)
            ready = list(done)[:1]
        if not ready:
            return None
        ref = ready[0]
        task, slot, retries, submitted, generation = self.pending.pop(ref)
        slot.active.pop(task.key, None)
        try:
            result = self.ray.get(ref) if self.ray is not None else ref.result()
        except Exception as exc:
            # 成功提交后死亡和最终失败也必须丢掉句柄，下一任务从新 Worker 开始。
            if slot.generation == generation:
                self._discard_worker(slot)
            # 如果 Worker 在 success.json 提交后死亡，不能再次执行模型。
            try:
                existing = self.store.lookup(task.key)
                rejected = self.store.lookup_rejection(task.key) if not existing else None
            except OSError:
                existing = None
                rejected = None
            if existing:
                result = {**existing, "cached": True, "recovered_after_worker_death": True}
            elif rejected:
                result = {**rejected, 'recovered_after_worker_death': True}
            elif (self.ray is not None and retries < self.config["max_retries"]
                  and remaining_attempts(self.store, task, self.attempt_budgets[task.key]) > 0):
                self._event("worker_restarted", slot=slot.name, task_key=task.key, retry=retries + 1)
                self._dispatch(task, slot, retries + 1, submitted)
                return None
            else:
                budget = self.attempt_budgets[task.key]
                if remaining_attempts(self.store, task, budget) == 0:
                    with self.store.lock(task.key, self.config["lock_timeout_s"]):
                        result = exhausted_result(self.store, task, budget, exc)
                else:
                    result = self.store.record_failure(task, exc)
        # Worker 返回即时快照。缓存命中和已经被显存驱逐的阶段不能被标成热模型。
        if generation == slot.generation:
            slot.stages = set(result.get("execution", {}).get("resident_active_stages", []))
        self.attempt_budgets.pop(task.key, None)
        self._event("completed", task_key=task.key, stage=task.stage, slot=slot.name,
                    status=result.get("status"), cached=bool(result.get("cached")),
                    execution=result.get("execution"))
        return result

    def map(self, tasks: list[Task]) -> list[dict[str, Any]]:
        remaining = deque(tasks)
        results: dict[str, dict[str, Any]] = {}
        while remaining or self.pending:
            for _ in range(len(remaining)):
                task = remaining.popleft()
                if self.capacity(task):
                    self.submit(task)
                else:
                    remaining.append(task)
            result = self.wait_one(0.2)
            if result is not None:
                results[result["task_key"]] = result
        return [results[t.key] for t in tasks]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        # Ray close() 也可能排在慢任务后面；最多等十秒，然后只结束自有 Actor。
        refs = []
        for slot in self.slots:
            if slot.worker is not None and self.ray is not None:
                if slot.busy:
                    # 截止时不把 close 排在长推理后面；bridge 的 owner watcher
                    # 会核对 Actor 身份并结束该服务进程组。
                    self._kill_actor(slot)
                else:
                    try:
                        refs.append(slot.worker.close.remote())
                    except Exception:
                        self._kill_actor(slot)
            elif slot.worker is not None:
                slot.worker.close()
                assert slot.pool is not None
                slot.pool.shutdown(wait=not slot.busy, cancel_futures=True)
        if self.ray is not None:
            if refs:
                try:
                    self.ray.wait(refs, num_returns=len(refs), timeout=10)
                except Exception as exc:
                    self._event("cleanup_wait_error", error_type=type(exc).__name__, error=str(exc))
            for slot in self.slots:
                if slot.worker is not None:
                    self._kill_actor(slot)
            if self.owns_ray:
                self.ray.shutdown()
        self._event("closed", incomplete_tasks=[task.key for task, *_ in self.pending.values()])
        self.pending.clear()
