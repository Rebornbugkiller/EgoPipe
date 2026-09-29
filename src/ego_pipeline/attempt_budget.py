"""一轮提交共享重试额度；Worker 重建不会重新获得算子重试次数。"""

from __future__ import annotations

import json
import time
from typing import Any

from .contracts import Task
from .store import TaskStore


def new_attempt_budget(store: TaskStore, task: Task, limit: int) -> dict[str, Any]:
    """旧失败保留，但手动重新提交时可获得新的有限额度。"""
    if limit < 1:
        raise ValueError("本轮重试额度必须至少为一次")
    before = sorted(path.name for path in (store.directory(task.key) / "attempts").glob("*"))
    return {"baseline_attempt_ids": before, "max_attempts": limit}


def budget_attempts(store: TaskStore, task: Task, budget: dict[str, Any]) -> list[str]:
    before = set(budget["baseline_attempt_ids"])
    return sorted(path.name for path in (store.directory(task.key) / "attempts").glob("*")
                  if path.is_dir() and path.name not in before)


def remaining_attempts(store: TaskStore, task: Task, budget: dict[str, Any]) -> int:
    return max(0, int(budget["max_attempts"]) - len(budget_attempts(store, task, budget)))


def exhausted_result(store: TaskStore, task: Task, budget: dict[str, Any],
                     error: BaseException) -> dict[str, Any]:
    """调用方已持有任务锁。尽量封口最后的 running，绝不创建第四条 attempt。"""
    existing = store.lookup(task.key)
    if existing:
        return {**existing, "cached": True, "recovered_after_worker_death": True}
    attempts = []
    for attempt_id in budget_attempts(store, task, budget):
        path = store.directory(task.key) / "attempts" / attempt_id / "state.json"
        try:
            state = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            continue
        attempts.append((float(state.get("started_at", 0)), attempt_id, state))
    record: dict[str, Any] = {}
    if attempts:
        _, attempt_id, record = max(attempts, key=lambda item: item[0])
        if record.get("status") == "running":
            record = store.fail(task, attempt_id, error, max(0, time.time() - record["started_at"]))
    return {**record, "task_key": task.key, "task": task.to_dict(), "session_id": task.session_id,
            "stage": task.stage, "status": "failed", "cached": False,
            "error_type": type(error).__name__, "error": str(error),
            "attempt_budget_exhausted": True, "attempt_limit": budget["max_attempts"]}
