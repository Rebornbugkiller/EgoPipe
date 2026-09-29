"""EFS/POSIX 持久任务账本：进程锁、独立尝试目录、校验后原子提交。"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .contracts import Task, file_digest


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


class TaskStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("无效任务键")
        return self.root / "tasks" / key[:2] / key

    @contextmanager
    def lock(self, key: str, timeout_s: float = 7200) -> Iterator[None]:
        directory = self.directory(key)
        directory.mkdir(parents=True, exist_ok=True)
        # 不删除锁文件；unlink 会让不同进程锁到不同 inode。
        with (directory / "lock").open("a+") as stream:
            started = time.monotonic()
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - started >= timeout_s:
                        raise TimeoutError(f"等待同一任务完成超时：{key}")
                    time.sleep(0.2)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def lookup(self, key: str, verify: bool = True) -> dict[str, Any] | None:
        path = self.directory(key) / "success.json"
        if not path.is_file():
            return None
        try:
            result = json.loads(path.read_text())
            if result["task_key"] != key or result["status"] != "succeeded":
                return None
            if not isinstance(result.get("artifacts"), dict) or not result["artifacts"]:
                return None
            for artifact in result["artifacts"].values():
                p = Path(artifact["path"])
                if not p.is_file() or p.stat().st_size != artifact["size_bytes"]:
                    return None
                if verify and file_digest(p) != artifact["sha256"]:
                    return None
            return result
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            # 缺文件/坏清单会失效；瞬时 IO 错误必须上抛重试，不能当作缓存未命中。
            return None

    def begin(self, task: Task) -> tuple[str, Path]:
        attempt_id = uuid.uuid4().hex
        directory = self.directory(task.key) / "attempts" / attempt_id
        directory.mkdir(parents=True)
        record = {
            "task_key": task.key,
            "attempt_id": attempt_id,
            "status": "running",
            "started_at": time.time(),
            "task": task.to_dict(),
            "worker_pid": os.getpid(),
        }
        write_json(directory / "state.json", record)
        write_json(self.directory(task.key) / "latest.json", record)
        output = directory / "output"
        output.mkdir()
        return attempt_id, output

    def fail(self, task: Task, attempt_id: str, error: BaseException, elapsed_s: float) -> dict[str, Any]:
        from .backends.common import sample_failure_fields

        path = self.directory(task.key) / "attempts" / attempt_id / "state.json"
        record = json.loads(path.read_text())
        record.update(
            status="failed",
            finished_at=time.time(),
            elapsed_s=elapsed_s,
            error_type=type(error).__name__,
            error=str(error),
            **sample_failure_fields(error),
        )
        write_json(path, record)
        try:
            write_json(self.directory(task.key) / "latest.json", record)
        except OSError as exc:
            record["persistence_warning"] = f"失败状态已保存，latest 镜像未更新：{exc}"
        return record

    def lookup_rejection(self, key: str) -> dict[str, Any] | None:
        """同任务键已确认无法处理时只读回终态；不把失败当成功缓存。"""
        from .backends.common import is_sample_rejection

        directory = self.directory(key)
        candidates = []
        try:
            latest = json.loads((directory / 'latest.json').read_text())
            attempt = latest.get('attempt_id', '')
            if isinstance(attempt, str) and attempt and Path(attempt).name == attempt:
                candidates.append(directory / 'attempts' / attempt / 'state.json')
        except (FileNotFoundError, AttributeError, TypeError, ValueError):
            pass
        # state.json 是失败提交点；latest 只是镜像，更新镜像失败或随后进程死亡不能重算。
        candidates.extend(sorted((directory / 'attempts').glob('*/state.json'), reverse=True))
        for path in dict.fromkeys(candidates):
            try:
                record = json.loads(path.read_text())
                if (record.get('attempt_id') == path.parent.name and record.get('task_key') == key
                        and is_sample_rejection(record) and Task.from_dict(record['task']).key == key):
                    return {**record, 'cached': False, 'reused_terminal_failure': True,
                            'session_id': record['task']['session_id'], 'stage': record['task']['stage']}
            except (FileNotFoundError, AttributeError, KeyError, TypeError, ValueError):
                continue
        return None

    def record_failure(
        self, task: Task, error: BaseException, elapsed_s: float = 0, timeout_s: float = 0
    ) -> dict[str, Any]:
        """为启动/调度失败留记录；账本不可写时也返回该任务失败，不拖停其他任务。"""
        from .backends.common import sample_failure_fields

        result = {
            "task_key": task.key,
            "session_id": task.session_id,
            "stage": task.stage,
            "task": task.to_dict(),
            "status": "failed",
            "cached": False,
            "error_type": type(error).__name__,
            "error": str(error),
            **sample_failure_fields(error),
        }
        try:
            with self.lock(task.key, timeout_s):
                existing = self.lookup(task.key)
                if existing:
                    return {**existing, "cached": True}
                attempt_id, _ = self.begin(task)
                record = self.fail(task, attempt_id, error, elapsed_s)
                return {**record, **result}
        except Exception as exc:
            result["persistence_error"] = f"失败记录未能持久化：{type(exc).__name__}: {exc}"
            return result

    def commit(
        self,
        task: Task,
        attempt_id: str,
        artifacts: dict[str, str],
        elapsed_s: float,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output = self.directory(task.key) / "attempts" / attempt_id / "output"
        if not artifacts:
            raise ValueError("算子未生成任何产物")
        info: dict[str, Any] = {}
        for name, raw_path in artifacts.items():
            path = Path(raw_path).resolve()
            if not path.is_relative_to(output.resolve()) or not path.is_file():
                raise ValueError(f"产物必须是本次尝试目录内的文件：{name}")
            info[name] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_digest(path)}
        state_path = output.parent / "state.json"
        result = json.loads(state_path.read_text())
        result.update(
            status="succeeded",
            artifacts=info,
            finished_at=time.time(),
            elapsed_s=elapsed_s,
            gpu_hours=elapsed_s * task.resources.gpus / 3600,
            metrics=metrics or {},
        )
        success_path = self.directory(task.key) / "success.json"
        warnings = []
        try:
            # success.json 是唯一提交点；state/latest 都是可恢复的镜像。
            write_json(success_path, result)
        except OSError as exc:
            # rename 已完成、目录 fsync 失败时，不能重新执行昂贵的模型。
            existing = self.lookup(task.key)
            if not existing or existing.get("attempt_id") != attempt_id:
                raise
            warnings.append(f"提交点已可读，提交后 IO 报错：{exc}")
        for path in (state_path, self.directory(task.key) / "latest.json"):
            try:
                write_json(path, result)
            except OSError as exc:
                warnings.append(f"成功已提交，镜像 {path.name} 未更新：{exc}")
        if warnings:
            result["persistence_warning"] = "; ".join(warnings)
        return result

    def records(self) -> list[dict[str, Any]]:
        records = []
        for path in sorted((self.root / "tasks").glob("*/*/attempts/*/state.json")):
            try:
                record = json.loads(path.read_text())
                # Worker 在提交点之后退出时，优先采用成功清单恢复尝试状态。
                success_path = path.parents[2] / "success.json"
                if record.get("status") != "succeeded" and success_path.is_file():
                    committed = json.loads(success_path.read_text())
                    if committed.get("attempt_id") == record.get("attempt_id"):
                        record = committed
                records.append(record)
            except (OSError, ValueError):
                continue
        return records


def artifact(result: dict[str, Any], name: str) -> str:
    return result["artifacts"][name]["path"]
