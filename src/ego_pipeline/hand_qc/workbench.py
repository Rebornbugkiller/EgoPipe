"""网页任务管理：后台串行执行，独立批次，持久进度和评估产物。"""

import fcntl
import json
import re
import threading
import time
import uuid
from pathlib import Path

from ..store import write_json
from . import SCHEMA
from .evaluation import evaluate
from .service import collect, open_run, run
from .settings import load, validate


class BusyError(ValueError):
    pass


class Workbench:
    def __init__(self, root):
        root = Path(root).resolve()
        self.pinned = root.name if (root / "summary.json").is_file() else None
        if self.pinned:
            if root.parent.name != "hand-qc-runs":
                raise ValueError("批次目录必须位于 hand-qc-runs 内")
            root = root.parent.parent
        self.root = root
        self.jobs_dir = root / "web-jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cache = {}

    def snapshot(self, run_id=None):
        run_id = run_id or self.pinned
        if not run_id:
            run_id = json.loads((self.root / "hand-qc-latest.json").read_text())["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9-]+", run_id):
            raise ValueError("批次标识无效")
        path = (self.root / "hand-qc-runs" / run_id).resolve()
        if path.parent != self.root / "hand-qc-runs":
            raise ValueError("批次不在工作目录内")
        with self.lock:
            if run_id not in self.cache:
                self.cache[run_id] = open_run(path)
            return self.cache[run_id]

    def batches(self):
        rows = []
        for path in sorted((self.root / "hand-qc-runs").glob("*/summary.json"), reverse=True):
            try:
                snapshot, _ = self.snapshot(path.parent.name)
                rows.append(json.loads((snapshot / "summary.json").read_text()))
            except (ValueError, OSError, KeyError):
                continue
        return rows

    def _lease(self):
        stream = (self.jobs_dir / ".lock").open("a")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            raise BusyError("已有任务正在运行，请等它结束后再提交") from None
        return stream

    def jobs(self):
        with self.lock:
            try:
                lease = self._lease()
            except BusyError:
                lease = None
            try:
                rows = []
                for path in sorted(self.jobs_dir.glob("*.json"), reverse=True):
                    row = json.loads(path.read_text())
                    if row.get("schema_version") != SCHEMA:
                        continue
                    if lease and row["status"] == "running":
                        row.update(status="interrupted", error="服务已中断；任务未完成，请重新提交", finished_s=time.time())
                        write_json(path, row)
                    rows.append(row)
                return rows
            finally:
                if lease:
                    lease.close()

    def defaults(self):
        try:
            snapshot, _ = self.snapshot()
            return load(snapshot / "config.json")
        except (OSError, ValueError, KeyError):
            return validate()

    def submit(self, body):
        if not isinstance(body, dict) or body.get("kind") not in ("check", "evaluate"):
            raise ValueError("任务类型必须是 check 或 evaluate")
        for key in ("manifest_path", "config_path", "threshold_config", "run_id"):
            if body.get(key) is not None and (not isinstance(body[key], str) or not body[key].strip()):
                raise ValueError(f"{key} 必须是非空字符串")
        with self.lock:
            # 先恢复中断任务，再获取跨进程锁；重复点击不会并发检查。
            self.jobs()
            lease = self._lease()
            try:
                jid = str(time.time_ns()) + "-" + uuid.uuid4().hex[:10]
                job = {"schema_version": SCHEMA, "id": jid, "kind": body["kind"], "status": "running", "created_s": time.time(),
                       "progress": {"phase": "准备输入", "completed": 0}}
                if body["kind"] == "check":
                    cfg = load(body["config_path"]) if body.get("config_path") else validate(body.get("config", {}))
                    if body.get("manifest_path"):
                        manifest = Path(body["manifest_path"]).expanduser().resolve()
                    else:
                        rows = body.get("sources")
                        if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) for r in rows):
                            raise ValueError("请填写视频和标注路径，或提供 JSONL 清单路径")
                        rows = [dict(r) for r in rows]
                        for row in rows:
                            for key in ("video_path", "hands_path", "calibration_path"):
                                if row.get(key):
                                    if not isinstance(row[key], str) or "://" in row[key]:
                                        raise ValueError(f"{key} 必须为本地路径")
                                    row[key] = str(Path(row[key]).expanduser().resolve())
                        inputs = self.root / "web-inputs"
                        inputs.mkdir(exist_ok=True)
                        manifest = inputs / (jid + ".jsonl")
                        manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    sources = collect(manifest)
                    if any(Path(row[k]).is_relative_to(self.root) for row in sources
                           for k in ("video_path", "hands_path", "calibration_path") if row.get(k)):
                        raise ValueError("输入文件不能位于质检输出目录内")
                    job["progress"]["total"] = len(sources)
                    job["manifest_path"] = str(manifest)
                    job["config"] = cfg
                    args = (manifest, cfg)
                else:
                    snapshot, _ = self.snapshot(body.get("run_id"))
                    if type(body.get("calibrate", False)) is not bool:
                        raise ValueError("校准选项必须为布尔值")
                    threshold = body.get("threshold_config") or None
                    if threshold:
                        threshold = str(Path(threshold).expanduser().resolve())
                        load(threshold)
                    job.update(run_id=snapshot.name, calibrate=body.get("calibrate", False))
                    args = (snapshot, threshold)
                write_json(self.jobs_dir / (jid + ".json"), job)
                threading.Thread(target=self._execute, args=(job, args, lease), daemon=True).start()
                return dict(job)
            except Exception:
                lease.close()
                raise

    def _execute(self, job, args, lease):
        def update(progress):
            with self.lock:
                job["progress"] = progress
                write_json(self.jobs_dir / (job["id"] + ".json"), job)
        try:
            if job["kind"] == "check":
                summary = run(args[0], self.root, args[1], progress=update)
                job.update(run_id=summary["run_id"], summary=summary,
                           status="partial" if summary["statuses"].get("partial") or summary["statuses"].get("failed") else "completed")
            else:
                directory = self.jobs_dir / job["id"]
                directory.mkdir()
                update({"phase": "校准阈值" if job["calibrate"] else "汇总人工复核", "completed": 0})
                result = evaluate(args[0], output=directory / "evaluation.json", calibrate=job["calibrate"], threshold_config=args[1])
                job.update(status="completed", result=result)
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            with self.lock:
                job["finished_s"] = time.time()
                write_json(self.jobs_dir / (job["id"] + ".json"), job)
                lease.close()

    def artifact(self, jid, name):
        if not re.fullmatch(r"[0-9]+-[a-f0-9]{10}", jid) or name not in ("evaluation.json", "evaluation.json.config.json"):
            raise ValueError("未知下载文件")
        path = self.jobs_dir / jid / name
        if not path.is_file():
            raise ValueError("结果尚未生成；样本不足时不会生成校准配置")
        return path
