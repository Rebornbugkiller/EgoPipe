"""网页任务管理：后台串行执行，独立批次，持久进度和评估产物。"""

import fcntl
import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from ..contracts import file_digest
from ..store import write_json
from . import READABLE_SCHEMAS, SCHEMA
from .service import INPUT_PATHS, capabilities, collect, open_run, run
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
            candidates = [row["run_id"] for row in self.active_runs()]
            latest = self.root / "hand-qc-latest.json"
            if latest.is_file():
                latest_id = json.loads(latest.read_text())["run_id"]
                if not isinstance(latest_id, str) or not re.fullmatch(r"[A-Za-z0-9-]+", latest_id):
                    raise ValueError("批次标识无效")
                candidates.append(latest_id)
            if not candidates:
                raise ValueError("尚无可查看的手部标注批次")
            run_id = max(candidates)
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9-]+", run_id):
            raise ValueError("批次标识无效")
        path = (self.root / "hand-qc-runs" / run_id).resolve()
        if path.parent != self.root / "hand-qc-runs":
            raise ValueError("批次不在工作目录内")
        if not path.is_dir():
            raise ValueError("该旧批次已清理，不能跳转到其他批次")
        with self.lock:
            if not (path / "summary.json").is_file():
                # reports.json 在每个片段的 SQLite 提交之后原子更新；运行中快照不能缓存。
                return self._active_snapshot(path)
            if run_id not in self.cache:
                self.cache[run_id] = open_run(path)
            return self.cache[run_id]

    def _active_snapshot(self, snapshot):
        provenance = json.loads((snapshot / "provenance.json").read_text())
        if (
            not isinstance(provenance, dict)
            or not re.fullmatch(r"[A-Za-z0-9-]+", snapshot.name)
            or provenance.get("schema_version") not in READABLE_SCHEMAS
            or provenance.get("run_id") != snapshot.name
        ):
            raise ValueError("运行中批次身份或格式无效")
        path = snapshot / "reports.json"
        rows = json.loads(path.read_text()) if path.is_file() else []
        if not isinstance(rows, list):
            raise ValueError("运行中报告必须为列表")
        reports = {}
        with sqlite3.connect((snapshot / "frames.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            for row in rows:
                sid = row.get("source_id") if isinstance(row, dict) else None
                if (
                    not isinstance(sid, str)
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid)
                    or sid in reports
                    or row.get("run_id") != snapshot.name
                    or row.get("status") not in ("complete", "partial", "failed")
                ):
                    raise ValueError("运行中报告身份或状态无效")
                expected = (
                    0 if row["status"] == "failed" else row.get("coverage", {}).get("coordinate_frames", 0)
                )
                actual = db.execute("SELECT COUNT(*) FROM frames WHERE source_id=?", (sid,)).fetchone()[0]
                if type(expected) is not int or expected < 0 or actual != expected:
                    raise ValueError("运行中报告的逐帧数据尚未完成提交")
                row["schema_version"] = provenance["schema_version"]
                row["capabilities"] = capabilities(row)
                reports[sid] = row
        return snapshot, reports

    def _active_inputs(self, snapshot):
        """可选的展示索引只绑定已有清单，不代替 QC 完成记录。"""
        path = self.root / "active-input.json"
        if not path.is_file():
            return None
        binding = json.loads(path.read_text())
        if not isinstance(binding, dict):
            raise ValueError("运行中展示索引必须为对象")
        if binding.get("run_id") != snapshot.name:
            return None
        manifest = binding.get("manifest_path")
        if not isinstance(manifest, str) or not Path(manifest).is_absolute():
            raise ValueError("运行中展示索引必须绑定绝对清单路径")
        expected = json.loads((snapshot / "provenance.json").read_text())["manifest_sha256"]
        if binding.get("manifest_sha256") != expected or file_digest(manifest) != expected:
            raise ValueError("运行中展示清单与质检输入指纹不一致")
        return collect(manifest)

    def run_state(self, snapshot, reports):
        summary = snapshot / "summary.json"
        if summary.is_file():
            value = json.loads(summary.read_text())
            if value.get("sources") == len(reports):
                return {"lifecycle": "completed", "read_only": False, "summary": value, "progress": None}
        inputs = self._active_inputs(snapshot)
        if inputs is not None and not set(reports) <= {row["id"] for row in inputs}:
            raise ValueError("运行中报告不属于已绑定的质检清单")
        originals = inputs if inputs is not None else [row.get("source", {}) for row in reports.values()]
        return {
            "lifecycle": "in_progress",
            "read_only": True,
            "summary": None,
            "progress": {
                "available_clips": sum(
                    row["status"] != "failed" and bool(row.get("coverage", {}).get("coordinate_frames"))
                    for row in reports.values()
                ),
                "processed_clips": len(reports),
                "total_clips": len(inputs) if inputs is not None else None,
                "source_videos": len(
                    {row.get("video_id") or row.get("recording_id") or row.get("id") for row in originals}
                ),
            },
            "note": "后质检尚未完成；当前仅可只读查看已提交的片段，执行完整不代表标注合格。",
        }

    def active_runs(self):
        rows = []
        for path in sorted((self.root / "hand-qc-runs").glob("*/provenance.json"), reverse=True):
            snapshot = path.parent.resolve()
            if snapshot.parent != self.root / "hand-qc-runs" or (snapshot / "summary.json").is_file():
                continue
            try:
                _, reports = self._active_snapshot(snapshot)
                state = self.run_state(snapshot, reports)
                if state["read_only"]:
                    rows.append(
                        {
                            "run_id": snapshot.name,
                            **state,
                            "review_url": "/hand-qc/review?run=" + snapshot.name,
                        }
                    )
            except (ValueError, OSError, KeyError, TypeError, sqlite3.Error):
                continue
        return rows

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
                    if row.get("schema_version") not in READABLE_SCHEMAS:
                        continue
                    if lease and row["status"] == "running":
                        row.update(
                            status="interrupted",
                            error="服务已中断；任务未完成，请重新提交",
                            finished_s=time.time(),
                        )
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
        if not isinstance(body, dict) or body.get("kind") != "check":
            raise ValueError("旧评估/校准入口已退役；任务类型必须是 check")
        for key in ("manifest_path", "config_path", "run_id"):
            if body.get(key) is not None and (not isinstance(body[key], str) or not body[key].strip()):
                raise ValueError(f"{key} 必须是非空字符串")
        with self.lock:
            # 先恢复中断任务，再获取跨进程锁；重复点击不会并发检查。
            self.jobs()
            lease = self._lease()
            try:
                jid = str(time.time_ns()) + "-" + uuid.uuid4().hex[:10]
                job = {
                    "schema_version": SCHEMA,
                    "id": jid,
                    "kind": body["kind"],
                    "status": "running",
                    "created_s": time.time(),
                    "progress": {"phase": "准备输入", "completed": 0},
                }
                if body["kind"] == "check":
                    cfg = (
                        load(body["config_path"])
                        if body.get("config_path")
                        else validate(body.get("config", {}))
                    )
                    if body.get("manifest_path"):
                        manifest = Path(body["manifest_path"]).expanduser().resolve()
                    else:
                        rows = body.get("sources")
                        if (
                            not isinstance(rows, list)
                            or not rows
                            or any(not isinstance(r, dict) for r in rows)
                        ):
                            raise ValueError("请填写视频和标注路径，或提供 JSONL 清单路径")
                        rows = [dict(r) for r in rows]
                        for row in rows:
                            for key in INPUT_PATHS:
                                if row.get(key):
                                    if not isinstance(row[key], str) or "://" in row[key]:
                                        raise ValueError(f"{key} 必须为本地路径")
                                    row[key] = str(Path(row[key]).expanduser().resolve())
                        inputs = self.root / "web-inputs"
                        inputs.mkdir(exist_ok=True)
                        manifest = inputs / (jid + ".jsonl")
                        manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    sources = collect(manifest)
                    if any(
                        Path(row[k]).is_relative_to(self.root)
                        for row in sources
                        for k in INPUT_PATHS
                        if row.get(k)
                    ):
                        raise ValueError("输入文件不能位于质检输出目录内")
                    job["progress"]["total"] = len(sources)
                    job["manifest_path"] = str(manifest)
                    job["config"] = cfg
                    args = (manifest, cfg)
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
                job.update(
                    run_id=summary["run_id"],
                    summary=summary,
                    status="partial"
                    if summary["statuses"].get("partial") or summary["statuses"].get("failed")
                    else "completed",
                )
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            with self.lock:
                job["finished_s"] = time.time()
                write_json(self.jobs_dir / (job["id"] + ".json"), job)
                lease.close()
