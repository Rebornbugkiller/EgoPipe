#!/usr/bin/env python3
"""只读消费已完整提交的 Handpose 作业，串行计算 v4 数值；默认只显示计划。"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.hand_qc import SCHEMA
from ego_pipeline.hand_qc import service as hand_qc
from ego_pipeline.hand_qc.settings import load as load_qc_config
from ego_pipeline.precheck.dispatch import DELIVERED_STATES, geometry_outcome
from ego_pipeline.precheck.dispatch_view import DispatchView
from ego_pipeline.precheck.settings import load_settings
from ego_pipeline.store import write_json

STATE_SCHEMA = "ego.catalog_hand_qc_consumer.v1"
KEY = re.compile(r"[0-9a-f]{64}")


class NotReady(ValueError):
    """已登记标注尚不满足完整消费条件；不改变标注作业状态。"""


def _json(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))


def _inside(root, path):
    target = Path(path).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError("登记路径越过所属目录")
    return target


def prepare(run_dir, admission_receipt, manifest):
    """复用提交验真器；按脚本自身位置导入，不依赖当前工作目录。"""
    path = Path(__file__).with_name("prepare_reviewed_hand_qc.py")
    spec = importlib.util.spec_from_file_location("catalog_prepare_hand_qc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare(run_dir, admission_receipt, manifest)


def make_plan(dispatch_output, output, config, precheck_config, include_precheck_config=()):
    ledger, root, config = (Path(p).expanduser().resolve() for p in (dispatch_output, output, config))
    if root.is_relative_to(ledger) or ledger.is_relative_to(root) or config.is_relative_to(root):
        raise ValueError("后量化输出必须与输入账本、配置目录分开")
    if not (ledger / "dispatch.sqlite").is_file():
        raise FileNotFoundError("派发账本不存在")
    scopes = []
    for index, value in enumerate([precheck_config, *include_precheck_config]):
        path = Path(value).expanduser().resolve()
        if any(scope["path"] == str(path) for scope in scopes):
            continue
        scope = {"path": str(path), "sha256": file_digest(path), "supported": True}
        try:
            settings = load_settings(path)
            if settings["mode"] != "enforce" or settings.get("admission_policy") != "technical_only":
                raise ValueError("只接受新版技术准入配置")
        except (ValueError, KeyError, TypeError) as exc:
            if index == 0:
                raise ValueError("本轮冻结技术配置无效") from exc
            scope.update(supported=False, reason="unsupported_legacy_config", detail=str(exc))
        scopes.append(scope)
    settings = load_qc_config(config)
    code = Path(hand_qc.__file__).parent
    return {
        "schema_version": STATE_SCHEMA,
        "dispatch_output": str(ledger), "output": str(root),
        "config": str(config), "config_file_sha256": file_digest(config),
        "config_digest": digest(settings), "settings": settings, "precheck_configs": scopes,
        "code_sha256": digest({str(p): file_digest(p) for p in [
            Path(__file__).resolve(), Path(__file__).with_name("prepare_reviewed_hand_qc.py"),
            *sorted(code.glob("*.py")),
        ]}),
        "annotation_mutation": False, "model_execution": False,
    }


class Consumer:
    def __init__(self, plan, *, min_free_gb=200, stop=None):
        if not math.isfinite(min_free_gb) or min_free_gb < 0:
            raise ValueError("min-free-gb 必须为有限非负数")
        self.plan, self.root = plan, Path(plan["output"])
        self.ledger = Path(plan["dispatch_output"])
        self.view = DispatchView(self.ledger)
        self.min_free_bytes = min_free_gb * 1024 ** 3
        self.stop = stop or threading.Event()
        self.hash_cache = {}
        self.state_cache, self.verified_jobs = {}, {}
        self.root.mkdir(parents=True, exist_ok=True)
        frozen = self.root / "consumer-plan.json"
        if frozen.exists():
            if _json(frozen) != plan:
                raise ValueError("输出目录已有不同配置、代码或输入范围，不能混用")
        else:
            write_json(frozen, plan)

    def stopped(self):
        return self.stop.is_set() or (self.root / "STOP").exists()

    def fingerprint(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        key = (str(path), stamp)
        if key not in self.hash_cache:
            sha = file_digest(path)
            after = path.stat()
            if stamp != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("验真期间文件发生变化")
            self.hash_cache[key] = sha
        return {"path": str(path), "sha256": self.hash_cache[key], "size_bytes": stat.st_size}

    def check_files(self, records):
        for record in records:
            if self.fingerprint(record["path"]) != record:
                raise ValueError("输入证据或量化产物哈希已变化")

    def state(self, key):
        path = self.root / "jobs" / key / "state.json"
        if not path.exists():
            return None
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self.state_cache.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        value = _json(path)
        self.state_cache[key] = stamp, value
        return value

    def persist(self, key, state):
        state = {"schema_version": STATE_SCHEMA, "job_key": key, **state}
        if self.state(key) != state:
            write_json(self.root / "jobs" / key / "state.json", state)
        return state

    def candidates(self):
        database = self.ledger / "dispatch.sqlite"
        last = ""
        while True:
            # Close each reader before any long quantification; do not pin the writer's WAL.
            with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
                rows = db.execute(
                    "SELECT job_key,state,payload FROM jobs WHERE route='handpose' AND job_key>? "
                    "ORDER BY job_key LIMIT 128", (last,),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            for key, state, payload_text in rows:
                if not isinstance(key, str) or not KEY.fullmatch(key):
                    continue
                payload = json.loads(payload_text)
                scope = next((s for s in self.plan["precheck_configs"]
                              if payload.get("precheck_config") == s["path"]), None)
                if scope is not None:
                    yield key, state, payload, scope

    def job_evidence(self, key):
        job = self.view.job(key)
        if job["route"] != "handpose" or job["state"] not in DELIVERED_STATES:
            raise ValueError("只消费账本中已交付的 Handpose 作业")
        self.view.receipt(job)
        payload = job["payload"]
        files = []
        for name in ("manifest", "receipt", "precheck_config", "downstream_config"):
            item = self.fingerprint(payload[name])
            if item["sha256"] != payload.get(name + "_sha256"):
                raise ValueError("派发输入证据已变化：" + name)
            files.append(item)
        if hand_qc.read_jsonl(payload["manifest"]) != [job["entry"]]:
            raise ValueError("派发清单不等于冻结原片区间")
        annotations = job["annotations"]
        latest = _inside(annotations, annotations / "latest-run.json")
        result_path = _inside(job["directory"], job["directory"] / "result.json")
        summary, result = _json(latest), _json(result_path)
        if result.get("status") != job["state"] or result.get("summary") != summary:
            raise ValueError("账本完成结果与原标注摘要不一致")
        if summary.get("scheduler") != "long_video":
            raise NotReady("partial_or_unfinished_annotation")
        if job["state"] == "partial":
            # 部分交付只在剩余片段全是确定性样本拒绝时成立；成功片段照常量化。
            delivery = geometry_outcome(summary)
            if delivery["outcome"] != "partial" or result.get("delivery") != delivery:
                raise NotReady("partial_or_unfinished_annotation")
        else:
            leaves = [s for s in summary.get("sessions", {}).values() if not s.get("superseded_by_split")]
            sources = summary.get("sources", {})
            if (summary.get("termination_reason") != "completed"
                    or not summary.get("finished_at") or not leaves or not sources
                    or any(s.get("status") != "succeeded" for s in leaves)
                    or any(s.get("status") != "succeeded" for s in sources.values())
                    or any(summary.get(n, 0) for n in ("failed", "failed_sources", "incomplete", "not_started"))):
                raise NotReady("partial_or_unfinished_annotation")
        receipts = sorted((annotations / "precheck-admissions").glob("*.json"))
        if len(receipts) != 1:
            raise NotReady("需要唯一的标注提交技术准入回执")
        receipt = _inside(annotations, receipts[0])
        admitted = _json(receipt)
        if (admitted.get("schema_version") != "ego.handpose.precheck-admission.v2"
                or admitted.get("manifest") != payload["manifest"]
                or admitted.get("manifest_sha256") != payload["manifest_sha256"]
                or admitted.get("precheck_config_sha256") != payload["precheck_config_sha256"]):
            raise ValueError("标注提交回执与派发身份不一致")
        files.extend(self.fingerprint(p) for p in (latest, result_path, receipt))
        return job, receipt, files

    def verified_output(self, job_root, manifest):
        qc_root = job_root / "metrics"
        pointer = _json(qc_root / "hand-qc-latest.json")
        run_id = pointer.get("run_id", "")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
            raise ValueError("量化批次编号无效")
        snapshot = _inside(qc_root, qc_root / "hand-qc-runs" / run_id)
        provenance, summary = _json(snapshot / "provenance.json"), _json(snapshot / "summary.json")
        if (provenance.get("schema_version") != SCHEMA or summary.get("schema_version") != SCHEMA
                or provenance.get("manifest_sha256") != file_digest(manifest)
                or provenance.get("config_sha256") != self.plan["config_digest"]
                or provenance.get("run_id") != run_id or summary.get("run_id") != run_id
                or _json(snapshot / "config.json") != self.plan["settings"]):
            raise ValueError("已有量化结果不是对应清单和配置的 v4")
        rows = hand_qc.collect(manifest)
        reports = _json(snapshot / "reports.json")
        if (len(reports) != len(rows) or len({r.get("source_id") for r in reports}) != len(rows)
                or {r.get("source_id") for r in reports} != {r["id"] for r in rows}):
            raise ValueError("量化报告与清单来源集合不一致")
        by_id = {r["id"]: r for r in rows}
        for report in reports:
            row = by_id[report["source_id"]]
            if report.get("schema_version") != SCHEMA or report.get("source") != row:
                raise ValueError("量化报告来源或版本不一致")
            if report.get("status") not in {"complete", "partial", "failed"}:
                raise ValueError("量化报告没有结束")
            if report["status"] != "failed":
                parquet = _inside(snapshot, snapshot / report["metrics_path"])
                if not parquet.is_file() or not (snapshot / "frames.sqlite").is_file():
                    raise ValueError("完整量化文件或索引缺失")
                import pyarrow.parquet as pq

                if (pq.read_schema(parquet).metadata or {}).get(b"schema_version") != SCHEMA.encode():
                    raise ValueError("完整量化 Parquet 不是 v4")
        states = Counter(r["status"] for r in reports)
        if summary.get("statuses") != dict(states) or summary.get("sources") != len(rows):
            raise ValueError("量化摘要和逐来源状态不一致")
        files = [self.fingerprint(qc_root / "hand-qc-latest.json")]
        for path in sorted(snapshot.rglob("*")):
            if path.is_file():
                _inside(snapshot, path)
                files.append(self.fingerprint(path))
        status = "failed" if states["failed"] else "partial" if states["partial"] else "complete"
        return {"status": status, "snapshot": str(snapshot), "run_id": run_id,
                "report_states": dict(states), "files": files}

    def process(self, key):
        previous = self.state(key)
        if previous and previous.get("status") in {"failed", "invalidated"}:
            return previous
        try:
            job, receipt, evidence = self.job_evidence(key)
            job_root = self.root / "jobs" / key
            manifest = job_root / "manifest.jsonl"
            if previous and previous.get("status") in {"complete", "partial"}:
                if previous.get("input_evidence")[:len(evidence)] != evidence:
                    raise ValueError("当前标注证据不等于已消费版本")
                self.check_files(previous["input_evidence"])
                self.check_files(previous["result"]["files"])
                verified = self.verified_output(job_root, manifest)
                if verified != previous["result"]:
                    raise ValueError("已完成报告与固定快照不一致")
                return previous
            job_root.mkdir(parents=True, exist_ok=True)
            self.persist(key, {"status": "running", "phase": "verify_commits", "input_evidence": evidence})
            candidate = manifest if not manifest.exists() else job_root / (".manifest-verify-" + uuid.uuid4().hex)
            try:
                prepared = prepare(job["annotations"], receipt, candidate)
                if prepared.get("batch_status") != job["state"]:
                    raise ValueError("partial_annotation_not_consumed")
                if candidate != manifest and file_digest(candidate) != file_digest(manifest):
                    raise ValueError("遗留清单与重新验真的成功提交不一致")
            finally:
                if candidate != manifest:
                    candidate.unlink(missing_ok=True)
            rows = hand_qc.collect(manifest)
            evidence.append(self.fingerprint(manifest))
            for row in rows:
                for name in hand_qc.INPUT_PATHS:
                    if row.get(name):
                        evidence.append(self.fingerprint(row[name]))
                info = row.get("annotation_import", {})
                if info.get("export_provenance_path"):
                    evidence.append(self.fingerprint(info["export_provenance_path"]))
            self.check_files(evidence)
            pointer = job_root / "metrics" / "hand-qc-latest.json"
            if not pointer.exists():
                if previous and previous.get("status") == "running" and previous.get("phase") == "quantify":
                    raise ValueError("上次量化中断且无完整提交；需显式选择新输出重算")
                self.persist(key, {"status": "running", "phase": "quantify", "input_evidence": evidence})
                hand_qc.run(manifest, job_root / "metrics", self.plan["settings"])
            result = self.verified_output(job_root, manifest)
            self.check_files(evidence)
            return self.persist(key, {"status": result["status"], "input_evidence": evidence,
                                      "result": result, "finished_at": time.time()})
        except Exception as exc:
            if (not previous or previous.get("status") not in {"complete", "partial"}) and isinstance(exc, (NotReady, FileNotFoundError)):
                return self.persist(key, {"status": "not_consumed", "reason": "partial_or_missing_annotation_evidence",
                                          "error_type": type(exc).__name__, "error": str(exc)})
            status = "invalidated" if previous and previous.get("status") in {"complete", "partial"} else "failed"
            return self.persist(key, {"status": status, "error_type": type(exc).__name__, "error": str(exc),
                                      "previous_result": previous.get("result") if previous else None})

    def cycle(self, limit=32):
        for scope in self.plan["precheck_configs"]:
            if file_digest(scope["path"]) != scope["sha256"]:
                raise ValueError("冻结预检配置已变化")
        if file_digest(self.plan["config"]) != self.plan["config_file_sha256"]:
            raise ValueError("冻结后量化配置已变化")
        counts, processed, status = Counter(), 0, "polling"
        for key, state, payload, scope in self.candidates():
            if self.stopped():
                status = "stopped"
                break
            previous = self.state(key)
            needs_work = not previous or previous.get("status") not in {"complete", "partial", "failed", "invalidated"}
            # Immutable completed snapshots are hash-checked once per process. A restart,
            # changed journal or changed ledger payload always performs the full check.
            cached = self.verified_jobs.get(key)
            if (state in DELIVERED_STATES and previous and cached
                    and cached[0] == digest(payload) and cached[1] is previous):
                counts[previous["status"]] += 1
                continue
            if not scope["supported"]:
                value = self.persist(key, {"status": "not_consumed", "reason": "unsupported_legacy_config"})
            elif payload.get("precheck_config_sha256") != scope["sha256"]:
                value = self.persist(key, {"status": "not_consumed", "reason": "precheck_scope_hash_mismatch"})
            elif state not in DELIVERED_STATES:
                value = self.persist(key, {"status": "not_consumed", "reason": "annotation_" + state})
            elif needs_work and processed >= limit:
                counts["deferred"] += 1
                continue
            elif needs_work and shutil.disk_usage(self.root).free < self.min_free_bytes:
                status = "waiting_for_storage"
                counts[status] += 1
                break
            else:
                value = self.process(key)
                processed += int(needs_work and value["status"] != "not_consumed")
                if value["status"] in {"complete", "partial"}:
                    self.verified_jobs[key] = digest(payload), self.state(key)
            counts[value["status"]] += 1
        if self.stopped():
            status = "stopped"
        summary = {"schema_version": STATE_SCHEMA, "status": status, "counts": dict(counts),
                   "processed_this_poll": processed, "updated_at": time.time(), "pid": os.getpid(),
                   "min_free_bytes": self.min_free_bytes, "source_jobs_mutated": False}
        write_json(self.root / "consumer-state.json", summary)
        return summary


def run(plan, *, once=False, poll_seconds=15, min_free_gb=200, stop=None):
    if not math.isfinite(poll_seconds) or not .1 <= poll_seconds <= 3600:
        raise ValueError("poll-seconds 必须在 0.1 到 3600 之间")
    root = Path(plan["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".consumer.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("该后量化输出已有消费者在运行") from exc
        consumer = Consumer(plan, min_free_gb=min_free_gb, stop=stop)
        while True:
            state = consumer.cycle()
            print(json.dumps(state, ensure_ascii=False), flush=True)
            if once or consumer.stopped():
                return state
            deadline = time.monotonic() + poll_seconds
            while time.monotonic() < deadline and not consumer.stopped():
                consumer.stop.wait(min(.5, max(0, deadline - time.monotonic())))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch-output", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--precheck-config", required=True)
    parser.add_argument("--include-precheck-config", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--min-free-gb", type=float, default=200)
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args.dispatch_output, args.output, args.config, args.precheck_config,
                         args.include_precheck_config)
        if not args.execute:
            print(json.dumps({"execute": False, "plan": plan}, ensure_ascii=False))
            return 0
        stop = threading.Event()
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            for sig in previous:
                signal.signal(sig, lambda *_: stop.set())
            run(plan, once=args.once, poll_seconds=args.poll_seconds, min_free_gb=args.min_free_gb, stop=stop)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"后量化消费者未完成：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
