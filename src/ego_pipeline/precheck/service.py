"""来源验真、技术扫描、量化缓存与下游准入。"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..contracts import digest, file_digest
from ..store import write_json
from . import ANALYZER_VERSION, SCHEMA_VERSION
from .output import publish
from .settings import policy_key as current_policy_key
from .settings import validate_settings

_VERIFICATION_BATCH = ContextVar("precheck_verification_batch", default=None)


@contextmanager
def admission_verification_batch():
    """同一提交事务内共享完整内容验真；结束前再次检查所有源身份。"""
    if _VERIFICATION_BATCH.get() is not None:
        yield
        return
    proofs = {}
    token = _VERIFICATION_BATCH.set(proofs)
    try:
        yield
        for (path, _sha), signature in proofs.items():
            if source_stat(path) != signature:
                raise ValueError("整批准入核验期间源文件变化")
    finally:
        _VERIFICATION_BATCH.reset(token)


def verify_source_identity(path, sha):
    signature = source_stat(path)
    proofs = _VERIFICATION_BATCH.get()
    if proofs is not None and proofs.get((path, sha)) == signature:
        return
    if file_digest(path) != sha or source_stat(path) != signature:
        raise ValueError("源文件已经变化")
    if proofs is not None:
        proofs[(path, sha)] = signature


def reject_nonfinite(value):
    raise ValueError("JSON 不允许非有限数字")


def read_jsonl(path):
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line, parse_constant=reject_nonfinite)
            except ValueError as exc:
                raise ValueError(f"清单第 {n} 行不是合法 JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"清单第 {n} 行必须为对象")
            rows.append(row)
    return rows


def collect_sources(*, input_dir=None, manifest=None, output=None):
    if bool(input_dir) == bool(manifest):
        raise ValueError("必须指定一个 input_dir 或 manifest")
    if input_dir:
        directory = Path(input_dir).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError("输入目录不存在")
        raw = [
            {"video_path": str(p)}
            for p in sorted(directory.rglob("*"))
            if p.suffix.lower() == ".mp4"
            and p.is_file()
            and (output is None or not p.resolve().is_relative_to(Path(output).resolve()))
        ]
        base = directory
    else:
        raw = read_jsonl(manifest)
        base = Path(manifest).resolve().parent
    sources, seen = [], set()
    for item in raw:
        value = item.get("video_path")
        if not isinstance(value, str) or not value or "://" in value:
            raise ValueError("video_path 必须是本地路径；首版不下载远程对象")
        input_path = Path(os.path.abspath(base / Path(value).expanduser()))
        path = input_path.resolve()
        if output is not None and path.is_relative_to(Path(output).resolve()):
            raise ValueError("源文件不能位于预检输出目录内")
        sid = item.get("source_id", item.get("session_id", digest(str(input_path))[:24]))
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid):
            raise ValueError("source_id 只能包含字母、数字、下划线、点、短横线，最长 128 字符")
        if sid in seen:
            raise ValueError(f"source_id 重复：{sid}")
        seen.add(sid)
        provenance = item.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("provenance 必须为对象")
        metadata = provenance.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        sources.append(
            {
                "source_id": sid,
                "video_id": item.get("video_id", metadata.get("video_id", sid)),
                "import_id": item.get("import_id", provenance.get("catalog_import_id")),
                "video_path": str(path),
                "input_path": str(input_path),
                "provenance": provenance,
            }
        )
    if not sources:
        raise ValueError("没有找到 MP4 文件／视频清单为空")
    return sources


@contextmanager
def output_lock(root, *, wait=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".precheck.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError("同一预检输出目录正在被其他进程使用") from exc
        try:
            yield root
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def source_stat(path):
    s = Path(path).stat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("源视频必须为普通文件")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def hash_source(path, deadline):
    result = hashlib.sha256()
    count = 0
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            if time.monotonic() > deadline:
                raise TimeoutError("source_hash_timeout")
            count += len(block)
            result.update(block)
    return result.hexdigest(), count


def process_identity(pid):
    """Linux 同时记录启动时刻和退出状态；其他 POSIX 依靠真实父子关系。"""
    try:
        if sys.platform.startswith("linux"):
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return {"pid": pid, "mode": "linux_start_ticks", "start_ticks": fields[19], "state": fields[0]}
        os.kill(pid, 0)
        return {"pid": pid, "mode": "posix_parent_relation", "start_ticks": None, "state": "alive"}
    except (OSError, ValueError, IndexError):
        return None


def execute_analysis(source, config, directory):
    controller = process_identity(os.getpid())
    if controller is None or controller["state"] in {"Z", "X", "x"}:
        raise RuntimeError("无法绑定分析控制器身份")
    directory.mkdir(parents=True, exist_ok=False)
    write_json(
        directory / "request.json",
        {
            "video_path": source["video_path"],
            "analysis": config["analysis"],
            "schema_version": config.get("schema_version", SCHEMA_VERSION),
            "admission_policy": config["admission_policy"],
            "interval_policy": config.get("interval_policy", {}),
            "controller": controller,
        },
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLCONFIGDIR", str(directory.parent.parent / "runtime-cache" / "matplotlib"))
    process = None
    started = time.monotonic()

    def stop_worker():
        if process is not None and process.poll() is None:
            try:
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()

    try:
        with (directory / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "ego_pipeline.precheck.analyzer",
                    str(directory / "request.json"),
                    str(directory),
                ],
                stdout=subprocess.DEVNULL,
                stderr=log,
                env=env,
                start_new_session=True,
            )
            write_json(
                directory / "worker-launch.json",
                {
                    "controller": controller,
                    "worker": process_identity(process.pid),
                    "worker_pid": process.pid,
                    "expected_pgid": process.pid,
                    "started_at": time.time(),
                },
            )
            try:
                process.wait(timeout=config["analysis"]["timeout_s"])
            except subprocess.TimeoutExpired:
                stop_worker()
                return error_analysis("analysis_timeout"), time.monotonic() - started, None
        if process.returncode:
            result = error_analysis("analysis_worker_failed")
            result["worker_returncode"] = process.returncode
            result["worker_log"] = str(directory / "worker.log")
        else:
            result = json.loads((directory / "analysis.json").read_text())
    except (OSError, ValueError) as exc:
        stop_worker()
        result = error_analysis("analysis_worker_failed:" + type(exc).__name__)
    except BaseException:
        stop_worker()
        raise
    # RUSAGE_CHILDREN is shared by all controller threads and would count sibling
    # workers repeatedly. This worker's own measurement also includes its ffprobe child.
    worker_cost = result.get("cost")
    cpu = (
        worker_cost.get("cpu_seconds")
        if result.get("status") == "complete" and isinstance(worker_cost, dict)
        else None
    )
    if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or not math.isfinite(cpu) or cpu < 0:
        cpu = None
    return result, time.monotonic() - started, cpu


def load_snapshot(root):
    root = Path(root).resolve()
    snapshot = Path(json.loads((root / "latest.json").read_text())["snapshot"])
    if not snapshot.is_relative_to(root / "runs"):
        raise ValueError("预检快照路径无效")
    return (
        snapshot,
        read_jsonl(snapshot / "reports.jsonl"),
        validate_settings(json.loads((snapshot / "config.json").read_text())),
    )


def technical_identity(config):
    return {
        "technical_revision": config["technical_revision"],
        "max_pixels": config["analysis"]["max_pixels"],
        "timestamp_gap_s": config["interval_policy"]["timestamp_gap_s"],
        "source_timeline_schema": "ego.source-timeline.v1",
    }


def analysis_identity(config):
    versions = {}
    for package in ("av", "numpy", "Pillow", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "analyzer": ANALYZER_VERSION,
        "technical": technical_identity(config),
        "measurement": config["analysis"],
        "versions": versions,
        "code": {
            name: file_digest(Path(__file__).parent / name)
            for name in ("analyzer.py", "vision.py", "observations.py")
        },
    }


def error_analysis(code):
    return {
        "schema_version": SCHEMA_VERSION,
        "admission_policy": "technical_only",
        "status": "error",
        "media_invalid": False,
        "issues": [code],
        "coverage": {"decode": "incomplete"},
        "metrics": {},
        "metadata": {},
        "evidence": [],
        "metric_computation_status": "unavailable",
    }


def lookup_cache(root, key, schema_version=SCHEMA_VERSION):
    try:
        pointer = json.loads((root / "cache" / key / "success.json").read_text())
        directory = (root / pointer["directory"]).resolve()
        if not directory.is_relative_to((root / "attempts").resolve()):
            return None
        for name, sha in pointer["artifacts"].items():
            p = (directory / name).resolve()
            if not p.is_relative_to(directory) or file_digest(p) != sha:
                return None
        analysis = json.loads((directory / "analysis.json").read_text())
        if analysis.get("schema_version") != schema_version or analysis.get("status") != "complete":
            return None
        return analysis, directory
    except (OSError, ValueError, KeyError, TypeError):
        return None


def inspect_source(source, config, root, identity, force=False):
    thread_clock = getattr(time, "thread_time", None)
    clock = thread_clock or time.process_time
    started, cpu = time.monotonic(), clock()
    source = dict(source)
    source["sha256"] = None
    cost = {
        "hash_bytes_read": 0,
        "worker_cpu_seconds": 0.0,
        "worker_wall_seconds": 0.0,
        "analysis_cached": False,
        "worker_cpu_scope": "not_started_this_attempt",
        "controller_cpu_scope": "current_controller_thread"
        if thread_clock
        else "whole_controller_process_fallback; may_overlap_other_controller_work",
    }
    directory = root / "attempts" / uuid.uuid4().hex
    attempt_id = directory.name
    analysis, key = error_analysis("not_started"), None
    write_json(
        root / "attempt-ledger" / (attempt_id + ".json"),
        {
            "status": "running",
            "cost_status": "unsettled_unknown_until_controller_records_completion",
            "source": source,
            "started_at": time.time(),
            "controller": process_identity(os.getpid()),
            "execution_path": str(directory / "worker-execution.json"),
        },
    )
    try:
        before = source_stat(source["video_path"])
        source["size_bytes"] = before[2]
        sha, size = hash_source(source["video_path"], time.monotonic() + config["analysis"]["timeout_s"])
        cost["hash_bytes_read"] += size
        source["sha256"] = sha
        if before != source_stat(source["video_path"]):
            raise ValueError("source_changed_during_hash")
        key = digest({"source_sha256": sha, "recipe": identity})
        cached = None if force else lookup_cache(root, key)
        if cached:
            analysis, directory = cached
            cost["analysis_cached"] = True
        else:
            analysis, wall, worker_cpu = execute_analysis(source, config, directory)
            cost.update(
                worker_cpu_seconds=worker_cpu,
                worker_wall_seconds=wall,
                worker_cpu_scope="analysis_worker_and_ffprobe_child; excludes_interpreter_startup_and_imports",
            )
        after, size = hash_source(source["video_path"], time.monotonic() + config["analysis"]["timeout_s"])
        cost["hash_bytes_read"] += size
        if before != source_stat(source["video_path"]) or after != sha:
            analysis = error_analysis("source_changed_during_check")
        elif not cached and analysis.get("status") == "complete":
            files = [
                "analysis.json",
                *(
                    analysis[k]
                    for k in ("observations_path", "frame_timeline_path", "metrics_path")
                    if analysis.get(k)
                ),
            ]
            write_json(
                root / "cache" / key / "success.json",
                {
                    "directory": str(directory.relative_to(root)),
                    "artifacts": {name: file_digest(directory / name) for name in files},
                },
            )
    except (OSError, ValueError, RuntimeError) as exc:
        analysis = error_analysis("source_hash_timeout" if isinstance(exc, TimeoutError) else str(exc))
        cost["hash_bytes_read"] = None
    cost.update(
        wall_seconds=time.monotonic() - started,
        controller_cpu_seconds=clock() - cpu,
        decode_bytes_read=0 if cost["analysis_cached"] else analysis.get("cost", {}).get("decode_bytes_read"),
    )
    write_json(
        root / "attempt-ledger" / (attempt_id + ".json"),
        {"status": analysis["status"], "source": source, "cost": cost, "finished_at": time.time()},
    )
    from .intervals import evaluate
    from .v2_policy import archive_artifacts

    technical_key = digest({"source_sha256": source.get("sha256"), "recipe": technical_identity(config)})
    report = {
        "schema_version": SCHEMA_VERSION,
        "admission_policy": "technical_only",
        "source": source,
        "analysis_key": key,
        "technical_key": technical_key,
        "analysis": analysis,
        "analysis_dir": str(directory),
        "policy_key": current_policy_key(config),
        "rules_revision": config["technical_revision"],
        "cost": cost,
        "created_at": time.time(),
        "technical_policy": config["interval_policy"],
        "routes": evaluate(analysis, directory, config),
        "quality_accuracy_claim": False,
        "validation_status": "engineering_only",
    }
    report["report_id"] = digest(
        {
            "source": source,
            "technical_key": technical_key,
            "analysis_key": key,
            "policy_key": report["policy_key"],
        }
    )
    report["analysis_artifacts"] = archive_artifacts(report)
    return report


def finish_batch(root, reports, config, cost):
    from .v2_policy import deduplicate_intervals

    deduplicate_intervals(reports)
    snapshot = root / "runs" / uuid.uuid4().hex
    result = publish(snapshot, reports, config, cost)
    write_json(root / "latest.json", {"snapshot": str(snapshot), "summary": result})
    return result


def run_precheck(*, input_dir=None, manifest=None, output, config, force=False):
    config = validate_settings(config)
    root = Path(output).resolve()
    sources = collect_sources(input_dir=input_dir, manifest=manifest, output=root)
    with output_lock(root):
        started = time.monotonic()
        identity = analysis_identity(config)
        reports = []
        for i, source in enumerate(sources):
            report = inspect_source(source, config, root, identity, force)
            reports.append(report)
            print(f"技术扫描 {i + 1}/{len(sources)}：{source['source_id']}", file=sys.stderr)
        costs = [r["cost"] for r in reports]

        def total(k):
            vals = [c.get(k) for c in costs]
            return sum(vals) if all(isinstance(v, (int, float)) for v in vals) else None

        cost = {
            k: total(k)
            for k in (
                "hash_bytes_read",
                "decode_bytes_read",
                "worker_cpu_seconds",
                "worker_wall_seconds",
                "controller_cpu_seconds",
            )
        }
        cost.update(
            wall_seconds=time.monotonic() - started,
            analysis_cache_hits=sum(c["analysis_cached"] for c in costs),
        )
        return finish_batch(root, reports, config, cost)


def verify_admission(entry, *, route, config):
    from .v2_policy import verify_interval_admission

    config = validate_settings(config)
    if entry.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("旧准入契约已退役，需要新版技术扫描")
    return verify_interval_admission(entry, route=route, config=config)
