"""目录／清单入口、内容缓存、复核历史和下游准入核对。"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import resource
import signal
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..contracts import digest, file_digest
from ..store import write_json
from . import ANALYZER_VERSION, ROUTES, SCHEMA_VERSION
from .output import publish
from .policy import apply_reviews, deduplicate, evaluate_policy, review_kind, reviewable
from .settings import validate_settings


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
        raw = [{"video_path": str(p)} for p in sorted(directory.rglob("*"))
               if p.suffix.lower() == ".mp4" and p.is_file()
               and (output is None or not p.resolve().is_relative_to(Path(output).resolve()))]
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
        sources.append({"source_id": sid, "video_path": str(path), "input_path": str(input_path),
                        "provenance": provenance})
    if not sources:
        raise ValueError("没有找到 MP4 文件／视频清单为空")
    return sources


@contextmanager
def output_lock(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".precheck.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一预检输出目录正在被其他进程使用") from exc
        try:
            yield root
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def analysis_identity(config):
    settings = dict(config["analysis"])
    settings["model_path"] = bool(settings["model_path"])
    versions = {}
    for package in ("av", "numpy", "Pillow", "mediapipe", "opencv-python", "opencv-python-headless", "opencv-contrib-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        versions["ffprobe"] = subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=10,
                                             check=True, text=True).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        versions["ffprobe"] = None
    code = {name: file_digest(Path(__file__).parent / name)
            for name in ("analyzer.py", "vision.py", "settings.py", "__init__.py")}
    return {"analyzer": ANALYZER_VERSION, "settings": settings, "versions": versions, "code": code}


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


def error_analysis(code):
    return {"schema_version": SCHEMA_VERSION, "status": "error", "media_invalid": False,
            "issues": [code], "coverage": {"decode": "incomplete"}, "metrics": {}, "metadata": {},
            "hand_status": "unavailable", "evidence": []}


def lookup_cache(root, key):
    pointer = root / "cache" / key / "success.json"
    try:
        cache = json.loads(pointer.read_text())
        directory = root / cache["directory"]
        if not directory.resolve().is_relative_to(root / "attempts"):
            return None
        if "analysis.json" not in cache["artifacts"]:
            return None
        for name, sha in cache["artifacts"].items():
            path = directory / name
            if not path.resolve().is_relative_to(directory) or file_digest(path) != sha:
                return None
        analysis = json.loads((directory / "analysis.json").read_text())
        if analysis["schema_version"] != SCHEMA_VERSION or analysis["status"] != "complete":
            return None
        if analysis.get("hand_status") == "error":
            return None
        if any(e["path"] not in cache["artifacts"] for e in analysis.get("evidence", [])):
            return None
        return analysis, directory
    except (OSError, ValueError, KeyError, TypeError):
        return None


def execute_analysis(source, config, directory):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "request.json", {"video_path": source["video_path"], "analysis": config["analysis"]})
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLCONFIGDIR", str(directory.parent.parent / "runtime-cache" / "matplotlib"))
    process = None
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    try:
        with (directory / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "ego_pipeline.precheck.analyzer",
                str(directory / "request.json"), str(directory)], stdout=subprocess.DEVNULL, stderr=log,
                env=env, start_new_session=True)
            try:
                process.wait(timeout=config["analysis"]["timeout_s"])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return error_analysis("analysis_timeout"), time.monotonic() - started, None
        if process.returncode:
            result = error_analysis("analysis_worker_failed")
            result["worker_returncode"] = process.returncode
            result["worker_log"] = str(directory / "worker.log")
        else:
            result = json.loads((directory / "analysis.json").read_text())
    except (OSError, ValueError) as exc:
        result = error_analysis("analysis_worker_failed:" + type(exc).__name__)
    except BaseException:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return result, time.monotonic() - started, after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime


def inspect_source(source, config, root, identity, force=False):
    started, cpu = time.monotonic(), time.process_time()
    source = dict(source)
    source["sha256"] = None
    cost = {"hash_bytes_read": 0, "worker_cpu_seconds": 0., "worker_wall_seconds": 0., "analysis_cached": False}
    directory = root / "attempts" / uuid.uuid4().hex
    attempt_id = directory.name
    analysis, key = error_analysis("not_started"), None
    error_code, hashing = "source_unreadable", False
    write_json(root / "attempt-ledger" / (attempt_id + ".json"),
               {"status": "running", "source": source, "started_at": time.time()})
    try:
        before = source_stat(source["video_path"])
        source["size_bytes"] = before[2]
        error_code, hashing = "source_hash_failed", True
        sha, size = hash_source(source["video_path"], time.monotonic() + config["analysis"]["timeout_s"])
        hashing = False
        cost["hash_bytes_read"] += size
        source["sha256"] = sha
        if before != source_stat(source["video_path"]):
            error_code = "source_changed_during_hash"
            raise RuntimeError("source_changed_during_hash")
        key = digest({"source_sha256": sha, "recipe": identity})
        if config["analysis"]["model_path"]:
            error_code = "hand_model_missing_or_unreadable"
            if file_digest(config["analysis"]["model_path"]) != config["analysis"]["model_sha256"]:
                error_code = "hand_model_hash_mismatch"
                raise ValueError("model_hash_mismatch")
        error_code = "analysis_cache_or_worker_failed"
        cached = None if force else lookup_cache(root, key)
        if cached:
            analysis, directory = cached
            cost["analysis_cached"] = True
        else:
            analysis, wall, worker_cpu = execute_analysis(source, config, directory)
            cost.update(worker_cpu_seconds=worker_cpu, worker_wall_seconds=wall)
        # A second full hash detects changes even when size/mtime have been restored.
        error_code, hashing = "source_verification_failed", True
        after_sha, size = hash_source(source["video_path"], time.monotonic() + config["analysis"]["timeout_s"])
        hashing = False
        cost["hash_bytes_read"] += size
        if before != source_stat(source["video_path"]) or after_sha != sha:
            analysis = error_analysis("source_changed_during_check")
        elif (not cached and analysis.get("status") == "complete" and analysis.get("hand_status") != "error"):
            files = ["analysis.json", *(e["path"] for e in analysis.get("evidence", []))]
            write_json(root / "cache" / key / "success.json", {
                "directory": str(directory.relative_to(root)), "artifacts": {f: file_digest(directory / f) for f in files}})
    except (OSError, ValueError, RuntimeError) as exc:
        analysis = error_analysis("source_hash_timeout" if isinstance(exc, TimeoutError) else error_code)
        if hashing:
            cost["hash_bytes_read"] = None
    cost.update(wall_seconds=time.monotonic() - started, controller_cpu_seconds=time.process_time() - cpu,
                scope="this_attempt_only; analysis.cost is historical on cache hits")
    if not cost["analysis_cached"]:
        cost["decode_bytes_read"] = analysis.get("cost", {}).get("decode_bytes_read")
    else:
        cost["decode_bytes_read"] = 0
    write_json(root / "attempt-ledger" / (attempt_id + ".json"),
               {"status": analysis["status"], "source": source, "cost": cost, "finished_at": time.time()})
    policy_key = digest(config["rules"])
    return {"schema_version": SCHEMA_VERSION, "source": source, "analysis_key": key,
            "analysis": analysis, "analysis_dir": str(directory), "policy_key": policy_key,
            "rules_revision": config["rules"]["revision"], "cost": cost, "created_at": time.time(),
            "report_id": digest({"source": source, "analysis_key": key, "policy_key": policy_key}),
            "routes": evaluate_policy(analysis, config["rules"])}


def reviews_history(root):
    path = root / "reviews.json"
    return json.loads(path.read_text()) if path.exists() else []


def finish_batch(root, reports, config, cost):
    apply_reviews(reports, reviews_history(root))
    deduplicate(reports)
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
            print(f"预检 {i + 1}/{len(sources)}：{source['source_id']} "
                  + ", ".join(f"{r}={report['routes'][r]['decision']}" for r in ROUTES), file=sys.stderr)
        cpu = [r["cost"]["worker_cpu_seconds"] for r in reports]
        hash_bytes = [r["cost"]["hash_bytes_read"] for r in reports]
        video_seconds = sum(r["analysis"].get("metadata", {}).get("duration_s", 0) for r in reports)
        controller_cpu = sum(r["cost"]["controller_cpu_seconds"] for r in reports)
        cost = {"wall_seconds": time.monotonic() - started,
                "worker_cpu_seconds": sum(cpu) if all(c is not None for c in cpu) else None,
                "controller_cpu_seconds": controller_cpu,
                "hash_bytes_read": sum(hash_bytes) if all(b is not None for b in hash_bytes) else None,
                "known_source_video_seconds": video_seconds,
                "cpu_seconds_per_known_source_hour": (controller_cpu + sum(cpu)) / (video_seconds / 3600)
                if video_seconds and all(c is not None for c in cpu) else None,
                "analysis_cache_hits": sum(r["cost"]["analysis_cached"] for r in reports),
                "scope": "current_batch; all attempts including prior failures retained in attempt-ledger",
                "money": None, "physical_io_bytes": None}
        return finish_batch(root, reports, config, cost)


def load_snapshot(root):
    root = Path(root).resolve()
    snapshot = Path(json.loads((root / "latest.json").read_text())["snapshot"])
    if not snapshot.is_relative_to(root / "runs"):
        raise ValueError("预检快照路径无效")
    return snapshot, read_jsonl(snapshot / "reports.jsonl"), json.loads((snapshot / "config.json").read_text())


class ReviewConflict(ValueError):
    """当前批次已变化，客户端必须重新加载后再提交。"""


def import_reviews(root, review_file):
    return import_review_records(root, read_jsonl(review_file))


def import_review_records(root, incoming, *, expected_snapshot=None):
    """文件导入和浏览器复核共用同一事务，批次检查必须在写锁内。"""
    with output_lock(root) as root:
        current, reports, config = load_snapshot(root)
        if expected_snapshot is not None and current.name != expected_snapshot:
            raise ReviewConflict("批次已更新，请刷新后核对最新结论再提交")
        by_id = {r["report_id"]: r for r in reports}
        history = reviews_history(root)
        if not isinstance(incoming, list) or not incoming:
            raise ValueError("复核清单为空")
        for item in incoming:
            if not isinstance(item, dict):
                raise ValueError("复核记录必须是对象")
            kind = review_kind(item)
            report = by_id.get(item.get("report_id"))
            if report is None:
                raise ValueError("复核必须引用当前报告 report_id")
            allowed = ("pass", "exclude", "review") if kind == "ai" else ("pass", "exclude")
            if item.get("route") not in ROUTES or item.get("decision") not in allowed:
                raise ValueError("复核 route／decision 无效")
            if any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("reviewer", "evidence")):
                raise ValueError("复核必须提供 reviewer 和 evidence")
            if (item.get("source_sha256") != report["source"]["sha256"]
                    or item.get("rules_revision") != report["rules_revision"]):
                raise ValueError("复核源指纹或规则版本不一致")
            if item["decision"] == "pass" and not reviewable(report, item["route"]):
                raise ValueError("损坏、检测失败、覆盖不足或显示／时间轴异常不能通过复核改成通过")
            if file_digest(report["source"]["video_path"]) != item["source_sha256"]:
                raise ValueError("源文件已变化，请重新预检")
            history.append({**item, "review_kind": kind,
                            "review_id": uuid.uuid4().hex, "reviewed_at": time.time()})
        # Rebuild from policy, rather than retaining a previous duplicate/manual decision.
        reports = copy.deepcopy(reports)
        for report in reports:
            report["routes"] = evaluate_policy(report["analysis"], config["rules"])
        write_json(root / "reviews.json", history)
        return finish_batch(root, reports, config, {"scope": "review_republication", "money": None})


def verify_admission(entry, *, route, config):
    """消费方在提交前调用；显式要求当前配置，完整核对源文件和当前快照。"""
    config = validate_settings(config)
    if (route not in ROUTES or config["mode"] != "enforce" or entry.get("route") != route
            or entry.get("decision") != "pass" or entry.get("schema_version") != SCHEMA_VERSION
            or entry.get("policy_key") != digest(config["rules"])):
        raise ValueError("准入用途、模式或当前规则不匹配")
    snapshot = Path(entry["snapshot"]).resolve()
    root = snapshot.parent.parent
    latest, _, saved_config = load_snapshot(root)
    if latest != snapshot:
        raise ValueError("旧批次清单已经失效，请读取 latest.json")
    if saved_config["mode"] != "enforce":
        raise ValueError("报告模式的候选清单不能提交标注")
    report_path = snapshot / "reports" / (entry["source_id"] + ".json")
    if not report_path.resolve().is_relative_to(snapshot / "reports"):
        raise ValueError("准入报告路径无效")
    report = json.loads(report_path.read_text())
    if (report["report_id"] != entry.get("report_id") or report["routes"][route]["decision"] != "pass"
            or report["source"]["video_path"] != entry.get("video_path")
            or report["source"]["sha256"] != entry.get("source_sha256")):
        raise ValueError("准入记录与报告不一致")
    expected_key = digest({"source_sha256": entry["source_sha256"], "recipe": analysis_identity(config)})
    if expected_key != report["analysis_key"] or entry.get("analysis_key") != expected_key:
        raise ValueError("检测配方／模型／运行时版本已变化，需重新预检")
    before = source_stat(entry["video_path"])
    if file_digest(entry["video_path"]) != entry["source_sha256"] or before != source_stat(entry["video_path"]):
        raise ValueError("源文件已变化，准入失效")
    if config["analysis"]["model_path"] and file_digest(config["analysis"]["model_path"]) != config["analysis"]["model_sha256"]:
        raise ValueError("模型文件已变化")
    return True
