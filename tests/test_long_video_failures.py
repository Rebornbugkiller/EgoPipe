import json
import time
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ego_pipeline import long_video
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Session, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline


def settings():
    config = load_config()
    config.update(scheduler="streaming", max_retries=0, retry_backoff_s=0, task_key_version=2)
    config["long_video"].update(enabled=True, target_s=1., hand_chunk_s=.4, source_slots=2)
    config["streaming"].update(active_sessions=2, deadline_after_s=10)
    return config


def sources(tmp_path):
    first = read_sessions(generate_demo(tmp_path / "input", seconds=4))[0]
    return [replace(first, session_id="source-a"), replace(first, session_id="source-b")]


def test_source_fingerprint_is_not_repeated_for_virtual_clips(tmp_path, monkeypatch):
    sessions = sources(tmp_path)[:1]
    calls = Counter()
    original = Session.fingerprints

    def counted(self):
        calls[self.session_id] += 1
        return original(self)

    monkeypatch.setattr(Session, "fingerprints", counted)
    result = run_pipeline(sessions, settings(), tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 4
    assert calls == {"source-a": 1}


@pytest.mark.parametrize("source_slots", [1, 2])
@pytest.mark.parametrize("prepare_ahead", [0, 1])
def test_same_fingerprint_sources_reuse_live_workers_and_release_cache_safely(tmp_path, source_slots, prepare_ahead):
    sessions = sources(tmp_path)
    config = settings()
    config["long_video"]["source_slots"] = source_slots
    config["long_video"]["source_prepare_ahead"] = prepare_ahead
    config["cache_dir"] = str(tmp_path / "cache")
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 8 and result["failed"] == result["failed_sources"] == 0
    assert {s["status"] for s in result["sources"].values()} == {"succeeded"}
    assert result["termination_reason"] == "completed"
    assert not list((tmp_path / "cache").glob("*.mp4"))
    assert all(not json.loads(path.read_text())["refs"] for path in (tmp_path / "cache").glob("references-*.json"))


@pytest.mark.parametrize("stage", ["fingerprint", "index", "calibration"])
def test_source_failure_does_not_block_other_source(tmp_path, monkeypatch, stage):
    sessions = sources(tmp_path)
    # 第二份源标定内容不同，避免故障注入被内容寻址缓存视为同一个任务。
    alternate = tmp_path / "alternate-calibration.json"
    calibration = json.loads(open(sessions[1].calibration_path).read())
    calibration["note"] = "independent source"
    alternate.write_text(json.dumps(calibration))
    sessions[1] = replace(sessions[1], calibration_path=str(alternate))
    original_execute, original_fingerprint = OperatorRunner._execute, Session.fingerprints

    def fail_execute(self, task, output):
        if task.session_id == "source-a" and task.stage == stage:
            raise ValueError("source stage failed")
        return original_execute(self, task, output)

    def fail_fingerprint(self):
        if self.session_id == "source-a" and stage == "fingerprint":
            raise OSError("source read failed")
        return original_fingerprint(self)

    monkeypatch.setattr(OperatorRunner, "_execute", fail_execute)
    monkeypatch.setattr(Session, "fingerprints", fail_fingerprint)
    result = run_pipeline(sessions, settings(), tmp_path / "run", lambda _: None)
    assert result["sources"]["source-a"]["status"] == "failed"
    assert result["sources"]["source-b"]["status"] == "succeeded"
    assert result["succeeded"] == 4 and result["termination_reason"] == "completed"


def test_clip_failure_is_isolated_and_source_reports_partial_success(tmp_path, monkeypatch):
    """片段级失败只留在该片段，其他片段照常成功，源按 partial_success 收口。"""
    sessions = sources(tmp_path)[:1]
    config = settings()
    original, attempted = OperatorRunner._execute, []

    def clip_result(self, task, output):
        if task.stage != "camera":
            return original(self, task, output)
        attempted.append(task.session_id)
        if len(attempted) == 2:
            raise ValueError("clip camera failed")
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", clip_result)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["failed"] == 1 and result["succeeded"] == 3
    assert len(attempted) == 4
    failed = [sid for sid, row in result["sessions"].items() if row["status"] == "failed"]
    assert failed == [attempted[1]]
    assert result["sources"]["source-a"]["status"] == "partial_success"


def test_deadline_before_admission_never_claims_complete_output(tmp_path):
    config = settings()
    config["streaming"]["deadline_after_s"] = 0
    result = run_pipeline(sources(tmp_path), config, tmp_path / "run", lambda _: None)
    assert result["termination_reason"] == "deadline"
    assert result["succeeded"] == 0 and result["completed_video_hours"] == 0
    assert {s["status"] for s in result["sources"].values()} == {"not_started"}


def test_deadline_during_clip_work_keeps_incomplete_distinct_from_failed(tmp_path, monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(long_video, "time", SimpleNamespace(
        time=lambda: clock[0], sleep=time.sleep, monotonic=time.monotonic))
    config = settings()
    config["streaming"]["deadline_after_s"] = 1
    original = OperatorRunner._execute

    def cross_deadline(self, task, output):
        value = original(self, task, output)
        if task.stage == "camera":
            clock[0] += 2
        return value

    monkeypatch.setattr(OperatorRunner, "_execute", cross_deadline)
    result = run_pipeline(sources(tmp_path)[:1], config, tmp_path / "run", lambda _: None)
    assert result["termination_reason"] == "deadline"
    assert result["failed"] == 0 and result["succeeded"] < 4
    assert result["incomplete"] + result["not_started"] > 0
    assert result["sources"]["source-a"]["status"] == "incomplete"
