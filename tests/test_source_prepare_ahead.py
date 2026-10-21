"""提前索引只改变执行顺序，不扩大几何源槽或改变片段产物。"""
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline import long_video
from ego_pipeline.config import load_config, validate_long_video
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import artifact


def setup(tmp_path, count=4):
    sessions = [replace(read_sessions(generate_demo(tmp_path / f"input-{i}", seconds=1, fps=30 + i))[0],
                        session_id=f"source-{i}") for i in range(count)]
    config = load_config()
    config.update(scheduler="streaming", task_key_version=2, max_retries=0, retry_backoff_s=0)
    config["long_video"].update(enabled=True, target_s=.6, hand_chunk_s=.3,
                                source_slots=2, source_prepare_ahead=1)
    config["streaming"].update(active_sessions=4, in_flight=8, deadline_after_s=15)
    config["cache_dir"] = str(tmp_path / "cache")
    return sessions, config


def test_prepare_overlaps_but_geometry_waits_for_source_slot(tmp_path, monkeypatch):
    sessions, config = setup(tmp_path)
    indexed = threading.Event()
    original = OperatorRunner._execute

    def execute(self, task, output):
        if task.stage == "camera" and task.inputs["session"]["clip"]["source_id"] in {"source-0", "source-1"}:
            assert indexed.wait(5), "第三个源的索引应在前两个源的几何完成前运行"
        result = original(self, task, output)
        if task.stage == "index" and task.session_id == "source-2":
            indexed.set()
        return result

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["failed"] == result["failed_sources"] == 0
    assert result["termination_reason"] == "completed"
    assert result["peak_active_sources"] == 2 and result["peak_preparing_sources"] == 1
    assert result["peak_in_flight"] <= 8
    admissions = result["source_admissions"]
    assert [row["source_id"] for row in admissions] == [s.session_id for s in sessions]
    promoted = [row["geometry_admitted_at"] for row in admissions]
    assert promoted == sorted(promoted)
    metrics = result["task_metrics"]
    source_exports = {}
    for row in result["sessions"].values():
        parent = row["clip"]["source_id"]
        source_exports[parent] = max(source_exports.get(parent, 0), row["execution"]["worker_finished_at"])
    first_slot_free = min(source_exports["source-0"], source_exports["source-1"])
    third_index = next(row for row in metrics if row["session_id"] == "source-2" and row["stage"] == "index")
    assert third_index["execution"]["worker_finished_at"] < first_slot_free <= promoted[2]
    # 预备源不能提前标定，也不能提前发布虚拟片段。
    for row in metrics:
        parent = result["sessions"].get(row["session_id"], {}).get("clip", {}).get("source_id", row["session_id"])
        if parent == "source-2" and row is not third_index:
            assert row["execution"]["worker_started_at"] >= promoted[2]
    assert not list((tmp_path / "cache").glob("*.mp4"))


def test_outputs_and_resume_identity_unchanged(tmp_path):
    sessions, config = setup(tmp_path, 3)
    config["long_video"]["source_prepare_ahead"] = 0
    baseline = run_pipeline(sessions, config, tmp_path / "baseline", lambda _: None)
    config["long_video"]["source_prepare_ahead"] = 1
    candidate = run_pipeline(sessions, config, tmp_path / "candidate", lambda _: None)
    for result in (baseline, candidate):
        assert result["termination_reason"] == "completed"
        assert result["failed"] == result["failed_sources"] == 0
        assert result["succeeded"] > 0 and len(result["sources"]) == len(sessions)
    assert baseline["sources"] == candidate["sources"]
    assert baseline["sessions"].keys() == candidate["sessions"].keys()
    for sid, left in baseline["sessions"].items():
        for name in ("labels", "hands"):
            with np.load(artifact(left, name), allow_pickle=False) as a, np.load(artifact(candidate["sessions"][sid], name), allow_pickle=False) as b:
                assert set(a.files) == set(b.files)
                for key in a.files:
                    assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype
                    assert a[key].tobytes() == b[key].tobytes(), (sid, name, key)
    resumed = run_pipeline(sessions, config, tmp_path / "baseline", lambda _: None)
    assert resumed["cached_tasks"] == baseline["task_count"]


@pytest.mark.parametrize("stage", ["fingerprint", "index"])
def test_failed_preparation_does_not_block_next_source(tmp_path, monkeypatch, stage):
    sessions, config = setup(tmp_path)
    original, prepare = OperatorRunner._execute, long_video._prepare_source

    def execute(self, task, output):
        if stage == "index" and task.stage == stage and task.session_id == "source-2":
            raise ValueError("独立的预备索引失败")
        return original(self, task, output)

    def fingerprint(session, config, cache, queued_at):
        if stage == "fingerprint" and session.session_id == "source-2":
            raise OSError("独立的预备指纹失败")
        return prepare(session, config, cache, queued_at)

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    monkeypatch.setattr(long_video, "_prepare_source", fingerprint)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["termination_reason"] == "completed"
    assert result["sources"]["source-2"]["status"] == "failed"
    assert all(result["sources"][f"source-{i}"]["status"] == "succeeded" for i in (0, 1, 3))
    assert not list((tmp_path / "cache").glob("*.mp4"))


def test_deadline_keeps_prepared_source_incomplete_without_starting_geometry(tmp_path, monkeypatch):
    sessions, config = setup(tmp_path, 3)
    clock = [time.time()]
    monkeypatch.setattr(long_video, "time", SimpleNamespace(time=lambda: clock[0], sleep=time.sleep,
                                                           monotonic=time.monotonic))
    original = OperatorRunner._execute

    def execute(self, task, output):
        result = original(self, task, output)
        if task.stage == "index" and task.session_id == "source-2":
            clock[0] += 20
        return result

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["termination_reason"] == "deadline"
    assert result["sources"]["source-2"]["status"] == "incomplete"
    assert result["source_admissions"][2]["geometry_admitted_at"] is None
    # 尚未确认结束的索引/几何可能仍在用缓存，截止不能提前清掉文件。
    for p in (tmp_path / "cache").glob("references-*.json"):
        assert all((tmp_path / "cache" / (key + ".mp4")).is_file()
                   for key in json.loads(p.read_text())["refs"])


@pytest.mark.parametrize("value", [True, -1, 2, 1.0, "1", None])
def test_prepare_ahead_rejects_unbounded_or_ambiguous_values(value):
    config = load_config()
    assert config["long_video"]["source_prepare_ahead"] == 0
    config["long_video"]["source_prepare_ahead"] = value
    with pytest.raises(ValueError, match="source_prepare_ahead"):
        validate_long_video(config)


def test_unsubmitted_fingerprint_releases_once_after_deadline(tmp_path, monkeypatch):
    sessions, config = setup(tmp_path, 3)
    entered, release = threading.Event(), threading.Event()
    clock = [time.time()]
    monkeypatch.setattr(long_video, "time", SimpleNamespace(time=lambda: clock[0], sleep=time.sleep,
                                                           monotonic=time.monotonic))
    original = long_video._prepare_source
    expected = tmp_path / "cache" / (sessions[2].fingerprints()["video_path"] + ".mp4")

    def prepare(session, config, cache, queued_at):
        value = original(session, config, cache, queued_at)
        if session.session_id == "source-2":
            entered.set()
            clock[0] += 20
            assert release.wait(10)
        return value

    monkeypatch.setattr(long_video, "_prepare_source", prepare)
    try:
        result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
        assert entered.is_set() and result["termination_reason"] == "deadline"
        assert expected.is_file(), "未结束的指纹准备仍持有缓存引用"
    finally:
        release.set()
    until = time.monotonic() + 5
    while expected.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert not expected.exists()


def test_prepared_index_retry_is_bounded_and_other_sources_finish(tmp_path, monkeypatch):
    sessions, config = setup(tmp_path, 3)
    config["max_retries"] = 1
    original, attempts = OperatorRunner._execute, []

    def execute(self, task, output):
        if task.stage == "index" and task.session_id == "source-2":
            attempts.append(task.key)
            if len(attempts) == 1:
                raise OSError("一次可重试的索引错误")
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert result["termination_reason"] == "completed" and result["failed_sources"] == 0
    assert result["peak_active_sources"] == 2 and result["peak_preparing_sources"] == 1


def test_three_sources_split_limits_preserve_outputs(tmp_path):
    sessions, config = setup(tmp_path, 3)
    config['long_video'].update(source_slots=3, source_prepare_ahead=0)
    config['streaming'].update(in_flight=1, in_flight_cpu=2, in_flight_geometry=2)
    result = run_pipeline(sessions, config, tmp_path / 'run', lambda _: None)
    assert result['termination_reason'] == 'completed'
    assert result['peak_active_sources'] == 3
    assert result['peak_preparing_sources'] == 0
    assert result['failed_sources'] == result['failed'] == 0
    # Demo backends are CPU-only: fingerprints and all stages share the CPU quota.
    assert 1 < result['peak_in_flight'] <= 2
    assert all(r['status'] == 'succeeded' for r in result['sources'].values())
