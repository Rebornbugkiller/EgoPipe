import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.report import build_report, capacity_budget
from ego_pipeline.store import TaskStore, artifact


def test_end_to_end_resume_and_imported_asset_invalidation(tmp_path):
    manifest = generate_demo(tmp_path / "input", seconds=1)
    config = load_config()
    config["hand_chunk_frames"] = 11
    root = tmp_path / "results"
    first = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert first["succeeded"] == 1 and first["cached_tasks"] == 0
    export = first["sessions"]["synthetic-demo"]
    with np.load(artifact(export, "labels"), allow_pickle=False) as labels:
        assert labels["features_57d"].shape == (30, 57)
        assert labels["valid"].shape == (30, 3)
        assert np.isnan(labels["features_57d"][10:13, 33:]).all()
        assert labels["hand_inferred"][:, 0].sum() == 2
    second = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert second["cached_tasks"] == second["task_count"]
    # 只改导入的手部预测：手部及其下游失效，索引和标定继续复用。
    hands = tmp_path / "input" / "hands.npz"
    with np.load(hands, allow_pickle=True) as loaded:
        payload = {name: loaded[name] for name in loaded.files}
    payload["valid"] = np.zeros_like(payload["valid"])
    np.savez(hands, **payload)
    third = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert third["succeeded"] == 1
    assert 0 < third["cached_tasks"] < third["task_count"]  # 索引、标定等上游仍命中缓存。
    report = build_report(root)
    assert report["production_forecast"]["eligible"] is False
    assert report["production_forecast"]["projected_days_including_reserve"] is None


class CountingRunner(OperatorRunner):
    def __init__(self, root, fail_once=False):
        super().__init__(str(root), {**load_config(), "retry_backoff_s": 0})
        self.calls = 0
        self.fail_once = fail_once

    def _execute(self, task, output):
        self.calls += 1
        if self.fail_once and self.calls == 1:
            raise OSError("模拟瞬时 EFS 错误")
        path = output / "data.txt"
        path.write_text("checked result")
        return {"data": str(path)}, {}


def test_retry_commit_and_corrupted_cache_recovery(tmp_path):
    task = Task("example", "test", {}, {"model_version": "v1"}, resources=Resources())
    runner = CountingRunner(tmp_path, fail_once=True)
    result = runner.run(task.to_dict())
    assert result["status"] == "succeeded" and runner.calls == 2
    assert len(TaskStore(tmp_path).records()) == 2
    assert runner.run(task.to_dict())["cached"] is True
    Path(artifact(result, "data")).write_text("corrupt")
    repaired = runner.run(task.to_dict())
    assert not repaired["cached"] and runner.calls == 3
    assert Path(artifact(repaired, "data")).read_text() == "checked result"


def test_dead_worker_lock_is_released_and_uncommitted_output_not_reused(tmp_path):
    task = Task("example", "test", {}, {})
    script = """
import os, sys, json
from ego_pipeline.store import TaskStore
from ego_pipeline.contracts import Task
s=TaskStore(sys.argv[1]); t=Task.from_dict(json.loads(sys.argv[2]))
with s.lock(t.key):
    _, out=s.begin(t)
    (out/'half.txt').write_text('unfinished')
    os._exit(9)
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), json.dumps(task.to_dict())], env=env
    )
    assert process.returncode == 9
    assert TaskStore(tmp_path).lookup(task.key) is None
    recovered = CountingRunner(tmp_path).run(task.to_dict())
    assert recovered["status"] == "succeeded" and not recovered["cached"]
    assert len(TaskStore(tmp_path).records()) == 2


def test_failed_video_does_not_prevent_other_session(tmp_path):
    manifest = generate_demo(tmp_path / "input", seconds=1)
    bad = tmp_path / "input" / "bad.mp4"
    bad.write_text("not a movie")
    with manifest.open("a") as stream:
        stream.write(json.dumps({"session_id": "bad", "video_path": "bad.mp4"}) + "\n")
    result = run_pipeline(read_sessions(manifest), load_config(), tmp_path / "out", progress=lambda _: None)
    assert result["succeeded"] == 1 and result["failed"] == 1
    assert result["sessions"]["bad"]["stage"] == "index"


def test_budget_is_not_per_model():
    result = capacity_budget()
    assert result["frames_at_30fps"] == 1_080_000_000
    assert result["usable_gpu_hours"] == 9216
    assert np.isclose(result["max_gpu_hours_per_video_hour"], 0.9216)
    assert np.isclose(result["required_operating_video_hours_per_hour"], 17.36111111)
