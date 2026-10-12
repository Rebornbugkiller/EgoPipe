import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from ego_pipeline import long_video, streaming, task_identity
from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import write_json


def settings(long_enabled=True):
    config = load_config()
    config.update(scheduler="streaming", max_retries=0, retry_backoff_s=0, task_key_version=2)
    config["long_video"].update(enabled=long_enabled, target_s=.5, hand_chunk_s=.2)
    config["streaming"].update(active_sessions=2, deadline_after_s=10)
    return config


def test_long_video_hashes_model_quality_once_per_run_not_per_dispatch(tmp_path, monkeypatch):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    weights = tmp_path / "fixture-weights.bin"
    weights.write_bytes(b"CPU imported backend; this asset tests task identity only")
    config = settings()
    config["stages"]["camera"]["weights"] = str(weights)
    calls = Counter()
    original = task_identity.file_digest

    def observed(path):
        calls[str(path)] += 1
        return original(path)

    monkeypatch.setattr(task_identity, "file_digest", observed)
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 4 and result["task_count"] > 20
    assert calls[str(weights)] == 1
    assert "_logical_stage_config" not in config
    assert result["config"]["_logical_stage_config"]["camera"]["weights"] == {
        "content_sha256": original(weights),
    }
    # 执行并发变化仍复用相同语义身份；再次运行只在准备阶段重读一次。
    config["streaming"]["active_sessions"] = 1
    resumed = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert resumed["succeeded"] == 4 and resumed["cached_tasks"] == resumed["task_count"]
    assert calls[str(weights)] == 2

