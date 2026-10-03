"""候选复测器的预算、输入核验和真实持久账本恢复；不代表模型质量。"""

import importlib.util
import json
import time
import urllib.request
from pathlib import Path

import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.store import write_json


@pytest.fixture
def repair():
    path = Path(__file__).resolve().parents[1] / "scripts/verify_embodied_repair.py"
    spec = importlib.util.spec_from_file_location("repair_verification", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prepared_input(tmp_path):
    directory = tmp_path / "short-fixture-input"
    directory.mkdir()
    video = tmp_path / "source.mp4"
    video.write_bytes(b"explicit synthetic fixture, not model quality evidence")
    index = {"video_path": str(video), "duration_s": 60., "start_s": 3., "end_s": 63.,
             "timestamps_s": list(range(3, 63)), "frame_count": 60, "width": 8, "height": 8}
    write_json(directory / "index.json", index)
    write_json(directory / "input.json", {"video_path": str(video), "source_sha256": file_digest(video),
                                          "index_sha256": file_digest(directory / "index.json")})
    return directory


@pytest.fixture
def gate(tmp_path, monkeypatch):
    now = time.time()
    state = {"round_id": "test-round", "started_at": now - 1, "deadline": now + 100,
             "caption_gate_deadline": now + 70, "status": "running"}
    path = tmp_path / "state.json"
    write_json(path, state)
    for key, value in {"EGO_CAPTION_GATE_STATE": path, "EGO_CAPTION_GATE_ROUND_ID": "test-round",
                       "EGO_RUN_DEADLINE": state["deadline"],
                       "EGO_CAPTION_GATE_DEADLINE": state["caption_gate_deadline"]}.items():
        monkeypatch.setenv(key, str(value))
    return path, state


def config():
    return {"mode": "embodied_v2", "backend": "vllm", "model": "fixture-model",
            "model_revision": "fixed-fixture-revision", "sample_fps": 2, "window_s": 20, "overlap_s": 2}


def test_default_prepare_does_not_launch_decode_or_model(repair, prepared_input, tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    write_json(cfg, config())
    monkeypatch.setattr(repair.benchmark, "index_video", lambda *a, **k: pytest.fail("不得解码"))
    monkeypatch.setattr(repair.subprocess, "run", lambda *a, **k: pytest.fail("不得启动worker"))
    output = tmp_path / "prepared"
    assert repair.main(["--prior-results", str(tmp_path), "--caption-config", str(cfg), "--output", str(output)]) == 0
    value = json.loads((output / "prepared.json").read_text())
    assert len(value["samples"]) == 1
    assert value["samples"][0]["session_id"] == "fixture"
    assert not (output / "execution-budget.json").exists()


@pytest.mark.parametrize("target", ["source", "index"])
def test_input_hash_mismatch_rejected_without_rebuild(repair, prepared_input, target):
    info = json.loads((prepared_input / "input.json").read_text())
    path = Path(info["video_path"]) if target == "source" else prepared_input / "index.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="哈希"):
        repair.verified_input(prepared_input)


def test_execute_requires_outer_budget(repair, monkeypatch):
    monkeypatch.delenv("EGO_CAPTION_GATE_STATE", raising=False)
    with pytest.raises(ValueError, match="外层"):
        repair.supervisor_budget()


def test_gate_identity_and_original_deadline_cannot_change(repair, gate, monkeypatch):
    saved = repair.supervisor_budget()
    assert repair.supervisor_budget(saved) == saved
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "other")
    with pytest.raises(ValueError, match="不匹配"):
        repair.supervisor_budget(saved)
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "test-round")
    saved["deadline"] -= 1
    with pytest.raises(ValueError, match="重置"):
        repair.supervisor_budget(saved)


def test_expired_budget_never_launches(repair, gate, monkeypatch):
    monkeypatch.setattr(repair.time, "time", lambda: gate[1]["deadline"] + 1)
    with pytest.raises(TimeoutError, match="截止"):
        repair.supervisor_budget()
    monkeypatch.setattr(repair.subprocess, "run", lambda *a, **k: pytest.fail("不得启动"))
    result = repair.launch_worker({"deadline_epoch": gate[1]["deadline"]}, gate[0].parent / "worker")
    assert result["status"] == "not_started"


def fake_operators(repair, monkeypatch, *, fail_actions=False):
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}],"usage":{"total_tokens":3}}'

    monkeypatch.setattr(repair.VLLMCaptioner, "_open_request", lambda *args: Response())
    monkeypatch.setattr(repair, "create_caption_review", lambda *a, **k: "synthetic-review.html")

    def execute(runner, task, output):
        calls.append((task.stage, task.key))
        if task.stage in {"caption_plan", "caption"}:
            request = urllib.request.Request("http://example.invalid", data=b'{"messages": []}')
            with repair.VLLMCaptioner._open_request(None, request, 1) as response:
                response.read()
        if task.stage == "caption_plan":
            windows = [{"window_id": str(i), "start_s": 3 + i * 20, "end_s": 23 + i * 20,
                        "frame_start": i * 20, "frame_end": (i + 1) * 20} for i in range(3)]
            path = output / "plan.json"
            write_json(path, {"windows": windows})
            return {"caption_plan": str(path)}, {}
        if task.stage == "caption":
            if fail_actions:
                raise ValueError("显式测试坏响应，永久失败")
            window = task.inputs["window"]
            path = output / "captions.json"
            write_json(path, {"time_reference": "source_pts_seconds", "window": window,
                              "segments": [{"start_s": window["start_s"], "end_s": window["end_s"],
                                            "hand": "right", "action": "拿起", "object": "测试杯",
                                            "caption": "synthetic", "confidence": .9}]})
            return {"captions": str(path)}, {}
        path, tasks = output / "captions.json", output / "tasks.json"
        write_json(path, {"segments": [{"start_s": 3., "end_s": 63., "caption": "synthetic"}]})
        write_json(tasks, {"tasks": []})
        return {"captions": str(path), "tasks": str(tasks)}, {}

    monkeypatch.setattr(repair.OperatorRunner, "_execute", execute)
    return calls


def worker_spec(repair, prepared_input, tmp_path):
    case = tmp_path / "case"
    (case / "workers").mkdir(parents=True)
    return {"case_root": str(case), "budget": repair.supervisor_budget(),
            "source_version": repair.source_version(), "caption_config": config(),
            "input_root": str(prepared_input), "session_id": "fixture", "controlled_stop": True,
            "deadline_epoch": time.time() + 50}


def test_checkpoint_reuses_real_taskstore_and_http_files_never_overwrite(repair, prepared_input, gate, tmp_path, monkeypatch):
    calls = fake_operators(repair, monkeypatch)
    spec = worker_spec(repair, prepared_input, tmp_path)
    workers = Path(spec["case_root"]) / "workers"
    first = repair.run_worker(spec, workers / "first")
    assert first["status"] == "controlled_interrupt"
    assert len(calls) == 3  # plan + 两个动作窗，持久化后退出。
    second = repair.run_worker({**spec, "controlled_stop": False}, workers / "second")
    assert second["status"] == "complete", second
    assert len(calls) == 5  # 只有余下动作窗和 export 执行；前三个任务从真实账本恢复。
    assert len(second["recovery_checks"]) == 3
    assert all(r["passed"] and r["new_http_requests"] == 0 for r in second["recovery_checks"])
    assert len(list((workers / "first/http").glob("request-*.json"))) == 3
    assert len(list((workers / "second/http").glob("request-*.json"))) == 1
    assert repair.all_costs(spec["case_root"])["requests"] == 4


def test_failed_task_attempt_budget_survives_new_worker(repair, prepared_input, gate, tmp_path, monkeypatch):
    calls = fake_operators(repair, monkeypatch, fail_actions=True)
    spec = worker_spec(repair, prepared_input, tmp_path)
    for attempt in range(3):
        result = repair.run_worker(spec, Path(spec["case_root"]) / "workers" / str(attempt))
        assert result["status"] == "failed"
    assert sum(stage == "caption_plan" for stage, _ in calls) == 1
    assert sum(stage == "caption" for stage, _ in calls) == 6  # 每个窗总上限2次，没有重置。
    assert result["costs"]["requests"] == 0


def test_partial_gather_retains_successful_windows_after_interruption(repair, prepared_input, gate, tmp_path, monkeypatch):
    fake_operators(repair, monkeypatch)
    spec = worker_spec(repair, prepared_input, tmp_path)
    repair.run_worker(spec, Path(spec["case_root"]) / "workers" / "first")
    partial = repair.materialize_partial(Path(spec["case_root"]), spec)
    assert partial["partial_audit"]["gaps"] == [[43., 63.]]
    assert partial["partial_audit"]["segment_count"] == 2


def test_source_changes_reject_before_worker_directory(repair, prepared_input, gate, tmp_path, monkeypatch):
    spec = worker_spec(repair, prepared_input, tmp_path)
    monkeypatch.setattr(repair, "source_version", lambda: "different")
    directory = Path(spec["case_root"]) / "workers" / "bad"
    with pytest.raises(ValueError, match="源码变化"):
        repair.run_worker(spec, directory)
    assert not directory.exists()


@pytest.mark.parametrize("status,code", [("complete", 0), ("partial", 1), ("failed", 1)])
def test_cli_execution_exit_status_does_not_claim_partial_success(repair, tmp_path, monkeypatch, status, code):
    monkeypatch.setattr(repair, "execute_prepared", lambda *a: {"status": status})
    assert repair.main(["--execute", "--output", str(tmp_path)]) == code


def test_script_hashes_are_evidence_separate_from_task_identity(repair, prepared_input, tmp_path):
    cfg = tmp_path / "cfg.json"
    write_json(cfg, config())
    manifest = repair.prepare(tmp_path, cfg, tmp_path / "prepared")
    assert manifest["script_sha256"] == repair.script_versions()
    assert set(manifest["script_sha256"]) == {"verify_embodied_repair.py", "benchmark_embodied_caption.py"}
    assert manifest["source_version"] == repair.source_version()


def test_phase_timeout_keeps_unfinished_http_and_unknown_server_outcome(repair, tmp_path, monkeypatch):
    import subprocess

    worker = tmp_path / "worker"
    (worker / "http").mkdir(parents=True)
    write_json(worker / "http/request-000001.json", {"started_at": time.time(), "status": "running",
                                                     "payload": {"messages": []}})

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("worker", kwargs["timeout"])

    monkeypatch.setattr(repair.subprocess, "run", timeout)
    result = repair.launch_worker({"deadline_epoch": time.time() + 60}, worker)
    assert result["status"] == "deadline" and result["service_request_completion_unknown"]
    assert result["costs"]["requests"] == result["costs"]["unfinished_http_records"] == 1
    assert json.loads((worker / "http/request-000001.json").read_text())["status"] == "running"
    assert (worker / "parent-outcome.json").exists()


def test_worker_cannot_outlive_outer_deadline(repair, prepared_input, gate, tmp_path):
    spec = worker_spec(repair, prepared_input, tmp_path)
    spec["deadline_epoch"] = spec["budget"]["run_deadline"] + 1
    with pytest.raises(ValueError, match="不能超过"):
        repair.run_worker(spec, Path(spec["case_root"]) / "workers" / "bad")
