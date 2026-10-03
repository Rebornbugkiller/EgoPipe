"""验证试验截止、真实成本记录和配置边界，不用合成数据冒充模型效果。"""
import importlib.util
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

from ego_pipeline.config import load_config


@pytest.fixture
def benchmark():
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_embodied_caption.py"
    spec = importlib.util.spec_from_file_location("embodied_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_caption_audit_reports_real_gaps_and_overlap(benchmark):
    value = {"segments": [
        {"start_s": 3., "end_s": 4., "skill": "None", "caption_zh": "观察", "caption_en": "Observe."},
        {"start_s": 3.9, "end_s": 4.2, "skill": "Pick"},
        {"start_s": 4.5, "end_s": 4.9, "skill": "Place"},
    ]}
    report = benchmark.audit_caption(value, 3., 5.)
    assert report["gaps"] == [[4.2, 4.5], [4.9, 5.]]
    assert report["overlaps"] == [[3.9, 4.]]
    assert report["bilingual_segments"] == 1
    assert report["accuracy"] is None


def test_case_deadline_never_starts_worker(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark.time, "time", lambda: 11.)
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: pytest.fail("不得启动"))
    result = benchmark.subprocess_case({"variant": "legacy"}, tmp_path / "case", 10.)
    assert result["status"] == "not_started"
    assert not (tmp_path / "case").exists()


def test_timeout_retains_unknown_server_completion(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark.time, "time", lambda: 10.)

    def timed_out(*args, **kwargs):
        assert kwargs["timeout"] == 2.
        raise subprocess.TimeoutExpired("worker", 2.)

    monkeypatch.setattr(benchmark.subprocess, "run", timed_out)
    result = benchmark.subprocess_case({}, tmp_path / "case", 12.)
    assert result["status"] == "deadline"
    assert result["service_request_completion_unknown"] is True


@pytest.mark.parametrize("caption", [
    {"mode": "bad"}, {"mode": "embodied_v2"},
    {"mode": "embodied_v2", "backend": "vllm", "model": "Qwen"},
])
def test_invalid_embodied_config_fails_before_io(tmp_path, caption):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"stages": {"caption": caption}}))
    with pytest.raises(ValueError):
        load_config(path)


def test_new_mode_default_budget_and_legacy_unchanged(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"stages": {"caption": {
        "mode": "embodied_v2", "backend": "vllm", "model": "Qwen/Qwen3-VL-8B-Instruct",
        "model_revision": "fixed-revision",
    }}}))
    config = load_config(path)
    assert config["stages"]["caption"]["max_tokens"] == 4096
    assert config["stages"]["caption"]["max_images"] == 64
    assert "max_tokens" not in load_config()["stages"]["caption"]


def test_comparison_escapes_untrusted_model_errors(benchmark, tmp_path):
    benchmark.comparison_page(tmp_path, [{"phase": "short", "session_id": "sample", "variant": "legacy",
        "status": "failed", "error": "</p><script>alert(1)</script>"}])
    content = (tmp_path / "comparison.html").read_text()
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;" in content


def test_costs_keep_unknown_usage_and_inflight_time(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark.time, "time", lambda: 20.)
    directory = tmp_path / "http"
    directory.mkdir()
    rows = [
        {"status": "running", "started_at": 12., "payload": {}},
        {"status": "received", "elapsed_s": 2., "payload": {}, "response": None},
        {"status": "received", "elapsed_s": 3., "payload": {}, "response": {
            "usage": {"prompt_tokens": None, "completion_tokens": 8, "total_tokens": -1},
            "choices": [{"finish_reason": "length", "message": {"content": "{"}}]}},
    ]
    for i, row in enumerate(rows):
        (directory / f"request-{i:06d}.json").write_text(json.dumps(row))
    report = benchmark.request_costs(tmp_path)
    assert report["http_seconds"] == 5.
    assert report["http_seconds_is_lower_bound"] is True
    assert report["inflight_seconds_observed"] == 8.
    assert report["token_usage"] == {"prompt_tokens": None, "completion_tokens": 8, "total_tokens": None}
    assert report["truncated_responses"] == 1
    assert report["invalid_json_responses"] == 2
    assert report["requests_without_usage"] == 2


@pytest.mark.parametrize("corrupt", [False, True])
def test_verified_prepared_index_is_reused_only_with_matching_hash(benchmark, tmp_path, monkeypatch, corrupt):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"explicit-test-placeholder")
    source = tmp_path / "previous"
    source.mkdir()
    index = {"video_path": str(video), "duration_s": 10.}
    benchmark.write_json(source / "index.json", index)
    benchmark.write_json(source / "input.json", {"video_path": str(video),
        "source_sha256": benchmark.file_digest(video),
        "index_sha256": "wrong" if corrupt else benchmark.file_digest(source / "index.json")})
    calls = []
    monkeypatch.setattr(benchmark, "index_video", lambda *a, **kw: calls.append(a) or dict(index))
    result = benchmark.prepare_input({"video_path": str(video),
        "index_candidates": [str(source / "index.json")]}, tmp_path / "new")
    assert result["index_reused"] is not corrupt
    assert bool(calls) is corrupt
    assert result["reused_index_path"] == (None if corrupt else str(source / "index.json"))


def test_request_audit_preserves_http_error_body_and_original_exception(benchmark, tmp_path):
    from ego_pipeline.caption import _http_error_details

    error = urllib.error.HTTPError("http://localhost/v1/chat/completions", 500, "server error", {},
                                  io.BytesIO(b'{"error":"failed to process image"}'))

    def failed(*args):
        raise error

    request = benchmark.RequestAudit(tmp_path).wrap(failed)
    with pytest.raises(urllib.error.HTTPError) as raised:
        request(None, type("Request", (), {"data": b'{"messages": []}'})(), 1)
    assert raised.value is error
    value = json.loads((tmp_path / "request-000001.json").read_text())
    assert value["status"] == "failed" and value["http_status"] == 500
    assert value["http_error_body"] == _http_error_details(error)["http_error_body"]
