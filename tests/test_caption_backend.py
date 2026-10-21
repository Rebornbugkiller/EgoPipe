from __future__ import annotations

import copy
import json
import shutil
import socket
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from ego_pipeline.caption.media import make_proxy, plan_windows
from ego_pipeline.caption.model import CaptionClient, CaptionError, CaptionServiceError, parse_response
from ego_pipeline.caption.settings import DEFAULTS, load_settings, validate_settings
from ego_pipeline.contracts import file_digest
from ego_pipeline.media import index_video


def ready_settings(**changes):
    config = copy.deepcopy(DEFAULTS)
    config["model"]["runtime_revision"] = "test-runtime-v1"
    config.update(changes)
    return validate_settings(config)


def test_configuration_load_is_read_only_and_runtime_is_required_to_run(tmp_path):
    assert load_settings()["model"]["runtime_revision"] is None
    with pytest.raises(ValueError, match="runtime_revision"):
        CaptionClient(load_settings())
    path = tmp_path / "caption.yaml"
    path.write_text("precheck_config: precheck.yaml\nservice_accounting: service.json\n")
    settings = load_settings(path)
    assert settings["precheck_config"] == str(tmp_path / "precheck.yaml")
    assert settings["service_accounting"] == str(tmp_path / "service.json")


@pytest.mark.parametrize("override", [
    {"unknown": 1}, {"model": {"revision": "main"}}, {"model": {"processor_revision": "latest"}},
    {"model": {"runtime_revision": "REPLACE_RUNTIME"}}, {"model": {"api_key_env": "secret value"}},
    {"model": {"base_url": "https://user:password@example.test/v1"}},
    {"model": {"base_url": "http://localhost:abc/v1"}}, {"model": {"temperature": True}},
    {"window_s": float("nan")}, {"refine_fps": 2}, {"concurrency": True}, {"proxy": {"codec": "mpeg4"}},
])
def test_invalid_configuration_is_rejected(override):
    with pytest.raises(ValueError):
        validate_settings(override)


@pytest.fixture
def source_video(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("真实媒体测试需要 FFmpeg")
    path = tmp_path / "vfr.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=64x48:rate=10:duration=2.1", "-vf",
                    "select='not(eq(n,3)+eq(n,7))',setpts=PTS+3/TB", "-vsync", "vfr",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path)],
                   check=True, capture_output=True)
    return path


def test_cfr_proxy_keeps_time_offset_vfr_evidence_and_short_tail(source_video, tmp_path):
    original_sha = file_digest(source_video)
    index = index_video(source_video)
    assert index["start_s"] == pytest.approx(3)
    assert index["duration_s"] == pytest.approx(2.1)
    config = ready_settings(window_s=30)
    window = plan_windows(index, config)[0]
    proxy = make_proxy(source_video, index, window, tmp_path / "proxy", fps=4, settings=config)
    sampled = json.loads(open(proxy["sampling_path"]).read())
    encoded = index_video(proxy["path"])
    assert encoded["timestamps_s"] == pytest.approx([n / 4 for n in range(9)])
    assert encoded["fps"] == pytest.approx(4)
    assert encoded["duration_s"] == pytest.approx(2.25)
    assert proxy["duration_s"] == pytest.approx(2.1)
    assert proxy["tail_padding_s"] == pytest.approx(.15)
    assert sampled["time_transform"] == {"source_offset_s": 3, "scale": 1}
    assert all(row["source_pts_s"] <= row["target_source_time_s"] for row in sampled["frames"])
    assert sampled["frames"][1]["source_pts_s"] == pytest.approx(3.2)
    assert file_digest(source_video) == original_sha


def test_windows_are_core_disjoint_with_clipped_context_and_tail(source_video):
    index = index_video(source_video)
    windows = plan_windows(index, ready_settings(window_s=.8, context_s=.2))
    assert len(windows) == 3
    assert windows[0]["core_start_s"] == windows[0]["context_start_s"] == 3
    assert windows[-1]["core_end_s"] == windows[-1]["context_end_s"] == pytest.approx(5.1)
    assert windows[0]["core_end_s"] == windows[1]["core_start_s"]
    assert windows[1]["context_start_s"] < windows[1]["core_start_s"]
    assert all(window["frame_start"] < window["frame_end"] <= index["frame_count"] for window in windows)


def test_sparse_source_repeats_frames_without_collapsing_time(source_video, tmp_path):
    index = index_video(source_video)
    # 取 20 FPS 的模型代理，源仅约 10 FPS，重复帧也必须保留其代理时长。
    config = ready_settings()
    window = plan_windows(index, config)[0]
    proxy = make_proxy(source_video, index, window, tmp_path / "repeated", fps=20, settings=config)
    sampled = json.loads(open(proxy["sampling_path"]).read())
    assert proxy["frame_count"] == 42
    assert any(row["repeated_source_frame"] for row in sampled["frames"])
    assert index_video(proxy["path"])["duration_s"] == pytest.approx(2.1)


def test_model_parser_accepts_json_and_evidence_links_without_assuming_semantic_truth():
    parsed = parse_response('```json\n{"segments":[{"start":0,"end":1,"caption":"Pick up the red cup.",'
                            '"uncertain":true}],"links":[{"left_id":"a","right_id":"b",'
                            '"same_action":null}]}\n```', 2)
    assert parsed["segments"][0]["uncertain"] is True
    assert parsed["links"][0]["same_action"] is None
    assert parse_response("[]", 2)["segments"] == []


@pytest.mark.parametrize("text", [
    "not JSON", '[{"start":-1,"end":1,"caption":"Move cup"}]',
    '[{"start":0,"end":3,"caption":"Move cup"}]',
    '[{"start":0,"end":1,"caption":"拿杯子"}]',
    '[{"start":true,"end":1,"caption":"Move cup"}]',
    '[{"start":0,"end":NaN,"caption":"Move cup"}]',
    '[{"start":0,"end":1,"caption":"Move cup","uncertain":"false"}]',
    '{"segments":[],"links":[{"left_id":"a","right_id":"a","same_action":true}]}',
    '{"segments":[],"links":[{"left_id":"a","right_id":"b","same_action":true},'
    '{"left_id":"b","right_id":"a","same_action":false}]}',
])
def test_invalid_model_results_fail_with_original_content(text):
    with pytest.raises(CaptionError) as result:
        parse_response(text, 2)
    assert result.value.raw_response == text


@pytest.fixture
def model_server():
    state = {"requests": [], "model": DEFAULTS["model"]["id"], "response": {
        "choices": [{"finish_reason": "stop", "message": {
            "content": '[{"start":0,"end":1,"caption":"Grasp the cup with the right hand."}]'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 20}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": state["model"]}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            state["requests"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(state["response"]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_client_sends_native_video_and_prevents_second_sampling(model_server, tmp_path):
    server, state = model_server
    config = ready_settings()
    config["model"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
    proxy = tmp_path / "input.mp4"
    proxy.write_bytes(b"proxy")
    result = CaptionClient(config).generate(proxy, duration_s=2, instructions="List all visible actions.")
    payload = state["requests"][0]
    assert payload["messages"][1]["content"][0] == {"type": "video_url", "video_url": {"url": proxy.as_uri()}}
    assert payload["media_io_kwargs"]["video"] == {"fps": -1, "num_frames": -1}
    assert payload["mm_processor_kwargs"]["do_sample_frames"] is False
    assert result["segments"][0]["end"] == 1
    assert result["usage"]["prompt_tokens"] == 12


def test_client_rejects_wrong_model_before_submitting_video(model_server, tmp_path):
    server, state = model_server
    state["model"] = "wrong-model"
    config = ready_settings()
    config["model"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
    proxy = tmp_path / "input.mp4"
    proxy.write_bytes(b"proxy")
    with pytest.raises(CaptionServiceError, match="不匹配"):
        CaptionClient(config).generate(proxy, duration_s=2, instructions="List actions")
    assert not state["requests"]


def test_truncated_response_is_preserved_as_failure(model_server, tmp_path):
    server, state = model_server
    state["response"]["choices"][0]["finish_reason"] = "length"
    config = ready_settings()
    config["model"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
    proxy = tmp_path / "input.mp4"
    proxy.write_bytes(b"proxy")
    with pytest.raises(CaptionError, match="截断") as result:
        CaptionClient(config).generate(proxy, duration_s=2, instructions="List actions")
    assert result.value.raw_response == state["response"]


def test_timeout_has_specific_failure_kind(monkeypatch, tmp_path):
    def timeout(*_, **__):
        raise socket.timeout("test")

    monkeypatch.setattr("urllib.request.urlopen", timeout)
    proxy = tmp_path / "input.mp4"
    proxy.write_bytes(b"proxy")
    with pytest.raises(CaptionServiceError) as result:
        CaptionClient(ready_settings()).generate(proxy, duration_s=2, instructions="List actions")
    assert result.value.kind == "timeout"
