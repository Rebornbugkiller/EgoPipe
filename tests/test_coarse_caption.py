from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline import caption, coarse_caption
from ego_pipeline.coarse_caption import CoarseCaptioner, coarse_windows, merge_coarse_tasks


def index(duration=1000, start=7):
    times = (np.arange(duration * 2) / 2 + start).tolist()
    return {"video_path": "/unused/video.mp4", "timestamps_s": times, "frame_count": len(times),
            "start_s": start, "end_s": start + duration, "duration_s": duration}


def config(**extra):
    return {"model": "Qwen3-VL-8B-Instruct", "base_url": "http://127.0.0.1:8000/v1", **extra}


def row(window_id, start, end, task="做饭", segments=True):
    return {"status": "succeeded", "window": {"window_id": window_id, "start_s": start, "end_s": end},
        "response": {"boundary_ambiguous": False, "segments": [{"start_s": start, "end_s": end,
            "action": task, "object": "食材", "caption": "准备食物", "hand": "none"}] if segments else []}}


def test_coarse_windows_preserve_source_pts_and_limits():
    windows = coarse_windows(index())
    assert windows[0]["start_s"] == 7
    assert windows[-1]["end_s"] == 1007
    assert all(0 < w["end_s"] - w["start_s"] <= 240 and len(w["frame_indices"]) <= 64 for w in windows)
    assert all(w["sample_fps"] == .2 for w in windows)
    assert all(left["end_s"] - right["start_s"] == 20 for left, right in zip(windows, windows[1:]))


@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://192.168.1.2/v1", "http://127.0.0.1.evil/v1",
    "http://user:pass@localhost/v1", "http://localhost/v1?api_key=secret", "file:///tmp/server"])
def test_online_or_credential_endpoints_are_rejected(url):
    with pytest.raises(ValueError, match="localhost/loopback"):
        CoarseCaptioner(config(base_url=url))


@pytest.mark.parametrize("url", ["http://localhost:8000/v1", "http://127.0.0.2:8000/v1", "http://[::1]:8000/v1"])
def test_loopback_endpoints_are_accepted(url):
    assert CoarseCaptioner(config(base_url=url)).base_url == url


@pytest.mark.parametrize("extra", [{"window_s": 241}, {"window_s": 20}, {"sample_fps": 2},
    {"max_images": 65}, {"task_max_s": 901}, {"review_enabled": True}, {"api_key_env": "SECRET"}])
def test_research_bounds_cannot_be_silently_overridden(extra):
    with pytest.raises(ValueError):
        CoarseCaptioner(config(**extra))


def test_model_name_is_explicit():
    with pytest.raises(ValueError, match="model"):
        CoarseCaptioner({})


def test_no_redirect_handler_blocks_even_local_redirect():
    handler = coarse_caption._NoRedirect()
    with pytest.raises(ValueError, match="重定向"):
        handler.redirect_request(urllib.request.Request("http://localhost/v1"), None, 302, "found", {},
                                 "https://external.example/v1")


def test_infer_reuses_existing_transport_and_preserves_empty_output(monkeypatch):
    client = CoarseCaptioner(config())
    request_index = index(240)
    received = []

    def frames(path, start, end, *, timestamps_s, selected_indices, **kwargs):
        assert path == request_index["video_path"]
        for i in selected_indices:
            yield i, timestamps_s[i], np.zeros((2, 2, 3), dtype=np.uint8)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": '{"segments":[],"boundary_ambiguous":false}'}}]}).encode()

    def open_request(request, timeout):
        received.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(caption, "iter_frames", frames)
    monkeypatch.setattr(caption, "_jpeg_data_url", lambda *args: "data:image/jpeg;base64,AA==")
    monkeypatch.setattr(client._opener, "open", open_request)
    result = client.research({"video_path": request_index["video_path"], "video_index": request_index})
    assert result["status"] == "complete" and result["tasks"] == []
    assert result["added_caption_requests"] == 1 and result["complete_labeled_video_hours"] == 0
    assert result["added_caption_window_seconds"] > 0
    assert result["usable_for_automatic_filtering"] is False and result["geometry_dependency"] is False
    content = received[0]["messages"][0]["content"]
    assert "粗任务" in content[0]["text"] and "无" in content[0]["text"]
    assert sum(item["type"] == "image_url" for item in content) == 48
    assert received[0]["model"] == "Qwen3-VL-8B-Instruct"


def test_response_source_times_remain_nonzero_and_task_limit(monkeypatch):
    client = CoarseCaptioner(config())
    seen = []

    def infer(request, left, right, fps):
        seen.append((left, right, fps))
        client.request_count += 1
        return row("unused", left, right)["response"], [0]

    monkeypatch.setattr(client, "_infer", infer)
    result = client.research({"video_index": index(1500)})
    assert seen[0][0] == 7 and result["tasks"][0]["start_s"] == 7
    assert result["tasks"][-1]["end_s"] == 1507
    assert len(result["tasks"]) == 2
    assert all(t["end_s"] - t["start_s"] <= 900 for t in result["tasks"])
    assert all(t["split_for_duration_limit"] for t in result["tasks"])


def test_merge_does_not_fill_empty_or_join_separated_repeated_tasks():
    assert merge_coarse_tasks([row("a", 0, 240, segments=False)]) == []
    tasks = merge_coarse_tasks([row("a", 0, 20), row("b", 30, 50), row("c", 45, 70, task="洗碗")])
    assert [(t["start_s"], t["end_s"], t["task"]) for t in tasks] == [
        (0, 20, "做饭"), (30, 50, "做饭"), (45, 70, "洗碗")]


def test_failed_window_keeps_added_cost_and_stops_without_fake_tasks(monkeypatch):
    client = CoarseCaptioner(config())
    saved = []

    def fail(*args):
        client.request_count += 1
        raise ValueError("invalid JSON")

    monkeypatch.setattr(client, "_infer", fail)
    result = client.research({"video_index": index()}, on_window=saved.append)
    assert result["status"] == "failed" and result["tasks"] == []
    assert len(saved) == result["added_caption_requests"] == 1
    assert result["unstarted_windows"] == result["planned_windows"] - 1
    assert result["windows"][0]["error_type"] == "ValueError"
    assert result["added_caption_window_seconds"] > 0


def test_deadline_after_decode_blocks_http(monkeypatch):
    client = CoarseCaptioner(config())
    client.deadline_monotonic = 1
    monkeypatch.setattr(coarse_caption.time, "monotonic", lambda: 2)
    with pytest.raises(TimeoutError):
        client._open_request(urllib.request.Request("http://localhost/v1"), 180)
    assert client.request_count == 0


def test_cli_default_only_prepares_without_reading_video(tmp_path):
    source_index = tmp_path / "index.json"
    source_index.write_text(json.dumps(index()))
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({"stages": {"caption": config(sample_fps=2, window_s=20, review_enabled=True)}}))
    output = tmp_path / "research"
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_coarse_caption.py"
    result = subprocess.run([sys.executable, str(script), "--index", str(source_index),
        "--caption-config", str(settings), "--output", str(output)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["model_called"] is False
    assert json.loads((output / "preparation.json").read_text())["sample_fps"] == .2
    assert not (output / "coarse-tasks.json").exists()
