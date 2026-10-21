"""独立轨道的恢复、内容身份与跨窗口证据，不用模型替身冒充语义验收。"""
import json
from pathlib import Path

import pytest

from ego_pipeline.caption import service
from ego_pipeline.contracts import file_digest
from ego_pipeline.store import write_json


class Client:
    def __init__(self, *, merge=False, fail_window=None):
        self.calls = []
        self.merge = merge
        self.fail_window = fail_window

    def generate(self, path, *, duration_s, instructions):
        window = json.loads(Path(path).read_text())
        self.calls.append(window["window_id"])
        if window["window_id"] == self.fail_window:
            raise TimeoutError("test inference timeout")
        result = {"raw_response": {"test_only": True}, "text": "test", "usage": {}, "segments": [
            {"start": 0.0, "end": duration_s, "caption": "The left hand holds a cup.",
             "uncertain": False, "continues_before": True, "continues_after": True}]}
        if self.merge and "seam_s" in window:
            candidates = json.loads(instructions.split("\n")[-1])["candidates"]
            left = [s for s in candidates if s["end_s"] <= window["seam_s"] + 1e-6]
            right = [s for s in candidates if s["start_s"] >= window["seam_s"] - 1e-6]
            result["links"] = [{"left_id": left[-1]["id"], "right_id": right[0]["id"], "same_action": True}]
        return result


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from ego_pipeline.caption import media
    from ego_pipeline.caption.settings import validate_settings

    video = tmp_path / "source.mp4"
    video.write_bytes(b"immutable source fixture")
    manifest = tmp_path / "sessions.jsonl"
    manifest.write_text(json.dumps({"session_id": "source", "video_path": str(video)}) + "\n")
    index = {"video_path": str(video), "start_s": 10.0, "end_s": 80.0, "duration_s": 70.0,
             "timestamps_s": [10 + i * .25 for i in range(280)], "frame_count": 280,
             "fps": 4.0, "width": 32, "height": 24}
    monkeypatch.setattr(service, "index_video", lambda *a, **k: dict(index))

    def proxy(video_path, source_index, window, directory, *, fps, settings):
        p = directory / "proxy.mp4"
        write_json(p, window)
        sampling = directory / "sampling.json"
        write_json(sampling, {"test_only": True, "frames": []})
        return {"path": str(p), "sampling_path": str(sampling), "start_s": window["context_start_s"],
                "end_s": window["context_end_s"], "duration_s": window["context_end_s"] - window["context_start_s"],
                "fps": fps, "frame_count": 1, "proxy_sha256": file_digest(p)}

    monkeypatch.setattr(media, "make_proxy", proxy)
    cfg = validate_settings({"model": {"runtime_revision": "test-runtime-v1"},
                             "max_retries": 0, "retry_backoff_s": 0})
    return manifest, tmp_path / "results", cfg, video


def report(summary, sid="source"):
    return json.loads(Path(summary["sessions"][sid]["report_path"]).read_text())


def test_caption_only_and_resume_preserve_raw_results(inputs):
    manifest, output, cfg, video = inputs
    before = file_digest(video)
    client = Client()
    first = service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert first["status"] == "succeeded"
    assert first["task_count"] >= 4
    raw = report(first)
    assert raw["source"]["start_s"] == 10
    assert raw["source"]["end_s"] == 80
    assert raw["provenance"]["time_basis"] == "source_pts_seconds"
    assert all(s["review_status"] == "unreviewed" for s in raw["segments"])
    assert raw["quality"]["semantic_accuracy"] == "unverified"
    assert first["gpu_hours"] is None
    count = len(client.calls)
    second = service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert len(client.calls) == count
    assert second["cached_tasks"] == second["task_count"]
    assert report(second)["result_version"] == raw["result_version"]
    assert second["sessions"]["source"]["report_path"] != first["sessions"]["source"]["report_path"]
    assert file_digest(video) == before


def test_no_merge_without_explicit_evidence(inputs):
    manifest, output, cfg, _ = inputs
    result = report(service.run_caption(manifest, output, cfg, client=Client(), progress=None))
    assert len(result["segments"]) == 3
    assert all(s["review_required"] for s in result["segments"])
    assert result["refinements"]


def test_cross_window_continuous_action_merges_transitively(inputs):
    manifest, output, cfg, _ = inputs
    result = report(service.run_caption(manifest, output, cfg, client=Client(merge=True), progress=None))
    assert result["status"] == "succeeded"
    assert len(result["segments"]) == 1
    assert result["segments"][0]["start_s"] == 10
    assert result["segments"][0]["end_s"] == 80
    assert len(result["segments"][0]["source_windows"]) == 3
    assert any(e["kind"] == "merge" for e in result["segments"][0]["evidence"])


def test_timeout_partial_and_retry_only_missing_window(inputs):
    manifest, output, cfg, _ = inputs
    windows = __import__("ego_pipeline.caption.media", fromlist=["plan_windows"]).plan_windows(
        {"start_s": 10., "end_s": 80., "timestamps_s": [10 + i * .25 for i in range(280)], "frame_count": 280}, cfg)
    failed_id = windows[1]["window_id"]
    failing = Client(fail_window=failed_id)
    first = service.run_caption(manifest, output, cfg, client=failing, progress=None)
    assert first["status"] == "partial"
    assert report(first)["quality"]["coverage_complete"] is False
    assert any(w["status"] == "failed" for w in report(first)["windows"])
    healthy = Client()
    second = service.run_caption(manifest, output, cfg, client=healthy, progress=None)
    assert second["status"] == "succeeded"
    assert len([w for w in healthy.calls if not w.startswith("seam-")]) == 1


def test_cache_damage_and_changed_recipe_recompute(inputs):
    manifest, output, cfg, _ = inputs
    client = Client()
    first = service.run_caption(manifest, output, cfg, client=client, progress=None)
    first_report = report(first)
    Path(first_report["windows"][0]["artifacts"]["response"]["path"]).write_text("corrupt")
    count = len(client.calls)
    service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert len(client.calls) > count
    count = len(client.calls)
    cfg["model"]["temperature"] = .1
    service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert len(client.calls) > count


def test_execution_settings_do_not_change_cache_identity(inputs):
    manifest, output, cfg, _ = inputs
    client = Client()
    service.run_caption(manifest, output, cfg, client=client, progress=None)
    count = len(client.calls)
    cfg["model"].update(base_url="http://127.0.0.1:9999/v1", timeout_s=42)
    cfg.update(concurrency=2, max_retries=1)
    service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert len(client.calls) == count


def test_http_concurrency_is_bounded_and_results_stay_ordered(inputs):
    import threading

    manifest, output, cfg, _ = inputs
    rendezvous = threading.Barrier(2)

    class ConcurrentClient(Client):
        def generate(self, path, **kwargs):
            window = json.loads(Path(path).read_text())
            if window["window_id"] in {"window-000000", "window-000001"}:
                rendezvous.wait(timeout=3)
            return super().generate(path, **kwargs)

    cfg["concurrency"] = 2
    result = service.run_caption(manifest, output, cfg, client=ConcurrentClient(), progress=None)
    assert result["status"] == "succeeded"
    assert [w["window_id"] for w in report(result)["windows"]] == [f"window-{n:06d}" for n in range(3)]


def test_runtime_instance_cannot_switch_during_inference(inputs, tmp_path):
    manifest, output, cfg, _ = inputs
    path = tmp_path / "accounting.json"
    account = {"model_id": cfg["model"]["id"], "revision": cfg["model"]["revision"],
               "processor_revision": cfg["model"]["processor_revision"], "base_url": cfg["model"]["base_url"],
               "runtime_revision": cfg["model"]["runtime_revision"], "runtime_content_sha256": "a" * 64,
               "pid": 123, "started_at": 100, "status": "running", "gpu_hours": None}
    write_json(path, account)
    cfg["service_accounting"] = str(path)

    class SwitchingClient(Client):
        def generate(self, path, **kwargs):
            response = super().generate(path, **kwargs)
            write_json(cfg["service_accounting"], {**account, "pid": 999})
            return response

    result = service.run_caption(manifest, output, cfg, client=SwitchingClient(), progress=None)
    assert result["status"] == "failed"
    assert result["gpu_hours"] is None
    assert "实例" in result["gpu_accounting_warning"]
    assert report(result)["quality"]["coverage_complete"] is False


def test_cached_run_can_read_final_cost_without_starting_gpu(inputs, tmp_path):
    manifest, output, cfg, _ = inputs
    path = tmp_path / "accounting.json"
    account = {"model_id": cfg["model"]["id"], "revision": cfg["model"]["revision"],
               "processor_revision": cfg["model"]["processor_revision"], "base_url": cfg["model"]["base_url"],
               "runtime_revision": cfg["model"]["runtime_revision"], "runtime_content_sha256": "a" * 64,
               "pid": 123, "started_at": 100, "status": "running", "gpu_hours": None}
    write_json(path, account)
    cfg["service_accounting"] = str(path)
    client = Client()
    first = service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert first["gpu_hours"] is None
    count = len(client.calls)
    write_json(path, {**account, "status": "stopped", "finished_at": 120, "gpu_hours": .1})
    second = service.run_caption(manifest, output, cfg, client=client, progress=None)
    assert second["gpu_hours"] == .1
    assert len(client.calls) == count


@pytest.mark.parametrize("restore_inflight", [False, True])
def test_source_drift_never_poisons_success_cache(inputs, restore_inflight):
    manifest, output, cfg, video = inputs
    original = video.read_bytes()

    class MutatingClient(Client):
        def generate(self, path, **kwargs):
            response = super().generate(path, **kwargs)
            if json.loads(Path(path).read_text())["window_id"] == "window-000001":
                video.write_bytes(b"changed input during inference")
                if restore_inflight:
                    video.write_bytes(original)
            return response

    first = service.run_caption(manifest, output, cfg, client=MutatingClient(), progress=None)
    assert first["status"] == "failed"
    damaged = report(first)
    assert damaged["quality"]["source_changed"] is True
    assert damaged["invalidated_tasks"]
    assert not list((output / "cache" / "tasks").glob("*/*/success.json"))
    video.write_bytes(original)
    healthy = Client()
    second = service.run_caption(manifest, output, cfg, client=healthy, progress=None)
    assert second["status"] == "succeeded"
    assert healthy.calls
    assert second["cached_tasks"] == 0


def test_same_content_alias_binding_and_selected_interval(inputs):
    manifest, output, cfg, video = inputs
    manifest.write_text(json.dumps({"session_id": "pilot", "video_path": str(video), "start_s": 22, "end_s": 37}) + "\n")
    result = report(service.run_caption(manifest, output, cfg, client=Client(), progress=None), "pilot")
    assert result["source"]["session_id"] == "pilot"
    assert all(22 <= s["start_s"] < s["end_s"] <= 37 for s in result["segments"])


def test_admission_requires_current_rules_before_any_model_call(inputs):
    manifest, output, cfg, video = inputs
    manifest.write_text(json.dumps({"source_id": "admitted", "video_path": str(video), "route": "caption",
                                    "decision": "pass", "snapshot": "old"}) + "\n")
    with pytest.raises(ValueError, match="precheck_config"):
        service.run_caption(manifest, output, cfg, client=Client(), progress=None)


def test_invalid_manifest_and_out_of_bounds_interval(inputs):
    manifest, output, cfg, video = inputs
    manifest.write_text(json.dumps({"session_id": "bad", "video_path": str(video), "start_s": 0, "end_s": 1}) + "\n")
    result = service.run_caption(manifest, output, cfg, client=Client(), progress=None)
    assert result["status"] == "failed"
    assert "PTS" in result["sessions"]["bad"]["error"]


def test_real_video_through_cli_and_http(tmp_path):
    """真实解码/代理/HTTP/CLI/报告走通；推理响应仍明确是工程测试替身。"""
    import threading
    from fractions import Fraction
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import unquote, urlsplit

    import av
    import numpy as np

    from ego_pipeline.caption.settings import DEFAULTS
    from ego_pipeline.cli import main
    from ego_pipeline.media import index_video

    video = tmp_path / "offset.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for i in range(40):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), i * 3, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = 100 + i, Fraction(1, 20)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    source = index_video(video)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"data": [{"id": DEFAULTS["model"]["id"]}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            proxy = payload["messages"][1]["content"][0]["video_url"]["url"]
            proxy_index = index_video(unquote(urlsplit(proxy).path))
            calls.append(proxy_index)
            self.reply({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"segments": [
                {"start": .1, "end": .8, "caption": "The right hand lifts a cup."}]})}}], "usage": {}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = tmp_path / "caption.json"
        write_json(config, {"allow_unattested_service": True, "model": {"runtime_revision": "engineering-test-v1",
                                     "base_url": f"http://127.0.0.1:{server.server_port}/v1"}})
        manifest = tmp_path / "input.jsonl"
        manifest.write_text(json.dumps({"session_id": "real-video", "video_path": str(video)}) + "\n")
        output = tmp_path / "output"
        assert main(["caption", "--manifest", str(manifest), "--config", str(config), "--output", str(output)]) == 0
        summary = json.loads((output / "latest-run.json").read_text())
        result = report(summary, "real-video")
        assert len(calls) == 1
        assert calls[0]["start_s"] == 0
        assert calls[0]["fps"] == 4
        assert result["segments"][0]["start_s"] == pytest.approx(source["start_s"] + .1)
        assert result["segments"][0]["end_s"] == pytest.approx(source["start_s"] + .8)
        assert result["source"]["start_s"] > 0
        assert result["quality"]["semantic_accuracy"] == "unverified"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
