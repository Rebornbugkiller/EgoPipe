"""Caption-only 工作台、版本隔离、可修改动作列表与媒体访问边界。"""

import copy
import http.client
import io
import json
import threading
import time
from contextlib import contextmanager
from fractions import Fraction

import av
import numpy as np
import pytest

from ego_pipeline.caption.review import (
    ReviewConflict,
    export_result,
    get_review,
    history,
    load_result,
    save_review,
)
from ego_pipeline.contracts import file_digest
from ego_pipeline.precheck.web import ReviewServer
from ego_pipeline.store import write_json


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / "caption"
    source = tmp_path / "source.mp4"
    with av.open(str(source), mode="w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for number in range(50):
            image = np.full((24, 32, 3), number * 3, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = 12500 + number * 100, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    report = {"schema_version": 1, "source": {"session_id": "one", "video_path": str(source),
              "sha256": file_digest(source), "start_s": 12.5, "end_s": 17.5},
              "result_version": "a" * 64, "status": "succeeded", "segments": [
                  {"id": "event-1", "start_s": 12.5, "end_s": 14.5, "caption": "The left hand picks up a cup.",
                   "review_status": "unreviewed", "review_required": True, "review_reasons": ["occluded"],
                   "source_windows": ["window-0"]}], "windows": [], "quality": {}, "provenance": {}}
    path = root / "versions" / (report["result_version"] + ".json")
    write_json(path, report)
    run = {"run_id": "run-one", "status": "succeeded", "sessions": {
        "one": {"session_id": "one", "status": "succeeded", "report_path": str(path)}}}
    write_json(root / "latest-run.json", run)
    write_json(root / "runs" / "run-one.json", run)
    return root, source, report, path


@contextmanager
def running(root):
    with ReviewServer(None, port=0, caption_root=root) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)


def request(server, path, method="GET", body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def data(server, path):
    status, _, content = request(server, path)
    assert status == 200, content
    return json.loads(content)


def payload(report):
    segments = copy.deepcopy(report["segments"])
    segments[0].update(caption="The left hand lifts the red cup.", review_status="accepted")
    return {"session_id": "one", "run_id": "run-one", "result_version": report["result_version"], "expected_revision": 0,
            "segments": segments, "reviewer": "reviewer"}


def test_versioned_review_keeps_raw_and_rejects_old_pages(batch):
    root, _, report, path = batch
    original = path.read_bytes()
    value = payload(report)
    saved = save_review(root, "one", **{k: v for k, v in value.items() if k not in {"session_id", "run_id"}})
    assert saved["revision"] == 1
    assert saved["segments"][0]["caption"] != report["segments"][0]["caption"]
    assert get_review(root, "one", report["result_version"])["revision"] == 1
    assert path.read_bytes() == original
    assert export_result(root, "one", mode="raw")["segments"] == report["segments"]
    assert export_result(root, "one")["segments"] == saved["segments"]
    with pytest.raises(ReviewConflict):
        save_review(root, "one", **{k: v for k, v in value.items() if k not in {"session_id", "run_id"}})
    # A new model result must not inherit an old human acceptance.
    newer = {**report, "result_version": "b" * 64}
    new_path = path.with_name("b" * 64 + ".json")
    write_json(new_path, newer)
    write_json(root / "latest-run.json", {"run_id": "run-two", "sessions": {
        "one": {"report_path": str(new_path)}}})
    assert get_review(root, "one", newer["result_version"])["revision"] == 0
    assert get_review(root, "one", newer["result_version"])["segments"][0]["review_status"] == "unreviewed"
    with pytest.raises(ReviewConflict):
        get_review(root, "one", report["result_version"])
    assert len(history(root, "one")) == 1


@pytest.mark.parametrize("change", [
    {"start_s": 0}, {"end_s": 100}, {"end_s": float("nan")}, {"start_s": True},
    {"end_s": 12.5}, {"caption": ""}, {"caption": "只有中文"}, {"review_status": "pass"},
])
def test_invalid_segments_never_write_history(batch, change):
    root, _, report, _ = batch
    value = payload(report)
    value["segments"][0].update(change)
    with pytest.raises(ValueError):
        save_review(root, "one", **{k: v for k, v in value.items() if k not in {"session_id", "run_id"}})
    assert history(root, "one") == []


def test_add_split_merge_delete_are_saved_as_independent_list_revisions(batch):
    root, _, report, _ = batch
    first = {**report["segments"][0], "end_s": 13.5, "review_status": "edited"}
    second = {**first, "id": "split-2", "start_s": 13.5, "end_s": 14.5}
    third = {**first, "id": "manual", "start_s": 15, "end_s": 17, "caption": "The right hand places the cup."}
    save_review(root, "one", result_version=report["result_version"], expected_revision=0,
                segments=[first, second, third], reviewer="one")
    merged = {**first, "end_s": 14.5, "review_status": "accepted"}
    saved = save_review(root, "one", result_version=report["result_version"], expected_revision=1,
                        segments=[merged], reviewer="two")
    assert saved["revision"] == 2 and len(saved["segments"]) == 1
    assert [len(row["segments"]) for row in history(root, "one")] == [3, 1]


def test_caption_only_shell_range_and_safe_rendering(batch):
    root, source, _, _ = batch
    with running(root) as server:
        status, headers, home = request(server, "/")
        assert status == 200 and b'href="#caption"' in home and b'caption-frame' in home
        assert b'data-default-module="caption"' in home
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        script = request(server, "/app.js")[2]
        assert b"document.body.dataset.defaultModule" in script
        assert b"new URLSearchParams(location.search)" in script
        # Batch ownership and refresh isolation execute the real JS in test_workbench_shell.
        assert b"if (!frame.getAttribute('src')) frame.src = targetFor(name)" in script
        assert data(server, "/api/batch")["snapshot"] is None
        assert request(server, "/hand-qc/")[0] == 200
        assert request(server, "/hand-qc/api/workbench")[0] == 404
        assert request(server, "/caption")[0] == 302
        status, headers, page = request(server, "/caption/")
        assert status == 200 and "'nonce-" in headers["Content-Security-Policy"]
        assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]
        assert "frame-ancestors 'none'" not in headers["Content-Security-Policy"]
        status, head_headers, body = request(server, "/caption/", "HEAD")
        assert status == 200 and body == b""
        assert head_headers["Content-Length"] == headers["Content-Length"]
        assert "frame-ancestors 'self'" in head_headers["Content-Security-Policy"]
        assert b's.start_s-state.result.source.start_s' in page
        assert b'renderCaption(text,s.caption)' in page
        batch_data = data(server, "/caption/api/batch")
        assert batch_data["sessions"][0]["session_id"] == "one"
        result = data(server, "/caption/api/source?id=one")
        assert result["result"]["source"]["start_s"] == 12.5
        assert result["review"]["revision"] == 0
        original_sha = file_digest(source)
        status, _, preview = request(server, "/caption/api/media?id=one")
        assert status == 200 and file_digest(source) == original_sha
        with av.open(io.BytesIO(preview)) as decoded:
            frames = list(decoded.decode(video=0))
        assert float(frames[0].pts * frames[0].time_base) == 0
        assert float(frames[-1].pts * frames[-1].time_base) == 4.9
        assert len(frames) == 50
        status, headers, content = request(server, "/caption/api/media?id=one", headers={"Range": "bytes=2-8"})
        assert status == 206 and content == preview[2:9]
        assert headers["Accept-Ranges"] == "bytes"
        assert request(server, "/caption/api/media?id=one", "HEAD")[2] == b""
        for value in ("bytes=9999-", "bytes=-0", "bytes=5-2", "bytes=1-2,5-6"):
            assert request(server, "/caption/api/media?id=one", headers={"Range": value})[0] == 416


def test_caption_frame_policy_is_single_and_blocks_other_origins(batch):
    root, _, _, _ = batch
    with running(root) as server:
        for path, ancestors in (("/", "'none'"), ("/caption/", "'self'"),
                                ("/caption/api/batch", "'none'"), ("/caption/missing", "'none'")):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                policies = response.headers.get_all("Content-Security-Policy")
                assert len(policies) == 1
                assert f"frame-ancestors {ancestors}" in policies[0]
                assert "frame-ancestors *" not in policies[0]
                response.read()
            finally:
                connection.close()
        for method in ("GET", "HEAD"):
            status, _, body = request(server, "/caption/", method,
                                      headers={"Origin": "https://elsewhere.example"})
            assert status == 403
            if method == "HEAD":
                assert body == b""


def test_http_csrf_fingerprint_conflict_and_export(batch):
    root, source, report, _ = batch
    with running(root) as server:
        token = data(server, "/caption/api/batch")["csrf_token"]
        body = json.dumps(payload(report))
        headers = {"Content-Type": "application/json", "X-Caption-CSRF": token}
        endpoint = "/caption/api/review"
        assert request(server, endpoint, "POST", body, {"Content-Type": "application/json"})[0] == 403
        assert request(server, endpoint, "POST", body, {**headers, "Origin": "https://elsewhere.example"})[0] == 403
        assert request(server, endpoint, "POST", body, headers)[0] == 200
        assert request(server, endpoint, "POST", body, headers)[0] == 409
        assert data(server, "/caption/api/export?id=one&mode=reviewed")["review_revision"] == 1
        assert data(server, "/caption/api/export?id=one&mode=raw")["segments"][0]["review_status"] == "unreviewed"
        assert len(data(server, "/caption/api/history?id=one")) == 1
        original = source.read_bytes()
        source.write_bytes(original[:-1] + b"!")
        assert request(server, "/caption/api/media?id=one")[0] == 409
        assert request(server, "/caption/api/export?id=one&mode=raw")[0] == 409
        assert request(server, "/caption/api/export?id=one&mode=reviewed")[0] == 409
        changed = payload(report)
        changed["expected_revision"] = 1
        assert request(server, endpoint, "POST", json.dumps(changed), headers)[0] == 409
        assert len(history(root, "one")) == 1
        assert request(server, "/caption/api/batch", headers={"Host": "elsewhere.example"})[0] == 403
        for url in ("/caption/../private", "/caption/api/source?id=../../private", "/caption/api/media?path=/etc/passwd"):
            assert request(server, url)[0] in {400, 404}


@pytest.mark.parametrize("host", ["127.0.0.1:8766", "localhost:8766"])
def test_caption_accepts_ssh_forwarded_port_with_same_origin_and_csrf(batch, host):
    root, _, report, _ = batch
    with running(root) as server:
        assert server.server_port != 8766
        headers = {"Host": host, "Origin": "http://" + host}
        status, _, page = request(server, "/caption/", headers=headers)
        assert status == 200 and b"<html" in page
        assert request(server, "/caption/", "HEAD", headers=headers)[0] == 200
        status, _, content = request(server, "/caption/api/batch", headers=headers)
        assert status == 200
        token = json.loads(content)["csrf_token"]
        body = json.dumps(payload(report))
        post_headers = {**headers, "Content-Type": "application/json"}
        assert request(server, "/caption/api/review", "POST", body, post_headers)[0] == 403
        post_headers["X-Caption-CSRF"] = token
        assert request(server, "/caption/api/review", "POST", body, post_headers)[0] == 200
        assert len(history(root, "one")) == 1


@pytest.mark.parametrize("host", [
    "elsewhere.example:8766", "0.0.0.0:8766", "127.0.0.2:8766", "[::1]:8766",
    "user@localhost:8766", "user:password@127.0.0.1:8766", "localhost:8766/other",
    "localhost:8766?query", "localhost:8766#fragment", "localhost:", "localhost:0",
    "localhost:65536", "localhost:-1", "localhost:abc", "localhost:8766.evil.example",
    "localhost.evil.example:8766", "127.0.0.1.evil.example:8766",
])
def test_caption_rejects_non_loopback_and_malformed_forwarded_hosts(batch, host):
    root, _, _, _ = batch
    with running(root) as server:
        assert request(server, "/caption/api/batch", headers={"Host": host})[0] == 403


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:18866", "http://localhost:8766", "https://127.0.0.1:8766",
    "http://127.0.0.1:8766/", "http://user@127.0.0.1:8766", "null", "",
    "http://127.0.0.1:8766.evil.example", "http://127.0.0.1:8766 http://elsewhere.example",
])
def test_caption_forwarded_port_rejects_mismatched_or_malicious_origin(batch, origin):
    root, _, report, _ = batch
    with running(root) as server:
        host = "127.0.0.1:8766"
        status, _, content = request(server, "/caption/api/batch", headers={"Host": host})
        assert status == 200
        token = json.loads(content)["csrf_token"]
        headers = {"Host": host, "Origin": origin, "Content-Type": "application/json", "X-Caption-CSRF": token}
        assert request(server, "/caption/api/batch", headers=headers)[0] == 403
        assert request(server, "/caption/api/review", "POST", json.dumps(payload(report)), headers)[0] == 403
        assert history(root, "one") == []


def test_report_paths_cannot_escape_caption_root(batch, tmp_path):
    root, _, report, _ = batch
    outside = tmp_path / "outside.json"
    write_json(outside, report)
    write_json(root / "latest-run.json", {"sessions": {"one": {"report_path": str(outside)}}})
    with pytest.raises(ValueError, match="超出"):
        load_result(root, "one")


def test_requested_interval_limits_edits_without_changing_video_origin(batch):
    root, _, report, path = batch
    report["source"]["requested_interval"] = {"start_s": 13.5, "end_s": 16.5}
    report["segments"][0]["start_s"] = 13.5
    write_json(path, report)
    with running(root) as server:
        value = data(server, "/caption/api/source?id=one")
        assert value["result"]["source"]["start_s"] == 12.5
        assert value["result"]["source"]["requested_interval"]["start_s"] == 13.5
        assert value["can_play"] and not value["read_only"]
        body = payload(report)
        body["segments"][0]["start_s"] = 12.5  # Inside source, but outside this requested subclip.
        headers = {"Content-Type": "application/json", "X-Caption-CSRF": data(server, "/caption/api/batch")["csrf_token"]}
        assert request(server, "/caption/api/review", "POST", json.dumps(body), headers)[0] == 400
    assert history(root, "one") == []


def test_failed_index_is_viewable_but_read_only(batch):
    root, _, report, path = batch
    report.update(status="failed", segments=[], error="VideoError: damaged video")
    report["source"] = {k: v for k, v in report["source"].items() if k not in {"start_s", "end_s", "sha256"}}
    write_json(path, report)
    with running(root) as server:
        value = data(server, "/caption/api/source?id=one")
        assert value["read_only"] and not value["can_play"]
        assert value["result"]["error"] == report["error"]
        assert request(server, "/caption/api/export?id=one&mode=raw")[0] == 409


def test_old_run_cannot_write_current_even_when_result_version_is_identical(batch):
    root, _, report, path = batch
    with running(root) as server:
        token = data(server, "/caption/api/batch")["csrf_token"]
        write_json(root / "latest-run.json", {"run_id": "run-two", "status": "succeeded", "sessions": {
            "one": {"status": "succeeded", "report_path": str(path)}}})
        body = payload(report)
        headers = {"Content-Type": "application/json", "X-Caption-CSRF": token}
        assert request(server, "/caption/api/review", "POST", json.dumps(body), headers)[0] == 409
        assert history(root, "one") == []
        old = data(server, "/caption/api/source?id=one&run=run-one")
        assert old["run_id"] == "run-one" and old["read_only"]
        assert data(server, "/caption/api/batch?run=run-one")["run_id"] == "run-one"
        assert data(server, "/caption/api/export?id=one&run=run-one&mode=raw")["result_version"] == report["result_version"]
        body["run_id"] = "run-two"
        assert request(server, "/caption/api/review", "POST", json.dumps(body), headers)[0] == 200


def test_async_preview_http_contract_full_frames_and_original_compatibility(batch):
    root, original, report, _ = batch
    source_bytes = original.read_bytes()
    with running(root) as server:
        endpoint = "/caption/api/playback?id=one&version=" + report["result_version"] + "&run=run-one"
        media = "/caption/api/media?id=one&quality=preview&version=" + report["result_version"]
        assert request(server, media)[0] == 202  # 缓存未准备时不返回半截视频。
        first = data(server, endpoint)
        assert first["state"] == "preparing" and first["preview_url"] is None
        assert first["original_url"].startswith("/caption/api/media?")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ready = data(server, endpoint)
            if ready["state"] == "ready":
                break
            assert ready["state"] != "failed", ready
            time.sleep(.01)
        else:
            pytest.fail("HTTP 预览准备未完成")
        assert ready["frame_count"] == 50 and ready["preserved_all_video_frames"]
        assert ready["source_offset_s"] == 12.5
        assert ready["time_transform"] == {"scale": 1., "source_offset_s": 12.5}
        assert ready["max_bitrate_bps"] == 1_600_000 and ready["audio"] is False
        assert ready["elapsed_s"] >= 0 and ready["width"] == 32 and ready["height"] == 24
        status, _, content = request(server, ready["preview_url"])
        assert status == 200
        with av.open(io.BytesIO(content)) as decoded:
            frames = list(decoded.decode(video=0))
        assert len(frames) == 50
        assert float(frames[0].pts * frames[0].time_base) == 0
        assert float(frames[-1].pts * frames[-1].time_base) == 4.9
        status, _, ranged = request(server, ready["preview_url"], headers={"Range": "bytes=2-8"})
        assert status == 206 and ranged == content[2:9]
        assert request(server, ready["original_url"])[0] == 200
        assert request(server, "/caption/api/media?id=one&quality=unknown")[0] == 400
        assert request(server, endpoint.replace(report["result_version"], "bad-version"))[0] == 409
        assert original.read_bytes() == source_bytes
        original.write_bytes(source_bytes + b"changed")
        assert data(server, endpoint)["state"] == "failed"
        assert request(server, ready["preview_url"])[0] == 409


def test_preview_builder_never_blocks_source_api_and_failed_job_has_no_media(batch, monkeypatch):
    from ego_pipeline.caption import web
    from ego_pipeline.caption.playback import PlaybackCache

    root, _, report, _ = batch
    started, release = threading.Event(), threading.Event()

    def builder(*_):
        started.set()
        assert release.wait(5)
        raise RuntimeError("test encoder failed")

    monkeypatch.setattr(web, "PlaybackCache", lambda path: PlaybackCache(path, workers=1, builder=builder))
    with running(root) as server:
        endpoint = "/caption/api/playback?id=one&version=" + report["result_version"]
        assert data(server, endpoint)["state"] == "preparing"
        assert started.wait(2)
        assert data(server, "/caption/api/source?id=one")["result"]["result_version"] == report["result_version"]
        assert request(server, "/caption/api/media?id=one&quality=preview")[0] == 202
        release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            failed = data(server, endpoint)
            if failed["state"] == "failed":
                break
            time.sleep(.01)
        else:
            pytest.fail("预览失败状态没有发布")
        assert failed["preview_url"] is None and "test encoder failed" in failed["error"]
        assert request(server, "/caption/api/media?id=one&quality=preview")[0] == 409


def test_caption_ui_asset_updates_without_restarting_or_changing_review_token(batch, tmp_path, monkeypatch):
    root, _, _, _ = batch
    asset = tmp_path / 'caption.html'
    asset.write_text('<html>first<script>void 0;</script></html>')
    monkeypatch.setenv('EGO_CAPTION_UI_PATH', str(asset))
    with running(root) as server:
        token = data(server, '/caption/api/batch')['csrf_token']
        status, headers, page = request(server, '/caption/')
        assert status == 200 and b'first' in page and b'<script nonce=' in page
        assert "frame-ancestors 'self'" in headers['Content-Security-Policy']
        asset.write_text('<html>second<script>void 0;</script></html>')
        status, _, page = request(server, '/caption/')
        assert status == 200 and b'second' in page and b'first' not in page
        assert data(server, '/caption/api/batch')['csrf_token'] == token
