import http.client
import json
import threading
from contextlib import contextmanager

import pytest
from test_precheck import settings, video

from ego_pipeline.precheck import service
from ego_pipeline.precheck.web import ReviewServer


@contextmanager
def running(root, **kwargs):
    with ReviewServer(root, port=0, **kwargs) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)


def request(server, path, method="GET", body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def data(server, path):
    status, _, payload = request(server, path)
    assert status == 200, payload
    return json.loads(payload)


@pytest.fixture
def batch(tmp_path):
    source = video(tmp_path / "input" / "source.mp4", black=True)
    root = tmp_path / "output"
    service.run_precheck(input_dir=source.parent, output=root, config=settings())
    with running(root) as server:
        yield server, root, source


def test_batch_has_raw_numerics_and_no_quality_or_review_controls(batch):
    server, root, source = batch
    value = data(server, "/api/batch")
    assert len(value["rows"]) == 1 and value["admission_policy"] == "technical_only"
    assert value["rows"][0]["metric_computation_status"] == "complete"
    detail = data(server, "/api/report/" + value["rows"][0]["source_id"])
    assert "can_review" not in detail and "rules" not in detail
    assert request(server, "/api/review", method="POST", body="{}")[0] == 404


def test_media_uses_ranges_and_rejects_same_size_source_replacement(batch):
    server, root, source = batch
    sid = data(server, "/api/batch")["rows"][0]["source_id"]
    status, headers, payload = request(server, "/media/" + sid, headers={"Range": "bytes=0-15"})
    assert status == 206 and len(payload) == 16
    original = source.read_bytes()
    source.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    assert request(server, "/media/" + sid)[0] == 409


def test_empty_workspace_loads_without_creating_directories(tmp_path):
    with running(None) as server:
        assert data(server, "/api/batch")["rows"] == []
        assert request(server, "/")[0] == 200
        assert request(server, "/caption/")[0] == 200
        assert request(server, "/api/report/missing")[0] == 409
    assert not list(tmp_path.iterdir())


def test_security_and_old_export_links(batch):
    server, root, source = batch
    assert request(server, "/api/batch", headers={"Origin": "https://elsewhere.example"})[0] == 403
    assert request(server, "/api/export/rules.json")[0] == 404
    assert request(server, "/api/export/technical.json")[0] == 200


def test_real_raw_metrics_selection_is_sparse_and_downloadable(tmp_path):
    import time

    from test_precheck import jsonl

    source = video(tmp_path / "input" / "source.mp4", black=True, frames=20)
    manifest = jsonl(
        tmp_path / "source.jsonl",
        [{"source_id": "source", "video_id": "video-one", "import_id": "a" * 64, "video_path": str(source)}],
    )
    root = tmp_path / "raw"
    service.run_precheck(manifest=manifest, output=root, config=settings())
    snapshot = service.load_snapshot(root)[0]
    with running(root) as server:
        for path in ("/metrics", "/metrics-ui.js", "/metrics-ui.css"):
            assert request(server, path)[0] == 200
        catalog = data(server, "/api/metrics/catalog")
        assert any(run["run_id"] == snapshot.name for run in catalog["runs"])
        query = {
            "raw_run_id": snapshot.name,
            "target": "frame",
            "conditions": [
                {"stage": "raw", "level": "frame", "metric": "dark_pixel_ratio", "op": "between", "min": 0.99}
            ],
        }
        status, _, payload = request(
            server,
            "/api/metrics/selections",
            method="POST",
            body=json.dumps(query),
            headers={"Content-Type": "application/json", "X-Metrics-CSRF": catalog["csrf_token"]},
        )
        assert status == 202, payload
        selected = json.loads(payload)
        deadline = time.monotonic() + 10
        while selected["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.01)
            selected = data(server, "/api/metrics/selections/" + selected["id"])
        assert selected["status"] == "succeeded", selected
        rows = data(server, "/api/metrics/selections/" + selected["id"] + "/rows?kind=frames")
        assert rows["total"] == 2
        assert [row["source_frame_index"] for row in rows["rows"]] == [0, 10]
        intervals = data(server, "/api/metrics/selections/" + selected["id"] + "/rows?kind=intervals")
        assert intervals["total"] == 2
        assert request(server, selected["downloads"]["details"])[0] == 200
