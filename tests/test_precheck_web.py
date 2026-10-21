"""通过真实 HTTP 与预检快照验证播放、复核和准入边界。"""

import http.client
import json
import re
import shutil
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_precheck import jsonl, settings, video

from ego_pipeline.cli import _parser, main
from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import service
from ego_pipeline.precheck.web import ReviewServer


@contextmanager
def running(root):
    with ReviewServer(root, port=0) as server:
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
    source = video(tmp_path / "input" / "valid.mp4", frames=10)
    broken = source.with_name("broken.mp4")
    broken.write_bytes(b"not a valid mp4")
    manifest = jsonl(
        tmp_path / "inputs.jsonl",
        [
            {
                "source_id": "good",
                "video_path": str(source),
                "provenance": {"title": "<script>不执行</script>"},
            },
            {"source_id": "broken", "video_path": str(broken)},
            {"source_id": "missing", "video_path": str(source.with_name("missing.mp4"))},
        ],
    )
    root = tmp_path / "output"
    service.run_precheck(manifest=manifest, output=root, config=settings())
    with running(root) as server:
        yield server, root, source


def review_payload(server, sid="good", **changes):
    batch = data(server, "/api/batch")
    report = data(server, f"/api/report/{sid}")["report"]
    payload = {
        "snapshot": batch["snapshot"],
        "report_id": report["report_id"],
        "source_sha256": report["source"]["sha256"],
        "rules_revision": report["rules_revision"],
        "route": "caption",
        "decision": "pass",
        "reviewer": "测试复核人",
        "evidence": "已检查工程测试画面，保存流程验证",
        **changes,
    }
    return payload, {"Content-Type": "application/json", "X-Precheck-CSRF": batch["csrf_token"]}


def post(server, payload, headers):
    return request(server, "/api/review", "POST", json.dumps(payload), headers)


def test_workspace_reads_real_reports_and_null_metrics(batch):
    server, _, _ = batch
    listing = data(server, "/api/batch")
    assert listing["mode"] == "report"
    assert {r["routes"]["caption"]["decision"] for r in listing["rows"]} == {"review", "exclude", "error"}
    detail = data(server, "/api/report/good")
    assert detail["report"]["analysis"]["metrics"].get("hand_blur_ratio") is None
    assert detail["can_pass"] == {"handpose": False, "caption": True}
    assert not data(server, "/api/report/missing")["can_review"]
    assert not data(server, "/api/report/broken")["can_pass"]["caption"]
    for path in ("/", "/app.js", "/styles.css"):
        status, headers, content = request(server, path)
        assert status == 200 and content
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert request(server, "/evidence/good/0")[0] == 200


def test_unconfigured_caption_has_embeddable_empty_page_but_no_results(batch):
    server, root, _ = batch
    status, headers, content = request(server, "/caption/")
    assert status == 200
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    assert "尚未配置 Caption 结果目录" in content.decode()
    assert b"--caption-dir" in content
    assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" not in headers["Content-Security-Policy"]
    assert int(headers["Content-Length"]) == len(content)
    status, head_headers, body = request(server, "/caption/", "HEAD")
    assert status == 200 and body == b""
    assert head_headers["Content-Length"] == headers["Content-Length"]
    assert head_headers["Content-Security-Policy"] == headers["Content-Security-Policy"]
    assert request(server, "/caption/")[2] == content  # No per-request result or source is invented.
    for path in ("/caption/api/batch", "/caption/api/source?id=demo", "/caption/unknown"):
        status, api_headers, body = request(server, path)
        assert status == 404
        assert json.loads(body) == {"error": "尚未配置 Caption 结果目录，请指定 --caption-dir"}
        assert "frame-ancestors 'none'" in api_headers["Content-Security-Policy"]
    assert request(server, "/caption/", "POST", "{}")[0] == 404
    assert request(server, "/caption/", headers={"Origin": "https://elsewhere.example"})[0] == 403
    assert request(server, "/caption/", headers={"Host": "elsewhere.example"})[0] == 403
    assert "frame-ancestors 'none'" in request(server, "/")[1]["Content-Security-Policy"]
    assert not list(root.rglob("captions.json"))


def test_empty_workspace_starts_without_creating_module_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with running(None) as server:
        assert server.caption_only is False
        assert server.default_module == "precheck"
        assert server.hand_qc_handler is None and server.caption_handler is None
        listing = data(server, "/api/batch")
        assert listing["snapshot"] is None and listing["rows"] == []
        assert listing["name"] == "未加载原始视频预检" and listing["notice"]
        status, headers, home = request(server, "/")
        assert status == 200 and b'data-default-module="precheck"' in home
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert b"if (false && !location.hash)" in request(server, "/app.js")[2]
        for path, label, flag in (("/hand-qc/", "手部标注质检", "--hand-qc-dir"),
                                  ("/hand-qc/review", "手部标注质检", "--hand-qc-dir"),
                                  ("/caption/", "Caption", "--caption-dir")):
            status, headers, body = request(server, path)
            assert status == 200 and label in body.decode() and flag in body.decode()
            assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]
            status, head_headers, empty = request(server, path, "HEAD")
            assert status == 200 and empty == b""
            assert head_headers["Content-Length"] == str(len(body))
            assert head_headers["Content-Security-Policy"] == headers["Content-Security-Policy"]
            assert request(server, path, "POST", "{}")[0] == 404
        for path in ("/hand-qc/api/workbench", "/hand-qc/api/batch", "/caption/api/batch"):
            status, headers, body = request(server, path)
            assert status == 404 and set(json.loads(body)) == {"error"}
            assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert request(server, "/api/report/missing")[0] == 409
    assert list(tmp_path.iterdir()) == []


def test_empty_workspace_cli_and_explicit_bad_precheck_directory(tmp_path, monkeypatch):
    args = _parser().parse_args(["precheck-web"])
    assert args.run_dir is args.hand_qc_dir is args.caption_dir is None
    calls = []
    monkeypatch.setattr("ego_pipeline.precheck.web.serve", lambda *args: calls.append(args))
    assert main(["precheck-web"]) == 0
    assert calls == [(None, "127.0.0.1", 8766, None, None)]
    missing = tmp_path / "removed-precheck"
    with pytest.raises(FileNotFoundError):
        ReviewServer(missing, port=0)
    assert not missing.exists()
    broken = tmp_path / "broken-precheck"
    broken.mkdir()
    (broken / "latest.json").write_text("invalid JSON")
    with pytest.raises(ValueError):
        ReviewServer(broken, port=0)
    assert not (broken / "hand-qc").exists()


def test_hand_visualization_bookmarks_enter_shell_without_redirecting_iframe():
    from urllib.parse import parse_qs, urlsplit

    with running(None) as server:
        for path, view in (("/hand-qc/review", "review"), ("/hand-qc/", "tasks")):
            status, headers, _ = request(server, path + "?run=saved-run&ignored=discarded",
                                         headers={"Sec-Fetch-Dest": "document"})
            assert status == 302
            target = urlsplit(headers["Location"])
            assert target.path == "/" and target.fragment == "hand-qc"
            assert parse_qs(target.query) == {"run": ["saved-run"], "qc_view": [view]}
            status, headers, page = request(server, path + "?run=saved-run",
                                            headers={"Sec-Fetch-Dest": "iframe"})
            assert status == 200 and "尚未配置" in page.decode()
            assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]


def test_video_stream_supports_seek_and_head(batch):
    server, _, source = batch
    original = source.read_bytes()
    status, headers, content = request(server, "/media/good", headers={"Range": "bytes=10-29"})
    assert status == 206 and content == original[10:30]
    assert headers["Content-Range"] == f"bytes 10-29/{len(original)}"
    assert request(server, "/media/good", headers={"Range": "bytes=-7"})[2] == original[-7:]
    status, headers, content = request(server, "/media/good", "HEAD")
    assert status == 200 and not content and int(headers["Content-Length"]) == len(original)
    for value in ("bytes=999999-", "bytes=10-2", "bytes=1-2,3-4", "bytes=-0"):
        assert request(server, "/media/good", headers={"Range": value})[0] == 416
    assert request(server, "/media/missing")[0] == 409


@pytest.mark.parametrize("review_kind", [None, "human", "ai"])
def test_saved_review_creates_snapshot_history_and_keeps_report_mode_closed(batch, review_kind):
    server, root, _ = batch
    kind_field = {} if review_kind is None else {"review_kind": review_kind}
    payload, headers = review_payload(server, **kind_field)
    assert post(server, payload, headers)[0] == 200
    detail = data(server, "/api/report/good")
    assert detail["snapshot"] != payload["snapshot"]
    assert detail["report"]["routes"]["caption"]["decision"] == "pass"
    assert detail["report"]["routes"]["handpose"]["decision"] == "review"
    assert detail["machine_routes"]["caption"]["decision"] == "review"
    assert detail["history"][0]["reviewer"] == "测试复核人"
    expected_kind = review_kind or "human"
    assert detail["history"][0]["review_kind"] == expected_kind
    assert detail["report"]["routes"]["caption"]["review"]["review_kind"] == expected_kind
    assert detail["report"]["routes"]["caption"]["reasons"] == [
        "ai_review" if expected_kind == "ai" else "manual_review"]
    assert data(server, "/api/batch")["rows"][0]["routes"]["caption"]["review"]["review_kind"] == expected_kind
    assert not request(server, "/api/export/accepted.caption.jsonl")[2]
    assert len(request(server, "/api/export/candidates.caption.jsonl")[2].splitlines()) == 1
    assert len(service.reviews_history(root)) == 1
    assert post(server, payload, headers)[0] == 409  # Double-click / stale tab cannot submit twice.
    for path in ("/api/report/good", "/media/good", "/api/export/summary.csv"):
        assert request(server, f"{path}?snapshot={payload['snapshot']}")[0] == 409
    payload, headers = review_payload(server, decision="exclude", evidence="复查后记录排除")
    assert post(server, payload, headers)[0] == 200
    assert data(server, "/api/report/good")["report"]["routes"]["caption"]["decision"] == "exclude"
    assert len(service.reviews_history(root)) == 2


def test_review_kind_rejects_unknown_values_without_writing(batch):
    server, root, _ = batch
    for value in ("", "AI", "robot", None, True, [], {}):
        payload, headers = review_payload(server, review_kind=value)
        status, _, body = post(server, payload, headers)
        assert status == 400 and "review_kind" in json.loads(body)["error"]
    assert not service.reviews_history(root)


@pytest.mark.parametrize("sid,expected", [("good", "review"), ("broken", "exclude")])
def test_ai_anomaly_stays_pending_without_admission(batch, sid, expected):
    server, root, _ = batch
    evidence = "AI 发现手部遮挡或检查异常，留待处理，暂不打标"
    payload, headers = review_payload(server, sid, route="handpose", review_kind="ai",
                                      decision="review", evidence=evidence)
    assert post(server, payload, headers)[0] == 200
    detail = data(server, f"/api/report/{sid}")
    assert detail["report"]["routes"]["handpose"]["decision"] == expected
    assert detail["report"]["routes"]["handpose"]["review"]["decision"] == "review"
    assert detail["report"]["routes"]["handpose"]["review"]["evidence"] == evidence
    assert detail["history"][-1]["review_kind"] == "ai"
    assert not request(server, "/api/export/accepted.handpose.jsonl")[2]
    assert len(service.reviews_history(root)) == 1


def test_pending_ui_keeps_optional_manual_actions_and_compatible_status(batch):
    server, _, _ = batch
    page = request(server, "/")[2].decode()
    script = request(server, "/app.js")[2].decode()
    assert 'aria-label="预检待处理"' in page
    assert "自动质检未通过，暂不打标" in page
    assert "不要求逐条人工复核" in page
    assert "质检结论与可选处理" in page
    assert 'id="review-form"' in page and 'id="history-list"' in page
    assert 'value="pass"' in page and 'value="exclude"' in page
    assert 'review: "待处理"' in script and "AI 质检待处理" in script
    assert "AI 建议人工复核" not in script and "待人工复核" not in script
    assert 'review_kind: "human"' in script  # Optional manual submission keeps its identity.
    report = data(server, "/api/report/good")["report"]
    assert report["routes"]["caption"]["decision"] == "review"
    assert not request(server, "/api/export/accepted.caption.jsonl")[2]


@pytest.fixture(params=["enforce", "report"])
def mixed_workflow_batch(tmp_path, request):
    """合成四种报告结论，仅验证展示/导出契约，不运行或声称通过媒体检测。"""
    root = tmp_path / "mixed"
    root.mkdir()
    config = settings()
    config["mode"] = request.param
    reports = []
    for decision in ("pass", "review", "exclude", "error"):
        source_path = tmp_path / f"synthetic-{decision}.mp4"
        source_path.write_bytes(f"synthetic workflow test: {decision}".encode())
        source = {"source_id": decision, "video_path": str(source_path), "sha256": file_digest(source_path),
                  "size_bytes": source_path.stat().st_size}
        reports.append({"source": source, "analysis": {"status": "complete", "hand_status": "complete",
                        "metadata": {}, "coverage": {}, "metrics": {}}, "analysis_dir": str(tmp_path),
                        "analysis_key": digest(decision), "policy_key": digest(config["rules"]),
                        "rules_revision": config["rules"]["revision"], "created_at": 1,
                        "report_id": digest(source),
                        "routes": {route: {"decision": decision, "reasons": ["synthetic-test-only"]}
                                   for route in ("caption", "handpose")}})
    service.finish_batch(root, reports, config, {})
    with running(root) as server:
        yield server, request.param


def test_pending_export_and_http_workflow_cover_all_noneligible_states(mixed_workflow_batch):
    server, mode = mixed_workflow_batch
    listing = data(server, "/api/batch")
    eligible = {"pass"} if mode == "enforce" else set()
    pending = {"pass", "review", "exclude", "error"} - eligible
    for route in ("caption", "handpose"):
        assert listing["summary"]["workflow"][route] == {"eligible": len(eligible), "pending": len(pending)}
        assert {row["source_id"] for row in listing["rows"]
                if row["workflow"][route]["annotation_eligible"]} == eligible
        assert {row["source_id"] for row in listing["rows"]
                if row["workflow"][route]["workflow_status"] == "pending"} == pending
        status, _, content = request(server, f"/api/export/pending.{route}.jsonl")
        assert status == 200
        exported = [json.loads(line) for line in content.splitlines()]
        assert {row["source_id"] for row in exported} == pending
        assert all(not row["annotation_eligible"] and row["workflow_status"] == "pending" for row in exported)
        assert {row["decision"] for row in exported} == pending  # Original diagnoses stay intact.
        for original in ("review", "exclude", "error"):
            legacy = request(server, f"/api/export/{original}.{route}.jsonl")
            assert legacy[0] == 200 and len(legacy[2].splitlines()) == 1
    for row in listing["rows"]:
        detail = data(server, f"/api/report/{row['source_id']}")
        assert detail["workflow"] == row["workflow"]
        assert detail["report"]["routes"] == row["routes"]
    page = request(server, "/")[2].decode()
    assert re.findall(r'data-status="([^"]+)"', page) == ["all", "eligible", "pending"]
    assert '<option value="pending">当前用途待处理清单</option>' in page
    assert 'id="diagnostic-kind"' in page


@pytest.mark.skipif(not shutil.which("node"), reason="前端契约执行需要 Node.js")
def test_frontend_pending_filter_counts_and_export_match_http(mixed_workflow_batch):
    server, mode = mixed_workflow_batch
    listing = data(server, "/api/batch")
    script = request(server, "/app.js")[2].decode()
    definitions = script.split('\nfor (const button of document.querySelectorAll("[data-status]"))', 1)[0]
    harness = """
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {textContent: '', options: [{}, {}],
    classList: {toggle() {}}, setAttribute() {}});
  return elements.get(id);
}
globalThis.location = {search: '', hash: '#precheck'};
globalThis.document = {getElementById: element, querySelector: element, querySelectorAll: () => []};
"""
    checks = """
state.batch = BATCH;
state.route = 'handpose';
renderOverview();
state.status = 'pending';
const pending = filtered().map(row => row.source_id).sort();
state.status = 'eligible';
const eligible = filtered().map(row => row.source_id).sort();
state.status = 'pending'; state.diagnostic = 'error';
const errors = filtered().map(row => row.source_id);
console.log(JSON.stringify({pending, eligible, errors,
  counts: ['all', 'eligible', 'pending'].map(key => element('count-' + key).textContent),
  sidebar: element('nav-review-count').textContent,
  pendingExport: exportName('pending'), passExport: exportName('pass')}));
""".replace("BATCH", json.dumps(listing))
    result = subprocess.run([shutil.which("node"), "-e", harness + definitions + checks],
                            check=True, capture_output=True, text=True)
    actual = json.loads(result.stdout)
    assert actual["pending"] == (["error", "exclude", "review"] if mode == "enforce"
                                  else ["error", "exclude", "pass", "review"])
    assert actual["eligible"] == (["pass"] if mode == "enforce" else [])
    assert actual["errors"] == ["error"]
    assert actual["counts"] == [4, 1 if mode == "enforce" else 0, 3 if mode == "enforce" else 4]
    assert actual["sidebar"] == len(actual["pending"])
    assert actual["pendingExport"] == "pending.handpose.jsonl"
    assert actual["passExport"] == ("accepted" if mode == "enforce" else "candidates") + ".handpose.jsonl"


def test_legacy_review_history_defaults_to_human(batch):
    server, root, _ = batch
    payload, _ = review_payload(server)
    legacy = {key: value for key, value in payload.items() if key != "snapshot"}
    legacy.update(reviewed_at=1, review_id="legacy-human")
    (root / "reviews.json").write_text(json.dumps([legacy]))
    _, reports, config = service.load_snapshot(root)
    service.finish_batch(root, reports, config, {})
    detail = data(server, "/api/report/good")
    assert detail["history"][0]["review_kind"] == "human"
    assert detail["report"]["routes"]["caption"]["reasons"] == ["manual_review"]
    assert detail["report"]["routes"]["caption"]["review"]["review_kind"] == "human"


def test_review_rejects_invalid_or_forged_inputs_without_writing(batch):
    server, root, _ = batch
    for sid, changes in [
        ("good", {"evidence": " "}),
        ("good", {"route": "handpose"}),
        ("good", {"source_sha256": "0" * 64}),
        ("good", {"rules_revision": "old"}),
        ("broken", {}),
        ("missing", {}),
        ("good", {"decision": "review"}),
        ("good", {"decision": "review", "review_kind": "human"}),
    ]:
        payload, headers = review_payload(server, sid, **changes)
        assert post(server, payload, headers)[0] == 400
    assert service.reviews_history(root) == []


def test_changed_source_is_rehashed_even_when_size_matches(batch):
    server, root, source = batch
    payload, headers = review_payload(server)
    original = source.read_bytes()
    source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert post(server, payload, headers)[0] == 400
    assert service.reviews_history(root) == []
    source.write_bytes(b"changed-size")
    assert data(server, "/api/report/good")["media_state"] == "changed"
    assert request(server, "/media/good")[0] == 409


def test_only_known_files_and_same_origin_review_are_allowed(batch, tmp_path):
    server, root, _ = batch
    payload, headers = review_payload(server)
    assert post(server, payload, {"Content-Type": "application/json"})[0] == 403
    assert post(server, payload, {**headers, "Origin": "http://untrusted.example"})[0] == 403
    assert request(server, "/api/batch", headers={"Host": "untrusted.example"})[0] == 403
    for path in (
        "/media/unknown",
        "/api/export/reviews.json",
        "/../pyproject.toml",
        "/%2e%2e/pyproject.toml",
    ):
        assert request(server, path)[0] == 404
    detail = data(server, "/api/report/good")
    evidence = Path(detail["report"]["analysis_dir"]) / detail["report"]["analysis"]["evidence"][0]["path"]
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private content")
    evidence.unlink()
    evidence.symlink_to(outside)
    assert request(server, "/evidence/good/0")[0] == 403
    assert not service.reviews_history(root)


def test_cli_and_loopback_binding(batch):
    _, root, _ = batch
    args = _parser().parse_args(["precheck-web", "--run-dir", str(root), "--port", "8767"])
    assert args.port == 8767 and args.host == "127.0.0.1"
    with pytest.raises(ValueError, match="仅绑定本机"):
        ReviewServer(root, host="0.0.0.0")


def test_hand_qc_mounted_same_origin_and_separate_reviews(batch, tmp_path):
    from test_hand_qc import dataset, wait_web_job

    from ego_pipeline.hand_qc.service import run
    from ego_pipeline.hand_qc.workbench import Workbench

    server, root, _ = batch
    manifest, _, _ = dataset(tmp_path / "hand-input")
    result = run(manifest, root / "hand-qc")
    rid = result["run_id"]
    status, _, homepage = request(server, "/")
    assert status == 200 and b'nav-hand-qc' in homepage and b'hand-qc-frame' in homepage
    status, headers, page = request(server, "/hand-qc/")
    assert status == 200
    assert b'const QC_BASE = "/hand-qc"' in page
    assert b'color-scheme: light' in page
    assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]
    assert "'nonce-" in headers["Content-Security-Policy"]
    assert request(server, "/hand-qc")[0] == 302
    status, _, page = request(server, "/hand-qc/review?run=" + rid)
    assert status == 200 and b'const QC_BASE = "/hand-qc"' in page
    workspace = data(server, "/hand-qc/api/workbench")
    assert workspace["batches"][0]["run_id"] == rid
    assert "csrf_token" in data(server, "/api/batch")  # 原预检接口仍独立。
    report = data(server, "/hand-qc/api/source?id=sample&run=" + rid)
    status, _, media = request(server, "/hand-qc/api/video?id=sample&run=" + rid,
                               headers={"Range": "bytes=0-19"})
    assert status == 206 and len(media) == 20
    status, _, still = request(server, "/hand-qc/api/still?id=sample&frame=3&run=" + rid)
    assert status == 200 and still.startswith(b'\xff\xd8')
    frame = data(server, "/hand-qc/api/frame?id=sample&frame=3&run=" + rid)
    by_time = data(server, "/hand-qc/api/frame?id=sample&time=" + str(frame["timestamp_s"]) + "&run=" + rid)
    assert by_time["frame_index"] == frame["frame_index"] == 3
    assert request(server, "/hand-qc/api/frame?id=sample&time=nan&run=" + rid)[0] == 400
    review = {"kind": "audit", "run_id": rid, "source_id": "sample", "reviewer": "测试",
              "start_s": report["start_s"], "end_s": report["end_s"], "complete": True, "issues": []}
    headers = {"Content-Type": "application/json", "X-QC-Token": workspace["token"]}
    path = "/hand-qc/api/review?run=" + rid
    assert request(server, path, "POST", json.dumps(review), headers)[0] == 200
    assert len(data(server, "/hand-qc/api/reviews?run=" + rid)) == 1
    assert not data(server, "/api/report/good")["history"]
    status, _, job = request(server, "/hand-qc/api/jobs", "POST",
                            json.dumps({"kind": "evaluate", "run_id": rid}), headers)
    assert status == 202
    jid = json.loads(job)["id"]
    done = wait_web_job(Workbench(root / "hand-qc"), jid)
    assert done["status"] == "completed"
    assert data(server, "/hand-qc/api/job-artifact?job=" + jid + "&name=evaluation.json")["run_id"] == rid
    headers["Origin"] = "https://example.com"
    assert request(server, path, "POST", json.dumps(review), headers)[0] == 403
    assert request(server, "/hand-qc/api/batch?run=../../outside")[0] == 400


def test_unified_cli_accepts_existing_hand_qc_directory():
    args = _parser().parse_args(["precheck-web", "--run-dir", "/data/precheck", "--hand-qc-dir", "/data/hand-qc"])
    assert args.hand_qc_dir == "/data/hand-qc"


def test_hand_qc_command_uses_unified_shell_without_precheck(tmp_path):
    with ReviewServer(None, hand_qc_root=tmp_path / "hands", port=0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, _, page = request(server, "/")
            assert status == 200 and b'nav-hand-qc' in page and b'precheck-view' in page
            assert b'data-default-module="hand-qc"' in page
            assert data(server, "/api/batch")["snapshot"] is None
            assert data(server, "/api/batch")["rows"] == []
            assert data(server, "/hand-qc/api/workbench")["batches"] == []
            assert request(server, "/api/report/missing")[0] == 409
            status, headers, _ = request(server, "/review?run=example")
            assert status == 302 and headers["Location"] == "/?run=example&qc_view=review#hand-qc"
        finally:
            server.shutdown()
            thread.join(timeout=5)
    args = _parser().parse_args(["hand-qc-web", "--run-dir", "/data/hands"])
    assert args.port == 8766 and args.precheck_dir is None


def test_both_commands_share_shell_and_existing_precheck(batch):
    original, root, _ = batch
    with ReviewServer(root, hand_qc_root=root / "hands", port=0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert request(server, "/")[2] == request(original, "/")[2]
            assert b'data-default-module="precheck"' in request(server, "/")[2]
            assert data(server, "/api/batch")["snapshot"] == data(original, "/api/batch")["snapshot"]
            assert len(data(server, "/api/batch")["rows"]) == 3
        finally:
            server.shutdown()
            thread.join(timeout=5)
