"""真实 HTTP 验证多作业只读回接、前缀挂载和登记路径限制。"""

import copy
import json
import sqlite3
import threading
from contextlib import contextmanager

import pytest
from test_precheck import video
from test_precheck_web import data, request

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck.web import ReviewServer
from ego_pipeline.store import write_json


@contextmanager
def running(root):
    with ReviewServer(None, port=0, dispatch_dir=root) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.fixture
def dispatched(tmp_path):
    source = video(tmp_path / "source.mp4", frames=20)
    root = tmp_path / "dispatch"
    entry = {
        "source_id": "source-one",
        "source_session_id": "source-one",
        "entry_id": "qc-one",
        "video_path": str(source),
        "source_sha256": file_digest(source),
        "route": "caption",
        "start_s": 0.0,
        "end_s": 2.0,
        "source_frame_range": [0, 20],
        "interval_id": "interval-one",
        "report_id": "report-one",
        "report_sha256": "a" * 64,
    }
    recipe = "test-recipe"
    key = digest([entry["source_sha256"], "caption", 0.0, 2.0, recipe])
    annotations = root / "jobs" / key / "annotations"
    receipt = root / "receipts" / "receipt.json"
    write_json(receipt, {"schema_version": "ego.precheck.dispatch-admission.v2", "records": [entry]})
    payload = {
        "entry": entry,
        "output": str(annotations),
        "receipt": str(receipt),
        "recipe": recipe,
        "receipt_sha256": file_digest(receipt),
    }
    result = {
        "schema_version": 1,
        "status": "succeeded",
        "result_version": "b" * 64,
        "source": {
            "session_id": "qc-one",
            "source_session_id": "source-one",
            "video_path": str(source),
            "sha256": entry["source_sha256"],
            "start_s": 0.0,
            "end_s": 2.0,
            "requested_interval": {"start_s": 0.0, "end_s": 2.0},
            "admission": {
                name: entry[name]
                for name in ("interval_id", "source_frame_range", "report_id", "report_sha256")
            },
        },
        "segments": [
            {"id": "action-one", "start_s": 0.0, "end_s": 2.0, "caption": "The hand holds the cup."}
        ],
    }
    report = annotations / "reports" / "qc-one.json"
    write_json(report, result)
    run = {
        "run_id": "run-one",
        "status": "succeeded",
        "sessions": {"qc-one": {"status": "succeeded", "report_path": str(report)}},
    }
    write_json(annotations / "latest-run.json", run)
    write_json(annotations.parent / "result.json", {"status": "complete", "summary": run})
    with sqlite3.connect(root / "dispatch.sqlite") as db:
        db.execute(
            "CREATE TABLE jobs(job_key TEXT PRIMARY KEY,source_sha TEXT,route TEXT,start_s REAL,end_s REAL,"
            "recipe TEXT,state TEXT,payload TEXT,updated REAL)"
        )
        db.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
            (
                key,
                entry["source_sha256"],
                "caption",
                0.0,
                2.0,
                recipe,
                "complete",
                json.dumps(payload),
                123.0,
            ),
        )
    return root, key, entry, payload, report


def hashes(root):
    return {str(path.relative_to(root)): file_digest(path) for path in root.rglob("*") if path.is_file()}


def test_caption_job_result_is_linked_read_only_and_uses_its_own_prefix(dispatched):
    root, key, entry, _, _ = dispatched
    before = hashes(root)
    prefix = f"/dispatch/jobs/{key}/caption"
    with running(root) as server:
        listing = data(server, "/api/dispatch/jobs")
        assert listing["total"] == 1 and listing["jobs"][0]["source_id"] == "source-one"
        detail = data(server, "/api/dispatch/jobs/" + key)
        assert detail["result_link_verified"] and detail["receipt"]["verified"]
        assert detail["interval"]["source_frame_range"] == entry["source_frame_range"]
        assert detail["post_annotation_qc"] == "not_checked"
        assert detail["post_annotation_qc_scope"] == "dispatch_summary_only"
        status, headers, content = request(server, prefix + "/")
        assert status == 200 and (prefix + "/api/").encode() in content
        assert "nonce-" in headers["Content-Security-Policy"]
        batch = data(server, prefix + "/api/batch")
        assert batch["read_only"] and batch["sessions"][0]["session_id"] == "qc-one"
        source = data(server, prefix + "/api/source?id=qc-one")
        assert source["read_only"] and source["review"]["revision"] == 0
        assert source["result"]["segments"][0]["caption"] == "The hand holds the cup."
        assert data(server, prefix + "/api/export?id=qc-one&mode=raw")["export_kind"] == "raw"
        assert request(server, prefix + "/api/export?id=qc-one&mode=reviewed")[0] == 409
        assert request(server, prefix + "/api/media?id=qc-one", headers={"Range": "bytes=0-15"})[0] == 206
        assert (
            request(server, prefix + "/api/review", "POST", "{}", {"Content-Type": "application/json"})[0]
            == 405
        )
        assert request(server, prefix + "/api/source?id=qc-one&path=/etc/passwd")[0] == 400
        assert request(server, "/api/dispatch/jobs/" + "f" * 64)[0] == 404
    assert hashes(root) == before
    assert not list(root.rglob("caption-reviews.sqlite"))


def test_main_caption_entry_lists_registered_results_without_caption_dir(dispatched):
    root, key, _, _, _ = dispatched
    before = hashes(root)
    with running(root) as server:
        for path in ("/caption/", "/caption/review"):
            status, headers, body = request(server, path)
            assert status == 200
            assert f"/dispatch/jobs/{key}/caption/".encode() in body
            assert "只读".encode() in body
            assert "尚未配置 Caption 结果目录".encode() not in body
            assert "frame-ancestors 'self'" in headers["Content-Security-Policy"]
        assert request(server, "/caption/", "HEAD")[2] == b""
    assert hashes(root) == before
    assert not list(root.rglob("caption-reviews.sqlite"))


def test_tampered_receipt_and_report_path_cannot_be_followed(dispatched, tmp_path):
    root, key, _, payload, report = dispatched
    receipt = root / "receipts" / "receipt.json"
    original = receipt.read_bytes()
    receipt.write_bytes(original + b" ")
    with running(root) as server:
        detail = data(server, "/api/dispatch/jobs/" + key)
        assert not detail["result_link_verified"]
        assert request(server, f"/dispatch/jobs/{key}/caption/")[0] == 409
    receipt.write_bytes(original)
    # A registered run may name only a result inside its own annotations directory.
    outside = tmp_path / "private.json"
    outside.write_text(report.read_text())
    report.unlink()
    report.symlink_to(outside)
    with running(root) as server:
        assert request(server, f"/dispatch/jobs/{key}/caption/")[0] == 409
    report.unlink()
    report.write_text(outside.read_text())
    wrong = copy.deepcopy(payload)
    wrong["output"] = str(tmp_path)
    with sqlite3.connect(root / "dispatch.sqlite") as db:
        db.execute("UPDATE jobs SET payload=? WHERE job_key=?", (json.dumps(wrong), key))
    with running(root) as server:
        assert data(server, "/api/dispatch/jobs")["jobs"][0]["state"] == "invalid"
        assert request(server, "/api/dispatch/jobs/" + key)[0] == 409


def test_geometry_summary_links_exact_original_frames_without_claiming_post_qc(dispatched):
    root, _, original, _, _ = dispatched
    entry = {**original, "route": "handpose", "entry_id": "geometry-one"}
    recipe = "geometry-test-recipe"
    key = digest([entry["source_sha256"], "handpose", 0.0, 2.0, recipe])
    annotations = root / "jobs" / key / "annotations"
    receipt = root / "receipts" / "geometry.json"
    write_json(receipt, {"schema_version": "ego.precheck.dispatch-admission.v2", "records": [entry]})
    payload = {
        "entry": entry,
        "output": str(annotations),
        "receipt": str(receipt),
        "receipt_sha256": file_digest(receipt),
    }
    clip = {
        "source_id": entry["source_id"],
        "source_fingerprint": entry["source_sha256"],
        "source_frame_range": [0, 20],
        "start_s": 0.0,
        "end_s": 2.0,
        "admission_interval": {
            field: entry[field]
            for field in ("interval_id", "entry_id", "start_s", "end_s", "source_frame_range")
        },
    }
    summary = {
        "run_id": "geometry-run",
        "termination_reason": "completed",
        "finished_at": 123.0,
        "sessions": {"clip-one": {"status": "succeeded", "clip": clip}},
        "sources": {},
    }
    write_json(annotations / "latest-run.json", summary)
    write_json(annotations.parent / "result.json", {"status": "complete", "summary": summary})
    with sqlite3.connect(root / "dispatch.sqlite") as db:
        db.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
            (
                key,
                entry["source_sha256"],
                "handpose",
                0.0,
                2.0,
                recipe,
                "complete",
                json.dumps(payload),
                124.0,
            ),
        )
    with running(root) as server:
        assert data(server, "/api/dispatch/jobs")["total"] == 2
        detail = data(server, "/api/dispatch/jobs/" + key)
        assert detail["result_link_verified"] and detail["summary"] == summary
        assert detail["post_annotation_qc"] == "not_checked" and detail["quality_accuracy_claim"] is False
        assert "caption_url" not in detail
        assert request(server, f"/dispatch/jobs/{key}/caption/")[0] == 409
        summary["sessions"]["clip-one"]["clip"]["source_frame_range"] = [0, 19]
        write_json(annotations / "latest-run.json", summary)
        assert not data(server, "/api/dispatch/jobs/" + key)["result_link_verified"]


def test_current_technical_and_cost_exports_and_retired_links(tmp_path):
    from test_precheck import settings
    from test_precheck_web import running as precheck_server

    from ego_pipeline.precheck import service

    source = video(tmp_path / "input" / "source.mp4", frames=20)
    output = tmp_path / "output"
    service.run_precheck(input_dir=source.parent, output=output, config=settings())
    with precheck_server(output) as server:
        for name in ("technical.json", "cost.json"):
            status, _, content = request(server, "/api/export/" + name)
            assert status == 200 and isinstance(json.loads(content), dict)
        assert request(server, "/api/export/rules.json")[0] == 404
        assert request(server, "/api/export/config.json")[0] == 404


def test_retry_keeps_original_job_key_and_validates_scoped_receipt_audit_chain(dispatched):
    root, key, entry, payload, _ = dispatched

    def retry(previous, attempt, recipe):
        history = root / "jobs" / key / "retry-history" / attempt
        frozen = history / "downstream-config.json"
        write_json(frozen, {"test": "frozen config"})
        manifest = history / "input.jsonl"
        manifest.write_text(json.dumps(entry) + "\n")
        identity = previous.get(
            "original_job_identity",
            {
                "job_key": key,
                "recipe": previous["recipe"],
                "source_sha256": entry["source_sha256"],
                "route": entry["route"],
                "start_s": entry["start_s"],
                "end_s": entry["end_s"],
            },
        )
        archived = history / "previous-result.json"
        archived.write_bytes((root / "jobs" / key / "result.json").read_bytes())
        receipt = history / "retry-admission.json"
        write_json(
            receipt,
            {
                "schema_version": "ego.precheck.dispatch-retry-admission.v2",
                "records": [entry],
                "precheck_config_sha256": "c" * 64,
                "recipes": {entry["route"]: recipe},
                "previous_receipt": previous["receipt"],
                "previous_receipt_sha256": previous["receipt_sha256"],
                "original_job_identity": identity,
                "attempt_recipe": recipe,
            },
        )
        audit = history / "retry.json"
        write_json(
            audit,
            {
                "schema_version": "ego.precheck.dispatch-retry.v1",
                "attempt_id": attempt,
                "job_key": key,
                "previous_state": "failed",
                "previous_payload": previous,
                "previous_result": str(archived),
                "previous_result_sha256": file_digest(archived),
                "original_job_identity": identity,
                "attempt_recipe": recipe,
                "downstream_config_input": "/private/test-config.json",
                "downstream_config_sha256": file_digest(frozen),
            },
        )
        value = {
            **previous,
            "recipe": recipe,
            "attempt_recipe": recipe,
            "original_job_identity": identity,
            "retry_history": [*previous.get("retry_history", []), str(audit)],
            "downstream_config": str(frozen),
            "downstream_config_sha256": file_digest(frozen),
            "manifest": str(manifest),
            "manifest_sha256": file_digest(manifest),
            "receipt": str(receipt),
            "receipt_sha256": file_digest(receipt),
            "precheck_config_sha256": "c" * 64,
        }
        with sqlite3.connect(root / "dispatch.sqlite") as db:
            db.execute("UPDATE jobs SET payload=?,recipe=? WHERE job_key=?", (json.dumps(value), recipe, key))
        return value

    first = retry(payload, "1" * 32, "new-attempt-recipe")
    second = retry(first, "2" * 32, "second-attempt-recipe")
    with running(root) as server:
        listing = data(server, "/api/dispatch/jobs")
        assert listing["jobs"][0]["state"] == "complete"
        detail = data(server, "/api/dispatch/jobs/" + key)
        assert detail["result_link_verified"] and detail["receipt"]["verified"]
        assert request(server, f"/dispatch/jobs/{key}/caption/")[0] == 200
        audit_path = root / "jobs" / key / "retry-history" / ("2" * 32) / "retry.json"
        original = audit_path.read_bytes()
        broken = json.loads(original)
        broken["previous_payload"]["receipt_sha256"] = "f" * 64
        write_json(audit_path, broken)
        assert not data(server, "/api/dispatch/jobs/" + key)["result_link_verified"]
        assert request(server, f"/dispatch/jobs/{key}/caption/")[0] == 409
        audit_path.write_bytes(original)
        frozen = root / "jobs" / key / "retry-history" / ("2" * 32) / "downstream-config.json"
        frozen.write_text('{"test":"changed"}')
        assert not data(server, "/api/dispatch/jobs/" + key)["result_link_verified"]
    wrong = {**second, "receipt": payload["receipt"], "receipt_sha256": payload["receipt_sha256"]}
    with sqlite3.connect(root / "dispatch.sqlite") as db:
        db.execute("UPDATE jobs SET payload=? WHERE job_key=?", (json.dumps(wrong), key))
    with running(root) as server:
        assert not data(server, "/api/dispatch/jobs/" + key)["result_link_verified"]
