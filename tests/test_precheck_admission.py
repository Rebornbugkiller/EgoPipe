"""几何显式准入门禁：使用合成报告，不启动视频索引、模型或 GPU。"""
import copy
import json
from pathlib import Path

import pytest

from ego_pipeline import cli, pipeline
from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import admission, service
from ego_pipeline.precheck.policy import evaluate_policy
from ego_pipeline.precheck.settings import validate_settings


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture
def accepted(tmp_path):
    config = validate_settings({"mode": "enforce", "rules": {
        "revision": "synthetic-test-only", "calibrated": True,
        "handpose": {"hand_usable_ratio": {"min": .5}}, "caption": {"duration_s": {"min": 1}}}})
    config_path = tmp_path / "precheck.json"
    config_path.write_text(json.dumps(config))
    root = tmp_path / "precheck"
    reports = []
    for number in (1, 2):
        source_path = tmp_path / f"synthetic-source-{number}.mp4"
        source_path.write_bytes(f"synthetic test source {number}; not decoded".encode())
        source = {"source_id": f"source-{number}", "video_path": str(source_path),
                  "sha256": file_digest(source_path),
                  "provenance": {"catalog_import_id": "a" * 64,
                                 "metadata": {"level1": "test-category", "level2": "test-action"}}}
        analysis = {"status": "complete", "hand_status": "complete", "media_invalid": False,
                    "coverage": {"decode": "full"}, "metadata": {"duration_s": 4},
                    "metrics": {"hand_usable_ratio": .8, "duration_s": 4}}
        analysis_key = digest({"source_sha256": source["sha256"], "recipe": service.analysis_identity(config)})
        policy_key = digest(config["rules"])
        reports.append({"source": source, "analysis": analysis, "analysis_key": analysis_key,
                        "analysis_dir": str(tmp_path), "policy_key": policy_key,
                        "report_id": digest({"source": source, "analysis_key": analysis_key}),
                        "rules_revision": config["rules"]["revision"],
                        "routes": evaluate_policy(analysis, config["rules"])})
    root.mkdir()
    service.finish_batch(root, copy.deepcopy(reports), config, {})
    snapshot, _, _ = service.load_snapshot(root)
    return {"manifest": snapshot / "accepted.handpose.jsonl", "config_path": config_path,
            "config": config, "root": root, "reports": reports}


def test_validated_handpose_sessions_keep_quality_lineage_and_categories(accepted):
    sessions, receipt = admission.read_admitted_sessions(accepted["manifest"], accepted["config_path"])
    assert [session.session_id for session in sessions] == ["source-1", "source-2"]
    assert all(session.tags == ["test-category", "test-action"] for session in sessions)
    assert receipt["manifest_sha256"] == file_digest(accepted["manifest"])
    assert receipt["verified"] == 2
    assert receipt["records"][0]["report_id"] == accepted["reports"][0]["report_id"]
    assert receipt["records"][0]["provenance"]["catalog_import_id"] == "a" * 64


@pytest.mark.parametrize("kind", ["empty", "ordinary", "mixed", "review", "error", "exclude", "caption",
                                  "duplicate", "invalid-id", "missing-snapshot", "mixed-snapshots"])
def test_invalid_manifest_never_constructs_sessions_or_runs_pipeline(accepted, tmp_path, monkeypatch, kind):
    rows = service.read_jsonl(accepted["manifest"])
    if kind == "empty":
        rows = []
    elif kind in {"ordinary", "mixed"}:
        ordinary = {"session_id": "plain", "video_path": rows[0]["video_path"]}
        rows = [ordinary] if kind == "ordinary" else [rows[0], ordinary]
    elif kind in {"review", "error", "exclude"}:
        rows[1]["decision"] = kind
    elif kind == "caption":
        rows[1]["route"] = "caption"
    elif kind == "duplicate":
        rows[1] = rows[0]
    elif kind == "invalid-id":
        rows[1]["source_id"] = "../report"
    elif kind == "missing-snapshot":
        del rows[1]["snapshot"]
    else:
        rows[1]["snapshot"] = str(tmp_path / "other-snapshot")
    manifest = jsonl(tmp_path / "invalid.jsonl", rows)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid admission must fail before constructing sessions or starting a pipeline")

    monkeypatch.setattr(admission, "Session", forbidden)
    monkeypatch.setattr(pipeline, "run_pipeline", forbidden)
    output = tmp_path / "not-created"
    assert cli.main(["run", "--manifest", str(manifest), "--precheck-config", str(accepted["config_path"]),
                     "--output", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize("kind", ["source-changed", "new-snapshot", "rule-changed", "report-mode",
                                  "forged-report", "analysis-changed"])
def test_stale_or_forged_proof_fails_before_pipeline(accepted, tmp_path, monkeypatch, kind):
    manifest = accepted["manifest"]
    if kind == "source-changed":
        Path(accepted["reports"][1]["source"]["video_path"]).write_bytes(b"replacement")
    elif kind == "new-snapshot":
        service.finish_batch(accepted["root"], accepted["reports"], accepted["config"], {})
    elif kind == "rule-changed":
        accepted["config"]["rules"]["revision"] = "another-version"
        accepted["config_path"].write_text(json.dumps(accepted["config"]))
    elif kind == "report-mode":
        accepted["config"]["mode"] = "report"
        service.finish_batch(accepted["root"], accepted["reports"], accepted["config"], {})
        snapshot, _, _ = service.load_snapshot(accepted["root"])
        manifest = snapshot / "candidates.handpose.jsonl"
        accepted["config_path"].write_text(json.dumps(accepted["config"]))
    else:
        rows = service.read_jsonl(manifest)
        rows[1]["report_id" if kind == "forged-report" else "analysis_key"] = "f" * 64
        manifest = jsonl(tmp_path / "forged.jsonl", rows)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid proof must fail before constructing sessions or starting a pipeline")

    monkeypatch.setattr(admission, "Session", forbidden)
    monkeypatch.setattr(pipeline, "run_pipeline", forbidden)
    output = tmp_path / "not-created"
    assert cli.main(["run", "--manifest", str(manifest), "--precheck-config", str(accepted["config_path"]),
                     "--output", str(output)]) == 1
    assert not output.exists()


def test_gate_checks_all_sources_and_saves_receipt_before_pipeline(accepted, tmp_path, monkeypatch):
    output = tmp_path / "geometry"

    def fake_pipeline(sessions, config, root):
        receipts = list((Path(root) / "precheck-admissions").glob("*.json"))
        assert receipts
        receipt = max((json.loads(path.read_text()) for path in receipts), key=lambda row: row["verified_at"])
        assert receipt["verified"] == len(sessions) == 2
        assert all(row["source_sha256"] == file_digest(session.video_path)
                   for row, session in zip(receipt["records"], sessions))
        return {"succeeded": len(sessions), "failed": 0, "cached_tasks": 0}

    monkeypatch.setattr(pipeline, "run_pipeline", fake_pipeline)
    command = ["run", "--manifest", str(accepted["manifest"]), "--precheck-config", str(accepted["config_path"]),
               "--output", str(output)]
    assert cli.main(command) == 0
    assert cli.main(command) == 0
    assert len(list((output / "precheck-admissions").glob("*.json"))) == 2


def test_plain_sessions_still_work_without_explicit_gate(tmp_path, monkeypatch):
    source = tmp_path / "plain.mp4"
    source.write_bytes(b"ordinary source")
    manifest = jsonl(tmp_path / "sessions.jsonl", [{"session_id": "ordinary", "video_path": str(source)}])
    output = tmp_path / "geometry"

    def fake_pipeline(sessions, config, root):
        assert [session.session_id for session in sessions] == ["ordinary"]
        assert not (Path(root) / "precheck-admissions").exists()
        return {"succeeded": 1, "failed": 0, "cached_tasks": 0}

    monkeypatch.setattr(pipeline, "run_pipeline", fake_pipeline)
    assert cli.main(["run", "--manifest", str(manifest), "--output", str(output)]) == 0


def test_latest_changed_during_last_source_hash_fails_before_sessions_or_pipeline(accepted, tmp_path, monkeypatch):
    original_digest = service.file_digest
    last_source = accepted["reports"][-1]["source"]["video_path"]
    published = []

    def hash_then_republish(path):
        value = original_digest(path)
        if str(path) == last_source and not published:
            # Simulate an update that bypasses the cooperative output lock. The final
            # snapshot check must still revoke the entire previously accepted batch.
            published.append(service.finish_batch(accepted["root"], accepted["reports"], accepted["config"], {}))
        return value

    def forbidden(*args, **kwargs):
        pytest.fail("A revoked snapshot must fail before constructing sessions or starting a pipeline")

    monkeypatch.setattr(service, "file_digest", hash_then_republish)
    monkeypatch.setattr(admission, "Session", forbidden)
    monkeypatch.setattr(pipeline, "run_pipeline", forbidden)
    output = tmp_path / "not-created"
    assert cli.main(["run", "--manifest", str(accepted["manifest"]),
                     "--precheck-config", str(accepted["config_path"]), "--output", str(output)]) == 1
    assert published
    assert service.load_snapshot(accepted["root"])[0] != accepted["manifest"].parent
    assert not output.exists()


def test_review_cannot_publish_during_batch_verification_or_receipt_write(accepted, tmp_path, monkeypatch):
    original_digest, original_write = service.file_digest, admission.write_json
    last_source = accepted["reports"][-1]["source"]["video_path"]
    checked = []
    review = {"report_id": accepted["reports"][0]["report_id"],
              "source_sha256": accepted["reports"][0]["source"]["sha256"],
              "route": "handpose", "rules_revision": accepted["config"]["rules"]["revision"],
              "decision": "exclude", "reviewer": "test-reviewer", "evidence": "Synthetic review test"}

    def try_review(stage):
        with pytest.raises(RuntimeError, match="其他进程使用"):
            service.import_review_records(accepted["root"], [review])
        checked.append(stage)

    def hash_with_review(path):
        value = original_digest(path)
        if str(path) == last_source:
            try_review("hash")
        return value

    def write_with_review(path, payload):
        try_review("receipt")
        return original_write(path, payload)

    monkeypatch.setattr(service, "file_digest", hash_with_review)
    monkeypatch.setattr(admission, "write_json", write_with_review)
    sessions, _ = admission.read_admitted_sessions(accepted["manifest"], accepted["config_path"],
                                                  output=tmp_path / "geometry")
    assert len(sessions) == 2
    assert checked == ["hash", "receipt"]
    assert service.load_snapshot(accepted["root"])[0] == accepted["manifest"].parent
    assert not (accepted["root"] / "reviews.json").exists()


def test_missing_snapshot_does_not_create_a_precheck_root(accepted, tmp_path):
    rows = service.read_jsonl(accepted["manifest"])
    missing_root = tmp_path / "missing-precheck"
    for row in rows:
        row["snapshot"] = str(missing_root / "runs" / "does-not-exist")
    manifest = jsonl(tmp_path / "missing-snapshot.jsonl", rows)
    with pytest.raises(ValueError, match="批次目录不存在"):
        admission.read_admitted_sessions(manifest, accepted["config_path"])
    assert not missing_root.exists()


def test_precheck_lock_symlink_cannot_create_an_external_file(accepted, tmp_path):
    outside = tmp_path / "not-created.lock"
    (accepted["root"] / ".precheck.lock").symlink_to(outside)
    with pytest.raises(OSError):
        admission.read_admitted_sessions(accepted["manifest"], accepted["config_path"])
    assert not outside.exists()
