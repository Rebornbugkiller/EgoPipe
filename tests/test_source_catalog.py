"""源目录接入需保证版本可追溯、失败回滚，以及下游清单能被实际消费。"""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from ego_pipeline.cli import main
from ego_pipeline.contracts import read_sessions
from ego_pipeline.source_catalog import catalog_summary, export_catalog, import_catalog


def record(tmp_path, number, *, level1="居家", level2="叠衣物", duration=120):
    video = tmp_path / f"{number}.MP4"
    video.write_bytes(b"synthetic catalog fixture")
    key = f"collection/{number}.MP4"
    return {
        "schema_version": "kaiwang.source-catalog.v1",
        "video_id": hashlib.sha256(key.encode()).hexdigest(),
        "key": key,
        "source_uri": f"tos://test-bucket/{key}",
        "source_host": "test-node",
        "source_local_path": str(video),
        "level1": level1, "level2": level2,
        "size_bytes": video.stat().st_size,
        "etag": "test-etag", "crc64": "18446744073709551615",
        "sample_fingerprint_sha256": "a" * 64,
        "media_metadata": {"duration_sec": duration, "codec": "hevc"},
        "classification": {"revision": 515, "provenance": {"reason": "测试原分类"}},
        "dedup": {"group_size": 2, "eligible": True},
    }


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_at(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_import_is_idempotent_and_raw_export_preserves_source_evidence(tmp_path):
    rows = [record(tmp_path, 2), record(tmp_path, 1)]
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    sha = write_manifest(manifest, rows)
    first = import_catalog(manifest, database, expected_sha256=sha)
    second = import_catalog(manifest, database, expected_sha256=sha)
    assert first["import_id"] == second["import_id"] == sha
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM catalog_imports").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM catalog_videos").fetchone()[0] == 2
    output = tmp_path / "raw.jsonl"
    result = export_catalog(database, output, format="raw")
    assert rows_at(output) == sorted(rows, key=lambda row: row["key"])
    assert result["rows"] == 2
    assert result["local_verified"] is False
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == sha
    assert rows_at(output)[0]["crc64"] == "18446744073709551615"


def test_batches_keep_old_categories_and_allow_explicit_snapshot_export(tmp_path):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    row = record(tmp_path, 1)
    old_sha = write_manifest(manifest, [row])
    import_catalog(manifest, database)
    row["level2"] = "衣物洗护"
    new_sha = write_manifest(manifest, [row])
    import_catalog(manifest, database)
    assert catalog_summary(database)["import_id"] == new_sha
    output = tmp_path / "old.jsonl"
    export_catalog(database, output, format="raw", import_id=old_sha)
    assert rows_at(output)[0]["level2"] == "叠衣物"


@pytest.mark.parametrize("failure", ["duplicate", "bad_uri", "bad_duration", "wrong_hash", "invalid_json"])
def test_failed_import_cannot_partially_change_active_batch(tmp_path, failure):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    good = record(tmp_path, 1)
    old_sha = write_manifest(manifest, [good])
    import_catalog(manifest, database)
    row = record(tmp_path, 2)
    if failure == "bad_uri":
        row["source_uri"] = "tos://test-bucket/another.MP4"
    elif failure == "bad_duration":
        row["media_metadata"]["duration_sec"] = float("nan")
    write_manifest(manifest, [good, row, row] if failure == "duplicate" else [good, row])
    if failure == "invalid_json":
        with manifest.open("a") as stream:
            stream.write("{broken\n")
    with pytest.raises((ValueError, RuntimeError)):
        import_catalog(manifest, database, expected_sha256="0" * 64 if failure == "wrong_hash" else None)
    assert catalog_summary(database)["import_id"] == old_sha
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM catalog_imports").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM catalog_videos").fetchone()[0] == 1


def test_filters_are_intersection_and_run_manifest_is_accepted_by_existing_reader(tmp_path):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    rows = [record(tmp_path, 1, duration=60), record(tmp_path, 2, duration=1800),
            record(tmp_path, 3, duration=1801), record(tmp_path, 4, level1="仓储")]
    sha = write_manifest(manifest, rows)
    import_catalog(manifest, database)
    output = tmp_path / "sessions.jsonl"
    result = export_catalog(database, output, level1="居家", level2="叠衣物",
                            min_duration_sec=60, max_duration_sec=1800, limit=2, verify_local=True)
    sessions = read_sessions(output)
    assert [session.session_id for session in sessions] == [row["video_id"] for row in rows[:2]]
    assert all(session.tags == ["居家", "叠衣物"] for session in sessions)
    assert result["local_verified"] is True
    sidecar = json.loads(Path(str(output) + ".catalog.json").read_text())
    assert sidecar["import_id"] == sha
    assert "source_sha256" not in rows_at(output)[0]


def test_precheck_manifest_preserves_original_uri_and_classification(tmp_path):
    from ego_pipeline.precheck.service import collect_sources

    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    original = record(tmp_path, 1)
    write_manifest(manifest, [original])
    import_catalog(manifest, database)
    output = tmp_path / "precheck.jsonl"
    export_catalog(database, output, format="precheck", verify_local=True)
    source = collect_sources(manifest=output)[0]
    assert source["source_id"] == original["video_id"]
    evidence = json.dumps(source["provenance"], ensure_ascii=False)
    assert original["source_uri"] in evidence
    assert "测试原分类" in evidence
    assert "source_sha256" not in rows_at(output)[0]


@pytest.mark.parametrize("problem", ["missing", "changed_size", "output_exists", "sidecar_exists"])
def test_unsafe_exports_do_not_leave_a_new_run_manifest(tmp_path, problem):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    row = record(tmp_path, 1)
    write_manifest(manifest, [row])
    import_catalog(manifest, database)
    output = tmp_path / "sessions.jsonl"
    sidecar = Path(str(output) + ".catalog.json")
    if problem == "missing":
        Path(row["source_local_path"]).unlink()
    elif problem == "changed_size":
        Path(row["source_local_path"]).write_bytes(b"changed")
    elif problem == "output_exists":
        output.write_text("existing output")
    else:
        sidecar.write_text("existing sidecar")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        export_catalog(database, output, verify_local=True)
    if problem == "output_exists":
        assert output.read_text() == "existing output"
    else:
        assert not output.exists()
    if problem == "sidecar_exists":
        assert sidecar.read_text() == "existing sidecar"


def test_reading_missing_database_does_not_create_it(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises((ValueError, RuntimeError, OSError)):
        catalog_summary(path)
    assert not path.exists()


def test_sidecar_write_failure_removes_new_manifest(tmp_path, monkeypatch):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    write_manifest(manifest, [record(tmp_path, 1)])
    import_catalog(manifest, database)
    output = tmp_path / "sessions.jsonl"
    sidecar = Path(str(output) + ".catalog.json")
    original_open = Path.open

    def fail_sidecar(path, *args, **kwargs):
        if path == sidecar and args == ("xb",):
            raise OSError("simulated disk write failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_sidecar)
    with pytest.raises(OSError, match="simulated"):
        export_catalog(database, output)
    assert not output.exists()
    assert not sidecar.exists()


def test_database_on_efs_is_rejected_before_creation(tmp_path, monkeypatch):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    write_manifest(manifest, [record(tmp_path, 1)])
    monkeypatch.setattr("ego_pipeline.cluster.filesystem_type", lambda path: "nfs4")
    with pytest.raises(ValueError, match="本地磁盘"):
        import_catalog(manifest, database)
    assert not database.exists()


def test_cli_import_summary_and_export(tmp_path, capsys):
    manifest, database = tmp_path / "selected.jsonl", tmp_path / "catalog.sqlite"
    sha = write_manifest(manifest, [record(tmp_path, 1)])
    assert main(["catalog", "import", "--manifest", str(manifest), "--db", str(database),
                 "--expected-sha256", sha]) == 0
    assert json.loads(capsys.readouterr().out)["import_id"] == sha
    assert main(["catalog", "summary", "--db", str(database)]) == 0
    assert json.loads(capsys.readouterr().out)["import_id"] == sha
    output = tmp_path / "run.jsonl"
    assert main(["catalog", "export", "--db", str(database), "--output", str(output),
                 "--verify-local"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 1
    assert len(read_sessions(output)) == 1
