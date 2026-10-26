"""Running hand QC exposes only committed reports and never opens write actions."""

import copy
import json
import sqlite3
import threading
import urllib.error
import urllib.request

import pytest
from test_hand_qc import dataset

from ego_pipeline.contracts import file_digest
from ego_pipeline.hand_qc.service import run
from ego_pipeline.hand_qc.workbench import Workbench
from ego_pipeline.precheck.web import ReviewServer
from ego_pipeline.store import write_json


@pytest.fixture
def active(tmp_path):
    manifest, source, _ = dataset(tmp_path / "input", n=6)
    manifest.write_text(
        "".join(json.dumps({**source, "id": sid, "video_id": "original"}) + "\n" for sid in ("alpha", "beta"))
    )
    root = tmp_path / "qc"
    summary = run(manifest, root)
    snapshot = root / "hand-qc-runs" / summary["run_id"]
    reports = json.loads((snapshot / "reports.json").read_text())
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        beta_frames = db.execute("SELECT * FROM frames WHERE source_id='beta'").fetchall()
        db.execute("DELETE FROM frames WHERE source_id='beta'")
    write_json(snapshot / "reports.json", reports[:1])
    (snapshot / "summary.json").unlink()
    (root / "hand-qc-latest.json").unlink()
    write_json(
        root / "active-input.json",
        {
            "run_id": summary["run_id"],
            "manifest_path": str(manifest),
            "manifest_sha256": file_digest(manifest),
        },
    )
    return root, snapshot, manifest, summary, reports, beta_frames


def test_active_without_latest_is_read_only_and_never_creates_summary(active):
    root, snapshot, _, _, _, _ = active
    store = Workbench(root)
    found, reports = store.snapshot()
    assert found == snapshot and set(reports) == {"alpha"}
    assert not store.cache
    info = store.run_state(snapshot, reports)
    assert info["summary"] is None and info["read_only"] is True
    assert info["progress"] == {
        "available_clips": 1,
        "processed_clips": 1,
        "total_clips": 2,
        "source_videos": 1,
    }
    assert store.batches() == []
    assert store.active_runs()[0]["review_url"].endswith("run=" + snapshot.name)
    assert not (snapshot / "summary.json").exists()
    assert not (root / "hand-qc-latest.json").exists()


def test_active_reports_refresh_only_after_frame_commit_then_become_immutable(active):
    root, snapshot, _, summary, reports, beta_frames = active
    store = Workbench(root)
    assert set(store.snapshot()[1]) == {"alpha"}
    write_json(snapshot / "reports.json", reports)
    with pytest.raises(ValueError, match="尚未完成提交"):
        store.snapshot(snapshot.name)
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        db.executemany("INSERT INTO frames VALUES(?,?,?,?,?,?,?)", beta_frames)
    assert set(store.snapshot(snapshot.name)[1]) == {"alpha", "beta"}
    assert not store.cache
    write_json(snapshot / "summary.json", summary)
    write_json(root / "hand-qc-latest.json", {"run_id": snapshot.name})
    _, published = store.snapshot()
    assert set(published) == {"alpha", "beta"}
    assert snapshot.name in store.cache
    state = store.run_state(snapshot, published)
    assert state["lifecycle"] == "completed" and state["read_only"] is False
    assert state["summary"] == summary and store.active_runs() == []


def test_active_failed_report_can_keep_old_coverage_without_claiming_frames(active):
    root, snapshot, _, _, reports, _ = active
    failed = copy.deepcopy(reports[0])
    failed.update(status="failed", errors=["source_changed_during_check"], events=[])
    assert failed["coverage"]["coordinate_frames"] == 6
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        db.execute("DELETE FROM frames WHERE source_id='alpha'")
    write_json(snapshot / "reports.json", [failed])
    store = Workbench(root)
    _, found = store.snapshot()
    assert found["alpha"]["status"] == "failed"
    assert store.run_state(snapshot, found)["progress"]["available_clips"] == 0


def test_active_rejects_traversal_bad_identity_and_manifest_drift(active):
    root, snapshot, manifest, _, _, _ = active
    store = Workbench(root)
    for run_id in ("../outside", "x/y", "..", 123):
        with pytest.raises(ValueError, match="批次标识"):
            store.snapshot(run_id)
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="指纹不一致"):
        store.run_state(*store.snapshot(snapshot.name))
    assert store.active_runs() == []
    provenance = json.loads((snapshot / "provenance.json").read_text())
    provenance["run_id"] = "other-run"
    write_json(snapshot / "provenance.json", provenance)
    with pytest.raises(ValueError, match="身份或格式"):
        store.snapshot(snapshot.name)


def test_active_http_reads_frames_but_blocks_review_and_evaluation_without_db_writes(active):
    root, snapshot, _, _, _, _ = active
    server = ReviewServer(None, hand_qc_root=root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/hand-qc"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as response:
            return json.load(response)

    def post(path, body, token):
        request = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-QC-Token": token},
        )
        return urllib.request.urlopen(request, timeout=5)

    try:
        workbench = get("/api/workbench")
        assert workbench["batches"] == [] and len(workbench["active_runs"]) == 1
        batch = get("/api/batch")
        assert batch["run_id"] == snapshot.name and batch["summary"] is None and batch["read_only"]
        listed = {row["id"]: row for row in batch["sources"]}
        assert listed["alpha"]["status"] == "complete"
        if "beta" in listed:  # Optional annotation preview exposes the not-yet-QC clip separately.
            assert listed["beta"]["status"] == "not_checked"
        assert len(get("/api/frames?id=alpha&start=0&end=1")["frames"]) == 6
        assert get("/api/source?id=alpha")["status"] == "complete"
        before = file_digest(snapshot / "frames.sqlite")
        for path, body in (
            ("/api/review", {"run_id": snapshot.name, "source_id": "alpha", "kind": "audit"}),
            ("/api/jobs", {"kind": "evaluate", "run_id": snapshot.name}),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                post(path, body, workbench["token"])
            assert exc.value.code == 400
        assert file_digest(snapshot / "frames.sqlite") == before
        assert not list((root / "web-jobs").glob("*.json"))
        with sqlite3.connect(snapshot / "frames.sqlite") as db:
            assert not db.execute("SELECT name FROM sqlite_master WHERE name='reviews'").fetchall()
        for page in ("/", "/review"):
            with urllib.request.urlopen(base + page, timeout=5) as response:
                assert "量化" in response.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
