"""运行中完整标注预览不会变成已完成质检，也不写正在使用的数据库。"""

import json
import sqlite3
import urllib.error
import urllib.request

import pytest
from test_hand_qc import dataset
from test_hand_qc_geometry_web import http_api

from ego_pipeline.contracts import file_digest
from ego_pipeline.hand_qc.service import run


def active_batch(tmp_path):
    rows = []
    for name in ("checked", "pending"):
        _, source, _ = dataset(tmp_path / name, n=6, vfr=True)
        source["id"] = name
        source["recording_id"] = name
        rows.append(source)
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    root = tmp_path / "out"
    result = run(manifest, root)
    snapshot = root / "hand-qc-runs" / result["run_id"]
    reports = json.loads((snapshot / "reports.json").read_text())
    (snapshot / "reports.json").write_text(json.dumps(reports[:1]))
    with sqlite3.connect(snapshot / "frames.sqlite") as db:
        db.execute("DELETE FROM frames WHERE source_id=?", ("pending",))
    (snapshot / "summary.json").unlink()
    (root / "hand-qc-latest.json").unlink()
    (root / "active-input.json").write_text(
        json.dumps(
            {
                "run_id": result["run_id"],
                "manifest_path": str(manifest),
                "manifest_sha256": file_digest(manifest),
            }
        )
    )
    return root, snapshot, reports


def test_all_committed_annotations_visible_without_creating_qc_success(tmp_path):
    root, snapshot, reports = active_batch(tmp_path)
    before = {path.name: file_digest(path) for path in snapshot.iterdir() if path.is_file()}
    with http_api(root) as (base, get):
        batch = get("/api/batch")
        assert batch["summary"] is None and batch["read_only"] is True
        assert batch["progress"]["processed_clips"] == 1
        assert batch["progress"]["total_clips"] == 2
        assert {row["id"] for row in batch["sources"]} == {"checked", "pending"}
        report = get("/api/source", id="pending")
        assert report["status"] == "not_checked"
        assert report["preview_only"] is True and report["qc_state"] == "pending"
        assert "events" not in report and report["is_ground_truth"] is False
        assert report["vision"]["timeline_status"] != "aligned"
        frame = get("/api/frame", id="pending", frame=2)
        assert frame["image_status"] == "not_checked"
        assert all(hand["flow_state"] == "not_checked" for hand in frame["hands"])
        assert frame["geometry"]["joints_camera"] is not None
        assert frame["hands"][0]["projected"] is not None
        assert frame["timestamp_s"] == pytest.approx(reports[1]["start_s"] + 0.2)
        window = get("/api/frames", id="pending", start=report["start_s"], end=report["end_s"])
        assert len(window["frames"]) == 6
        with urllib.request.urlopen(base + "/api/still?id=pending&frame=2") as response:
            assert response.read().startswith(b"\xff\xd8")
        with pytest.raises(urllib.error.HTTPError) as retired:
            get("/api/statistics", id="pending")
        assert retired.value.code == 410
        with urllib.request.urlopen(
            urllib.request.Request(base + "/api/video?id=pending", headers={"Range": "bytes=0-31"})
        ) as response:
            assert response.status == 206 and len(response.read()) == 32
        # 质检已完成的片段沿用数据库，不偷偷改成预览。
        assert get("/api/source", id="checked")["status"] == reports[0]["status"]
        assert get("/api/frame", id="checked", frame=2)["image_status"] == "checked"
        body = {"source_id": "pending", "run_id": batch["run_id"], "kind": "audit"}
        request = urllib.request.Request(
            base + "/api/review",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-QC-Token": batch["token"]},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request)
        assert exc.value.code == 400
    assert before == {path.name: file_digest(path) for path in snapshot.iterdir() if path.is_file()}
    assert not (root / "hand-qc-latest.json").exists()


def test_registered_manifest_drift_does_not_expose_unchecked_sources(tmp_path):
    root, snapshot, _ = active_batch(tmp_path)
    registration = json.loads((root / "active-input.json").read_text())
    with open(registration["manifest_path"], "a") as stream:
        stream.write("\n")
    with http_api(root) as (_, get):
        # 摘要不匹配的新清单不能扩充可见范围，也不能当成当前完整批次。
        with pytest.raises(urllib.error.HTTPError):
            get("/api/batch")
        with pytest.raises(urllib.error.HTTPError):
            get("/api/source", id="pending")
    assert not (snapshot / "summary.json").exists()
