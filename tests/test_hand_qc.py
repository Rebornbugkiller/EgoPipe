"""手部质检的证据边界、媒体对齐、源保护与人工评估。"""

import copy
import http.client
import json
import threading
import urllib.error
import urllib.request
from fractions import Fraction
from http.server import ThreadingHTTPServer

import av
import numpy as np
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.geometry import HandTrack, save_hand_track
from ego_pipeline.hand_qc.evaluation import calibrate_thresholds, evaluate, history, save_review, score_audits
from ego_pipeline.hand_qc.metrics import coordinate_frames, events_from_frames
from ego_pipeline.hand_qc.service import frame_window, open_run, run
from ego_pipeline.hand_qc.settings import validate
from ego_pipeline.hand_qc.vision import flow_compare
from ego_pipeline.hand_temporal import PARENTS
from ego_pipeline.precheck.web import ReviewServer


def track(times):
    n = len(times)
    joints = np.zeros((n, 2, 21, 3))
    joints[:, :, 0] = [[-.12, -.08, .7], [.12, -.08, .7]]
    for j in range(1, 21):
        finger = (j - 1) // 4
        joints[:, :, j] = joints[:, :, PARENTS[j]] + [(.003 * (finger - 2)), .05 if PARENTS[j] == 0 else .025, .001]
    return HandTrack(np.asarray(times), joints, np.tile(np.eye(3), (n, 2, 1, 1)),
                     np.ones((n, 2), bool), np.zeros((n, 2), bool))


def pixels(hand):
    return hand[:, :2] / hand[:, 2:3] * 500 + [160, 120]


def dataset(tmp_path, *, n=12, vfr=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / "source.mp4"
    rng = np.random.default_rng(91)
    texture = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.roll(texture, i * 2, axis=1), format="rgb24")
            frame.pts = 30 + i * 2 - i % 2 if vfr else i
            frame.time_base = Fraction(1, 20)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(video)) as container:
        times = [float(f.pts * f.time_base) for f in container.decode(video=0)]
    hands = track(times)
    save_hand_track(tmp_path / "hands.npz", hands)
    (tmp_path / "calibration.json").write_text(json.dumps({"camera": {
        "width": 320, "height": 240, "fx": 500, "fy": 500, "cx": 160, "cy": 120}}))
    row = {"id": "sample", "video_path": str(video), "hands_path": str(tmp_path / "hands.npz"),
           "calibration_path": str(tmp_path / "calibration.json")}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")

    return manifest, row, hands


def test_linear_fast_motion_on_vfr_is_not_jitter():
    times = np.cumsum(np.tile([.03, .05, .07], 8))
    hands = track(times)
    hands.joints_camera[:, :, :, 0] += times[:, None, None] * 8
    cfg = validate()
    rows = coordinate_frames(hands, cfg)
    assert max(f["hands"][0]["metrics"].get("wrist_residual", {"value": 0})["value"] for f in rows) < 1e-10
    assert not any(e["type"] == "wrist_residual" for e in events_from_frames("s", rows, cfg))


def test_injected_wrist_finger_bone_and_rotation_locate_events():
    from scipy.spatial.transform import Rotation

    hands = track(np.arange(25) / 20)
    hands.joints_camera[5, 0] += [.15, 0, 0]
    hands.joints_camera[12, 1, 8] += [.12, 0, 0]
    hands.wrist_rotations_camera[20, 0] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    cfg = validate()
    events = events_from_frames("s", coordinate_frames(hands, cfg), cfg)
    assert any(e["type"] == "wrist_residual" and e["peak_frame"] == 5 for e in events)
    assert any(e["type"] == "finger_residual" and 8 in e["joint_indices"] for e in events)
    assert any(e["type"] == "bone_change" and e["side"] == "right" for e in events)
    assert any(e["type"] == "rotation_residual_deg" and e["peak_frame"] == 20 for e in events)
    assert all(e["decision"] == "candidate" for e in events)


def test_breaks_gaps_inferred_and_segment_ids_never_bridge_motion():
    hands = track(np.arange(12) / 20)
    hands.joints_camera[6:, 0] += [.5, 0, 0]
    hands.valid[3:5, 1] = False
    hands.inferred[8:, 1] = True
    hands.extras["segment_ids"] = np.r_[np.zeros(6, int), np.ones(6, int)]
    hands.extras["invalid_reason"] = np.zeros((12, 2), np.int8)
    hands.extras["invalid_reason"][3, 1] = 6
    rows = coordinate_frames(hands, validate())
    assert "wrist_residual" not in rows[5]["hands"][0]["metrics"]
    assert "wrist_residual" not in rows[6]["hands"][0]["metrics"]
    assert rows[3]["hands"][1]["flags"] == ["processing_failure"]
    assert rows[4]["hands"][1]["flags"] == ["annotation_gap"]
    assert rows[7]["hands"][1]["segment_id"] != rows[8]["hands"][1]["segment_id"]
    assert "boundary_displacement" not in rows[6]["hands"][0]["metrics"]


def test_nonfinite_units_rotation_validation():
    for change in ("nan", "unit", "mirror"):
        hands = track([0., .05, .1])
        if change == "nan":
            hands.joints_camera[0, 0, 0, 0] = np.nan
        elif change == "unit":
            hands.scale_status = "mm"
        else:
            hands.wrist_rotations_camera[0, 0, 0, 0] = -1
        with pytest.raises(ValueError):
            coordinate_frames(hands, validate())


def projected_row():
    hands = track([0.])
    row = coordinate_frames(hands, validate())[0]
    for h, hand in enumerate(row["hands"]):
        hand["projected"] = pixels(hands.joints_camera[0, h]).tolist()
    return row


def test_optical_flow_detects_frozen_annotation_and_rejects_textureless():
    cv2 = pytest.importorskip("cv2")
    old = projected_row()
    row = copy.deepcopy(old)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    b = np.roll(a, 6, axis=1)
    cfg = validate({"thresholds": {"freeze_motion": .05}})
    flow_compare(old, row, a, b, cfg, cv2)
    assert any(h["metrics"].get("freeze_motion", {"value": 0})["value"] > .05 for h in row["hands"])
    row = copy.deepcopy(old)
    flow_compare(old, row, np.zeros_like(a), np.zeros_like(a), cfg, cv2)
    assert all(h["flow_state"] == "unobservable" for h in row["hands"])


def test_full_pipeline_vfr_preserves_inputs_and_records_all_frames(tmp_path):
    manifest, source, hands = dataset(tmp_path / "in", vfr=True)
    before = {k: file_digest(source[k]) for k in ("video_path", "hands_path", "calibration_path")}
    summary = run(manifest, tmp_path / "out")
    assert summary["statuses"] == {"complete": 1}
    snapshot, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    assert report["coverage"]["image_frame_states"] == {"checked": len(hands.timestamps_s)}
    window = frame_window(snapshot, "sample", report["start_s"], report["end_s"])
    assert [r["timestamp_s"] for r in window["frames"]] == hands.timestamps_s.tolist()
    assert before == {k: file_digest(source[k]) for k in before}
    assert report["calibrated"] is False


def test_limit_and_bad_intrinsics_are_partial(tmp_path):
    manifest, source, _ = dataset(tmp_path / "in")
    result = run(manifest, tmp_path / "limit", {"max_image_frames": 3})
    assert result["statuses"] == {"partial": 1}
    _, reports = open_run(tmp_path / "limit")
    assert reports["sample"]["coverage"]["image_frame_states"] == {"checked": 3, "limit_not_checked": 9}
    assert reports["sample"]["coverage"]["unchecked_intervals"][0]["first_frame"] == 3
    calibration = json.loads(open(source["calibration_path"]).read())
    calibration["camera"]["width"] = 100
    open(source["calibration_path"], "w").write(json.dumps(calibration))
    assert run(manifest, tmp_path / "intrinsics")["statuses"] == {"partial": 1}


def test_wrong_pts_withdraws_image_evidence_and_bad_item_does_not_stop_batch(tmp_path):
    manifest, source, hands = dataset(tmp_path / "in")
    hands.timestamps_s += .01
    save_hand_track(source["hands_path"], hands)
    bad = {**source, "id": "bad", "hands_path": str(tmp_path / "missing.npz")}
    manifest.write_text(json.dumps(bad) + "\n" + json.dumps(source) + "\n")
    result = run(manifest, tmp_path / "out")
    assert result["statuses"] == {"failed": 1, "partial": 1}
    snapshot, reports = open_run(tmp_path / "out")
    frames = frame_window(snapshot, "sample", 0, 2)["frames"]
    assert all(f["image_status"] == "timeline_unavailable" for f in frames)
    assert all(h["projected"] is None for f in frames for h in f["hands"])
    assert reports["bad"]["events"] == []


def test_virtual_clip_source_frames_and_incomplete_timeline(tmp_path):
    manifest, source, hands = dataset(tmp_path / "in")
    sliced = HandTrack(hands.timestamps_s[3:8], hands.joints_camera[3:8], hands.wrist_rotations_camera[3:8],
                       hands.valid[3:8], hands.inferred[3:8])
    save_hand_track(source["hands_path"], sliced)
    source["clip"] = {"coordinate_scope": "independent_clip", "frame_start": 3, "frame_end": 8,
                      "start_s": float(hands.timestamps_s[3]), "end_s": float(hands.timestamps_s[8])}
    manifest.write_text(json.dumps(source) + "\n")
    assert run(manifest, tmp_path / "out")["statuses"] == {"complete": 1}
    snapshot, _ = open_run(tmp_path / "out")
    assert [r["source_frame_index"] for r in frame_window(snapshot, "sample", 0, 1)["frames"]] == list(range(3, 8))


def test_events_do_not_merge_across_breaks_and_keep_single_frame():
    hands = track(np.arange(8) / 20)
    hands.valid[:, 0] = False
    rows = coordinate_frames(hands, validate(), break_frames=[3, 4])
    events = [e for e in events_from_frames("s", rows, validate()) if e["side"] == "left"]
    assert len(events) == 3
    assert events[1]["first_frame"] == events[1]["last_frame"] == 3
    assert events[1]["end_s"] > events[1]["start_s"]


def test_evaluation_no_labels_null_recall_and_one_to_one_matching(tmp_path):
    manifest, _, _ = dataset(tmp_path / "in")
    run(manifest, tmp_path / "out")
    result = evaluate(tmp_path / "out")
    assert result["reviewed_event_precision"] is None
    assert result["splits"]["validation"]["per_type"] == {}
    issue = {"type": "wrist_residual", "side": "left", "start_s": 0., "end_s": 1.}
    reports = {"s": {"events": [issue, issue]}}
    audits = [{"source_id": "s", "start_s": 0., "end_s": 2., "complete": True, "issues": [issue]}]
    score = score_audits(reports, audits)["per_type"]["wrist_residual"]
    assert score == {"tp": 1, "fp": 1, "fn": 0, "precision": .5, "recall": 1.}


def test_reviews_persist_conflicts_excluded_and_split_leakage_rejected(tmp_path):
    manifest, _, _ = dataset(tmp_path / "in")
    result = run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    audit = {"run_id": result["run_id"], "source_id": "sample", "kind": "audit", "reviewer": "A",
             "start_s": report["start_s"], "end_s": report["end_s"], "complete": True, "issues": []}
    save_review(snapshot, reports, audit)
    save_review(snapshot, reports, {**audit, "reviewer": "B", "complete": False})
    assert len(history(snapshot)) == 2
    evaluated = evaluate(tmp_path / "out")
    assert len(evaluated["conflicts"]) == 1
    assert evaluated["splits"]["unassigned"]["audited_duration_s"] == 0
    save_review(snapshot, reports, {**audit, "reviewer": "C", "adjudicated": True})
    assert evaluate(tmp_path / "out")["splits"]["unassigned"]["audited_duration_s"] > 0
    report["source"]["split"] = "calibration"
    other = copy.deepcopy(report)
    other["source_id"] = "other"
    other["source"]["split"] = "validation"
    (snapshot / "reports.json").write_text(json.dumps([report, other]))
    with pytest.raises(ValueError, match="泄漏"):
        evaluate(tmp_path / "out")


def test_web_range_exact_still_and_review_persistence(tmp_path):
    manifest, _, _ = dataset(tmp_path / "in")
    result = run(manifest, tmp_path / "out")
    server = ReviewServer(None, hand_qc_root=tmp_path / "out", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/hand-qc"
    try:
        with urllib.request.urlopen(base + "/api/batch") as response:
            batch = json.load(response)
        request = urllib.request.Request(base + "/api/video?id=sample", headers={"Range": "bytes=0-19"})
        with urllib.request.urlopen(request) as response:
            assert response.status == 206 and len(response.read()) == 20
        with urllib.request.urlopen(base + "/api/still?id=sample&frame=3") as response:
            assert response.read().startswith(b"\xff\xd8")
        _, reports = open_run(tmp_path / "out")
        body = {"run_id": result["run_id"], "source_id": "sample", "kind": "audit", "reviewer": "tester",
                "start_s": reports["sample"]["start_s"], "end_s": reports["sample"]["end_s"],
                "complete": True, "issues": []}
        request = urllib.request.Request(base + "/api/review", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 403
        request.add_header("X-QC-Token", batch["token"])
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["saved"]
        with urllib.request.urlopen(base + "/api/export") as response:
            assert json.loads(response.read())["reviewer"] == "tester"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/video?id=../../etc/passwd")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("config", [{"max_image_frames": 0}, {"thresholds": {"fake": 1}},
                                      {"thresholds": {"flow_residual": float('nan')}},
                                      {"min_hand_size_px": -1}])
def test_invalid_settings(config):
    with pytest.raises(ValueError):
        validate(config)


def test_calibration_never_uses_validation_labels(tmp_path):
    manifest, _, _ = dataset(tmp_path / "in")
    run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    cfg = validate()
    reports["sample"]["source"]["split"] = "validation"
    issue = {"type": "flow_residual", "side": "left", "start_s": 0., "end_s": .1}
    audit = {"source_id": "sample", "start_s": 0., "end_s": .6, "complete": True, "issues": [issue] * 100}
    result, frozen = calibrate_thresholds(snapshot, reports, [audit], cfg)
    assert result["status"] == "insufficient_evidence"
    assert result["sweeps"]["flow_residual"]["positive_events"] == 0
    assert frozen["thresholds"] == cfg["thresholds"]


def test_cached_threshold_reassessment(tmp_path):
    manifest, _, _ = dataset(tmp_path / "in")
    run(manifest, tmp_path / "out")
    cfg = validate({"thresholds": {"flow_residual": .5}})
    config = tmp_path / "thresholds.json"
    config.write_text(json.dumps(cfg))
    result = evaluate(tmp_path / "out", threshold_config=config)
    assert result["reviewed_event_precision"] is None
    cfg["max_gap_s"] = 1.
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="重跑"):
        evaluate(tmp_path / "out", threshold_config=config)


def test_calibration_selects_threshold_from_complete_independent_audits(tmp_path):
    import sqlite3

    from ego_pipeline.hand_qc.service import init_db, json_text

    init_db(tmp_path / "frames.sqlite")
    reports, audits = {}, []
    cfg = validate({"thresholds": {"finger_residual": .25}})
    for sid in ("a", "b"):
        rows = coordinate_frames(track(np.arange(40) / 20), cfg)
        positives, negatives = [3, 8, 13, 18, 23], [5, 10, 15]
        issues = []
        for i in positives + negatives:
            rows[i]["hands"][0]["metrics"]["finger_residual"] = {
                "value": .4 if i in positives else .3, "joint_indices": [8]}
            if i in positives:
                issues.append({"type": "finger_residual", "side": "left", "start_s": rows[i]["timestamp_s"],
                               "end_s": rows[i]["end_s"], "joint_indices": [8]})
        with sqlite3.connect(tmp_path / "frames.sqlite") as db:
            db.executemany("INSERT INTO frames VALUES(?,?,?,?)",
                           [(sid, f["frame_index"], f["timestamp_s"], json_text(f)) for f in rows])
        reports[sid] = {"recording_id": sid, "source": {"split": "calibration"}, "events": []}
        audits.append({"source_id": sid, "start_s": 0., "end_s": 2., "complete": True, "issues": issues})
    result, frozen = calibrate_thresholds(tmp_path, reports, audits, cfg)
    assert result["status"] == "development_only"
    assert frozen["thresholds"]["finger_residual"] == .375
    assert frozen["calibration_evidence"]["calibrated_types"] == ["finger_residual"]


def wait_web_job(workbench, jid):
    import time

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        row = next(j for j in workbench.jobs() if j["id"] == jid)
        if row["status"] != "running":
            return row
        time.sleep(.02)
    pytest.fail("网页任务未在测试期限内结束")


def test_workbench_empty_submit_evaluate_and_restart(tmp_path):
    from ego_pipeline.hand_qc.workbench import Workbench

    manifest, _, _ = dataset(tmp_path / "input")
    store = Workbench(tmp_path / "output")
    assert store.batches() == []
    job = store.submit({"kind": "check", "manifest_path": str(manifest)})
    done = wait_web_job(store, job["id"])
    assert done["status"] == "completed"
    assert done["progress"]["completed"] == 1
    snapshot, reports = store.snapshot(done["run_id"])
    assert reports["sample"]["coverage"]["coordinate_frames"] == 12
    restarted = Workbench(tmp_path / "output")
    assert restarted.jobs()[0]["run_id"] == done["run_id"]
    evaluated = restarted.submit({"kind": "evaluate", "run_id": done["run_id"], "calibrate": True})
    result = wait_web_job(restarted, evaluated["id"])
    assert result["status"] == "completed"
    assert result["result"]["reviewed_event_precision"] is None
    assert result["result"]["calibration"]["status"] == "insufficient_evidence"
    assert json.loads(restarted.artifact(evaluated["id"], "evaluation.json").read_text())["run_id"] == done["run_id"]
    with pytest.raises(ValueError, match="尚未生成"):
        restarted.artifact(evaluated["id"], "evaluation.json.config.json")
    with pytest.raises(ValueError):
        restarted.snapshot("../../outside")
    with pytest.raises(ValueError):
        restarted.artifact("../../outside", "evaluation.json")
    assert snapshot.parent == tmp_path / "output" / "hand-qc-runs"


def test_workbench_serial_execution_and_interrupted_recovery(tmp_path, monkeypatch):
    from ego_pipeline.hand_qc import workbench

    manifest, _, _ = dataset(tmp_path / "input")
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        release.wait(5)
        raise RuntimeError("测试处理失败")

    monkeypatch.setattr(workbench, "run", blocked)
    store = workbench.Workbench(tmp_path / "output")
    other = workbench.Workbench(tmp_path / "output")
    job = store.submit({"kind": "check", "manifest_path": str(manifest)})
    try:
        assert entered.wait(3)
        assert other.jobs()[0]["status"] == "running"
        with pytest.raises(workbench.BusyError):
            other.submit({"kind": "check", "manifest_path": str(manifest)})
    finally:
        release.set()
    result = wait_web_job(store, job["id"])
    assert result["status"] == "failed" and "测试处理失败" in result["error"]
    result["status"] = "running"  # 模拟进程退出时最后一次落盘。
    (store.jobs_dir / (job["id"] + ".json")).write_text(json.dumps(result))
    recovered = other.jobs()[0]
    assert recovered["status"] == "interrupted"


def test_workbench_http_task_and_batch_isolation(tmp_path):
    manifest, _, _ = dataset(tmp_path / "input")
    original = run(manifest, tmp_path / "out")
    server = ReviewServer(None, hand_qc_root=tmp_path / "out", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/hand-qc"

    def get(path):
        with urllib.request.urlopen(base + path) as response:
            return json.load(response)

    def post(path, body, token):
        return urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-QC-Token": token}))

    try:
        with urllib.request.urlopen(base) as response:
            assert "新建质检" in response.read().decode()
        with urllib.request.urlopen(base + "/review") as response:
            assert "完整区间审核" in response.read().decode()
        token = get("/api/workbench")["token"]
        with pytest.raises(urllib.error.HTTPError) as exc:
            post("/api/jobs", {"kind": "check", "manifest_path": str(manifest)}, "bad")
        assert exc.value.code == 403
        with post("/api/jobs", {"kind": "check", "manifest_path": str(manifest)}, token) as response:
            assert response.status == 202
            jid = json.load(response)["id"]
        from ego_pipeline.hand_qc.workbench import Workbench
        result = wait_web_job(Workbench(tmp_path / "out"), jid)
        assert result["status"] == "completed"
        old_id, new_id = original["run_id"], result["run_id"]
        assert get("/api/batch?run=" + old_id)["run_id"] == old_id
        assert get("/api/batch?run=" + new_id)["run_id"] == new_id
        report = get("/api/source?id=sample&run=" + old_id)
        body = {"run_id": old_id, "source_id": "sample", "kind": "audit", "reviewer": "测试",
                "start_s": report["start_s"], "end_s": report["end_s"], "complete": True, "issues": []}
        with post("/api/review?run=" + old_id, body, token) as response:
            assert json.load(response)["saved"]
        assert len(get("/api/reviews?run=" + old_id)) == 1
        assert get("/api/reviews?run=" + new_id) == []
        with pytest.raises(urllib.error.HTTPError):
            post("/api/review?run=" + new_id, body, token)
        with urllib.request.urlopen(base + "/api/still?id=sample&frame=3&run=" + old_id) as response:
            assert response.read().startswith(b"\xff\xd8")
        with post("/api/jobs", {"kind": "evaluate", "run_id": old_id}, token) as response:
            evaluation = json.load(response)
        done = wait_web_job(Workbench(tmp_path / "out"), evaluation["id"])
        assert done["result"]["splits"]["unassigned"]["audited_duration_s"] > 0
        assert get("/api/job-artifact?job=" + evaluation["id"] + "&name=evaluation.json")["run_id"] == old_id
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_workbench_empty_http_and_invalid_input(tmp_path):
    server = ReviewServer(None, hand_qc_root=tmp_path / "out", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/hand-qc"
    try:
        with urllib.request.urlopen(base + "/api/workbench") as response:
            data = json.load(response)
        assert data["batches"] == [] and data["defaults"]["max_image_frames"] is None
        request = urllib.request.Request(base + "/api/jobs", data=b'{"kind":"check","sources":[]}',
            headers={"Content-Type": "application/json", "X-QC-Token": data["token"]})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 400
        request.add_header("Origin", "https://example.com")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture(params=["mounted", "standalone"])
def forwarded_hand_http(tmp_path, request):
    root = tmp_path / "out"
    if request.param == "mounted":
        server = ReviewServer(None, hand_qc_root=root, port=0)
    else:
        from ego_pipeline.hand_qc.web import make_handler

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    try:
        yield server, root
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def hand_http_request(server, path, method="GET", headers=(), body=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        # Preserve duplicate or missing Host/Origin headers to exercise the actual HTTP boundary.
        connection.putrequest(method, "/hand-qc" + path, skip_host=True, skip_accept_encoding=True)
        for name, value in headers:
            connection.putheader(name, value)
        payload = json.dumps(body).encode() if body is not None else None
        if payload is not None:
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(len(payload)))
        connection.endheaders(payload)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


@pytest.mark.parametrize("host", ["127.0.0.1:8766", "localhost:8766"])
def test_hand_qc_forwarded_port_supports_get_head_and_token_protected_post(forwarded_hand_http, tmp_path, host):
    server, root = forwarded_hand_http
    assert server.server_port != 8766
    manifest, _, _ = dataset(tmp_path / "input", n=4)
    result = run(manifest, root)
    headers = [("Host", host), ("Origin", "http://" + host)]
    status, _, content = hand_http_request(server, "/api/workbench", headers=headers)
    assert status == 200
    token = json.loads(content)["token"]
    status, response_headers, content = hand_http_request(server, "/api/workbench", "HEAD", headers)
    assert status == 200 and int(response_headers["Content-Length"]) > 0 and content == b""
    status, _, content = hand_http_request(server, "/api/source?id=sample", headers=headers)
    assert status == 200
    report = json.loads(content)
    body = {"kind": "audit", "run_id": result["run_id"], "source_id": "sample", "reviewer": "test",
            "start_s": report["start_s"], "end_s": report["end_s"], "complete": True, "issues": []}
    for auth in ([], [("X-QC-Token", "wrong")]):
        assert hand_http_request(server, "/api/review", "POST", headers + auth, body)[0] == 403
    assert history(open_run(root)[0]) == []
    status, _, content = hand_http_request(server, "/api/review", "POST",
                                         headers + [("X-QC-Token", token)], body)
    assert status == 200 and json.loads(content)["saved"]
    assert len(history(open_run(root)[0])) == 1


@pytest.mark.parametrize("host", [
    "elsewhere.example:8766", "0.0.0.0:8766", "127.0.0.2:8766", "[::1]:8766",
    "user@localhost:8766", "user:password@127.0.0.1:8766", "localhost:8766/other",
    "localhost:8766?query", "localhost:8766#fragment", "localhost:", "localhost:0",
    "localhost:65536", "localhost:-1", "localhost:abc", "localhost:8766.evil.example",
    "localhost.evil.example:8766", "127.0.0.1.evil.example:8766", "localhost:8766 ",
])
def test_hand_qc_rejects_malformed_or_non_loopback_forwarded_host(forwarded_hand_http, host):
    server, _ = forwarded_hand_http
    status, _, content = hand_http_request(server, "/api/workbench", headers=[("Host", "127.0.0.1:8766")])
    assert status == 200
    headers = [("Host", host), ("X-QC-Token", json.loads(content)["token"])]
    for method in ("GET", "HEAD", "POST"):
        path = "/api/jobs" if method == "POST" else "/api/workbench"
        assert hand_http_request(server, path, method, headers, {} if method == "POST" else None)[0] == 403


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:18866", "http://localhost:8766", "https://127.0.0.1:8766",
    "http://127.0.0.1:8766/", "http://user@127.0.0.1:8766", "null", "",
    "http://127.0.0.1:8766.evil.example", "http://127.0.0.1:8766 http://elsewhere.example",
])
def test_hand_qc_rejects_mismatched_or_malformed_origin_for_every_method(forwarded_hand_http, origin):
    server, _ = forwarded_hand_http
    status, _, content = hand_http_request(server, "/api/workbench", headers=[("Host", "127.0.0.1:8766")])
    assert status == 200
    headers = [("Host", "127.0.0.1:8766"), ("Origin", origin), ("X-QC-Token", json.loads(content)["token"])]
    for method in ("GET", "HEAD", "POST"):
        path = "/api/jobs" if method == "POST" else "/api/workbench"
        assert hand_http_request(server, path, method, headers, {} if method == "POST" else None)[0] == 403


@pytest.mark.parametrize("headers", [
    [], [("Host", "127.0.0.1:8766"), ("Host", "127.0.0.1:8766")],
    [("Host", "127.0.0.1:8766"), ("Host", "elsewhere.example")],
    [("Host", "127.0.0.1:8766"), ("Origin", "http://127.0.0.1:8766"),
     ("Origin", "http://127.0.0.1:8766")],
    [("Host", "127.0.0.1:8766"), ("Origin", "http://127.0.0.1:8766"),
     ("Origin", "http://elsewhere.example")],
])
def test_hand_qc_rejects_missing_host_and_duplicate_host_or_origin(forwarded_hand_http, headers):
    server, _ = forwarded_hand_http
    status, _, content = hand_http_request(server, "/api/workbench", headers=[("Host", "127.0.0.1:8766")])
    assert status == 200
    headers = headers + [("X-QC-Token", json.loads(content)["token"])]
    for method in ("GET", "HEAD", "POST"):
        path = "/api/jobs" if method == "POST" else "/api/workbench"
        assert hand_http_request(server, path, method, headers, {} if method == "POST" else None)[0] == 403


def test_motion_corroboration_scoped():
    cfg = validate()
    rows = coordinate_frames(track(np.arange(7) / 20), cfg)
    for i in (2, 3):
        hand = rows[i]["hands"][0]
        hand["metrics"]["finger_residual"] = {"value": 1., "joint_indices": [8]}
        hand["metrics"]["flow_residual"] = {"value": 1., "joint_indices": [8]}
        hand["flow_reliable_joints"] = [8, 9, 10, 11]
    rows[2]["hands"][0]["flow_state"] = "unobservable"
    rows[3]["hands"][0]["flow_state"] = "checked"
    events = events_from_frames("s", rows, cfg)
    motion = next(e for e in events if e["type"] == "finger_residual")
    assert all(e["decision"] == "candidate" for e in events)
    assert motion["review_priority"] == "high" and motion["corroborating_frames"] == 1
    assert motion["corroboration_examples"][0]["frame_index"] == 3
    rows[3]["hands"][0]["flow_reliable_joints"] = [4, 5, 6, 7]
    assert all(e["review_priority"] != "high" for e in events_from_frames("s", rows, cfg))
    rows[3]["hands"][0]["flow_reliable_joints"] = [8, 9, 10, 11]
    rows[3]["hands"][0]["metrics"].pop("flow_residual")
    rows[3]["hands"][1]["metrics"]["flow_residual"] = {"value": 1., "joint_indices": [8]}
    rows[3]["hands"][1]["flow_state"] = "checked"
    assert all(e["review_priority"] != "high" for e in events_from_frames("s", rows, cfg))


def test_exact_frame_vfr_boundaries_preserve_report(tmp_path):
    from ego_pipeline.hand_qc.service import exact_frame

    manifest, _, _ = dataset(tmp_path / "input", vfr=True)
    result = run(manifest, tmp_path / "out")
    snapshot, reports = open_run(tmp_path / "out")
    frames = frame_window(snapshot, "sample", reports["sample"]["start_s"], reports["sample"]["end_s"])["frames"]
    for row in frames:
        assert exact_frame(snapshot, "sample", index=row["frame_index"]) == row
        assert exact_frame(snapshot, "sample", timestamp=row["timestamp_s"])["frame_index"] == row["frame_index"]
        assert exact_frame(snapshot, "sample", timestamp=(row["timestamp_s"]+row["end_s"])/2)["frame_index"] == row["frame_index"]
    for t in (frames[0]["timestamp_s"]-1, frames[-1]["end_s"], float('nan')):
        with pytest.raises(ValueError):
            exact_frame(snapshot, "sample", timestamp=t)
    with pytest.raises(ValueError):
        exact_frame(snapshot, "other", index=0)
    before = file_digest(snapshot / "reports.json")
    reopened, updated = open_run(tmp_path / "out")
    assert reopened.name == result["run_id"]
    assert updated == reports
    assert file_digest(snapshot / "reports.json") == before


def test_flow_tracks_projection_motion_without_position_reference():
    cv2 = pytest.importorskip("cv2")
    old = projected_row()
    row = copy.deepcopy(old)
    for hand in row["hands"]:
        hand["projected"] = (np.asarray(hand["projected"]) + [6, 0]).tolist()
    a = np.random.default_rng(3).integers(0, 255, (240, 320), dtype=np.uint8)
    flow_compare(old, row, a, np.roll(a, 6, axis=1), validate(), cv2)
    for hand in row["hands"]:
        assert hand["flow_state"] == "checked"
        assert hand["metrics"]["flow_residual"]["value"] < .02
        assert "freeze_motion" not in hand["metrics"]


@pytest.mark.parametrize("state", ["missing", "break", "outside", "small", "nonprojectable"])
def test_flow_does_not_cross_unusable_projection(state):
    cv2 = pytest.importorskip("cv2")
    old = projected_row()
    row = copy.deepcopy(old)
    for hand in row["hands"]:
        if state == "missing":
            hand["valid"] = False
        elif state == "break":
            hand["segment_id"] += 1
        elif state == "outside":
            hand["projected"] = (np.asarray(hand["projected"]) + 1000).tolist()
        elif state == "small":
            hand["projected"] = (np.asarray(hand["projected"]) * .01).tolist()
        else:
            hand["projected"] = None
    image = np.random.default_rng(3).integers(0, 255, (240, 320), dtype=np.uint8)
    flow_compare(old, row, image, image, validate(), cv2)
    assert all(h["flow_state"] == "unobservable" and h["metrics"] == prior["metrics"]
               for h, prior in zip(row["hands"], old["hands"], strict=True))


def test_flow_partial_projection_preserves_joint_indices_and_rejects_bad_round_trip():
    old = projected_row()
    for hand in old["hands"]:
        hand["projected"][8] = [-100, -100]

    class Flow:
        OPTFLOW_LK_GET_MIN_EIGENVALS = 8
        def __init__(self, bad=False):
            self.bad = bad
        def calcOpticalFlowPyrLK(self, a, b, points, unused, **kwargs):
            delta = [6, 0] if kwargs or self.bad else [-6, 0]
            return points + np.asarray(delta, np.float32), np.ones((len(points), 1), np.uint8), np.ones((len(points), 1))

    image = np.zeros((240, 320), np.uint8)
    row = copy.deepcopy(old)
    flow_compare(old, row, image, image, validate(), Flow())
    for hand in row["hands"]:
        assert hand["flow_state"] == "checked"
        assert 8 not in hand["flow_reliable_joints"]
        assert len(hand["flow_residuals_normalized"]) == 21
        assert hand["flow_residuals_normalized"][8] is None
        assert hand["flow_residuals_normalized"][9] > 0
    row = copy.deepcopy(old)
    flow_compare(old, row, image, image, validate(), Flow(bad=True))
    assert all(h["flow_state"] == "unobservable" for h in row["hands"])


def test_unavailable_flow_dependency_keeps_coordinates_and_alignment(tmp_path, monkeypatch):
    import sys
    manifest, _, _ = dataset(tmp_path / "in")
    monkeypatch.setitem(sys.modules, "cv2", None)
    run(manifest, tmp_path / "out")
    _, reports = open_run(tmp_path / "out")
    report = reports["sample"]
    assert report["status"] == "partial"
    assert report["vision"]["timeline_status"] == "aligned"
    assert report["coverage"]["coordinate_frames"] == 12
    assert report["coverage"]["image_frame_states"] == {"flow_unavailable": 12}


def test_incompatible_snapshot_is_preserved_and_not_served(tmp_path):
    from ego_pipeline.hand_qc.workbench import Workbench
    manifest, _, _ = dataset(tmp_path / "in")
    result = run(manifest, tmp_path / "out")
    snapshot, _ = open_run(tmp_path / "out")
    path = snapshot / "provenance.json"
    data = json.loads(path.read_text())
    data["schema_version"] = "obsolete"
    path.write_text(json.dumps(data))
    before = {p.name: file_digest(p) for p in snapshot.iterdir() if p.is_file()}
    store = Workbench(tmp_path / "out")
    with pytest.raises(ValueError, match="旧版质检格式"):
        store.snapshot(result["run_id"])
    assert store.batches() == []
    assert store.defaults() == validate()
    assert before == {p.name: file_digest(p) for p in snapshot.iterdir() if p.is_file()}
