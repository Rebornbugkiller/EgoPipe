import json
import threading
import time

from ego_pipeline.async_executor import StreamingExecutor, _SlotRunner
from ego_pipeline.cluster import ClusterController, NodeSpec
from ego_pipeline.cluster_source import ClusterSessionSource
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.streaming import make_task, run_streaming


def config():
    value = load_config()
    value.update(scheduler="streaming", task_key_version=2, max_retries=0)
    value["streaming"].update(active_sessions=1, cpu_slots=2)
    value["stages"]["hand_temporal"]["enabled"] = True
    return value


def test_two_hands_share_slot_and_camera_cannot_overlap(tmp_path, monkeypatch):
    release = threading.Event()
    entered = []
    def run(self, data, submitted, budget):
        entered.append(data["session_id"])
        release.wait(2)
        return {"task_key": Task.from_dict(data).key, "status": "succeeded"}
    monkeypatch.setattr(_SlotRunner, "run", run)
    cfg = config()
    cfg["streaming"]["geometry_slots"] = 1
    cfg["resident_policy"]["cooperative_feed"] = True
    executor = StreamingExecutor(str(tmp_path), cfg)
    try:
        for sid in ("a", "b"):
            executor.submit(Task(sid, "hands", {}, {}, resources=Resources(gpus=1)))
        time.sleep(.05)
        assert set(entered) == {"a", "b"}
        assert executor.capacity(Task("c", "hands", {}, {}, resources=Resources(gpus=1))) == 0
        assert executor.capacity(Task("d", "camera", {}, {}, resources=Resources(gpus=1))) == 0
        release.set()
        assert executor.wait_one(2)["status"] == "succeeded"
        assert executor.wait_one(2)["status"] == "succeeded"
    finally:
        release.set()
        executor.close()


def test_v2_key_ignores_execution_paths_and_detects_quality():
    cfg = config()
    cfg["stages"]["hands"] = {"backend": "resident_command", "argv": ["/a/python"],
        "env": {"TMPDIR": "/a/tmp"}, "model_revision": "frozen123", "batch_size": 32,
        "resources": {"cpus": 4, "gpus": 1}}
    current = {"session": {"session_id": "x", "video_path": "/a/video"},
               "fingerprints": {"video_path": "a" * 64}, "upstream": {"index": "i", "calibration": "c"},
               "index_path": "/a/index", "calibration_path": "/a/calibration"}
    first = make_task("x", "hands", current, cfg, "v", {"frame_start": 0, "frame_end": 32})
    current["session"]["video_path"] = "/b/video"
    current["index_path"] = "/b/index"
    cfg["stages"]["hands"]["argv"] = ["/b/python"]
    cfg["stages"]["hands"]["env"] = {"TMPDIR": "/b/tmp"}
    second = make_task("x", "hands", current, cfg, "v", {"frame_start": 0, "frame_end": 32})
    assert first.key == second.key
    cfg["stages"]["hands"]["batch_size"] = 16
    assert make_task("x", "hands", current, cfg, "v", {"frame_start": 0, "frame_end": 32}).key != first.key


def test_dynamic_source_drives_real_export_and_shared_success_recovery(tmp_path):
    item = read_sessions(generate_demo(tmp_path / "demo", seconds=1))[0]
    cfg = config()
    cfg["task_store_root"] = str(tmp_path / "shared")
    controller = ClusterController(tmp_path / "control.sqlite", tmp_path / "mirror", [tmp_path / "shared"])
    try:
        controller.enqueue(item.session_id, item.to_dict())
        source = ClusterSessionSource(controller, NodeSpec("node-a", active_limit=1), heartbeat_seconds=.1)
        result = run_streaming([], cfg, tmp_path / "driver-a", lambda _: None, session_source=source)
        assert result["succeeded"] == 1
        assert controller.status()["counts"]["succeeded"] == 1
        second = run_streaming([item], cfg, tmp_path / "driver-b", lambda _: None)
        assert second["succeeded"] == 1
        assert second["cached_tasks"] == second["task_count"]
    finally:
        controller.close()


def test_caption_unready_does_not_consume_attempt_or_slot(tmp_path, monkeypatch):
    item = read_sessions(generate_demo(tmp_path / "demo", seconds=1))[0]
    state = tmp_path / "gate.json"
    deadline = time.time() + 30
    state.write_text(json.dumps({"round_id": "r", "caption_gate_deadline": deadline,
                                "caption_recovery_status": "starting", "status": "running"}))
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(state))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "r")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    cfg = config()
    cfg["streaming"]["deadline_after_s"] = .2
    result = run_streaming([item], cfg, tmp_path / "out", lambda _: None)
    assert result["incomplete"] == 1 and result["failed"] == 0
    assert not list((tmp_path / "out" / "tasks" / "caption").glob("*"))
