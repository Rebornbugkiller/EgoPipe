"""用真实索引/几何导出和假 VLM 检查新版 DAG、恢复和失败隔离。"""
import json
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.embodied_caption import CAPTION_SCHEMA, merge_embodied_documents
from ego_pipeline.media import caption_windows
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import artifact, write_json
from ego_pipeline.streaming import CAPTION_STAGES, run_streaming


def settings(scheduler="streaming", long=False):
    value = load_config()
    value.update(scheduler=scheduler, task_key_version=2, max_retries=0, retry_backoff_s=0)
    value["stages"]["caption"].update(mode="embodied_v2", backend="vllm", model="cpu-fixture",
                                       model_revision="immutable-fixture-v1")
    value["long_video"].update(enabled=long, target_s=1., hand_chunk_s=.4)
    value["streaming"].update(active_sessions=2, deadline_after_s=15)
    return value


def install_model(monkeypatch, *, fail_stage=None, fail_window=None, observe=None):
    original, seen = OperatorRunner._execute, []

    def execute(self, task, output):
        seen.append(task)
        if observe:
            observe(task)
        failures = {fail_stage} if isinstance(fail_stage, str) else set(fail_stage or [])
        if task.stage in failures or (task.stage == "caption" and
                                        task.inputs["window"]["window_id"] == fail_window):
            raise ValueError("受控模型/几何失败")
        if task.stage not in CAPTION_STAGES:
            return original(self, task, output)
        index = self._index(task)
        if task.stage == "caption_plan":
            windows = caption_windows(index, 1., 0., 2.)
            semantic = {"task_id": "task-001", "start_s": index["start_s"], "end_s": index["end_s"],
                        "task_zh": "观察桌面", "task_en": "Observe the table"}
            for window in windows:
                window.update(task_id=semantic["task_id"], task_zh=semantic["task_zh"],
                              task_en=semantic["task_en"], task_start_s=index["start_s"],
                              task_end_s=index["end_s"], owned_start_s=window["start_s"],
                              owned_end_s=window["end_s"])
            path = output / "caption_plan.json"
            write_json(path, {"tasks": [semantic], "windows": windows, "plan_digest": "fixture-plan",
                              "task_description_zh": "观察桌面", "task_description_en": "Observe the table"})
            return {"caption_plan": str(path)}, {}
        plan = json.loads(Path(task.inputs["caption_plan_path"]).read_text())
        if task.stage == "caption":
            window = task.inputs["window"]
            row = {"start_s": window["start_s"], "end_s": window["end_s"], "task_id": window["task_id"],
                   "hand": "none", "action": "观察", "object": "桌面", "skill": "None",
                   "caption": "观察桌面", "caption_zh": "观察桌面", "caption_en": "Observe the table",
                   "source_action_ids": [window["window_id"]]}
            value = {"schema_version": CAPTION_SCHEMA, "time_reference": "source_pts_seconds",
                     "window": window, "segments": [row], **{k: plan[k] for k in
                     ("tasks", "plan_digest", "task_description_zh", "task_description_en")}}
            path = output / "captions.json"
            write_json(path, value)
            return {"captions": str(path)}, {}
        value = merge_embodied_documents([json.loads(Path(p).read_text()) for p in task.inputs["caption_paths"]],
                                        plan=plan)
        write_json(output / "captions.json", value)
        write_json(output / "tasks.json", {"tasks": plan["tasks"]})
        return {"captions": str(output / "captions.json"), "tasks": str(output / "tasks.json")}, {}

    monkeypatch.setattr(OperatorRunner, "_execute", execute)
    return seen


@pytest.mark.parametrize("scheduler,long", [("barrier", False), ("streaming", False), ("streaming", True)])
def test_all_entrypoints_preserve_plan_context_and_independent_caption_export(tmp_path, monkeypatch, scheduler, long):
    seen = install_model(monkeypatch)
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=3))
    result = run_pipeline(sessions, settings(scheduler, long), tmp_path / "run", lambda _: None)
    assert result["failed"] == 0 and result["succeeded"] == (3 if long else 1)
    counts = Counter(t.stage for t in seen)
    assert counts["caption_plan"] == 1
    assert counts["caption_export"] == (4 if long else 1)
    assert counts["caption"] == 3
    plan = next(t for t in seen if t.stage == "caption_plan")
    for task in (t for t in seen if t.stage in {"caption", "caption_export"}):
        assert task.upstream["caption_plan"] == plan.key
        assert "camera" not in task.upstream and "calibration" not in task.upstream
        assert task.inputs["caption_plan_path"]
        if task.inputs.get("caption_clip"):
            clip = task.inputs["caption_clip"]
            assert task.logical_identity.frame_range == (clip["frame_start"], clip["frame_end"])
            assert task.inputs["source_index_path"]
    for value in result["sessions"].values():
        captions = json.loads(Path(artifact(value, "captions")).read_text())
        assert captions["tasks"][0]["task_id"] == "task-001"
        assert captions["segments"][0]["caption_en"] == "Observe the table"
        assert Path(artifact(value, "tasks")).is_file()
    assert result["caption_outputs"][sessions[0].session_id]["status"] == "succeeded"


def test_barrier_streaming_share_v2_keys_and_geometry_survives_caption_config_change(tmp_path, monkeypatch):
    seen = install_model(monkeypatch)
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    config = settings("barrier")
    first = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    seen.clear()
    config["scheduler"] = "streaming"
    second = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert first["succeeded"] == second["succeeded"] == 1
    assert second["cached_tasks"] == second["task_count"] and not seen
    config["stages"]["caption"]["max_tokens"] = 8192
    third = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert third["succeeded"] == 1
    assert set(t.stage for t in seen) == CAPTION_STAGES | {"export"}


@pytest.mark.parametrize("long", [False, True])
def test_plan_failure_keeps_geometry_and_resume_reuses_it(tmp_path, monkeypatch, long):
    seen = install_model(monkeypatch, fail_stage="caption_plan")
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    config = settings(long=long)
    first = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert first["failed"] == (2 if long else 1)
    assert {"camera", "hands"} <= set(t.stage for t in seen)
    assert not any(t.stage == "caption" for t in seen)
    seen.clear()
    second = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert second["termination_reason"] == "completed"
    assert [t.stage for t in seen] == ["caption_plan"]


@pytest.mark.parametrize("scheduler,long", [("barrier", False), ("streaming", False), ("streaming", True)])
def test_geometry_failure_does_not_swallow_caption_output(tmp_path, monkeypatch, scheduler, long):
    install_model(monkeypatch, fail_stage="camera")
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    result = run_pipeline(sessions, settings(scheduler, long), tmp_path / "run", lambda _: None)
    assert result["failed"] == (2 if long else 1)
    assert result["caption_outputs"][sessions[0].session_id]["status"] == "succeeded"


def test_long_source_window_failure_only_blocks_intersecting_clip(tmp_path, monkeypatch):
    seen = install_model(monkeypatch, fail_window="window_000001")
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=3))
    result = run_pipeline(sessions, settings(long=True), tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 2 and result["failed"] == 1
    failed = next(value for value in result["sessions"].values() if value["status"] == "failed")
    assert (failed["clip"]["start_s"], failed["clip"]["end_s"]) == (1., 2.)
    assert Counter(t.stage for t in seen)["caption"] == 3
    assert not any(t.stage == "caption_export" and "caption_clip" not in t.inputs for t in seen)
    assert result["sources"][sessions[0].session_id]["caption_failures"]


def test_long_clip_exports_before_remaining_source_windows(tmp_path, monkeypatch):
    exported, waited = threading.Event(), threading.Event()

    def observe(task):
        if task.stage == "caption" and task.inputs["window"]["window_id"] == "window_000007":
            waited.set()
            assert exported.wait(5), "片段错误等待整源字幕汇总"
        if task.stage == "export":
            exported.set()

    install_model(monkeypatch, observe=observe)
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=8))
    config = settings(long=True)
    config["streaming"]["caption_slots"] = 1
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 8 and waited.is_set() and exported.is_set()


@pytest.mark.parametrize("stage", sorted(CAPTION_STAGES))
def test_new_model_stages_share_caption_slot_and_reject_gpu_reservation(stage):
    task = Task("s", stage, {}, {})
    assert StreamingExecutor.kind(task) == "caption"
    with pytest.raises(ValueError, match="不能预留 GPU"):
        StreamingExecutor.kind(Task("s", stage, {}, {}, resources=Resources(gpus=1)))


def test_cross_machine_rejected_before_taking_sessions(tmp_path):
    class NoCallsAllowed:
        def __getattr__(self, name):
            raise AssertionError(f"租约来源不应被访问: {name}")

    with pytest.raises(ValueError, match="跨机租约"):
        run_streaming([], settings(), tmp_path, lambda _: None, session_source=NoCallsAllowed())


@pytest.mark.parametrize("long", [False, True])
def test_every_model_stage_waits_for_caption_gate_without_blocking_geometry(tmp_path, monkeypatch, long):
    from ego_pipeline import long_video, streaming

    gate = threading.Event()
    blocked, stages, timers = threading.Event(), set(), []

    def ready():
        if not gate.is_set():
            blocked.set()
        return gate.is_set()

    monkeypatch.setattr(streaming, "make_caption_ready_gate", lambda: ready)
    monkeypatch.setattr(long_video, "make_caption_ready_gate", lambda: ready)

    def observe(task):
        if task.stage == "camera":
            assert blocked.wait(2)
            gate.set()
        if task.stage in CAPTION_STAGES:
            assert gate.is_set(), f"{task.stage} 越过未就绪的服务门"
            stages.add(task.stage)
            gate.clear()
            timer = threading.Timer(.08, gate.set)
            timers.append(timer)
            timer.start()

    install_model(monkeypatch, observe=observe)
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=1))
    config = settings(long=long)
    config["streaming"]["caption_slots"] = 1
    try:
        result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    finally:
        for timer in timers:
            timer.join()
    assert result["succeeded"] == 1 and stages == CAPTION_STAGES


def test_simultaneous_plan_and_calibration_failures_do_not_leave_clips_waiting(tmp_path, monkeypatch):
    install_model(monkeypatch, fail_stage={"caption_plan", "calibration"})
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    result = run_pipeline(sessions, settings(long=True), tmp_path / "run", lambda _: None)
    assert result["failed"] == 2 and result["termination_reason"] == "completed"


@pytest.mark.parametrize("scheduler", ["streaming", "barrier"])
def test_embodied_mode_rejects_stereo_before_any_work(tmp_path, scheduler):
    source = read_sessions(generate_demo(tmp_path / "input", seconds=1))[0]
    source = replace(source, right_video_path=source.video_path)
    with pytest.raises(ValueError, match="仅支持单目"):
        run_pipeline([source], settings(scheduler), tmp_path / "run", lambda _: None)
    assert not (tmp_path / "run").exists()


def test_repeat_clip_projection_keeps_full_source_interval_and_action_identity():
    from ego_pipeline.long_video import project_captions

    source = {"segments": [{"start_s": 0., "end_s": 8., "hand": "none", "action": "观察",
                            "object": "桌面", "caption": "观察桌面", "source_action_ids": ["stable-id"]}]}
    clip = {"source_id": "source", "start_s": 2., "end_s": 3.}
    first = project_captions(source, clip)
    second = project_captions(first, clip)
    assert first == second
    assert second["segments"][0]["source_interval_s"] == [0., 8.]
    assert second["segments"][0]["source_action_ids"] == ["stable-id"]
    assert second["segments"][0]["clipped_by_clip"] is True


@pytest.mark.parametrize("scheduler,long", [("barrier", False), ("streaming", False), ("streaming", True)])
def test_same_source_sessions_share_v2_work_without_duplicate_submission_or_misattribution(
    tmp_path, monkeypatch, scheduler, long,
):
    import time

    def observe(task):
        if task.stage == "index" and not task.inputs["session"].get("clip"):
            time.sleep(.15)  # 给另一会话足够时间就绪，必须在调度处挡住相同在途键。

    seen = install_model(monkeypatch, observe=observe)
    source = read_sessions(generate_demo(tmp_path / "input", seconds=1))[0]
    sessions = [replace(source, session_id=name) for name in ("source-a", "source-b")]
    config = settings(scheduler, long)
    config["long_video"]["source_slots"] = 2
    first = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert first.get("termination_reason", "completed") == "completed"
    assert first["succeeded"] == 2 and first["failed"] == 0 and first["cached_tasks"] > 0
    assert all(count == 1 for count in Counter(t.key for t in seen).values())
    for session_id, result in first["sessions"].items():
        assert result["session_id"] == session_id
    for session_id, result in first["caption_outputs"].items():
        assert result["session_id"] == session_id
    seen.clear()
    repeated = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert repeated["succeeded"] == 2 and repeated["cached_tasks"] == repeated["task_count"]
    assert not seen
    for session_id, result in repeated["sessions"].items():
        assert result["session_id"] == session_id
    for session_id, result in repeated["caption_outputs"].items():
        assert result["session_id"] == session_id


@pytest.mark.parametrize("scheduler,long", [("barrier", False), ("streaming", False), ("streaming", True)])
@pytest.mark.parametrize("terminal", ["exhausted", "expired"])
def test_terminal_caption_gate_without_driver_deadline_fails_only_caption_branch(
    tmp_path, monkeypatch, scheduler, long, terminal,
):
    import time

    from ego_pipeline import long_video, streaming

    seen = install_model(monkeypatch)
    source = read_sessions(generate_demo(tmp_path / "input", seconds=1))
    deadline = time.time() + (-1 if terminal == "expired" else 60)
    gate = tmp_path / "gate.json"
    write_json(gate, {"round_id": "round", "caption_gate_deadline": deadline, "status": "running",
                      "caption_recovery_status": "exhausted" if terminal == "exhausted" else "starting"})
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(gate))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    original = streaming.make_caption_ready_gate
    checks = [0]

    def bounded_gate():
        ready = original()

        def checked():
            checks[0] += 1
            assert checks[0] <= 100, "明确终止的 gate 不得无限等待"
            return ready()
        return checked

    monkeypatch.setattr(streaming, "make_caption_ready_gate", bounded_gate)
    monkeypatch.setattr(long_video, "make_caption_ready_gate", bounded_gate)
    config = settings(scheduler, long)
    config["streaming"].update(deadline_after_s=None, deadline_epoch=None)
    result = run_pipeline(source, config, tmp_path / "run", lambda _: None)
    assert result.get("termination_reason", "completed") == "completed"
    assert result["failed"] == 1 and result["succeeded"] == 0
    assert {"index", "calibration", "camera", "hands"} <= {task.stage for task in seen}
    assert not any(task.stage in CAPTION_STAGES for task in seen)
    failure = next(iter(result["sessions"].values()))
    assert failure["stage"] in CAPTION_STAGES and failure["error_type"] == "CaptionServiceUnavailable"


@pytest.mark.parametrize("state", ["starting", "recovery_starting", "old_round", "old_deadline", "missing"])
def test_gate_failure_does_not_turn_startup_or_unrelated_state_into_terminal_failure(tmp_path, monkeypatch, state):
    import time

    from ego_pipeline.streaming import caption_gate_failure

    gate, deadline = tmp_path / "gate.json", time.time() + 60
    value = {"round_id": "round", "caption_gate_deadline": deadline, "status": "starting",
             "caption_recovery_status": "starting", "caption_generations": [{"status": "failed"}]}
    if state == "recovery_starting":
        value["status"] = "running"
    if state == "old_round":
        value.update(round_id="old", caption_recovery_status="exhausted")
    if state == "old_deadline":
        value.update(caption_gate_deadline=deadline - 1, caption_recovery_status="exhausted")
    if state != "missing":
        write_json(gate, value)
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(gate))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    assert caption_gate_failure() is None


def test_gate_exhausted_between_windows_keeps_completed_window_and_geometry_for_resume(tmp_path, monkeypatch):
    import time

    gate, deadline = tmp_path / "gate.json", time.time() + 60
    ready = {"round_id": "round", "caption_gate_deadline": deadline, "status": "running",
             "caption_recovery_status": "ready", "caption_generations": [{"status": "ready"}]}
    write_json(gate, ready)
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(gate))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))
    stopped = [False]

    def observe(task):
        if task.stage == "caption" and not stopped[0]:
            stopped[0] = True
            write_json(gate, {**ready, "caption_recovery_status": "exhausted"})
            time.sleep(.3)  # 等待服务门的 250ms 状态读取缓存过期。

    seen = install_model(monkeypatch, observe=observe)
    source = read_sessions(generate_demo(tmp_path / "input", seconds=3))
    config = settings()
    config["streaming"].update(deadline_after_s=None, deadline_epoch=None, caption_slots=1)
    first = run_pipeline(source, config, tmp_path / "run", lambda _: None)
    assert first["termination_reason"] == "completed" and first["failed"] == 1
    assert Counter(task.stage for task in seen)["caption"] == 1
    assert {"camera", "hands"} <= {task.stage for task in seen}
    seen.clear()
    write_json(gate, ready)
    second = run_pipeline(source, config, tmp_path / "run", lambda _: None)
    assert second["succeeded"] == 1 and Counter(task.stage for task in seen)["caption"] == 2
    assert {task.stage for task in seen} == {"caption", "caption_export", "export"}


def test_gate_stops_source_export_after_clip_success_reports_partial_source(tmp_path, monkeypatch):
    import time

    gate, deadline = tmp_path / "gate.json", time.time() + 60
    state = {"round_id": "round", "caption_gate_deadline": deadline, "status": "running",
             "caption_recovery_status": "ready", "caption_generations": [{"status": "ready"}]}
    write_json(gate, state)
    monkeypatch.setenv("EGO_CAPTION_GATE_STATE", str(gate))
    monkeypatch.setenv("EGO_CAPTION_GATE_ROUND_ID", "round")
    monkeypatch.setenv("EGO_CAPTION_GATE_DEADLINE", str(deadline))

    def observe(task):
        if task.stage == "caption_export" and task.inputs.get("caption_clip"):
            write_json(gate, {**state, "caption_recovery_status": "exhausted"})
            time.sleep(.3)

    install_model(monkeypatch, observe=observe)
    source = read_sessions(generate_demo(tmp_path / "input", seconds=1))
    config = settings(long=True)
    config["streaming"].update(deadline_after_s=None, deadline_epoch=None, caption_slots=1)
    result = run_pipeline(source, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 1 and result["termination_reason"] == "completed"
    source_result = result["sources"][source[0].session_id]
    assert source_result["status"] == "partial_success"
    assert source_result["caption_result"]["error_type"] == "CaptionServiceUnavailable"
