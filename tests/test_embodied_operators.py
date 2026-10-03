"""真实算子、持久账本与新版接口联调；仅替换视频像素和 HTTP 模型响应。"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline import caption, embodied_caption
from ego_pipeline.config import load_config
from ego_pipeline.contracts import file_digest, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import TaskStore, artifact, write_json
from ego_pipeline.streaming import make_task
from ego_pipeline.video_segments import plan_video_segments, segment_index


@pytest.fixture
def operator_inputs(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes("显式合成的测试视频占位".encode("utf-8"))
    times = (np.arange(44) / 2 + 3).tolist()
    index = {"video_path": str(source), "start_s": 3.0, "end_s": 25.0, "duration_s": 22.0,
             "timestamps_s": times, "frame_count": len(times), "width": 8, "height": 8}
    index_path = tmp_path / "index.json"
    write_json(index_path, index)
    config = load_config()
    config.update(task_key_version=2, max_retries=0, retry_backoff_s=0)
    config["stages"]["caption"].update(backend="vllm", mode="embodied_v2", model="Qwen3-VL-8B-Instruct",
        model_revision="fixed-fixture-revision", max_tokens=4096, review_enabled=True)
    current = {"session": {"session_id": "fixture", "video_path": str(source)},
               "fingerprints": {"video_path": file_digest(source)}, "index": index,
               "index_path": str(index_path), "upstream": {"index": file_digest(index_path)}}

    def frames(path, start, end, *, timestamps_s, selected_indices, **kwargs):
        for i in selected_indices:
            yield i, timestamps_s[i], np.zeros((8, 8, 3), dtype=np.uint8)

    monkeypatch.setattr(embodied_caption, "iter_frames", frames)
    monkeypatch.setattr(embodied_caption, "_jpeg_data_url", lambda *args: "data:image/jpeg;base64,AA==")
    monkeypatch.setattr(embodied_caption, "_wait_service_ready", lambda timeout: timeout)
    return config, current


def install_model(monkeypatch, *, invalid_action=False, invalid_first_action=False, transient_action=False,
                  conflicting_windows=False):
    calls = []
    failed_once = False
    action_count = 0

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(self.body, ensure_ascii=False).encode()

    def opened(client, request, timeout):
        nonlocal failed_once, action_count
        payload = json.loads(request.data)
        prompt = payload["messages"][0]["content"][0]["text"]
        calls.append(payload)
        if "语义任务切分模块" in prompt:
            duration = float(re.search(r"连续覆盖0到([0-9.]+)秒", prompt)[1])
            value = {"task_description_zh": "整理杯子", "task_description_en": "Arrange the cup",
                     "tasks": [{"start_s": 0, "end_s": duration, "task_zh": "整理杯子",
                                "task_en": "Arrange the cup"}]}
        else:
            action_count += 1
            if transient_action and not failed_once:
                failed_once = True
                raise OSError("显式模拟第一次 HTTP 连接断开")
            duration = float(re.search(r"相对时间0至([0-9.]+)秒", prompt)[1])
            segment = {"start_s": 0, "end_s": duration, "hand": "right", "action": "拿起",
                       "object": "杯子", "skill": "Pick", "caption_zh": "右手拿起杯子",
                       "caption_en": "Pick up the cup with the right hand.", "confidence": 0.9}
            if conflicting_windows and action_count == 2:
                segment.update(action="放下", skill="Place", caption_zh="右手放下杯子",
                               caption_en="Place the cup with the right hand.")
            if invalid_action or (invalid_first_action and action_count == 1):
                segment.pop("caption_en")
            value = {"segments": [segment], "boundary_ambiguous": False}
        return Response({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})

    monkeypatch.setattr(caption.VLLMCaptioner, "_open_request", opened)
    return calls


def execute(runner, config, current, stage, extra=None):
    task = make_task(current["session"]["session_id"], stage, current, config, "fixed-test-code", extra)
    result = runner.run(task.to_dict())
    return task, result


def plan(runner, config, current):
    task, result = execute(runner, config, current, "caption_plan")
    assert result["status"] == "succeeded", result.get("error")
    current["caption_plan_path"] = artifact(result, "caption_plan")
    current["upstream"]["caption_plan"] = task.key
    return json.loads(Path(current["caption_plan_path"]).read_text()), result


def action_extra(window):
    return {"window": window, "frame_start": window["frame_start"], "frame_end": window["frame_end"]}


def test_real_operator_chain_preserves_tasks_and_counts_only_own_requests(operator_inputs, tmp_path, monkeypatch):
    config, current = operator_inputs
    calls = install_model(monkeypatch)
    runner = OperatorRunner(str(tmp_path / "store"), config)
    document, planned = plan(runner, config, current)
    assert document["source_fingerprint"] == current["fingerprints"]["video_path"]
    assert planned["metrics"]["added_requests"] == 1
    assert planned["metrics"]["token_usage"]["total_tokens"] == 120
    assert len(document["windows"]) == 2
    current["caption_paths"] = []
    for window in document["windows"]:
        task, result = execute(runner, config, current, "caption", action_extra(window))
        assert result["status"] == "succeeded", result.get("error")
        assert result["metrics"]["added_requests"] == 1
        assert result["metrics"]["token_usage"]["total_tokens"] == 120
        current["caption_paths"].append(artifact(result, "captions"))
        current["upstream"]["caption_" + window["window_id"]] = task.key
        assert runner.run(task.to_dict())["cached"]
    export_task, result = execute(runner, config, current, "caption_export")
    assert result["status"] == "succeeded", result.get("error")
    assert result["metrics"]["added_requests"] == 0
    assert result["metrics"]["token_usage"] is None
    exported = json.loads(Path(artifact(result, "captions")).read_text())
    tasks = json.loads(Path(artifact(result, "tasks")).read_text())
    assert tasks["schema_version"] == "embodied.tasks.v1"
    assert exported["tasks"] == tasks["tasks"] == document["tasks"]
    assert [(row["start_s"], row["end_s"]) for row in exported["segments"]] == [(3, 22), (22, 25)]
    assert all(row["caption"] == row["caption_zh"] and row["source_action_ids"]
               for row in exported["segments"])
    assert len(calls) == 3  # 两个动作请求不重复计入汇总阶段。
    assert runner.run(export_task.to_dict())["cached"]
    assert len(calls) == 3
    runner.close()


def test_invalid_bilingual_output_keeps_failed_cost_and_never_commits(operator_inputs, tmp_path, monkeypatch):
    config, current = operator_inputs
    calls = install_model(monkeypatch, invalid_action=True)
    runner = OperatorRunner(str(tmp_path / "store"), config)
    document, _ = plan(runner, config, current)
    task, result = execute(runner, config, current, "caption", action_extra(document["windows"][0]))
    assert result["status"] == "failed" and "caption_en" in result["error"]
    assert runner.store.lookup(task.key) is None
    costs = list(runner.store.directory(task.key).glob("attempts/*/output/inference-costs.json"))
    assert len(costs) == 1
    cost = json.loads(costs[0].read_text())
    assert cost["added_requests"] == 2
    assert all(row["status"] == "failed" for row in cost["calls"])
    assert [row["response_repair_attempt"] for row in cost["calls"]] == [0, 1]
    assert sum(row["usage"]["total_tokens"] for row in cost["calls"]) == 240
    assert len(calls) == 3
    assert not list(runner.store.directory(task.key).glob("attempts/*/output/captions.json"))
    runner.close()


def test_retry_keeps_both_http_attempts_and_success_metrics_are_not_cumulative(operator_inputs, tmp_path, monkeypatch):
    config, current = operator_inputs
    config["max_retries"] = 1
    calls = install_model(monkeypatch, transient_action=True)
    runner = OperatorRunner(str(tmp_path / "store"), config)
    document, _ = plan(runner, config, current)
    task, result = execute(runner, config, current, "caption", action_extra(document["windows"][0]))
    assert result["status"] == "succeeded", result.get("error")
    assert result["metrics"]["added_requests"] == 1
    costs = [json.loads(p.read_text()) for p in runner.store.directory(task.key).glob(
        "attempts/*/output/inference-costs.json")]
    assert len(costs) == 2 and sum(cost["added_requests"] for cost in costs) == 2
    assert len(calls) == 3
    assert sorted(record["status"] for record in TaskStore(tmp_path / "store").records()
                  if record["task"]["stage"] == "caption") == ["failed", "succeeded"]
    runner.close()


def test_request_passes_known_source_fingerprint_without_rehashing(operator_inputs, tmp_path):
    config, current = operator_inputs
    runner = OperatorRunner(str(tmp_path / "store"), config)
    task = make_task("fixture", "caption_plan", current, config, "fixture-code")
    request = runner._request(task, tmp_path / "output")
    assert request["source_fingerprint"] == current["fingerprints"]["video_path"]
    runner.close()


def test_clip_caption_export_uses_full_source_pts_and_shared_seam_checkpoints(operator_inputs, tmp_path):
    config, current = operator_inputs
    current.update(caption_plan_path=str(tmp_path / "plan.json"), caption_paths=[])
    current["upstream"]["caption_plan"] = "1" * 64
    runner = OperatorRunner(str(tmp_path / "store"), config)
    whole_task = make_task("fixture", "caption_export", current, config, "fixture-code")
    whole = runner._request(whole_task, tmp_path / "whole-output")
    clip = {**plan_video_segments(current["index"], target_s=11)[1],
            "source_id": "fixture", "coordinate_scope": "independent_clip"}
    child = deepcopy(current)
    child["session"].update(session_id="fixture-clip-1", clip=clip)
    child.update(source_index_path=current["index_path"], source_index_key=current["upstream"]["index"])
    child["index"] = segment_index(current["index"], clip)
    child["index_path"] = str(tmp_path / "clip-index.json")
    write_json(child["index_path"], child["index"])
    child["upstream"]["index"] = file_digest(child["index_path"])
    task = make_task("fixture-clip-1", "caption_export", child, config, "fixture-code")
    request = runner._request(task, tmp_path / "clip-output")
    assert request["video_index"] == current["index"]
    assert request["full_timestamps_s"] == current["index"]["timestamps_s"]
    assert request["frame_start"] == 0 and request["frame_end"] == 44
    assert request["caption_clip"] == clip
    assert request["seam_checkpoint_dir"] == whole["seam_checkpoint_dir"]
    assert request["checkpoint_dir"] != whole["checkpoint_dir"]
    runner.close()


def test_source_and_clip_export_reuse_real_seam_inference_and_action_ids(operator_inputs, tmp_path, monkeypatch):
    config, current = operator_inputs
    calls = install_model(monkeypatch, conflicting_windows=True)
    runner = OperatorRunner(str(tmp_path / "store"), config)
    document, _ = plan(runner, config, current)
    current["caption_paths"] = []
    for window in document["windows"]:
        task, result = execute(runner, config, current, "caption", action_extra(window))
        assert result["status"] == "succeeded", result.get("error")
        current["caption_paths"].append(artifact(result, "captions"))
        current["upstream"]["caption_" + window["window_id"]] = task.key
    _, whole_result = execute(runner, config, current, "caption_export")
    assert whole_result["status"] == "succeeded", whole_result.get("error")
    assert whole_result["metrics"]["added_requests"] == 1
    whole = json.loads(Path(artifact(whole_result, "captions")).read_text())
    clip = {**plan_video_segments(current["index"], target_s=11)[1],
            "source_id": "fixture", "coordinate_scope": "independent_clip"}
    child = deepcopy(current)
    child["session"].update(session_id="fixture-clip-1", clip=clip)
    child.update(source_index_path=current["index_path"], source_index_key=current["upstream"]["index"])
    child["index"] = segment_index(current["index"], clip)
    child["index_path"] = str(tmp_path / "clip-index.json")
    write_json(child["index_path"], child["index"])
    child["upstream"]["index"] = file_digest(child["index_path"])
    _, clipped_result = execute(runner, config, child, "caption_export")
    assert clipped_result["status"] == "succeeded", clipped_result.get("error")
    assert clipped_result["metrics"]["added_requests"] == 0
    clipped = json.loads(Path(artifact(clipped_result, "captions")).read_text())
    assert clipped["seam_reviews"][0]["cached"] is True
    assert len(calls) == 4  # 规划、两个细窗口、一次两边共享的接缝复核。
    assert clipped["segments"][0]["start_s"] == clip["start_s"]
    assert clipped["segments"][-1]["end_s"] == clip["end_s"]
    source_seam = next(row for row in whole["segments"] if row.get("seam_reviewed"))
    clip_seam = next(row for row in clipped["segments"] if row.get("seam_reviewed"))
    assert source_seam["source_action_ids"] == clip_seam["source_action_ids"]
    assert source_seam["caption_en"] == clip_seam["caption_en"]
    runner.close()


def test_import_and_geometry_export_keep_bilingual_document_and_tasks_schema(tmp_path):
    manifest = generate_demo(tmp_path / "demo", seconds=1)
    imported_path = manifest.parent / "captions.json"
    value = {"schema_version": "embodied.caption.v2", "time_reference": "source_pts_seconds",
             "task_description_zh": "拿杯子", "task_description_en": "Pick up the cup",
             "tasks": [{"task_id": "task_0", "start_s": 0, "end_s": 1,
                        "task_zh": "拿杯子", "task_en": "Pick up the cup"}],
             "segments": [{"task_id": "task_0", "start_s": 0, "end_s": 1, "hand": "right",
                           "action": "拿起", "object": "杯子", "caption": "右手拿起杯子",
                           "caption_zh": "右手拿起杯子", "caption_en": "Pick up the cup with the right hand.",
                           "skill": "Pick", "source_action_ids": ["source-action-0"]}]}
    write_json(imported_path, value)
    result = run_pipeline(read_sessions(manifest), load_config(), tmp_path / "run", progress=lambda _: None)
    assert result["succeeded"] == 1
    export = result["sessions"]["synthetic-demo"]
    captions = json.loads(Path(artifact(export, "captions")).read_text())
    tasks = json.loads(Path(artifact(export, "tasks")).read_text())
    assert tasks["schema_version"] == "embodied.tasks.v1"
    assert captions["tasks"] == tasks["tasks"] == value["tasks"]
    row = captions["segments"][0]
    assert {key: row[key] for key in value["segments"][0]} == value["segments"][0]


@pytest.mark.parametrize("change", [{"skill": "UnknownSkill"}, {"caption_en": ""}, {"end_s": 0}])
def test_import_rejects_invalid_v2_fields(operator_inputs, tmp_path, change):
    config, current = operator_inputs
    config["stages"]["caption"].update(backend="imported", mode="legacy")
    value = {"schema_version": "embodied.caption.v2", "time_reference": "source_pts_seconds",
             "tasks": [{"task_id": "task_0", "start_s": 3, "end_s": 25,
                        "task_zh": "拿杯子", "task_en": "Pick up the cup"}],
             "task_description_zh": "拿杯子", "task_description_en": "Pick up the cup",
             "segments": [{"start_s": 3, "end_s": 25, "task_id": "task_0", "hand": "right",
                           "action": "拿起", "object": "杯子", "skill": "Pick", "caption": "拿杯子",
                           "caption_zh": "拿杯子", "caption_en": "Pick up the cup", **change}]}
    source = tmp_path / "import.json"
    write_json(source, value)
    current = deepcopy(current)
    current["session"]["imported_captions_path"] = str(source)
    current["fingerprints"]["imported_captions_path"] = file_digest(source)
    runner = OperatorRunner(str(tmp_path / "store"), config)
    _, result = execute(runner, config, current, "caption")
    assert result["status"] == "failed"
    runner.close()


def benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_embodied_caption.py"
    spec = importlib.util.spec_from_file_location("benchmark_embodied_operator_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("invalid_first_action", [False, True])
@pytest.mark.parametrize("response_repairs", [0, 1])
def test_benchmark_real_operators_record_costs_and_keep_partial_windows(
    operator_inputs, tmp_path, monkeypatch, invalid_first_action, response_repairs,
):
    config, current = operator_inputs
    config["stages"]["caption"]["max_response_repairs"] = response_repairs
    calls = install_model(monkeypatch, invalid_first_action=invalid_first_action)
    benchmark = benchmark_module()
    prepared = tmp_path / "prepared"
    write_json(prepared / "index.json", current["index"])
    write_json(prepared / "input.json", {"video_path": current["session"]["video_path"],
        "source_sha256": current["fingerprints"]["video_path"],
        "index_sha256": file_digest(prepared / "index.json")})
    seen_review = []

    def review(video_path, captions_path, output_dir, *, video_index):
        seen_review.append(json.loads(Path(captions_path).read_text()))
        assert video_index == current["index"]
        return str(Path(output_dir) / "index.html")

    monkeypatch.setattr("ego_pipeline.review.create_caption_review", review)
    output = tmp_path / "benchmark"
    report = benchmark.run_variant({"input_root": str(prepared), "session_id": "fixture",
        "variant": "embodied_v2", "caption_config": config["stages"]["caption"],
        "deadline_epoch": time.time() + 60}, output)
    remains_invalid = invalid_first_action and not response_repairs
    assert report["status"] == ("partial" if remains_invalid else "complete"), report
    requests = 3 + int(invalid_first_action and response_repairs)
    assert len(calls) == report["costs"]["requests"] == requests
    assert report["costs"]["token_usage"]["total_tokens"] == requests * 120
    assert seen_review and seen_review[0]["segments"]
    if remains_invalid:
        assert len(report["failed_windows"]) == 1
        assert report["audit"]["gaps"] == [[3.0, 22.0]]
        assert seen_review[0]["segments"][0]["start_s"] == 22
    records = [json.loads(path.read_text()) for path in (output / "http").glob("request-*.json")]
    images = [part["image_url"] for record in records for message in record["payload"]["messages"]
              for part in message["content"] if part.get("type") == "image_url"]
    assert images and all(set(image) == {"sha256", "encoded_bytes"} for image in images)
    assert json.loads((output / "result.json").read_text())["status"] == report["status"]


@pytest.mark.parametrize("response", [None, [], {"choices": [], "usage": {"total_tokens": None}}])
def test_benchmark_cost_summary_handles_malformed_http_response(tmp_path, response):
    write_json(tmp_path / "http" / "request-000001.json",
               {"response": response, "status": "received", "payload": {"messages": []}})
    costs = benchmark_module().request_costs(tmp_path)
    assert costs["requests"] == 1
