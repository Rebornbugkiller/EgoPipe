from __future__ import annotations

import io
import json
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline import embodied_caption as module
from ego_pipeline.caption import _http_error_details, merge_captions
from ego_pipeline.embodied_caption import (
    CAPTION_SCHEMA,
    CaptionPlanner,
    EmbodiedCaptioner,
    export_embodied,
    is_embodied,
    parse_embodied_response,
    parse_plan_response,
    validate_embodied_document,
)
from ego_pipeline.media import caption_windows
from ego_pipeline.skill_vocab import SKILLS


def task_response(duration, tasks=None):
    return {"task_description_zh": "整理桌面", "task_description_en": "Organize the table.",
            "tasks": tasks or [{"start_s": 0, "end_s": duration, "task_zh": "整理桌面",
                                 "task_en": "Organize the table."}]}


def action(duration, **extra):
    return {"start_s": 0, "end_s": duration, "hand": "right", "action": "拿起", "object": "杯子",
            "skill": "Pick", "caption_zh": "右手拿起杯子", "caption_en": "Pick up the cup with the right hand.",
            "confidence": 0.9, "boundary_ambiguous": False, **extra}


def completion(value):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}


@pytest.fixture
def make_request(tmp_path, monkeypatch):
    def frames(path, start, end, *, timestamps_s, selected_indices, **kwargs):
        for index in selected_indices:
            yield index, timestamps_s[index], np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(module, "iter_frames", frames)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fixture content; decoding is mocked, protocol is real")

    def factory(duration=2, start=10, output="plan"):
        times = [start + number / 10 for number in range(int(duration * 10))]
        index = {"timestamps_s": times, "start_s": start, "end_s": start + duration,
                 "duration_s": duration, "frame_count": len(times), "video_path": str(video)}
        return {"video_path": str(video), "video_index": index, "full_timestamps_s": times,
                "output_dir": str(tmp_path / output), "checkpoint_dir": str(tmp_path / "checkpoints")}

    return factory


@pytest.fixture
def transport(monkeypatch):
    received = []
    responses = []

    def open_request(self, request, timeout):
        received.append(json.loads(request.data))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(json.dumps(completion(response)).encode())

    monkeypatch.setattr(module._EmbodiedClient, "_open_request", open_request)
    return responses, received


def config(**extra):
    return {"mode": "embodied_v2", "model": "fixture-qwen", "model_revision": "fixture-revision", **extra}


def planned(request, responses):
    responses.append(task_response(request["video_index"]["duration_s"]))
    output = CaptionPlanner(config()).run(request)
    return output["caption_plan"], json.loads(Path(output["caption_plan"]).read_text())


def test_vocabulary_is_exact_86_including_other_plus_none():
    assert len(SKILLS) == len(set(SKILLS)) == 87
    assert "Other" in SKILLS and "None" in SKILLS and "Spread open" not in SKILLS
    assert is_embodied(config()) and not is_embodied({"workflow": "embodied"})


@pytest.mark.parametrize("changes", [
    {"skill": "Invented"}, {"skill": None}, {"caption_en": ""}, {"caption_zh": ""},
    {"caption": "different"}, {"task_id": "other"}, {"hand": "unknown"}, {"confidence": True},
    {"start_s": True}, {"end_s": float("nan")}, {"boundary_ambiguous": 1},
])
def test_strict_bilingual_parser(changes):
    with pytest.raises((TypeError, ValueError)):
        parse_embodied_response(json.dumps({"segments": [action(2, **changes)]}), 10, 12, "task")


def test_parser_rejects_holes_and_preserves_small_rounding_evidence():
    with pytest.raises(ValueError, match="首尾"):
        parse_embodied_response(json.dumps({"segments": [action(1)]}), 10, 12, "task")
    rows = [action(0.8), action(2, start_s=1)]
    with pytest.raises(ValueError, match="空洞"):
        parse_embodied_response(json.dumps({"segments": rows}), 10, 12, "task")
    result = parse_embodied_response(json.dumps({"segments": [action(2)]}), 10, 12.013, "task")
    row = result["segments"][0]
    assert row["end_s"] == 12.013
    assert row["time_adjustment"]["original_end_s"] == 12
    assert row["caption"] == row["caption_zh"] and row["task_id"] == "task"


def test_plan_parser_requires_bilingual_and_continuous_source_pts():
    result = parse_plan_response(json.dumps(task_response(2)), 123, 125)
    assert result["tasks"][0]["start_s"] == 123
    bad = task_response(2)
    del bad["tasks"][0]["task_en"]
    with pytest.raises(ValueError, match="task_en"):
        parse_plan_response(json.dumps(bad), 123, 125)


def test_single_window_complete_workflow_and_raw_protocol(make_request, transport, tmp_path, monkeypatch):
    responses, received = transport
    request = make_request()
    plan_path, plan = planned(request, responses)
    assert plan["tasks"][0]["start_s"] == 10 and plan["tasks"][0]["end_s"] == 12
    assert len(plan["windows"]) == 1
    responses.append({"segments": [action(2)]})
    monkeypatch.setenv("CAPTION_TEST_KEY", "secret-should-not-appear")
    req = {**request, "caption_plan_path": plan_path, "window": plan["windows"][0],
           "output_dir": str(tmp_path / "action")}
    output = EmbodiedCaptioner(config(api_key_env="CAPTION_TEST_KEY")).run(req)
    value = json.loads(Path(output["captions"]).read_text())
    assert value["schema_version"] == CAPTION_SCHEMA
    assert value["segments"][0]["caption_en"].startswith("Pick")
    assert value["costs"]["added_requests"] == 1 and value["costs"]["added_frames"] == 4
    assert value["costs"]["calls"][0]["usage"]["total_tokens"] == 130
    assert "secret-should-not-appear" not in "".join(p.read_text() for p in (tmp_path / "action").rglob("*.json"))
    assert received[-1]["max_tokens"] == 4096
    final = export_embodied({**req, "caption_paths": [output["captions"]], "output_dir": str(tmp_path / "export")}, config())
    result = json.loads(Path(final["captions"]).read_text())
    assert result["segments"][0]["start_s"] == 10 and result["segments"][-1]["end_s"] == 12
    assert json.loads(Path(final["tasks"]).read_text())["tasks"] == plan["tasks"]


def test_coarse_checkpoint_survives_failed_attempt_and_content_change_invalidates(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request(250)
    responses.extend([task_response(240), urllib.error.URLError("temporary service failure")])
    with pytest.raises(urllib.error.URLError):
        CaptionPlanner(config()).run(request)
    assert len(list((tmp_path / "checkpoints").glob("*.json"))) == 1
    responses.append(task_response(30))
    next_request = {**request, "output_dir": str(tmp_path / "retry")}
    output = CaptionPlanner(config()).run(next_request)
    result = json.loads(Path(output["caption_plan"]).read_text())
    assert result["costs"]["added_requests"] == 1 and len(result["cached_coarse_windows"]) == 1
    assert len(received) == 3
    assert result["tasks"][0]["start_s"] == 10 and result["tasks"][0]["end_s"] == 260
    Path(request["video_path"]).write_bytes(b"changed content")
    responses.extend([task_response(240), task_response(30)])
    changed = CaptionPlanner(config()).run({**request, "output_dir": str(tmp_path / "changed")})
    changed_value = json.loads(Path(changed["caption_plan"]).read_text())
    assert changed_value["costs"]["added_requests"] == 2
    assert changed_value["tasks"][0]["task_id"] != result["tasks"][0]["task_id"]


def test_http_error_body_survives_audit_and_operator_without_retry(make_request, transport, tmp_path):
    responses, received = transport
    body = b'{"error":"multimodal processing failed"}'
    error = urllib.error.HTTPError("http://localhost/v1/chat/completions", 500, "server error", {}, io.BytesIO(body))
    # 成本审计先读过响应，算子仍须拿到同一份正文，不重复读取已经关闭的流。
    assert _http_error_details(error)["http_error_body"] == body.decode()
    responses.append(error)
    with pytest.raises(urllib.error.HTTPError) as raised:
        CaptionPlanner(config()).run(make_request())
    assert raised.value is error and len(received) == 1
    costs = json.loads((tmp_path / "plan/inference-costs.json").read_text())
    row = costs["calls"][0]
    assert row["http_status"] == 500 and row["http_error_body"] == body.decode()
    assert row["http_error_body_truncated"] is False
    assert row["usage"] is None


def test_http_error_diagnostics_are_bounded_and_do_not_mask_read_failure():
    error = urllib.error.HTTPError("http://localhost", 500, "error", {}, io.BytesIO(b"x" * 70000))
    details = _http_error_details(error)
    assert len(details["http_error_body"]) == 65536 and details["http_error_body_truncated"]

    class BrokenBody(io.BytesIO):
        def read(self, *args):
            raise TimeoutError("body read timeout")

    error = urllib.error.HTTPError("http://localhost", 500, "error", {}, BrokenBody())
    assert _http_error_details(error) == {"http_status": 500, "http_error_body_read_error": "TimeoutError"}


def test_long_task_is_evenly_split_and_summary_is_text_only_cached(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request(1000)
    for window in caption_windows(request["video_index"], 240, 20, 0.2):
        responses.append(task_response(window["end_s"] - window["start_s"]))
    responses.append({"task_description_zh": "持续整理桌面。", "task_description_en": "Organize the table."})
    output = CaptionPlanner(config()).run(request)
    plan = json.loads(Path(output["caption_plan"]).read_text())
    assert [task["end_s"] - task["start_s"] for task in plan["tasks"]] == [500, 500]
    assert plan["tasks"][0]["task_group_id"] == plan["tasks"][1]["task_group_id"]
    assert [task["continuation_index"] for task in plan["tasks"]] == [1, 2]
    assert len(received[-1]["messages"][0]["content"]) == 1 and received[-1]["max_tokens"] == 512
    again = CaptionPlanner(config()).run({**request, "output_dir": str(tmp_path / "retry")})
    repeated = json.loads(Path(again["caption_plan"]).read_text())
    assert repeated["plan_digest"] == plan["plan_digest"] and repeated["costs"]["added_requests"] == 0


def test_local_review_is_once_6_seconds_8fps(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request(10)
    plan_path, plan = planned(request, responses)
    responses.extend([{"segments": [action(10, confidence=0.2)]}, {"segments": [action(6)]}])
    req = {**request, "caption_plan_path": plan_path, "window": plan["windows"][0],
           "output_dir": str(tmp_path / "action")}
    result = EmbodiedCaptioner(config()).run(req)
    value = json.loads(Path(result["captions"]).read_text())
    assert value["review"]["performed"] and value["review"]["end_s"] - value["review"]["start_s"] == 6
    assert value["costs"]["added_requests"] == 2
    images = [item for item in received[-1]["messages"][0]["content"] if item["type"] == "image_url"]
    assert len(images) == 48
    assert value["segments"][0]["start_s"] == 10 and value["segments"][-1]["end_s"] == 20


def two_windows(request, responses, tmp_path, *, conflict):
    plan_path, plan = planned(request, responses)
    paths = []
    for number, window in enumerate(plan["windows"]):
        extra = {"skill": "Place", "action": "放置"} if number and conflict else {}
        responses.append({"segments": [action(window["end_s"] - window["start_s"], **extra)]})
        output = EmbodiedCaptioner(config()).run({**request, "caption_plan_path": plan_path, "window": window,
                                                 "output_dir": str(tmp_path / f"window-{number}")})
        paths.append(output["captions"])
    return plan_path, plan, paths


def test_midpoint_ownership_and_clip_subset_merge_preserve_fields(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request(24)
    plan_path, plan, paths = two_windows(request, responses, tmp_path, conflict=False)
    merged = json.loads(Path(merge_captions(paths, tmp_path / "merge.json")).read_text())
    assert [(r["start_s"], r["end_s"]) for r in merged["segments"]] == [(10, 29), (29, 34)]
    subset = json.loads(Path(merge_captions(paths[1:], tmp_path / "subset.json")).read_text())
    assert subset["segments"][0]["start_s"] == 29
    assert subset["segments"][0]["skill"] == "Pick" and subset["tasks"] == plan["tasks"]
    export = export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": paths,
                              "output_dir": str(tmp_path / "export")}, config())
    assert json.loads(Path(export["captions"]).read_text())["costs"]["added_requests"] == 0
    with pytest.raises(ValueError, match="缺少"):
        export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": paths[1:]}, config())


def test_conflicting_action_seam_requires_bounded_review(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request(24)
    plan_path, _, paths = two_windows(request, responses, tmp_path, conflict=True)
    req = {**request, "caption_plan_path": plan_path, "caption_paths": paths, "output_dir": str(tmp_path / "export")}
    with pytest.raises(ValueError, match="预算耗尽"):
        export_embodied(req, config(max_seam_reviews=0))
    assert not (tmp_path / "export" / "captions.json").exists()
    responses.append({"segments": [action(6)]})
    output = export_embodied(req, config())
    value = json.loads(Path(output["captions"]).read_text())
    assert len(value["seam_reviews"]) == 1 and value["seam_reviews"][0]["performed"]
    assert value["costs"]["added_requests"] == 1
    assert value["segments"][0]["start_s"] == 10 and value["segments"][-1]["end_s"] == 34


def test_coarse_conflict_uses_twenty_seconds_two_fps(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request(250)
    second = task_response(30)
    second["tasks"][0].update(task_zh="清洗杯子", task_en="Wash the cup.")
    responses.extend([task_response(240), second, task_response(20),
                      {"task_description_zh": "整理桌面并清洗杯子。", "task_description_en": "Organize the table and wash the cup."}])
    output = CaptionPlanner(config()).run(request)
    value = json.loads(Path(output["caption_plan"]).read_text())
    review = value["seam_reviews"][0]
    assert review["end_s"] - review["start_s"] == 20 and review["sample_fps"] == 2
    assert len([item for item in received[2]["messages"][0]["content"] if item["type"] == "image_url"]) == 40


def test_invalid_model_output_keeps_raw_response_and_costs(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request()
    responses.extend([{"tasks": []}, {"tasks": []}])
    with pytest.raises(ValueError):
        CaptionPlanner(config()).run(request)
    assert not (tmp_path / "plan" / "caption-plan.json").exists()
    raw = list((tmp_path / "plan" / "inference").glob("*/response.json"))
    assert len(raw) == 2
    costs = json.loads((tmp_path / "plan" / "inference-costs.json").read_text())
    assert costs["added_requests"] == 2 and all(row["status"] == "failed" for row in costs["calls"])


def test_import_validation_preserves_extras_and_rejects_missing_bilingual():
    value = parse_embodied_response(json.dumps({"segments": [action(2)]}), 10, 12, "task")
    value.update(tasks=[{"task_id": "task", "start_s": 10, "end_s": 12,
                         "task_zh": "整理桌面", "task_en": "Organize the table."}],
                 task_description_zh="整理桌面。", task_description_en="Organize the table.")
    value["segments"][0]["source_action_ids"] = ["stable-id"]
    parsed = validate_embodied_document(value, require_coverage=True, start_s=10, end_s=12)
    assert parsed["segments"][0]["source_action_ids"] == ["stable-id"]
    broken = deepcopy(value)
    del broken["segments"][0]["caption_en"]
    with pytest.raises(ValueError, match="caption_en"):
        validate_embodied_document(broken)
    broken = deepcopy(value)
    broken["segments"][0]["task_id"] = "missing"
    with pytest.raises(ValueError, match="不存在"):
        validate_embodied_document(broken)
    broken = deepcopy(value)
    del broken["tasks"]
    with pytest.raises(ValueError, match="tasks"):
        validate_embodied_document(broken, require_coverage=True, start_s=10, end_s=12)


def test_clip_and_source_exports_share_identical_seam_correction(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request(24)
    plan_path, _, paths = two_windows(request, responses, tmp_path, conflict=True)
    req = {**request, "caption_plan_path": plan_path, "caption_paths": paths,
           "seam_checkpoint_dir": str(tmp_path / "shared-seams")}
    responses.append({"segments": [action(6)]})
    clip = {"start_s": 10, "end_s": 30, "clip_id": "clip-left", "source_id": "source"}
    left = export_embodied({**req, "caption_clip": clip, "output_dir": str(tmp_path / "left")}, config())
    whole = export_embodied({**req, "output_dir": str(tmp_path / "whole")}, config())
    first = json.loads(Path(left["captions"]).read_text())
    second = json.loads(Path(whole["captions"]).read_text())
    assert first["costs"]["added_requests"] == 1 and second["costs"]["added_requests"] == 0
    assert second["seam_reviews"][0]["cached"]
    assert first["segments"][-1]["end_s"] == 30
    left_reviewed = next(row for row in first["segments"] if row.get("seam_reviewed"))
    source_reviewed = next(row for row in second["segments"] if row.get("seam_reviewed"))
    assert left_reviewed["source_action_ids"] == source_reviewed["source_action_ids"]
    assert first["tasks"][0]["end_s"] == 30 and first["tasks"][0]["source_interval_s"] == [10, 34]


def test_missing_only_halo_window_is_marked_for_review(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request(24)
    plan_path, _, paths = two_windows(request, responses, tmp_path, conflict=False)
    # 第二窗口28秒开始；clip到27秒，只属于复核上下文，不能因此阻塞已有动作导出。
    clip = {"start_s": 10, "end_s": 27, "clip_id": "early", "source_id": "source"}
    result = export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": paths[:1],
                              "caption_clip": clip, "output_dir": str(tmp_path / "clip")}, config())
    value = json.loads(Path(result["captions"]).read_text())
    assert value["needs_review"] and value["missing_context_window_ids"]
    assert value["segments"][-1]["end_s"] == 27


def test_concurrent_exports_only_request_same_seam_once(make_request, transport, tmp_path, monkeypatch):
    responses, received = transport
    request = make_request(24)
    plan_path, _, paths = two_windows(request, responses, tmp_path, conflict=True)
    before = len(received)
    original = module._EmbodiedClient._open_request

    def slow_request(self, http_request, timeout):
        time.sleep(0.1)
        return original(self, http_request, timeout)

    monkeypatch.setattr(module._EmbodiedClient, "_open_request", slow_request)
    responses.append({"segments": [action(6)]})
    req = {**request, "caption_plan_path": plan_path, "caption_paths": paths,
           "seam_checkpoint_dir": str(tmp_path / "shared")}

    def run(number):
        output = export_embodied({**req, "output_dir": str(tmp_path / f"export-{number}")}, config())
        return json.loads(Path(output["captions"]).read_text())

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(run, (1, 2)))
    assert len(received) - before == 1
    assert first["segments"] == second["segments"]
    assert sorted(value["costs"]["added_requests"] for value in (first, second)) == [0, 1]


@pytest.mark.parametrize("start,end,owner", [(19.5, 20.5, 1), (17.5, 18.5, 0)])
def test_failed_raw_overlap_window_does_not_block_other_owned_clip(
    make_request, transport, tmp_path, start, end, owner
):
    responses, _ = transport
    request = make_request(38, start=0)
    plan_path, plan, paths = two_windows(request, responses, tmp_path, conflict=False)
    assert [(w["start_s"], w["end_s"], w["owned_start_s"], w["owned_end_s"])
            for w in plan["windows"]] == [(0, 20, 0, 19), (18, 38, 19, 38)]
    failed_id = plan["windows"][1 - owner]["window_id"]
    failures = [{"window_id": failed_id, "status": "failed"}]
    output = export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": [paths[owner]],
                              "caption_clip": {"start_s": start, "end_s": end, "clip_id": "owned-clip"},
                              "caption_context_failures": failures, "output_dir": str(tmp_path / "clip")}, config())
    result = json.loads(Path(output["captions"]).read_text())
    assert result["needs_review"] and result["missing_context_window_ids"] == [failed_id]
    assert result["context_failures"] == failures and result["costs"]["added_requests"] == 0
    assert [(row["start_s"], row["end_s"]) for row in result["segments"]] == [(start, end)]
    # 失败窗口仍是整源覆盖必需输入，不能把部分成功升级为完整成功。
    with pytest.raises(ValueError, match="缺少"):
        export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": [paths[owner]],
                          "output_dir": str(tmp_path / "whole")}, config())


def test_repeated_clipping_preserves_original_interval_and_action_identity():
    original = {"start_s": 0, "end_s": 20, "source_action_ids": ["source-action"]}
    ownership = module._clip([original], 1, 19)
    local_review = module._clip(ownership, 2, 18)
    projected = module._clip(local_review, 3, 17)
    assert projected == [{"start_s": 3, "end_s": 17, "source_action_ids": ["source-action"],
                          "source_interval_s": [0, 20], "clipped_by_ownership": True}]
    assert "source_interval_s" not in original


@pytest.mark.parametrize("scope", ["window", "task"])
@pytest.mark.parametrize("flag", ["uncertain", "boundary_ambiguous"])
def test_plan_uncertainty_reaches_tasks_windows_and_exports(make_request, transport, tmp_path, scope, flag):
    responses, _ = transport
    request = make_request()
    response = task_response(2)
    (response if scope == "window" else response["tasks"][0])[flag] = True
    responses.append(response)
    plan_path = CaptionPlanner(config()).run(request)["caption_plan"]
    plan = json.loads(Path(plan_path).read_text())
    assert plan[flag] is True and plan["needs_review"] is True
    assert all(task[flag] is True for task in plan["tasks"])
    assert all(window[flag] is True for window in plan["windows"])
    responses.append({"segments": [action(2)]})
    output = EmbodiedCaptioner(config()).run({**request, "caption_plan_path": plan_path,
        "window": plan["windows"][0], "output_dir": str(tmp_path / "action")})
    final = export_embodied({**request, "caption_plan_path": plan_path, "caption_paths": [output["captions"]],
                              "output_dir": str(tmp_path / "export")}, config())
    for path in final.values():
        value = json.loads(Path(path).read_text())
        assert value[flag] is True and value["needs_review"] is True
        assert value["tasks"][0][flag] is True


@pytest.mark.parametrize("scope", ["window", "task"])
@pytest.mark.parametrize("flag", ["uncertain", "boundary_ambiguous"])
def test_plan_parser_rejects_non_boolean_uncertainty(scope, flag):
    value = task_response(2)
    (value if scope == "window" else value["tasks"][0])[flag] = "true"
    with pytest.raises(ValueError, match="必须是布尔值"):
        parse_plan_response(json.dumps(value), 10, 12)


@pytest.mark.parametrize("scope", ["window", "task"])
def test_coarse_review_does_not_clear_reported_uncertainty(make_request, transport, scope):
    responses, _ = transport
    request = make_request(250)
    second = task_response(30)
    second["tasks"][0].update(task_zh="清洗杯子", task_en="Wash the cup.")
    reviewed = task_response(20)
    reviewed["tasks"][0].update(task_zh="无法判断当前任务", task_en="The current task is unclear.")
    (reviewed if scope == "window" else reviewed["tasks"][0]).update(uncertain=True, boundary_ambiguous=True)
    responses.extend([task_response(240), second, reviewed,
                      {"task_description_zh": "整理桌面，部分任务无法判断。",
                       "task_description_en": "Organize the table; some tasks remain unclear."}])
    output = CaptionPlanner(config()).run(request)
    result = json.loads(Path(output["caption_plan"]).read_text())
    assert result["seam_reviews"][0]["performed"]
    assert result["seam_reviews"][0]["remaining_uncertain"] is True
    unknown = next(task for task in result["tasks"] if task["task_zh"] == "无法判断当前任务")
    assert unknown["uncertain"] and unknown["boundary_ambiguous"]
    assert result["uncertain"] and result["boundary_ambiguous"] and result["needs_review"]


def test_coarse_coverage_repair_relabels_same_frames_once(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request(13.013)
    responses.extend([task_response(10.010), task_response(13.013)])
    output = CaptionPlanner(config()).run(request)
    result = json.loads(Path(output["caption_plan"]).read_text())
    assert result["end_s"] == pytest.approx(23.013)
    assert result["tasks"][-1]["end_s"] == pytest.approx(23.013)
    assert result["costs"]["added_requests"] == 2
    assert [row["status"] for row in result["costs"]["calls"]] == ["failed", "succeeded"]
    assert [row["response_repair_attempt"] for row in result["costs"]["calls"]] == [0, 1]
    first, second = [value["messages"][0]["content"] for value in received]
    assert [value for value in first if value["type"] == "image_url"] == [
        value for value in second if value["type"] == "image_url"]
    assert "validation_error" in second[0]["text"] and "previous_response_data" in second[0]["text"]
    assert "13.013000000" in first[-1]["text"]


def test_action_coverage_repair_does_not_extend_original_action(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request(5.005)
    plan_path, plan = planned(request, responses)
    responses.extend([{"segments": [action(0.5005)]}, {"segments": [action(2), action(
        5.005, start_s=2, skill="None", hand="none", action="观察", object="unknown",
        caption_zh="观察桌面", caption_en="Observe the table.")]}])
    output = EmbodiedCaptioner(config()).run({**request, "caption_plan_path": plan_path,
        "window": plan["windows"][0], "output_dir": str(tmp_path / "action")})
    value = json.loads(Path(output["captions"]).read_text())
    assert [(row["start_s"], row["end_s"]) for row in value["segments"]] == [
        (10, 12), (12, pytest.approx(15.005))]
    assert [row["skill"] for row in value["segments"]] == ["Pick", "None"]
    assert value["costs"]["added_requests"] == 2


@pytest.mark.parametrize("limit", [True, 2, -1, "1"])
def test_response_repair_limit_has_hard_cap_of_one(limit):
    with pytest.raises(ValueError, match="max_response_repairs"):
        CaptionPlanner(config(max_response_repairs=limit))


def test_http_failure_is_not_retried_as_response_repair(make_request, transport, tmp_path):
    responses, received = transport
    request = make_request()
    responses.append(urllib.error.URLError("server unavailable"))
    with pytest.raises(urllib.error.URLError):
        CaptionPlanner(config()).run(request)
    assert len(received) == 1
    costs = json.loads((tmp_path / "plan" / "inference-costs.json").read_text())
    assert costs["added_requests"] == 1


def test_truncated_response_does_not_spend_schema_repair_budget(make_request, monkeypatch, tmp_path):
    request = make_request()
    calls = []

    def open_request(self, http_request, timeout):
        calls.append(http_request)
        body = completion(task_response(2))
        body["choices"][0]["finish_reason"] = "length"
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(module._EmbodiedClient, "_open_request", open_request)
    with pytest.raises(ValueError, match="截断"):
        CaptionPlanner(config()).run(request)
    assert len(calls) == 1
    costs = json.loads((tmp_path / "plan" / "inference-costs.json").read_text())
    assert costs["added_requests"] == 1


@pytest.mark.parametrize("intervals", [None, {}, "unknown", ["unknown"],
    [{"start_s": 0, "end_s": 1}], [{"start_s": 0, "end_s": 3, "reason": "遮挡"}],
    [{"start_s": 0, "end_s": 1, "reason": ""}]])
def test_unresolved_action_intervals_have_strict_shape(intervals):
    with pytest.raises((ValueError, TypeError)):
        parse_embodied_response(json.dumps({"segments": [action(2)], "unresolved_intervals": intervals}),
                                10, 12, "task")


def test_unknown_action_cannot_be_published_as_none_but_confirmed_observation_can():
    observation = action(2, skill="None", hand="none", action="观察", object="unknown",
                         caption_zh="观察桌面", caption_en="Observe the table.")
    known = {"segments": [observation], "unresolved_intervals": []}
    assert parse_embodied_response(json.dumps(known), 10, 12, "task")["segments"][0]["skill"] == "None"
    unknown = {**known, "unresolved_intervals": [{"start_s": 0, "end_s": 2, "reason": "遮挡，无法确定是否正在交互"}]}
    with pytest.raises(ValueError, match="不能以 None 或 Other"):
        parse_embodied_response(json.dumps(unknown), 10, 12, "task")
    imported = parse_embodied_response(json.dumps(known), 10, 12, "task")
    imported["unresolved_intervals"] = [{"start_s": 10, "end_s": 12, "reason": "动作无法辨认"}]
    with pytest.raises(ValueError, match="不能以 None 或 Other"):
        validate_embodied_document(imported)
    imported["unresolved_intervals"] = {}
    with pytest.raises(TypeError, match="必须是数组"):
        validate_embodied_document(imported)


def test_unresolved_action_fails_after_one_repair_and_retains_raw(make_request, transport, tmp_path):
    responses, _ = transport
    request = make_request()
    plan_path, plan = planned(request, responses)
    unknown = {"segments": [], "unresolved_intervals": [{"start_s": 0, "end_s": 2, "reason": "动作被遮挡"}]}
    responses.extend([unknown, unknown])
    req = {**request, "caption_plan_path": plan_path, "window": plan["windows"][0],
           "output_dir": str(tmp_path / "unknown")}
    with pytest.raises(ValueError, match="无法判断"):
        EmbodiedCaptioner(config()).run(req)
    assert not (tmp_path / "unknown" / "captions.json").exists()
    costs = json.loads((tmp_path / "unknown" / "inference-costs.json").read_text())
    assert costs["added_requests"] == 2
    for call in costs["calls"]:
        assert call["status"] == "failed"
        assert "unresolved_intervals" in Path(call["response_path"]).read_text()
