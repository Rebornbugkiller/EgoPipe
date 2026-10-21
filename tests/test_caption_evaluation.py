import json
from copy import deepcopy

import pytest

from ego_pipeline.caption.evaluation import evaluate


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fixture_run(root, version="v1", *, status="succeeded", hours=2):
    report = {"schema_version": 1, "source": {"session_id": "sample", "sha256": "a" * 64,
                                              "start_s": 10, "end_s": 40},
              "result_version": version, "status": status,
              "segments": [{"id": "one", "start_s": 11, "end_s": 15, "caption": "Pick up the cup."},
                           {"id": "two", "start_s": 20, "end_s": 25, "caption": "Place the cup down."}]}
    save(root / "sample.json", report)
    save(root / "latest-run.json", {"run_id": "test", "model": {"id": "test/model", "revision": "b" * 40,
                                                                    "processor_revision": "b" * 40,
                                                                    "base_url": "http://127.0.0.1:8001/v1/",
                                                                    "runtime_revision": "test-1"},
                                    "service_metrics": {"model_id": "test/model", "revision": "b" * 40,
                                                        "processor_revision": "b" * 40,
                                                        "base_url": "http://127.0.0.1:8001/v1",
                                                        "runtime_revision": "test-1", "runtime_content_sha256": "c" * 64,
                                                        "pid": 123, "server_start_ticks": "900", "started_at": 100,
                                                        "finished_at": 200,
                                                        "status": "stopped", "gpu_hours": hours},
                                    "sessions": {"sample": {"status": status, "report_path": "sample.json"}}})
    return report


def golden(path, versions=("v1",), *, decisions=None):
    choices = decisions or [{"segment_id": "one", "status": "accepted", "gold_event_id": "g1", "errors": []},
                            {"segment_id": "two", "status": "edited", "gold_event_id": "g2", "errors": ["hand"]}]
    data = {"schema_version": 1, "human_verified": True, "sessions": [
        {"session_id": "sample", "source_sha256": "a" * 64, "full_video_reviewed": True,
         "start_s": 10, "end_s": 40,
         "events": [{"id": "g1", "start_s": 11.5, "end_s": 15},
                    {"id": "g2", "start_s": 20, "end_s": 24},
                    {"id": "g3", "start_s": 30, "end_s": 32}],
         "reviews": {version: {"complete": True, "decisions": deepcopy(choices)} for version in versions}}]}
    save(path, data)
    return data


def test_human_evaluation_counts_missing_actions_and_original_boundaries(tmp_path):
    root = tmp_path / "model"
    fixture_run(root)
    labels = tmp_path / "gold.json"
    golden(labels)
    result = evaluate([root], labels, tmp_path / "evaluation.json")
    row = result["runs"][0]
    assert result["verification_status"] == "verified"
    assert row["direct_acceptance_rate"] == .5
    assert row["event_recall_iou_0_5"] == pytest.approx(2 / 3)
    assert row["missed_events"] == 1
    assert row["error_counts"]["hand"] == 1
    assert row["boundary_median_s"] == .25
    assert row["boundary_p95_s"] == pytest.approx(.925)
    assert row["sessions"][0]["missing_event_ids"] == ["g3"]
    assert json.loads((tmp_path / "evaluation.json").read_text())["recommended_root"] == str(root)


def test_no_human_or_changed_result_never_selects_a_winner(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    fixture_run(first)
    fixture_run(second, "v2")
    assert evaluate([first])["verification_status"] == "unverified"
    labels = tmp_path / "gold.json"
    golden(labels)
    result = evaluate([first, second], labels)
    assert result["ranking"] == []
    assert result["recommended_root"] is None
    assert "当前模型版本" in result["runs"][1]["unverified_reasons"][0]


def test_complete_review_must_cover_every_segment_and_source(tmp_path):
    root, labels = tmp_path / "model", tmp_path / "gold.json"
    fixture_run(root)
    data = golden(labels)
    data["sessions"][0]["reviews"]["v1"]["decisions"].pop()
    save(labels, data)
    assert evaluate([root], labels)["verification_status"] == "unverified"
    data["sessions"][0]["source_sha256"] = "b" * 64
    save(labels, data)
    assert "源视频指纹" in evaluate([root], labels)["runs"][0]["unverified_reasons"][0]


def test_ranking_uses_quality_before_cost_and_partial_does_not_rank(tmp_path):
    first, second, labels = tmp_path / "a", tmp_path / "b", tmp_path / "gold.json"
    fixture_run(first, "v1", hours=1)
    fixture_run(second, "v2", hours=8)
    data = golden(labels, ("v1", "v2"))
    data["sessions"][0]["reviews"]["v2"]["decisions"][1]["status"] = "accepted"
    data["sessions"][0]["reviews"]["v2"]["decisions"][1]["errors"] = []
    save(labels, data)
    assert evaluate([first, second], labels)["recommended_root"] == str(second)
    fixture_run(second, "v2", status="partial")
    assert evaluate([first, second], labels)["recommended_root"] is None


def test_repeated_segments_do_not_inflate_event_recall(tmp_path):
    root, labels = tmp_path / "model", tmp_path / "gold.json"
    report = fixture_run(root)
    report["segments"][1].update(start_s=11, end_s=15)
    save(root / "sample.json", report)
    golden(labels, decisions=[{"segment_id": sid, "status": "accepted", "gold_event_id": "g1", "errors": []}
                              for sid in ("one", "two")])
    assert evaluate([root], labels)["runs"][0]["event_recall_iou_0_5"] == pytest.approx(1 / 3)


def test_report_path_escape_and_unknown_human_error_are_rejected(tmp_path):
    root, labels = tmp_path / "model", tmp_path / "gold.json"
    fixture_run(root)
    data = golden(labels)
    data["sessions"][0]["reviews"]["v1"]["decisions"][0]["errors"] = ["invented"]
    save(labels, data)
    with pytest.raises(ValueError, match="错误类型"):
        evaluate([root], labels)
    run = json.loads((root / "latest-run.json").read_text())
    run["sessions"]["sample"]["report_path"] = "../secret.json"
    save(root / "latest-run.json", run)
    with pytest.raises(ValueError, match="运行目录内"):
        evaluate([root])


def test_pilot_uses_requested_interval_not_playback_origin(tmp_path):
    first, second, labels = tmp_path / "a", tmp_path / "b", tmp_path / "gold.json"
    for root, version in [(first, "v1"), (second, "v2")]:
        report = fixture_run(root, version)
        report["source"].update(start_s=0, end_s=120, requested_interval={"start_s": 10, "end_s": 40})
        save(root / "sample.json", report)
    golden(labels, ("v1", "v2"))
    assert evaluate([first, second], labels)["verification_status"] == "verified"
    report["source"]["requested_interval"] = {"start_s": 40, "end_s": 70}
    save(second / "sample.json", report)
    assert evaluate([first, second], labels)["verification_status"] == "unverified"


def test_running_or_foreign_service_cost_is_unknown_and_not_zero(tmp_path):
    first, second, labels = tmp_path / "a", tmp_path / "b", tmp_path / "gold.json"
    fixture_run(first, "v1")
    fixture_run(second, "v2")
    golden(labels, ("v1", "v2"))
    run = json.loads((second / "latest-run.json").read_text())
    run["service_metrics"].update(status="running", gpu_hours=0)
    save(second / "latest-run.json", run)
    result = evaluate([first, second], labels)
    assert result["runs"][1]["gpu_hours"] is None
    assert result["runs"][1]["cost_verification_status"] == "unverified"
    assert result["recommended_root"] is None
    assert result["selection_status"] == "unverified_cost_tiebreak"
    run["service_metrics"].update(status="stopped", model_id="foreign/model")
    save(second / "latest-run.json", run)
    assert evaluate([second], labels)["runs"][0]["gpu_hours"] is None


def test_refresh_cost_only_for_exact_original_service_instance(tmp_path):
    root, labels = tmp_path / "a", tmp_path / "gold.json"
    fixture_run(root)
    golden(labels)
    run = json.loads((root / "latest-run.json").read_text())
    costs = deepcopy(run["service_metrics"])
    run["service_metrics"].update(status="running", finished_at=None, gpu_hours=None)
    costs.update(gpu_hours=7)
    path = tmp_path / "service.json"
    save(path, costs)
    run["service_accounting_path"] = str(path)
    save(root / "latest-run.json", run)
    assert evaluate([root], labels)["runs"][0]["gpu_hours"] == 7
    costs["pid"] = 456
    save(path, costs)
    result = evaluate([root], labels)
    assert result["runs"][0]["gpu_hours"] is None
    assert "其他服务实例" in result["runs"][0]["cost_warning"]
