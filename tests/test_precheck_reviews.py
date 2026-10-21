"""合成质检报告验证 AI 复核边界，不运行检测器或标注。"""
import copy
import json

import pytest

from ego_pipeline.contracts import digest, file_digest
from ego_pipeline.precheck import service
from ego_pipeline.precheck.policy import apply_reviews, evaluate_policy
from ego_pipeline.precheck.settings import validate_settings


@pytest.fixture
def synthetic_review(tmp_path):
    source_path = tmp_path / "synthetic.mp4"
    source_path.write_bytes(b"synthetic test fixture; not decoded")
    config = validate_settings({"mode": "enforce"})
    source = {"source_id": "synthetic", "video_path": str(source_path),
              "sha256": file_digest(source_path), "size_bytes": source_path.stat().st_size}
    analysis = {"status": "complete", "hand_status": "complete", "media_invalid": False,
                "coverage": {"decode": "full"}, "issues": [], "evidence": [],
                "metadata": {"duration_s": 1}, "metrics": {}}
    report = {"source": source, "analysis": analysis, "analysis_dir": str(tmp_path),
              "analysis_key": digest("synthetic-test"), "policy_key": digest(config["rules"]),
              "report_id": digest(source), "rules_revision": config["rules"]["revision"],
              "routes": evaluate_policy(analysis, config["rules"])}
    review = {"report_id": report["report_id"], "source_sha256": source["sha256"],
              "rules_revision": report["rules_revision"], "route": "handpose", "decision": "pass",
              "review_kind": "ai", "reviewer": "AI test fixture", "evidence": "Synthetic test only"}
    root = tmp_path / "precheck"
    root.mkdir()
    return root, report, config, review


@pytest.mark.parametrize("condition", ["decode", "sampling", "issues", "invalid-media", "failed",
                                       "hand-error", "hand-unavailable"])
def test_ai_pass_cannot_override_incomplete_or_failed_detection(synthetic_review, condition):
    root, report, config, review = synthetic_review
    analysis = report["analysis"]
    if condition == "decode":
        analysis["coverage"]["decode"] = "incomplete"
    elif condition == "sampling":
        analysis["coverage"]["sample_limit_reached"] = True
    elif condition == "issues":
        analysis["issues"] = ["nonmonotonic_timestamps"]
    elif condition == "invalid-media":
        analysis["media_invalid"] = True
    elif condition == "failed":
        analysis["status"] = "error"
    else:
        analysis["hand_status"] = "error" if condition == "hand-error" else "unavailable"
    report["routes"] = evaluate_policy(analysis, config["rules"])
    service.finish_batch(root, [report], config, {})
    before = file_digest(root / "latest.json")
    with pytest.raises(ValueError, match="不能.*通过"):
        service.import_review_records(root, [review])
    assert not service.reviews_history(root)
    assert file_digest(root / "latest.json") == before
    # A replayed stored review also cannot bypass the same quality requirement.
    reports = [copy.deepcopy(report)]
    apply_reviews(reports, [review])
    assert reports[0]["routes"]["handpose"]["decision"] != "pass"


@pytest.mark.parametrize("kind", [None, "", "AI", "robot", False, [], {}])
def test_import_rejects_invalid_review_kind_transactionally(synthetic_review, kind):
    root, report, config, review = synthetic_review
    service.finish_batch(root, [report], config, {})
    before = file_digest(root / "latest.json")
    valid = copy.deepcopy(review)
    review["review_kind"] = kind
    with pytest.raises(ValueError, match="review_kind"):
        service.import_review_records(root, [valid, review])
    assert not service.reviews_history(root)
    assert file_digest(root / "latest.json") == before


def test_ai_uncertainty_revokes_prior_pass_and_records_reason_for_human(synthetic_review):
    root, report, config, review = synthetic_review
    service.finish_batch(root, [report], config, {})
    service.import_review_records(root, [review])
    old_snapshot, _, _ = service.load_snapshot(root)
    assert len(service.read_jsonl(old_snapshot / "accepted.handpose.jsonl")) == 1
    deferred = {**review, "decision": "review", "evidence": "手被物体遮住，无法确认可标注范围，交人工核对"}
    service.import_review_records(root, [deferred])
    snapshot, reports, _ = service.load_snapshot(root)
    outcome = reports[0]["routes"]["handpose"]
    assert outcome["decision"] == "review"
    assert outcome["reasons"] == ["ai_review"]
    assert outcome["review"]["evidence"] == deferred["evidence"]
    assert service.reviews_history(root)[-1]["review_kind"] == "ai"
    assert not service.read_jsonl(snapshot / "accepted.handpose.jsonl")


@pytest.mark.parametrize("machine_state", ["error", "exclude"])
def test_ai_deferral_preserves_machine_error_and_exclusion(synthetic_review, machine_state):
    root, report, config, review = synthetic_review
    if machine_state == "error":
        report["analysis"]["status"] = "error"
    else:
        report["analysis"]["media_invalid"] = True
    report["routes"] = evaluate_policy(report["analysis"], config["rules"])
    original_reasons = report["routes"]["handpose"]["reasons"]
    service.finish_batch(root, [report], config, {})
    review.update(decision="review", evidence="检测异常，保留原严重状态，请人工确认后修复重检")
    service.import_review_records(root, [review])
    snapshot, reports, _ = service.load_snapshot(root)
    outcome = reports[0]["routes"]["handpose"]
    assert outcome["decision"] == machine_state
    assert set(original_reasons).issubset(outcome["reasons"])
    assert outcome["review"]["decision"] == "review"
    assert outcome["review"]["evidence"] == review["evidence"]
    assert not service.read_jsonl(snapshot / "accepted.handpose.jsonl")


@pytest.mark.parametrize("kind", [None, "human"])
def test_human_cannot_import_review_decision(synthetic_review, kind):
    root, report, config, review = synthetic_review
    service.finish_batch(root, [report], config, {})
    review["decision"] = "review"
    if kind is None:
        del review["review_kind"]
    else:
        review["review_kind"] = kind
    with pytest.raises(ValueError, match="decision"):
        service.import_review_records(root, [review])
    assert not service.reviews_history(root)
    with pytest.raises(ValueError, match="只有 AI"):
        apply_reviews([report], [review])


@pytest.mark.parametrize("human_decision", ["pass", "exclude"])
@pytest.mark.parametrize("ai_decision", ["pass", "exclude", "review"])
@pytest.mark.parametrize("legacy_human", [False, True])
def test_later_ai_cannot_override_human_but_stays_in_history(
        synthetic_review, human_decision, ai_decision, legacy_human):
    root, report, config, review = synthetic_review
    service.finish_batch(root, [report], config, {})
    human = {**review, "review_kind": "human", "decision": human_decision,
             "reviewer": "Human test reviewer", "evidence": "Human judgment in synthetic test"}
    service.import_review_records(root, [human])
    if legacy_human:
        # Simulate a genuine old stored record, rather than a new import that
        # already normalizes its missing review_kind to human.
        history = service.reviews_history(root)
        del history[0]["review_kind"]
        (root / "reviews.json").write_text(json.dumps(history))
    ai = {**review, "decision": ai_decision, "evidence": "Later AI recheck in synthetic test"}
    service.import_review_records(root, [ai])
    snapshot, reports, _ = service.load_snapshot(root)
    outcome = reports[0]["routes"]["handpose"]
    assert outcome["decision"] == human_decision
    assert outcome["reasons"] == ["manual_review"]
    assert outcome["review"]["review_kind"] == "human"
    assert outcome["review"]["reviewer"] == human["reviewer"]
    history = service.reviews_history(root)
    assert len(history) == 2
    assert history[-1]["review_kind"] == "ai" and history[-1]["decision"] == ai_decision
    assert bool(service.read_jsonl(snapshot / "accepted.handpose.jsonl")) == (human_decision == "pass")


@pytest.mark.parametrize("first_decision,latest_decision", [("pass", "exclude"), ("exclude", "pass")])
def test_later_human_can_update_human_after_ai_recheck(synthetic_review, first_decision, latest_decision):
    root, report, config, review = synthetic_review
    service.finish_batch(root, [report], config, {})
    human = {**review, "review_kind": "human", "decision": first_decision,
             "reviewer": "Human test reviewer"}
    service.import_review_records(root, [human])
    service.import_review_records(root, [{**review, "decision": "review"}])
    latest = {**human, "decision": latest_decision, "evidence": "Updated human judgment"}
    service.import_review_records(root, [latest])
    snapshot, reports, _ = service.load_snapshot(root)
    outcome = reports[0]["routes"]["handpose"]
    assert outcome["decision"] == latest_decision
    assert outcome["review"]["evidence"] == latest["evidence"]
    assert outcome["review"]["review_kind"] == "human"
    assert len(service.reviews_history(root)) == 3
    assert bool(service.read_jsonl(snapshot / "accepted.handpose.jsonl")) == (latest_decision == "pass")
