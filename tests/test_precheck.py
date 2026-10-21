"""真实媒体边界 + 准入/复核/缓存契约；不请求云服务。"""
import copy
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.precheck import analyzer, service
from ego_pipeline.precheck.evaluation import evaluate, evaluate_cost, save_evaluation
from ego_pipeline.precheck.policy import deduplicate, evaluate_policy
from ego_pipeline.precheck.settings import load_settings, validate_settings
from ego_pipeline.precheck.vision import hand_regions, motion

pytestmark = pytest.mark.skipif(not shutil.which("ffprobe"), reason="需要 ffprobe")


def video(path, *, black=False, frames=40, vfr=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.time_base = Fraction(1, 10)
        rng = np.random.default_rng(9)
        texture = rng.integers(25, 220, (64, 96, 3), dtype=np.uint8)
        for i in range(frames):
            pixels = np.zeros_like(texture) if black else np.roll(texture, i, axis=1)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = (30 + i * 2 - i % 2) if vfr else i
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def settings(**changes):
    return validate_settings({"analysis": {"sample_interval_s": 1., "burst_interval_s": 2.,
        "burst_seconds": 1., "max_side": 160, "timeout_s": 30., **changes}})


def calibrated(mode="enforce"):
    cfg = settings()
    cfg["mode"] = mode
    cfg["rules"] = {"revision": "test-calibration-1", "calibrated": True, "common": {},
                    "handpose": {"hand_usable_ratio": {"min": .1}}, "caption": {"duration_s": {"min": .1}}}
    return cfg


def analyze(path, tmp_path, **changes):
    out = tmp_path / "analysis"
    out.mkdir()
    return analyzer.analyze(path, out, settings(**changes)["analysis"])


def snapshot(root):
    return service.load_snapshot(root)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_full_decode_and_uniform_quality_do_not_count_burst_samples(tmp_path):
    path = video(tmp_path / "source.mp4", black=True)
    before = file_digest(path)
    report = analyze(path, tmp_path)
    assert report["coverage"]["decode"] == "full"
    assert report["metadata"]["frame_count"] == 40
    assert report["coverage"]["uniform_frames"] == 4
    assert report["coverage"]["sampled_frames"] > 4
    assert report["metrics"]["black_ratio"] == 1
    assert report["denominators"]["black_ratio"]["count"] == 4
    assert report["metrics"]["operation_active_ratio"] is None
    assert report["hand_status"] == "unavailable"
    assert file_digest(path) == before


def test_sample_cap_never_truncates_decode_or_passes(tmp_path):
    report = analyze(video(tmp_path / "source.mp4"), tmp_path, max_samples=2)
    assert report["metadata"]["frame_count"] == 40
    assert report["coverage"]["decode"] == "full"
    assert report["coverage"]["sample_limit_reached"]
    assert evaluate_policy(report, calibrated()["rules"])["caption"]["decision"] == "review"


def test_vfr_nonzero_timestamps_are_preserved(tmp_path):
    report = analyze(video(tmp_path / "vfr.mp4", vfr=True), tmp_path)
    assert report["metadata"]["start_s"] == 3
    assert report["samples"][0]["timestamp_s"] == 3
    assert report["samples"][0]["offset_s"] == 0
    assert all(0 < p["end_s"] - p["start_s"] <= .5 for p in report["motion_pairs"])
    assert "nonmonotonic_timestamps" not in report["issues"]


@pytest.mark.parametrize("kind", ["empty", "garbage", "audio"])
def test_invalid_media_does_not_become_execution_failure(tmp_path, kind):
    path = tmp_path / "invalid.mp4"
    if kind == "audio":
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", str(path)], check=True)
    else:
        path.write_bytes(b"" if kind == "empty" else b"not-a-video")
    report = analyze(path, tmp_path)
    assert report["status"] == "complete"
    assert report["media_invalid"]
    assert evaluate_policy(report, calibrated()["rules"])["caption"]["decision"] == "exclude"


def test_rotation_matches_ffmpeg_display(tmp_path):
    source = video(tmp_path / "source.mp4")
    rotated = tmp_path / "rotated.mp4"
    help_text = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"],
                               capture_output=True, text=True, check=True).stdout
    # Ubuntu 22.04 的 FFmpeg 4.4 通过流元数据写旋转；新版本提供输入旋转选项。
    if "-display_rotation" in help_text:
        command = ["ffmpeg", "-v", "error", "-display_rotation:v:0", "90", "-i", str(source),
                   "-c", "copy", str(rotated)]
    else:
        command = ["ffmpeg", "-v", "error", "-i", str(source), "-c", "copy",
                   "-metadata:s:v:0", "rotate=90", str(rotated)]
    subprocess.run(command, check=True)
    report = analyze(rotated, tmp_path)
    assert report["metadata"]["width"] == 64
    assert report["metadata"]["height"] == 96
    assert "unsupported_display_matrix" not in report["issues"]
    assert report["metadata"]["display"]["rotation_ccw_deg"] == 90


def test_corruption_in_middle_is_found_by_full_decode(tmp_path):
    source = video(tmp_path / "source.mp4", frames=100)
    fast = tmp_path / "corrupt.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-c", "copy", "-movflags", "+faststart", str(fast)], check=True)
    data = bytearray(fast.read_bytes())
    start = len(data) // 2
    data[start:start + 300] = b"\xff" * 300
    fast.write_bytes(data)
    report = analyze(fast, tmp_path)
    assert report["media_invalid"] or report["issues"] or report["status"] == "error"
    assert evaluate_policy(report, calibrated()["rules"])["caption"]["decision"] != "pass"


def test_duplicate_cache_and_rules_change_and_gate(tmp_path):
    folder, output = tmp_path / "input", tmp_path / "output"
    source = video(folder / "a.mp4")
    shutil.copyfile(source, folder / "b.MP4")
    config = calibrated()
    result = service.run_precheck(input_dir=folder, output=output, config=config)
    assert result["cost"]["analysis_cache_hits"] == 1
    current, reports, _ = snapshot(output)
    assert sorted(r["routes"]["caption"]["decision"] for r in reports) == ["exclude", "pass"]
    entries = service.read_jsonl(current / "accepted.caption.jsonl")
    assert len(entries) == 1
    assert service.verify_admission(entries[0], route="caption", config=config)
    changed = copy.deepcopy(config)
    changed["rules"]["revision"] = "new-threshold"
    changed["rules"]["caption"]["duration_s"] = {"min": 10.}
    result = service.run_precheck(input_dir=folder, output=output, config=changed)
    assert result["cost"]["analysis_cache_hits"] == 2
    assert result["routes"]["caption"]["exclude"] == 2
    with pytest.raises(ValueError):
        service.verify_admission(entries[0], route="caption", config=config)


def test_report_mode_never_publishes_dispatchable_entries(tmp_path):
    source = video(tmp_path / "input" / "a.mp4")
    output = tmp_path / "out"
    service.run_precheck(input_dir=source.parent, output=output, config=calibrated("report"))
    current, _, _ = snapshot(output)
    assert not service.read_jsonl(current / "accepted.caption.jsonl")
    assert len(service.read_jsonl(current / "candidates.caption.jsonl")) == 1
    candidate = service.read_jsonl(current / "candidates.caption.jsonl")[0]
    with pytest.raises(ValueError):
        service.verify_admission(candidate, route="caption", config=calibrated("report"))
    with pytest.raises(ValueError):
        service.verify_admission(candidate, route="caption", config=calibrated("enforce"))


@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_workflow_pending_preserves_decisions_and_tracks_actual_eligibility(tmp_path, mode):
    from ego_pipeline.contracts import digest
    from ego_pipeline.precheck.output import admission_record, publish

    config = validate_settings({"mode": mode})
    states = [("pass", "pass"), ("review", "pass"), ("exclude", "review"),
              ("error", "error"), ("pass", "exclude")]
    reports = []
    for index, (handpose, caption) in enumerate(states):
        source = {"source_id": f"synthetic-{index}", "video_path": str(tmp_path / f"synthetic-{index}.mp4")}
        if handpose != "error":
            source["sha256"] = str(index + 1) * 64
        reports.append({"schema_version": "ego.precheck.v1", "source": source,
                        "analysis": {"metadata": {"duration_s": 1}, "evidence": []},
                        "analysis_dir": str(tmp_path), "analysis_key": "a" * 64,
                        "policy_key": digest(config["rules"]), "rules_revision": config["rules"]["revision"],
                        "report_id": digest(source), "routes": {
                            "handpose": {"decision": handpose, "reasons": ["original-handpose-" + handpose]},
                            "caption": {"decision": caption, "reasons": ["original-caption-" + caption]}}})
    unchanged = copy.deepcopy(reports)
    current = tmp_path / "published"
    summary = publish(current, reports, config, {})
    assert reports == unchanged
    assert json.loads((current / "summary.json").read_text()) == summary
    for route in ("handpose", "caption"):
        candidates = service.read_jsonl(current / f"candidates.{route}.jsonl")
        accepted = service.read_jsonl(current / f"accepted.{route}.jsonl")
        pending = service.read_jsonl(current / f"pending.{route}.jsonl")
        expected_candidates = [admission_record(r, route, current) for r in reports
                               if r["routes"][route]["decision"] == "pass"]
        assert candidates == expected_candidates
        assert accepted == (expected_candidates if mode == "enforce" else [])
        accepted_ids = {row["source_id"] for row in accepted}
        pending_by_id = {row["source_id"]: row for row in pending}
        assert set(pending_by_id) == {r["source"]["source_id"] for r in reports} - accepted_ids
        assert not accepted_ids.intersection(pending_by_id)
        assert summary["routes"][route] == {"pass": 2, "review": 1, "exclude": 1, "error": 1}
        assert summary["workflow"][route] == {"eligible": len(accepted), "pending": len(pending)}
        assert len(accepted) + len(pending) == summary["sources"] == 5
        for report in reports:
            sid = report["source"]["source_id"]
            if sid not in pending_by_id:
                continue
            row, outcome = pending_by_id[sid], report["routes"][route]
            assert row["workflow_status"] == "pending" and row["annotation_eligible"] is False
            assert row["requires_manual_confirmation"] is False
            assert row["mode"] == mode and row["route"] == route
            assert row["decision"] == outcome["decision"] and row["reasons"] == outcome["reasons"]
            assert row["quality_decision"] == outcome
            assert row["source_sha256"] == report["source"].get("sha256")
            assert row["report_id"] == report["report_id"] and row["snapshot"] == str(current)
            assert json.loads(Path(row["report_path"]).read_text()) == report
            with pytest.raises(ValueError):
                service.verify_admission(row, route=route, config=config)
        for state in ("review", "exclude", "error"):
            assert service.read_jsonl(current / f"{state}.{route}.jsonl") == [
                r for r in reports if r["routes"][route]["decision"] == state]
        if mode == "report":
            assert {row["source_id"] for row in candidates}.issubset(pending_by_id)
            assert sum(row["decision"] == "pass" for row in pending) == 2
        else:
            assert all(row["decision"] != "pass" for row in pending)


@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_empty_workflow_has_zero_counts_and_empty_pending_exports(tmp_path, mode):
    from ego_pipeline.precheck.output import publish

    current = tmp_path / "published"
    summary = publish(current, [], validate_settings({"mode": mode}), {})
    assert summary["sources"] == 0
    for route in ("handpose", "caption"):
        assert summary["workflow"][route] == {"eligible": 0, "pending": 0}
        assert service.read_jsonl(current / f"pending.{route}.jsonl") == []
        assert service.read_jsonl(current / f"accepted.{route}.jsonl") == []


@pytest.mark.parametrize("review_kind", [None, "human", "ai"])
def test_review_binds_identity_and_history_and_revokes_old_manifest(tmp_path, review_kind):
    source = video(tmp_path / "input" / "a.mp4")
    output = tmp_path / "out"
    config = settings()
    config["mode"] = "enforce"
    service.run_precheck(input_dir=source.parent, output=output, config=config)
    _, reports, _ = snapshot(output)
    report = reports[0]
    review = {"report_id": report["report_id"], "source_sha256": report["source"]["sha256"],
              "route": "caption", "rules_revision": report["rules_revision"], "decision": "pass",
              "reviewer": "测试员", "evidence": "已核对原片 0–4 秒动作清楚"}
    if review_kind is not None:
        review["review_kind"] = review_kind
    reviews = jsonl(tmp_path / "reviews.jsonl", [review])
    service.import_reviews(output, reviews)
    current, updated, _ = snapshot(output)
    expected_kind = review_kind or "human"
    assert updated[0]["routes"]["caption"]["review"]["review_kind"] == expected_kind
    assert updated[0]["routes"]["caption"]["reasons"] == [
        "ai_review" if expected_kind == "ai" else "manual_review"]
    assert service.reviews_history(output)[0]["review_kind"] == expected_kind
    entry = service.read_jsonl(current / "accepted.caption.jsonl")[0]
    assert service.verify_admission(entry, route="caption", config=config)
    review["decision"] = "exclude"
    jsonl(reviews, [review])
    service.import_reviews(output, reviews)
    assert len(json.loads((output / "reviews.json").read_text())) == 2
    with pytest.raises(ValueError):
        service.verify_admission(entry, route="caption", config=config)
    review["route"], review["decision"] = "handpose", "pass"
    jsonl(reviews, [review])
    with pytest.raises(ValueError, match="不能.*通过"):
        service.import_reviews(output, reviews)


def test_missing_source_and_model_are_errors_not_bad_data(tmp_path):
    manifest = jsonl(tmp_path / "sources.jsonl", [{"video_path": "absent.mp4"}])
    output = tmp_path / "out"
    result = service.run_precheck(manifest=manifest, output=output, config=settings())
    assert result["routes"]["caption"]["error"] == 1
    source = video(tmp_path / "input" / "source.mp4")
    result = service.run_precheck(input_dir=source.parent, output=output,
        config=settings(model_path=str(tmp_path / "missing.task"), model_sha256="0" * 64))
    assert result["routes"]["caption"]["error"] == 1


def test_source_change_invalidates_admission(tmp_path):
    source = video(tmp_path / "input" / "source.mp4")
    output, cfg = tmp_path / "out", calibrated()
    service.run_precheck(input_dir=source.parent, output=output, config=cfg)
    current, _, _ = snapshot(output)
    entry = service.read_jsonl(current / "accepted.caption.jsonl")[0]
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="源文件已变化"):
        service.verify_admission(entry, route="caption", config=cfg)


def test_worker_timeout_is_not_corruption(tmp_path):
    source = video(tmp_path / "input" / "source.mp4")
    result = service.run_precheck(input_dir=source.parent, output=tmp_path / "out", config=settings(timeout_s=.001))
    assert result["routes"]["caption"]["error"] == 1


def test_single_visible_hand_uses_native_roi_pixels(tmp_path, monkeypatch):
    source = video(tmp_path / "source.mp4")

    class FakeDetector:
        mp = SimpleNamespace(__version__="test-only")

        def __init__(self, cfg):
            pass

        def detect(self, rgb):
            return [[SimpleNamespace(x=.3 + .4 * (i % 5) / 4, y=.3 + .4 * (i // 5) / 4) for i in range(21)]]

        def close(self):
            pass

    monkeypatch.setattr(analyzer, "HandDetector", FakeDetector)
    report = analyze(source, tmp_path, model_path="fake.task", model_sha256="0" * 64)
    assert report["metrics"]["hand_visible_ratio"] == 1
    assert report["metrics"]["single_hand_ratio"] == 1
    assert report["metrics"]["two_hands_ratio"] == 0
    assert report["samples"][0]["hands"][0]["native_size_px"][0] >= 38


def test_no_hands_roi_metrics_null_and_uncalibrated_never_pass(tmp_path, monkeypatch):
    class NoHands:
        mp = SimpleNamespace(__version__="fake")

        def __init__(self, cfg):
            pass

        def detect(self, rgb):
            return []

        def close(self):
            pass

    monkeypatch.setattr(analyzer, "HandDetector", NoHands)
    report = analyze(video(tmp_path / "a.mp4"), tmp_path, model_path="fake.task", model_sha256="0" * 64)
    assert report["metrics"]["hand_visible_ratio"] == 0
    assert report["metrics"]["hand_blur_ratio"] is None
    assert all(r["decision"] == "review" for r in evaluate_policy(report, settings()["rules"]).values())


@pytest.mark.parametrize("raw", [
    {"analysis": {"max_samples": True}}, {"analysis": {"max_samples": 1.5}},
    {"analysis": {"burst_seconds": 61}}, {"analysis": {"model_path": "x"}},
    {"rules": {"calibrated": "yes"}}, {"rules": {"caption": {"unknown": {"min": 0}}}},
    {"rules": {"caption": {"black_ratio": {"max": 2}}}},
    {"rules": {"common": {"shake_ratio": {"max": .5}}}},
    {"rules": {"caption": {"duration_s": {"min": float("nan")}}}},
])
def test_invalid_config_rejected(raw):
    with pytest.raises(ValueError):
        validate_settings(raw)


def test_hand_region_dark_even_when_background_bright():
    rgb = np.full((100, 100, 3), 200, np.uint8)
    rgb[25:75, 25:75] = 0
    points = [SimpleNamespace(x=.3 + .4 * (i % 5) / 4, y=.3 + .4 * (i // 5) / 4) for i in range(21)]
    hands = hand_regions(rgb, [points], settings()["analysis"])
    assert hands[0]["dark"] and not hands[0]["usable"]


def test_motion_never_treats_no_texture_as_operation():
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((64, 96), dtype=np.uint8)
    result = motion(image, image, [], [], [96, 64], .2, settings()["analysis"], cv2)
    assert result["tracking_failure"] is True
    assert result["operation_active"] is None
    assert result["freeze"]


def test_duplicate_representative_is_per_route_and_must_pass():
    reports = [{"source": {"source_id": sid, "sha256": "a"}, "report_id": sid,
                "routes": {"handpose": {"decision": h}, "caption": {"decision": c}}}
               for sid, h, c in [("a", "review", "pass"), ("b", "pass", "review"), ("c", "pass", "pass")]]
    deduplicate(reports)
    assert reports[2]["routes"]["handpose"]["duplicate_of"] == "b"
    assert reports[2]["routes"]["caption"]["duplicate_of"] == "a"
    assert reports[0]["routes"]["handpose"]["decision"] == "review"


def test_evaluation_separates_held_from_excluded_and_checks_leakage(tmp_path):
    folder, output = tmp_path / "in", tmp_path / "out"
    video(folder / "a.mp4")
    video(folder / "b.mp4", black=True)
    service.run_precheck(input_dir=folder, output=output, config=settings())
    _, reports, _ = snapshot(output)
    labels = [{"source_id": r["source"]["source_id"], "source_sha256": r["source"]["sha256"],
               "split": "eval", "group_id": r["source"]["source_id"],
               "routes": {route: {"worthwhile": True, "effective_intervals": [[0, 2]]}
                          for route in ("handpose", "caption")}} for r in reports]
    path = jsonl(tmp_path / "labels.jsonl", labels)
    result = evaluate(output, path)
    stats = result["routes"]["caption"]["eval"]
    assert stats["false_exclusion_rate"] == 0
    assert stats["held_effective_rate"] == 1
    assert result["money"]["status"] == "unknown"
    assert result["minimum_pilot_size_met"] is False
    labels[0]["split"] = "tune"
    labels[1]["group_id"] = labels[0]["group_id"]
    jsonl(path, labels)
    with pytest.raises(ValueError, match="不能跨"):
        evaluate(output, path)


def test_cost_requires_complete_actual_evidence_and_keeps_estimates_labelled():
    report = {"routes": {r: {"decision": "exclude"} for r in ("handpose", "caption")}}
    cost = {"currency": "CNY", "basis": "estimated", "overhead": dict.fromkeys(["compute", "read", "review", "scheduling"], 1),
            "downstream": {r: {"amount": 10, "actually_avoided": True, "evidence": "调度账本证据"}
                           for r in ("handpose", "caption", "lite")}}
    result = evaluate_cost([(cost, report)], "enforce")
    assert result["net_saving"] == 26 and result["status"] == "estimated"
    assert evaluate_cost([(cost, report)], "report")["net_saving"] is None
    cost["overhead"].pop("read")
    assert evaluate_cost([(cost, report)], "enforce")["net_saving"] is None


def test_tampered_evidence_invalidates_cache(tmp_path):
    source = video(tmp_path / "input" / "a.mp4")
    output = tmp_path / "out"
    service.run_precheck(input_dir=source.parent, output=output, config=settings())
    _, reports, _ = snapshot(output)
    report = reports[0]
    evidence = Path(report["analysis_dir"]) / report["analysis"]["evidence"][0]["path"]
    evidence.write_bytes(b"corrupted thumbnail")
    result = service.run_precheck(input_dir=source.parent, output=output, config=settings())
    assert result["cost"]["analysis_cache_hits"] == 0


def test_interruption_keeps_completed_cache_without_publishing_partial_batch(tmp_path, monkeypatch):
    folder, output = tmp_path / "input", tmp_path / "out"
    video(folder / "a.mp4")
    video(folder / "b.mp4", black=True)
    original = service.execute_analysis
    calls = []

    def interrupt_second(*args):
        calls.append(args[0])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(service, "execute_analysis", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        service.run_precheck(input_dir=folder, output=output, config=settings())
    assert not (output / "latest.json").exists()
    assert len(list((output / "cache").glob("*/success.json"))) == 1
    monkeypatch.setattr(service, "execute_analysis", original)
    result = service.run_precheck(input_dir=folder, output=output, config=settings())
    assert result["cost"]["analysis_cache_hits"] == 1


def test_modified_source_during_analysis_never_gets_cached(tmp_path, monkeypatch):
    source = video(tmp_path / "input" / "a.mp4")
    output = tmp_path / "out"
    original = service.execute_analysis

    def modify_after_decode(*args):
        value = original(*args)
        source.write_bytes(source.read_bytes() + b"mutation")
        return value

    monkeypatch.setattr(service, "execute_analysis", modify_after_decode)
    result = service.run_precheck(input_dir=source.parent, output=output, config=calibrated())
    assert result["routes"]["caption"]["error"] == 1
    assert not list((output / "cache").glob("*/success.json"))


def test_decoding_timestamp_fault_keeps_full_decode_but_prevents_pass(tmp_path, monkeypatch):
    source = video(tmp_path / "source.mp4")
    with av.open(str(source)) as c:
        frames = list(c.decode(video=0))
    frames[5].pts = frames[4].pts

    class Container:
        streams = [SimpleNamespace(codec_context=SimpleNamespace(thread_count=0))]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, stream):
            return iter(frames)

    monkeypatch.setattr(analyzer.av, "open", lambda *args, **kwargs: Container())
    report = analyze(source, tmp_path)
    assert report["coverage"]["decode"] == "full"
    assert "nonmonotonic_timestamps" in report["issues"]
    assert evaluate_policy(report, calibrated()["rules"])["caption"]["decision"] == "review"


def test_unsupported_display_and_hdr_are_not_silently_normalized():
    display, issues = analyzer.display_info({"sample_aspect_ratio": "1:1", "color_transfer": "smpte2084",
                                           "side_data_list": [{"rotation": 37}]})
    assert display["rotation_ccw_deg"] == 0
    assert "unsupported_rotation" in issues and "hdr_requires_color_validation" in issues


def test_missing_metric_is_not_zero_or_pass(tmp_path):
    report = analyze(video(tmp_path / "source.mp4"), tmp_path)
    rules = calibrated()["rules"]
    rules["caption"] = {"operation_active_ratio": {"min": 0}}
    assert evaluate_policy(report, rules)["caption"]["decision"] == "review"


def test_optical_flow_distinguishes_background_translation_from_hand_motion():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    a = rng.integers(0, 255, (160, 240), dtype=np.uint8)
    b = cv2.warpAffine(a, np.float32([[1, 0, 2], [0, 1, 1]]), (240, 160))
    hand = {"box": [60, 50, 120, 110], "padded_box": [50, 40, 130, 120]}
    result = motion(a, b, [hand], [hand], [240, 160], .2, settings()["analysis"], cv2)
    assert result["tracking_failure"] is False
    assert result["operation_active"] is False


def test_symlink_sources_preserve_aliases(tmp_path):
    source = video(tmp_path / "input" / "a.mp4")
    alias = source.parent / "alias.mp4"
    alias.symlink_to(source)
    sources = service.collect_sources(input_dir=source.parent, output=tmp_path / "out")
    assert len({r["source_id"] for r in sources}) == 2
    assert len({r["video_path"] for r in sources}) == 1
    assert sources[0]["input_path"] != sources[1]["input_path"]


def test_evaluation_output_cannot_overwrite_source_or_ledger(tmp_path):
    source = video(tmp_path / "input" / "a.mp4")
    before = file_digest(source)
    output = tmp_path / "out"
    service.run_precheck(input_dir=source.parent, output=output, config=settings())
    labels = jsonl(tmp_path / "labels.jsonl", [])
    for destination in (source, output / "latest.json", labels):
        with pytest.raises(ValueError, match="不能覆盖"):
            save_evaluation(output, labels, destination)
    assert file_digest(source) == before


@pytest.mark.parametrize("value", ["false", "[]", "0"])
def test_scalar_config_is_not_silently_replaced_with_defaults(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(value)
    with pytest.raises(ValueError):
        load_settings(path)


def test_report_html_escapes_names_and_links_to_existing_evidence(tmp_path):
    from html.parser import HTMLParser
    from urllib.parse import unquote

    source = video(tmp_path / "input" / "<img src=x onerror=alert(1)>.mp4")
    output = tmp_path / "out"
    service.run_precheck(input_dir=source.parent, output=output, config=settings())
    current, _, _ = snapshot(output)
    page = (current / "index.html").read_text()
    assert "<img src=x onerror=alert(1)>" not in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page
    images = []

    class Images(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "img":
                images.append(dict(attrs)["src"])

    Images().feed(page)
    assert images
    assert all((current / unquote(image)).is_file() for image in images)
