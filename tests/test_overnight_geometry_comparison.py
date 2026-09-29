"""同源配对、已提交产物、非有限值与不泄露源路径。"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "compare_overnight_geometry",
    Path(__file__).resolve().parents[1] / "scripts/compare_overnight_geometry.py",
)
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def commit(
    root,
    sid="private-session",
    fingerprint="same-content",
    values=None,
    status="succeeded",
    frames=2,
    elapsed=1,
):
    key = hashlib.sha256(sid.encode()).hexdigest()
    task_dir = root / "tasks" / key[:2] / key
    output = task_dir / "attempts/a1/output"
    output.mkdir(parents=True)
    artifact = output / "hands.npz"
    np.savez_compressed(
        artifact,
        timestamps_s=np.array([0.0, 1 / 60]),
        valid=np.array([[True, False], [True, True]]),
        **{"extra/raw_joints_canonical": np.array([np.nan, 1.0]) if values is None else values},
        joints_camera=np.array([np.nan, 2.0]),
        **{"extra/private": np.array("/private/source/video.mp4")},
    )
    record = {
        "task_key": key,
        "attempt_id": "a1",
        "status": status,
        "elapsed_s": elapsed,
        "task": {
            "session_id": sid,
            "stage": "hands",
            "inputs": {
                "frame_start": 0,
                "frame_end": frames,
                "session": {"video_path": "/private/source/video.mp4"},
                "fingerprints": {"video_path": fingerprint},
            },
        },
        "artifacts": {
            "hands": {
                "path": str(artifact),
                "size_bytes": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        },
    }
    write_json(output.parent / "state.json", record)
    if status == "succeeded":
        write_json(task_dir / "success.json", record)
    return record, task_dir, artifact


def test_nan_and_infinity_masks_are_separate_from_finite_error():
    result = compare.compare_array(
        np.array([np.nan, np.inf, 3, np.nan, 5.0]),
        np.array([np.nan, -np.inf, 3.0001, 4, np.nan]),
        chunk_elements=2,
    )
    assert result["unequal_elements"] == 4
    assert result["nan_mask_mismatches"] == 2
    assert result["nonfinite_mask_mismatches"] == 2
    assert result["jointly_finite_elements"] == 1
    assert result["max_abs_difference"] == pytest.approx(0.0001)
    assert result["exact_equal_pairs"] == 0


def test_committed_state_wins_over_stale_running_and_report_is_aggregate(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    record, task_dir, _ = commit(baseline)
    write_json(task_dir / "attempts/a1/state.json", {**record, "status": "running"})
    commit(candidate, values=np.array([np.nan, 1.00001]))
    result = compare.build_comparison(baseline, candidate)
    assert result["baseline_ledger"]["hands"]["attempts_succeeded"] == 1
    assert result["baseline_ledger"]["hands"].get("attempts_running", 0) == 0
    assert result["stages"]["hands"]["compared_task_pairs"] == 1
    raw = result["fields"]["hands_raw_prediction:extra/raw_joints_canonical"]
    assert raw["max_abs_difference"] == pytest.approx(0.00001)
    assert result["fields"]["hands_calibrated_geometry:joints_camera"]["exact_equal_pairs"] == 1
    assert result["fields"]["hands_timeline_and_masks:timestamps_s"]["exact_equal_pairs"] == 1
    output = json.dumps(result) + compare.markdown(result)
    assert "/private/source" not in output
    assert "private-session" not in output


def test_matching_session_with_different_content_is_not_compared(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    commit(baseline)
    commit(candidate, fingerprint="different-content")
    result = compare.build_comparison(baseline, candidate)
    assert result["stages"]["hands"]["unverified_or_different_source_pairs"] == 1
    assert not result["fields"]


def test_running_candidate_is_unfinished_and_not_a_failure(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    commit(baseline)
    commit(candidate, status="running")
    result = compare.build_comparison(baseline, candidate)
    assert result["candidate_ledger"]["hands"]["attempts_running"] == 1
    assert result["candidate_ledger"]["hands"].get("attempts_failed", 0) == 0
    assert result["stages"]["hands"]["baseline_only_successes"] == 1


def test_artifact_checksum_mismatch_prevents_comparison(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    commit(baseline)
    _, _, artifact = commit(candidate)
    data = bytearray(artifact.read_bytes())
    data[-1] ^= 1
    artifact.write_bytes(data)
    result = compare.build_comparison(baseline, candidate)
    assert result["stages"]["hands"]["artifact_validation_or_read_errors"] == 1
    assert not result["fields"]


def test_shape_and_dtype_mismatch_are_not_called_exact():
    shape = compare.compare_array(np.ones((2, 3)), np.ones((3, 2)))
    assert shape["shape_mismatch_pairs"] == 1
    assert shape["compared_elements"] == 0
    dtype = compare.compare_array(np.ones(3, dtype=np.float32), np.ones(3, dtype=np.float64))
    assert dtype["dtype_mismatch_pairs"] == 1
    assert dtype["unequal_elements"] == 0
    assert dtype["exact_equal_pairs"] == 0


def test_paired_timing_keeps_full_blocks_and_tails_separate(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for root, full_elapsed, tail_elapsed in ((baseline, 600, 30), (candidate, 250, 20)):
        commit(root, sid="full", frames=3600, elapsed=full_elapsed)
        commit(root, sid="tail", frames=40, elapsed=tail_elapsed)
    result = compare.build_comparison(baseline, candidate)
    timing = result["paired_hands_worker_seconds"]
    assert timing["all"]["pairs"] == 2
    assert timing["all"]["baseline_sum"] == 630
    assert timing["all"]["candidate_sum"] == 270
    assert timing["full_3600_frames"]["baseline_sum_div_candidate_sum"] == 2.4
    assert timing["short_tail_under3600"]["baseline_sum_div_candidate_sum"] == 1.5


def test_calibration_and_camera_fields_remain_separate(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_json(a, {"camera": {"fx": 100, "cx": 40}, "private": "/source/a"})
    write_json(b, {"camera": {"fx": 101, "cx": 40}, "private": "/source/b"})
    fields, exact = compare.compare_files("calibration", a, b)
    assert not exact
    assert fields["calibration:camera.fx"]["max_abs_difference"] == 1
    assert "/source/" not in json.dumps(fields)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, positions=np.array([0.0, 2.0]), valid=np.array([True]))
    np.savez(b, positions=np.array([0.0, 2.1]), valid=np.array([True]))
    fields, exact = compare.compare_files("camera", a, b)
    assert not exact
    assert fields["camera:positions"]["max_abs_difference"] == pytest.approx(0.1)
