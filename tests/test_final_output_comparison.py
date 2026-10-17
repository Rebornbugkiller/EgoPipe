"""最终产物审计只读成功提交；区分模型变化和导出不一致。"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.contracts import Task, file_digest
from ego_pipeline.geometry import (
    CameraTrack,
    HandTrack,
    export_57d,
    save_camera_track,
    save_hand_track,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "final_output_compare", Path(__file__).parents[1] / "scripts/compare_throughput_final_outputs.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def commit(root, task, payloads, stamp):
    attempt = "attempt-" + task.key[:8]
    directory = root / "tasks" / task.key[:2] / task.key
    output = directory / "attempts" / attempt / "output"
    output.mkdir(parents=True)
    artifacts = {}
    for name, value in payloads.items():
        if isinstance(value, CameraTrack):
            path = save_camera_track(output / f"{name}.npz", value)
        elif isinstance(value, HandTrack):
            path = save_hand_track(output / f"{name}.npz", value)
        elif name == "labels":
            path = output / "labels.npz"
            np.savez_compressed(path, **value)
        else:
            path = output / f"{name}.json"
            write_json(path, value)
        artifacts[name] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_digest(path)}
    row = {
        "task_key": task.key, "attempt_id": attempt, "task": task.to_dict(), "status": "succeeded",
        "started_at": stamp, "finished_at": stamp + 1, "elapsed_s": 1, "artifacts": artifacts,
    }
    write_json(directory / "success.json", row)
    write_json(output.parent / "state.json", row)
    return row


def fixture_export(root, content=0, *, offset=0, session="PRIVATE-SESSION"):
    """源视频不存在；若审计偷偷读取视频，正常测试就会失败。"""
    fingerprint = hashlib.sha256(f"PRIVATE-CONTENT-{content}".encode()).hexdigest()
    inputs = {"fingerprints": {"video_path": fingerprint},
              "session": {"video_path": "/PRIVATE-SOURCE/DO-NOT-READ.mp4"}}
    n, fps = 4, 30
    times = np.arange(n, dtype=np.float64) / fps
    camera = CameraTrack(times, np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)),
                         np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64))
    joints = np.ones((n, 2, 21, 3)) + offset
    hands = HandTrack(times, joints, np.tile(np.eye(3), (n, 2, 1, 1)),
                      np.ones((n, 2), dtype=bool), np.zeros((n, 2), dtype=bool),
                      extras={"hand_temporal_applied": np.array(True),
                              "hand_temporal_segment_ids": np.zeros((n, 2), dtype=np.int64)})
    index = {"timestamps_s": times.tolist(), "frame_count": n, "duration_s": n / fps,
             "width": 1920, "height": 1080, "fps": fps}
    configs = {"hand_temporal": {"enabled": True}}
    records, keys, paths = {}, {}, {}
    for number, stage in enumerate(("index", "calibration", "camera", "hands", "hand_temporal")):
        upstream = {} if stage == "index" else {"index": keys["index"]}
        if stage in {"camera", "hands"}:
            upstream["calibration"] = keys["calibration"]
        if stage == "hand_temporal":
            upstream["hands"] = keys["hands"]
        extra = {"frame_start": 0, "frame_end": n} if stage == "hands" else {}
        task = Task(session, stage, {**inputs, **extra}, configs.get(stage, {}), upstream=upstream)
        payload = {
            "index": {"index": index}, "calibration": {"calibration": {"width": 1920}},
            "camera": {"camera": camera}, "hands": {"hands": hands},
            "hand_temporal": {"hands": hands, "provenance": {"enabled": True}},
        }[stage]
        row = commit(root, task, payload, 100 + number * 3)
        keys[stage], records[stage] = task.key, row
        paths[stage] = next(iter(row["artifacts"].values()))["path"]
    task = Task(session, "export", {
        **inputs, "index_path": paths["index"], "calibration_path": paths["calibration"],
        "camera_path": paths["camera"], "hand_paths": [paths["hands"]],
        "hand_temporal_path": paths["hand_temporal"],
        "hand_temporal_provenance_path": records["hand_temporal"]["artifacts"]["provenance"]["path"],
    }, configs, upstream=keys)
    records["export"] = commit(root, task, {"labels": export_57d(camera, hands)}, 130)
    return records, fingerprint


def rewrite_labels(root, row, change):
    """重新签入有问题的数组，使测试越过hash检查后检验真实映射。"""
    info = row["artifacts"]["labels"]
    path = Path(info["path"])
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    change(arrays)
    np.savez_compressed(path, **arrays)
    info.update(size_bytes=path.stat().st_size, sha256=file_digest(path))
    write_json(root / "tasks" / row["task_key"][:2] / row["task_key"] / "success.json", row)


def test_two_candidate_nodes_pair_by_content_and_rebuild_without_leaking_identity(tmp_path):
    baseline, first, second = (tmp_path / name for name in ("old", "node-a", "node-b"))
    _, fingerprint = fixture_export(baseline)
    fixture_export(baseline, 1, session="PRIVATE-SECOND")
    fixture_export(first, session="DIFFERENT-NAME")
    fixture_export(second, 1)
    result = audit.build_summary(baseline, [first, second])
    assert result["integrity_ok"]
    assert result["comparison"]["counts"]["paired_content_exports"] == 2
    assert result["comparison"]["counts"]["labels_exact_pairs"] == 2
    assert result["comparison"]["counts"]["temporal_exact_pairs"] == 2
    for side in ("baseline", "candidate"):
        assert result[side]["counts"]["reconstruction_exact_exports"] == 2
        assert result[side]["counts"]["index_timeline_exact_exports"] == 2
        assert not result[side]["rejected"]
    rendered = json.dumps(result) + audit.markdown(result)
    for secret in (fingerprint, str(tmp_path), "PRIVATE-", "DIFFERENT-NAME"):
        assert secret not in rendered


def test_different_fingerprints_are_not_paired_even_with_identical_arrays(tmp_path):
    baseline, candidate = tmp_path / "old", tmp_path / "new"
    fixture_export(baseline)
    fixture_export(candidate, 1)
    result = audit.build_summary(baseline, [candidate])
    assert not result["integrity_ok"]
    counts = result["comparison"]["counts"]
    assert counts["paired_content_exports"] == 0
    assert counts["baseline_only_exports"] == counts["candidate_only_exports"] == 1


def test_corrupt_raw_upstream_hash_rejects_even_intact_final_and_temporal(tmp_path):
    baseline, candidate = tmp_path / "old", tmp_path / "new"
    fixture_export(baseline)
    records, _ = fixture_export(candidate)
    path = Path(records["hands"]["artifacts"]["hands"]["path"])
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    result = audit.build_summary(baseline, [candidate])
    assert not result["integrity_ok"]
    assert result["candidate"]["rejected"] == {"artifact_hash_mismatch": 1}
    assert result["comparison"]["counts"]["paired_content_exports"] == 0


@pytest.mark.parametrize("missing", [False, True])
def test_valid_hash_does_not_hide_broken_export_mapping_or_missing_world_mask(tmp_path, missing):
    baseline, candidate = tmp_path / "old", tmp_path / "new"
    fixture_export(baseline)
    records, _ = fixture_export(candidate)

    def change(arrays):
        if missing:
            del arrays["world_valid"]
        else:
            arrays["features_57d"][0, 24] += 0.25

    rewrite_labels(candidate, records["export"], change)
    result = audit.build_summary(baseline, [candidate])
    assert not result["integrity_ok"]
    assert not result["candidate"]["rejected"]
    assert result["candidate"]["counts"]["reconstruction_mismatched_exports"] == 1
    assert result["comparison"]["counts"]["temporal_exact_pairs"] == 1
    assert result["comparison"]["counts"]["labels_exact_pairs"] == 0
    if missing:
        assert result["candidate"]["reconstruction_fields"]["world_valid"]["missing_candidate_pairs"] == 1
    else:
        assert result["candidate"]["reconstruction_fields"]["features_57d"]["max_abs_difference"] == 0.25


def test_changed_model_output_with_correct_export_is_not_reported_as_corruption(tmp_path):
    baseline, candidate = tmp_path / "old", tmp_path / "new"
    fixture_export(baseline)
    fixture_export(candidate, offset=0.5)
    result = audit.build_summary(baseline, [candidate])
    assert result["integrity_ok"]
    assert result["candidate"]["counts"]["reconstruction_exact_exports"] == 1
    assert result["comparison"]["counts"]["temporal_exact_pairs"] == 0
    assert result["comparison"]["counts"]["labels_exact_pairs"] == 0
    assert result["comparison"]["temporal_fields"]["joints_camera"]["max_abs_difference"] == 0.5


def test_duplicate_content_across_nodes_is_ambiguous_not_silently_double_counted(tmp_path):
    baseline, first, second = (tmp_path / name for name in ("old", "node-a", "node-b"))
    fixture_export(baseline)
    fixture_export(first)
    fixture_export(second)
    result = audit.build_summary(baseline, [first, second])
    assert not result["integrity_ok"]
    assert result["candidate"]["counts"]["ambiguous_content_identities"] == 1
    assert result["candidate"]["rejected"] == {"ambiguous_content_exports": 2}
    assert result["comparison"]["counts"]["paired_content_exports"] == 0
