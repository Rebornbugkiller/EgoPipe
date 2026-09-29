"""时序处理只消费已有预测，完整会话处理后才导出，原始标签始终可追溯。"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.cli import main
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Task, file_digest, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.geometry import export_57d, load_camera_track, load_hand_track, save_hand_track
from ego_pipeline.hand_temporal import filter_hand_track
from ego_pipeline.operators import OperatorRunner, smooth_hands
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import TaskStore, artifact, write_json


def noisy_demo(tmp_path):
    manifest = generate_demo(tmp_path / "input", seconds=1)
    path = manifest.parent / "hands.npz"
    track = load_hand_track(path)
    track.joints_camera[..., 2] += ((-1.0) ** np.arange(len(track.timestamps_s)))[:, None, None] * 0.01
    save_hand_track(path, track)
    return manifest, path


def test_temporal_disabled_keeps_legacy_export(tmp_path):
    manifest, path = noisy_demo(tmp_path)
    config = load_config()
    assert config["stages"]["hand_temporal"]["enabled"] is False
    config["hand_chunk_frames"] = 11
    root = tmp_path / "run"
    result = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert result["succeeded"] == 1
    exported = result["sessions"]["synthetic-demo"]
    assert "hands_raw" not in exported["artifacts"]
    np.testing.assert_array_equal(
        load_hand_track(artifact(exported, "hands")).joints_camera, load_hand_track(path).joints_camera
    )
    assert not any(r["task"]["stage"] == "hand_temporal" for r in TaskStore(root).records())


def test_temporal_pipeline_full_session_export_cache_and_parameter_invalidation(tmp_path):
    manifest, raw_path = noisy_demo(tmp_path)
    config = load_config()
    config["hand_chunk_frames"] = 11
    config["stages"]["hand_temporal"].update(enabled=True, parameters={"window_s": 0.2})
    root = tmp_path / "run"
    first = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert first["succeeded"] == 1 and first["cached_tasks"] == 0
    exported = first["sessions"]["synthetic-demo"]
    raw = load_hand_track(raw_path)
    filtered = load_hand_track(artifact(exported, "hands"))
    expected = filter_hand_track(raw, {"window_s": 0.2})
    np.testing.assert_allclose(filtered.joints_camera, expected.joints_camera, equal_nan=True)
    np.testing.assert_array_equal(
        load_hand_track(artifact(exported, "hands_raw")).joints_camera, raw.joints_camera
    )
    assert not np.allclose(filtered.joints_camera, raw.joints_camera, equal_nan=True)
    camera = load_camera_track(manifest.parent / "camera.npz")
    with np.load(artifact(exported, "labels"), allow_pickle=False) as labels:
        np.testing.assert_allclose(
            labels["features_57d"], export_57d(camera, filtered)["features_57d"], equal_nan=True
        )
    provenance = json.loads(Path(artifact(exported, "provenance")).read_text())
    assert provenance["exported_hand_variant"] == "filtered"
    assert provenance["hand_temporal"]["timestamps_preserved"]
    temporal_records = [r for r in TaskStore(root).records() if r["task"]["stage"] == "hand_temporal"]
    assert len(temporal_records) == 1
    task = temporal_records[0]["task"]
    assert len(task["inputs"]["hand_paths"]) == 3
    assert set(task["upstream"]) == {"index", "hands_0", "hands_11", "hands_22"}
    assert task["resources"]["gpus"] == 0
    second = run_pipeline(read_sessions(manifest), config, root, progress=lambda _: None)
    assert second["cached_tasks"] == second["task_count"]
    changed = deepcopy(config)
    changed["stages"]["hand_temporal"]["parameters"]["window_s"] = 0.14
    third = run_pipeline(read_sessions(manifest), changed, root, progress=lambda _: None)
    assert third["succeeded"] == 1
    assert third["cached_tasks"] == third["task_count"] - 2  # 只重跑时序处理和导出。


@pytest.mark.parametrize(
    "override",
    [
        {"enabled": "yes"},
        {"backend": "wilor"},
        {"resources": {"gpus": 1}},
        {"parameters": []},
        {"enabled": True, "parameters": {"unknown": 1}},
    ],
)
def test_temporal_config_rejects_invalid_stage(tmp_path, override):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"stages": {"hand_temporal": override}}))
    with pytest.raises(ValueError):
        load_config(config)


def test_temporal_operator_has_no_video_dependency_and_checks_full_pts(tmp_path, monkeypatch):
    manifest, path = noisy_demo(tmp_path)
    index_path = tmp_path / "index.json"
    track = load_hand_track(path)
    write_json(index_path, {"timestamps_s": track.timestamps_s.tolist()})
    runner = OperatorRunner(str(tmp_path / "run"), load_config())
    monkeypatch.setattr(runner, "_request", lambda *_: pytest.fail("不应搬运视频或请求模型"))
    task = Task(
        "existing",
        "hand_temporal",
        {"session": {"session_id": "existing"}, "hand_paths": [str(path)], "index_path": str(index_path)},
        {"backend": "temporal", "parameters": {}},
    )
    result = runner.run(task.to_dict())
    assert result["status"] == "succeeded"
    bad_index = tmp_path / "bad-index.json"
    write_json(bad_index, {"timestamps_s": track.timestamps_s[:-1].tolist()})
    bad_task = Task("existing", "hand_temporal", {**task.inputs, "index_path": str(bad_index)}, task.config)
    result = runner.run(bad_task.to_dict())
    assert result["status"] == "failed" and "完整时间轴" in result["error"]
    assert TaskStore(tmp_path / "run").lookup(bad_task.key) is None


def test_smooth_cli_preserves_raw_exports_filtered_and_refuses_overwrite(tmp_path):
    manifest, raw_path = noisy_demo(tmp_path)
    original_hash = file_digest(raw_path)
    output = tmp_path / "candidate"
    config = tmp_path / "temporal.yaml"
    config.write_text("method: local_poly\nwindow_s: 0.2\n")
    argv = [
        "smooth-hands",
        "--hands",
        str(raw_path),
        "--output",
        str(output),
        "--config",
        str(config),
        "--camera",
        str(manifest.parent / "camera.npz"),
    ]
    assert main(argv) == 0
    assert file_digest(raw_path) == original_hash == file_digest(output / "hands_raw.npz")
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["status"] == "succeeded"
    assert provenance["parameters"]["window_s"] == 0.2
    assert provenance["filter_cpu_seconds"] >= 0
    for name, digest in provenance["output_sha256"].items():
        assert file_digest(output / name) == digest
    assert (output / "labels.parquet").is_file()
    assert not (output / ".partial").exists()
    saved_hash = file_digest(output / "provenance.json")
    assert main(argv) == 1
    assert file_digest(output / "provenance.json") == saved_hash


def test_smooth_error_cleans_uncommitted_result_and_keeps_source(tmp_path, monkeypatch):
    manifest, raw_path = noisy_demo(tmp_path)
    original_hash = file_digest(raw_path)

    def fail(*args, **kwargs):
        raise OSError("模拟写出失败")

    monkeypatch.setattr("ego_pipeline.operators.write_57d_parquet", fail)
    output = tmp_path / "candidate"
    with pytest.raises(OSError, match="写出失败"):
        smooth_hands(raw_path, output, camera_path=manifest.parent / "camera.npz")
    assert not output.exists()
    assert file_digest(raw_path) == original_hash


def test_smooth_rejects_camera_pts_mismatch_without_output(tmp_path):
    manifest, raw_path = noisy_demo(tmp_path)
    # 合法但不同的完整手时间轴，不可静默插值到相机上。
    track = load_hand_track(raw_path)
    track.timestamps_s += 1e-7
    save_hand_track(raw_path, track)
    output = tmp_path / "candidate"
    with pytest.raises(ValueError, match="时间轴不一致"):
        smooth_hands(raw_path, output, camera_path=manifest.parent / "camera.npz")
    assert not output.exists()


def test_smooth_cli_rejects_non_object_config(tmp_path):
    _, raw_path = noisy_demo(tmp_path)
    config = tmp_path / "bad.yaml"
    config.write_text("[1, 2]\n")
    output = tmp_path / "candidate"
    assert (
        main(["smooth-hands", "--hands", str(raw_path), "--output", str(output), "--config", str(config)])
        == 1
    )
    assert not output.exists()
