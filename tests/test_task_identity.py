from dataclasses import replace

import pytest

from ego_pipeline.contracts import ExecutionSpec, Resources, Task, TaskIdentity, digest


def identity(**kwargs):
    return TaskIdentity({"video_path": "a" * 64}, (0, 600), {"precision": "fp32", "threshold": 0.5},
                        {"weights": "b" * 64}, **kwargs)


def test_v1_key_is_unchanged_and_old_dict_roundtrips():
    original = {"session_id": "sample", "stage": "hands", "inputs": {"video_path": "/old/a.mp4"},
                "config": {"threshold": 0.5}, "upstream": {"index": "c" * 64}, "code_version": "old"}
    task = Task.from_dict(original)
    assert task.key == digest(original)
    assert Task.from_dict(task.to_dict()).key == task.key
    assert replace(task, resources=Resources(cpus=4), execution=ExecutionSpec(node_id="other")).key == task.key


def test_v2_key_ignores_node_paths_resources_state_and_roundtrips():
    first = Task("stable-session", "hands", {"video_path": "/node-a/file"}, {"python": "/a/env"},
                 code_version="frozen", key_version=2, logical_identity=identity(),
                 execution=ExecutionSpec(node_id="a", run_dir="/a/run", command=("a",)))
    second = replace(first, inputs={"video_path": "/node-b/file", "finished_at": 2},
                     config={"python": "/b/env"}, resources=Resources(cpus=8),
                     execution=ExecutionSpec(node_id="b", run_dir="/b/run", command=("b",)))
    assert first.key == second.key
    assert Task.from_dict(first.to_dict()) == first
    assert Task.from_dict(first.to_dict()).key == first.key


@pytest.mark.parametrize("field,value", [("source_fingerprints", {"video_path": "b" * 64}),
    ("frame_range", (600, 1200)), ("quality", {"precision": "fp16"}), ("model_versions", {"weights": "c" * 64})])
def test_v2_quality_and_source_change_key(field, value):
    first = Task("s", "hands", {}, {}, key_version=2, logical_identity=identity())
    assert replace(first, logical_identity=replace(first.logical_identity, **{field: value})).key != first.key
    assert replace(first, upstream={"calibration": "d" * 64}).key != first.key
    assert replace(first, code_version="new").key != first.key


def test_v2_requires_explicit_valid_identity():
    with pytest.raises(ValueError, match="logical_identity"):
        Task("s", "hands", {}, {}, key_version=2)
    with pytest.raises(ValueError, match="仅适用于"):
        Task("s", "hands", {}, {}, logical_identity=identity())
    with pytest.raises(ValueError, match="SHA256"):
        TaskIdentity({"video_path": "/path"})
    with pytest.raises(ValueError, match="frame_range"):
        TaskIdentity({"video_path": "a" * 64}, (1, 1))


@pytest.mark.parametrize('field,old_value,new_value', [
    ('decoder_threads', 0, 4), ('feed_crop_batches', 1, 2), ('decoder_flush_on_close', False, True),
    ('crop_identity_candidate', False, True)])
def test_decoder_thread_count_changes_execution_only_in_v2(field, old_value, new_value):
    from ego_pipeline.task_identity import semantic_config

    baseline = {"precision": "fp32", "threshold": 0.5, field: old_value}
    candidate = {**baseline, field: new_value}
    assert semantic_config(baseline) == semantic_config(candidate)
    first = Task("s", "hands", {}, baseline, key_version=2,
                 logical_identity=replace(identity(), quality=semantic_config(baseline)))
    second = replace(first, config=candidate,
                     logical_identity=replace(identity(), quality=semantic_config(candidate)))
    assert first.key == second.key
    old = Task("s", "hands", {}, baseline)
    assert old.key != replace(old, config=candidate).key
