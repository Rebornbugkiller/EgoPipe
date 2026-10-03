import json
from collections import Counter

import numpy as np
import pytest

from ego_pipeline.backends.common import BackendError, SampleRejected, iter_video_frames, timeline
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.long_video import project_captions
from ego_pipeline.media import index_video, iter_frames
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.review import create_review
from ego_pipeline.store import artifact
from ego_pipeline.video_segments import plan_video_segments, segment_index


def settings():
    config = load_config()
    config.update(scheduler="streaming", max_retries=0, retry_backoff_s=0, task_key_version=2)
    config["long_video"].update(enabled=True, target_s=1.3, hand_chunk_s=.3)
    config["stages"]["hand_temporal"]["enabled"] = True
    config["streaming"].update(active_sessions=2)
    return config


def test_shared_source_preparation_virtual_clips_resume_and_provenance(tmp_path, monkeypatch):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=4))
    counts = Counter()
    original = OperatorRunner._execute

    def observed(self, task, output):
        counts[(task.stage, task.config.get("backend"))] += 1
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", observed)
    config = settings()
    first = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert first["succeeded"] == 4 and first["failed"] == first["failed_sources"] == 0
    assert counts[("index", "pyav")] == counts[("calibration", "provided")] == counts[("caption", "imported")] == 1
    assert counts[("index", "virtual")] == 4
    assert first["peak_active_sessions"] <= 2
    rows = sorted(first["sessions"].values(), key=lambda r: r["clip"]["frame_start"])
    indices, times = [], []
    for row in rows:
        with np.load(artifact(row, "labels")) as labels:
            indices.extend(labels["source_frame_indices"])
            times.extend(labels["timestamps_s"])
            assert labels["features_57d"].shape[1] == 57
            assert labels["coordinate_scope"].item() == "independent_clip"
            assert labels["world_origin_frame_indices"][0] == 0
        provenance = json.loads(open(artifact(row, "provenance")).read())
        assert provenance["session"]["clip"] == row["clip"]
        caption = json.loads(open(artifact(row, "captions")).read())
        for segment in caption["segments"]:
            assert row["clip"]["start_s"] <= segment["start_s"] < segment["end_s"] <= row["clip"]["end_s"]
            assert segment["source_action_ids"]
    assert indices == list(range(120))
    assert np.array_equal(times, index_video(sessions[0].video_path)["timestamps_s"])
    assert first["sources"][sessions[0].session_id]["status"] == "succeeded"
    assert first["completed_video_hours"] * 3600 == pytest.approx(4)
    assert len(first["source_preparation"]) == 1
    assert first["source_preparation"][0]["elapsed_s"] >= 0
    assert first["first_clip_latency_s"] <= first["total_wall_s"]
    assert first["tail_after_last_admission_s"] >= 0
    counts.clear()
    config["streaming"]["active_sessions"] = 1
    second = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert second["succeeded"] == 4 and not counts
    assert second["cached_tasks"] == first["task_count"]
    row = rows[1]
    page = create_review(sessions[0].video_path, row["task"]["inputs"]["camera_path"],
        artifact(row, "hands"), row["task"]["inputs"]["calibration_path"], artifact(row, "captions"),
        tmp_path / "review", clip=row["clip"])
    from pathlib import Path
    review = json.loads((Path(page).parent / "review.json").read_text())
    assert review["video_start_s"] == 0 and review["source_start_s"] == row["clip"]["start_s"]
    assert review["frames"][0]["source_frame_index"] == row["clip"]["frame_start"]


def test_capacity_failure_bisects_only_that_clip_and_preserves_failure(tmp_path, monkeypatch):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=4))
    original = OperatorRunner._execute
    failed_ranges = []

    def reject(self, task, output):
        clip = task.inputs["session"].get("clip")
        if task.stage == "camera" and clip["frame_start"] == 0 and clip["retry_depth"] < 2:
            failed_ranges.append((clip["frame_start"], clip["frame_end"]))
            raise SampleRejected("droid_buffer_capacity", "test bounded split")
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", reject)
    result = run_pipeline(sessions, settings(), tmp_path / "run", lambda _: None)
    assert len(failed_ranges) == 2
    assert result["succeeded"] == 6 and result["failed"] == 0
    assert sum(r.get("superseded_by_split", False) for r in result["sessions"].values()) == 2
    assert result["completed_video_hours"] * 3600 == pytest.approx(4)
    assert result["sources"][sessions[0].session_id]["status"] == "succeeded"
    second = run_pipeline(sessions, settings(), tmp_path / "run", lambda _: None)
    assert len(failed_ranges) == 2  # 已确认拒绝不再运行，但仍恢复相同子片段树。
    assert second["succeeded"] == 6


def test_insufficient_keyframes_does_not_split_or_fail_other_clips(tmp_path, monkeypatch):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=4))
    original = OperatorRunner._execute

    def reject(self, task, output):
        if task.stage == "camera" and task.inputs["session"]["clip"]["frame_start"] == 0:
            raise SampleRejected("droid_insufficient_keyframes", "no motion")
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, "_execute", reject)
    result = run_pipeline(sessions, settings(), tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 3 and result["failed"] == 1
    assert len(result["sessions"]) == 4
    assert result["sources"][sessions[0].session_id]["status"] == "partial_success"


def test_virtual_decoding_uses_local_frames_and_original_pixels(tmp_path):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=2))
    path = sessions[0].video_path
    index = index_video(path)
    clip = plan_video_segments(index, target_s=.7)[1]
    sliced = segment_index(index, clip)
    request = {"video_path": path, "timestamps_s": sliced["timestamps_s"],
        "full_timestamps_s": sliced["timestamps_s"], "frame_start": 0, "frame_end": sliced["frame_count"],
        "source_frame_offset": clip["frame_start"]}
    timeline(request, full_sequence=True)
    actual = list(iter_video_frames(request))
    expected = list(iter_frames(path))[clip["frame_start"]:clip["frame_end"]]
    assert [i for i, _ in actual] == list(range(len(expected)))
    for (_, bgr), (_, _, rgb) in zip(actual, expected):
        np.testing.assert_array_equal(bgr, rgb[..., ::-1])
    with pytest.raises(BackendError, match="完整连续视频"):
        timeline({**request, "frame_start": 1, "frame_end": sliced["frame_count"] + 1}, full_sequence=True)


def test_projection_keeps_same_action_identity_across_boundary():
    value = {"segments": [{"start_s": 1., "end_s": 3., "hand": "right", "action": "hold", "object": "cup", "caption": "hold"}]}
    left = project_captions(value, {"source_id": "s", "start_s": 0., "end_s": 2.})["segments"][0]
    right = project_captions(value, {"source_id": "s", "start_s": 2., "end_s": 4.})["segments"][0]
    assert left["source_action_ids"] == right["source_action_ids"]
    assert left["clipped_by_clip"] and right["clipped_by_clip"]


def test_no_admission_is_reported_without_false_success(tmp_path):
    sessions = read_sessions(generate_demo(tmp_path / "input", seconds=1))
    config = settings()
    config["streaming"]["stop_admission_after_s"] = 0
    result = run_pipeline(sessions, config, tmp_path / "run", lambda _: None)
    assert result["succeeded"] == 0 and result["termination_reason"] == "admission_stopped"
    assert result["sources"][sessions[0].session_id]["status"] == "not_started"


@pytest.mark.parametrize("variable", [False, True])
def test_nonzero_pts_bframes_virtual_clips_cover_source_exactly(tmp_path, variable):
    """真实编码：非零起点、B帧和非关键帧切点，片内编号仍从0开始。"""
    from fractions import Fraction

    import av

    path = tmp_path / "offset.mp4"
    pts = 420000 + np.cumsum([0] + ([1000, 2000, 1000] * 15 if variable else [1000] * 45))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=60)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 60000)
        stream.options = {"bf": "2", "g": "20", "sc_threshold": "0", "b_strategy": "0"}
        yy, xx = np.indices((64, 64))
        for number, timestamp in enumerate(pts):
            rgb = np.stack(((xx + number * 13) % 256, (yy + number * 19) % 256,
                            (xx + yy + number * 23) % 256), axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = int(timestamp), stream.time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    index = index_video(path)
    assert index["timestamps_s"][0] == pytest.approx(7)
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context.has_b_frames
        keyframes = {i for i, frame in enumerate(container.decode(video=0)) if frame.key_frame}
    reference = list(iter_frames(path))
    clips = plan_video_segments(index, target_s=.23)
    assert any(clip["frame_start"] not in keyframes for clip in clips)
    covered = []
    for clip in clips:
        local = segment_index(index, clip)
        request = {"video_path": str(path), "source_frame_offset": clip["frame_start"],
                   "frame_start": 0, "frame_end": local["frame_count"],
                   "timestamps_s": local["timestamps_s"], "full_timestamps_s": local["timestamps_s"]}
        timeline(request, full_sequence=True)
        actual = list(iter_video_frames(request, decoder_threads=4))
        assert [i for i, _ in actual] == list(range(local["frame_count"]))
        expected = reference[clip["frame_start"]:clip["frame_end"]]
        for (_, bgr), (_, timestamp, rgb) in zip(actual, expected):
            assert bgr.tobytes() == np.ascontiguousarray(rgb[..., ::-1]).tobytes()
            covered.append(timestamp)
    assert covered == index["timestamps_s"]
