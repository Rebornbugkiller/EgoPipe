import copy

import pytest

from ego_pipeline.media import VideoError
from ego_pipeline.video_segments import (
    bisect_video_segment,
    hand_frame_ranges,
    plan_video_segments,
    segment_index,
)


def index(times, end):
    return {"video_path": "/source.mp4", "timestamps_s": times, "frame_count": len(times),
            "start_s": times[0], "end_s": end, "duration_s": end - times[0], "fps": 30}


def test_nonzero_vfr_segments_cover_every_frame_and_keep_short_tail():
    source = index([10.0, 10.1, 45.0, 129.9, 130.1, 200.0, 250.1, 250.2], 250.4)
    original = copy.deepcopy(source)
    segments = plan_video_segments(source)
    assert [s["source_frame_range"] for s in segments] == [[0, 4], [4, 6], [6, 8]]
    assert [s["start_s"] for s in segments] == [10.0, 130.1, 250.1]
    assert segments[-1]["duration_s"] == pytest.approx(0.3)
    assert [i for s in segments for i in range(s["frame_start"], s["frame_end"])] == list(range(8))
    assert source == original


def test_hard_duration_limit_uses_existing_frame_boundary():
    source = index([5.0, 100.0, 306.0, 400.0], 420.0)
    segments = plan_video_segments(source)
    assert segments[0]["frame_end"] == 1
    assert all(s["duration_s"] <= 300 for s in segments)
    with pytest.raises(VideoError, match="单帧持续时间"):
        plan_video_segments(index([5.0, 306.0], 307.0))
    with pytest.raises(VideoError, match="单帧持续时间"):
        plan_video_segments(index([5.0], 306.0))


def test_segment_index_uses_local_frames_source_pts_and_absolute_provenance():
    source = index([100.0, 110.0, 120.0, 135.0, 149.0], 150.0)
    source["source_frame_range"] = [500, 505]
    source["full_timestamps_s"] = [99.0] + source["timestamps_s"]
    segment = plan_video_segments(source, target_s=30)[1]
    clip = segment_index(source, segment)
    assert clip["timestamps_s"] == [135.0, 149.0]
    assert clip["source_frame_range"] == [503, 505]
    assert (clip["frame_start"], clip["frame_end"]) == (0, 2)
    assert (clip["start_s"], clip["end_s"], clip["duration_s"]) == (135.0, 150.0, 15.0)
    assert clip["source_video_path"] == "/source.mp4"
    assert "full_timestamps_s" not in clip
    nested = segment_index(clip, plan_video_segments(clip, target_s=10)[1])
    assert nested["source_frame_range"] == [504, 505]
    assert nested["timestamps_s"] == [149.0]


def test_hand_chunks_follow_pts_instead_of_nominal_fps_and_keep_tail():
    source = index([200.0, 204.0, 214.9, 215.1, 216.0, 230.0, 230.2], 230.3)
    assert hand_frame_ranges(source) == [(0, 3), (3, 6), (6, 7)]
    assert hand_frame_ranges(index([9.0], 9.01)) == [(0, 1)]


def test_retry_bisects_source_time_and_stops_at_depth_two():
    source = index([20.0, 20.1, 21.0, 79.0, 80.0, 139.0], 140.0)
    parent = plan_video_segments(source)[0]
    children = bisect_video_segment(source, parent)
    assert [c["source_frame_range"] for c in children] == [[0, 4], [4, 6]]
    assert [c["segment_id"] for c in children] == ["segment_000000.0", "segment_000000.1"]
    assert all(c["parent_segment_id"] == parent["segment_id"] for c in children)
    grandchildren = bisect_video_segment(source, children[0])
    assert all(c["retry_depth"] == 2 for c in grandchildren)
    assert all(bisect_video_segment(source, c) == [] for c in grandchildren)
    one = index([20.0], 21.0)
    assert bisect_video_segment(one, plan_video_segments(one)[0]) == []


def test_segment_index_clips_motion_report_without_embedded_source_array():
    source = index(list(range(10, 51)), 51)
    source["motion_precheck"] = {"intervals": [
        {"frame_start": 0, "frame_end": 30, "start_s": 10, "end_s": 40, "state": "static_candidate"},
        {"frame_start": 30, "frame_end": 41, "start_s": 40, "end_s": 51, "state": "keep"},
    ], "counts": {"static_candidate": 30, "keep": 11, "uncertain": 0}}
    clip = segment_index(source, plan_video_segments(source, target_s=20)[1])
    assert [(r["frame_start"], r["frame_end"]) for r in clip["motion_precheck"]["intervals"]] == [(0, 10), (10, 20)]
    assert clip["motion_precheck"]["intervals"][0]["source_frame_range"] == [20, 30]
    assert clip["motion_precheck"]["counts"] == {"static_candidate": 0, "keep": 10, "uncertain": 10}
    assert source["motion_precheck"]["intervals"][0]["frame_start"] == 0


@pytest.mark.parametrize("updates", [
    {"frame_count": 3}, {"timestamps_s": [10.0, 10.0]}, {"end_s": 11.0},
    {"source_frame_range": [2, 3]}, {"source_frame_range": [True, 3]},
    {"timestamps_s": [True, 11.0]}, {"timestamps_s": "10,11"},
])
def test_invalid_index_is_rejected(updates):
    source = index([10.0, 11.0], 12.0)
    source.update(updates)
    with pytest.raises((ValueError, VideoError)):
        plan_video_segments(source)


@pytest.mark.parametrize("kwargs", [{"target_s": 0}, {"target_s": True}, {"max_s": float("inf")},
                                        {"target_s": 301}, {"max_s": -1}])
def test_invalid_segment_parameters(kwargs):
    with pytest.raises(ValueError):
        plan_video_segments(index([10.0, 11.0], 12.0), **kwargs)


def test_invalid_segment_range_or_retry_depth_is_rejected():
    source = index([10.0, 11.0], 12.0)
    for segment in ({"frame_start": 0, "frame_end": 3}, {"frame_start": True, "frame_end": 2},
                    {"frame_start": 0, "frame_end": 0},
                    {"frame_start": 0, "frame_end": 2, "source_frame_range": [1, 3]}):
        with pytest.raises(VideoError):
            segment_index(source, segment)
    parent = plan_video_segments(source)[0]
    with pytest.raises(ValueError):
        bisect_video_segment(source, {**parent, "retry_depth": True})
    with pytest.raises(ValueError):
        bisect_video_segment(source, parent, max_depth=-1)
    with pytest.raises(ValueError):
        bisect_video_segment(source, parent, max_depth=3)
    with pytest.raises(ValueError):
        hand_frame_ranges(source, window_s=0)
