"""对照视频不能通过掉帧/错轴制造平滑效果。"""

import importlib.util
from pathlib import Path

import av
import numpy as np
import pytest

from ego_pipeline.contracts import file_digest
from ego_pipeline.demo import generate_demo
from ego_pipeline.geometry import load_hand_track, save_hand_track
from ego_pipeline.hand_temporal import filter_hand_track

spec = importlib.util.spec_from_file_location(
    "render_hand_comparison", Path(__file__).parents[1] / "scripts" / "render_hand_comparison.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_comparison_preserves_selected_source_pts_and_rejects_overwrite(tmp_path):
    source = tmp_path / "source"
    generate_demo(source, seconds=1, fps=30)
    filtered = tmp_path / "filtered.npz"
    save_hand_track(filtered, filter_hand_track(load_hand_track(source / "hands.npz")))
    output = tmp_path / "comparison.mp4"
    args = (source / "synthetic.mp4", source / "hands.npz", filtered, source / "calibration.json", output)
    report = comparison.render_comparison(*args, start_s=0.2, end_s=0.4)
    assert report["frame_count"] == 6
    assert report["source_first_pts_s"] == 0.2
    assert report["output_pts_max_error_s"] < 1e-8
    assert len(report["input_sha256"]) == 4
    with pytest.raises(ValueError, match="覆盖"):
        comparison.render_comparison(*args)


def test_comparison_rejects_misaligned_predictions(tmp_path):
    source = tmp_path / "source"
    generate_demo(source, seconds=1, fps=30)
    track = load_hand_track(source / "hands.npz")
    track.timestamps_s += 0.001
    filtered = save_hand_track(tmp_path / "filtered.npz", track)
    with pytest.raises(ValueError, match="时间轴"):
        comparison.render_comparison(source / "synthetic.mp4", source / "hands.npz", filtered,
                                     source / "calibration.json", tmp_path / "bad.mp4")
    assert not (tmp_path / "bad.mp4").exists()


def _absolute_source_labels_and_preview(tmp_path):
    source = tmp_path / "source"
    generate_demo(source, seconds=1, fps=30)
    raw = load_hand_track(source / "hands.npz")
    preview_times = raw.timestamps_s.copy()
    raw.timestamps_s += 1234.5
    raw_path = save_hand_track(tmp_path / "absolute-raw.npz", raw)
    filtered_path = save_hand_track(tmp_path / "absolute-filtered.npz", filter_hand_track(raw))
    mapping = tmp_path / "preview_mapping.npz"
    np.savez(mapping, source_timestamps_s=raw.timestamps_s, preview_timestamps_s=preview_times)
    arguments = (source / "synthetic.mp4", raw_path, filtered_path,
                 source / "calibration.json", tmp_path / "comparison.mp4")
    return arguments, mapping, raw.timestamps_s.copy(), preview_times


def test_comparison_explicit_map_connects_absolute_source_pts_without_rewriting_labels(tmp_path):
    args, mapping, source_times, preview_times = _absolute_source_labels_and_preview(tmp_path)
    original = {path: file_digest(path) for path in (*args[:4], mapping)}
    report = comparison.render_comparison(*args, timestamp_map=mapping, end_s=.2)
    assert report["frame_count"] == 6
    assert report["source_first_pts_s"] == source_times[0]
    assert report["preview_first_pts_s"] == preview_times[0]
    assert report["timestamp_mapping"]["source_minus_preview_first_pts_s"] == 1234.5
    assert report["timestamp_mapping"]["sha256"] == original[mapping]
    assert report["timestamp_mapping"]["frame_count"] == 30
    assert report["timestamp_mapping"]["relative_pts_max_error_s"] < 2e-6
    assert report["timestamp_mapping"]["decoded_preview_pts_max_error_s"] < 1e-9
    assert report["output_pts_max_error_s"] < 1e-8
    assert len(report["input_sha256"]) == 5
    for path, digest in original.items():
        assert file_digest(path) == digest
    np.testing.assert_array_equal(load_hand_track(args[1]).timestamps_s, source_times)
    np.testing.assert_array_equal(load_hand_track(args[2]).timestamps_s, source_times)


@pytest.mark.parametrize("fault", ["source_changed", "nonlinear_preview", "missing_frame", "wrong_preview_offset"])
def test_comparison_map_cannot_hide_changed_source_time_dropped_frames_or_preview_mismatch(tmp_path, fault):
    args, mapping, source_times, preview_times = _absolute_source_labels_and_preview(tmp_path)
    if fault == "source_changed":
        source_times[10:] += .001
    elif fault == "nonlinear_preview":
        preview_times[10:] += .001
    elif fault == "missing_frame":
        source_times, preview_times = np.delete(source_times, 10), np.delete(preview_times, 10)
    else:
        # 恒定偏移没有改相对间隔，也必须和实际解码预览逐帧核对。
        preview_times += 1
    np.savez(mapping, source_timestamps_s=source_times, preview_timestamps_s=preview_times)
    with pytest.raises(ValueError, match="时间映射|PTS"):
        comparison.render_comparison(*args, timestamp_map=mapping, end_s=.2)
    assert not args[-1].exists()


def test_comparison_map_checks_entire_preview_even_when_only_rendering_its_start(tmp_path):
    args, mapping, _, _ = _absolute_source_labels_and_preview(tmp_path)
    truncated = tmp_path / "truncated-preview.mp4"
    with av.open(str(args[0])) as decoded, av.open(str(truncated), "w") as encoded:
        stream = decoded.streams.video[0]
        target = encoded.add_stream("libx264", rate=stream.average_rate)
        target.width, target.height, target.pix_fmt = stream.width, stream.height, "yuv420p"
        target.time_base = target.codec_context.time_base = stream.time_base
        for i, frame in enumerate(decoded.decode(stream)):
            if i == 28:
                break
            for packet in target.encode(frame):
                encoded.mux(packet)
        for packet in target.encode():
            encoded.mux(packet)
    with pytest.raises(ValueError, match="视频结束"):
        comparison.render_comparison(truncated, *args[1:], timestamp_map=mapping, end_s=.2)
    assert not args[-1].exists()
