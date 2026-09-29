"""对照视频不能通过掉帧/错轴制造平滑效果。"""

import importlib.util
from pathlib import Path

import pytest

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
