"""评测指标本身也要能处理真实时间、断段和旋转跨界，避免假改善。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import HandTrack

SPEC = importlib.util.spec_from_file_location(
    "benchmark_hand_temporal", Path(__file__).resolve().parents[1] / "scripts/benchmark_hand_temporal.py"
)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def make_track(times):
    n = len(times)
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = 1
    joints[..., 0] = np.arange(21) * 0.005
    return HandTrack(
        np.array(times, copy=True), joints, np.tile(np.eye(3), (n, 2, 1, 1)),
        np.ones((n, 2), dtype=bool), np.zeros((n, 2), dtype=bool),
    )


def test_true_pts_linear_residual_is_zero_and_missing_splits():
    track = make_track([0, 0.016, 0.052, 0.077, 0.11, 0.15, 0.2])
    track.valid[3, 0] = False
    track.joints_camera[:, 0, 0] = track.timestamps_s[:, None] * [1, 3, -2]
    segments = benchmark.continuous_segments(track, 0, 0.1)
    assert [ids.tolist() for ids in segments] == [[0, 1, 2], [4, 5, 6]]
    residual = benchmark.vector_residuals(track.timestamps_s, track.joints_camera[:, 0, 0], segments)
    assert len(residual) == 2
    np.testing.assert_allclose(residual, 0, atol=1e-15)


def test_segments_do_not_cross_time_gap_inferred_switch_or_explicit_break():
    track = make_track([0, 0.02, 0.04, 0.2, 0.22, 0.24, 0.26, 0.28])
    track.inferred[4:, 0] = True
    track.extras["hand_temporal_break_before"] = np.array([False] * 6 + [True, False])
    segments = benchmark.continuous_segments(track, 0, 0.1)
    assert [ids.tolist() for ids in segments] == [[0, 1, 2], [3], [4, 5], [6, 7]]
    assert [ids.tolist() for ids in benchmark.continuous_segments(track, 1, 0.1)] == [
        [0, 1, 2], [3, 4, 5], [6, 7]
    ]


def test_rotation_residual_uses_geodesic_across_pi():
    times = np.array([0, 0.017, 0.051, 0.085])
    rotations = Rotation.from_euler("z", (179 + times * 40)[:, None], degrees=True).as_matrix()
    residual = benchmark.rotation_residuals(times, rotations, [np.arange(len(times))])
    np.testing.assert_allclose(residual, 0, atol=1e-12)


def test_low_frequency_delay_has_correct_sign_and_time_scale():
    times = np.arange(600) / 60
    def signal(t):
        return np.column_stack([0.02 * np.sin(2 * np.pi * 0.6 * t), 0.01 * np.cos(2 * np.pi * 1.1 * t), t * 0])
    result = benchmark.low_frequency_motion(times, signal(times), signal(times - 0.05), [np.arange(600)])
    assert result["available"]
    assert result["best_lag_ms"] == pytest.approx(50, abs=1)
    assert not result["lag_at_search_boundary"]
    assert result["candidate_raw_speed_p95_ratio"] == pytest.approx(1, abs=0.04)


def test_empty_and_static_metrics_are_explicitly_unavailable():
    assert benchmark.quantiles(np.array([np.nan, np.inf]))["p95"] is None
    times = np.arange(300) / 60
    values = np.zeros((300, 3))
    assert not benchmark.low_frequency_motion(times, values, values, [np.arange(300)])["available"]
    assert not benchmark.low_frequency_motion(times, values, values, [np.array([0])])["available"]


def test_evaluation_projection_and_bones_are_not_accuracy_claims():
    raw = make_track(np.arange(180) / 60)
    candidate = make_track(raw.timestamps_s)
    candidate.joints_camera[..., 0] += 0.01
    camera = {"fx": 1000, "fy": 1000, "cx": 320, "cy": 240}
    result = benchmark.evaluate(raw, candidate, camera)
    left = result["hands"]["left"]
    assert left["projection_offset_from_raw_px"]["p95"] == pytest.approx(10)
    assert left["bone_length_absolute_change_estimated_mm"]["max"] < 1e-10
    assert left["wrist_displacement_from_raw_estimated_mm"]["p95"] == pytest.approx(10)
    assert all(result["invariants"].values())
    candidate.timestamps_s[1] += 1e-6
    with pytest.raises(ValueError, match="不变量"):
        benchmark.evaluate(raw, candidate, camera)


def test_grid_keeps_independent_full_configs_and_no_fps_change():
    grid = benchmark.default_grid()
    assert len(grid) == 7
    assert {x[0] for x in grid} >= {"local-poly-120ms", "one-euro-2hz"}
    for _, config in grid:
        result = benchmark.validate_temporal_config(config)
        assert result["max_gap_s"] == 0.1
        assert "fps" not in result


def test_projection_loss_cannot_hide_in_nan_quantiles():
    raw = make_track(np.arange(30) / 60)
    candidate = make_track(raw.timestamps_s)
    candidate.joints_camera[10, 0, 4, 2] = -0.1
    result = benchmark.evaluate(raw, candidate, {"fx": 1000, "fy": 1000, "cx": 320, "cy": 240})
    left = result["hands"]["left"]
    assert left["raw_projectable_points"] == 30 * 21
    assert left["candidate_projectable_points"] == 30 * 21 - 1
    assert left["new_nonprojectable_points"] == 1
    assert not result["projection_guard_passed"]
