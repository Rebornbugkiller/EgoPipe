import numpy as np
import pytest

from ego_pipeline import hand_temporal


def original_windows(times, window_s, order):
    result = []
    span = min(window_s, float(times[-1] - times[0]))
    for value in times:
        lower = max(float(times[0]), min(float(value) - span / 2, float(times[-1]) - span))
        upper = lower + span
        lo = int(np.searchsorted(times, lower - 1e-10, side="left"))
        hi = int(np.searchsorted(times, upper + 1e-10, side="right"))
        centered = times[lo:hi] - value
        scale = max(float(np.max(np.abs(centered))), 1e-12)
        degree = min(order, hi - lo - 1)
        design = np.vander(centered / scale, N=degree + 1, increasing=True)
        result.append((lo, hi, np.linalg.pinv(design)[0]))
    return result


@pytest.mark.parametrize("times", [
    np.arange(1000) / 60,
    1000000 + np.arange(1000) / 59.94,
    np.cumsum(np.random.default_rng(7).uniform(0.008, 0.035, 1000)),
    np.array([0., 0.02]),
    np.array([0., 0.06 - 1e-10, 0.12, 0.18 + 1e-10, 0.24]),
])
def test_cached_coefficients_preserve_exact_original_windows(times):
    for expected, actual in zip(original_windows(times, 0.12, 2),
                                hand_temporal._local_windows(times, 0.12, 2)):
        assert expected[:2] == actual[:2]
        assert expected[2].dtype == actual[2].dtype
        assert expected[2].shape == actual[2].shape
        assert expected[2].tobytes() == actual[2].tobytes()
        assert not actual[2].flags.writeable


def test_regular_timeline_reuses_svd_without_approximating_offsets(monkeypatch):
    calls = []
    original = np.linalg.pinv

    def count(design):
        calls.append(design.copy())
        return original(design)

    monkeypatch.setattr(np.linalg, "pinv", count)
    times = np.arange(2000) / 64  # 精确可表示的时间间隔，内部窗口必须命中。
    windows = hand_temporal._local_windows(times, 0.125, 2)
    assert len(windows) == len(times)
    assert len(calls) < 20


def test_random_vfr_disables_low_hit_cache_after_initial_sample(monkeypatch):
    from collections import OrderedDict

    lookups = []

    class ObservedCache(OrderedDict):
        def get(self, key):
            lookups.append(key)
            return super().get(key)

    monkeypatch.setattr(hand_temporal, "OrderedDict", ObservedCache)
    times = np.cumsum(np.random.default_rng(12).uniform(0.008, 0.035, 2000))
    reference = original_windows(times, 0.12, 2)
    actual = hand_temporal._local_windows(times, 0.12, 2)
    assert len(lookups) == 256
    for before, after in zip(reference, actual):
        assert before[:2] == after[:2]
        assert before[2].tobytes() == after[2].tobytes()


def test_full_track_retains_breaks_missing_frames_and_degenerate_bones(monkeypatch):
    from test_hand_temporal import _track

    rng = np.random.default_rng(13)
    times = np.cumsum(rng.uniform(0.012, 0.025, 130))
    raw = _track(times, angles=np.sin(times * 3), articulation=np.cos(times))
    raw.valid[30:35, 0] = False
    raw.inferred[50:58, 1] = True
    raw.extras["hand_temporal_break_before"] = np.arange(len(times)) == 70
    raw.joints_camera[90, :, 1] = raw.joints_camera[90, :, 0]
    candidate = hand_temporal.filter_hand_track(raw)
    monkeypatch.setattr(hand_temporal, "_local_windows", original_windows)
    reference = hand_temporal.filter_hand_track(raw)
    for field in ("joints_camera", "wrist_rotations_camera", "valid", "inferred", "timestamps_s"):
        assert getattr(candidate, field).tobytes() == getattr(reference, field).tobytes()
    assert candidate.extras.keys() == reference.extras.keys()
    for name in candidate.extras:
        assert candidate.extras[name].tobytes() == reference.extras[name].tobytes()
