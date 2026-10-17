"""保护手部失效归因：埋点码表、旧产物降级，以及耦合比值不许被帧数占比冒充。"""

import numpy as np
import pytest

from ego_pipeline.geometry import GeometryError, HandTrack
from ego_pipeline.hand_diagnostics import REASON_LABELS, HandReason, failure_reasons

FPS = 50.0
DT = 1.0 / FPS


def track(n=60, *, reasons=None, counts=None, processed=None, policy="reject",
          error=None, threshold=None, valid=None, step=0.01):
    """构造一条腕点沿 x 匀速前进的轨迹；相邻帧步长恒为 step。"""
    ts = np.arange(n, dtype=float) * DT
    joints = np.zeros((n, 2, 21, 3))
    joints[:, :, 0, 0] = (np.arange(n, dtype=float) * step)[:, None]   # 腕点沿 x 匀速
    extras = {}
    if reasons is not None:
        extras["invalid_reason"] = np.asarray(reasons, dtype=np.int8)
    if counts is not None:
        extras["detection_count"] = np.asarray(counts, dtype=np.int64)
    if processed is not None:
        extras["detector_processed"] = np.asarray(processed, dtype=bool)
    if policy is not None:
        extras["identity_policy"] = np.array(policy)
    if error is not None:
        extras["projection_rmse_px"] = np.asarray(error, dtype=float)
    if threshold is not None:
        extras["max_projection_rmse_px"] = np.array(float(threshold))
    if valid is None:
        valid = np.ones((n, 2), dtype=bool)
    return HandTrack(ts, joints, np.tile(np.eye(3), (n, 2, 1, 1)),
                     np.asarray(valid, dtype=bool), np.zeros((n, 2), dtype=bool),
                     "metric_estimated", None, extras)


def test_instrumented_reasons_are_read_verbatim():
    reasons = np.full((10, 2), HandReason.NONE, dtype=np.int8)
    reasons[3, 0] = HandReason.DETECTOR_AMBIGUOUS
    reasons[4, 1] = HandReason.PROJECTION_RMSE
    got, source = failure_reasons(track(10, reasons=reasons))
    assert source == "instrumented"
    assert got[3, 0] == HandReason.DETECTOR_AMBIGUOUS
    assert got[4, 1] == HandReason.PROJECTION_RMSE
    assert (got[np.delete(np.arange(10), [3, 4])] == HandReason.NONE).all()


def test_selected_code_3_is_valid_so_nonzero_cannot_stand_in_for_invalid():
    # 码 3 表示“同侧多框已选最高分”，该帧仍然有效；~valid 才是唯一权威。
    reasons = np.full((5, 2), HandReason.DETECTOR_AMBIGUOUS_SELECTED, dtype=np.int8)
    got, _ = failure_reasons(track(5, reasons=reasons))
    assert (got == HandReason.DETECTOR_AMBIGUOUS_SELECTED).all()
    assert got.dtype.kind == "i"


@pytest.mark.parametrize("reasons", [
    np.zeros((5, 2), dtype=np.int8) * 0 + 99,          # 码表外的值
    np.zeros((4, 2), dtype=np.int8),                    # 形状不符
])
def test_instrumented_arrays_are_validated(reasons):
    with pytest.raises(GeometryError):
        failure_reasons(track(5, reasons=reasons))


def test_legacy_track_without_instrumentation_is_marked_as_inferred():
    n = 6
    counts = np.zeros((n, 2), dtype=np.int64)
    counts[2, 0] = 2                      # 同侧多框 -> ambiguous
    counts[3, 0] = 0                      # 无框 -> no box
    processed = np.ones((n, 2), dtype=bool)
    valid = np.ones((n, 2), dtype=bool)
    valid[2, 0] = valid[3, 0] = False
    got, source = failure_reasons(track(
        n, counts=counts, processed=processed, valid=valid, policy="reject"))
    assert source == "inferred_from_extras"
    assert got[2, 0] == HandReason.DETECTOR_AMBIGUOUS
    assert got[3, 0] == HandReason.DETECTOR_NO_BOX


def test_legacy_geometry_invalid_stays_unknown_instead_of_guessing():
    # 原始预测存在但没有残差，不能据此断言几何异常；应为未知而不是某个具体码。
    n = 4
    counts = np.ones((n, 2), dtype=np.int64)
    valid = np.ones((n, 2), dtype=bool)
    valid[1, 1] = False
    got, _ = failure_reasons(track(n, counts=counts, valid=valid, policy="reject"))
    assert got[1, 1] == HandReason.UNKNOWN


def test_legacy_rmse_over_threshold_is_attributed_only_when_threshold_known():
    n = 4
    counts = np.ones((n, 2), dtype=np.int64)
    error = np.full((n, 2), 30.0)
    error[0, 0] = 5.0
    valid = np.ones((n, 2), dtype=bool)
    valid[1, 0] = False
    got, _ = failure_reasons(track(n, counts=counts, error=error, valid=valid, threshold=25.0))
    assert got[1, 0] == HandReason.PROJECTION_RMSE
    assert got[2, 0] == HandReason.NONE      # 超阈值但该帧有效，不归因


def test_every_reason_code_has_a_label():
    assert set(REASON_LABELS) == set(range(-1, 7))
    assert REASON_LABELS[HandReason.NONE] == "有效"


def test_coupling_ratios_are_ratios_not_frame_share():
    # 一段匀速轨迹被一个缺口切成两段：边界保留比应接近 1（平滑不改变匀速），
    # 段首跳变应与段内步长同量级。若误用帧数占比，边界占比会远小于 1。
    import analyze_hand_failures as attribution

    n = 40
    valid = np.ones((n, 2), dtype=bool)
    valid[20, :] = False
    built = track(n, valid=valid, reasons=np.where(valid, HandReason.NONE,
                                                   HandReason.DETECTOR_AMBIGUOUS).astype(np.int8))
    segs = attribution.segments(built, 0, "actual")
    assert [len(s) for s in segs] == [20, 19]

    core = [i for s in segs for i in s[3:-3]]
    core_step = attribution._step(built.joints_camera, core, 0)
    assert core_step == pytest.approx(0.01, rel=1e-6)

    edge_ids = [i for s in segs for i in list(s[:3]) + list(s[-3:])]
    # 匀速运动：段内与边界的步长相同，保留比都是 1（平滑后仍为匀速）。
    assert attribution._step(built.joints_camera, edge_ids, 0) == pytest.approx(0.01, rel=1e-6)

    # 段首相邻帧的原始位移就是段内步长，比值应为 1 而不是帧数占比。
    first = float(np.median([np.linalg.norm(built.joints_camera[s[1], 0, 0]
                                            - built.joints_camera[s[0], 0, 0]) for s in segs]))
    assert first / core_step == pytest.approx(1.0, rel=1e-6)


def test_step_ignores_pairs_that_are_not_adjacent_frames():
    # 跨缺口的帧对不能被当成“相邻步长”，否则缺口会被算成一次大位移。
    import analyze_hand_failures as attribution

    n = 30
    built = track(n, step=0.01)
    indices = [0, 1, 2, 20, 21]
    assert attribution._step(built.joints_camera, indices, 0) == pytest.approx(0.01, rel=1e-6)


def test_report_names_the_gates_that_never_fired(tmp_path):
    # 验收要求“明确写出哪几道门是 0”，不能只列非零项让人以为其余都没发生。
    import analyze_hand_failures as attribution

    from ego_pipeline.geometry import save_hand_track

    n = 30
    valid = np.ones((n, 2), dtype=bool)
    valid[10, 0] = False
    reasons = np.where(valid, 0, HandReason.DETECTOR_AMBIGUOUS).astype(np.int8)
    save_hand_track(str(tmp_path / "hands.npz"), track(n, valid=valid, reasons=reasons))

    out = tmp_path / "report"
    import sys
    argv = sys.argv
    try:
        sys.argv = ["analyze_hand_failures.py", "--hands", str(tmp_path / "hands.npz"),
                    "--output", str(out)]
        attribution.main()
    finally:
        sys.argv = argv

    import json
    report = json.loads((out / "hand-failure-attribution.json").read_text())
    assert report["source"] == "instrumented"
    assert report["unresolved_frames"] == 0
    assert report["is_ground_truth"] is False
    # 左手 1 帧 ambiguous，右手全有效
    assert report["failure_reason_histogram"]["left"]["同侧多框，已拒绝"]["frames"] == 1
    assert report["failure_reason_histogram"]["right"]["有效"]["frames"] == n
    assert report["gaps"]["left"]["gap_count"] == 1

    text = (out / "HAND-FAILURE-ATTRIBUTION.md").read_text()
    assert "本样本未触发" in text          # 未触发的门被点名
    assert "is_ground_truth: false" in text
    assert "不是精度或 accuracy" in text    # 措辞纪律


def test_report_penalty_is_zero_when_nothing_is_filled(tmp_path):
    # 未补帧的分段数：inferred 切换不应额外增加分段，penalty 必须为 0。
    import json
    import sys

    import analyze_hand_failures as attribution

    from ego_pipeline.geometry import save_hand_track

    n = 30
    valid = np.ones((n, 2), dtype=bool)
    valid[12, 1] = False
    save_hand_track(str(tmp_path / "hands.npz"), track(
        n, valid=valid, reasons=np.where(valid, 0, HandReason.DETECTOR_AMBIGUOUS).astype(np.int8)))
    out = tmp_path / "report"
    argv = sys.argv
    try:
        sys.argv = ["analyze_hand_failures.py", "--hands", str(tmp_path / "hands.npz"),
                    "--output", str(out)]
        attribution.main()
    finally:
        sys.argv = argv
    report = json.loads((out / "hand-failure-attribution.json").read_text())
    for side in ("left", "right"):
        assert report["segmentation"][side]["inferred_toggle_penalty"] == 0
