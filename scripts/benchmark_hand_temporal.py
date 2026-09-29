"""在既有真实手预测上比较时序后处理；所有误差量都是代理，不是真值精度。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import (
    FINGERTIP_INDICES,
    HandTrack,
    load_camera_track,
    load_hand_track,
    save_hand_track,
)
from ego_pipeline.hand_temporal import PARENTS, VERSION, filter_hand_track, validate_temporal_config


def quantiles(values: np.ndarray) -> dict[str, int | float | None]:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    result: dict[str, int | float | None] = {"count": len(values)}
    for key, percentile in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
        result[key] = float(np.percentile(values, percentile)) if len(values) else None
    return result


def continuous_segments(track: HandTrack, hand: int, max_gap_s: float) -> list[np.ndarray]:
    """仅取相邻有效帧；明确断段、inferred 切换、时间缺口都不能跨过。"""
    valid = np.flatnonzero(track.valid[:, hand])
    if not len(valid):
        return []
    breaks = np.asarray(track.extras.get("hand_temporal_break_before", np.zeros_like(track.valid)))
    if breaks.ndim == 2:
        breaks = breaks[:, hand]
    restart = (
        (np.diff(valid) != 1)
        | (np.diff(track.timestamps_s[valid]) > max_gap_s)
        | (track.inferred[valid[1:], hand] != track.inferred[valid[:-1], hand])
        | breaks[valid[1:]]
    )
    return np.split(valid, np.flatnonzero(restart) + 1)


def vector_residuals(times: np.ndarray, values: np.ndarray, segments: list[np.ndarray]) -> np.ndarray:
    residuals = []
    for ids in segments:
        if len(ids) < 3:
            continue
        t = times[ids]
        x = values[ids]
        w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
        w = w.reshape((-1,) + (1,) * (x.ndim - 1))
        residuals.append(np.linalg.norm(x[1:-1] - (1 - w) * x[:-2] - w * x[2:], axis=-1).ravel())
    return np.concatenate(residuals) if residuals else np.empty(0)


def rotation_residuals(times: np.ndarray, matrices: np.ndarray, segments: list[np.ndarray]) -> np.ndarray:
    """用前后帧的最短测地旋转插值，比较中间帧；输出角度。"""
    residuals = []
    for ids in segments:
        if len(ids) < 3:
            continue
        t, r = times[ids], matrices[ids]
        w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
        relative = np.swapaxes(r[:-2], -1, -2) @ r[2:]
        prediction = r[:-2] @ Rotation.from_rotvec(
            Rotation.from_matrix(relative).as_rotvec() * w[:, None]
        ).as_matrix()
        residuals.append(np.degrees(Rotation.from_matrix(
            np.swapaxes(prediction, -1, -2) @ r[1:-1]
        ).magnitude()))
    return np.concatenate(residuals) if residuals else np.empty(0)


def project(joints: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    uv = np.full(joints.shape[:-1] + (2,), np.nan)
    good = np.isfinite(joints).all(axis=-1) & (joints[..., 2] > 1e-8)
    uv[good] = joints[good, :2] / joints[good, 2:]
    uv *= np.array([camera["fx"], camera["fy"]])
    uv += np.array([camera["cx"], camera["cy"]])
    return uv


def _speed(times: np.ndarray, values: np.ndarray, segments: list[np.ndarray]) -> np.ndarray:
    speeds = []
    for ids in segments:
        if len(ids) < 2:
            continue
        speeds.append(np.linalg.norm(np.diff(values[ids], axis=0), axis=-1) / np.diff(times[ids]))
    return np.concatenate(speeds) if speeds else np.empty(0)


def low_frequency_motion(
    times: np.ndarray,
    raw: np.ndarray,
    candidate: np.ndarray,
    segments: list[np.ndarray],
    *,
    cutoff_hz: float = 3.0,
    max_lag_s: float = 0.2,
) -> dict[str, Any]:
    """真实 PTS 段内重采样后统一低通；正 lag 表示候选比 raw 晚。"""
    pair_dt = [np.diff(times[ids]) for ids in segments if len(ids) >= 2]
    if not pair_dt:
        return {"available": False, "reason": "没有相邻有效帧"}
    step = float(np.median(np.concatenate(pair_dt)))
    if 1 / step <= 2 * cutoff_hz:
        return {"available": False, "reason": "帧率不足以比较 3Hz 低频运动"}
    span = int(np.ceil(max_lag_s / step))
    lags = np.arange(-span, span + 1)
    error = np.zeros(len(lags))
    energy = 0.0
    samples = 0
    raw_speeds, candidate_speeds = [], []
    used_segments = 0
    sos = butter(2, cutoff_hz, fs=1 / step, output="sos")
    trim = max(span, int(np.ceil(0.3 / step)))
    for ids in segments:
        t = times[ids]
        if len(ids) < 4 or t[-1] - t[0] < 1.5:
            continue
        grid = np.arange(t[0], t[-1] + step * 1e-6, step)
        if len(grid) <= 2 * trim + 5:
            continue
        a = np.column_stack([np.interp(grid, t, raw[ids, axis]) for axis in range(3)])
        b = np.column_stack([np.interp(grid, t, candidate[ids, axis]) for axis in range(3)])
        a, b = sosfiltfilt(sos, a, axis=0), sosfiltfilt(sos, b, axis=0)
        center = np.arange(trim, len(grid) - trim)
        reference = a[center]
        for i, lag in enumerate(lags):
            error[i] += float(np.sum((b[center + lag] - reference) ** 2))
        energy += float(np.sum((reference - reference.mean(axis=0)) ** 2))
        samples += len(center)
        used_segments += 1
        raw_speeds.append(np.linalg.norm(np.diff(a[center], axis=0), axis=-1) / step)
        candidate_speeds.append(np.linalg.norm(np.diff(b[center], axis=0), axis=-1) / step)
    if not samples or energy < 1e-15:
        return {"available": False, "reason": "连续段不足或低频运动能量接近零"}
    raw_q = quantiles(np.concatenate(raw_speeds) * 1000)
    candidate_q = quantiles(np.concatenate(candidate_speeds) * 1000)
    best = int(np.argmin(error))
    return {
        "available": True,
        "cutoff_hz": cutoff_hz,
        "resample_interval_ms": step * 1000,
        "used_segments": used_segments,
        "sample_count": samples,
        "best_lag_ms": float(lags[best] * step * 1000),
        "lag_at_search_boundary": bool(best in (0, len(lags) - 1)),
        "lag_sign": "positive means candidate follows raw later",
        "lag_scan_ms": (lags * step * 1000).tolist(),
        "normalized_squared_difference": (error / energy).tolist(),
        "raw_speed_estimated_mm_s": raw_q,
        "candidate_speed_estimated_mm_s": candidate_q,
        "candidate_raw_speed_p95_ratio": float(candidate_q["p95"] / raw_q["p95"]),
        "candidate_raw_speed_max_ratio": float(candidate_q["max"] / raw_q["max"]),
        "limitation": "相对已有 raw 的低频运动代理，raw 含噪声；没有动作真值或人工接触标注",
    }


def evaluate(raw: HandTrack, candidate: HandTrack, camera: dict[str, Any], max_gap_s: float = 0.1) -> dict:
    raw.validate()
    candidate.validate()
    invariants = {
        "timestamps_equal": bool(np.array_equal(raw.timestamps_s, candidate.timestamps_s)),
        "valid_equal": bool(np.array_equal(raw.valid, candidate.valid)),
        "inferred_equal": bool(np.array_equal(raw.inferred, candidate.inferred)),
        "scale_status_equal": raw.scale_status == candidate.scale_status,
        "scale_id_equal": raw.scale_id == candidate.scale_id,
        "raw_extras_preserved": all(
            key in candidate.extras and np.array_equal(value, candidate.extras[key], equal_nan=True)
            if value.dtype.kind in "fci" else key in candidate.extras and np.array_equal(value, candidate.extras[key])
            for key, value in raw.extras.items()
        ),
    }
    if not all(invariants.values()):
        raise ValueError(f"候选破坏了评测所需的不变量: {invariants}")
    raw_local = np.einsum(
        "thki,thij->thkj", raw.joints_camera - raw.joints_camera[:, :, :1], raw.wrist_rotations_camera
    )
    local = np.einsum(
        "thki,thij->thkj", candidate.joints_camera - candidate.joints_camera[:, :, :1],
        candidate.wrist_rotations_camera,
    )
    raw_lengths = np.linalg.norm(raw.joints_camera[:, :, 1:] - raw.joints_camera[:, :, PARENTS[1:]], axis=-1)
    lengths = np.linalg.norm(
        candidate.joints_camera[:, :, 1:] - candidate.joints_camera[:, :, PARENTS[1:]], axis=-1
    )
    uv = project(candidate.joints_camera, camera)
    raw_uv = project(raw.joints_camera, camera)
    result = {"invariants": invariants, "hands": {}}
    for hand, side in enumerate(("left", "right")):
        segments = continuous_segments(raw, hand, max_gap_s)
        v = raw.valid[:, hand]
        times = raw.timestamps_s
        wrist = candidate.joints_camera[:, hand, 0]
        residuals = {
            "wrist_translation_residual_estimated_mm": quantiles(vector_residuals(times, wrist, segments) * 1000),
            "wrist_rotation_residual_degrees": quantiles(rotation_residuals(
                times, candidate.wrist_rotations_camera[:, hand], segments
            )),
            "local_fingertip_residual_estimated_mm": quantiles(vector_residuals(
                times, local[:, hand, FINGERTIP_INDICES], segments
            ) * 1000),
        }
        offset = np.linalg.norm(uv[:, hand] - raw_uv[:, hand], axis=-1)
        result["hands"][side] = {
            "valid_frames": int(v.sum()),
            "inferred_frames": int(candidate.inferred[:, hand].sum()),
            "segment_count": len(segments),
            **residuals,
            "projection_offset_from_raw_px": quantiles(offset[v]),
            "fingertip_projection_offset_from_raw_px": quantiles(offset[v][:, FINGERTIP_INDICES]),
            "finite_projection_points": int(np.isfinite(offset[v]).sum()),
            "raw_projectable_points": int(np.isfinite(raw_uv[v, hand]).all(axis=-1).sum()),
            "candidate_projectable_points": int(np.isfinite(uv[v, hand]).all(axis=-1).sum()),
            "new_nonprojectable_points": int(np.count_nonzero(
                np.isfinite(raw_uv[v, hand]).all(axis=-1) & ~np.isfinite(uv[v, hand]).all(axis=-1)
            )),
            "depth_fallback_hand_frames": int(np.asarray(candidate.extras.get(
                "hand_temporal_depth_fallback", np.zeros_like(candidate.valid)
            ))[:, hand].sum()),
            "wrist_displacement_from_raw_estimated_mm": quantiles(np.linalg.norm(
                wrist[v] - raw.joints_camera[v, hand, 0], axis=-1
            ) * 1000),
            "local_fingertip_displacement_from_raw_estimated_mm": quantiles(np.linalg.norm(
                local[v, hand][:, FINGERTIP_INDICES] - raw_local[v, hand][:, FINGERTIP_INDICES], axis=-1
            ) * 1000),
            "bone_length_absolute_change_estimated_mm": quantiles(np.abs(lengths[v, hand] - raw_lengths[v, hand]) * 1000),
            "adjacent_wrist_speed_estimated_mm_s": quantiles(_speed(times, wrist, segments) * 1000),
            "low_frequency_motion": low_frequency_motion(
                times, raw.joints_camera[:, hand, 0], wrist, segments
            ),
        }
    result["projection_guard_passed"] = all(
        item["new_nonprojectable_points"] == 0 for item in result["hands"].values()
    )
    return result


def default_grid() -> list[tuple[str, dict[str, Any]]]:
    candidates = [
        (f"local-poly-{round(window * 1000):03d}ms", {"method": "local_poly", "window_s": window})
        for window in (0.10, 0.12, 0.16, 0.20)
    ]
    candidates.extend((f"one-euro-{cutoff}hz", {
        "method": "one_euro",
        "translation": {"min_cutoff": cutoff, "beta": 5.0},
        "rotation": {"min_cutoff": cutoff, "beta": 0.5},
        "articulation": {"min_cutoff": cutoff, "beta": 0.5},
        "derivative_cutoff": 1.0,
    }) for cutoff in (1, 2, 4))
    return candidates


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(value: float | None, digits: int = 3) -> str:
    return "无" if value is None else f"{value:.{digits}f}"


def write_summary(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# 同帧率手部时序处理：单样例比较", "",
        f"本次只复用已有 {report['frame_count']} 帧预测；中位原帧率 {report['median_fps']:.4f}fps，"
        f"时间跨度 {report['duration_s']:.3f} 秒。没有运行 GPU 模型，没有降帧，没有改内参。",
        "", "腕位置、腕旋转、腕系指尖分开统计。下表是三帧按真实 PTS 插值的残差 P95，"
        "真实加速度也会贡献残差；数字下降只能表示更平稳，不能证明更准。长度是模型估计米制换算成毫米。",
        "", "|候选|滤波墙钟秒|CPU秒|腕残差 左/右 mm|腕旋转残差 左/右 °|局部指尖残差 左/右 mm|全部关键点投影偏移 P95 左/右 px|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    entries = [{"name": "raw", "wall_seconds": 0, "cpu_seconds": 0, "evaluation": report["raw"]}, *report["candidates"]]
    for entry in entries:
        hands = entry["evaluation"]["hands"]
        def pair(key):
            return " / ".join(_fmt(hands[h][key]["p95"]) for h in ("left", "right"))
        lines.append(
            f"|{entry['name']}|{entry['wall_seconds']:.3f}|{entry['cpu_seconds']:.3f}|"
            f"{pair('wrist_translation_residual_estimated_mm')}|{pair('wrist_rotation_residual_degrees')}|"
            f"{pair('local_fingertip_residual_estimated_mm')}|{pair('projection_offset_from_raw_px')}|"
        )
    lines += ["", "|候选|低频腕运动相对 raw 滞后 左/右 ms|低频腕速度 P95 比值 左/右|低频腕速度最大值比值 左/右|",
              "|---|---:|---:|---:|"]
    for entry in report["candidates"]:
        motion = [entry["evaluation"]["hands"][h]["low_frequency_motion"] for h in ("left", "right")]
        def pair_motion(key):
            return " / ".join(_fmt(m.get(key), 3) for m in motion)
        lines.append(f"|{entry['name']}|{pair_motion('best_lag_ms')}|"
                     f"{pair_motion('candidate_raw_speed_p95_ratio')}|{pair_motion('candidate_raw_speed_max_ratio')}|")
    bone_max = max(
        entry["evaluation"]["hands"][side]["bone_length_absolute_change_estimated_mm"]["max"] or 0
        for entry in report["candidates"] for side in ("left", "right")
    )
    lines += [
        "", f"所有候选保持 PTS、valid、inferred、尺度声明、已有 raw extras 不变。有效骨长相对 raw 的最大变化为 {bone_max:.3g} 估计毫米（浮点舍入量级）。",
        "逐帧骨长保留不等于完整 MANO 解剖约束；本轮没有重新求解 MANO，也没有验证关节角或手物接触。",
        "深度过冲会整手回退 raw，并在 hand_temporal_depth_fallback 中标记；各候选新增不可投影点、回退帧数均单列在 metrics.json。",
        "滤波耗时为本机单次测量，仅含 filter_hand_track 调用；不含读写、评测、视频渲染或模型推理，不能直接作为生产吞吐。",
        "", "滞后扫描：每个连续段内按真实 PTS 重采样，以相同 3Hz、二阶、零相位低通提取低频腕运动，"
        "在 ±200ms 范围扫描；正数表示候选比 raw 晚。每端剔除至少 300ms；只统计至少 1.5s 的连续段。"
        "扫描步长等于原 PTS 中位间隔，0ms 不表示绝对零延迟。速度峰值也受 raw 噪声影响，不能替代接触时刻人工标注。",
        "", "### 使用边界", "",
        "- 输入和全部候选沿用同一份固定内参。投影偏移只表示与 raw 的改动幅度，不是图像关键点真值误差。",
        "- 不跨缺失、inferred 切换、明确断段或超过 100ms 的时间缺口；没有补缺失，没有自动发现剪切/身份跳变。",
        "- local_poly 为离线居中短窗，会用到未来帧，不能把它报告成实时零延迟算法；one_euro 为逐帧因果滤波。",
        "- 这里只比较一分钟、单一场景。不能凭这一组指标选出生产全局最优参数，更不能用更小残差直接替代视觉与精度验收。",
        "- 后续需加静止、快速捏取、遮挡再入画、双手交叉、30fps/VFR 和剪切场景，检查轮廓贴合、动作峰值和接触时刻。",
        "", "每个候选目录保存 hands.npz 与完整 config.json；metrics.json 保存 P50/P95/P99、滞后曲线、校验和、耗时及不变量。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(hands_path: Path, calibration_path: Path, output: Path, camera_path: Path | None = None) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("评测输出目录必须为空，避免覆盖已有候选")
    raw = load_hand_track(hands_path)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))["camera"]
    if calibration.get("distortion_model", "pinhole") != "pinhole" or calibration.get("distortion"):
        raise ValueError("本评测投影仅支持无畸变 pinhole 内参")
    if camera_path is not None:
        camera = load_camera_track(camera_path)
        if not np.array_equal(raw.timestamps_s, camera.timestamps_s):
            raise ValueError("相机和手的时间轴不一致")
    fingerprints = {"hands": _sha(hands_path), "calibration": _sha(calibration_path)}
    if camera_path:
        fingerprints["camera"] = _sha(camera_path)
    report = {
        "schema": "ego.hand_temporal_benchmark.v1", "algorithm_version": VERSION,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                    "machine": platform.machine(), "system": platform.system()},
        "code_sha256": {"benchmark": _sha(Path(__file__)),
                        "hand_temporal": _sha(Path(__file__).resolve().parents[1] / "src/ego_pipeline/hand_temporal.py")},
        "source_sha256": fingerprints, "frame_count": len(raw.timestamps_s),
        "duration_s": float(raw.timestamps_s[-1] - raw.timestamps_s[0]),
        "median_fps": float(1 / np.median(np.diff(raw.timestamps_s))),
        "raw": evaluate(raw, raw, calibration), "candidates": [],
        "measurement_scope": "CPU 后处理；不含模型推理，不代表完整流水线吞吐；所有质量量均无真值代理",
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, supplied in default_grid():
        config = validate_temporal_config(supplied)
        start_cpu, start_wall = time.process_time(), time.perf_counter()
        candidate = filter_hand_track(raw, config)
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        target = output / name
        target.mkdir()
        save_hand_track(target / "hands.npz", candidate)
        (target / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        evaluation = evaluate(raw, candidate, calibration, config["max_gap_s"])
        if not evaluation["projection_guard_passed"]:
            raise ValueError(f"{name} 新增不可投影点，不能把剩余点分位数当合格结果")
        report["candidates"].append({
            "name": name, "config": config, "wall_seconds": wall, "cpu_seconds": cpu,
            "hands_sha256": _sha(target / "hands.npz"), "evaluation": evaluation,
        })
        print(json.dumps({"name": name, "wall_seconds": wall, "cpu_seconds": cpu}), flush=True)
    if _sha(hands_path) != fingerprints["hands"]:
        raise ValueError("原始手预测在评测期间发生改变")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    write_summary(report, output / "SUMMARY.md")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_benchmark(args.hands, args.calibration, args.output, args.camera)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
