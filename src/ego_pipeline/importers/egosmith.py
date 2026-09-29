"""只读导入现有 EgoSmith 结果；不启动检测/HaWoR/SLAM，不修改源项目。

支持已发布 handpose57_v1，以及 hawor_result_v1 + DPVO/Any4D SLAM NPZ。
后者仅在需要展开 MANO 参数时懒加载用户现有 EgoSmith 的 CPU MANO 实现。
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..backends.common import BackendError, quaternion_xyzw_to_matrix, write_json
from ..contracts import file_digest
from ..geometry import CameraTrack, HandTrack, save_camera_track, save_hand_track

POSE_LAYOUT = {
    "camera_world_position": [0, 3],
    "camera_world_rot6": [3, 9],
    "left_wrist_camera_position": [9, 12],
    "left_wrist_camera_rot6": [12, 18],
    "left_fingertips_wrist_local": [18, 33],
    "right_wrist_camera_position": [33, 36],
    "right_wrist_camera_rot6": [36, 42],
    "right_fingertips_wrist_local": [42, 57],
}
SOURCE_ENUM = {"unknown": 0, "raw_det": 1, "interpolated": 2, "bbox_replaced": 3, "quality_filtered": 4}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BackendError(message)


def _times(value: Any, count: int) -> np.ndarray:
    times = np.asarray(value, dtype=np.float64)
    _require(
        times.shape == (count,) and count > 0 and np.isfinite(times).all() and np.all(np.diff(times) > 0),
        "必须提供与全部原始帧一一对应的有限递增 PTS，不能按 FPS 猜测",
    )
    return times


def _rotation6(six: np.ndarray) -> np.ndarray:
    """按源格式前两列恢复第三列；不做正交化来掩盖损坏数据。"""
    return np.stack((six[..., :3], six[..., 3:], np.cross(six[..., :3], six[..., 3:])), axis=-1)


def axis_angle_to_matrix(value: np.ndarray) -> np.ndarray:
    """Rodrigues 公式：轴角向量变旋转矩阵；小角度用连续系数避免除零。"""
    value = np.asarray(value, dtype=np.float64)
    _require(value.shape[-1] == 3 and np.isfinite(value).all(), "MANO 轴角必须为有限三维向量")
    angle = np.linalg.norm(value, axis=-1)
    a = np.sinc(angle / np.pi)
    b = 0.5 * np.sinc(angle / (2 * np.pi)) ** 2
    x, y, z = np.moveaxis(value, -1, 0)
    zero = np.zeros_like(x)
    cross = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(value.shape[:-1] + (3, 3))
    return np.eye(3) + a[..., None, None] * cross + b[..., None, None] * (cross @ cross)


def _bound_publication(directory: Path) -> tuple[dict, dict[str, str]]:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(manifest.get("schema") == "handpose57_v1", "不是支持的 handpose57_v1 发布包")
    files = manifest.get("files", {})
    _require(
        set(files) == {"handpose57.npz", "metadata.json", "validation.json"},
        "57D manifest 必须绑定数据、元数据和验证报告",
    )
    for name, checksum in files.items():
        path = directory / name
        _require(
            path.is_file() and path.resolve().is_relative_to(directory), f"发布文件缺失或越出目录：{name}"
        )
        _require(file_digest(path) == checksum, f"发布文件 SHA256 不匹配：{name}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validation = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
    _require(
        validation.get("schema") == "handpose57_v1" and validation.get("integrity_valid") is True,
        "57D 发布未通过完整性验证；允许完整性合格的 partial，但不导入半写入结果",
    )
    return metadata, {**files, "manifest.json": file_digest(manifest_path)}


def import_handpose57(
    directory: str | Path, *, timestamp_field: str = "source_timestamp_sec", expected_timestamps: Any = None
) -> tuple[CameraTrack, HandTrack]:
    """纯 NumPy 导入，保留真实全部关节和手来源，不从五指尖捏造其余关节。"""
    root = Path(directory).resolve()
    metadata, hashes = _bound_publication(root)
    _require(
        metadata.get("schema") == "handpose57_v1" and metadata.get("pose_layout") == POSE_LAYOUT,
        "57D schema 或列布局不兼容；EgoSmith 的手块是腕9+指尖15",
    )
    _require(
        metadata.get("units") == "meters_model_estimated" and metadata.get("hand_order") == ["left", "right"],
        "未支持的手顺序或尺度单位",
    )
    _require(
        metadata.get("source_enum") == SOURCE_ENUM and metadata.get("infiller_used") is False,
        "当前 handpose57_v1 导入仅支持具有明确观测来源的无 infiller 发布格式",
    )
    _require(
        metadata.get("rotation6_convention") == "matrix first two columns: R00,R10,R20,R01,R11,R21",
        "旋转 6D 定义不兼容",
    )
    _require(
        metadata.get("timestamp_mapping", {}).get("origin") in {"source_pts", "explicit_clip_timestamps"},
        "源 57D 时间轴由 FPS 推导，不能冒充原始 PTS；请先用真实时间戳重新导出",
    )
    _require(
        timestamp_field in {"timestamp_sec", "source_timestamp_sec"},
        "timestamp_field 必须显式选择 clip 或 source PTS",
    )
    with np.load(root / "handpose57.npz", allow_pickle=False) as data:
        poses = np.asarray(data["poses"])
        n = len(poses)
        _require(poses.shape == (n, 57), "poses 形状必须是 T×57")
        times = _times(data[timestamp_field], n)
        clip_times = _times(data["timestamp_sec"], n)
        source_times = _times(data["source_timestamp_sec"], n)
        _require(
            np.allclose(source_times - clip_times, float(metadata["source_start_sec"]), atol=1e-9, rtol=0),
            "clip/source 时间轴偏移不一致",
        )
        if expected_timestamps is not None:
            _require(
                np.array_equal(times, expected_timestamps), "导入 PTS 与任务索引不同，不能暗中平移或重采样"
            )
        camera_valid = np.asarray(data["camera_valid"])
        hand_valid = np.asarray(data["hand_valid"])
        source = np.asarray(data["source"])
        joints_source = np.asarray(data["joints_camera"])
        _require(
            camera_valid.shape == (n,)
            and camera_valid.dtype.kind == "b"
            and hand_valid.shape == (n, 2)
            and hand_valid.dtype.kind == "b",
            "有效标记必须为原始布尔数组",
        )
        _require(joints_source.shape == (2, n, 21, 3), "需要完整的 2×T×21×3 真实关节")
        _require(np.array_equal(data["frame_index"], np.arange(n)), "源结果没有按原始帧顺序完整导出")
        _require(
            source.shape == (n, 2) and np.isin(source, list(SOURCE_ENUM.values())).all(), "source 编码非法"
        )
        _require(np.all(source[hand_valid] == SOURCE_ENUM["raw_det"]), "有效手混入非 raw_det 的预测")
        joints = np.swapaxes(joints_source, 0, 1).astype(np.float64)
        rotations = np.full((n, 2, 3, 3), np.nan)
        for hand, offset in enumerate((9, 33)):
            valid = hand_valid[:, hand]
            _require(
                np.isnan(poses[~valid, offset : offset + 24]).all() and np.isnan(joints[~valid, hand]).all(),
                "无效手必须保留 NaN；不能把零填充当预测",
            )
            rotations[valid, hand] = _rotation6(poses[valid, offset + 3 : offset + 9])
            _require(
                np.allclose(poses[valid, offset : offset + 3], joints[valid, hand, 0], atol=1e-6, rtol=0),
                "源腕点与第 0 关节不一致",
            )
            recovered = np.einsum(
                "nij,nkj->nki",
                rotations[valid, hand],
                poses[valid, offset + 9 : offset + 24].reshape(-1, 5, 3),
            )
            recovered += joints[valid, hand, 0, None]
            _require(
                np.allclose(recovered, joints[valid, hand][:, [4, 8, 12, 16, 20]], atol=2e-5, rtol=0),
                "源腕坐标指尖与相机关节不能互相还原",
            )
        _require(np.isnan(poses[~camera_valid, :9]).all(), "无效相机必须保留 NaN")
        camera_rotations = np.full((n, 3, 3), np.nan)
        camera_rotations[camera_valid] = _rotation6(poses[camera_valid, 3:9])
        common = {
            "egosmith_metadata_json": np.array(json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
            "egosmith_file_hashes_json": np.array(json.dumps(hashes, sort_keys=True)),
            "egosmith_timestamp_field": np.array(timestamp_field),
            "clip_timestamps_s": clip_times,
            "source_timestamps_s": source_times,
        }
        camera = CameraTrack(
            times,
            poses[:, :3].copy(),
            camera_rotations,
            camera_valid.copy(),
            np.zeros(n, dtype=np.int64),
            "metric_estimated",
            None,
            dict(common),
        ).validate()
        hands = HandTrack(
            times,
            joints,
            rotations,
            hand_valid.copy(),
            np.zeros((n, 2), dtype=bool),
            "metric_estimated",
            None,
            {
                **common,
                "egosmith_source": source.copy(),
                "egosmith_track_id": np.asarray(data["track_id"]).copy(),
            },
        ).validate()
    # 活跃导出进程若在读取期间替换发布包，必须拒绝混用两代产物。
    for name, checksum in hashes.items():
        _require(file_digest(root / name) == checksum, f"读取期间源发布发生变化：{name}")
    return camera, hands


def load_egosmith_camera(path: str | Path, timestamps_s: Any) -> CameraTrack:
    with np.load(path, allow_pickle=False) as data:
        traj = np.asarray(data["traj"], dtype=np.float64)
        times = _times(timestamps_s, len(traj))
        _require(
            traj.shape == (len(times), 7) and np.isfinite(traj).all(),
            "SLAM 必须为每个原始帧提供有限的 xyz+xyzw",
        )
        scale = float(np.asarray(data["scale"]).reshape(()))
        _require(np.isfinite(scale) and scale > 0, "Any4D 尺度必须是正有限数，只应用一次")
        mapping = "dense_rows"
        if "tstamp" in data:
            stamps = np.asarray(data["tstamp"]).reshape(-1)
            _require(
                np.isfinite(stamps).all() and np.array_equal(stamps, stamps.astype(np.int64)),
                "SLAM tstamp 必须为整数帧索引",
            )
            ids = stamps.astype(np.int64)
            _require(
                np.all((ids >= 0) & (ids < len(times))) and len(np.unique(ids)) == len(ids),
                "SLAM 帧索引越界或重复",
            )
            if len(ids) == len(times):
                traj = traj[np.argsort(ids)]
                mapping = "dense_tstamp_order"
            else:
                mapping = "dense_rows_with_keyframe_tstamp_metadata"
        norms = np.linalg.norm(traj[:, 3:], axis=1)
        _require(np.all(np.abs(norms - 1) <= 0.01), "SLAM 四元数模长不接近 1")
        extras = {
            "egosmith_slam_sha256": np.array(file_digest(path)),
            "raw_traj_xyz_xyzw": traj.copy(),
            "any4d_scale_applied_once": np.array(scale),
            "frame_mapping": np.array(mapping),
        }
        if "img_focal" in data and "img_center" in data:
            focal = float(data["img_focal"])
            center = np.asarray(data["img_center"]).reshape(2)
            extras["intrinsics_fx_fy_cx_cy"] = np.array([focal, focal, *center])
    return CameraTrack(
        times,
        traj[:, :3] * scale,
        quaternion_xyzw_to_matrix(traj[:, 3:]),
        np.ones(len(times), dtype=bool),
        np.zeros(len(times), dtype=np.int64),
        "metric_estimated",
        None,
        extras,
    ).validate()


class CpuMano:
    """只调用用户现有 EgoSmith MANO wrapper；绝不切换 CUDA 或下载资产。"""

    def __init__(self, repo_path: str | Path):
        self.repo = Path(repo_path).resolve()
        _require(
            (self.repo / "src/lib/pipeline/hands/mano_runtime.py").is_file(),
            "repo_path 不是支持的 EgoSmith 源码目录",
        )
        sys.path.insert(0, str(self.repo / "src"))
        sys.path.insert(0, str(self.repo))
        self.torch = importlib.import_module("torch")
        self.runtime = importlib.import_module("lib.pipeline.hands.mano_runtime")
        _require(
            Path(self.runtime.__file__).resolve().is_relative_to(self.repo),
            "进程已加载另一份 lib；请使用独立 CPU 进程导入",
        )
        self.models = {}

    def __call__(
        self, side: int, trans: np.ndarray, root: np.ndarray, pose: np.ndarray, betas: np.ndarray
    ) -> np.ndarray:
        if side not in self.models:
            cfg = self.runtime.get_mano_cfg(is_right=bool(side))
            model = self.runtime.MANO(**cfg).cpu().eval()
            if side == 0:
                with self.torch.no_grad():
                    model.shapedirs[:, 0, :] *= -1
            self.models[side] = model
        torch = self.torch
        params = {
            "transl": trans,
            "global_orient": axis_angle_to_matrix(root)[:, None],
            "hand_pose": axis_angle_to_matrix(pose.reshape(-1, 15, 3)),
            "betas": betas,
        }
        with torch.inference_mode():
            output = self.models[side](
                **{
                    key: torch.from_numpy(np.asarray(value, dtype=np.float32)).cpu()
                    for key, value in params.items()
                },
                pose2rot=False,
            )
        return output.joints.detach().cpu().numpy()


def import_consolidated(
    result_path: str | Path,
    slam_path: str | Path,
    timestamps_s: Any,
    *,
    repo_path: str | Path | None = None,
    mano_runner: Callable | None = None,
    unknown_provenance: str = "reject",
    batch_size: int = 256,
) -> tuple[CameraTrack, HandTrack]:
    """完整世界 MANO 参数用 CPU 展开，再应用已知逆外参还原相机系。

    该逆变换复用源流水线的几何定义，不把两种米制预测认定为已通过尺度一致性检查。
    """
    _require(
        unknown_provenance in {"reject", "mark_inferred"}, "unknown_provenance 只能为 reject 或 mark_inferred"
    )
    _require(batch_size > 0, "MANO batch_size 必须大于 0")
    result_path, slam_path = Path(result_path), Path(slam_path)
    before = {str(path): file_digest(path) for path in (result_path, slam_path)}
    camera = load_egosmith_camera(slam_path, timestamps_s)
    n = len(camera.timestamps_s)
    with np.load(result_path, allow_pickle=False) as data:
        _require(str(data["schema"]) == "hawor_result_v1", "未知 EgoSmith consolidated schema")
        arrays = {
            key: np.asarray(data[key])
            for key in ("pred_trans", "pred_rot", "pred_hand_pose", "pred_betas", "pred_valid")
        }
        for key, suffix in (
            ("pred_trans", (3,)),
            ("pred_rot", (3,)),
            ("pred_hand_pose", (45,)),
            ("pred_betas", (10,)),
            ("pred_valid", ()),
        ):
            _require(arrays[key].shape == (2, n) + suffix, f"{key} 与完整原始帧数不一致")
        _require(np.isin(arrays["pred_valid"], [0, 1]).all(), "pred_valid 只能包含 0/1")
        valid = arrays["pred_valid"].T.astype(bool)
        provenance = str(data["pose_provenance"]) if "pose_provenance" in data else "unknown"
        if "hand_source_mask" in data:
            source = np.asarray(data["hand_source_mask"])
            _require(
                source.shape == (2, n) and np.isin(source, [0, 1, 2]).all(),
                "hand_source_mask 必须使用 0=缺失/1=motion/2=infiller",
            )
            source = source.T.copy()
            _require(np.array_equal(source > 0, valid), "手来源和 pred_valid 矛盾")
            inferred = source == 2
            unknown = np.zeros_like(valid)
        else:
            _require(
                unknown_provenance == "mark_inferred",
                "旧 result.npz 无逐帧补全来源；默认拒绝。显式 mark_inferred 可保守标记所有有效预测",
            )
            source = np.zeros((n, 2), dtype=np.uint8)
            inferred = valid.copy()
            unknown = valid.copy()
    runner = mano_runner
    if runner is None and valid.any():
        _require(
            repo_path is not None,
            "展开世界 MANO 参数需要现有 EgoSmith repo_path；可直接导入 handpose57 包跳过 MANO",
        )
        runner = CpuMano(repo_path)
    joints_camera = np.full((n, 2, 21, 3), np.nan)
    orientations = np.full((n, 2, 3, 3), np.nan)
    inverse = np.swapaxes(camera.rotations, 1, 2)
    for side in range(2):
        indices = np.flatnonzero(valid[:, side])
        for offset in range(0, len(indices), batch_size):
            selected = indices[offset : offset + batch_size]
            trans, root, pose, betas = [
                arrays[key][side, selected]
                for key in ("pred_trans", "pred_rot", "pred_hand_pose", "pred_betas")
            ]
            _require(
                all(np.isfinite(x).all() for x in (trans, root, pose, betas)),
                "有效帧的 MANO 参数包含非有限值",
            )
            world_joints = np.asarray(runner(side, trans, root, pose, betas), dtype=np.float64)
            _require(world_joints.shape == (len(selected), 21, 3), "CPU MANO 必须返回官方 OpenPose21 关节")
            joints_camera[selected, side] = np.einsum(
                "tij,tkj->tki", inverse[selected], world_joints - camera.positions[selected, None]
            )
            orientations[selected, side] = inverse[selected] @ axis_angle_to_matrix(root)
    extras = {key: np.swapaxes(value, 0, 1) for key, value in arrays.items()}
    extras.update(
        egosmith_source_mask=source,
        provenance_unknown=unknown,
        egosmith_pose_provenance=np.array(provenance),
        egosmith_input_hashes_json=np.array(json.dumps(before, sort_keys=True)),
        source_mask_one_definition=np.array(
            "motion_stage_output; may_include_bbox_interpolation; not_raw_detector_proof"
        ),
    )
    hands = HandTrack(
        camera.timestamps_s.copy(),
        joints_camera,
        orientations,
        valid,
        inferred,
        "metric_estimated",
        None,
        extras,
    ).validate()
    for path, checksum in before.items():
        _require(file_digest(path) == checksum, "转换期间 EgoSmith 源文件发生变化，拒绝提交")
    return camera, hands


def save_import(output_dir: str | Path, camera: CameraTrack, hands: HandTrack) -> dict[str, str]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "camera": str(save_camera_track(output / "camera.npz", camera)),
        "hands": str(save_hand_track(output / "hands.npz", hands)),
    }
    write_json(
        output / "import.json",
        {
            "schema": "ego.egosmith_import.v1",
            "artifacts": paths,
            "frames": len(camera.timestamps_s),
            "camera_valid": int(camera.valid.sum()),
            "hand_valid": hands.valid.sum(axis=0).tolist(),
            "hand_inferred": hands.inferred.sum(axis=0).tolist(),
            "scale_status": "metric_estimated",
            "shared_scale_id": None,
            "note": "复用既有预测，未重新运行模型；共享尺度尚未校验",
        },
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="只读导入 EgoSmith 既有结果到统一相机/手轨迹")
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--handpose57-dir")
    choices.add_argument("--result-npz")
    parser.add_argument("--slam-npz")
    parser.add_argument(
        "--timestamps-json", help="原始时间戳数组，或含 timestamps_s 的视频索引 JSON；不使用 FPS 推测"
    )
    parser.add_argument("--repo-path", help="consolidated 展开 MANO 时使用的现有 EgoSmith 源码目录")
    parser.add_argument(
        "--timestamp-field", choices=["source_timestamp_sec", "timestamp_sec"], default="source_timestamp_sec"
    )
    parser.add_argument("--unknown-provenance", choices=["reject", "mark_inferred"], default="reject")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    source_roots = (
        [Path(args.handpose57_dir).resolve()]
        if args.handpose57_dir
        else [Path(path).resolve().parent for path in (args.result_npz, args.slam_npz) if path]
    )
    if any(output.is_relative_to(source) for source in source_roots):
        parser.error("输出必须使用源发布/源序列目录之外的新目录，避免修改已有 EgoSmith 项目或运行结果")
    times = None
    if args.timestamps_json:
        loaded = json.loads(Path(args.timestamps_json).read_text(encoding="utf-8"))
        times = loaded["timestamps_s"] if isinstance(loaded, dict) else loaded
    if args.handpose57_dir:
        camera, hands = import_handpose57(
            args.handpose57_dir, timestamp_field=args.timestamp_field, expected_timestamps=times
        )
    else:
        if args.slam_npz is None or times is None:
            parser.error("--result-npz 需要 --slam-npz 和 --timestamps-json")
        camera, hands = import_consolidated(
            args.result_npz,
            args.slam_npz,
            times,
            repo_path=args.repo_path,
            unknown_provenance=args.unknown_provenance,
            batch_size=args.batch_size,
        )
    print(json.dumps(save_import(args.output_dir, camera, hands), ensure_ascii=False))


if __name__ == "__main__":
    main()
