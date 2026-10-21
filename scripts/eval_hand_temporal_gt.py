"""CPU 真值评测；公开缓存和转换后的纯数组必须放在仓库外。

先用 --prepare-stablehand 在已有授权 MANO_RIGHT 的服务器上做一次 CPU
转换。输入和输出都经 SSH 管道传输，不在服务器写文件，不下载 MANO。
正式评分只读 arrays/，不依赖 torch 或 MANO。所有方法使用相同的
raw-detected & GT-valid 帧；这是 observed-only 比较，不是论文补全评测。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import io
import json
import resource
import shlex
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_pipeline.geometry import HandTrack, load_hand_track, save_hand_track
from ego_pipeline.hand_temporal import filter_hand_track

SCHEMA = "ego.hand_temporal_gt.v2"
HUB_REVISION = "48aa5fdc31100fea1155cfef41344fb8fee5b179"
# 21 点腕/拇/食/中/环/小 -> MANO 原始 16 个运动学关节顺序。
MANO16_IN_21 = np.array([0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3])
SOURCES = {
    "dataset": "https://huggingface.co/datasets/huajian-zeng/stablehand-data",
    "metrics": "https://github.com/huajian-zeng/stablehand/blob/main/eval/metrics.py",
    "camera_convention": "https://github.com/huajian-zeng/stablehand/blob/main/data_loaders/tcanon.py",
}


def decode_cached_rotations(value, convention="rows"):
    """HOT3D 行编码、ARCTIC 手部 cols_v109；相机始终单独按行解码。"""
    import numpy as np

    if convention not in ("rows", "cols_v109"):
        raise ValueError(f"unknown cached rotation convention: {convention}")
    value = np.asarray(value, dtype=np.float64)
    a, b = value[:, :3], value[:, 3:]
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    result = np.stack([a, b, np.cross(a, b)], axis=-2)
    if convention == "cols_v109":
        result = np.swapaxes(result, -1, -2)
    result[np.linalg.norm(value, axis=-1) < 1e-8] = np.eye(3)
    return result


def download_stablehand(cache: Path, include_videos: bool = False):
    """只下载公开的固定版研究缓存，镜像下载后核对 LFS SHA-256。"""
    endpoint = "https://hf-mirror.com"
    repo = "huajian-zeng/stablehand-data"
    selected = []
    for dataset in ("hot3d", "arctic"):
        for family in ("clips_gt", "wilor_proposals", *(("rgb",) if include_videos else ())):
            path = f"data/{dataset}/{family}"
            request = f"{endpoint}/api/datasets/{repo}/tree/{HUB_REVISION}/{path}?recursive=false&expand=false&limit=1000"
            with urllib.request.urlopen(request, timeout=30) as response:
                entries = json.load(response)
            files = [entry for entry in entries if entry["type"] == "file"]
            expected = (244 if dataset == "hot3d" else 155) if family != "rgb" else (6 if dataset == "hot3d" else 4)
            if len(files) != expected:
                raise ValueError(f"release file count mismatch: {path}")
            selected.extend(files)
    release = cache / "stablehand-release"

    def download(item):
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe Hub path")
        path = release / relative
        expected = item["lfs"]["oid"]
        if path.exists() and path.stat().st_size == item["size"] and _sha256(path) == expected:
            return item["size"]
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                url = f"{endpoint}/datasets/{repo}/resolve/{HUB_REVISION}/{item['path']}"
                with urllib.request.urlopen(url, timeout=90) as response:
                    payload = response.read()
                if len(payload) != item["size"] or hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("Hub payload hash/size mismatch")
                temporary = path.with_suffix(path.suffix + ".partial")
                temporary.write_bytes(payload)
                temporary.replace(path)
                return len(payload)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        total = sum(pool.map(download, selected))
    minimal = [entry for entry in selected if "/rgb/" not in entry["path"]]
    verification = {"repo_id": repo, "revision": HUB_REVISION, "files": minimal,
                    "bytes": sum(entry["size"] for entry in minimal)}
    (release / "verified-minimal.json").write_text(json.dumps(verification, indent=2) + "\n")
    (cache / "RESEARCH_TERMS.txt").write_text(
        "Research use only. Source datasets and upstream components retain their respective terms.\n"
        + SOURCES["dataset"] + "\nRevision: " + HUB_REVISION + "\n",
    )
    return {"verified_files": len(selected), "verified_bytes": total, "hub_revision": HUB_REVISION,
            "download_endpoint": endpoint, "research_only": True}


def remote_convert_right():
    """独立函数的源码由 SSH -c 执行，stdin/stdout 是 tar，不依赖本仓库。"""
    import contextlib
    import hashlib
    import io
    import json
    import sys
    import tarfile

    import numpy as np
    import smplx
    import torch
    from scipy.spatial.transform import Rotation
    from smplx.vertex_ids import vertex_ids

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with contextlib.redirect_stdout(sys.stderr):
        model = smplx.create(
            sys.argv[1], "mano", use_pca=False, is_rhand=True,
            num_pca_comps=45, flat_hand_mean=True,
        ).cpu().eval()
    joint_map = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    tips = list(vertex_ids["mano"].values())
    with open(sys.argv[1], "rb") as model_file:
        model_sha256 = hashlib.sha256(model_file.read()).hexdigest()

    incoming = tarfile.open(fileobj=sys.stdin.buffer, mode="r|*")
    outgoing = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")
    for member in incoming:
        if not member.isfile() or not member.name.endswith(".npz"):
            continue
        with np.load(io.BytesIO(incoming.extractfile(member).read()), allow_pickle=False) as z:
            data = {key: z[key] for key in z.files}
        n = len(data["timestamps_ns"])
        hand_convention = str(data.get("rot6d_hand_convention", "rows"))
        orient_world = decode_cached_rotations(data["right_rot_6d"], hand_convention)
        rotation_wc = decode_cached_rotations(data["cam_rot_6d"], "rows")
        position_wc = np.asarray(data["cam_trans"], dtype=np.float64)
        # GT trans 是 MANO transl，不是腕点。让 MANO 自己加回 rest wrist。
        with torch.no_grad():
            result = model(
                betas=torch.as_tensor(data["right_betas"], dtype=torch.float32).reshape(1, 10).expand(n, -1),
                global_orient=torch.as_tensor(Rotation.from_matrix(orient_world).as_rotvec(), dtype=torch.float32),
                hand_pose=torch.as_tensor(data["right_aa"], dtype=torch.float32).reshape(n, 45),
                transl=torch.as_tensor(data["right_trans"], dtype=torch.float32),
                return_verts=True,
            )
        kinematic = result.joints.cpu().numpy()
        if kinematic.shape[1] != 16:
            raise ValueError("MANO layer must return the original 16 kinematic joints")
        world = np.concatenate([kinematic, result.vertices.cpu().numpy()[:, tips]], axis=1)[:, joint_map]
        camera = np.einsum("nji,nkj->nki", rotation_wc, world - position_wc[:, None])
        reconstructed = np.einsum("nij,nkj->nki", rotation_wc, camera) + position_wc[:, None]
        roundtrip = float(np.max(np.abs(reconstructed - world)))
        if roundtrip > 1e-6:
            raise ValueError("world/camera round-trip failed")
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, gt_joints_camera=camera, gt_joints_world=world,
            gt_valid=np.asarray(data["right_valid"], dtype=bool),
            timestamps_ns=data["timestamps_ns"], camera_rotation_wc=rotation_wc,
            camera_position_wc=position_wc, intrinsics=data["image_intrinsics"],
            gt_rotation_world=orient_world,
            conversion_json=np.array(json.dumps({
                "hand": "right", "units": "m", "frame": "camera",
                "joint_order": "wrist_thumb_index_middle_ring_pinky_21",
                "gt_translation": "MANO_transl_plus_model_rest_wrist",
                "hand_rot6d": hand_convention, "camera_rot6d": "rows",
                "tip_vertex_ids": tips, "world_camera_roundtrip_max_m": roundtrip,
                "mano_right_sha256": model_sha256, "torch_version": torch.__version__,
                "smplx_version": getattr(smplx, "__version__", "unavailable"),
            }, sort_keys=True)),
        )
        payload = buffer.getvalue()
        info = tarfile.TarInfo(member.name)
        info.size = len(payload)
        outgoing.addfile(info, io.BytesIO(payload))
    outgoing.close()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_stablehand(cache: Path, remote: str, remote_python: str, mano_right: str, limit: int | None):
    """已验证 Hub 缓存 -> 纯数组；远端只读资产，右手，不修改上游文件。"""
    release = cache / "stablehand-release"
    verification = json.loads((release / "verified-minimal.json").read_text())
    if verification["revision"] != HUB_REVISION:
        raise ValueError("Hub revision differs from the audited release")
    verified = {item["path"]: item for item in verification["files"]}
    gt_files = sorted((release / "data").glob("*/clips_gt/*.npz"))
    if limit is not None:
        gt_files = gt_files[:limit]
    if not gt_files:
        raise ValueError("没有公开 GT 缓存")
    archive = io.BytesIO()
    source_hashes = {}
    with tarfile.open(fileobj=archive, mode="w") as handle:
        for gt_path in gt_files:
            ds = gt_path.parents[1].name
            proposal = gt_path.parents[1] / "wilor_proposals" / gt_path.name
            for path in (gt_path, proposal):
                name = str(path.relative_to(release))
                item = verified[name]
                digest = _sha256(path)
                if path.stat().st_size != item["size"] or digest != item["lfs"]["oid"]:
                    raise ValueError(f"Hub hash/size mismatch: {name}")
                source_hashes[name] = digest
            handle.add(gt_path, arcname=f"{ds}/{gt_path.name}")
    code = inspect.getsource(decode_cached_rotations) + "\n" + inspect.getsource(remote_convert_right) + "\nremote_convert_right()\n"
    command = " ".join(shlex.quote(value) for value in (remote_python, "-c", code, mano_right))
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", remote, command],
        input=archive.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if process.returncode:
        raise RuntimeError(f"CPU conversion failed ({process.returncode}): " + process.stderr.decode()[-2000:])
    count = 0
    with tarfile.open(fileobj=io.BytesIO(process.stdout), mode="r:") as converted:
        for member in converted:
            parts = Path(member.name).parts
            if len(parts) != 2 or parts[0] not in ("hot3d", "arctic") or not member.isfile():
                raise ValueError("unexpected conversion archive entry")
            ds, clip = parts
            gt_path = release / "data" / ds / "clips_gt" / clip
            proposal_path = release / "data" / ds / "wilor_proposals" / clip
            with np.load(io.BytesIO(converted.extractfile(member).read()), allow_pickle=False) as z:
                arrays = {key: z[key] for key in z.files}
            with np.load(proposal_path, allow_pickle=False) as z:
                proposal = {key: z[key] for key in z.files}
            n = len(arrays["timestamps_ns"])
            if len(proposal["R_cam_joints"]) != n or not np.array_equal(proposal["indices"], np.arange(n)):
                raise ValueError(f"proposal/GT frame identity mismatch: {ds}/{clip}")
            present = np.asarray(proposal["R_present"], dtype=bool)
            arrays.update(
                raw_joints_camera=proposal["R_cam_joints"].astype(np.float64),
                raw_rotation_camera=Rotation.from_quat(proposal["R_q"][:, [1, 2, 3, 0]]).as_matrix(),
                raw_valid=present,
                frame_indices=proposal["indices"],
            )
            arrays["metadata_json"] = np.array(json.dumps({
                "schema": SCHEMA, "dataset": ds, "clip": Path(clip).stem,
                "hand": "right", "units": "m", "frame": "camera",
                "hub_revision": HUB_REVISION, "research_only": True,
                "gt_sha256": source_hashes[str(gt_path.relative_to(release))],
                "proposal_sha256": source_hashes[str(proposal_path.relative_to(release))],
                "observation_2d": "derived_self_projection_of_raw_3d;not_independent_2d_truth",
            }, sort_keys=True))
            output = cache / "arrays" / ds / clip
            output.parent.mkdir(parents=True, exist_ok=True)
            # Conversion is deterministic; an existing different cache is an error.
            if output.exists():
                with np.load(output, allow_pickle=False) as old:
                    if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v, equal_nan=True)
                            if np.asarray(v).dtype.kind in "fc" else not np.array_equal(old[k], v)
                            for k, v in arrays.items()):
                        raise ValueError(f"refusing to overwrite different converted arrays: {output}")
            else:
                np.savez_compressed(output, **arrays)
            count += 1
    if count != len(gt_files):
        raise ValueError("converted clip count differs from input count")
    return {"converted_clips": count, "hands": ["right"], "hub_revision": HUB_REVISION}


def load_case(path: Path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    metadata = json.loads(str(arrays["metadata_json"]))
    if metadata.get("schema") != SCHEMA or metadata.get("units") != "m" or metadata.get("frame") != "camera":
        raise ValueError("cache must explicitly declare schema, metres and camera coordinates")
    n = len(arrays["raw_valid"])
    stamps = arrays["timestamps_ns"]
    times = (stamps - stamps[0]).astype(np.float64) * 1e-9
    joints = np.full((n, 2, 21, 3), np.nan)
    rotations = np.full((n, 2, 3, 3), np.nan)
    valid = np.zeros((n, 2), dtype=bool)
    hand = {"left": 0, "right": 1}[metadata["hand"]]
    valid[:, hand] = arrays["raw_valid"]
    joints[:, hand] = arrays["raw_joints_camera"]
    rotations[:, hand] = arrays["raw_rotation_camera"]
    joints[~valid], rotations[~valid] = np.nan, np.nan
    fx, fy, cx, cy = arrays["intrinsics"]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = joints[..., :2] / joints[..., 2:3] * [fx, fy] + [cx, cy]
    track = HandTrack(times, joints, rotations, valid, np.zeros_like(valid), extras={
        "raw_keypoints_2d_full": xy,
        "gt_eval_observation_source": np.array("derived_self_projection;not_independent_2d_truth"),
    }).validate()
    calibration = {"camera": {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy), "model": "pinhole"}}
    expected = (n, 21, 3)
    if arrays["gt_joints_camera"].shape != expected or arrays["gt_valid"].shape != (n,):
        raise ValueError("ground-truth shapes differ from complete source timeline")
    return track, arrays, metadata, hand, calibration


def pa_errors(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """每帧尺度/旋转/平移对齐；只作为手型误差，不能代替绝对深度误差。"""
    values = []
    for p, q in zip(pred, truth, strict=True):
        p0, q0 = p - p.mean(0), q - q.mean(0)
        denominator = np.sum(p0 * p0)
        if denominator <= 1e-20:
            values.append(np.linalg.norm(q0, axis=-1).mean())
            continue
        u, singular, vt = np.linalg.svd(p0.T @ q0)
        correction = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        rotation = (u * correction) @ vt
        scale = float(singular @ correction) / denominator
        aligned = p0 @ rotation * scale + q.mean(0)
        values.append(np.linalg.norm(aligned - q, axis=-1).mean())
    return np.asarray(values)


def acceleration_errors(pred, truth, times, valid, frame_indices, *, fixed_fps=None):
    """不压缩时间轴；只用原视频相邻且三帧都有效的窗口。单位 m/s²。"""
    triples = valid[:-2] & valid[1:-1] & valid[2:]
    triples &= (np.diff(frame_indices)[:-1] == 1) & (np.diff(frame_indices)[1:] == 1)
    if not triples.any():
        return None, 0
    error = pred - truth
    if fixed_fps is not None:
        delta = (error[2:] + error[:-2] - 2 * error[1:-1]) * fixed_fps ** 2
    else:
        dt = np.diff(times)
        velocities = np.diff(error, axis=0) / dt[:, None, None]
        delta = 2 * np.diff(velocities, axis=0) / (dt[1:] + dt[:-1])[:, None, None]
    return float(np.linalg.norm(delta[triples], axis=-1).mean()), int(triples.sum())


def score_case(pred, track, arrays, hand):
    truth = arrays["gt_joints_camera"]
    valid = track.valid[:, hand] & arrays["gt_valid"]
    if not np.isfinite(truth[arrays["gt_valid"]]).all():
        raise ValueError("GT-valid frames contain non-finite joints")
    if not valid.any():
        return None
    if not np.isfinite(pred[valid]).all():
        raise ValueError("candidate lost finite predictions on the fixed evaluation mask")
    error = pred[valid] - truth[valid]
    roots = error[:, 0]
    camera_rotation = arrays["camera_rotation_wc"]
    camera_translation = arrays["camera_position_wc"]
    world = np.einsum("nij,nkj->nki", camera_rotation, pred) + camera_translation[:, None]
    truth_world = arrays["gt_joints_world"]
    kin_pred, kin_truth = world[:, MANO16_IN_21], truth_world[:, MANO16_IN_21]
    acc, triples = acceleration_errors(pred, truth, track.timestamps_s, valid, arrays["frame_indices"])
    acc16, _ = acceleration_errors(kin_pred, kin_truth, track.timestamps_s, valid, arrays["frame_indices"], fixed_fps=30.0)
    relative_error = (pred[valid] - pred[valid, :1]) - (truth[valid] - truth[valid, :1])
    return {
        "n_frames": int(valid.sum()), "n_gt_frames": int(arrays["gt_valid"].sum()),
        "n_acceleration_triples": triples,
        "MPJPE_mm": float(np.linalg.norm(error, axis=-1).mean() * 1000),
        "WA_MPJPE_mm": float(np.linalg.norm(relative_error, axis=-1).mean() * 1000),
        "PA_MPJPE_mm": float(pa_errors(pred[valid], truth[valid]).mean() * 1000),
        "wrist_xy_error_mm": float(np.linalg.norm(roots[:, :2], axis=-1).mean() * 1000),
        "wrist_z_error_mm": float(np.abs(roots[:, 2]).mean() * 1000),
        "AccErr_camera21_pts_m_s2": acc,
        "AccErr_world16_30fps_m_s2": acc16,
        "MPJPE_world16_mm": float(np.linalg.norm(kin_pred[valid] - kin_truth[valid], axis=-1).mean() * 1000),
    }


def paired_deltas(clips, *, seed=20261021, bootstrap_samples=2000):
    """同一clip同一mask的配对差；CI按clip抽样，未建模同人/同源相关性。"""
    rng = np.random.default_rng(seed)
    result = {"baseline": "raw", "seed": seed, "bootstrap_samples": bootstrap_samples,
              "sampling_unit": "clip_hand;correlation_between_clips_not_modelled", "datasets": {}}
    for dataset in sorted({key.split("/")[0] for key in clips}):
        dataset_clips = [item["methods"] for key, item in sorted(clips.items()) if key.startswith(dataset + "/")]
        methods = sorted({method for item in dataset_clips for method in item if method != "raw"})
        result["datasets"][dataset] = {}
        for method in methods:
            metrics = {}
            for name in ("MPJPE_mm", "AccErr_camera21_pts_m_s2", "AccErr_world16_30fps_m_s2"):
                delta = np.array([item[method][name] - item["raw"][name] for item in dataset_clips
                                  if item.get("raw") is not None and item.get(method) is not None
                                  and item["raw"][name] is not None and item[method][name] is not None])
                if not len(delta):
                    continue
                bootstrap = delta[rng.integers(0, len(delta), (bootstrap_samples, len(delta)))].mean(axis=1)
                metrics[name] = {"n_paired_clips": len(delta), "candidate_minus_raw": float(delta.mean()),
                                 "bootstrap_95pct_ci": np.quantile(bootstrap, [0.025, 0.975]).tolist()}
            result["datasets"][dataset][method] = metrics
    return result


def rolled_rgb_camera(calibration, proposal):
    """按上游 renderer 的 IMAGE_ROLL 转相机，先核公开native/stored元数据。"""
    import copy

    camera = calibration["camera"]
    expected_stored = [proposal["fy_native"], proposal["fx_native"],
                       float(camera["height"]) - 1 - proposal["cy_native"], proposal["cx_native"]]
    stored = [proposal[key] for key in ("fx_stored", "fy_stored", "cx_stored", "cy_stored")]
    if not np.allclose(expected_stored, stored, rtol=0, atol=1e-4):
        raise ValueError("HOT3D native/stored metadata does not confirm the documented image roll")
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    corrected = copy.deepcopy(calibration)
    corrected["camera"].update(
        fx=camera["fy"], fy=camera["fx"], cx=camera["height"] - 1 - camera["cy"], cy=camera["cx"],
        width=camera["height"], height=camera["width"],
    )
    return rotation, corrected


def recalibrate_raw_track(raw, previous, corrected):
    """只重解已有WiLoR局部预测的相机平移；按原阈值重新判断有效性。"""
    from ego_pipeline.backends.common import BackendError
    from ego_pipeline.backends.wilor import camera_space_hand
    from ego_pipeline.hand_diagnostics import HandReason

    extras = {key: value.copy() for key, value in raw.extras.items()}
    canonical = extras["raw_joints_canonical"]
    available = np.isfinite(canonical).all(axis=(2, 3))
    joints, rotations = np.full_like(raw.joints_camera, np.nan), np.full_like(raw.wrist_rotations_camera, np.nan)
    valid = np.zeros_like(raw.valid)
    threshold = float(extras["max_projection_rmse_px"])
    max_old_difference = 0.0
    for frame, side in np.argwhere(available):
        arguments = (
            canonical[frame, side], extras["raw_keypoints_2d_crop"][frame, side],
            extras["raw_mano_global_orient"][frame, side], extras["crop_center"][frame, side],
            float(extras["crop_size"][frame, side]), bool(side == 1),
        )
        if raw.valid[frame, side]:
            original, _, _, _ = camera_space_hand(*arguments, previous["camera"])
            difference = float(np.max(np.abs(original - raw.joints_camera[frame, side])))
            max_old_difference = max(max_old_difference, difference)
            if difference > 1e-10:
                raise ValueError("CPU geometry does not reproduce the original valid GPU-backend geometry")
        try:
            points, rotation, translation, error = camera_space_hand(*arguments, corrected["camera"])
        except BackendError:
            extras["invalid_reason"][frame, side] = HandReason.GEOMETRY_INVALID
            continue
        extras["translation_camera"][frame, side] = translation
        extras["projection_rmse_px"][frame, side] = error
        if error > threshold:
            extras["invalid_reason"][frame, side] = HandReason.PROJECTION_RMSE
            continue
        joints[frame, side], rotations[frame, side], valid[frame, side] = points, rotation, True
        extras["invalid_reason"][frame, side] = (
            HandReason.DETECTOR_AMBIGUOUS_SELECTED if extras["detection_count"][frame, side] > 1 else HandReason.NONE
        )
    info = {"method": "CPU_camera_space_hand_only;no_GPU_or_model_rerun", "threshold_px": threshold,
            "original_valid_reconstruction_max_difference_m": max_old_difference,
            "original_valid_frames": raw.valid.sum(axis=0).tolist(),
            "corrected_valid_frames": valid.sum(axis=0).tolist(),
            "original_to_corrected_valid_changes": int(np.count_nonzero(raw.valid != valid))}
    extras["calibration_correction_json"] = np.array(json.dumps(info, sort_keys=True))
    result = HandTrack(raw.timestamps_s.copy(), joints, rotations, valid, raw.inferred.copy(),
                       raw.scale_status, raw.scale_id, extras).validate()
    return result, info


def evaluate_backend_pilot(cache: Path, pilot: Path):
    """评分自家后端的10段输入，按源帧索引对GT，滤波仍使用视频PTS。"""
    cases = sorted([*(pilot / "results").glob("hot3d-clip-*"), *(pilot / "results").glob("arctic-clip-*")])
    if len(cases) != 10 or any(not (case / "raw/hands.npz").is_file() for case in cases):
        raise ValueError("own-backend pilot must contain all ten complete raw HandTracks")
    output_dir = pilot / "temporal-v2-rgb-camera"
    if output_dir.exists():
        raise ValueError("refusing to overwrite an existing backend temporal comparison")
    configs = {
        "local_poly": {"method": "local_poly", "window_s": 0.12},
        "ray": {"method": "local_poly", "translation_space": "ray", "depth_window_s": 0.3},
        "joint_solve": {"method": "joint_solve", "joint_acceleration_weight": 1e-10, "bridge_gap_s": 0.2},
    }
    result = {"schema": SCHEMA, "source": "our_WiLoR_backend_on_ten_official_videos",
              "configs": configs, "clips": {}, "summary": {}, "paper_comparable": False, "n_input_videos": len(cases),
              "protocol": "right_hand_observed_only;common_own_raw_present_intersect_GT_valid_mask",
              "coordinate_policy": "HOT3D_RGB_camera=IMAGE_ROLL@GT_camera;WC_RGB=WC_GT@IMAGE_ROLL.T;ARCTIC_unchanged",
              "coordinate_sources": ["https://github.com/huajian-zeng/stablehand/blob/main/sample/infer_clips.py#L528-L549",
                                     "HOT3D_public_proposals_native_and_stored_intrinsics"],
              "time_policy": "filter_on_video_PTS;score_on_capture_GT_PTS;map_by_verified_original_frame_indices",
              "observation_2d": "actual_backend_crop_keypoints_for_joint_solve;not_GT_2d"}
    total_cpu = {method: 0.0 for method in configs}
    minutes = 0.0
    for case in cases:
        dataset, clip = case.name.split("-", 1)
        truth_path = cache / "arrays" / dataset / (clip + ".npz")
        _, arrays, metadata, hand, _ = load_case(truth_path)
        raw = load_hand_track(case / "raw/hands.npz")
        mapping = dict(np.load(case / "source_mapping.npz", allow_pickle=False))
        n = len(raw.timestamps_s)
        if not np.array_equal(mapping["source_frame_indices"], np.arange(n)):
            raise ValueError("pilot source frame identities differ from the complete clip")
        if not np.array_equal(mapping["gt_timestamps_ns"], arrays["timestamps_ns"]):
            raise ValueError("pilot maps to a different GT timeline")
        if not np.array_equal(mapping["source_timestamps_s"], raw.timestamps_s):
            raise ValueError("raw HandTrack timestamps differ from original video PTS")
        calibration = json.loads((case / "calibration.json").read_text())
        intrinsic_values = [calibration["camera"][name] for name in ("fx", "fy", "cx", "cy")]
        if not np.array_equal(intrinsic_values, arrays["intrinsics"]):
            raise ValueError("backend and GT intrinsics differ")
        correction = None
        if dataset == "hot3d":
            with np.load(cache / "stablehand-release/data" / dataset / "wilor_proposals" / (clip + ".npz")) as z:
                proposal_metadata = {key: z[key] for key in z.files}
            basis, new_calibration = rolled_rgb_camera(calibration, proposal_metadata)
            raw, correction = recalibrate_raw_track(raw, calibration, new_calibration)
            calibration = new_calibration
            arrays["gt_joints_camera"] = np.einsum("ij,nkj->nki", basis, arrays["gt_joints_camera"])
            arrays["camera_rotation_wc"] = arrays["camera_rotation_wc"] @ basis.T
            corrected_path = output_dir / case.name / "raw-calibration-corrected" / "hands.npz"
            save_hand_track(corrected_path, raw)
            correction["corrected_raw_sha256"] = _sha256(corrected_path)
            (corrected_path.parent / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        stamps = arrays["timestamps_ns"]
        gt_times = (stamps - stamps[0]).astype(np.float64) * 1e-9
        time_difference = float(np.max(np.abs((raw.timestamps_s - raw.timestamps_s[0]) - gt_times)))
        if time_difference > 0.002:
            raise ValueError("video/capture time mismatch exceeds the audited 2ms tolerance")
        score_timeline = HandTrack(gt_times, raw.joints_camera, raw.wrist_rotations_camera,
                                   raw.valid, raw.inferred, raw.scale_status, raw.scale_id, raw.extras)
        key = dataset + "/" + clip
        own_metadata = {name: metadata[name] for name in ("schema", "dataset", "clip", "hand", "units", "hub_revision", "gt_sha256")}
        own_metadata.update(source="our_WiLoR_backend", frame="RGB_camera",
                            observation_2d="actual_own_backend_model_crop_keypoints;not_independent_GT_2d")
        result["clips"][key] = {"metadata": own_metadata, "n_gt_frames": int(arrays["gt_valid"].sum()),
                                  "max_video_vs_GT_relative_time_difference_s": time_difference,
                                  "original_raw_sha256": _sha256(case / "raw/hands.npz"),
                                  "calibration_correction": correction, "methods": {}}
        minutes += float(raw.timestamps_s[-1] - raw.timestamps_s[0]) / 60
        for method in ("raw", *configs):
            started = time.process_time()
            filtered = raw if method == "raw" else filter_hand_track(raw, configs[method], calibration=calibration)
            if method != "raw":
                total_cpu[method] += time.process_time() - started
                save_hand_track(output_dir / case.name / method / "hands.npz", filtered)
            if not np.array_equal(filtered.valid, raw.valid) or not np.array_equal(filtered.inferred, raw.inferred):
                raise ValueError("filter changed the fixed raw validity mask")
            result["clips"][key]["methods"][method] = score_case(filtered.joints_camera[:, hand], score_timeline, arrays, hand)
    for dataset in ("hot3d", "arctic"):
        result["summary"][dataset] = {}
        dataset_items = [item for key, item in result["clips"].items() if key.startswith(dataset + "/")]
        for method in ("raw", *configs):
            values = [item["methods"][method] for item in dataset_items if item["methods"][method] is not None]
            summary = {"n_clip_hands": len(values), "n_input_clips": len(dataset_items),
                       "n_clips_without_common_frames": len(dataset_items) - len(values)}
            for metric in values[0] if values else ():
                numbers = [item[metric] for item in values if item[metric] is not None]
                summary[metric] = int(sum(numbers)) if metric.startswith("n_") else (float(np.mean(numbers)) if numbers else None)
            summary["n_gt_frames"] = sum(item["n_gt_frames"] for item in dataset_items)
            summary["observed_gt_coverage"] = summary.get("n_frames", 0) / summary["n_gt_frames"] if summary["n_gt_frames"] else None
            result["summary"][dataset][method] = summary
    result["paired_delta_vs_raw"] = paired_deltas(result["clips"])
    result["cost"] = {"cpu_seconds_filter_only": total_cpu, "video_minutes": minutes,
                      "cpu_seconds_per_video_minute": {method: value / minutes for method, value in total_cpu.items()}}
    import sys
    result["cost"]["process_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    result["cost"]["peak_rss_scope"] = "entire_evaluator_process_including_CPU_calibration_and_scoring"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def evaluate(cache: Path, methods, *, limit=None, depth_window_s=0.3, joint_acceleration_weight=1e-10, split="all"):
    configs = {
        "local_poly": {"method": "local_poly", "window_s": 0.12},
        "ray": {"method": "local_poly", "translation_space": "ray", "depth_window_s": depth_window_s},
        "joint_solve": {"method": "joint_solve", "joint_acceleration_weight": joint_acceleration_weight, "bridge_gap_s": 0.2},
    }
    if not methods or set(methods) - {"raw", *configs}:
        raise ValueError("methods must be a non-empty subset of raw,local_poly,ray,joint_solve")
    paths = sorted((cache / "arrays").glob("*/*.npz"))
    if split not in ("all", "dev", "holdout"):
        raise ValueError("split must be all, dev or holdout")
    def partition(path):
        identity = path.parent.name + "/" + path.stem
        return "holdout" if int(hashlib.sha256(identity.encode()).hexdigest(), 16) % 5 == 0 else "dev"
    if split != "all":
        paths = [path for path in paths if partition(path) == split]
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError("没有纯数组真值缓存。先用 --prepare-stablehand 在授权 MANO 环境转换。")
    result = {
        "schema": SCHEMA, "sources": SOURCES, "hub_revision": HUB_REVISION,
        "protocol": "observed_only;fixed_raw_detected_intersect_gt_valid_mask;macro_average_per_clip_hand",
        "paper_comparable": False, "reason": "no_infilling;21_camera_joints_and_observed_only_mask_differ_from_paper",
        "world16_acceleration": "upstream_equation_and_16_kinematic_joints;fixed_30fps;observed_only",
        "camera21_acceleration": "true_pts_nonuniform_central_second_derivative;observed_only",
        "split": split,
        "split_rule": "sha256(dataset/clip)_as_integer_mod_5==0:holdout;else:dev",
        "observation_2d": "derived_self_projection_of_raw_3d;not_independent_2d_truth",
        "configs": configs, "clips": {}, "summary": {},
        "n_cache_clips": len(paths),
    }
    cpu = {method: 0.0 for method in methods}
    wall = {method: 0.0 for method in methods}
    minutes = 0.0
    for path in paths:
        track, arrays, metadata, hand, calibration = load_case(path)
        key = metadata["dataset"] + "/" + metadata["clip"]
        minutes += float(track.timestamps_s[-1] - track.timestamps_s[0]) / 60 if len(track.timestamps_s) else 0
        result["clips"][key] = {"metadata": metadata, "n_gt_frames": int(arrays["gt_valid"].sum()), "methods": {}}
        for method in methods:
            started_cpu, started_wall = time.process_time(), time.perf_counter()
            output = track if method == "raw" else filter_hand_track(track, configs[method], calibration=calibration)
            if not np.array_equal(output.valid, track.valid) or not np.array_equal(output.inferred, track.inferred):
                raise ValueError("candidate changed valid/inferred; evaluation masks must remain identical")
            cpu[method] += time.process_time() - started_cpu
            wall[method] += time.perf_counter() - started_wall
            result["clips"][key]["methods"][method] = score_case(output.joints_camera[:, hand], track, arrays, hand)
    for dataset in sorted({key.split("/")[0] for key in result["clips"]}):
        result["summary"][dataset] = {}
        dataset_items = [item for key, item in result["clips"].items() if key.startswith(dataset + "/")]
        for method in methods:
            values = [item["methods"][method] for key, item in result["clips"].items()
                      if key.startswith(dataset + "/") and item["methods"][method] is not None]
            summary = {"n_clip_hands": len(values)}
            summary["n_clips_without_common_frames"] = len(dataset_items) - len(values)
            if values:
                for key in values[0]:
                    numbers = [value[key] for value in values if value[key] is not None]
                    summary[key] = int(sum(numbers)) if key.startswith("n_") else (float(np.mean(numbers)) if numbers else None)
                summary["n_gt_frames"] = sum(item["n_gt_frames"] for item in dataset_items)
                summary["observed_gt_coverage"] = summary["n_frames"] / summary["n_gt_frames"]
            result["summary"][dataset][method] = summary
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    import sys
    result["cost"] = {
        "cpu_seconds_filter_only": cpu, "wall_seconds_filter_only": wall,
        "source_video_minutes": minutes,
        "cpu_seconds_per_video_minute": {m: v / minutes if minutes else None for m, v in cpu.items()},
        "process_peak_rss_mb": peak / (1024 ** 2 if sys.platform == "darwin" else 1024),
        "peak_rss_scope": "entire_evaluator_process_including_scoring;not_isolated_per_method",
    }
    if "raw" in methods:
        result["paired_delta_vs_raw"] = paired_deltas(result["clips"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--methods", default="raw,local_poly,ray,joint_solve")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--depth-window-s", type=float, default=0.3)
    parser.add_argument("--joint-acceleration-weight", type=float, default=1e-10)
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--prepare-stablehand", action="store_true")
    parser.add_argument("--download-stablehand", action="store_true")
    parser.add_argument("--include-videos", action="store_true")
    parser.add_argument("--own-backend", type=Path, help="含results/<dataset>-<clip>/raw/hands.npz的10视频试跑目录")
    parser.add_argument("--remote")
    parser.add_argument("--remote-python")
    parser.add_argument("--mano-right")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.cache.resolve().is_relative_to(root):
        parser.error("公开研究数据与真值缓存必须保存在仓库外")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于0")
    if sum((args.download_stablehand, args.prepare_stablehand, args.own_backend is not None)) > 1:
        parser.error("下载、转换、自家后端评测分别运行")
    if args.download_stablehand:
        result = download_stablehand(args.cache, args.include_videos)
    elif args.prepare_stablehand:
        if not all((args.remote, args.remote_python, args.mano_right)):
            parser.error("转换需要 --remote、--remote-python、--mano-right（已有授权模型）")
        result = prepare_stablehand(args.cache, args.remote, args.remote_python, args.mano_right, args.limit)
    elif args.own_backend is not None:
        if args.own_backend.resolve().is_relative_to(root):
            parser.error("自家后端试跑及详细评测结果必须放在仓库外")
        result = evaluate_backend_pilot(args.cache, args.own_backend)
    else:
        result = evaluate(args.cache, args.methods.split(","), limit=args.limit,
                          depth_window_s=args.depth_window_s, joint_acceleration_weight=args.joint_acceleration_weight,
                          split=args.split)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        if args.output.resolve().is_relative_to(root):
            parser.error("详细评测结果包含研究数据来源记录，请输出到仓库外")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
        print(json.dumps({"output": str(args.output), "summary": result.get("summary", result), "cost": result.get("cost")}, ensure_ascii=False, indent=2))
    else:
        print(text)


if __name__ == "__main__":
    main()
