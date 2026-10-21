from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ego_pipeline.backends import get_backend
from ego_pipeline.backends.command import CommandBackend, validate_outputs
from ego_pipeline.backends.common import BackendError, iter_video_frames, quaternion_xyzw_to_matrix, timeline
from ego_pipeline.backends.droid import resize_geometry, trajectory_to_track
from ego_pipeline.backends.orb import euroc_trajectory, stereo_settings
from ego_pipeline.backends.wilor import camera_space_hand
from ego_pipeline.geometry import load_hand_track


def camera():
    return {
        "width": 100,
        "height": 100,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 50.0,
        "cy": 50.0,
        "distortion_model": "pinhole",
        "distortion": [],
    }


def request(tmp_path, n=3):
    return {
        "video_path": str(tmp_path / "video.mp4"),
        "timestamps_s": [i / 30 for i in range(n)],
        "frame_start": 0,
        "frame_end": n,
        "output_dir": str(tmp_path),
        "calibration": {"source": "provided", "camera": camera()},
    }


def test_registry_missing_model_never_creates_predictions(tmp_path):
    with pytest.raises(BackendError, match="weights"):
        get_backend("wilor", {}).run(request(tmp_path))
    with pytest.raises(BackendError, match="weights"):
        get_backend("droid", {}).run(request(tmp_path))
    with pytest.raises(BackendError, match="weights"):
        get_backend("geocalib", {}).run({**request(tmp_path), "calibration": None})
    assert not list(tmp_path.glob("*.npz"))
    with pytest.raises(ValueError, match="未知"):
        get_backend("made_up")


def test_geocalib_bypasses_model_for_known_calibration(tmp_path):
    req = request(tmp_path)
    result = get_backend("geocalib").run(req)
    assert json.loads(Path(result["calibration"]).read_text()) == req["calibration"]


class Tensor:
    def __init__(self, value):
        self.array = np.asarray(value)

    def float(self):
        return Tensor(self.array.astype(np.float32))

    def to(self, *args):
        return self

    def __truediv__(self, value):
        return Tensor(self.array / value)

    def permute(self, *axes):
        return Tensor(self.array.transpose(*axes))

    def __getitem__(self, index):
        return Tensor(self.array[index])


def fake_torch():
    return SimpleNamespace(
        from_numpy=Tensor,
        as_tensor=Tensor,
        inference_mode=nullcontext,
        cuda=SimpleNamespace(is_available=lambda: True),
        multiprocessing=SimpleNamespace(get_start_method=lambda **kwargs: "spawn"),
        utils=SimpleNamespace(
            data=SimpleNamespace(
                default_collate=lambda items: {
                    key: np.stack([item[key] for item in items]) for key in items[0]
                }
            )
        ),
    )


def test_geocalib_shared_intrinsics_real_interface(tmp_path, monkeypatch):
    from ego_pipeline.backends import geocalib

    weights = tmp_path / "weights.tar"
    weights.write_bytes(b"test-local-weight")
    calls = []

    class Model:
        def __init__(self, weights):
            calls.append(weights)

        def to(self, device):
            return self

        def eval(self):
            return self

        def calibrate(self, inputs, **kwargs):
            calls.append(kwargs)
            assert inputs.array.shape == (2, 3, 100, 100)
            return {
                "camera": SimpleNamespace(
                    f=np.array([[500, 501], [500, 501]]), c=np.array([[50, 49], [50, 49]])
                )
            }

    monkeypatch.setattr(
        geocalib,
        "dependency",
        lambda name: fake_torch() if name == "torch" else SimpleNamespace(GeoCalib=Model),
    )
    def frames(req, selected, *, decoder_flush_on_close):
        assert decoder_flush_on_close is True
        return ((index, np.zeros((100, 100, 3), np.uint8)) for index in sorted(selected))

    monkeypatch.setattr(geocalib, "iter_video_frames", frames)
    backend = geocalib.GeoCalibBackend({"weights": str(weights), "sample_frames": 2})
    req = {**request(tmp_path), "calibration": None}
    backend.run(req)
    value = json.loads((tmp_path / "calibration.json").read_text())
    assert value["camera"]["fy"] == 501
    assert value["source"] == "estimated"
    backend.run(req)
    assert len([item for item in calls if isinstance(item, str)]) == 1
    assert calls[1] == {"camera_model": "pinhole", "shared_intrinsics": True}


def test_droid_resize_uses_pre_crop_scale_and_output_is_twc():
    resized, cropped, intrinsics = resize_geometry(1080, 1920, np.array([1000, 1000, 960, 540]))
    assert cropped[0] % 8 == cropped[1] % 8 == 0
    assert np.isclose(intrinsics[2], 960 * resized[1] / 1920)
    poses = np.array([[1, 2, 3, 0, 0, 0, 1], [2, 2, 3, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]])
    track = trajectory_to_track(poses, np.array([10.0, 10.04]))
    np.testing.assert_array_equal(track.positions, poses[:, :3])
    np.testing.assert_allclose(track.rotations[1] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert track.scale_id is None and track.scale_status == "relative"
    with pytest.raises(BackendError, match="全部原始帧"):
        trajectory_to_track(poses[:1], np.array([0.0, 1.0]))
    with pytest.raises(BackendError, match="零四元数"):
        quaternion_xyzw_to_matrix(np.zeros((1, 4)))


def test_droid_full_sequence_and_resident_network(tmp_path, monkeypatch):
    from ego_pipeline.backends import droid

    weights = tmp_path / "droid.pth"
    weights.write_bytes(b"local-only")
    loaded, tracked = [], []

    class Model:
        def __init__(self, args):
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.load_weights(args.weights)

        def load_weights(self, name):
            self.net = object()
            loaded.append(name)

        def track(self, index, image, intrinsics):
            tracked.append(index)
            self.video.counter.value += 1

        def terminate(self, stream):
            assert [item[0] for item in stream] == [0, 1, 2]
            return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(3)])

    modules = {
        "droid": SimpleNamespace(Droid=Model),
        "torch": fake_torch(),
        "cv2": SimpleNamespace(resize=lambda image, size: np.zeros((size[1], size[0], 3), dtype=np.uint8)),
    }
    monkeypatch.setattr(droid, "dependency", lambda name: modules[name])
    monkeypatch.setattr(
        droid, "iter_video_frames", lambda req: ((i, np.zeros((100, 100, 3), np.uint8)) for i in range(3))
    )
    backend = droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 32})
    backend._load()
    assert backend.network is not None and tracked == []
    backend.run(request(tmp_path))
    backend.run(request(tmp_path))
    assert loaded == [str(weights)]
    assert tracked == [0, 1, 2, 0, 1, 2]
    with pytest.raises(BackendError, match="warmup \\+ 16"):
        droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 17}).run(request(tmp_path))
    with pytest.raises(BackendError, match="回填预留的 16 帧"):
        droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 18}).run(request(tmp_path))
    with pytest.raises(BackendError, match="第 0 帧"):
        backend.run({**request(tmp_path), "frame_start": 3, "frame_end": 6})


def hand_points():
    i = np.arange(21)
    return np.stack([0.01 + i * 0.003, (i % 5) * 0.005, (i % 4) * 0.002], axis=1)


@pytest.mark.parametrize("right", [True, False])
def test_wilor_calibrated_translation_and_left_rotation(right):
    joints = hand_points()
    transform = np.array([0.02, -0.03, 0.8])
    calib = {**camera(), "fx": 550.0, "fy": 600.0, "cx": 42.0, "cy": 55.0}
    mirrored = joints.copy()
    if not right:
        mirrored[:, 0] *= -1
    points = mirrored + transform
    center, size = np.array([30.0, 45.0]), 60.0
    pixels = points[:, :2] / points[:, 2:3] * [550.0, 600.0] + [42.0, 55.0]
    crop = (pixels - center) / size
    if not right:
        crop[:, 0] *= -1
    rotation = quaternion_xyzw_to_matrix(np.array([[0, 0, np.sin(0.2), np.cos(0.2)]]))[0]
    predicted, wrist, translation, residual = camera_space_hand(
        joints, crop, rotation, center, size, right, calib
    )
    np.testing.assert_allclose(translation, transform, atol=1e-12)
    np.testing.assert_allclose(predicted, points, atol=1e-12)
    assert np.isclose(np.linalg.det(wrist), 1)
    assert residual < 1e-8
    assert not np.array_equal(predicted[0], translation)  # 腕是 joint 0，不是 MANO 平移。


@pytest.mark.parametrize("right", [True, False])
def test_wilor_shared_translation_equations_preserve_legacy_bits(right):
    """锁住抽公共方程前的运算顺序，左右手和非对称内参都逐位相同。"""
    rng = np.random.default_rng(731)
    calib = {**camera(), "fx": 573.1, "fy": 611.3, "cx": 45.7, "cy": 53.2}
    for _ in range(12):
        joints = hand_points() + rng.normal(0, 0.001, (21, 3))
        rotation = quaternion_xyzw_to_matrix(rng.normal(size=(1, 4)))[0]
        center, size = rng.uniform(20, 80, 2), float(rng.uniform(40, 100))
        mirrored = joints.copy()
        if not right:
            mirrored[:, 0] *= -1
        truth = mirrored + [0.02, -0.03, 0.8]
        pixels = truth[:, :2] / truth[:, 2:3] * [calib["fx"], calib["fy"]] + [calib["cx"], calib["cy"]]
        crop = (pixels - center) / size + rng.normal(0, 0.001, (21, 2))
        if not right:
            crop[:, 0] *= -1
        legacy_joints, legacy_crop, legacy_rotation = joints.copy(), crop.copy(), rotation.copy()
        if not right:
            reflection = np.diag([-1.0, 1.0, 1.0])
            legacy_joints = legacy_joints @ reflection
            legacy_crop[:, 0] *= -1
            legacy_rotation = reflection @ legacy_rotation @ reflection
        legacy_pixels = legacy_crop * size + np.asarray(center)
        normalized = (legacy_pixels - [calib["cx"], calib["cy"]]) / [calib["fx"], calib["fy"]]
        system = np.zeros((42, 3))
        system[0::2, 0], system[1::2, 1] = 1, 1
        system[0::2, 2], system[1::2, 2] = -normalized[:, 0], -normalized[:, 1]
        target = (normalized * legacy_joints[:, 2:3] - legacy_joints[:, :2]).reshape(-1)
        translation = np.linalg.lstsq(system, target, rcond=None)[0]
        points = legacy_joints + translation
        projected = points[:, :2] / points[:, 2:3] * [calib["fx"], calib["fy"]] + [calib["cx"], calib["cy"]]
        residual = float(np.sqrt(np.mean(np.sum((projected - legacy_pixels) ** 2, axis=1))))
        actual = camera_space_hand(joints, crop, rotation, center, size, right, calib)
        for output, expected in zip(actual, (points, legacy_rotation, translation, residual)):
            np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("crop_workers", [0, 2])
def test_wilor_batches_both_hands_and_keeps_mano(tmp_path, monkeypatch, crop_workers):
    from ego_pipeline.backends import wilor

    req = request(tmp_path, n=2)
    backend = wilor.WiLoRBackend({"batch_size": 3, "crop_workers": crop_workers})
    calls = []
    points = hand_points()
    projected = (points[:, :2] / (points[:, 2:3] + 1)) * 500 / 100

    def model(batch):
        n = len(batch["box_size"])
        calls.append(n)
        return {
            "pred_keypoints_3d": np.tile(points, (n, 1, 1)),
            "pred_keypoints_2d": np.tile(projected, (n, 1, 1)),
            "pred_cam": np.ones((n, 3)),
            "pred_mano_params": {
                "global_orient": np.tile(np.eye(3), (n, 1, 1, 1)),
                "hand_pose": np.tile(np.eye(3), (n, 15, 1, 1)),
                "betas": np.zeros((n, 10)),
            },
        }

    class Dataset:
        def __init__(self, cfg, frame, boxes, sides, **kwargs):
            self.sides = sides

        def __getitem__(self, index):
            return {"box_center": np.array([50, 50]), "box_size": np.array(100), "right": self.sides[index]}

    backend.model = model
    backend.detector = lambda *args, **kwargs: [
        SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[0, 0, 100, 100], [0, 0, 100, 100]]),
                conf=np.array([0.9, 0.95]),
                cls=np.array([0.0, 1.0]),
            )
        )
    ]
    monkeypatch.setattr(backend, "_load", lambda: None)
    modules = {
        "torch": fake_torch(),
        "wilor.datasets.vitdet_dataset": SimpleNamespace(ViTDetDataset=Dataset),
        "wilor.utils": SimpleNamespace(recursive_to=lambda value, device: value),
    }
    monkeypatch.setattr(wilor, "dependency", lambda name: modules[name])
    monkeypatch.setattr(
        wilor, "iter_video_frames", lambda req: ((i, np.zeros((100, 100, 3), np.uint8)) for i in range(2))
    )
    artifact = backend.run(req)
    track = load_hand_track(artifact["hands"])
    assert calls == [3, 1]
    assert track.valid.all() and not track.inferred.any()
    assert track.scale_id is None
    assert track.extras["raw_mano_hand_pose"].shape == (2, 2, 15, 3, 3)
    np.testing.assert_allclose(track.joints_camera[:, 0, :, 0], -track.joints_camera[:, 1, :, 0], atol=1e-9)


def test_command_argv_no_shell_and_checks_output(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("""import json, pathlib, sys
r = json.loads(pathlib.Path(sys.argv[1]).read_text())
p = pathlib.Path(r['output_dir']) / 'calibration.json'
p.write_text(json.dumps(r['calibration']))
pathlib.Path(sys.argv[2]).write_text(json.dumps({'calibration': str(p)}))
""")
    backend = CommandBackend({"argv": [sys.executable, str(script), "{request}", "{response}"]})
    assert Path(backend.run(request(tmp_path))["calibration"]).is_file()
    with pytest.raises(BackendError, match="数组"):
        CommandBackend({"argv": "python model.py"})
    with pytest.raises(BackendError, match="本次输出目录"):
        validate_outputs({"hands": str(script)}, {**request(tmp_path), "output_dir": str(tmp_path / "other")})


def test_command_failures_and_timeout(tmp_path):
    base = {"argv": [sys.executable, "-c", "import sys; sys.exit(7)", "{request}", "{response}"]}
    with pytest.raises(BackendError, match="退出码 7"):
        CommandBackend(base).run(request(tmp_path))
    base["argv"][2] = "import time; time.sleep(10)"
    with pytest.raises(BackendError, match="超时"):
        CommandBackend({**base, "timeout_s": 0.1}).run(request(tmp_path))


def test_orb_sparse_trajectory_has_invalid_gaps_and_stereo_gates(tmp_path):
    times = np.array([0.0, 0.1, 0.2])
    path = tmp_path / "orb.txt"
    path.write_text("0 1 2 3 0 0 0 1\n200000000 2 2 3 0 0 0 1\n")
    track = euroc_trajectory(path, times)
    assert track.valid.tolist() == [True, False, True]
    assert np.isnan(track.positions[1]).all()
    assert track.scale_status == "metric_calibrated" and track.scale_id is None
    req = request(tmp_path)
    with pytest.raises(BackendError, match="rectified"):
        stereo_settings(req)
    transform = np.eye(4)
    transform[0, 3] = 0.1
    req["calibration"].update(
        right_camera=camera(),
        stereo={
            "rectified": True,
            "synchronized": True,
            "baseline_m": 0.1,
            "time_offset_s": 0,
            "T_left_right": transform.tolist(),
        },
    )
    assert "Camera.bf: 50.0" in stereo_settings(req)
    with pytest.raises(BackendError, match="body"):
        get_backend("orb_slam3").run({**req, "imu_path": "data.csv"})


def test_timeline_rejects_ambiguous_full_video_times_for_slice(tmp_path):
    with pytest.raises(BackendError, match="长度"):
        timeline({**request(tmp_path), "frame_start": 1, "frame_end": 2})


def test_real_video_slice_seeks_and_checks_original_pts(tmp_path):
    import av

    from ego_pipeline.media import index_video

    video = tmp_path / "source.mp4"
    with av.open(str(video), "w") as output:
        stream = output.add_stream("mpeg4", rate=30)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(6):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 20, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    times = index_video(video)["timestamps_s"]
    req = {
        **request(tmp_path),
        "video_path": str(video),
        "timestamps_s": times[2:5],
        "frame_start": 2,
        "frame_end": 5,
    }
    result = list(iter_video_frames(req))
    assert [index for index, _ in result] == [2, 3, 4]
    assert result[0][1].shape == (32, 32, 3)
    with pytest.raises(BackendError, match="PTS"):
        list(iter_video_frames({**req, "timestamps_s": [times[2], times[3] + 0.001, times[4]]}))


def test_droid_deterministic_only_when_configured(tmp_path, monkeypatch):
    """开 deterministic 时设 CUBLAS 工作区并启用确定算法；不开就完全不动。"""
    from ego_pipeline.backends import droid

    weights = tmp_path / "droid.pth"
    weights.write_bytes(b"local-only")
    calls = []

    class Model:
        def __init__(self, args):
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.load_weights(args.weights)

        def load_weights(self, name):
            self.net = object()

        def track(self, index, image, intrinsics):
            self.video.counter.value += 1

        def terminate(self, stream):
            for _ in stream:
                pass
            return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(3)])

    torch = fake_torch()
    torch.use_deterministic_algorithms = lambda flag, **kwargs: calls.append(("algorithms", flag, kwargs))
    modules = {
        "droid": SimpleNamespace(Droid=Model),
        "torch": torch,
        "cv2": SimpleNamespace(resize=lambda image, size: np.zeros((size[1], size[0], 3), dtype=np.uint8)),
    }
    monkeypatch.setattr(droid, "dependency", lambda name: modules[name])
    monkeypatch.setattr(
        droid, "iter_video_frames", lambda req: ((i, np.zeros((100, 100, 3), np.uint8)) for i in range(3))
    )
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    droid.DroidBackend({"weights": str(weights), "warmup": 1, "buffer": 32}).run(request(tmp_path))
    assert calls == [], "未配置 deterministic 时不应改动全局算法开关"
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

    droid.DroidBackend(
        {"weights": str(weights), "warmup": 1, "buffer": 32, "deterministic": True}
    ).run(request(tmp_path))
    # warn_only 是刻意的：DROID 的 CUDA 扩展未必每个算子都有确定版 kernel。
    assert calls == [("algorithms", True, {"warn_only": True})]
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
