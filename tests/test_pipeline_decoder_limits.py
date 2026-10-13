"""真实 B 帧/变帧率解码与执行参数隔离；不调用 GPU 模型。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_backends import fake_torch
from test_decoder_threads import make_bframe_video

from ego_pipeline.backends import droid
from ego_pipeline.backends.common import BackendError, iter_video_frames
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.media import index_video
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import TaskStore
from ego_pipeline.streaming import make_task


@pytest.mark.parametrize("vfr", [False, True])
def test_index_decoder4_preserves_all_index_fields(tmp_path, vfr):
    path = tmp_path / "video.mp4"
    make_bframe_video(path, vfr)
    assert index_video(path) == index_video(path, decoder_threads=4)


@pytest.mark.parametrize("value", [-1, 5, True, "4", 4.0, None])
def test_invalid_index_threads_fail_before_io(tmp_path, value):
    with pytest.raises(ValueError, match="decoder_threads"):
        index_video("missing.mp4", decoder_threads=value)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"index_decoder_threads": value}))
    with pytest.raises(ValueError, match="decoder_threads"):
        load_config(config_path)


def test_index_task_default_legacy_key_and_v2_execution_only():
    config = load_config()
    current = {"session": {"session_id": "s", "video_path": "/local/a.mp4"},
               "fingerprints": {"video_path": "a" * 64}, "upstream": {}}
    old = Task("s", "index", {"session": current["session"], "fingerprints": current["fingerprints"]},
               {"backend": "pyav", "resources": {"cpus": 1, "gpus": 0}}, code_version="frozen")
    baseline = make_task("s", "index", current, config, "frozen")
    assert baseline.key == old.key
    candidate = make_task("s", "index", current, {**config, "index_decoder_threads": 4}, "frozen")
    assert candidate.config["decoder_threads"] == 4 and candidate.key != baseline.key
    config["task_key_version"] = 2
    baseline = make_task("s", "index", current, config, "frozen")
    candidate = make_task("s", "index", current, {**config, "index_decoder_threads": 4}, "frozen")
    assert candidate.key == baseline.key
    assert candidate.key == replace(candidate, execution=replace(candidate.execution, node_id="elsewhere")).key


def test_index_operator_config_controls_both_videos_and_timings(tmp_path, monkeypatch):
    from ego_pipeline import media

    calls = []

    def index(path, *, decoder_threads=0):
        calls.append((path, decoder_threads))
        return {"video_path": path, "duration_s": 1, "frame_count": 3,
                "timestamps_s": [0, .1, .2], "width": 96, "height": 96}

    monkeypatch.setattr(media, "index_video", index)
    runner = OperatorRunner(str(tmp_path / "store"), load_config())
    monkeypatch.setattr(runner, "_video", lambda task: "left-local.mp4")
    task = Task("s", "index", {"session": {"video_path": "left.mp4", "right_video_path": "right.mp4",
                                           "decoder_threads": 16}},
                {"backend": "pyav", "decoder_threads": 4})
    output = tmp_path / "output"
    output.mkdir()
    _, metrics = runner._execute(task, output)
    assert calls == [("left-local.mp4", 4), ("right.mp4", 4)]
    assert metrics["decoder_threads"] == 4 and metrics["decoder_thread_type"] == "AUTO"
    for name in ("input_prepare_wall_s", "index_decode_wall_s", "write_wall_s"):
        assert metrics[name] >= 0


@pytest.mark.parametrize("scheduler", ["barrier", "streaming"])
def test_index_limit_flows_through_both_schedulers(tmp_path, scheduler):
    manifest = generate_demo(tmp_path / "input", seconds=1)
    config = {**load_config(), "index_decoder_threads": 4, "scheduler": scheduler}
    output = tmp_path / "run"
    result = run_pipeline(read_sessions(manifest), config, output, progress=lambda _: None)
    assert result["succeeded"] == 1
    record = next(record for record in TaskStore(output).records() if record["task"]["stage"] == "index")
    assert record["task"]["config"]["decoder_threads"] == 4
    assert record["metrics"]["decoder_threads"] == 4


@pytest.mark.parametrize("value", [-1, 5, True, "4", None])
def test_droid_invalid_thread_limit_fails_before_model_load(value):
    with pytest.raises(BackendError, match="decoder_threads"):
        droid.DroidBackend({"decoder_threads": value}).run({})


def test_droid_two_passes_keep_pixels_pts_order_and_ignore_request_override(tmp_path, monkeypatch):
    path = tmp_path / "video.mp4"
    times = make_bframe_video(path, True)
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"fake CPU test weights")
    invocations, loaded, tracked, terminated = [], [], [], []

    class Model:
        def __init__(self, args):
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.frames = []
            self.load_weights(args.weights)

        def load_weights(self, filename):
            loaded.append(filename)
            self.net = object()

        def track(self, index, image, intrinsics):
            self.frames.append((index, image.array.copy(), intrinsics.array.copy()))
            self.video.counter.value += 1

        def terminate(self, frames):
            tracked.append(self.frames)
            terminated.append([(idx, img.array.copy(), matrix.array.copy()) for idx, img, matrix in frames])
            return np.tile([0, 0, 0, 0, 0, 0, 1], (len(times), 1))

    def decode(req, *, decoder_threads=0):
        invocations.append(decoder_threads)
        return iter_video_frames(req, decoder_threads=decoder_threads)

    modules = {"droid": SimpleNamespace(Droid=Model), "torch": fake_torch(),
               "cv2": SimpleNamespace(resize=lambda image, size: image)}
    monkeypatch.setattr(droid, "dependency", lambda name: modules[name])
    monkeypatch.setattr(droid, "iter_video_frames", decode)
    camera = {"width": 96, "height": 96, "fx": 500, "fy": 500, "cx": 48, "cy": 48,
              "distortion_model": "pinhole", "distortion": []}
    req = {"video_path": str(path), "timestamps_s": times, "frame_start": 0, "frame_end": len(times),
           "calibration": {"source": "provided", "camera": camera}, "decoder_threads": 16}
    artifacts = []
    for threads in (0, 4):
        # 本用例验证两遍真实解码；缓存路径由 test_prepared_frames 覆盖。
        backend = droid.DroidBackend({"weights": str(weights), "decoder_threads": threads,
                                      "buffer": 128, "warmup": 1, "target_pixels": 96 * 96,
                                      "prepared_frame_cache": False})
        for repetition in range(2):
            artifacts.append(backend.run({**req, "output_dir": str(tmp_path / f"out-{threads}-{repetition}")}))
            assert backend.last_metrics["decoder_threads"] == threads
            for phase in ("track", "terminate"):
                assert backend.last_metrics[f"{phase}_decoded_frames"] == len(times)
                assert backend.last_metrics[f"{phase}_decode_work_s"] > 0
                assert backend.last_metrics[f"{phase}_prepare_work_s"] > 0
                assert backend.last_metrics[f"{phase}_frame_wait_s"] >= 0
    assert len(loaded) == 2  # 每个服务两次请求仅加载一次。
    assert invocations == [0] * 4 + [4] * 4
    reference = tracked[0]
    for frames in tracked + terminated:
        assert [item[0] for item in frames] == list(range(len(times)))
        for expected, actual in zip(reference, frames):
            np.testing.assert_array_equal(expected[1], actual[1])
            np.testing.assert_array_equal(expected[2], actual[2])
    with np.load(artifacts[0]["camera"], allow_pickle=False) as expected:
        for result in artifacts[1:]:
            with np.load(result["camera"], allow_pickle=False) as actual:
                assert expected.files == actual.files
                for key in expected.files:
                    np.testing.assert_array_equal(expected[key], actual[key])
