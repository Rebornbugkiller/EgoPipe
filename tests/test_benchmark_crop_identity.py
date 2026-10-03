from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location("benchmark_crop_identity", SCRIPTS / "benchmark_crop_identity.py")
cpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpu)

spec = importlib.util.spec_from_file_location("benchmark_crop_identity_gpu", SCRIPTS / "benchmark_crop_identity_gpu.py")
gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu)


def test_crop_comparison_checks_bits_and_nested_fields():
    left = {"img": np.array([0.0, np.nan], dtype=np.float32), "meta": [np.int64(1)]}
    right = {"img": left["img"].copy(), "meta": [np.int64(1)]}
    assert cpu.compare_crop_bits(left, right) == []
    right["img"][0] = -0.0
    assert cpu.compare_crop_bits(left, right) == ["item.img:bytes"]
    right["img"][0] = 0.0
    right["meta"][0] = np.int64(2)
    assert cpu.compare_crop_bits(left, right) == ["item.meta[0]:bytes"]


class _Stats:
    def __init__(self):
        self.values = {"identity_calls": 0, "gaussian_calls": 0}

    def snapshot(self):
        return dict(self.values)


def test_cpu_abba_checks_inputs_and_statistics():
    stats = _Stats()

    class Baseline:
        def __init__(self, cfg, image, boxes, sides, **kwargs):
            self.image = image
            self.boxes = boxes
            self.sides = sides

        def __getitem__(self, index):
            return {"img": self.image[:1, :1].copy(), "right": self.sides[index].copy()}

    class Candidate(Baseline):
        def __getitem__(self, index):
            stats.values["identity_calls"] += 1
            return super().__getitem__(index)

    image = np.zeros((4, 4, 3), np.uint8)
    groups = {"radius_zero": [(image, np.array([0, 0, 1, 1], np.float32), 0)],
              "radius_positive": [(image, np.array([0, 0, 3, 3], np.float32), 1)]}
    report = {"trials": [], "arrays_equal": False}
    cpu.benchmark_abba(groups, Baseline, Candidate, stats, None, 2.0, time.monotonic() + 10,
                       report, lambda: None)
    assert report["arrays_equal"]
    assert [row["mode"] for row in report["trials"]] == list(cpu.MODES)
    assert [row["candidate_statistics"]["identity_calls"] for row in report["trials"]] == [0, 2, 2, 0]
    assert all(row["queue_wait_sum_seconds"] >= 0 for row in report["trials"])


def test_real_boxes_are_grouped_by_actual_candidate_calls(monkeypatch):
    from ego_pipeline.backends import common

    stats = _Stats()
    image = np.zeros((8, 8, 3), np.uint8)
    boxes = np.full((4, 2, 4), np.nan, np.float32)
    for index, side_length in enumerate((300, 350, 300, 350)):
        boxes[index, 0] = [0, 0, side_length, side_length]

    class Baseline:
        def __init__(self, cfg, image, boxes, sides, **kwargs):
            self.image, self.boxes, self.sides = image, boxes, sides

        def __getitem__(self, index):
            return {"img": self.image.copy(), "right": self.sides[index].copy()}

    class Candidate(Baseline):
        def __getitem__(self, index):
            if self.boxes[index, 2] < 320:
                stats.values["identity_calls"] += 1
            else:
                stats.values["gaussian_calls"] += 1
            return super().__getitem__(index)

    def frames(req, *, selected, decoder_threads):
        for index in sorted(selected):
            yield index, image.copy()

    monkeypatch.setattr(common, "iter_video_frames", frames)
    monkeypatch.setattr(common, "rectified_frame", lambda frame, camera: frame)
    groups, digest, byte_count = cpu.classify_real_cases(
        Baseline, Candidate, stats, None, 2.0, 2, boxes,
        {"frame_start": 0, "calibration": {"camera": {}}}, {}, time.monotonic() + 10)
    assert len(groups["radius_zero"]) == len(groups["radius_positive"]) == 2
    assert len(digest) == 64 and byte_count > 0


def gaussian(image, *, sigma, channel_axis, preserve_range):
    assert channel_axis == 2 and preserve_range is True and sigma > 0
    return image.astype(np.float64, copy=True)


class _OfficialLikeDataset:
    def __init__(self, cfg, image, boxes, sides, **kwargs):
        self.img = image
        self.downsampling_factor = (boxes[0, 2] - boxes[0, 0]) / 256

    def __getitem__(self, index):
        cvimg = self.img.copy()
        downsampling_factor = self.downsampling_factor
        if downsampling_factor > 1.1:
            cvimg = gaussian(cvimg, sigma=(downsampling_factor-1)/2, channel_axis=2, preserve_range=True)
        return {"img": cvimg}


def test_direct_cost_uses_official_sigma_and_reports_net_of_conversion(monkeypatch):
    monkeypatch.setattr(cpu, "function_ast_sha256", lambda function: cpu.OFFICIAL_GETITEM_AST_SHA256)
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    cases = [(image, np.array([0, 0, 300, 300], np.float32), 0)]
    result = cpu.direct_identity_cost(cases, _OfficialLikeDataset, None, 2.0, time.monotonic() + 10)
    assert result["cases"] == 1 and result["arrays_equal"]
    assert [row["mode"] for row in result["trials"]] == list(cpu.MODES)
    assert all(row["sigma"] == (300 / 256 - 1) / 2 for row in result["trials"])
    assert result["net_saved_median_seconds"] == (
        result["gaussian_median_seconds"] - result["conversion_median_seconds"])
    assert np.array_equal(image, np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3))


def test_direct_cost_rejects_unknown_official_source():
    with pytest.raises(cpu.CropMemoryAuditError, match="AST 不匹配"):
        cpu.official_gaussian_probe(_OfficialLikeDataset)


def test_gpu_saved_arrays_compare_nan_payload_and_zero_sign(tmp_path):
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    np.savez(left, value=np.array([0.0, np.nan], np.float32))
    np.savez(right, value=np.array([-0.0, np.nan], np.float32))
    result = gpu.compare_saved_arrays(left, right)
    assert not result["arrays_equal"] and result["differences"]["value"] == "bytes_changed"


@pytest.mark.parametrize("config", [
    {"crop_identity_candidate": 1}, {"crop_roi_candidate": True},
    {"crop_memory_candidate": True}, {"crop_workers": 8},
    {"cooperative_feed": True},
])
def test_gpu_rejects_other_execution_changes(config):
    with pytest.raises(ValueError):
        gpu.validate_config(config)


def test_gpu_abba_only_switches_identity_and_compares_all_arrays(tmp_path):
    from test_benchmark_crop_workers import FakeBackend, request

    clock = [100.0]

    class IdentityFake(FakeBackend):
        def run_with_metrics(self, req):
            mode = self.config["crop_identity_candidate"]
            artifacts, metrics = super().run_with_metrics(req)
            metrics.update(crop_identity_candidate=mode)
            if mode:
                metrics.update(crop_identity_calls=15, crop_gaussian_calls=18,
                               crop_fallback_calls=0, crop_identity_conversion_sum_s=.2,
                               crop_gaussian_sum_s=.8, crop_warp_sum_s=.4,
                               crop_tensor_sum_s=.1, crop_queue_wait_sum_s=.3)
            return artifacts, metrics

    fake = IdentityFake(clock)
    result = gpu.run_micro(request(tmp_path, count=601), fake.config,
                           tmp_path / "identity", 500, backend=fake, clock=lambda: clock[0])
    assert result["status"] == "complete" and result["arrays_equal"]
    assert [row["crop_identity_candidate"] for row in result["trials"]] == list(gpu.TRIAL_MODES)
    assert len({req["output_dir"] for req in fake.requests}) == 4
    assert all(len(req["timestamps_s"]) == 600 for req in fake.requests)
    assert fake.config == {**gpu._workers.FIXED_CONFIG, "crop_workers": 4}
    assert json.loads((tmp_path / "identity" / "comparison.json").read_text())["status"] == "complete"


def test_gpu_missing_identity_hits_fails_closed(tmp_path):
    from test_benchmark_crop_workers import FakeBackend, request

    clock = [100.0]

    class NoHit(FakeBackend):
        def run_with_metrics(self, req):
            artifacts, metrics = super().run_with_metrics(req)
            metrics.update(crop_identity_candidate=self.config["crop_identity_candidate"])
            if self.config["crop_identity_candidate"]:
                metrics.update(crop_identity_calls=0, crop_gaussian_calls=1, crop_fallback_calls=0)
            return artifacts, metrics

    fake = NoHit(clock)
    result = gpu.run_micro(request(tmp_path, count=600), fake.config,
                           tmp_path / "identity", 500, backend=fake, clock=lambda: clock[0])
    assert result["status"] == "failed" and len(fake.requests) == 2
    assert "没有命中" in result["error"]


def test_gpu_supervisor_reaps_only_its_child_on_hard_timeout(tmp_path):
    output = tmp_path / "hard-timeout"
    code = gpu.supervise([sys.executable, "-c", "import time; time.sleep(30)"], 1, output)
    state = json.loads((output / "supervisor.json").read_text())
    assert code == 124
    assert state["status"] == "hard_timeout" and state["child_reaped"]
    with pytest.raises(FileExistsError):
        gpu.supervise([sys.executable, "-c", "pass"], 1, output)


def _fake_proc_stat(pid, comm, state, pgrp, session, starttime):
    fields = [state, "1", str(pgrp), str(session), *(["0"] * 15), str(starttime)]
    return f"{pid} ({comm}) " + " ".join(fields)


def test_gpu_proc_scan_checks_session_starttime_and_zombies(tmp_path):
    root = {"pid": 100, "starttime_ticks": 500}
    for pid, state in ((101, "S"), (102, "Z")):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "stat").write_text(_fake_proc_stat(pid, "python (worker)", state, 100, 100, 501))
    members = gpu._owned_group_members(root, proc_root=tmp_path)
    assert [(member["pid"], member["starttime_ticks"]) for member in members] == [(101, 501)]
    assert gpu._proc_identity(101, proc_root=tmp_path)["pgrp"] == 100

    (tmp_path / "101" / "stat").write_text(_fake_proc_stat(101, "worker", "S", 100, 999, 501))
    with pytest.raises(RuntimeError, match="身份不匹配"):
        gpu._owned_group_members(root, proc_root=tmp_path)
    (tmp_path / "101" / "stat").write_text(_fake_proc_stat(101, "worker", "S", 100, 100, 499))
    with pytest.raises(RuntimeError, match="身份不匹配"):
        gpu._owned_group_members(root, proc_root=tmp_path)


def test_gpu_supervisor_checks_descendants_after_child_exits(monkeypatch, tmp_path):
    class FinishedChild:
        pid = 100
        returncode = 0

        def wait(self, timeout):
            return 0

        def poll(self):
            return 0

    root = {"pid": 100, "pgrp": 100, "session": 100, "starttime_ticks": 500}
    member = {"pid": 101, "pgrp": 100, "session": 100,
              "starttime_ticks": 501, "state": "S"}
    signals = []
    monkeypatch.setattr(gpu.subprocess, "Popen", lambda *args, **kwargs: FinishedChild())
    monkeypatch.setattr(gpu, "_proc_identity", lambda pid: root)
    monkeypatch.setattr(gpu, "_owned_group_members", lambda identity: [member])
    monkeypatch.setattr(gpu, "_wait_for_group_exit", lambda identity, timeout: [])
    monkeypatch.setattr(gpu.os, "killpg", lambda pgid, sig: signals.append((pgid, sig)))

    output = tmp_path / "finished-parent"
    assert gpu.supervise(["unused"], 3, output) == 125
    state = json.loads((output / "supervisor.json").read_text())
    assert state["status"] == "descendants_cleaned" and state["cleanup_verified"]
    assert state["term_targets"] == [member] and state["remaining_members"] == []
    assert signals == [(100, gpu.signal.SIGTERM)]


def test_gpu_supervisor_never_signals_unverified_group(monkeypatch, tmp_path):
    class FinishedChild:
        pid = 100
        returncode = 0

        def wait(self, timeout):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(gpu.subprocess, "Popen", lambda *args, **kwargs: FinishedChild())
    monkeypatch.setattr(gpu, "_proc_identity", lambda pid: {
        "pid": 100, "pgrp": 999, "session": 999, "starttime_ticks": 500})
    monkeypatch.setattr(gpu.os, "killpg", lambda *args: pytest.fail("未核实的进程组不能收到信号"))
    output = tmp_path / "unverified"
    assert gpu.supervise(["unused"], 3, output) == 125
    state = json.loads((output / "supervisor.json").read_text())
    assert state["status"] == "cleanup_failed" and not state["cleanup_verified"]
    assert state["root_identity"] is None and state["remaining_members"] is None


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="需要 Linux /proc")
def test_gpu_supervisor_cleans_descendant_after_parent_exits(tmp_path):
    output = tmp_path / "exited-parent"
    code = ("import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); "
            "time.sleep(.1)")
    result = gpu.supervise([sys.executable, "-c", code], 3, output)
    state = json.loads((output / "supervisor.json").read_text())
    assert result == 125
    assert state["status"] == "descendants_cleaned"
    assert state["child_reaped"] and state["cleanup_verified"]
    assert state["term_targets"] and not state["remaining_members"]
    assert all("starttime_ticks" in member for member in state["term_targets"])


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="需要 Linux /proc")
def test_gpu_supervisor_timeout_cleans_whole_group(tmp_path):
    output = tmp_path / "group-timeout"
    code = ("import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); "
            "time.sleep(5)")
    result = gpu.supervise([sys.executable, "-c", code], 1, output)
    state = json.loads((output / "supervisor.json").read_text())
    assert result == 124 and state["status"] == "hard_timeout"
    assert state["child_reaped"] and state["cleanup_verified"]
    assert len(state["term_targets"]) >= 2 and not state["remaining_members"]
