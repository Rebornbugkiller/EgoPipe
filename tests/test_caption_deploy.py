import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


server = module("caption_server")
pilot = module("prepare_caption_pilot")


def card(index=0, *, used=0, processes=None):
    return {"index": str(index), "uuid": f"GPU-{index}", "name": "NVIDIA A800-SXM4-80GB",
            "driver_version": "580.82", "memory_total_mib": 81920, "memory_used_mib": used,
            "processes": processes or []}


def config():
    return server.load_settings(Path(__file__).parents[1] / "configs/caption-cosmos.yaml")


def test_server_dry_run_is_read_only_and_loads_reasoner_only(tmp_path):
    runtime = tmp_path / "runtime"
    result = server.serve(config(), "/opt/caption/bin/python", ["0", "1", "2", "3"], runtime,
                          tmp_path, inventory=[card(i) for i in range(4)])
    assert not runtime.exists()
    argv = result["command"]
    assert argv[argv.index("--tensor-parallel-size") + 1] == "4"
    assert "Cosmos3ReasonerForConditionalGeneration" in argv[argv.index("--hf-overrides") + 1]
    assert argv[argv.index("--revision") + 1] == config()["model"]["revision"]
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "--omni" not in argv


@pytest.mark.parametrize("requested", [["0", "GPU-0"], ["0"] * 4, ["0", "1", "2"], list("01234")])
def test_duplicate_or_too_many_gpus_rejected(requested):
    with pytest.raises(ValueError):
        server.select_gpus([card(i) for i in range(5)], requested)


def test_busy_gpu_and_unsafe_media_root_rejected(tmp_path):
    with pytest.raises(ValueError, match="已被占用"):
        server.select_gpus([card(used=2000)], ["0"])
    with pytest.raises(ValueError, match="已被占用"):
        server.select_gpus([card(processes=[{"pid": 123, "user": "other"}])], ["0"])
    with pytest.raises(ValueError, match="整个文件系统"):
        server.command_for(config(), "/opt/python", [card()], "/")
    cfg = config()
    cfg["model"]["base_url"] = "http://0.0.0.0:8001/v1"
    with pytest.raises(ValueError, match="loopback"):
        server.command_for(cfg, "/opt/python", [card()], tmp_path)
    old = card()
    old["driver_version"] = "550.163.01"
    with pytest.raises(ValueError, match="570.26"):
        server.select_gpus([old], ["0"])
    old["driver_version"] = "570.124.06"
    assert server.select_gpus([old], ["0"])


def test_preflight_reports_owners_without_environment_or_tokens():
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "--query-gpu=" in " ".join(argv):
            return SimpleNamespace(stdout="0, GPU-0, NVIDIA A800-SXM4-80GB, 580.82, 81920, 100\n")
        if "--query-compute-apps=" in " ".join(argv):
            return SimpleNamespace(stdout="GPU-0, 345, 100\n")
        return SimpleNamespace(stdout="owner\n")

    inventory = server.gpu_inventory(run)
    assert inventory[0]["processes"][0]["user"] == "owner"
    assert all("environ" not in " ".join(argv) for argv in calls)


def test_stop_requires_original_supervisor_identity(tmp_path, monkeypatch):
    (tmp_path / "service-state.json").write_text(json.dumps({"status": "running", "supervisor_pid": 123,
                                                            "supervisor_start_ticks": "old"}))
    monkeypatch.setattr(server, "_process_start", lambda _: "new")
    monkeypatch.setattr(server.os, "kill", lambda *_: pytest.fail("不能向被复用 PID 发送信号"))
    with pytest.raises(ValueError, match="身份已变化"):
        server.stop(tmp_path, True)


def test_runtime_inspection_only_returns_version_and_commit():
    info = {"python": "3.13.0", "packages": {"vllm": "0.19.1", "torch": "2.10.0+cu128", "transformers": "5.5.1"},
            "torch_cuda": "12.8", "plugin_commits": {"vllm-cosmos3": "a" * 40, "transformers-cosmos3": "a" * 40},
            "installed_packages": {"torch": "2.10.0+cu128", "transformers": "5.5.1", "vllm": "0.19.1"}}

    def run(*args, **kwargs):
        return SimpleNamespace(stdout=json.dumps(info))

    result = server.inspect_runtime("/opt/python", "nvidia/Cosmos3-Super", run)
    assert result["runtime_revision"] == "vllm-0.19.1-cu128-torch-2.10.0+cu128-transformers-5.5.1-cosmos3-" + "a" * 40
    original = result["runtime_content_sha256"]
    info["installed_packages"]["triton"] = "4.0"
    assert server.inspect_runtime("/opt/python", "nvidia/Cosmos3-Super", run)["runtime_content_sha256"] != original
    info["plugin_commits"]["transformers-cosmos3"] = None
    with pytest.raises(ValueError, match="源码 commit"):
        server.inspect_runtime("/opt/python", "nvidia/Cosmos3-Super", run)


def test_cuda_probe_checks_real_uuid_order_with_numeric_visibility():
    cards = [card(3), card(1)]
    environment = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "3,1"}
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=json.dumps({"devices": [{"ordinal": 0, "uuid": "3"},
                                                                 {"ordinal": 1, "uuid": "GPU-1"}]}))

    result = server.verify_cuda_devices("/opt/caption/python", cards, environment, run)
    assert calls[0][0][0] == "/opt/caption/python"
    assert calls[0][1]["env"] == environment
    assert calls[0][1]["timeout"] == 60
    assert result["cuda_visible_devices"] == "3,1"
    assert [device["uuid"] for device in result["devices"]] == ["GPU-3", "GPU-1"]


@pytest.mark.parametrize("devices", [
    [{"ordinal": 0, "uuid": "GPU-1"}, {"ordinal": 1, "uuid": "GPU-3"}],
    [{"ordinal": 0, "uuid": "GPU-3"}],
    [{"ordinal": 1, "uuid": "GPU-3"}, {"ordinal": 0, "uuid": "GPU-1"}],
    [{"ordinal": 0}],
])
def test_cuda_probe_rejects_wrong_mapping_or_incomplete_identity(devices):
    def run(*args, **kwargs):
        return SimpleNamespace(stdout=json.dumps({"devices": devices}))

    with pytest.raises(ValueError, match="UUID"):
        server.verify_cuda_devices("/opt/caption/python", [card(3), card(1)],
                                   {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "3,1"}, run)






def test_both_fixed_model_configs_load():
    folder = Path(__file__).parents[1] / "configs"
    for name in ("caption-cosmos.yaml", "caption-qwen.yaml"):
        cfg = server.load_settings(folder / name)
        assert cfg["sample_fps"] == 4
        assert cfg["refine_fps"] == 8
        assert len(cfg["model"]["revision"]) == 40


def test_supervisor_binds_running_and_finished_costs_to_same_instance(tmp_path, monkeypatch):
    cfg = config()
    cfg["model"]["base_url"] += "/"
    selected = card()
    selected["uuid"] = "GPU-caption-supervisor-unit-" + tmp_path.name
    monkeypatch.setattr(server, "gpu_inventory", lambda: [selected])
    runtime = {"runtime_revision": cfg["model"]["runtime_revision"], "runtime_content_sha256": "d" * 64}
    monkeypatch.setattr(server, "inspect_runtime", lambda *_: runtime)
    mapping = {"cuda_device_order": "PCI_BUS_ID", "cuda_visible_devices": "0",
               "devices": [{"ordinal": 0, "index": "0", "uuid": selected["uuid"]}]}
    probes = []

    def verify(python, cards, environment):
        probes.append((python, cards, environment.copy()))
        return mapping

    monkeypatch.setattr(server, "verify_cuda_devices", verify)
    original_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: True if str(path) == "/proc/self/stat" else original_is_file(path))
    monkeypatch.setattr(server, "_process_start", lambda pid: f"ticks-{pid}")

    class Child:
        pid = 987654
        returncode = 0

        def poll(self):
            return 0

    launched = []

    def popen(*args, **kwargs):
        launched.append(kwargs["env"])
        return Child()

    monkeypatch.setattr(server.subprocess, "Popen", popen)
    snapshots = []
    original_write = server.write_json

    def write(path, value):
        if Path(path).name == "service-accounting.json":
            snapshots.append(json.loads(json.dumps(value)))
        original_write(path, value)

    monkeypatch.setattr(server, "write_json", write)
    directory = tmp_path / "service"
    result = server.serve(cfg, sys.executable, [selected["uuid"]], directory, tmp_path,
                          execute=True, inventory=[selected])
    assert result["status"] == "exited"
    assert len(snapshots) == 2
    before, after = snapshots
    assert before["status"] == "running" and before["gpu_hours"] is None
    assert after["status"] == "exited" and after["gpu_hours"] >= 0
    for key in ("base_url", "processor_revision", "pid", "server_start_ticks", "started_at",
                "runtime_revision", "runtime_content_sha256"):
        assert before[key] == after[key]
    assert before["base_url"] == "http://127.0.0.1:8001/v1"
    assert before["server_start_ticks"] == "ticks-987654"
    assert before["processor_revision"] == cfg["model"]["processor_revision"]
    manifest = json.loads((directory / "runtime-manifest.json").read_text())
    assert manifest["runtime_content_sha256"] == "d" * 64
    assert manifest["cuda_mapping"] == mapping
    assert len(probes) == 1
    assert launched[0]["CUDA_VISIBLE_DEVICES"] == "0"
    assert launched[0]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert probes[0][2]["CUDA_VISIBLE_DEVICES"] == launched[0]["CUDA_VISIBLE_DEVICES"]


@pytest.mark.parametrize("failure", ["mapping", "busy_after_probe", "index_changed"])
def test_supervisor_never_launches_after_failed_gpu_identity_or_occupancy_check(tmp_path, monkeypatch, failure):
    selected = card()
    selected["uuid"] += "-" + tmp_path.name
    monkeypatch.setattr(server, "inspect_runtime", lambda *_: {
        "runtime_revision": config()["model"]["runtime_revision"], "runtime_content_sha256": "d" * 64})
    original_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: True if str(path) == "/proc/self/stat" else original_is_file(path))
    inspections = 0

    def inventory():
        nonlocal inspections
        inspections += 1
        observed = dict(selected)
        if inspections == 2 and failure == "busy_after_probe":
            observed["processes"] = [{"pid": 123, "user": "other"}]
        if inspections == 2 and failure == "index_changed":
            observed["index"] = "1"
        return [observed]

    monkeypatch.setattr(server, "gpu_inventory", inventory)

    def verify(*_):
        if failure == "mapping":
            raise ValueError("CUDA UUID 不匹配")
        return {}

    monkeypatch.setattr(server, "verify_cuda_devices", verify)
    monkeypatch.setattr(server.subprocess, "Popen", lambda *_, **__: pytest.fail("核验未通过不能启动模型"))
    with pytest.raises(ValueError):
        server.serve(config(), sys.executable, [selected["uuid"]], tmp_path / "service", tmp_path,
                     execute=True, inventory=[selected])
    assert not (tmp_path / "service/service-state.json").exists()


def test_pilot_uses_original_pts_and_never_pads_insufficient_sources(tmp_path, monkeypatch):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fixture")
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"session_id": "first", "video_path": str(video), "tags": ["occlusion"]}) + "\n")
    monkeypatch.setattr(pilot, "index_video", lambda _: {"start_s": 10, "end_s": 131})
    output = tmp_path / "pilot.jsonl"
    with pytest.raises(ValueError, match="只有 4"):
        pilot.prepare(manifest, output)
    assert not output.exists()
    result = pilot.prepare(manifest, output, count=4)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert result["count"] == 4
    assert sorted(row["start_s"] for row in rows) == [10, 40, 70, 100]
    assert len({row["session_id"] for row in rows}) == 4
    assert all(row["end_s"] - row["start_s"] == 30 for row in rows)
    assert all(row["pilot_stratum"] == "occlusion" for row in rows)
    assert video.read_bytes() == b"fixture"


def test_pilot_aliases_and_overlapping_input_ranges_do_not_duplicate_time(tmp_path, monkeypatch):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fixture")
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("\n".join(json.dumps({"session_id": f"source-{i}", "video_path": str(video),
                                               "start_s": start, "end_s": 135})
                                   for i, start in enumerate([10, 25])))
    monkeypatch.setattr(pilot, "index_video", lambda _: {"start_s": 10, "end_s": 135})
    with pytest.raises(ValueError, match="只有 4"):
        pilot.prepare(manifest, tmp_path / "pilot.jsonl", count=5)
