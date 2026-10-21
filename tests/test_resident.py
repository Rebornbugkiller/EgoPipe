from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ego_pipeline.backends import get_backend
from ego_pipeline.backends.common import BackendError
from ego_pipeline.backends.resident import (
    ResidentCommandBackend,
    ResidentServicePool,
    process_identity,
    resident_argv,
)
from ego_pipeline.model_versions import freeze_model_versions

MOCK = '''
import json, os, sys, time
from pathlib import Path
from ego_pipeline.backends.bridge import serve

class Model:
    def __init__(self):
        self.model = None
    def _load(self):
        if self.model is None:
            print("model loaded; this is not JSON protocol", flush=True)
            self.model = object()
    def run(self, request):
        self._load()
        if request.get("die"):
            os._exit(19)
        if request.get("sleep"):
            time.sleep(request["sleep"])
        if request.get("invalid"):
            raise ValueError("deterministic invalid input")
        result = dict(request["calibration"])
        result["diagnostics"] = {"source": request["video_path"], "frames": len(request["timestamps_s"])}
        path = Path(request["output_dir"]) / "calibration.json"
        path.write_text(json.dumps(result))
        return {"calibration": str(path)}

serve(Model(), int(sys.argv[-1]))
'''


def configuration(tmp_path, **changes):
    script = tmp_path / "mock.py"
    script.write_text(MOCK)
    return {
        "argv": [sys.executable, str(script), "{control_fd}"],
        "runtime_dir": str(tmp_path / "runtime"),
        "env": {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        **changes,
    }


def request(tmp_path, name="a", frames=3, **changes):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return {
        "video_path": name,
        "timestamps_s": [i / 30 for i in range(frames)],
        "frame_start": 0,
        "frame_end": frames,
        "output_dir": str(tmp_path),
        "calibration": {"source": "provided", "camera": {
            "width": 100, "height": 100, "fx": 100, "fy": 100, "cx": 50, "cy": 50,
            "distortion_model": "pinhole", "distortion": [],
        }},
        **changes,
    }


def test_resident_a_b_a_loads_once_and_retains_request_identity(tmp_path):
    backend = get_backend("resident_command", configuration(tmp_path))
    try:
        records, identities = [], []
        for i, name in enumerate(("A", "B", "A")):
            result = backend.run(request(tmp_path / str(i), name, frames=i + 2))
            records.append(json.loads(Path(result["calibration"]).read_text()))
            identities.append(dict(backend.identity))
            assert backend.last_metrics["model_loads"] == (1 if i == 0 else 0)
            assert backend.last_metrics["model_loads_total"] == 1
        assert [r["diagnostics"]["source"] for r in records] == ["A", "B", "A"]
        assert [r["diagnostics"]["frames"] for r in records] == [2, 3, 4]
        assert identities[0] == identities[1] == identities[2]
        assert backend.starts == 1
        log = next((tmp_path / "runtime").glob("*.log")).read_text()
        assert log.count("model loaded") == 1
    finally:
        identity = backend.identity
        backend.close()
    assert not backend.alive
    assert process_identity(identity["pid"]) != identity
    events = [json.loads(line) for line in (tmp_path / "runtime" / "lifecycle.jsonl").read_text().splitlines()]
    assert len([r for r in events if r["event"] == "request_succeeded"]) == 3
    assert events[-1]["event"] == "stopped"


def test_resident_dead_process_can_restart_only_on_next_attempt(tmp_path):
    backend = ResidentCommandBackend(configuration(tmp_path))
    try:
        with pytest.raises((EOFError, BackendError)):
            backend.run(request(tmp_path / "crash", die=True))
        assert not backend.alive
        result = backend.run(request(tmp_path / "ok"))
        assert Path(result["calibration"]).is_file()
        assert backend.starts == 2
        assert backend.last_metrics["model_loads_total"] == 1
    finally:
        backend.close()


def test_resident_timeout_only_cleans_owned_process(tmp_path):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    backend = ResidentCommandBackend(configuration(tmp_path, timeout_s=0.1, shutdown_timeout_s=0.1))
    try:
        with pytest.raises(TimeoutError):
            backend.run(request(tmp_path / "slow", sleep=5))
        assert not backend.alive
        assert unrelated.poll() is None
    finally:
        backend.close()
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_resident_deterministic_error_remains_permanent(tmp_path):
    backend = ResidentCommandBackend(configuration(tmp_path))
    try:
        with pytest.raises(ValueError, match="deterministic invalid"):
            backend.run(request(tmp_path / "bad", invalid=True))
        assert backend.starts == 1
        assert not backend.alive
    finally:
        backend.close()


def test_resident_refuses_wrong_request_id_and_old_response(tmp_path):
    cfg = configuration(tmp_path)
    script = tmp_path / "wrong.py"
    script.write_text('''
import json, os, sys, socket
from ego_pipeline.backends.resident import PROTOCOL_VERSION, ControlReader, process_identity, send_message
c=socket.socket(fileno=int(sys.argv[-1]))
send_message(c, {"version":1,"op":"ready","identity":process_identity(os.getpid()),"service_id":os.environ["EGO_SERVICE_ID"]})
m=ControlReader(c).receive()
send_message(c, {"version":1,"op":"result","request_id":"stale-id","status":"succeeded"})
''')
    cfg["argv"][1] = str(script)
    backend = ResidentCommandBackend(cfg)
    req = request(tmp_path / "output")
    (Path(req["output_dir"]) / "response.json").write_text('{"request_id":"stale-id"}')
    try:
        with pytest.raises(BackendError, match="request_id"):
            backend.run(req)
        assert not (Path(req["output_dir"]) / "response.json").exists()
    finally:
        backend.close()


def test_legacy_bridge_argv_converts_without_shell():
    argv = ["python", "-m", "ego_pipeline.backends.bridge", "--backend", "wilor", "--config", "x",
            "--request", "{request}", "--response", "{response}"]
    assert resident_argv(argv) == argv[:-4] + ["--serve-fd", "{control_fd}"]
    with pytest.raises(ValueError):
        resident_argv("python foo.py")
    with pytest.raises(ValueError):
        resident_argv(["python", "script.py", "{request}", "{response}"])
    with pytest.raises(ValueError, match="model_revision"):
        freeze_model_versions({"hands": {"backend": "resident_command"}})


class FakeService:
    active = 0
    max_active = 0
    starts = 0

    def __init__(self, config):
        self.alive = True
        self.closed = False
        self.last_metrics = {}
        FakeService.starts += 1

    def run(self, request):
        self.last_metrics = {"cuda_memory_reserved_bytes": 4 * 1024**3,
                             "cuda_peak_reserved_bytes": 6 * 1024**3}
        FakeService.active += 1
        FakeService.max_active = max(FakeService.max_active, FakeService.active)
        time.sleep(0.02)
        FakeService.active -= 1
        return {"calibration": "dummy"}

    def close(self):
        self.closed = True
        self.alive = False


def test_pool_keeps_three_models_when_budget_allows_and_serializes_gpu(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    monkeypatch.setattr(resident, "ResidentCommandBackend", FakeService)
    FakeService.max_active = FakeService.starts = 0
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100, "max_services": 3})
    try:
        with ThreadPoolExecutor(3) as executor:
            list(executor.map(lambda key: pool.run(key, {}, {}, 20), ["hands", "camera", "calibration"] * 2))
        assert FakeService.max_active == 1
        assert FakeService.starts == 3
        assert pool.evictions == 0
    finally:
        pool.close()


def test_pool_evicts_only_idle_lru_when_peak_budget_exceeded(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    monkeypatch.setattr(resident, "ResidentCommandBackend", FakeService)
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100})
    pool.run("hands", {}, {}, 30)
    hands = pool.services["hands"]
    pool.run("camera", {}, {}, 30)
    camera = pool.services["camera"]
    pool.run("hands", {}, {}, 30)
    pool.run("calibration", {}, {}, 75)
    assert hands.alive and camera.closed
    assert set(pool.services) == {"hands", "calibration"}
    assert pool.evictions == 1
    with pytest.raises(ValueError, match="估计峰值"):
        pool.run("too-large", {}, {}, 81)
    pool.close()


def test_pool_uses_idle_footprint_instead_of_adding_three_inference_peaks(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    monkeypatch.setattr(resident, "ResidentCommandBackend", FakeService)
    FakeService.starts = 0
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100})
    try:
        for name, peak in [("camera", 64), ("hands", 24), ("calibration", 24), ("camera", 64)]:
            _, metrics = pool.run(name, {}, {}, peak)
        assert sum(pool.estimates.values()) == 112
        assert pool.evictions == 0
        assert FakeService.starts == 3
        assert set(pool.services) == {"camera", "hands", "calibration"}
        assert metrics["resident_other_idle_gib"] == 8
        assert all(item["source"] == "measured_reserved"
                   for item in metrics["resident_other_idle_footprints"].values())
    finally:
        pool.close()


def test_unknown_idle_memory_remains_conservative(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    class UnknownIdleService(FakeService):
        def run(self, request):
            result = super().run(request)
            self.last_metrics.pop("cuda_memory_reserved_bytes")
            return result

    monkeypatch.setattr(resident, "ResidentCommandBackend", UnknownIdleService)
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100})
    try:
        pool.run("camera", {}, {}, 64)
        camera = pool.services["camera"]
        pool.run("hands", {}, {}, 24)
        assert camera.closed
        assert pool.evictions == 1
    finally:
        pool.close()


def test_measured_peak_breach_evicts_service_and_next_task_refuses_underestimate(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident

    class HighPeakService(FakeService):
        def run(self, request):
            result = super().run(request)
            self.last_metrics["cuda_peak_reserved_bytes"] = 90 * 1024**3
            return result

    monkeypatch.setattr(resident, "ResidentCommandBackend", HighPeakService)
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100})
    _, metrics = pool.run("camera", {}, {}, 64)
    assert metrics["resident_peak_exceeded_budget"]
    assert pool.evictions == 1 and not pool.services
    with pytest.raises(ValueError, match="估计峰值"):
        pool.run("camera", {}, {}, 64)
    pool.close()


def test_idle_cache_cleanup_keeps_live_model_and_records_released_memory(tmp_path, monkeypatch):
    from ego_pipeline.backends.bridge import BackendProfiler

    class CUDA:
        reserved = 64 * 1024**3
        calls = 0

        def synchronize(self):
            pass

        def reset_peak_memory_stats(self):
            pass

        def memory_reserved(self):
            return self.reserved

        def empty_cache(self):
            self.calls += 1
            self.reserved = 4 * 1024**3

        def max_memory_reserved(self):
            return 64 * 1024**3

        def max_memory_allocated(self):
            return 63 * 1024**3

    class Backend:
        def __init__(self):
            self.model = None

        def _load(self):
            if self.model is None:
                self.model = object()

        def run(self, req):
            self._load()
            target = Path(req["output_dir"]) / "calibration.json"
            target.write_text(json.dumps(req["calibration"]))
            cuda.reserved = 64 * 1024**3
            return {"calibration": str(target)}

    cuda = CUDA()
    monkeypatch.setattr(BackendProfiler, "_cuda", staticmethod(lambda: cuda))
    backend = Backend()
    profiler = BackendProfiler(backend, release_idle_cuda_cache=True)
    models = []
    for i, source in enumerate(["A", "B", "A"]):
        _, metrics = profiler.run(request(tmp_path / str(i), source))
        models.append(backend.model)
        assert metrics["cuda_peak_reserved_bytes"] == 64 * 1024**3
        assert metrics["cuda_memory_reserved_bytes"] == 4 * 1024**3
        assert metrics["idle_cuda_cache_released_bytes"] == 60 * 1024**3
    assert models[0] is models[1] is models[2]
    assert profiler.loads == 1
    assert cuda.calls == 3


def test_pool_refuses_external_pressure_and_less_than_twenty_percent_reserve(tmp_path):
    with pytest.raises(ValueError, match="20%"):
        ResidentServicePool(tmp_path, {"reserve_fraction": 0.1})
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100, "gpu_free_memory_gb": 30})
    with pytest.raises(BackendError, match="显存不足"):
        pool.run("camera", {}, {}, 20)
    assert not pool.services


def test_pool_default_budget_is_not_a_fractional_gpu_scheduler(tmp_path):
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100})
    with pytest.raises(ValueError, match="声明"):
        pool.run("unknown", {}, {}, 0)
    with pytest.raises(ValueError, match="1 至 3"):
        ResidentServicePool(tmp_path, {"max_services": 7})


def test_operator_restores_committed_resident_success_without_starting_model(tmp_path, monkeypatch):
    from ego_pipeline import store
    from ego_pipeline.config import load_config
    from ego_pipeline.contracts import Resources, Task, file_digest
    from ego_pipeline.operators import OperatorRunner

    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture-not-decoded-by-mock")
    req = request(tmp_path / "unused")
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps({"timestamps_s": req["timestamps_s"], "width": 100,
                                      "height": 100, "frame_count": 3}))
    cfg = configuration(tmp_path)
    cfg["backend"] = "resident_command"
    script = Path(cfg["argv"][1])
    script.write_text(MOCK.replace('result = dict(request["calibration"])',
                                  'result = ' + repr(req["calibration"])))
    task = Task("sample", "calibration", {
        "session": {"video_path": str(source)},
        "fingerprints": {"video_path": file_digest(source)}, "index_path": str(index_path),
    }, cfg, resources=Resources(gpus=1, gpu_memory_gb=8))
    execution = {**load_config(), "retry_backoff_s": 0,
                 "resident_policy": {"gpu_total_memory_gb": 100}}
    runner = OperatorRunner(str(tmp_path / "output"), execution)
    original = store.write_json

    def fail_after_success_commit(path, value):
        original(path, value)
        if Path(path).name == "success.json":
            raise OSError("simulated death after atomic success commit")

    monkeypatch.setattr(store, "write_json", fail_after_success_commit)
    try:
        first = runner.run(task.to_dict())
        assert first["status"] == "succeeded"
        assert first["metrics"]["model_loads"] == 1
    finally:
        runner.close()
    restarted = OperatorRunner(str(tmp_path / "output"), execution)
    second = restarted.run(task.to_dict())
    assert second["status"] == "succeeded" and second["cached"]
    assert restarted.resident_pool is None
    restarted.close()


def test_service_rejects_cross_attempt_response_path(tmp_path):
    # 直接协议注入，确保服务也检验路径，而不只靠调用者校验。
    from ego_pipeline.backends.resident import PROTOCOL_VERSION, send_message

    backend = ResidentCommandBackend(configuration(tmp_path))
    backend._start()
    req = request(tmp_path / "attempt")
    request_path = Path(req["output_dir"]) / "request.json"
    request_path.write_text(json.dumps(req))
    target = tmp_path / "outside-response.json"
    try:
        send_message(backend.channel, {"version": PROTOCOL_VERSION, "op": "run", "request_id": "injection",
                                       "request": str(request_path), "response": str(target)})
        response = backend.reader.receive(timeout_s=2)
        assert response["status"] == "failed"
        assert response["error_type"] == "ValueError"
        assert not target.exists()
    finally:
        backend.close()


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="Linux process-group ownership audit")
def test_leader_death_cleans_owned_descendant_only(tmp_path):
    cfg = configuration(tmp_path, shutdown_timeout_s=0.1)
    script = Path(cfg["argv"][1])
    script.write_text(MOCK.replace('os._exit(19)', '''
            import subprocess
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            (Path(request["output_dir"]) / "child.json").write_text(json.dumps({"pid": child.pid}))
            os._exit(19)'''))
    backend = ResidentCommandBackend(cfg)
    req = request(tmp_path / "crash", die=True)
    try:
        with pytest.raises((EOFError, BackendError)):
            backend.run(req)
        child_pid = json.loads((Path(req["output_dir"]) / "child.json").read_text())["pid"]
        stat = Path(f"/proc/{child_pid}/stat")
        deadline = time.monotonic() + 3
        while stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        events = [json.loads(line) for line in (tmp_path / "runtime" / "lifecycle.jsonl").read_text().splitlines()]
        stopped = [event for event in events if event['event'] == 'stopped']
        assert len(stopped) == 1 and stopped[0]['cleanup_remaining'] == []
        assert not backend.alive
    finally:
        backend.close()


def test_resident_cannot_override_assigned_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    cfg = configuration(tmp_path)
    cfg["env"]["CUDA_VISIBLE_DEVICES"] = "3"
    backend = ResidentCommandBackend(cfg)
    with pytest.raises(ValueError, match="覆盖工作槽"):
        backend.run(request(tmp_path / "output"))
    assert backend.starts == 0
    backend.close()


def test_resident_two_requests_finish_out_of_order_without_metric_leaks(tmp_path):
    cfg = configuration(tmp_path, max_concurrent_requests=2)
    script = Path(cfg["argv"][1])
    script.write_text(MOCK.replace("    def run(self, request):", """    def run_with_metrics(self, request):
        return self.run(request), {"request_source": request["video_path"]}
    def run(self, request):"""))
    backend = ResidentCommandBackend(cfg)
    try:
        ready = backend.preload()
        assert ready["model_ready"] and ready["model_loads_total"] == 1
        with ThreadPoolExecutor(2) as workers:
            slow = workers.submit(backend.run_with_metrics, request(tmp_path / "slow", "A", sleep=0.3))
            time.sleep(0.03)
            fast = workers.submit(backend.run_with_metrics, request(tmp_path / "fast", "B", sleep=0.01))
            artifacts_b, metrics_b = fast.result(timeout=3)
            assert not slow.done()
            artifacts_a, metrics_a = slow.result(timeout=3)
        assert metrics_a["request_source"] == "A" and metrics_b["request_source"] == "B"
        assert json.loads(Path(artifacts_a["calibration"]).read_text())["diagnostics"]["source"] == "A"
        assert json.loads(Path(artifacts_b["calibration"]).read_text())["diagnostics"]["source"] == "B"
        assert metrics_a["model_loads_total"] == metrics_b["model_loads_total"] == 1
        events = [json.loads(line) for line in (tmp_path / "runtime/lifecycle.jsonl").read_text().splitlines()]
        assert [row["event"] for row in events].index("process_ready") < [row["event"] for row in events].index("model_ready")
    finally:
        backend.close()


def test_close_cancels_both_pending_requests_without_restart(tmp_path):
    cfg = configuration(tmp_path, max_concurrent_requests=2, shutdown_timeout_s=0.05)
    script = Path(cfg["argv"][1])
    script.write_text(MOCK.replace("    def run(self, request):", """    def run_with_metrics(self, request):
        return self.run(request), {}
    def run(self, request):"""))
    backend = ResidentCommandBackend(cfg)
    backend.preload()
    with ThreadPoolExecutor(2) as workers:
        futures = [workers.submit(backend.run_with_metrics, request(tmp_path / str(i), sleep=10))
                   for i in range(2)]
        time.sleep(0.05)
        backend.close()
        for future in futures:
            with pytest.raises(BackendError, match="停止|关闭"):
                future.result(timeout=2)
    assert backend.starts == 1 and not backend.alive
    with pytest.raises(BackendError, match="关闭"):
        backend.run(request(tmp_path / "later"))


def test_pool_concurrent_requests_cannot_evict_active_service(tmp_path, monkeypatch):
    import threading

    from ego_pipeline.backends import resident

    entered, release = threading.Event(), threading.Event()

    class HeldService(FakeService):
        def run(self, request):
            if request.get("hold"):
                entered.set()
                assert release.wait(2)
            return super().run(request)

    monkeypatch.setattr(resident, "ResidentCommandBackend", HeldService)
    pool = ResidentServicePool(tmp_path, {"gpu_total_memory_gb": 100, "cooperative_feed": True,
                                        "max_services": 1})
    try:
        with ThreadPoolExecutor(2) as workers:
            one = workers.submit(pool.run, "hands", {}, {"hold": True}, 20)
            assert entered.wait(1)
            service = pool.services["hands"]
            two = workers.submit(pool.run, "camera", {}, {}, 20)
            time.sleep(0.05)
            assert not two.done() and not service.closed
            assert pool.snapshot()["active_stages"] == ["hands"]
            release.set()
            one.result(timeout=2)
            two.result(timeout=2)
        assert service.closed and pool.evictions == 1
    finally:
        release.set()
        pool.close()


def test_concurrent_peak_budget_is_reserved_before_service_start(tmp_path, monkeypatch):
    from ego_pipeline.backends import resident
    def forbidden(*args, **kwargs):
        raise AssertionError('must reject memory budget before starting model')
    monkeypatch.setattr(resident, 'ResidentCommandBackend', forbidden)
    pool = ResidentServicePool(tmp_path, {'gpu_total_memory_gb': 80, 'cooperative_feed': True})
    try:
        with pytest.raises(ValueError, match='并发 2'):
            pool.run('hands', {'max_concurrent_requests': 2}, {}, 33)
    finally:
        pool.close()
