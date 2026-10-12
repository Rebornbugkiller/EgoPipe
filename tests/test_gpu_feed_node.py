import importlib.util
import json
import os
import signal
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("gpu_feed_node", SCRIPTS / "gpu_feed_node.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


@pytest.fixture(autouse=True)
def isolate_supervisor_process_state(monkeypatch):
    # 生产监督器独占进程；单元测试在pytest进程里调用，必须恢复环境与信号。
    monkeypatch.setattr(os, "environ", os.environ.copy())
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


class Clock:
    def __init__(self):
        self.now = 100.
    def time(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def request(op, number, root):
    return {"suite_id": "suite", "request_id": number, "op": op, "phase": op,
            "phase_root": str(root / op), "deadline_unix_s": 102., "payload": {"requests": [{}]}}


def test_worker_file_protocol_reuses_executor_and_preserves_fresh_micro_directory(tmp_path, monkeypatch):
    """走真实worker收件/回件循环，只把模型执行器替换成CPU桩。"""
    import ego_pipeline.async_executor as executor_module
    import ego_pipeline.config as config_module
    import ego_pipeline.model_versions as versions_module

    clock = Clock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(config_module, "load_config", lambda _: {"cluster": {}, "stages": {}})
    monkeypatch.setattr(versions_module, "freeze_model_versions", lambda value: value)
    events = []
    class Slot:
        kind = "geometry"
        def __init__(self):
            self.worker = self
        def micro(self, requests, root, deadline):
            assert not Path(root).exists()
            Path(root).mkdir(parents=True)
            events.append("micro")
            return {"arrays_equal": True, "median_seconds": .1}
    class Executor:
        ray = None
        def __init__(self, root, config):
            events.append("executor_created")
            self.slots = [Slot()]
        def preload(self):
            events.append("preload")
            future = Future()
            future.set_result({"model_ready": True})
            return [future]
        def close(self):
            events.append("close")
    monkeypatch.setattr(executor_module, "StreamingExecutor", Executor)
    control = tmp_path / "control"
    (control / "work").mkdir(parents=True)
    config = tmp_path / "node.json"
    config.write_text(json.dumps({"pipeline_config": "unused", "runtime_root": str(tmp_path / "runtime")}))
    for number, op in (("01", "preload"), ("02", "micro"), ("03", "preload")):
        (control / "work" / f"{number}.request.json").write_text(json.dumps(request(op, number, tmp_path)))
    mod.worker(SimpleNamespace(config=config, request_dir=control, suite_id="suite", node_id="a",
                               suite_deadline_unix_s=102.))
    values = [json.loads((control / "work" / f"{number}.response.json").read_text()) for number in ("01", "02", "03")]
    assert [value["status"] for value in values] == ["succeeded", "succeeded", "failed"]
    assert values[1]["gates"]["arrays_equal"]
    assert "重复预热" in values[2]["error"]
    assert events == ["executor_created", "preload", "micro", "close"]


def test_same_process_rejects_pid_reuse_and_dead_process():
    identity = {"pid": 10, "start_ticks": 100}
    assert mod.same_process(identity, reader=lambda _: SimpleNamespace(start_ticks=100, state="S"))
    assert not mod.same_process(identity, reader=lambda _: SimpleNamespace(start_ticks=101, state="S"))
    assert not mod.same_process(identity, reader=lambda _: SimpleNamespace(start_ticks=100, state="Z"))
    assert not mod.same_process(identity, reader=lambda _: None)


def test_suite_heartbeat_is_fenced_and_expires(tmp_path):
    folder = tmp_path / "control" / "node"
    folder.mkdir(parents=True)
    args = SimpleNamespace(request_dir=folder, suite_id="one")
    heartbeat = tmp_path / "suite-heartbeat.json"
    assert not mod.suite_alive(args, now=100)
    heartbeat.write_text(json.dumps({"suite_id": "one", "timestamp": 90, "status": "running"}))
    assert mod.suite_alive(args, now=100)
    assert not mod.suite_alive(args, now=106)
    args.suite_id = "two"
    assert not mod.suite_alive(args, now=100)


def test_guard_cleans_dead_owner_but_never_signals_reused_pid(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    config = tmp_path / "node.json"
    config.write_text(json.dumps({"runtime_root": str(runtime)}))
    owner = mod.ProcessIdentity(10, 100, 1, 10, "S")
    child = mod.ProcessIdentity(11, 101, 10, 11, "S")
    reused = mod.ProcessIdentity(12, 999, 1, 12, "S")
    (runtime / "node-owner.json").write_text(json.dumps(mod.asdict(owner)))
    (runtime / "components.json").write_text(json.dumps([{"identity": mod.asdict(child),
        "ownership_token": "secret", "known": [mod.asdict(child),
        mod.asdict(mod.ProcessIdentity(12, 102, 10, 12, "S"))]}]))
    clock = Clock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "same_process", lambda _: False)
    alive = {11: child, 12: reused}
    def tree(root, roots, **kwargs):
        return mod.RoundProcessTreeOriginal(root, roots, ownership_token=kwargs["ownership_token"],
            owner_pid=10, owner_session=10, reader=alive.get, table_reader=lambda: dict(alive),
            token_reader=lambda pid, token: pid == 11)
    monkeypatch.setattr(mod, "RoundProcessTreeOriginal", mod.RoundProcessTree, raising=False)
    monkeypatch.setattr(mod, "RoundProcessTree", tree)
    signals = []
    def signal_checked(identity, sig):
        signals.append(identity.pid)
        alive.pop(identity.pid, None)
        return "sent"
    monkeypatch.setattr(mod, "send_checked_signal", signal_checked)
    mod.guard(SimpleNamespace(config=config, suite_deadline_unix_s=200))
    assert signals == [11]
    assert 12 in alive
    value = json.loads((runtime / "guard-cleanup.json").read_text())
    assert value["owned_processes_stopped"] is True


def test_guard_does_not_skip_failed_primary_cleanup(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    config = tmp_path / "node.json"
    config.write_text(json.dumps({"runtime_root": str(runtime)}))
    (runtime / "node-owner.json").write_text(json.dumps({"pid": 10, "start_ticks": 100}))
    (runtime / "cleanup.json").write_text(json.dumps({"owned_processes_stopped": False}))
    monkeypatch.setattr(mod, "same_process", lambda _: False)
    mod.guard(SimpleNamespace(config=config, suite_deadline_unix_s=mod.time.time()+10))
    assert (runtime / "guard-cleanup.json").exists()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="需要 Linux /proc")
def test_node_replies_to_late_close_after_deadline_cleanup(tmp_path, monkeypatch):
    import ego_pipeline.config as config_module

    clock = Clock()
    control = tmp_path / "control" / "node"
    control.mkdir(parents=True)
    runtime = tmp_path / "runtime"
    config = tmp_path / "node.json"
    config.write_text(json.dumps({"runtime_root": str(runtime), "pipeline_config": "unused"}))
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "enable_subreaper", lambda: None)
    class Sampler:
        def __init__(self, path):
            self.path = path
        def start(self):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("{}\n")
        def close(self, **kwargs):
            return True
    monkeypatch.setattr(mod, "ResourceSampler", Sampler)
    monkeypatch.setattr(config_module, "load_config", lambda _: {"resident_policy": {"load_gate_dir": str(tmp_path / "gate")}})
    monkeypatch.setattr(mod, "process_identity", lambda pid: mod.ProcessIdentity(pid, pid + 100, 1, pid, "S"))
    clean = []
    def cleanup(process, tree, **kwargs):
        clean.append(process.pid)
        return {"verified_stopped": True, "remaining": []}
    monkeypatch.setattr(mod, "cleanup_wave", cleanup)
    class Process:
        pid_next = 9000
        def __init__(self, *args, **kwargs):
            self.pid = Process.pid_next
            Process.pid_next += 1
            if self.pid == 9001:
                clock.now = 112.
        def poll(self):
            return None
        def wait(self, **kwargs):
            return 0
    monkeypatch.setattr(mod.subprocess, "Popen", Process)
    original_sleep = clock.sleep
    def sleep(seconds):
        original_sleep(seconds)
        value = request("close", "late", tmp_path)
        (control / "late.request.json").write_text(json.dumps(value))
    clock.sleep = sleep
    # 启动过程中时间进入固定收尾区；不能再处理新GPU请求，但应接收稍后到达的close。
    mod.supervise(SimpleNamespace(config=config, request_dir=control, suite_id="suite", node_id="node",
                                  suite_deadline_unix_s=171.))
    assert clean == [9001]
    value = json.loads((control / "late.response.json").read_text())
    assert value["gates"]["owned_processes_stopped"]
    assert value["status"] == "succeeded"
    assert clock.time() < 171
