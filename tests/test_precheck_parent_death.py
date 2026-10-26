"""只终止测试自己创建的进程；不用模型、原片或远端服务。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ego_pipeline.precheck import analyzer, service

pytestmark = pytest.mark.skipif(os.name != "posix", reason="进程组和文件锁仅支持 POSIX")

WORKER = r"""
import json, os, subprocess, sys, time
from pathlib import Path
from ego_pipeline.precheck import analyzer, service
from ego_pipeline.store import write_json
request_path, destination, delay, release = sys.argv[1:]
destination=Path(destination)
original_terminate=analyzer._terminate_owned_group
if float(delay):
 def delayed_terminate():
  time.sleep(float(delay))
  original_terminate()
 analyzer._terminate_owned_group=delayed_terminate
def work(path, output, cfg, **kwargs):
 child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
 write_json(output/'entered.json',{'worker':service.process_identity(os.getpid()),
  'pgid':os.getpgid(0),'child':service.process_identity(child.pid),'entered_at':time.time()})
 count=0
 while not Path(release).exists():
  write_json(output/'heartbeat.json',{'counter':count,'time':time.time()})
  count+=1
  time.sleep(.03)
 child.terminate()
 child.wait(timeout=5)
 (output/'frame-timeline.jsonl').write_text('{"frame_index":0,"timestamp_s":0,"pts":0,"time_base":"1/10"}\n')
 return {'schema_version':'ego.precheck.v2','status':'complete','coverage':{'decode':'full'},
  'frame_timeline_path':'frame-timeline.jsonl',
  'issues':[],'media_invalid':False,'metadata':{'duration_s':1.,'start_s':0.,'end_s':1.,'frame_count':1,'last_frame_duration_s':1.},
  'metrics':{'duration_s':1.},'evidence':[],'cost':{'cpu_seconds':.01,'decode_bytes_read':1}}
analyzer.analyze=work
sys.argv=['synthetic-analyzer',request_path,str(destination)]
raise SystemExit(analyzer.main())
"""

CONTROLLER = r"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ego_pipeline.precheck import service
from ego_pipeline.precheck.settings import validate_settings
from ego_pipeline.store import write_json
root,worker,delay,source,release=map(str,sys.argv[1:])
root=Path(root)
original=service.subprocess.Popen
def launch(command,**kwargs):
 process=original([sys.executable,worker,*command[-2:],delay,release],**kwargs)
 if os.environ.get('SYNTHETIC_FAIL_LAUNCH_AUDIT'):
  write_json(root/'synthetic-launched.json',{'worker':service.process_identity(process.pid)})
 return process
service.subprocess.Popen=launch
if os.environ.get('SYNTHETIC_FAIL_LAUNCH_AUDIT'):
 original_write=service.write_json
 def fail_launch_audit(path,value):
  if Path(path).name=='worker-launch.json':raise OSError('synthetic launch audit failure')
  return original_write(path,value)
 service.write_json=fail_launch_audit
config=validate_settings({'analysis':{'timeout_s':60.}})
def inspect():
 with service.output_lock(root):
  return service.inspect_source({'source_id':'synthetic-source','video_path':source,'provenance':{}},
   config,root,{'synthetic':'parent-death-regression'})
with ThreadPoolExecutor(max_workers=1) as pool:
 report=pool.submit(inspect).result()
write_json(root/'controller-complete.json',{'analysis_status':report['analysis']['status']})
"""


def wait_for(predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.03)
    raise AssertionError("测试专属进程没有在限定时间内进入预期状态")


def running(identity):
    current = service.process_identity(identity["pid"])
    return (
        current is not None
        and current["state"] not in {"Z", "X", "x"}
        and current["mode"] == identity["mode"]
        and current["start_ticks"] == identity["start_ticks"]
    )


def environment():
    result = os.environ.copy()
    result["PYTHONPATH"] = (
        str(Path(service.__file__).resolve().parents[2]) + os.pathsep + result.get("PYTHONPATH", "")
    )
    return result


def test_sigkill_controller_reaps_owned_analyzer_group_and_restart_never_overlaps_source_work(tmp_path):
    worker, controller = tmp_path / "worker.py", tmp_path / "controller.py"
    worker.write_text(WORKER)
    controller.write_text(CONTROLLER)
    source, release, shard = tmp_path / "source.mp4", tmp_path / "release", tmp_path / "shard"
    source.write_bytes(b"synthetic identity only; no video decoding or model work")
    processes, identities = [], []
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    processes.append(sentinel)
    sentinel_identity = service.process_identity(sentinel.pid)

    def launch(delay):
        process = subprocess.Popen(
            [sys.executable, str(controller), str(shard), str(worker), str(delay), str(source), str(release)],
            env=environment(),
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        processes.append(process)
        return process

    def entered(excluded=()):
        for path in shard.glob("attempts/*/entered.json"):
            value = json.loads(path.read_text())
            if value["worker"]["pid"] not in excluded:
                return path.parent, value
        return None

    try:
        first = launch(1.5)  # Delay only the synthetic worker's exit to exercise the worker-owned lock.
        first_dir, old = wait_for(entered)
        identities.extend([old["worker"], old["child"]])
        assert old["pgid"] == old["worker"]["pid"] == os.getpgid(old["worker"]["pid"])
        assert running(old["worker"]) and sentinel.poll() is None
        first_request = json.loads((first_dir / "request.json").read_text())
        assert first_request["controller"]["pid"] == first.pid
        assert first_request["controller"]["mode"] == service.process_identity(first.pid)["mode"]
        first.kill()
        first.wait(timeout=5)
        second = launch(0.0)
        second_dir, new = wait_for(lambda: entered((old["worker"]["pid"],)))
        identities.extend([new["worker"], new["child"]])
        # The new worker may start and wait, but it cannot enter model/source work until the old one dies.
        assert not running(old["worker"])
        wait_for(lambda: not running(old["child"]))
        old_heartbeat = (first_dir / "heartbeat.json").read_bytes()
        time.sleep(0.15)
        assert (first_dir / "heartbeat.json").read_bytes() == old_heartbeat
        assert sentinel.poll() is None and running(sentinel_identity)
        old_ledger = json.loads((shard / "attempt-ledger" / (first_dir.name + ".json")).read_text())
        assert old_ledger["status"] == "running"
        assert old_ledger["controller"]["pid"] == first.pid
        assert old_ledger.get("cost", {}).get("worker_cpu_seconds") is None
        assert old_ledger.get("cost", {}).get("decode_bytes_read") is None
        assert old_ledger["cost_status"] == "unsettled_unknown_until_controller_records_completion"
        release.touch()
        _, stderr = second.communicate(timeout=10)
        assert second.returncode == 0, stderr.decode()
        assert json.loads((second_dir / "worker-execution.json").read_text())["status"] == "complete"
        assert json.loads((shard / "controller-complete.json").read_text())["analysis_status"] == "complete"
        assert sentinel.poll() is None
    finally:
        # Only Popen children and identities explicitly created by this test may be killed.
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        for identity in identities:
            if running(identity):
                os.kill(identity["pid"], signal.SIGKILL)


@pytest.mark.parametrize("state,ticks", [("Z", "same"), ("X", "same"), ("R", "reused")])
def test_controller_identity_rejects_zombies_and_pid_reuse(monkeypatch, state, ticks):
    monkeypatch.setattr(analyzer.os, "getppid", lambda: 12345)
    monkeypatch.setattr(
        service,
        "process_identity",
        lambda pid: {"pid": pid, "mode": "linux_start_ticks", "start_ticks": ticks, "state": state},
    )
    assert not analyzer._controller_matches(
        {"pid": 12345, "mode": "linux_start_ticks", "start_ticks": "same"}
    )


def test_bound_analyzer_refuses_shared_process_group_without_signalling_it(tmp_path):
    owner = service.process_identity(os.getpid())
    code = (
        "import json; from pathlib import Path; from ego_pipeline.precheck.analyzer import controller_guard; "
        "controller=" + repr(owner) + "; "
        "\nwith controller_guard(controller, Path("
        + repr(str(tmp_path))
        + ")): raise AssertionError('entered')"
    )
    result = subprocess.run([sys.executable, "-c", code], env=environment(), capture_output=True, timeout=10)
    assert result.returncode != 0
    assert "独立进程组和会话" in result.stderr.decode()
    assert not (tmp_path / "worker-execution.json").exists()


def test_direct_cli_without_controller_remains_compatible(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER)
    release = tmp_path / "release"
    release.touch()
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"video_path": "synthetic-only", "analysis": {}}))
    result = subprocess.run(
        [sys.executable, str(worker), str(request), str(tmp_path), "0", str(release)],
        env=environment(),
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads((tmp_path / "analysis.json").read_text())["status"] == "complete"
    assert not (tmp_path / "worker-execution.json").exists()


def test_launch_audit_failure_reaps_worker_before_controller_reports_error(tmp_path):
    worker, controller = tmp_path / "worker.py", tmp_path / "controller.py"
    worker.write_text(WORKER)
    controller.write_text(CONTROLLER)
    source, shard = tmp_path / "source.mp4", tmp_path / "shard"
    source.write_bytes(b"synthetic source identity")
    env = environment()
    env["SYNTHETIC_FAIL_LAUNCH_AUDIT"] = "1"
    process = subprocess.Popen(
        [
            sys.executable,
            str(controller),
            str(shard),
            str(worker),
            "0",
            str(source),
            str(tmp_path / "not_released"),
        ],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _, stderr = process.communicate(timeout=10)
        assert process.returncode == 0, stderr.decode()
        identity = json.loads((shard / "synthetic-launched.json").read_text())["worker"]
        assert identity is not None and not running(identity)
        assert json.loads((shard / "controller-complete.json").read_text())["analysis_status"] == "error"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        marker = shard / "synthetic-launched.json"
        if marker.is_file():
            identity = json.loads(marker.read_text())["worker"]
            if identity and running(identity):
                os.kill(identity["pid"], signal.SIGKILL)
