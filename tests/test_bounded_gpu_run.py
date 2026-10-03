import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    directory = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location("bounded_gpu_run", directory / "bounded_gpu_run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(directory))


def test_thp_default_never_changes_or_probes_inherited_policy():
    mod = module()

    def unexpected(*args):
        pytest.fail('未启用时不调用 prctl，也不强制依赖 /proc')

    assert mod.configure_thp(control=unexpected, status_reader=unexpected) == {
        'policy': 'inherit', 'before': None, 'after': None, 'set_called': False}


@pytest.mark.parametrize('initial', [0, 1])
def test_thp_disable_checks_prctl_and_proc_before_and_after(monkeypatch, initial):
    mod = module()
    monkeypatch.setattr(mod.sys, 'platform', 'linux')
    current, calls = initial, []

    def control(option, value=0):
        nonlocal current
        calls.append((option, value))
        if option == mod.PR_SET_THP_DISABLE:
            current = value
            return 0
        return current

    result = mod.configure_thp(True, control=control, status_reader=lambda: 1 - current)
    assert calls == [(42, 0), (41, 1), (42, 0)]
    assert result == {'policy': 'disable', 'set_called': True,
                      'before': {'pr_get_thp_disable': initial, 'proc_thp_enabled': 1 - initial},
                      'after': {'pr_get_thp_disable': 1, 'proc_thp_enabled': 0}}


@pytest.mark.parametrize('failure', ['get_error', 'set_error', 'bad_return', 'set_no_effect',
                                    'proc_unavailable', 'proc_before_mismatch', 'proc_after_mismatch'])
def test_thp_disable_rejects_unsupported_or_failed_verification(monkeypatch, failure):
    mod = module()
    monkeypatch.setattr(mod.sys, 'platform', 'linux')
    current, writes = 0, 0

    def control(option, value=0):
        nonlocal current, writes
        if option == 42 and failure == 'get_error':
            raise OSError(22, 'unsupported')
        if option == 41:
            writes += 1
            if failure == 'set_error':
                raise OSError(22, 'unsupported')
            if failure == 'bad_return':
                return 1
            if failure != 'set_no_effect':
                current = value
            return 0
        return current

    def status():
        if failure == 'proc_unavailable':
            raise OSError('missing /proc status')
        if failure == 'proc_before_mismatch' and not writes:
            return 0
        if failure == 'proc_after_mismatch' and writes:
            return 1
        return 1 - current

    with pytest.raises(RuntimeError, match='拒绝启动'):
        mod.configure_thp(True, control=control, status_reader=status)


def test_thp_enabled_on_unsupported_platform_is_rejected_before_syscall(monkeypatch):
    mod = module()
    monkeypatch.setattr(mod.sys, 'platform', 'darwin')
    with pytest.raises(RuntimeError, match='Linux'):
        mod.configure_thp(True, control=lambda *_: pytest.fail('非Linux不得设置THP'))


@pytest.mark.parametrize('value', [None, 0, 1, 'true'])
def test_thp_option_requires_real_boolean_before_startup(value):
    with pytest.raises(ValueError, match='disable-thp'):
        module().supervise(SimpleNamespace(disable_thp=value))


def test_thp_prctl_declares_native_argument_types(monkeypatch):
    mod = module()

    class Call:
        def __call__(self, *args):
            assert args == (41, 1, 0, 0, 0)
            assert self.argtypes == (mod.ctypes.c_int,) + (mod.ctypes.c_ulong,) * 4
            assert self.restype is mod.ctypes.c_int
            return 0

    native = Call()
    monkeypatch.setattr(mod.ctypes, 'CDLL', lambda name, use_errno: SimpleNamespace(prctl=native))
    assert mod.thp_prctl(41, 1) == 0


def test_thp_failure_stops_before_sampler_or_owned_process(tmp_path, monkeypatch):
    mod = module()
    command = tmp_path / 'command.json'
    command.write_text(json.dumps({'argv': ['must-not-run']}))

    def affinity(*args, **kwargs):
        kwargs['evidence'].update(numa_core_counts=None)
        return list(range(64))

    def reject(enabled):
        assert enabled is True
        raise RuntimeError('THP readback failed')

    monkeypatch.setattr(mod, 'configure_cpu_affinity', affinity)
    monkeypatch.setattr(mod, 'configure_thp', reject)
    monkeypatch.setattr(mod, 'ResourceSampler', lambda *_: pytest.fail('THP未核验不得采样'))
    monkeypatch.setattr(mod.subprocess, 'Popen', lambda *_: pytest.fail('THP未核验不得启动模型'))
    args = SimpleNamespace(disable_thp=True, run_root=str(tmp_path / 'run'), seconds=600,
                           command_json=str(command), service_command_json=None)
    with pytest.raises(RuntimeError, match='THP readback failed'):
        mod.supervise(args)
    assert not (tmp_path / 'run/state.json').exists()


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process-local THP fork/exec inheritance')
def test_real_thp_disable_is_inherited_by_own_exec_child_and_does_not_change_test_parent():
    mod = module()
    before = (mod.thp_prctl(42), mod.read_thp_enabled())
    code = (
        'import json,sys,subprocess;sys.path.insert(0,sys.argv[1]);'
        'from bounded_gpu_run import configure_thp;own=configure_thp(True);'
        'child=json.loads(subprocess.check_output([sys.executable,"-c",'
        '"import json,sys;sys.path.insert(0,sys.argv[1]);"'
        '+"from bounded_gpu_run import thp_prctl,read_thp_enabled;"'
        '+"print(json.dumps([thp_prctl(42),read_thp_enabled()]))",sys.argv[1]]));'
        'print(json.dumps({"own":own,"child":child}))'
    )
    result = subprocess.run([sys.executable, '-c', code, str(Path(__file__).parents[1] / 'scripts')],
                            capture_output=True, text=True, check=True, timeout=10)
    observed = json.loads(result.stdout)
    assert observed['child'] == [1, 0]
    assert observed['own']['after'] == {'pr_get_thp_disable': 1, 'proc_thp_enabled': 0}
    assert (mod.thp_prctl(42), mod.read_thp_enabled()) == before


def topology_fixture(root):
    """两节点各48物理核、96逻辑核；后半CPU编号是同核的SMT线程。"""
    for node in (0, 1):
        cpus = list(range(node * 48, (node + 1) * 48))
        cpus += [cpu + 96 for cpu in cpus]
        path = root / 'node' / f'node{node}' / 'cpulist'
        path.parent.mkdir(parents=True)
        path.write_text(','.join(map(str, cpus)))
    for cpu in range(192):
        base = cpu % 96
        path = root / 'cpu' / f'cpu{cpu}' / 'topology/thread_siblings_list'
        path.parent.mkdir(parents=True)
        path.write_text(f'{base},{base + 96}')
    return root


@pytest.mark.parametrize('budget', [64, 128])
def test_balanced_numa_uses_independent_cores_before_smt_and_sets_only_self(tmp_path, monkeypatch, budget):
    mod = module()
    topology_fixture(tmp_path)
    current, calls, evidence = set(range(192)), [], {}

    def set_affinity(pid, cores):
        nonlocal current
        assert pid == 0
        calls.append(list(cores))
        current = set(cores)

    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: current.copy(), raising=False)
    monkeypatch.setattr(mod.os, 'sched_setaffinity', set_affinity, raising=False)
    actual = mod.configure_cpu_affinity(budget, 'balanced-numa', sysfs_root=tmp_path, evidence=evidence)
    expected = (list(range(32)) + list(range(48, 80)) if budget == 64
                else list(range(96)) + list(range(96, 112)) + list(range(144, 160)))
    assert actual == expected and calls == [expected]
    assert evidence == {'policy': 'balanced-numa', 'numa_core_counts': {'0': budget // 2, '1': budget // 2}}
    assert len({cpu % 96 for cpu in actual}) == min(budget, 96)


def test_balanced_numa_respects_allowed_cpuset_even_when_only_smt_ids_are_available(tmp_path):
    mod = module()
    topology_fixture(tmp_path)
    selected, _ = mod.balanced_cpu_selection(set(range(96, 192)), 64, tmp_path)
    assert selected == list(range(96, 128)) + list(range(144, 176))


def test_balanced_numa_fills_from_remaining_node_without_using_smt_before_unused_physical_core(tmp_path):
    mod = module()
    topology_fixture(tmp_path)
    allowed = set(range(8)) | set(range(96, 104)) | set(range(48, 96)) | set(range(144, 192))
    selected, nodes = mod.balanced_cpu_selection(allowed, 64, tmp_path)
    assert len(selected) == 64 and set(selected) <= allowed
    assert set(range(8)) | set(range(48, 96)) <= set(selected)
    assert len(set(selected) & nodes[0]) == 12
    assert len(set(selected) & nodes[1]) == 52


@pytest.mark.parametrize('fault', ['missing_nodes', 'missing_sibling', 'malformed_list', 'overlap_nodes',
                                  'unmapped_cpu', 'asymmetric_sibling', 'cross_node_sibling'])
def test_unreliable_balanced_topology_is_rejected_before_affinity_or_children(tmp_path, monkeypatch, fault):
    mod = module()
    topology_fixture(tmp_path)
    if fault == 'missing_nodes':
        for path in (tmp_path / 'node').glob('*/cpulist'):
            path.unlink()
    elif fault == 'missing_sibling':
        (tmp_path / 'cpu/cpu0/topology/thread_siblings_list').unlink()
    elif fault == 'malformed_list':
        (tmp_path / 'node/node0/cpulist').write_text('0--47')
    elif fault == 'overlap_nodes':
        path = tmp_path / 'node/node1/cpulist'
        path.write_text(path.read_text() + ',0')
    elif fault == 'unmapped_cpu':
        path = tmp_path / 'node/node0/cpulist'
        path.write_text(','.join(path.read_text().split(',')[1:]))
    elif fault == 'asymmetric_sibling':
        (tmp_path / 'cpu/cpu0/topology/thread_siblings_list').write_text('0')
    else:
        for cpu in (0, 48):
            (tmp_path / f'cpu/cpu{cpu}/topology/thread_siblings_list').write_text('0,48')
    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: set(range(192)), raising=False)

    def unexpected(*args, **kwargs):
        pytest.fail('不可信拓扑不得应用CPU亲和性或启动进程')

    monkeypatch.setattr(mod.os, 'sched_setaffinity', unexpected, raising=False)
    monkeypatch.setattr(mod.subprocess, 'Popen', unexpected)
    with pytest.raises(ValueError, match='无法可靠获取CPU topology'):
        mod.configure_cpu_affinity(64, 'balanced-numa', sysfs_root=tmp_path)


@pytest.mark.parametrize('text', ['', '1-0', '0,0', '0-2,2-3', '0--1', '-1', '0,', '0, 1', '1048576'])
def test_cpu_list_parser_rejects_malformed_or_duplicate_ids(text):
    with pytest.raises(ValueError, match='cpulist'):
        module().parse_cpu_list(text)


@pytest.mark.parametrize('placement', ['none', '', None, 1, True])
def test_invalid_cpu_placement_rejected_before_startup(placement):
    with pytest.raises(ValueError, match='cpu-placement'):
        module().supervise(SimpleNamespace(cpu_placement=placement))


def test_first_policy_preserves_legacy_selection_without_sysfs_and_reports_unknown_topology(tmp_path, monkeypatch):
    mod = module()
    current, evidence = set(range(192)), {}

    def set_affinity(pid, cores):
        nonlocal current
        assert pid == 0
        current = set(cores)

    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: current.copy(), raising=False)
    monkeypatch.setattr(mod.os, 'sched_setaffinity', set_affinity, raising=False)
    assert mod.configure_cpu_affinity(64, sysfs_root=tmp_path, evidence=evidence) == list(range(64))
    assert evidence == {'policy': 'first', 'numa_core_counts': None}


@pytest.mark.parametrize('budget', [64, 128])
def test_cpu_affinity_uses_available_ids_and_never_another_process(monkeypatch, budget):
    mod = module()
    available = set(range(17, 401, 2))  # 非连续、非0起点，不能假定0..budget-1可用。
    expected = sorted(available)[:budget]
    current, calls = available.copy(), []

    def set_affinity(pid, cores):
        nonlocal current
        assert pid == 0, '只允许限制监督器自己，后续自有子树继承'
        calls.append((pid, list(cores)))
        current = set(cores)

    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: current.copy(), raising=False)
    monkeypatch.setattr(mod.os, 'sched_setaffinity', set_affinity, raising=False)
    actual = mod.configure_cpu_affinity(budget)
    assert actual == expected and len(actual) == budget
    assert calls == [(0, expected)]


@pytest.mark.parametrize('budget,available', [(64, 63), (128, 127)])
@pytest.mark.parametrize('placement', ['first', 'balanced-numa'])
def test_insufficient_cores_abort_before_process_or_sampler_start(tmp_path, monkeypatch, budget, available, placement):
    mod = module()
    command = tmp_path / 'command.json'
    command.write_text(json.dumps({'argv': ['must-not-run'], 'cpu_budget': budget}))
    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: range(available), raising=False)

    def unexpected(*args, **kwargs):
        pytest.fail('CPU核不足时不得改亲和性、启动子进程或采样器')

    monkeypatch.setattr(mod.os, 'sched_setaffinity', unexpected, raising=False)
    monkeypatch.setattr(mod.subprocess, 'Popen', unexpected)
    monkeypatch.setattr(mod, 'ResourceSampler', unexpected)
    args = SimpleNamespace(cpu_budget=budget, cpu_placement=placement, run_root=str(tmp_path / 'run'),
                           command_json=str(command), service_command_json=None, seconds=600)
    with pytest.raises(ValueError, match='可用逻辑CPU'):
        mod.supervise(args)
    assert not (tmp_path / 'run/state.json').exists()


@pytest.mark.parametrize('placement', ['first', 'balanced-numa'])
def test_affinity_readback_mismatch_is_rejected(tmp_path, monkeypatch, placement):
    mod = module()
    topology_fixture(tmp_path)
    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: range(192), raising=False)
    monkeypatch.setattr(mod.os, 'sched_setaffinity', lambda *_: None, raising=False)
    with pytest.raises(RuntimeError, match='实际CPU亲和性'):
        mod.configure_cpu_affinity(64, placement, sysfs_root=tmp_path)


def test_prepared_cpu_budget_must_match_supervisor_before_launch(tmp_path, monkeypatch):
    mod = module()
    command = tmp_path / 'command.json'
    command.write_text(json.dumps({'argv': ['must-not-run'], 'cpu_budget': 128}))

    def unexpected(*args, **kwargs):
        pytest.fail('声明预算不一致时不得修改亲和性或启动')

    monkeypatch.setattr(mod, 'configure_cpu_affinity', unexpected)
    monkeypatch.setattr(mod.subprocess, 'Popen', unexpected)
    args = SimpleNamespace(cpu_budget=64, command_json=str(command), service_command_json=None,
                           run_root=str(tmp_path / 'run'), seconds=600)
    with pytest.raises(ValueError, match='不一致'):
        mod.supervise(args)
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('value', [0, 63, 65, 192, True, '64', 64.0])
def test_invalid_cpu_budget_rejected_before_any_other_supervisor_work(value):
    with pytest.raises(ValueError, match='cpu-budget'):
        module().supervise(SimpleNamespace(cpu_budget=value))


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity inheritance')
@pytest.mark.parametrize('placement', ['first', 'balanced-numa'])
def test_real_self_affinity_is_inherited_by_own_child_without_changing_test_parent(placement):
    before = set(os.sched_getaffinity(0))
    if len(before) < 64:
        pytest.skip('当前CPU测试进程可用核少于64')
    code = (
        'import json,os,sys,subprocess;'
        'sys.path.insert(0,sys.argv[1]);'
        'from bounded_gpu_run import configure_cpu_affinity;'
        'own=configure_cpu_affinity(64,sys.argv[2]);'
        'child=json.loads(subprocess.check_output([sys.executable,"-c",'
        '"import json,os;print(json.dumps(sorted(os.sched_getaffinity(0))))"]));'
        'print(json.dumps({"own":own,"child":child}))'
    )
    script_dir = str(Path(__file__).parents[1] / 'scripts')
    result = subprocess.run([sys.executable, '-c', code, script_dir, placement], capture_output=True,
                            text=True, check=True, timeout=10)
    observed = json.loads(result.stdout)
    expected = (sorted(before)[:64] if placement == 'first' else
                module().balanced_cpu_selection(before, 64, '/sys/devices/system')[0])
    assert observed['own'] == observed['child'] == expected
    assert set(os.sched_getaffinity(0)) == before


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="Linux Popen/process ownership")
def test_orphan_reaping_preserves_both_popen_exit_codes():
    mod = module()
    first = subprocess.Popen([sys.executable, "-c", "import sys,time;time.sleep(.2);sys.exit(7)"],
                             start_new_session=True)
    second = subprocess.Popen([sys.executable, "-c", "import sys,time;time.sleep(.2);sys.exit(3)"],
                              start_new_session=True)
    roots = {first.pid, second.pid}
    one = mod.RoundProcessTree(mod.process_identity(first.pid), roots)
    two = mod.RoundProcessTree(mod.process_identity(second.pid), roots)
    try:
        one.known.update(two.known)
        two.known.update(one.known)
        time.sleep(.4)
        one.reap_orphans()
        two.reap_orphans()
        assert first.wait(timeout=3) == 7
        assert second.wait(timeout=3) == 3
    finally:
        for process in [first, second]:
            if process.poll() is None:
                process.kill()
            process.wait()


class FakeClock:
    def __init__(self):
        self.value = 1000.0

    def time(self):
        return self.value

    monotonic = time

    def sleep(self, seconds):
        self.value += seconds


class FakeProcess:
    def __init__(self, pid, clock=None, exit_at=float("inf"), code=1):
        self.pid, self.clock, self.exit_at, self.code = pid, clock, exit_at, code
        self.returncode = None

    def poll(self):
        if self.returncode is None and self.clock is not None and self.clock.time() >= self.exit_at:
            self.returncode = self.code
        return self.returncode


def recovery_fixture(*, health=True, max_restarts=2, cleanup_ok=True,
                     startup_timeout_s=2, duration_s=100):
    mod = module()
    clock, state, actions, processes = FakeClock(), {}, [], []
    identity = sys.modules["overnight_benchmark"].ProcessIdentity

    def launch(name):
        process = FakeProcess(20 + len(processes))
        processes.append(process)
        actions.append(("launch", name, process.pid))
        return process, SimpleNamespace(root=identity(process.pid, process.pid * 10, 10, process.pid, "S"))

    def cleanup(name, process, tree):
        actions.append(("cleanup", name, process.pid))
        process.returncode = process.poll() if process.poll() is not None else -15
        return {"verified_stopped": cleanup_ok, "actions": [], "remaining": [] if cleanup_ok else [process.pid]}

    manager = mod.CaptionRecovery(state, launch, cleanup, lambda: health, clock.time() + duration_s,
                                  clock=clock.time, startup_timeout_s=startup_timeout_s,
                                  max_restarts=max_restarts)
    manager.start()
    return manager, clock, state, actions, processes


def test_caption_process_exit_has_two_restarts_and_then_stays_exhausted():
    manager, _, state, actions, processes = recovery_fixture()
    driver = FakeProcess(999)
    for generation in range(3):
        manager.tick()
        assert manager.ready
        processes[generation].returncode = 7
        manager.tick()
        assert driver.poll() is None
    assert state["caption_recovery_status"] == "exhausted"
    assert state["caption_restarts"] == 2
    assert [row["failure_reason"] for row in state["caption_generations"]] == ["process_exited"] * 3
    assert [kind for kind, _, _ in actions] == ["launch", "cleanup", "launch", "cleanup", "launch", "cleanup"]
    for _ in range(20):
        assert manager.tick() is False
    assert len(processes) == 3
    assert driver.poll() is None


def test_caption_unhealthy_generation_has_bounded_wait_and_cleanup_before_restart():
    manager, clock, state, actions, processes = recovery_fixture(health=False)
    for generation in range(3):
        manager.tick()
        assert not manager.ready
        assert len(processes) == generation + 1
        clock.sleep(2)
        manager.tick()
    assert state["caption_recovery_status"] == "exhausted"
    assert all(row["failure_reason"] == "startup_health_timeout" for row in state["caption_generations"])
    assert len(actions) == 6
    assert all(process.poll() == -15 for process in processes)


def test_ready_service_is_periodically_checked_and_temporary_failure_does_not_restart():
    manager, clock, state, _, processes = recovery_fixture(duration_s=300)
    checks, healthy = [], True

    def health():
        checks.append(clock.time())
        return healthy

    manager.health = health
    manager.tick()
    ready_at = state["caption_generations"][0]["ready_at"]
    for _ in range(4):
        clock.sleep(1)
        assert manager.tick() is False
    assert checks == [1000]
    healthy = False
    clock.sleep(1)
    manager.tick()
    assert checks == [1000, 1005]
    for _ in range(4):
        clock.sleep(5)
        manager.tick()
    assert manager.ready and len(processes) == 1  # 繁忙 20 秒仍不杀服务。
    healthy = True
    clock.sleep(5)
    manager.tick()
    row = state["caption_generations"][0]
    assert row["consecutive_health_failures"] == 0 and "unhealthy_since" not in row
    assert row["ready_at"] == ready_at  # 不把每次巡检误记成重新就绪。
    healthy = False
    clock.sleep(5)
    manager.tick()
    assert row["consecutive_health_failures"] == 1 and row["unhealthy_since"] == 1035
    assert state["caption_restarts"] == 0


def test_ready_service_needs_failure_count_and_duration_before_recovery():
    manager, clock, state, actions, processes = recovery_fixture(duration_s=300)
    manager.tick()
    manager.health = lambda: False
    clock.sleep(5)
    manager.tick()
    clock.sleep(30)
    manager.tick()
    assert len(processes) == 1  # 即使超过宽限，只有两次观测也不能直接重启。
    clock.sleep(5)
    manager.tick()
    assert len(processes) == 2 and state["caption_restarts"] == 1
    row = state["caption_generations"][0]
    assert row["failure_reason"] == "continuous_health_failure"
    assert row["consecutive_health_failures"] == 3
    assert [kind for kind, _, _ in actions] == ["launch", "cleanup", "launch"]


def cache_thread_traceback(exception="AssertionError: Expected a cached item for mm_hash=sample-hash"):
    return ("(EngineCore_DP0 pid=101) Exception in thread Thread-2 (process_input_sockets):\n"
            "(EngineCore_DP0 pid=101) Traceback (most recent call last):\n"
            "(EngineCore_DP0 pid=101)   File \"/vllm/core.py\", line 42, in process_input_sockets\n"
            "(EngineCore_DP0 pid=101)     receive_inputs()\n"
            f"(EngineCore_DP0 pid=101) {exception}\n")


@pytest.mark.parametrize("exception,kind", [
    ("AssertionError: Expected a cached item for mm_hash=sample-hash", "multimodal_cache_thread_failure"),
    ("RuntimeError: transport is closed", "uncaught_input_thread"),
])
def test_uncaught_input_thread_failure_recovers_even_while_http_health_is_200(tmp_path, exception, kind):
    manager, _, state, _, processes = recovery_fixture()
    mod = module()
    path = tmp_path / "caption.log"
    path.write_text("")
    manager.log_path = lambda name: tmp_path / f"{name}.log"
    manager.log_monitor = mod.CaptionFatalLogMonitor(path)
    manager.tick()
    assert manager.ready
    path.write_text(cache_thread_traceback(exception))
    manager.tick()  # 无需等下一次 HTTP 巡检，线程已经明确死亡。
    assert len(processes) == 2 and not manager.ready
    row = state["caption_generations"][0]
    assert row["failure_reason"] == "fatal_service_thread"
    assert row["last_health_status"] == "healthy"
    assert row["fatal_log_evidence"]["kind"] == kind
    assert row["fatal_log_evidence"]["log_path"] == str(path)


@pytest.mark.parametrize("text", [
    "HTTP/1.1 500 Internal Server Error\nAssertionError: Expected a cached item for mm_hash=sample\n",
    "Traceback (most recent call last):\nAssertionError: Expected a cached item for mm_hash=sample\n",
    'INFO request contains "Exception in thread Thread-2 (process_input_sockets):"\n',
    "Exception in thread metrics_writer:\nTraceback (most recent call last):\nOSError: log unavailable\n",
])
def test_request_failures_and_unrelated_background_threads_do_not_kill_service(tmp_path, text):
    path = tmp_path / "caption.log"
    path.write_text(text)
    monitor = module().CaptionFatalLogMonitor(path)
    assert monitor.poll() is None


def test_log_scans_are_bounded_incremental_and_keep_split_tracebacks(tmp_path):
    mod = module()
    path = tmp_path / "caption.log"
    trace = cache_thread_traceback().encode()
    start = trace.index(b"Traceback") + 4
    prefix = b"ordinary log\n" * 10000
    # 让 traceback 跨 64 KiB 读取边界，避免只扫描尾部把前半栈丢掉。
    prefix = prefix[:mod.CaptionFatalLogMonitor.read_limit - start - 1] + b"\n"
    path.write_bytes(prefix + trace)
    monitor = mod.CaptionFatalLogMonitor(path)
    assert monitor.poll() is None
    assert monitor.offset == monitor.last_read_bytes == 64 * 1024
    evidence = monitor.poll()
    assert evidence["kind"] == "multimodal_cache_thread_failure"
    assert monitor.offset == path.stat().st_size and monitor.last_read_bytes < 64 * 1024
    assert monitor.poll() is None and monitor.last_read_bytes == 0
    with path.open("ab") as stream:
        stream.write(b"x" * (3 * 64 * 1024))
    for _ in range(3):
        assert monitor.poll() is None
        assert monitor.last_read_bytes == 64 * 1024 and len(monitor.partial) <= monitor.line_limit


def test_restart_never_rescans_old_generation_fatal_or_partial_traceback(tmp_path):
    manager, _, state, _, processes = recovery_fixture()
    mod = module()
    path = tmp_path / "caption.log"
    path.write_text(cache_thread_traceback())
    manager.log_path = lambda name: tmp_path / f"{name}.log"
    manager.log_monitor = mod.CaptionFatalLogMonitor(path)
    manager.tick()
    assert len(processes) == 2
    replacement = tmp_path / "caption-restart-1.log"
    replacement.write_text("AssertionError: Expected a cached item for mm_hash=old-tail\n")
    manager.tick()
    assert manager.ready and len(processes) == 2
    assert state["caption_generations"][1]["log_scanned_bytes"] == replacement.stat().st_size
    assert "fatal_log_evidence" not in state["caption_generations"][1]


def test_thread_failures_keep_two_restart_limit_and_original_deadline(tmp_path):
    manager, clock, state, _, processes = recovery_fixture(duration_s=300)
    mod = module()
    manager.log_path = lambda name: tmp_path / f"{name}.log"
    manager.log_monitor = mod.CaptionFatalLogMonitor(tmp_path / "caption.log")
    deadline = manager.deadline
    for generation in range(3):
        manager.tick()
        assert manager.ready
        name = state["caption_generations"][generation]["name"]
        (tmp_path / f"{name}.log").write_text(cache_thread_traceback())
        clock.sleep(1)
        manager.tick()
        assert manager.deadline == deadline
    assert manager.terminal and state["caption_recovery_status"] == "exhausted"
    assert len(processes) == 3 and state["caption_restarts"] == 2
    assert manager.tick() is False


def test_deadline_precedes_fatal_log_restart(tmp_path):
    manager, clock, state, _, processes = recovery_fixture(duration_s=5)
    path = tmp_path / "caption.log"
    manager.log_monitor = module().CaptionFatalLogMonitor(path)
    manager.tick()
    path.write_text(cache_thread_traceback())
    clock.sleep(5)
    manager.tick()
    assert manager.terminal and state["caption_recovery_status"] == "deadline"
    assert len(processes) == 1 and state["caption_restarts"] == 0


def test_default_caption_startup_timeout_is_480_seconds():
    mod = module()
    state = {}
    manager = mod.CaptionRecovery(state, None, None, None, 10000)
    assert manager.startup_timeout_s == state["caption_startup_timeout_s"] == 480


@pytest.mark.parametrize("configured, expected", [(None, 480), ("1800", 1800)])
def test_supervisor_cli_accepts_caption_startup_timeout(monkeypatch, configured, expected):
    mod = module()
    argv = ["bounded_gpu_run.py", "--run-root", "unused", "--command-json", "unused.json"]
    if configured is not None:
        argv += ["--caption-startup-timeout-s", configured]
    monkeypatch.setattr(sys, "argv", argv)
    calls = []
    monkeypatch.setattr(mod, "supervise", lambda args: calls.append(args) or 0)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0
    assert calls[0].caption_startup_timeout_s == expected


@pytest.mark.parametrize('configured,expected', [(None, 'first'), ('first', 'first'),
                                              ('balanced-numa', 'balanced-numa')])
@pytest.mark.parametrize('disable_thp', [False, True])
def test_supervisor_cli_keeps_first_default_and_accepts_balanced_numa(monkeypatch, configured, expected, disable_thp):
    mod = module()
    argv = ['bounded_gpu_run.py', '--run-root', 'unused', '--command-json', 'unused.json']
    if configured is not None:
        argv += ['--cpu-placement', configured]
    if disable_thp:
        argv += ['--disable-thp']
    monkeypatch.setattr(sys, 'argv', argv)
    calls = []
    monkeypatch.setattr(mod, 'supervise', lambda args: calls.append(args) or 0)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0
    assert calls[0].cpu_placement == expected and calls[0].cpu_budget == 64
    assert calls[0].disable_thp is disable_thp


@pytest.mark.parametrize("startup_timeout_s", [480, 1800])
def test_configured_caption_startup_timeout_controls_exact_restart_boundary(startup_timeout_s):
    manager, clock, state, _, processes = recovery_fixture(
        health=False, startup_timeout_s=startup_timeout_s, duration_s=7200)
    clock.sleep(startup_timeout_s - 1)
    manager.tick()
    assert len(processes) == 1 and state["caption_restarts"] == 0
    clock.sleep(1)
    manager.tick()
    assert len(processes) == 2 and state["caption_restarts"] == 1
    assert state["caption_generations"][0]["failure_reason"] == "startup_health_timeout"
    assert state["caption_startup_timeout_s"] == startup_timeout_s


def test_extended_caption_startup_can_become_ready_after_480_seconds_without_restart():
    manager, clock, state, actions, processes = recovery_fixture(
        health=False, startup_timeout_s=1800, duration_s=7200)
    clock.sleep(480)
    manager.tick()
    assert state["caption_recovery_status"] == "starting"
    clock.sleep(120)
    manager.health = lambda: True
    manager.tick()
    assert manager.ready and state["caption_restarts"] == 0
    assert len(processes) == len(actions) == 1
    assert state["service_ready_at"] == 1600


@pytest.mark.parametrize("startup_timeout_s", [0, -1, 7201, 1.5, float("inf"), True])
def test_invalid_caption_startup_timeout_is_rejected(startup_timeout_s):
    mod = module()
    with pytest.raises(ValueError, match="1–7200"):
        mod.CaptionRecovery({}, None, None, None, 10000, startup_timeout_s=startup_timeout_s)
    # 在创建轮次目录或进程前拒绝无效配置。
    with pytest.raises(ValueError, match="1–7200"):
        mod.supervise(SimpleNamespace(caption_startup_timeout_s=startup_timeout_s))


@pytest.mark.parametrize('placement', ['first', 'balanced-numa'])
@pytest.mark.parametrize('disable_thp', [False, True])
def test_extended_startup_timeout_cannot_pass_round_cleanup_deadline(tmp_path, monkeypatch, placement, disable_thp):
    mod = module()
    identity = sys.modules["overnight_benchmark"].ProcessIdentity
    clock, processes, cleaned, thp_applied = FakeClock(), [], [], []

    if disable_thp:
        def configure_thp(enabled):
            assert enabled is True
            thp_applied.append(True)
            return {'policy': 'disable', 'set_called': True,
                    'before': {'pr_get_thp_disable': 0, 'proc_thp_enabled': 1},
                    'after': {'pr_get_thp_disable': 1, 'proc_thp_enabled': 0}}
        monkeypatch.setattr(mod, 'configure_thp', configure_thp)

    class FakeTree:
        def __init__(self, root, roots, **kwargs):
            self.root, self.known = root, {root.pid: root}

        def refresh(self):
            pass

        def reap_orphans(self):
            pass

    def popen(argv, **kwargs):
        assert argv in (["caption"], ["driver"])  # 几何与 caption 同时启动。
        if disable_thp:
            assert thp_applied == [True]
        process = FakeProcess(100 + len(processes))
        processes.append(process)
        return process

    def cleanup(process, tree, **kwargs):
        cleaned.append((process.pid, clock.time()))
        process.returncode = -15
        return {"verified_stopped": True, "actions": [], "remaining": []}

    class UnhealthyResponse:
        status = 503

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "RoundProcessTree", FakeTree)
    monkeypatch.setattr(mod, "process_identity", lambda pid: identity(pid, pid * 10, 10, pid, "S"))
    monkeypatch.setattr(mod, "enable_subreaper", lambda: None)
    monkeypatch.setattr(mod, "boot_id", lambda: "test-boot")
    monkeypatch.setattr(mod, "gpu_sample", lambda: {})
    monkeypatch.setattr(mod, "cleanup_wave", cleanup)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod.signal, "signal", lambda *_: None)
    monkeypatch.setattr(mod.os, "sched_getaffinity", lambda _: range(64), raising=False)
    monkeypatch.setattr(mod.os, "sched_setaffinity", lambda *_: None, raising=False)
    if placement == 'balanced-numa':
        monkeypatch.setattr(mod, 'balanced_cpu_selection', lambda *_: (
            list(range(64)), {0: set(range(32)), 1: set(range(32, 64))}))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_, **__: UnhealthyResponse())
    (tmp_path / "caption.json").write_text(json.dumps({"argv": ["caption"]}))
    (tmp_path / "unused-driver.json").write_text(json.dumps({"argv": ["driver"]}))
    args = SimpleNamespace(run_root=str(tmp_path / "round"), seconds=600,
                           command_json=str(tmp_path / "unused-driver.json"),
                           service_command_json=str(tmp_path / "caption.json"), health_url="http://unused",
                           caption_startup_timeout_s=1800, cpu_placement=placement, disable_thp=disable_thp)
    assert mod.supervise(args) == 1
    state = json.loads((tmp_path / "round/state.json").read_text())
    assert state['cpu_budget'] == 64 and state['cpu_core_ids'] == list(range(64))
    assert state['cpu_placement'] == placement
    if placement == 'balanced-numa':
        assert state['cpu_numa_core_counts'] == {'0': 32, '1': 32}
    assert state['thp_policy'] == ('disable' if disable_thp else 'inherit')
    assert state['thp_set_called'] is disable_thp
    assert state['thp_after'] == ({'pr_get_thp_disable': 1, 'proc_thp_enabled': 0} if disable_thp else None)
    assert state["caption_startup_timeout_s"] == 1800
    assert state["status"] == "deadline" and state["caption_restarts"] == 0
    assert len(processes) == 2 and len(cleaned) == 2
    assert state["driver_started_at"] == state["started_at"]
    assert cleaned[0][1] == state["deadline"] - 25
    assert state["finished_at"] <= state["deadline"]
    assert state["owned_processes_stopped"]


def test_recovery_publishes_starting_before_old_generation_cleanup():
    manager, _, state, _, processes = recovery_fixture()
    published = []
    manager.publish = lambda: published.append(state["caption_recovery_status"])
    manager.tick()
    assert published[-1] == "ready"
    cleanup = manager.cleanup

    def checked_cleanup(*args):
        assert published[-1] == "starting"
        return cleanup(*args)

    manager.cleanup = checked_cleanup
    processes[0].returncode = 7
    manager.tick()
    assert state["caption_restarts"] == 1 and published[-1] == "starting"


@pytest.mark.parametrize("cleanup_ok", [True, False])
def test_caption_does_not_restart_past_deadline_or_failed_identity_cleanup(cleanup_ok):
    manager, clock, state, _, processes = recovery_fixture(cleanup_ok=cleanup_ok)
    if cleanup_ok:
        # 清理期间跨过截止，也不能再启动一代。
        original_cleanup = manager.cleanup

        def slow_cleanup(*args):
            result = original_cleanup(*args)
            clock.sleep(101)
            return result

        manager.cleanup = slow_cleanup
    processes[0].returncode = 1
    manager.tick()
    assert len(processes) == 1
    assert state["caption_recovery_status"] == ("deadline" if cleanup_ok else "cleanup_blocked")
    assert manager.tick() is False


def test_component_tree_excludes_driver_other_generation_and_reused_pid(monkeypatch):
    mod = module()
    base = sys.modules["overnight_benchmark"]
    identity = base.ProcessIdentity
    rows = {
        20: identity(20, 200, 10, 20, "S"),
        21: identity(21, 210, 20, 20, "S"),
        22: identity(22, 220, 10, 22, "S"),  # 本代 caption 被收养的独立 session。
        23: identity(23, 999, 10, 23, "S"),  # 已知 PID 复用，不能因标记相同而回收。
        30: identity(30, 300, 10, 30, "S"),
        31: identity(31, 310, 30, 30, "S"),
        32: identity(32, 320, 10, 32, "S"),
        40: identity(40, 400, 10, 40, "S"),  # 其他 caption 代。
    }
    tokens = {22: "caption-0", 23: "caption-0", 32: "driver", 40: "caption-1"}
    tree = mod.RoundProcessTree(rows[20], {20, 30, 40}, ownership_token="caption-0",
                                token_reader=lambda pid, token: tokens.get(pid) == token,
                                reader=rows.get, table_reader=lambda: dict(rows), owner_pid=10, owner_session=10)
    tree.known[23] = identity(23, 230, 10, 23, "S")
    tree.refresh()
    assert {row.pid for row in tree.alive()} == {20, 21, 22}
    signalled = []

    def send_checked(row, signum, *, reader):
        assert reader(row.pid).start_ticks == row.start_ticks
        signalled.append(row.pid)
        rows.pop(row.pid)
        return "sent"

    monkeypatch.setattr(base, "send_checked_signal", send_checked)
    process = FakeProcess(20)
    process.returncode = 1
    cleaned = mod.cleanup_wave(process, tree, interrupt=False, grace_s=0, term_grace_s=0)
    assert cleaned["verified_stopped"]
    assert set(signalled) == {20, 21, 22}
    assert set(rows) == {23, 30, 31, 32, 40}


@pytest.mark.parametrize("seconds, driver_duration, expected", [(100, 5, "finished"),
    (100, 8, "finished"), (8, 100, "deadline"), (20, 100, "deadline")])
def test_supervisor_keeps_driver_during_recovery_and_exhaustion_until_driver_done_or_deadline(
        tmp_path, monkeypatch, seconds, driver_duration, expected):
    mod = module()
    identity = sys.modules["overnight_benchmark"].ProcessIdentity
    clock, processes, cleaned, env_tokens = FakeClock(), {}, [], []

    class FakeTree:
        def __init__(self, root, roots, **kwargs):
            self.root, self.known = root, {root.pid: root}

        def refresh(self):
            pass

        def reap_orphans(self):
            pass

    def popen(argv, **kwargs):
        pid = 100 + len(processes)
        duration = driver_duration if argv == ["driver"] else 2
        process = FakeProcess(pid, clock, clock.time() + duration, 0 if argv == ["driver"] else 7)
        process.name = argv[0]
        process.env = kwargs["env"]
        processes[pid] = process
        env_tokens.append(kwargs["env"]["EGO_ROUND_COMPONENT_ID"])
        return process

    def cleanup(process, tree, **kwargs):
        # 每次恢复只传 caption 的独立树；driver 仅在最终退出/截止时进入清理。
        assert set(tree.known) == {process.pid}
        cleaned.append((process.name, clock.time(), process.poll()))
        if process.poll() is None:
            process.returncode = -15
        return {"verified_stopped": True, "actions": [], "remaining": []}

    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "RoundProcessTree", FakeTree)
    monkeypatch.setattr(mod, "process_identity", lambda pid: identity(pid, pid * 10, 10, pid, "S"))
    monkeypatch.setattr(mod, "enable_subreaper", lambda: None)
    monkeypatch.setattr(mod, "boot_id", lambda: "test-boot")
    monkeypatch.setattr(mod, "gpu_sample", lambda: {})
    monkeypatch.setattr(mod, "cleanup_wave", cleanup)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod.signal, "signal", lambda *_: None)
    monkeypatch.setattr(mod.os, "sched_getaffinity", lambda _: range(64), raising=False)
    monkeypatch.setattr(mod.os, "sched_setaffinity", lambda *_: None, raising=False)

    class HealthyResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_, **__: HealthyResponse())
    for name in ("driver", "caption"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"argv": [name]}))
    args = SimpleNamespace(run_root=str(tmp_path / "round"), seconds=seconds,
                           command_json=str(tmp_path / "driver.json"),
                           service_command_json=str(tmp_path / "caption.json"), health_url="http://unused")
    result = mod.supervise(args)
    state = json.loads((tmp_path / "round/state.json").read_text())
    assert state["status"] == expected
    assert result == (0 if expected == "finished" else 1)
    assert state["caption_restarts"] == 2
    assert len(state["caption_generations"]) == 3
    assert len(env_tokens) == len(set(env_tokens)) == 4
    assert state["owned_processes_stopped"]
    driver = next(process for process in processes.values() if process.name == "driver")
    assert driver.env["EGO_CAPTION_GATE_STATE"] == str(tmp_path / "round/state.json")
    assert driver.env["EGO_CAPTION_GATE_ROUND_ID"] == state["round_id"]
    assert float(driver.env["EGO_CAPTION_GATE_DEADLINE"]) == state["caption_gate_deadline"]
    driver_cleanups = [row for row in cleaned if row[0] == "driver"]
    assert len(driver_cleanups) == 1
    if expected == "finished":
        assert driver_cleanups[0][2] == 0  # driver 自然完成，不是被 caption 失败清理。
        assert state["caption_recovery_status"] == ("exhausted" if driver_duration >= 6 else "starting")
        assert state["driver_finished_at"] == 1000 + driver_duration
    else:
        assert driver_cleanups[0][1] >= state["deadline"] - min(25, seconds / 4)
        assert state["finished_at"] <= state["deadline"]
    if seconds > 8 and driver_duration >= 6:
        assert state["caption_terminal_status"] == "exhausted" and state["caption_was_ready"] is True
        assert state["caption_unavailable_at"] == 1006  # 后续循环不重置首次耗尽时间。
        assert "stop_reason" not in state


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="Linux /proc identity and real process cleanup")
def test_real_caption_deaths_only_clean_own_generations_and_leave_driver_alive():
    mod = module()
    state, roots, services = {}, set(), []
    driver = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(10)"], start_new_session=True)
    roots.add(driver.pid)

    def launch(name):
        token = "test-component-" + name
        process = subprocess.Popen(
            [sys.executable, "-c", "import sys,time;time.sleep(.1);sys.exit(7)"],
            env={**os.environ, "EGO_ROUND_COMPONENT_ID": token}, start_new_session=True,
        )
        roots.add(process.pid)
        tree = mod.RoundProcessTree(mod.process_identity(process.pid), roots, ownership_token=token)
        services.append((process, tree))
        return process, tree

    def cleanup(name, process, tree):
        return mod.cleanup_wave(process, tree, interrupt=process.poll() is None, grace_s=.05, term_grace_s=.05)

    manager = mod.CaptionRecovery(state, launch, cleanup, lambda: True, time.time() + 5)
    try:
        manager.start()
        until = time.monotonic() + 5
        while not manager.terminal and time.monotonic() < until:
            for _, tree in services:
                tree.refresh()
            manager.tick()
            assert driver.poll() is None
            time.sleep(.02)
        assert state["caption_recovery_status"] == "exhausted"
        assert len(services) == 3
        assert driver.poll() is None
        assert all(row["cleanup"]["verified_stopped"] for row in state["caption_generations"])
        assert all(driver.pid not in tree.known for _, tree in services)
    finally:
        for process, tree in services:
            mod.cleanup_wave(process, tree, interrupt=process.poll() is None, grace_s=.05, term_grace_s=.05)
            process.wait(timeout=2)
        if driver.poll() is None:
            driver.terminate()
        driver.wait(timeout=2)


def test_drain_cli_default_and_short_override(monkeypatch):
    mod = module()
    for explicit, expected in [(None, 1200), ("60", 60)]:
        argv = ["bounded_gpu_run.py", "--run-root", "unused", "--command-json", "unused.json"]
        if explicit is not None:
            argv += ["--drain-seconds", explicit]
        monkeypatch.setattr(sys, "argv", argv)
        args = []
        monkeypatch.setattr(mod, "supervise", lambda value: args.append(value) or 0)
        with pytest.raises(SystemExit):
            mod.main()
        assert args[0].drain_seconds == expected


def test_resource_sampler_does_not_scan_process_tree(tmp_path, monkeypatch):
    import threading
    mod = module()
    arrived = threading.Event()
    def sample():
        arrived.set()
        return {"gpus": []}
    monkeypatch.setattr(mod.RoundProcessTree, "refresh", lambda _: pytest.fail("采样不得扫描进程树"))
    sampler = mod.ResourceSampler(tmp_path / "gpu.jsonl", interval_s=.01, sample_fn=sample)
    sampler.start()
    assert arrived.wait(1)
    time.sleep(.03)
    assert sampler.close()
    rows = [json.loads(line) for line in (tmp_path / "gpu.jsonl").read_text().splitlines()]
    assert len(rows) >= 2 and all("scheduled_delay_seconds" in row for row in rows)


@pytest.mark.parametrize('terminal,was_ready', [('exhausted', False), ('cleanup_blocked', False),
                                               ('exhausted', True), ('cleanup_blocked', True)])
def test_supervisor_only_unsafe_caption_cleanup_stops_driver_immediately(tmp_path, monkeypatch, terminal, was_ready):
    mod = module()
    identity = sys.modules['overnight_benchmark'].ProcessIdentity
    clock, processes, cleaned = FakeClock(), {}, []

    class FakeTree:
        def __init__(self, root, roots, **kwargs):
            self.root, self.known = root, {root.pid: root}
        def refresh(self):
            pass
        def reap_orphans(self):
            pass

    class FakeSampler:
        def __init__(self, *args):
            pass
        def start(self):
            pass
        def close(self):
            return True

    class TerminalRecovery:
        def __init__(self, state, launch, cleanup, health, deadline, **kwargs):
            self.state, self.launch, self.calls = state, launch, 0
            self.terminal = False
            state.update(caption_generations=[], caption_recovery_status='starting')
        def start(self):
            self.launch('caption')
            self.state['caption_generations'] = [{'name': 'caption', 'status': 'failed',
                                                  **({'ready_at': clock.time()} if was_ready else {})}]
        def tick(self):
            self.calls += 1
            assert self.calls == 1, 'caption终态不能继续等待下一次tick'
            self.state['caption_recovery_status'] = terminal
            self.terminal = True
            return True

    def popen(argv, **kwargs):
        value = FakeProcess(100 + len(processes), clock, clock.time() + 2 if argv == ['driver'] else float('inf'), 0)
        value.name = argv[0]
        processes[value.pid] = value
        return value

    def cleanup(process, tree, **kwargs):
        assert set(tree.known) == {process.pid}
        cleaned.append(process.name)
        if process.poll() is None:
            process.returncode = -15
        return {'verified_stopped': True, 'actions': [], 'remaining': []}

    original_sleep = clock.sleep

    def checked_sleep(seconds):
        assert terminal == 'exhausted', '身份清理未确认时应立即停止，不能继续运行'
        observed = json.loads((root / 'state.json').read_text())
        assert observed['status'] == 'running'
        assert observed['caption_recovery_status'] == observed['caption_terminal_status'] == 'exhausted'
        assert observed['caption_unavailable_at'] == observed['started_at']
        assert processes[101].poll() is None  # 几何所属 driver 在分支失败后继续运行。
        original_sleep(seconds)

    monkeypatch.setattr(clock, 'sleep', checked_sleep)
    monkeypatch.setattr(mod, 'time', clock)
    monkeypatch.setattr(mod, 'RoundProcessTree', FakeTree)
    monkeypatch.setattr(mod, 'ResourceSampler', FakeSampler)
    monkeypatch.setattr(mod, 'CaptionRecovery', TerminalRecovery)
    monkeypatch.setattr(mod, 'process_identity', lambda pid: identity(pid, pid * 10, 10, pid, 'S'))
    monkeypatch.setattr(mod, 'enable_subreaper', lambda: None)
    monkeypatch.setattr(mod, 'boot_id', lambda: 'test')
    monkeypatch.setattr(mod, 'gpu_sample', lambda: {})
    monkeypatch.setattr(mod, 'cleanup_wave', cleanup)
    monkeypatch.setattr(mod.subprocess, 'Popen', popen)
    monkeypatch.setattr(mod.signal, 'signal', lambda *_: None)
    monkeypatch.setattr(mod.os, 'sched_getaffinity', lambda _: range(64), raising=False)
    monkeypatch.setattr(mod.os, 'sched_setaffinity', lambda *_: None, raising=False)
    for name in ('driver', 'caption'):
        (tmp_path / f'{name}.json').write_text(json.dumps({'argv': [name]}))
    root = tmp_path / 'run'
    root.mkdir()
    artifact = root / 'output/tasks/existing/success.json'
    artifact.parent.mkdir(parents=True)
    artifact.write_text('already committed')
    args = SimpleNamespace(run_root=str(root), seconds=900, command_json=str(tmp_path / 'driver.json'),
                           service_command_json=str(tmp_path / 'caption.json'), health_url='http://unused')
    assert mod.supervise(args) == (0 if terminal == 'exhausted' else 1)
    state = json.loads((root / 'state.json').read_text())
    if terminal == 'exhausted':
        assert state['status'] == 'finished' and 'stop_reason' not in state
        assert state['finished_at'] == state['started_at'] + 2
        assert processes[101].returncode == 0
    else:
        assert state['stop_reason'] == 'caption_unavailable' and state['status'] == 'caption_unavailable'
        assert state['finished_at'] == state['started_at']  # 身份不明时不推进时钟等截止。
        assert processes[101].returncode == -15
    assert state['caption_terminal_status'] == terminal and state['caption_was_ready'] is was_ready
    assert state['owned_processes_stopped'] and cleaned == ['driver', 'caption']
    assert artifact.read_text() == 'already committed'
