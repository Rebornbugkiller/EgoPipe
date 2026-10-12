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
                           command_json=str(command))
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
                           command_json=str(command), seconds=600)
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
    args = SimpleNamespace(cpu_budget=64, command_json=str(command),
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


class FakeProcess:
    """只提供 poll() 的最小替身；组件树清理测试不需要真实进程。"""

    def __init__(self, pid, returncode=None):
        self.pid, self.returncode = pid, returncode

    def poll(self):
        return self.returncode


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


def test_component_tree_excludes_driver_other_component_and_reused_pid(monkeypatch):
    mod = module()
    base = sys.modules["overnight_benchmark"]
    identity = base.ProcessIdentity
    rows = {
        20: identity(20, 200, 10, 20, "S"),
        21: identity(21, 210, 20, 20, "S"),
        22: identity(22, 220, 10, 22, "S"),  # 本代被收养的独立 session。
        23: identity(23, 999, 10, 23, "S"),  # 已知 PID 复用，不能因标记相同而回收。
        30: identity(30, 300, 10, 30, "S"),
        31: identity(31, 310, 30, 30, "S"),
        32: identity(32, 320, 10, 32, "S"),
        40: identity(40, 400, 10, 40, "S"),  # 其他组件的进程树。
    }
    tokens = {22: "component-0", 23: "component-0", 32: "driver", 40: "component-1"}
    tree = mod.RoundProcessTree(rows[20], {20, 30, 40}, ownership_token="component-0",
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

