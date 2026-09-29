import gc
import json
import threading
import time
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_backends import fake_torch
from test_backends import request as droid_request
from test_resident import configuration, request

from ego_pipeline.backends.bridge import BackendProfiler
from ego_pipeline.backends.common import BackendError, SampleRejected
from ego_pipeline.backends.resident import ResidentCommandBackend, ResidentServicePool
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Task, read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.operators import OperatorRunner
from ego_pipeline.pipeline import run_pipeline
from ego_pipeline.store import TaskStore


def rejecting_config(tmp_path):
    cfg = configuration(tmp_path)
    cfg['reuse_after_sample_rejection'] = True
    script = Path(cfg['argv'][1])
    code = script.read_text().replace('if request.get("die"):', '''if request.get("reject"):
            from ego_pipeline.backends.common import SampleRejected
            raise SampleRejected('droid_insufficient_keyframes', 'fixture keyframes insufficient')
        if request.get("die"):''')
    # CPU替身显式模拟已验证DROID清理路径；不是实际模型速度/质量证据。
    script.write_text(code.replace('serve(Model(),', 'Model.__module__ = "ego_pipeline.backends.droid"\nserve(Model(),'))
    return cfg


def test_bad_good_bad_good_keeps_one_service_and_one_load(tmp_path):
    cfg = rejecting_config(tmp_path)
    pool = ResidentServicePool(tmp_path/'pool', {'gpu_total_memory_gb': 100})
    identities = []
    try:
        for i, bad in enumerate([True, False, True, False]):
            req = request(tmp_path/str(i), name='bad' if bad else 'good', reject=bad)
            if bad:
                with pytest.raises(SampleRejected) as found:
                    pool.run('camera-test', cfg, req, 8)
                assert found.value.service_reusable
                assert found.value.metrics['request_cleanup_completed']
                assert not (Path(req['output_dir'])/'response.json').exists()
            else:
                artifacts, metrics = pool.run('camera-test', cfg, req, 8)
                assert metrics['model_loads_total'] == 1
                assert json.loads(Path(artifacts['calibration']).read_text())['diagnostics']['source'] == 'good'
            identities.append(pool.services['camera-test'].identity)
        assert all(identity == identities[0] for identity in identities)
        assert pool.evictions == 0
        assert pool.services['camera-test'].starts == 1
    finally:
        pool.close()


def test_unconfirmed_cleanup_and_unknown_code_never_keep_service(tmp_path):
    cfg = configuration(tmp_path)
    script = Path(cfg['argv'][1])
    script.write_text(script.read_text().replace('if request.get("die"):', '''if request.get("reject"):
            from ego_pipeline.backends.common import SampleRejected
            raise SampleRejected('droid_insufficient_keyframes', 'unconfirmed cleanup')
        if request.get("die"):'''))
    backend = ResidentCommandBackend(cfg)
    try:
        with pytest.raises(SampleRejected) as found:
            backend.run(request(tmp_path/'bad', reject=True))
        assert not found.value.service_reusable and not backend.alive
        with pytest.raises(BackendError):
            backend._check_result({'status': 'failed', 'error_type': 'SampleRejected',
                                   'failure_kind': 'sample_rejected', 'error_code': 'unknown',
                                   'retryable': False, 'service_reusable': True})
    finally:
        backend.close()


def test_reuse_candidate_is_disabled_by_default(tmp_path):
    cfg = rejecting_config(tmp_path)
    cfg.pop('reuse_after_sample_rejection')
    backend = ResidentCommandBackend(cfg)
    try:
        with pytest.raises(SampleRejected) as found:
            backend.run(request(tmp_path/'bad', reject=True))
        assert not backend.alive and not found.value.service_reusable
        assert found.value.metrics['request_cleanup_completed']
    finally:
        backend.close()


def test_failure_metrics_cleanup_clears_traceback_tensor_cycles(tmp_path, monkeypatch):
    class Token:
        pass

    class CUDA:
        def synchronize(self):
            pass

        def reset_peak_memory_stats(self):
            pass

        def memory_reserved(self):
            return 10

        def empty_cache(self):
            assert backend.ref() is None

        def max_memory_reserved(self):
            return 20

        def max_memory_allocated(self):
            return 15

    class Backend:
        model = None
        last_metrics = {'track_decoded_frames': 3}

        def _load(self):
            self.model = object()

        def run(self, req):
            self._load()
            state = Token()
            state.cycle = state
            self.ref = weakref.ref(state)
            raise SampleRejected('droid_insufficient_keyframes', 'bad')

    backend = Backend()
    monkeypatch.setattr(BackendProfiler, '_cuda', staticmethod(lambda: CUDA()))
    profiler = BackendProfiler(backend, release_idle_cuda_cache=True)
    with pytest.raises(SampleRejected) as found:
        profiler.run(request(tmp_path/'out'))
    assert found.value.service_reusable and found.value.metrics['model_loads'] == 1
    assert found.value.metrics['track_decoded_frames'] == 3
    assert backend.model is not None and backend.ref() is None


def test_failure_commit_stops_retry_and_resume_reuses_terminal_record(tmp_path, monkeypatch):
    calls = []

    def execute(self, task, output):
        calls.append(task.key)
        raise SampleRejected('droid_insufficient_keyframes', 'bad video')

    monkeypatch.setattr(OperatorRunner, '_execute', execute)
    config = {**load_config(), 'max_retries': 2, 'retry_backoff_s': 0}
    task = Task('bad', 'camera', {}, {'backend': 'droid'})
    for i in range(2):
        runner = OperatorRunner(str(tmp_path/'out'), config)
        result = runner.run(task.to_dict())
        runner.close()
        assert result['status'] == 'failed' and result['retryable'] is False
        assert result.get('reused_terminal_failure', False) == bool(i)
    assert calls == [task.key]
    assert len(list((tmp_path/'out').glob('tasks/*/*/attempts/*/state.json'))) == 1
    changed = replace(task, config={'backend': 'droid', 'warmup': 3})
    runner = OperatorRunner(str(tmp_path/'out'), config)
    runner.run(changed.to_dict())
    runner.close()
    assert calls == [task.key, changed.key]


def test_streaming_skips_only_unstarted_bad_video_work(tmp_path, monkeypatch):
    source = read_sessions(generate_demo(tmp_path/'input', seconds=1, fps=6))[0]
    sources = [replace(source, session_id=s) for s in ['bad', 'good']]
    config = load_config()
    config.update(scheduler='streaming', hand_chunk_frames=1, retry_backoff_s=0, max_retries=2)
    config['streaming'].update(cpu_slots=1, in_flight=1)
    config['stages']['hand_temporal']['enabled'] = True
    old = OperatorRunner._execute
    executed = []

    def execute(self, task, output):
        executed.append((task.session_id, task.stage))
        if task.session_id == 'bad' and task.stage == 'camera':
            raise SampleRejected('droid_insufficient_keyframes', 'bad video')
        return old(self, task, output)

    monkeypatch.setattr(OperatorRunner, '_execute', execute)
    result = run_pipeline(sources, config, tmp_path/'out', lambda _: None)
    assert result['succeeded'] == result['failed'] == 1
    assert result['sessions']['bad']['skipped_unstarted']['export'] == 1
    assert result['sessions']['bad']['skipped_unstarted']['hands'] > 0
    assert executed.count(('bad', 'camera')) == 1
    assert ('good', 'export') in executed and ('bad', 'export') not in executed


def test_rejection_preserves_already_running_hand_commit(tmp_path, monkeypatch):
    source = read_sessions(generate_demo(tmp_path/'input', seconds=1, fps=6))[0]
    config = load_config()
    config.update(scheduler='streaming', hand_chunk_frames=1, retry_backoff_s=0)
    config['streaming'].update(cpu_slots=3, in_flight=4)
    started, rejected = threading.Event(), threading.Event()
    original = OperatorRunner._execute

    def execute(self, task, output):
        if task.stage == 'camera':
            assert started.wait(3)
            rejected.set()
            raise SampleRejected('droid_insufficient_keyframes', 'bad video')
        if task.stage == 'hands':
            started.set()
            assert rejected.wait(3)
            time.sleep(.1)  # 拒绝事件先返回调度器，已派手块稍后正常提交。
        return original(self, task, output)

    monkeypatch.setattr(OperatorRunner, '_execute', execute)
    out = tmp_path/'out'
    result = run_pipeline([source], config, out, lambda _: None)
    assert result['failed'] == 1 and result['incomplete'] == 0
    commits = [json.loads(p.read_text()) for p in out.glob('tasks/*/*/success.json')]
    hands = [x for x in commits if x['task']['stage'] == 'hands']
    row = result['sessions'][source.session_id]
    assert hands and len(hands) + row['skipped_unstarted']['hands'] == 6
    assert not any(x['task']['stage'] == 'export' for x in commits)


def test_droid_bad_good_bad_good_creates_fresh_video_state(tmp_path, monkeypatch):
    from ego_pipeline.backends import droid

    weights = tmp_path/'weights'
    weights.write_bytes(b'fake')
    mode, loaded, references = [False], [], []

    class Model:
        def __init__(self, args):
            self.video = SimpleNamespace(counter=SimpleNamespace(value=0))
            self.load_weights(args.weights)
            references.append(weakref.ref(self))

        def load_weights(self, name):
            self.net = object()
            loaded.append(name)

        def track(self, index, image, intrinsics):
            self.video.counter.value += int(mode[0])

        def terminate(self, frames):
            assert [r[0] for r in frames] == [0, 1, 2]
            assert self.video.counter.value == 3
            return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(3)])

    modules = {'torch': fake_torch(), 'droid': SimpleNamespace(Droid=Model),
               'cv2': SimpleNamespace(resize=lambda image, size: np.zeros((size[1], size[0], 3), np.uint8))}
    monkeypatch.setattr(droid, 'dependency', lambda name: modules[name])
    monkeypatch.setattr(droid, 'iter_video_frames', lambda req: ((i, np.zeros((100, 100, 3), np.uint8)) for i in range(3)))
    backend = droid.DroidBackend({'weights': str(weights), 'warmup': 2, 'buffer': 32})
    for good in (False, True, False, True):
        mode[0] = good
        if good:
            assert Path(backend.run(droid_request(tmp_path))['camera']).exists()
        else:
            with pytest.raises(SampleRejected):
                backend.run(droid_request(tmp_path))
    gc.collect()
    assert loaded == [str(weights)] and len(references) == 4
    assert all(ref() is None for ref in references)


def test_rejection_lookup_rejects_forged_task_key(tmp_path):
    task = Task('bad', 'camera', {}, {'backend': 'droid'})
    store = TaskStore(tmp_path)
    attempt, _ = store.begin(task)
    store.fail(task, attempt, SampleRejected('droid_insufficient_keyframes', 'bad'), 1)
    p = store.directory(task.key)/'attempts'/attempt/'state.json'
    row = json.loads(p.read_text())
    row['task']['session_id'] = 'forged'
    p.write_text(json.dumps(row))
    assert store.lookup_rejection(task.key) is None


def test_rejection_commit_survives_failed_latest_mirror(tmp_path, monkeypatch):
    import ego_pipeline.store as module

    task = Task('bad', 'camera', {}, {'backend': 'droid'})
    store = TaskStore(tmp_path)
    attempt, _ = store.begin(task)
    original = module.write_json

    def write(path, value):
        if Path(path).name == 'latest.json':
            raise OSError('fixture mirror failure')
        return original(path, value)

    monkeypatch.setattr(module, 'write_json', write)
    result = store.fail(task, attempt, SampleRejected('droid_insufficient_keyframes', 'bad'), 1)
    assert 'persistence_warning' in result
    assert store.lookup_rejection(task.key)['reused_terminal_failure']
    (store.directory(task.key)/'latest.json').unlink()
    assert store.lookup_rejection(task.key)['reused_terminal_failure']


def test_worker_death_after_rejection_does_not_repeat_bad_sample(tmp_path, monkeypatch):
    from test_streaming import SimulatedActorDeath, fake_ray_executor

    from ego_pipeline.async_executor import _SlotRunner

    calls = []
    original = _SlotRunner.run

    def reject(self, task, output):
        calls.append(task.key)
        raise SampleRejected('droid_insufficient_keyframes', 'bad')

    def die(self, *args):
        original(self, *args)
        raise SimulatedActorDeath()

    monkeypatch.setattr(OperatorRunner, '_execute', reject)
    monkeypatch.setattr(_SlotRunner, 'run', die)
    cfg = {**load_config(), 'retry_backoff_s': 0, 'max_retries': 2}
    task = Task('bad', 'camera', {}, {'backend': 'droid'})
    executor = fake_ray_executor(tmp_path, cfg)
    try:
        executor.submit(task)
        result = executor.wait_one(1)
        assert result['status'] == 'failed' and result['recovered_after_worker_death']
        assert result['error_code'] == 'droid_insufficient_keyframes' and calls == [task.key]
    finally:
        executor.close()
