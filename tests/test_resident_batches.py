import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ego_pipeline.async_executor import StreamingExecutor, _SlotRunner
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.store import artifact
from ego_pipeline.streaming import run_lock, run_streaming

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_resident_batches import run_batches  # noqa: E402


def inputs(tmp_path):
    cfg = load_config()
    cfg.update(scheduler='streaming', task_key_version=2, max_retries=0, hand_chunk_frames=5)
    cfg['stages']['hand_temporal']['enabled'] = True
    return read_sessions(generate_demo(tmp_path / 'inputs', seconds=1, fps=6)), cfg


def run(source, config, root, **kwargs):
    return run_batches(source, config, root, batches=2, deadline=time.time()+30,
                       admission_deadline=time.time()+20, progress=lambda _: None, **kwargs)


def test_reuses_workers_but_commits_two_fresh_ordered_sessions(tmp_path, monkeypatch):
    source, config = inputs(tmp_path)
    made, used = [], []
    original = _SlotRunner.run

    def observed(self, *args, **kwargs):
        used.append((str(self.runner.store.root), id(self), args[0]['stage']))
        return original(self, *args, **kwargs)

    def create(*args):
        ex = StreamingExecutor(*args)
        made.append(ex)
        return ex

    monkeypatch.setattr(_SlotRunner, 'run', observed)
    root = tmp_path / 'batches'
    result = run(source, config, root, executor_factory=create)
    assert result['status'] == 'completed' and result['executor_closed']
    assert len(made) == 1 and made[0].closed
    outputs = [Path(row['output']) for row in result['batches']]
    worker_ids = [{worker for path, worker, _ in used if path == str(out)} for out in outputs]
    assert worker_ids[1] <= worker_ids[0]  # 使用的是同一组已创建执行器，不只是同一个PID。
    summaries = [json.loads((out / 'latest-run.json').read_text()) for out in outputs]
    assert all(r['cached_tasks'] == 0 and r['succeeded'] == 1 for r in summaries)
    keys = [set(p.parent.name for p in out.glob('tasks/*/*/success.json')) for out in outputs]
    assert keys[0] == keys[1]
    arrays = []
    for out, summary in zip(outputs, summaries):
        row = next(iter(summary['sessions'].values()))
        path = Path(artifact(row, 'labels'))
        assert path.is_relative_to(out)
        with np.load(path) as labels:
            assert labels['features_57d'].shape == (6, 57)
            assert np.all(np.diff(labels['timestamps_s']) > 0)
            arrays.append({key: labels[key].copy() for key in labels.files})
    assert arrays[0].keys() == arrays[1].keys()
    for key in arrays[0]:
        np.testing.assert_equal(arrays[0][key], arrays[1][key])


@pytest.mark.parametrize('change', [{'cached_tasks': 1}, {'termination_reason': 'deadline', 'incomplete': 1},
                                    {'succeeded': 0, 'failed': 1}])
def test_failed_gate_stops_next_batch_and_closes_executor(tmp_path, change):
    source, config = inputs(tmp_path)
    made = []

    def create(*args):
        ex = StreamingExecutor(*args)
        made.append(ex)
        return ex

    def modified(*args, **kwargs):
        result = run_streaming(*args, **kwargs)
        result.update(change)
        return result

    result = run(source, config, tmp_path / 'batches', executor_factory=create, run_batch=modified)
    assert result['status'] == 'gate_failed' and made[0].closed
    assert result['batches'][1]['status'] == 'not_started'
    assert not Path(result['batches'][1]['output']).exists()


def test_exception_closes_executor_and_preserves_state(tmp_path):
    source, config = inputs(tmp_path)
    made = []

    def create(*args):
        ex = StreamingExecutor(*args)
        made.append(ex)
        return ex

    def failed(*args, **kwargs):
        raise RuntimeError('simulated scheduler failure')

    root = tmp_path / 'batches'
    with pytest.raises(RuntimeError, match='simulated'):
        run(source, config, root, executor_factory=create, run_batch=failed)
    result = json.loads((root / 'state.json').read_text())
    assert result['status'] == 'error' and made[0].closed
    assert result['batches'][0]['status'] == 'interrupted'
    assert result['batches'][1]['status'] == 'not_started'


def test_deadline_prevents_start_and_directory_cannot_restart(tmp_path):
    source, config = inputs(tmp_path)
    root = tmp_path / 'batches'
    result = run_batches(source, config, root, batches=2, deadline=2, admission_deadline=1,
                         clock=lambda: 3, executor_factory=lambda *_: pytest.fail('must not start'))
    assert result['status'] == 'deadline'
    assert all(row['status'] == 'not_started' for row in result['batches'])
    with pytest.raises(FileExistsError, match='重复启动'):
        run(source, config, root)


def test_duplicate_lock_and_shared_store_rejected(tmp_path):
    source, config = inputs(tmp_path)
    root = tmp_path / 'batches'
    with run_lock(root), pytest.raises(RuntimeError, match='已有调度器'):
        run(source, config, root)
    config['task_store_root'] = str(tmp_path / 'old-results')
    with pytest.raises(ValueError, match='共享结果'):
        run(source, config, root)


def test_admission_between_batches_preserves_first_success(tmp_path):
    source, config = inputs(tmp_path)
    now = [time.time()]

    def finish(*args, **kwargs):
        result = run_streaming(*args, **kwargs)
        now[0] += 100
        return result

    # 调度器本身用实时时钟；这里只将入口的接批时间单独控制。
    result = run_batches(source, config, tmp_path / 'batches', batches=2, deadline=time.time()+30,
                         admission_deadline=time.time()+20, clock=lambda: now[0],
                         run_batch=finish)
    assert result['status'] == 'deadline'
    assert result['batches'][0]['status'] == 'completed'
    assert result['batches'][1]['status'] == 'not_started'


def test_same_counts_but_different_session_identity_fails_gate(tmp_path):
    source, config = inputs(tmp_path)
    calls = []

    def changed(*args, **kwargs):
        result = run_streaming(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            result['sessions'] = {'wrong-session': next(iter(result['sessions'].values()))}
        return result

    result = run(source, config, tmp_path / 'batches', run_batch=changed)
    assert result['status'] == 'gate_failed'
    assert not result['batches'][1]['same_session_outcomes']
