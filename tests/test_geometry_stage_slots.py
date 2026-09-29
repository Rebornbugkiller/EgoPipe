"""共享GPU槽路由：限制副本不独占硬件，不改任务质量身份。"""
import json
import threading
import time

import pytest

from ego_pipeline.async_executor import StreamingExecutor, _SlotRunner
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task


def task(name, stage):
    return Task(name, stage, {}, {}, resources=Resources(cpus=1, gpus=1))


def config():
    value = load_config()
    value['scheduler'] = 'streaming'
    value['streaming']['geometry_stage_slots'] = {'calibration': 2}
    return value


def test_limited_calibration_does_not_reserve_other_five_slots(tmp_path, monkeypatch):
    released = threading.Event()

    def run(self, payload, submitted_at, attempt_budget=None):
        assert released.wait(3)
        value = Task.from_dict(payload)
        return {'task_key': value.key, 'status': 'succeeded',
                'execution': {'resident_active_stages': [value.stage]}}

    monkeypatch.setattr(_SlotRunner, 'run', run)
    executor = StreamingExecutor(str(tmp_path), config())
    try:
        executor.submit(task('cal-a', 'calibration'))
        executor.submit(task('cal-b', 'calibration'))
        assert executor.capacity(task('cal-c', 'calibration')) == 0
        assert executor.capacity(task('camera', 'camera')) == 5
        for i in range(5):
            executor.submit(task(f'other-{i}', 'hands' if i % 2 else 'camera'))
        assert len(executor.pending) == 7
        assert sum(s.busy for s in executor.slots if s.kind == 'geometry') == 7
        released.set()
        deadline = time.monotonic() + 3
        while executor.pending and time.monotonic() < deadline:
            executor.wait_one(.1)
        assert not executor.pending
        assert executor.capacity(task('cal-c', 'calibration')) == 2
        # 同一7槽，没有将标定槽永久留给标定，重阶段仍能用所有槽。
        assert executor.capacity(task('camera', 'camera')) == 7
        executor.submit(task('cal-c', 'calibration'))
        assert executor.wait_one(3)['status'] == 'succeeded'
        rows = [json.loads(line) for line in executor.events.read_text().splitlines()]
        submits = [r for r in rows if r['event'] == 'submitted' and r['stage'] == 'calibration']
        assert {r['slot'] for r in submits} == {'geometry-0', 'geometry-1'}
        assert submits[-1]['resident_reuse_expected'] is True
    finally:
        released.set()
        executor.close()


def test_preload_obeys_same_replica_limit(tmp_path, monkeypatch):
    calls = []

    def preload(self, stages):
        calls.append(stages)
        return {'model_ready': True}

    monkeypatch.setattr(_SlotRunner, 'preload', preload)
    executor = StreamingExecutor(str(tmp_path), config())
    try:
        refs = executor.preload()
        assert all(ref.result(timeout=3)['model_ready'] for ref in refs)
        assert len(calls) == 7
        assert sum('calibration' in stages for stages in calls) == 2
        assert sum('hands' in stages for stages in calls) == 7
        assert sum('camera' in stages for stages in calls) == 7
    finally:
        executor.close()


def test_calibration_only_preload_starts_only_two_actors(tmp_path, monkeypatch):
    monkeypatch.setattr(_SlotRunner, 'preload', lambda self, stages: stages)
    executor = StreamingExecutor(str(tmp_path), config())
    try:
        refs = executor.preload(['calibration'])
        assert [r.result(timeout=3) for r in refs] == [['calibration'], ['calibration']]
        assert sum(s.worker is not None for s in executor.slots) == 2
        # Actor死亡/驱逐后仍能在原共享槽重新获取，不依赖伪热态或外部锁。
        slot = executor.slots[0]
        executor._discard_worker(slot)
        assert executor.capacity(task('retry', 'calibration')) == 2
    finally:
        executor.close()


@pytest.mark.parametrize('limits', [[], None, {'index': 1}, {'calibration': 0},
                                    {'calibration': 8}, {'hands': True}, {'camera': 1.5}])
def test_invalid_stage_slot_limits_are_rejected(tmp_path, limits):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'streaming': {'geometry_stage_slots': limits}}))
    with pytest.raises(ValueError, match='geometry_stage_slots'):
        load_config(path)


def test_default_keeps_all_geometry_slots_and_cpu_work_unrestricted(tmp_path):
    cfg = load_config()
    executor = StreamingExecutor(str(tmp_path), cfg)
    try:
        assert all(executor.capacity(task(stage, stage)) == 7 for stage in ('calibration', 'camera', 'hands'))
        cfg['streaming']['geometry_stage_slots'] = {'calibration': 2}
        cpu = Task('provided', 'calibration', {}, {}, resources=Resources(cpus=1, gpus=0))
        assert executor.capacity(cpu) == 4
    finally:
        executor.close()


@pytest.mark.parametrize('priority,limits', [(['hands'], {}), (['index'], {'calibration': 2}),
    (['calibration', 'calibration'], {'calibration': 2}), ('calibration', {'calibration': 2}),
    ([1], {'calibration': 2}), (['calibration'], {'calibration': 7})])
def test_priority_requires_bounded_slots_and_spare_capacity(tmp_path, priority, limits):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'streaming': {'geometry_stage_slots': limits,
                                             'geometry_priority_stages': priority}}))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize('priority', [False, True])
def test_bounded_upstream_priority_preserves_downstream_progress_and_exports(tmp_path, monkeypatch, priority):
    from dataclasses import replace

    import ego_pipeline.streaming as streaming
    from ego_pipeline.contracts import read_sessions
    from ego_pipeline.demo import generate_demo
    from ego_pipeline.operators import OperatorRunner
    from ego_pipeline.pipeline import run_pipeline

    submissions = []

    class ControlledExecutor:
        def __init__(self, root, config):
            self.runner = OperatorRunner(root, config)
            self.pending = []
            self.calibration_completed = 0
            self.index_completed = 0

        def available(self, task):
            kind = StreamingExecutor.kind(task)
            slots = list(range({'geometry': 3, 'caption': 2, 'cpu': 4}[kind]))
            if kind == 'geometry' and task.stage == 'calibration':
                slots = [0]
            busy = {slot for slot, old, result in self.pending if StreamingExecutor.kind(old) == kind}
            return [slot for slot in slots if slot not in busy]

        def capacity(self, task=None):
            return len(self.available(task)) if task else 16 - len(self.pending)

        def submit(self, task):
            slot = self.available(task)[0]
            submissions.append((task.stage, slot, self.calibration_completed))
            self.pending.append((slot, task, self.runner.run(task.to_dict())))
            return task.key

        def wait_one(self, timeout_s=None):
            if not self.pending:
                return None
            # 先让全部索引完成，固定调度输入，避免测试依赖指纹线程时机。
            if self.index_completed < 6 and not any(t.stage == 'index' for _, t, _ in self.pending):
                return None
            rank = {'index': 0, 'calibration': 1}
            i = min(range(len(self.pending)), key=lambda i: rank.get(self.pending[i][1].stage, 2))
            slot, task, result = self.pending.pop(i)
            if task.stage == 'index':
                self.index_completed += 1
            if task.stage == 'calibration':
                self.calibration_completed += 1
            return result

        def close(self):
            self.runner.close()

    monkeypatch.setattr(streaming, 'make_executor', ControlledExecutor)
    original = read_sessions(generate_demo(tmp_path / 'inputs', seconds=1))[0]
    sessions = [replace(original, session_id=f's{i}') for i in range(6)]
    cfg = load_config()
    cfg.update(scheduler='streaming', max_retries=0)
    cfg['streaming'].update(geometry_slots=3, geometry_stage_slots={'calibration': 1},
                            geometry_priority_stages=['calibration'] if priority else [])
    for stage in ('calibration', 'camera', 'hands'):
        cfg['stages'][stage]['resources']['gpus'] = 1
    cfg['stages']['hand_temporal']['enabled'] = True
    result = run_pipeline(sessions, cfg, tmp_path / 'out', lambda _: None)
    assert result['succeeded'] == 6 and result['failed'] == result['incomplete'] == 0
    heavy_on_producer = [(stage, completed) for stage, slot, completed in submissions
                         if slot == 0 and stage in ('camera', 'hands')]
    if priority:
        assert all(completed == 6 for _, completed in heavy_on_producer)
    else:
        assert any(completed < 6 for _, completed in heavy_on_producer)
    # 有标定仍在排队时，下游确实能用其他共享槽推进，不是整批阶段屏障。
    assert any(stage in ('camera', 'hands') and completed < 6 for stage, _, completed in submissions)
