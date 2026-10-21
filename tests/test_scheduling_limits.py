"""拆分名额必须让 GPU 越过 CPU 堵塞，同时保留旧配置的全局上限。"""
import json
from concurrent.futures import Future

import pytest

from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import Resources, Task
from ego_pipeline.scheduling_limits import in_flight_room


def task(gpus=0, cpus=1, name='x'):
    return Task(name, 'hands' if gpus else 'index', {}, {}, {}, Resources(cpus=cpus, gpus=gpus), 'test')


@pytest.mark.parametrize('key', ['in_flight_cpu', 'in_flight_geometry'])
@pytest.mark.parametrize('value', [0, -1, True, 1.5, '2'])
def test_invalid_limit(tmp_path, key, value):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'streaming': {key: value}}))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_fingerprint_uses_cpu_quota_and_missing_side_falls_back():
    options = {'in_flight': 3, 'in_flight_cpu': 2}
    tasks = [task(), task(gpus=1)]
    assert in_flight_room(options, tasks, 'cpu', fingerprints=1) == 0
    assert in_flight_room(options, tasks, 'geometry', fingerprints=1) == 2
    assert in_flight_room({'in_flight': 3}, tasks, 'geometry', fingerprints=1) == 0


def test_executor_split_allows_gpu_when_cpu_full(tmp_path):
    config = load_config()
    config['streaming'].update(in_flight=1, in_flight_cpu=1, in_flight_geometry=2,
                               geometry_slots=2, cpu_slots=2)
    executor = StreamingExecutor(str(tmp_path), config)
    cpu = next(s for s in executor.slots if s.kind == 'cpu')
    pending = Future()
    executor.pending[pending] = (task(), cpu, 0, 0, 0)
    cpu.active['cpu'] = 'index'
    assert executor.capacity(task()) == 0
    assert executor.capacity(task(gpus=1)) == 2
    assert executor.capacity() == 2
    config['streaming']['in_flight_geometry'] = None
    config['streaming']['in_flight_cpu'] = None
    assert executor.capacity(task(gpus=1)) == 0
    executor.pending.clear()
    cpu.active.clear()
    executor.close()


def test_cpu_budget_still_blocks_gpu_in_split_mode(tmp_path):
    config = load_config()
    config['streaming'].update(in_flight_cpu=4, in_flight_geometry=4, cpu_budget=4, fingerprint_slots=1)
    executor = StreamingExecutor(str(tmp_path), config)
    cpu = next(s for s in executor.slots if s.kind == 'cpu')
    executor.pending[Future()] = (task(cpus=3), cpu, 0, 0, 0)
    assert executor.capacity(task(gpus=1)) == 0
    executor.pending.clear()
    executor.close()


@pytest.mark.parametrize('value', [0, 3, True, '2'])
def test_invalid_tasks_per_gpu(tmp_path, value):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'geometry': {'tasks_per_gpu': value}}))
    with pytest.raises(ValueError, match='tasks_per_gpu'):
        load_config(path)


def test_two_hands_share_physical_slot_but_camera_cannot(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'geometry': {'tasks_per_gpu': 2},
                               'streaming': {'geometry_slots': 1}}))
    config = load_config(path)
    assert config['stages']['hands']['max_concurrent_requests'] == 2
    executor = StreamingExecutor(str(tmp_path / 'run'), config)
    slot = executor.slots[0]
    slot.active['one'] = 'hands'
    assert executor.capacity(task(gpus=1)) == 1
    camera = Task('cam', 'camera', {}, {}, {}, Resources(gpus=1), 'test')
    assert executor.capacity(camera) == 0
    slot.active['two'] = 'hands'
    assert executor.capacity(task(gpus=1)) == 0
    slot.active.clear()
    executor.close()


def test_concurrency_conflict_rejected(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'geometry': {'tasks_per_gpu': 1},
                               'resident_policy': {'cooperative_feed': True}}))
    with pytest.raises(ValueError, match='冲突'):
        load_config(path)


def test_shared_crop_cpu_counted_once_without_underreserving_first_task(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'geometry': {'tasks_per_gpu': 2, 'shared_crop_cpus': 8},
        'streaming': {'geometry_slots': 2, 'cpu_budget': 18, 'fingerprint_slots': 2},
        'stages': {'hands': {'resources': {'cpus': 12, 'gpus': 1}}}}))
    config = load_config(path)
    executor = StreamingExecutor(str(tmp_path / 'run'), config)
    slot, other = executor.slots[:2]
    first, second = task(gpus=1, cpus=12, name='a'), task(gpus=1, cpus=12, name='b')
    executor.pending[Future()] = (first, slot, 0, 0, 0)
    slot.active[first.key] = 'hands'
    assert executor.used_cpus == 12
    assert executor._cpu_fits(slot, second)
    assert not executor._cpu_fits(other, second)
    assert executor.capacity(second) == 1
    executor.pending[Future()] = (second, slot, 0, 0, 0)
    slot.active[second.key] = 'hands'
    assert executor.used_cpus == 16
    assert executor.capacity(task()) == 0
    executor.pending.clear()
    slot.active.clear()
    executor.close()


def test_waiting_camera_drains_slot_and_failed_session_releases_reservation(tmp_path):
    config=load_config()
    config['resident_policy']['cooperative_feed']=True
    config['streaming']['geometry_slots']=1
    executor=StreamingExecutor(str(tmp_path),config)
    slot=executor.slots[0]
    slot.active['a']='hands'
    camera=Task('waiting-camera','camera',{}, {}, {},Resources(gpus=1),'test')
    executor.mark_ready(camera)
    assert executor.capacity(camera)==0
    assert executor.capacity(task(gpus=1))==0, 'cannot refill a slot that must become exclusive'
    slot.active.clear()
    assert executor.capacity(camera)==1
    assert executor.capacity(task(gpus=1))==0, 'empty reserved slot must go to waiting exclusive stage'
    executor.forget_ready_session(camera.session_id)
    assert executor.capacity(task(gpus=1))==1
    executor.close()


def test_camera_drain_respects_stage_slots_and_leaves_other_hands_capacity(tmp_path):
    config=load_config()
    config['resident_policy']['cooperative_feed']=True
    config['streaming'].update(geometry_slots=3,geometry_stage_slots={'camera':1})
    executor=StreamingExecutor(str(tmp_path),config)
    for slot in executor.slots[:3]:
        slot.active[slot.name]='hands'
    camera=Task('camera','camera',{}, {}, {},Resources(gpus=1),'test')
    executor.mark_ready(camera)
    assert executor._draining_slots()=={'geometry-0'}
    assert executor.capacity(task(gpus=1))==2
    for slot in executor.slots[:3]:
        slot.active.clear()
    executor.close()
