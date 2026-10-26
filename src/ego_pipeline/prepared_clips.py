"""整片段借用的输入契约：复用已验证的源索引和标定，保留原 PTS。"""
import json
from pathlib import Path

from .config import source_version
from .contracts import Session, Task, digest
from .store import TaskStore, artifact
from .video_segments import plan_video_segments


def recipe_digest(config):
    return digest({'stages': config['_logical_stage_config'], 'long_video': {
        key: config['long_video'][key] for key in ('target_s', 'max_s', 'max_split_depth', 'hand_chunk_s')},
        'code_recipe': 1, 'code_version': source_version()})


def payload_for(source, clip, config):
    return {'schema': 'long-video.prepared-clip.v1', 'source': source['source'].to_dict(),
            'fingerprints': source['fingerprints'], 'clip': clip, 'recipe': recipe_digest(config),
            'source_index_key': source['upstream']['index'], 'calibration_key': source['upstream']['calibration']}


def validate_payload(payload, config):
    if payload.get('schema') != 'long-video.prepared-clip.v1' or payload.get('recipe') != recipe_digest(config):
        raise ValueError('借入片段的处理配方不一致')
    source = Session(**payload['source'])
    if source.right_video_path or source.imu_path or not Path(source.video_path).is_absolute():
        raise ValueError('借入源必须是绝对路径单目视频')
    fingerprints = payload['fingerprints']
    store = TaskStore(config['task_store_root'])
    results = {}
    for stage, key in (('index', 'source_index_key'), ('calibration', 'calibration_key')):
        result = store.lookup(payload[key], verify=True)
        if result is None:
            raise ValueError('共享源准备产物不存在或校验失败')
        task = Task.from_dict(result['task'])
        if task.stage != stage or task.key != payload[key]:
            raise ValueError('共享准备任务身份错误')
        actual = task.inputs.get('fingerprints', {})
        if not actual.get('video_path') or any(fingerprints.get(k) != v for k, v in actual.items()):
            raise ValueError('共享准备源指纹不一致')
        if stage == 'calibration' and task.upstream.get('index') != payload['source_index_key']:
            raise ValueError('源标定未引用指定源索引')
        results[stage] = result
    index_path = artifact(results['index'], 'index')
    index = json.loads(Path(index_path).read_text())
    options = config['long_video']
    clip = payload['clip']
    segments = plan_video_segments(index, target_s=options['target_s'], max_s=options['max_s'],
                                   allowed_intervals=source.allowed_intervals)
    matched = [segment for segment in segments if all(clip.get(k) == v for k, v in segment.items())]
    if len(matched) != 1:
        raise ValueError('借入片段不属于原 PTS 分段计划')
    expected_id = 'clip-' + digest({'source_id': source.session_id, 'fingerprints': fingerprints,
        'segment': matched[0], 'recipe': {k: options[k] for k in ('target_s', 'max_s', 'max_split_depth')}})[:32]
    expected = {**matched[0], 'clip_id': expected_id, 'source_id': source.session_id,
        'source_fingerprint': fingerprints['video_path'], 'calibration_group_id': source.session_id,
        'coordinate_scope': 'independent_clip', 'coordinate_segment_id': expected_id,
        'parent_clip_id': None,
        'cut_reason': 'precheck_interval' if source.allowed_intervals is not None else 'duration'}
    if clip != expected:
        raise ValueError('借入片段坐标、父源或身份不一致')
    return source, index, index_path, artifact(results['calibration'], 'calibration')
