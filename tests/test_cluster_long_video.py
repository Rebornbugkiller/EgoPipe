"""借用完整虚拟片段，租约提交必须核验父源与独立片段的完整 DAG。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from ego_pipeline.cluster import ClusterController, NodeSpec
from ego_pipeline.cluster_source import ClusterSessionSource
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.demo import generate_demo
from ego_pipeline.prepared_clips import validate_payload
from ego_pipeline.store import artifact
from ego_pipeline.streaming import run_streaming


@pytest.mark.parametrize("duplicates", [False, True])
def test_two_nodes_share_prepared_clips_and_commit_full_source_dag(tmp_path, duplicates):
    source = replace(read_sessions(generate_demo(tmp_path/'input', seconds=2))[0], session_id='original')
    sources = [source, replace(source, session_id='same-bytes')] if duplicates else [source]
    expected = 4 * len(sources)
    config = load_config()
    config.update(scheduler='streaming', task_key_version=2, max_retries=0, task_store_root=str(tmp_path/'store'))
    config['long_video'].update(enabled=True, target_s=.5, hand_chunk_s=.25)
    config['streaming'].update(active_sessions=2, deadline_after_s=20)
    with ClusterController(tmp_path/'db', tmp_path/'mirror', [tmp_path/'store']) as controller:
        controller.configure_sources({s.session_id: 'producer' for s in sources})
        # 保证覆盖借用路径，不依赖两线程启动先后或空队列轮询时机。
        import threading
        borrowed = threading.Event()
        claim = controller.claim

        def consumer_first(node_id):
            if node_id == 'producer' and not borrowed.is_set():
                return None
            lease = claim(node_id)
            if node_id == 'consumer' and lease is not None:
                borrowed.set()
            return lease

        controller.claim = consumer_first
        consumer = ClusterSessionSource(controller, NodeSpec('consumer', active_limit=2, prefetch_limit=1), heartbeat_seconds=.1)
        producer = ClusterSessionSource(controller, NodeSpec('producer', active_limit=2, prefetch_limit=1), heartbeat_seconds=.1)
        def run(node, source_handle, sessions):
            cfg=deepcopy(config)
            cfg['cluster']['node_id']=node
            return run_streaming(sessions,cfg,tmp_path/node,lambda _: None,session_source=source_handle)
        with ThreadPoolExecutor(2) as pool:
            a=pool.submit(run,'consumer',consumer,[])
            b=pool.submit(run,'producer',producer,sources)
            results=[a.result(timeout=30),b.result(timeout=30)]
        assert all(r['termination_reason']=='completed' for r in results), results
        assert sum(r['succeeded'] for r in results)==expected
        ids=[sid for r in results for sid in r['sessions']]
        assert len(ids)==len(set(ids))==expected
        assert controller.status()['done'] and controller.status()['counts']['succeeded']==expected
        assert results[0]['cluster']['claimed'] > 0
        assert all(row['status']=='succeeded' for row in controller.source_status('original')['clips'].values())


def test_source_failure_finishes_batch_without_fabricating_clips(tmp_path):
    from ego_pipeline.contracts import Session
    config=load_config()
    config.update(scheduler='streaming',task_key_version=2,max_retries=0,task_store_root=str(tmp_path/'store'))
    config['long_video']['enabled']=True
    config['cluster']['node_id']='producer'
    config['streaming']['deadline_after_s']=5
    with ClusterController(tmp_path/'db',tmp_path/'mirror',[tmp_path/'store']) as controller:
        controller.configure_sources({'missing':'producer'})
        source=ClusterSessionSource(controller,NodeSpec('producer'),heartbeat_seconds=.1)
        result=run_streaming([Session('missing',str(tmp_path/'missing.mp4'))],config,tmp_path/'run',
                             lambda _:None,session_source=source)
        assert result['failed_sources']==1 and result['succeeded']==0
        assert controller.status()['done']
        assert controller.status()['total']==0
        assert controller.source_status('missing')['status']=='failed'


def test_cross_node_commit_and_payload_reject_changed_source_plan(tmp_path):
    source = replace(read_sessions(generate_demo(tmp_path/'input', seconds=1))[0], session_id='source')
    config=load_config()
    config.update(scheduler='streaming',task_key_version=2,max_retries=0,task_store_root=str(tmp_path/'store'))
    config['long_video'].update(enabled=True,target_s=.5,hand_chunk_s=.25)
    config['cluster']['node_id']='node'
    config['streaming']['deadline_after_s']=10
    with ClusterController(tmp_path/'db',tmp_path/'mirror',[tmp_path/'store']) as controller:
        controller.configure_sources({'source':'node'})
        handle=ClusterSessionSource(controller,NodeSpec('node'),heartbeat_seconds=.1)
        result=run_streaming([source],config,tmp_path/'run',lambda _:None,session_source=handle)
        assert result['succeeded']==2
        sid=next(iter(result['sessions']))
        item=controller._get('sessions',sid)
        payload=item['payload']
        changed=deepcopy(payload)
        changed['clip']['frame_end']-=1
        with pytest.raises(ValueError):
            validate_payload(changed,result['config'])
        changed=deepcopy(payload)
        changed['fingerprints']['video_path']='0'*64
        with pytest.raises(ValueError):
            validate_payload(changed,result['config'])
        # 独立单机路径复算，不复用共享任务账本；检查全部手部和标签数组。
        baseline=deepcopy(config)
        baseline['task_store_root']=str(tmp_path/'baseline-store')
        expected=run_streaming([source],baseline,tmp_path/'baseline',lambda _:None)
        assert set(result['sessions'])==set(expected['sessions'])
        for clip_id,row in result['sessions'].items():
            for name in ('hands','labels'):
                with np.load(artifact(row,name)) as a,np.load(artifact(expected['sessions'][clip_id],name)) as b:
                    assert set(a.files)==set(b.files)
                    for key in a.files:
                        assert a[key].dtype==b[key].dtype and a[key].shape==b[key].shape
                        assert a[key].tobytes()==b[key].tobytes(),(clip_id,name,key)


def test_cross_node_buffer_rejection_does_not_create_unleased_children(tmp_path, monkeypatch):
    from ego_pipeline.backends.common import SampleRejected
    from ego_pipeline.operators import OperatorRunner
    execute=OperatorRunner._execute
    def reject(self,task,output):
        if task.stage=='camera':
            raise SampleRejected('droid_buffer_capacity','bounded fixture')
        return execute(self,task,output)
    monkeypatch.setattr(OperatorRunner,'_execute',reject)
    video=replace(read_sessions(generate_demo(tmp_path/'input',seconds=1))[0],session_id='source')
    config=load_config()
    config.update(scheduler='streaming',task_key_version=2,max_retries=0,task_store_root=str(tmp_path/'store'))
    config['long_video'].update(enabled=True,target_s=.5,hand_chunk_s=.25)
    config['cluster']['node_id']='node'
    config['streaming']['deadline_after_s']=10
    with ClusterController(tmp_path/'db',tmp_path/'mirror',[tmp_path/'store']) as controller:
        controller.configure_sources({'source':'node'})
        source=ClusterSessionSource(controller,NodeSpec('node'),heartbeat_seconds=.1)
        result=run_streaming([video],config,tmp_path/'run',lambda _:None,session_source=source)
        assert result['failed']==2 and result['succeeded']==0
        assert controller.status()['counts']['failed']==2
        assert controller.status()['total']==2
        assert all(row['error_type']=='UnsupportedDynamicClipSplit' for row in result['sessions'].values())
