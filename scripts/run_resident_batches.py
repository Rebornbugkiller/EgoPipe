#!/usr/bin/env python3
"""有界连续处理多个独立批次：只复用执行器和模型，不复用任务结果。"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time
from pathlib import Path

from ego_pipeline.async_executor import StreamingExecutor
from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.model_versions import freeze_model_versions
from ego_pipeline.store import write_json
from ego_pipeline.streaming import run_lock, run_streaming


def session_outcomes(result):
    """仅用于批间核对；会话身份保留在服务器账本，不写公开聚合。"""
    return {sid: (row['status'], row.get('stage') if row['status'] == 'failed' else None)
            for sid, row in result['sessions'].items()}


def run_batches(sessions, config, root, *, batches, deadline, admission_deadline,
                expected_successes=None, expected_failures=0, progress=print,
                executor_factory=StreamingExecutor, run_batch=run_streaming, clock=time.time):
    """外层监督器负责硬截止；本入口不启动服务、不延长期限，也不恢复旧结果目录。"""
    if type(batches) is not int or not 1 <= batches <= 4:
        raise ValueError('批次数必须为1到4的整数')
    if (not all(math.isfinite(value) for value in (deadline, admission_deadline))
            or admission_deadline > deadline):
        raise ValueError('必须提供有效的绝对截止和接活时间')
    if config.get('scheduler') != 'streaming' or config.get('task_store_root'):
        raise ValueError('必须为流式调度且不能引用共享结果账本')
    if len({s.session_id for s in sessions}) != len(sessions) or not sessions:
        raise ValueError('必须提供不重复的会话清单')
    if expected_successes is None:
        expected_successes = len(sessions) - expected_failures
    if (type(expected_successes) is not int or type(expected_failures) is not int
            or expected_successes < 1 or expected_failures < 0
            or expected_successes + expected_failures != len(sessions)):
        raise ValueError('预期成功和失败数必须覆盖输入，且至少有一个成功')
    root = Path(root).resolve()
    with run_lock(root):
        if any(p.name != 'driver.lock' for p in root.iterdir()):
            raise FileExistsError('连续批次目录已有内容，禁止覆盖或重复启动')
        started = clock()
        rows = [{'number': i, 'status': 'not_started', 'output': str(root / f'batch-{i:03d}' / 'output')}
                for i in range(batches)]
        state = {'started_at': started, 'status': 'running', 'batches': rows, 'deadline': deadline,
                 'admission_deadline': admission_deadline, 'expected_successes': expected_successes,
                 'expected_failures': expected_failures, 'result_cache_allowed': False}
        def persist():
            write_json(root / 'state.json', state)
        persist()
        executor, previous = None, None
        try:
            cfg = copy.deepcopy(config)
            freeze_started = clock()
            cfg['stages'] = freeze_model_versions(cfg['stages'])
            cfg['streaming'].update(deadline_epoch=deadline, admission_deadline_epoch=admission_deadline,
                                    deadline_after_s=None, stop_admission_after_s=None)
            state['freeze_seconds'] = clock() - freeze_started
            write_json(root / 'frozen-config.json', cfg)
            for row in rows:
                if clock() >= min(admission_deadline, deadline):
                    state['status'] = 'deadline'
                    break
                row.update(status='starting', started_at=clock())
                persist()
                output = Path(row['output'])
                if output.exists():
                    raise FileExistsError('子批次结果目录已存在，拒绝缓存或覆盖')
                if executor is None:
                    executor = executor_factory(str(output), cfg)
                else:
                    executor.rebind(str(output))
                row['executor_ready_at'] = clock()
                result = run_batch(sessions, cfg, output, progress, executor=executor, close_executor=False)
                row.update(finished_at=clock(), pipeline_started_at=result['started_at'],
                           pipeline_finished_at=result['finished_at'],
                           **{k: result[k] for k in ('succeeded', 'failed', 'incomplete', 'not_started',
                                                   'cached_tasks', 'termination_reason')})
                valid = (result['termination_reason'] == 'completed' and not result['cached_tasks']
                         and not result['incomplete'] and not result['not_started']
                         and result['succeeded'] == expected_successes and result['failed'] == expected_failures)
                current = session_outcomes(result)
                row['same_session_outcomes'] = previous is None or current == previous
                valid = valid and row['same_session_outcomes']
                row['status'] = 'completed' if valid else 'gate_failed'
                persist()
                if not valid:
                    state['status'] = 'gate_failed'
                    break
                previous = current
            else:
                state['status'] = 'completed'
        except BaseException as exc:
            state.update(status='error', error_type=type(exc).__name__)
            for row in rows:
                if row['status'] == 'starting':
                    row.update(status='interrupted', finished_at=clock())
            raise
        finally:
            state['processing_finished_at'] = clock()
            persist()
            try:
                if executor is not None:
                    executor.close()
                state['executor_closed'] = True
            except BaseException as exc:
                state.update(status='cleanup_error', cleanup_error_type=type(exc).__name__)
                raise
            finally:
                state['finished_at'] = clock()
                persist()
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'manifest', 'output-root'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--batches', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--expected-successes', type=int)
    parser.add_argument('--expected-failures', type=int, default=0)
    args = parser.parse_args()
    # 强制由原所有权监督器提供期限，不能直接无界启动真实模型。
    result = run_batches(read_sessions(args.manifest), load_config(args.config), args.output_root,
        batches=args.batches, deadline=float(os.environ['EGO_RUN_DEADLINE']) - 30,
        admission_deadline=float(os.environ['EGO_ADMISSION_DEADLINE']),
        expected_successes=args.expected_successes, expected_failures=args.expected_failures)
    print({'status': result['status'], 'completed_batches': sum(
        row['status'] == 'completed' for row in result['batches'])}, flush=True)
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
