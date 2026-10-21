"""CPU 准备与几何任务的在途配额；旧配置保留共用上限。"""
from __future__ import annotations


def split_in_flight(options):
    return any(options.get(f'in_flight_{kind}') is not None for kind in ('cpu', 'geometry'))


def in_flight_room(options, tasks, kind, fingerprints=0):
    """指纹任务占 CPU 配额；未显式拆分时占旧的共用配额。"""
    tasks = list(tasks)
    if not split_in_flight(options):
        return max(0, options['in_flight'] - len(tasks) - fingerprints)
    limit = options.get(f'in_flight_{kind}')
    if limit is None:
        limit = options['in_flight']
    active = sum(('geometry' if t.resources.gpus else 'cpu') == kind for t in tasks)
    if kind == 'cpu':
        active += fingerprints
    return max(0, limit - active)
