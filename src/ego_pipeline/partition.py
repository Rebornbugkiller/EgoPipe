"""整条会话分配给节点：不跨机器拼 SLAM，也不重复输入。"""
from __future__ import annotations

from typing import Any


def assign_sessions(rows: list[dict[str, Any]], nodes: list[str]) -> dict[str, Any]:
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("节点列表必须非空且唯一")
    seen_ids, seen_sources = set(), set()
    weighted = []
    for row in rows:
        sid, fingerprint = row["session_id"], row["fingerprint"]
        if sid in seen_ids or fingerprint in seen_sources:
            raise ValueError("同一会话或内容源出现两次，不能重复分配")
        seen_ids.add(sid)
        seen_sources.add(fingerprint)
        duration, fps = float(row["duration_s"]), float(row["fps"])
        pixels = int(row["width"]) * int(row["height"])
        if min(duration, fps, pixels) <= 0:
            raise ValueError("分配需要有效时长、帧率与分辨率")
        # 只是分配启发式，不是生产吞吐预测；同时保留每个字段方便复核。
        estimate = duration * fps * (pixels / (1920 * 1080)) ** 0.7
        weighted.append((estimate, sid, row))
    loads = {node: 0.0 for node in nodes}
    assigned = {node: [] for node in nodes}
    for estimate, _, row in sorted(weighted, key=lambda item: (-item[0], item[1])):
        node = min(nodes, key=lambda item: (loads[item], item))
        assigned[node].append({**row, "estimated_work": estimate})
        loads[node] += estimate
    return {"strategy": "whole_session_lpt_v1", "assignments": assigned, "estimated_load": loads,
            "session_count": len(rows), "unique_source_count": len(seen_sources)}
