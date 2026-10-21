"""本地流式调度器的动态会话来源；续租不被模型或提交哈希阻塞。"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

from .cluster import FencedLease, NodeSpec
from .contracts import Session


class ClusterSessionSource:
    def __init__(self, client, node: NodeSpec, *, heartbeat_seconds: float = 5,
                 deadline_epoch: float | None = None):
        self.client, self.node = client, node
        client.register(node)
        self.leases = {}
        self.prefetched = deque()
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.error = None
        self.claimed = 0
        self.completed = 0
        self.heartbeat_seconds = heartbeat_seconds
        self.deadline_epoch = deadline_epoch
        self.close_errors = []
        self.completing = set()
        self.last_status_at = 0.0
        self.last_status = None
        self.next_claim_at = 0.0
        self.owner = {"pid": os.getpid(), "start_ticks": None}
        proc = Path(f"/proc/{os.getpid()}/stat")
        if proc.exists():
            self.owner["start_ticks"] = int(proc.read_text().rsplit(")", 1)[1].split()[19])
        self.thread = threading.Thread(target=self._heartbeat, name="cluster-lease-renew", daemon=True)
        self.thread.start()

    def _heartbeat(self):
        while not self.stopped.wait(self.heartbeat_seconds):
            with self.lock:
                current = list(self.leases.values())
            for lease in current:
                try:
                    updated = self.client.renew(lease)
                    with self.lock:
                        if lease.session_id in self.leases:
                            self.leases[lease.session_id] = updated
                except Exception as exc:
                    with self.lock:
                        if lease.session_id in self.leases:
                            # commit已落库但HTTP响应尚未返回时，续租会看见终态。
                            # 真正丢失所有权仍由同一commit的fencing检查报错。
                            if isinstance(exc, FencedLease) and lease.session_id in self.completing:
                                continue
                            self.error = exc
                            return

    def check(self):
        if self.error is not None:
            raise RuntimeError("会话租约续租失败；停止本地工作，等待所有权审计") from self.error

    def _prefetch(self):
        self.check()
        if time.monotonic() < self.next_claim_at:
            return
        while len(self.prefetched) < self.node.prefetch_limit:
            lease = self.client.claim(self.node.node_id)
            if lease is None:
                # 空队列不随本地调度循环反复请求；续租线程不受该间隔影响。
                self.next_claim_at = time.monotonic() + .25
                break
            with self.lock:
                self.leases[lease.session_id] = lease
                self.prefetched.append(lease.session_id)
                self.claimed += 1

    def take_payloads(self, capacity: int):
        self.check()
        result = []
        while len(result) < capacity:
            self._prefetch()
            if not self.prefetched:
                break
            with self.lock:
                sid = self.prefetched.popleft()
                lease = self.client.start(self.leases[sid], owner=self.owner if self.owner["start_ticks"] is not None else None)
                self.leases[sid] = lease
            result.append((sid, lease.payload))
        self._prefetch()
        return result

    def take(self, capacity: int):
        result = []
        for sid, payload in self.take_payloads(capacity):
            session = Session(**payload.get("session", payload))
            if session.session_id != sid:
                raise ValueError("全局会话身份与输入身份不一致")
            result.append(session)
        return result

    def done(self):
        self.check()
        now = time.monotonic()
        if self.last_status is None or now - self.last_status_at >= .25:
            self.last_status = self.client.status(self.node.node_id)
            self.last_status_at = now
        value = self.last_status
        return value["done"] or (value["draining"] and not self.leases)

    def complete(self, sid, result, output_root):
        self.check()
        with self.lock:
            lease = self.leases[sid]
            self.completing.add(sid)
        try:
            if result["status"] == "succeeded":
                if self.deadline_epoch is None:
                    self.client.commit(lease, output_root, result["task_key"])
                else:
                    self.client.commit(lease, output_root, result["task_key"], deadline_epoch=self.deadline_epoch)
            else:
                self.client.fail(lease, result.get("error_type", "pipeline_failed"))
            with self.lock:
                self.leases.pop(sid, None)
                self.completed += result["status"] == "succeeded"
                self.last_status = None
        finally:
            with self.lock:
                self.completing.discard(sid)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=12)
        for sid in list(self.prefetched):
            with self.lock:
                lease = self.leases.pop(sid, None)
            if lease is not None:
                try:
                    self.client.release(lease)
                except Exception as exc:
                    # 过期 leased 已被控制器回队列；其它错误留证据，也要继续释放其它预取。
                    self.close_errors.append({"session_id": sid, "error_type": type(exc).__name__})
        self.prefetched.clear()
        # 执行中租约不release。必须先确认自有进程全部退出才允许控制端重新分派。
