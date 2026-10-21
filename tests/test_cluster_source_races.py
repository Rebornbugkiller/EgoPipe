import threading

import pytest

from ego_pipeline.cluster import FencedLease, Lease, NodeSpec
from ego_pipeline.cluster_source import ClusterSessionSource


class Client:
    def __init__(self, fail_commit=False):
        self.in_commit = threading.Event()
        self.renewed = threading.Event()
        self.fail_commit = fail_commit

    def register(self, node):
        pass

    def renew(self, lease):
        if self.in_commit.is_set():
            self.renewed.set()
            raise FencedLease("already committed or lost lease")
        return lease

    def commit(self, *args):
        self.in_commit.set()
        assert self.renewed.wait(2)
        if self.fail_commit:
            raise FencedLease("real ownership loss")


@pytest.mark.parametrize("fail_commit", [False, True])
def test_terminal_renew_race_does_not_hide_real_commit_fencing(fail_commit):
    client = Client(fail_commit)
    source = ClusterSessionSource(client, NodeSpec("one"), heartbeat_seconds=.005)
    source.leases["session"] = Lease("session", "one", 1, {}, 100, "running")
    try:
        if fail_commit:
            with pytest.raises(FencedLease, match="real ownership"):
                source.complete("session", {"status": "succeeded", "task_key": "key"}, "out")
            assert "session" in source.leases
        else:
            source.complete("session", {"status": "succeeded", "task_key": "key"}, "out")
            source.check()
            assert source.completed == 1 and not source.leases
    finally:
        source.close()


def test_empty_claims_are_throttled_without_delaying_renewals(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    import ego_pipeline.cluster_source as module

    now = [0.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    class EmptyClient(Client):
        def __init__(self):
            super().__init__()
            self.claims = 0
            self.available = []

        def claim(self, node):
            self.claims += 1
            return self.available.pop(0) if self.available else None

        def start(self, lease, owner=None):
            return replace(lease, status="running")

        def renew(self, lease):
            self.renewed.set()
            return lease

    client = EmptyClient()
    source = ClusterSessionSource(client, NodeSpec("one", prefetch_limit=1), heartbeat_seconds=.005)
    source.leases["existing"] = Lease("existing", "one", 1, {}, 100, "running")
    try:
        for _ in range(100):
            assert source.take_payloads(1) == []
        assert client.claims == 1
        assert client.renewed.wait(1), "empty-queue cooldown must not block lease renewal"
        client.available.append(Lease("new", "one", 1, {"session_id": "new"}, 100, "leased"))
        now[0] = .249
        assert source.take_payloads(1) == [] and client.claims == 1
        now[0] = .25
        assert source.take_payloads(1) == [("new", {"session_id": "new"})]
        assert client.claims == 3  # 新任务立即开始，下一次空预取重新进入间隔。
    finally:
        source.close()
