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
