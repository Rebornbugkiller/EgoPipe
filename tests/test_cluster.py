from __future__ import annotations

import json
from pathlib import Path

import pytest

from ego_pipeline import cluster
from ego_pipeline.cluster import CapacityError, ClusterController, ClusterError, FencedLease, NodeSpec
from ego_pipeline.contracts import Task
from ego_pipeline.store import TaskStore


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def controller(tmp_path, clock):
    with ClusterController(tmp_path / "local/cluster.db", tmp_path / "shared/mirror", [tmp_path / "out"], clock=clock) as c:
        c.register(NodeSpec("fast"))
        c.register(NodeSpec("slow"))
        yield c


def enqueue(c, count=1):
    for number in range(count):
        c.enqueue(f"session-{number}", {"session_id": f"session-{number}"}, cost=number + 1)


def success(root: Path, sid: str = "session-0"):
    store = TaskStore(root)
    upstream = {}
    for name in ("index", "calibration", "camera", "hands_0", "hand_temporal", "export"):
        stage = "hands" if name.startswith("hands_") else name
        task = Task(sid, stage, {}, {"hand_temporal": {"enabled": True}} if stage == "export" else {}, dict(upstream))
        attempt, output = store.begin(task)
        path = output / "data.json"
        path.write_text(json.dumps({"stage": stage}))
        result = store.commit(task, attempt, {"data": str(path)}, 0.1)
        upstream[name] = task.key
    return task, result


def test_dynamic_fast_node_claims_more_than_static_half(controller):
    c = controller
    enqueue(c, 12)
    slow = c.start(c.claim("slow"))
    completed = []
    for _ in range(10):
        lease = c.start(c.claim("fast"))
        completed.append(lease.session_id)
        c.fail(lease, "deterministic upstream error")
    assert len(set(completed)) == 10
    assert slow.session_id not in completed
    assert c.status()["counts"]["running"] == 1
    assert c.status()["counts"]["queued"] == 1


def test_prefetch_and_active_limits_are_independent(controller):
    c = controller
    enqueue(c, 12)
    for _ in range(7):
        c.start(c.claim("fast"))
    first, second = c.claim("fast"), c.claim("fast")
    assert first and second and c.claim("fast") is None
    assert c.status("fast")["node"]["active"] == 7
    assert c.status("fast")["node"]["prefetched"] == 2
    with pytest.raises(CapacityError):
        c.start(first)
    c.release(first)
    assert c.claim("fast") is not None


def test_unstarted_expiry_returns_to_queue_and_fences_old_epoch(controller, clock):
    enqueue(controller)
    old = controller.claim("fast")
    clock.advance(31)
    newer = controller.claim("slow")
    assert newer.session_id == old.session_id and newer.epoch == old.epoch + 1
    with pytest.raises(FencedLease):
        controller.start(old)
    with pytest.raises(FencedLease):
        controller.renew(old)
    with pytest.raises(FencedLease):
        controller.release(old)


def test_running_expiry_requires_confirmed_stop(controller, clock):
    enqueue(controller)
    owner = {"pid": 12, "start_ticks": 345}
    old = controller.start(controller.claim("fast"), owner)
    clock.advance(31)
    assert controller.claim("slow") is None
    assert controller.status()["counts"]["quarantined"] == 1
    assert controller.status("fast")["node"]["active"] == 1
    with pytest.raises(FencedLease):
        controller.fail(old, "late")
    evidence = {"node_id": "fast", "stopped": True, "checked_at": clock(), "owner": owner,
                "evidence_id": "owned-processes-check-123"}
    with pytest.raises(ClusterError):
        controller.confirm_stopped(old.session_id, old.epoch, {**evidence, "owner": {"pid": 12, "start_ticks": 346}})
    controller.confirm_stopped(old.session_id, old.epoch, evidence)
    new = controller.start(controller.claim("slow"))
    assert new.epoch == old.epoch + 1


def test_heartbeat_keeps_running_and_drain_stops_only_new_claims(controller, clock):
    enqueue(controller, 3)
    lease = controller.start(controller.claim("fast"))
    for _ in range(10):
        clock.advance(5)
        lease = controller.renew(lease)
    assert controller.status()["counts"]["running"] == 1
    controller.drain()
    assert controller.claim("slow") is None
    assert controller.renew(lease).deadline > clock()
    controller.fail(lease, "done")
    assert controller.status()["draining"] is True


def test_success_commit_checks_upstream_and_is_idempotent(controller, tmp_path):
    enqueue(controller)
    lease = controller.start(controller.claim("fast"))
    task, _ = success(tmp_path / "out")
    one = controller.commit(lease, tmp_path / "out", task.key)
    assert one["status"] == "succeeded"
    assert controller.commit(lease, tmp_path / "out", task.key) == one
    assert controller.status()["done"]
    assert controller.claim("slow") is None


def test_corrupted_upstream_rejects_export_even_if_export_hash_matches(controller, tmp_path):
    enqueue(controller)
    lease = controller.start(controller.claim("fast"))
    task, _ = success(tmp_path / "out")
    store = TaskStore(tmp_path / "out")
    upstream = store.lookup(task.upstream["hands_0"])
    Path(upstream["artifacts"]["data"]["path"]).write_text("corrupted")
    with pytest.raises(ClusterError, match="损坏"):
        controller.commit(lease, tmp_path / "out", task.key)
    assert controller.status()["counts"]["running"] == 1


def test_commit_rejects_other_output_root_or_other_session(controller, tmp_path):
    enqueue(controller)
    lease = controller.start(controller.claim("fast"))
    outside, _ = success(tmp_path / "private")
    with pytest.raises(ClusterError, match="允许"):
        controller.commit(lease, tmp_path / "private", outside.key)
    wrong, _ = success(tmp_path / "out", "wrong")
    with pytest.raises(ClusterError, match="身份"):
        controller.commit(lease, tmp_path / "out", wrong.key)


def test_death_after_success_commit_point_recovers_without_recomputation(controller, clock, tmp_path):
    enqueue(controller)
    lease = controller.start(controller.claim("fast"))
    task, _ = success(tmp_path / "out")
    clock.advance(31)
    with pytest.raises(FencedLease):
        controller.commit(lease, tmp_path / "out", task.key)
    assert controller.recover_success(lease.session_id, tmp_path / "out", task.key)["status"] == "succeeded"
    assert controller.claim("slow") is None


def test_database_and_mirror_restart_restore_lease_and_fencing(tmp_path, clock):
    db, mirror = tmp_path / "local/db", tmp_path / "shared/mirror"
    with ClusterController(db, mirror, [tmp_path / "out"], clock=clock) as c:
        c.register(NodeSpec("one"))
        enqueue(c)
        lease = c.start(c.claim("one"))
    with ClusterController(db, mirror, [tmp_path / "out"], clock=clock) as c:
        assert c.renew(lease).epoch == lease.epoch
    clock.advance(31)
    # 数据库丢失时，用镜像恢复到另一台机器的新本地数据库。
    with ClusterController(tmp_path / "restored/db", mirror, [tmp_path / "out"], clock=clock) as c:
        assert c.status()["counts"]["quarantined"] == 1
        assert c.claim("one") is None


def test_duplicate_controller_and_mirror_forks_are_rejected(controller, tmp_path, clock):
    with pytest.raises(ClusterError, match="已有"):
        ClusterController(controller.db_path, controller.mirror_dir, [tmp_path / "out"], clock=clock)
    with pytest.raises(ClusterError, match="已有"):
        ClusterController(tmp_path / "second/db", controller.mirror_dir, [tmp_path / "out"], clock=clock)


def test_mirror_hash_chain_rejects_modified_event(tmp_path, clock):
    db, mirror = tmp_path / "db", tmp_path / "mirror"
    with ClusterController(db, mirror, [tmp_path / "out"], clock=clock) as c:
        enqueue(c)
    path = next(mirror.glob("event-*.json"))
    value = json.loads(path.read_text())
    value["event"]["kind"] = "tampered"
    path.write_text(json.dumps(value))
    with pytest.raises(ClusterError, match="校验"):
        ClusterController(tmp_path / "new-db", mirror, [tmp_path / "out"], clock=clock)


def test_failed_mirror_does_not_issue_new_lease(controller, monkeypatch):
    enqueue(controller)
    real = cluster.write_json
    failures = []

    def fail(path, value):
        failures.append(path)
        raise OSError("EFS temporarily unavailable")

    monkeypatch.setattr(cluster, "write_json", fail)
    with pytest.raises(OSError):
        controller.claim("fast")
    with pytest.raises(OSError):
        controller.claim("slow")
    monkeypatch.setattr(cluster, "write_json", real)
    assert controller.status()["counts"]["leased"] == 1
    assert controller.claim("slow") is None


def test_network_filesystem_database_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(cluster, "filesystem_type", lambda path: "nfs4")
    with pytest.raises(ValueError, match="本地磁盘"):
        ClusterController(tmp_path / "db", tmp_path / "mirror", [tmp_path / "out"])
    assert not (tmp_path / "db").exists()


def test_mountinfo_longest_matching_path_and_escaped_space(tmp_path):
    mount = "1 0 0:1 / / rw - ext4 /dev/root rw\n2 1 0:2 / /mnt/efs\\040share rw - nfs4 server:/ rw\n"
    assert cluster.filesystem_type(Path("/mnt/efs share/database"), mount) == "nfs4"
    assert cluster.filesystem_type(Path("/mnt/data/database"), mount) == "ext4"


def test_status_does_not_leak_payloads(controller):
    controller.enqueue("private", {"video_path": "/very/private/source.mp4"})
    assert "/very/private" not in json.dumps(controller.status())


def test_slow_peer_takes_short_job_when_faster_node_available(controller):
    controller.register(NodeSpec("fast"), observed_rate=10)
    controller.register(NodeSpec("slow"), observed_rate=1)
    controller.enqueue("short", {}, cost=1)
    controller.enqueue("long", {}, cost=100)
    assert controller.claim("slow").session_id == "short"
    assert controller.claim("fast").session_id == "long"


def test_commit_hash_does_not_block_heartbeats_and_refences(controller, clock, tmp_path, monkeypatch):
    import threading

    enqueue(controller)
    lease = controller.start(controller.claim("fast"))
    task, _ = success(tmp_path / "out")
    entered, proceed = threading.Event(), threading.Event()
    original = controller._verified
    outcome = []

    def slow(*args):
        entered.set()
        assert proceed.wait(5)
        return original(*args)

    def commit():
        try:
            outcome.append(controller.commit(lease, tmp_path / "out", task.key))
        except BaseException as exc:
            outcome.append(exc)

    monkeypatch.setattr(controller, "_verified", slow)
    worker = threading.Thread(target=commit)
    worker.start()
    assert entered.wait(5)
    clock.advance(20)
    assert controller.renew(lease).deadline == clock() + 30
    clock.advance(31)
    controller.status()
    proceed.set()
    worker.join(5)
    assert not worker.is_alive()
    assert isinstance(outcome[0], FencedLease)


def prepared_entry(source_id='source-a', suffix='a'):
    sid = 'clip-' + suffix * 32
    return {'session_id': sid, 'cost': 10, 'payload': {
        'schema': 'long-video.prepared-clip.v1', 'source': {'session_id': source_id},
        'clip': {'clip_id': sid, 'source_id': source_id}}}


def test_pending_producer_keeps_empty_batch_open_and_failed_source_finishes(controller):
    controller.configure_sources({'source-a': 'fast', 'source-b': 'slow'})
    assert not controller.status()['done']
    controller.fail_source('source-a', 'fast', 'decode failed')
    assert not controller.status()['done']
    controller.fail_source('source-b', 'slow', 'decode failed')
    assert controller.status()['done']
    assert controller.status()['source_counts']['failed'] == 2


def test_source_publication_atomic_idempotent_and_fenced_by_owner(controller):
    controller.configure_sources({'source-a': 'fast'})
    entries = [prepared_entry()]
    with pytest.raises(ClusterError, match='节点'):
        controller.publish_source_clips('source-a', 'slow', entries)
    assert controller.status()['total'] == 0
    controller.publish_source_clips('source-a', 'fast', entries)
    lease = controller.start(controller.claim('slow'))
    repeated = controller.publish_source_clips('source-a', 'fast', entries)
    assert repeated['clips'][lease.session_id]['epoch'] == lease.epoch
    assert repeated['clips'][lease.session_id]['status'] == 'running'
    with pytest.raises(ClusterError):
        controller.publish_source_clips('source-a', 'fast', [prepared_entry(suffix='b')])
    controller.fail(lease, 'stopped')
    assert controller.status()['done']


def test_source_batch_rejects_changes_and_duplicate_clips(controller):
    controller.configure_sources({'source-a': 'fast'})
    with pytest.raises(ClusterError):
        controller.configure_sources({'source-b': 'slow'})
    with pytest.raises(ValueError):
        controller.publish_source_clips('source-a', 'fast', [prepared_entry(), prepared_entry()])
    assert controller.status()['total'] == 0
    assert not controller.status()['done']


def test_published_batch_survives_restore_and_expired_running_clip_is_quarantined(tmp_path, clock):
    db, mirror = tmp_path/'db', tmp_path/'mirror'
    with ClusterController(db,mirror,[tmp_path/'out'],clock=clock) as c:
        c.register(NodeSpec('fast'))
        c.configure_sources({'source-a':'fast'})
        with pytest.raises(ClusterError):
            c.enqueue('unexpected',{})
        c.publish_source_clips('source-a','fast',[prepared_entry()])
        lease=c.start(c.claim('fast'))
    clock.advance(40)
    with ClusterController(tmp_path/'restore-db',mirror,[tmp_path/'out'],clock=clock) as c:
        assert c.status()['counts']['quarantined']==1
        assert not c.status()['done']
        assert c.source_status('source-a')['clips'][lease.session_id]['epoch']==lease.epoch
        assert c.claim('fast') is None


def test_long_video_node_uses_explicit_128_cpu_8_clip_budget_without_changing_legacy_limits():
    with pytest.raises(ValueError):
        NodeSpec('legacy',cpu_budget=128,active_limit=8)
    spec=NodeSpec('video',workload='long_video',cpu_budget=128,active_limit=8)
    assert NodeSpec.from_dict(spec.to_dict())==spec
    with pytest.raises(ValueError):
        NodeSpec('video',workload='long_video',cpu_budget=129,active_limit=8)
    with pytest.raises(ValueError):
        NodeSpec('video',workload='long_video',cpu_budget=128,active_limit=9)
