from pathlib import Path

import pytest

from ego_pipeline import cache
from ego_pipeline.contracts import file_digest


def coarse_timestamps(monkeypatch):
    """模拟同一 Linux 时钟 tick 的同尺寸写入，不用 sleep 等真实文件系统更新。"""
    stamp = 1_700_000_000_000_000_000
    clock, modified = [stamp + 100], [stamp]
    signature = cache._signature
    monkeypatch.setattr(cache, "_signature", lambda p: [*signature(p)[:3], modified[0], modified[0]])
    monkeypatch.setattr(cache.time, "time_ns", lambda: clock[0])
    return clock, modified


def test_verified_hit_skips_hash_but_changed_file_is_repaired(tmp_path, monkeypatch):
    clock, modified = coarse_timestamps(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original")
    sha = file_digest(source)
    root = tmp_path / "cache"
    path = Path(cache.stage_local(str(source), sha, str(root)))
    original = cache.file_digest
    calls = []
    monkeypatch.setattr(cache, "file_digest", lambda p: (calls.append(p), original(p))[1])
    # 初次复制时文件还很新；稳定期后再校验一次，才允许长期快速命中。
    clock[0] += 2 * cache.SIGNATURE_STABLE_NS
    assert cache.stage_local(str(source), sha, str(root)) == str(path)
    assert calls == [path]
    calls.clear()
    assert cache.stage_local(str(source), sha, str(root)) == str(path)
    assert not calls
    modified[0] = clock[0]
    path.write_bytes(b"corrupt!")
    cache.stage_local(str(source), sha, str(root))
    assert path.read_bytes() == source.read_bytes()
    assert len(calls) == 2


@pytest.mark.parametrize("read_after_stable_period", [False, True])
def test_same_tick_same_size_corruption_cannot_reuse_recent_hash_evidence(
        tmp_path, monkeypatch, read_after_stable_period):
    clock, _ = coarse_timestamps(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original")
    sha = file_digest(source)
    root = tmp_path / "cache"
    path = Path(cache.stage_local(str(source), sha, str(root)))
    before = cache._signature(path)
    path.write_bytes(b"corrupt!")
    assert cache._signature(path) == before
    if read_after_stable_period:
        # 延迟访问不能把稳定期之前生成的证据升级为可信证据。
        clock[0] += 2 * cache.SIGNATURE_STABLE_NS
    calls, original = [], cache.file_digest
    monkeypatch.setattr(cache, "file_digest", lambda p: (calls.append(p), original(p))[1])
    assert cache.stage_local(str(source), sha, str(root)) == str(path)
    assert path.read_bytes() == b"original"
    assert len(calls) == 2  # 旧缓存内容校验失败，然后复制并校验原文件。


def test_recent_unchanged_file_hashes_until_stable_verification(tmp_path, monkeypatch):
    clock, modified = coarse_timestamps(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    sha = file_digest(source)
    root = tmp_path / "cache"
    path = Path(cache.stage_local(str(source), sha, str(root)))
    calls, original = [], cache.file_digest
    monkeypatch.setattr(cache, "file_digest", lambda p: (calls.append(p), original(p))[1])
    cache.stage_local(str(source), sha, str(root))
    cache.stage_local(str(source), sha, str(root))
    assert calls == [path, path]
    clock[0] = modified[0] + cache.SIGNATURE_STABLE_NS
    cache.stage_local(str(source), sha, str(root))
    assert calls == [path] * 3
    for _ in range(3):
        cache.stage_local(str(source), sha, str(root))
    assert calls == [path] * 3


def test_target_change_during_hash_does_not_get_new_verified_signature(tmp_path, monkeypatch):
    clock, modified = coarse_timestamps(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original")
    sha = file_digest(source)
    root = tmp_path / "cache"
    path = Path(cache.stage_local(str(source), sha, str(root)))
    clock[0] += 2 * cache.SIGNATURE_STABLE_NS
    original = cache.file_digest

    def change_after_read(target):
        value = original(target)
        if target == path:
            target.write_bytes(b"corrupt!")
            modified[0] = clock[0]
        return value

    monkeypatch.setattr(cache, "file_digest", change_after_read)
    cache.stage_local(str(source), sha, str(root))
    assert path.read_bytes() == b"original"


def test_reference_count_only_removes_owned_unreferenced_files(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    first = Path(owned.acquire(str(source), sha))
    owned.acquire(str(source), sha)
    owned.release(sha)
    assert first.exists()
    owned.release(sha)
    assert not first.exists()
    with pytest.raises(ValueError):
        owned.release(sha)
    existing = Path(cache.stage_local(str(source), sha, str(tmp_path / "cache")))
    owned.acquire(str(source), sha)
    owned.release(sha)
    assert existing.exists()


def test_capacity_does_not_copy_partial_file(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"1234")
    owned = cache.RunVideoCache(str(tmp_path / "cache"), max_bytes=3, reserve_bytes=0)
    with pytest.raises(OSError, match="容量"):
        owned.acquire(str(source), file_digest(source))
    assert not list(owned.root.glob("*.mp4"))


@pytest.mark.parametrize("existing_reference", [False, True])
def test_failed_reference_commit_rolls_back_before_retry(tmp_path, monkeypatch, existing_reference):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    if existing_reference:
        owned.acquire(str(source), sha)
    persist = owned._persist

    def fail_once():
        monkeypatch.setattr(owned, "_persist", persist)
        raise OSError("reference disk write failed")

    monkeypatch.setattr(owned, "_persist", fail_once)
    with pytest.raises(OSError, match="reference disk write"):
        owned.acquire(str(source), sha)
    assert owned.refs.get(sha, 0) == int(existing_reference)
    if not existing_reference:
        assert not list(owned.root.glob("*.mp4"))
        assert not owned.paths and not owned.owned
    path = Path(owned.acquire(str(source), sha))
    owned.release(sha)
    if existing_reference:
        assert path.exists()
        owned.release(sha)
    assert not path.exists()
    assert not owned.refs and not owned.paths and not owned.owned


def test_failed_reference_commit_keeps_borrowed_file(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"borrowed video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    path = Path(cache.stage_local(str(source), sha, str(owned.root)))

    def fail():
        raise OSError("reference disk write failed")

    monkeypatch.setattr(owned, "_persist", fail)
    with pytest.raises(OSError):
        owned.acquire(str(source), sha)
    assert path.read_bytes() == source.read_bytes()
    assert not owned.refs and not owned.paths and not owned.owned
