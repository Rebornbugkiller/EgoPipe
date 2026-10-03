import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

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


def test_different_fingerprints_copy_in_parallel(tmp_path, monkeypatch):
    sources = [tmp_path / f"source-{i}.mp4" for i in range(2)]
    for i, source in enumerate(sources):
        source.write_bytes(bytes([i]) * 1024)
    fingerprints = [file_digest(source) for source in sources]
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    original, entered = cache.shutil.copyfile, threading.Barrier(2)

    def copy_together(source, target):
        entered.wait(timeout=5)
        return original(source, target)

    monkeypatch.setattr(cache.shutil, "copyfile", copy_together)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(owned.acquire, str(source), sha)
                   for source, sha in zip(sources, fingerprints, strict=True)]
        paths = [Path(future.result(timeout=10)) for future in futures]
    assert [file_digest(path) for path in paths] == fingerprints
    assert owned.refs == dict.fromkeys(fingerprints, 1)
    assert not owned._reservations and not owned._key_locks
    for sha in fingerprints:
        owned.release(sha)
    assert not any(path.exists() for path in paths)


def test_same_fingerprint_concurrent_acquires_copy_once(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"same video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    original, calls, start = cache.shutil.copyfile, [], threading.Barrier(8)

    def counted_copy(source, target):
        calls.append(target)
        return original(source, target)

    def acquire():
        start.wait(timeout=5)
        return owned.acquire(str(source), sha)

    monkeypatch.setattr(cache.shutil, "copyfile", counted_copy)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = [future.result(timeout=10) for future in [pool.submit(acquire) for _ in range(8)]]
    assert len(set(paths)) == len(calls) == 1
    assert owned.refs == {sha: 8}
    assert not owned._reservations and not owned._key_locks
    for _ in range(7):
        owned.release(sha)
        assert Path(paths[0]).exists()
    owned.release(sha)
    assert not Path(paths[0]).exists()


@pytest.mark.parametrize("capacity", ["cache", "disk"])
def test_inflight_copy_reserves_capacity(tmp_path, monkeypatch, capacity):
    sources = [tmp_path / f"source-{i}.mp4" for i in range(2)]
    for i, source in enumerate(sources):
        source.write_bytes(bytes([i]) * 5)
    fingerprints = [file_digest(source) for source in sources]
    owned = cache.RunVideoCache(str(tmp_path / "cache"), max_bytes=9 if capacity == "cache" else 100,
                               reserve_bytes=1)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=9 if capacity == "disk" else 100))
    original, entered, unblock = cache.shutil.copyfile, threading.Event(), threading.Event()

    def blocked_copy(source, target):
        entered.set()
        assert unblock.wait(timeout=5)
        return original(source, target)

    monkeypatch.setattr(cache.shutil, "copyfile", blocked_copy)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(owned.acquire, str(sources[0]), fingerprints[0])
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(OSError, match="容量|安全余量"):
                owned.acquire(str(sources[1]), fingerprints[1])
        finally:
            unblock.set()
        first.result(timeout=5)
    assert owned.refs == {fingerprints[0]: 1}
    assert not owned._reservations and not owned._key_locks
    owned.release(fingerprints[0])
    second = Path(owned.acquire(str(sources[1]), fingerprints[1]))
    assert second.exists()
    owned.release(fingerprints[1])


def test_failed_copy_releases_reservation_and_wakes_same_fingerprint(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"retry video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), max_bytes=source.stat().st_size, reserve_bytes=0)
    original, entered, unblock, calls = cache.shutil.copyfile, threading.Event(), threading.Event(), []

    def fail_first_copy(source, target):
        calls.append(target)
        if len(calls) == 1:
            Path(target).write_bytes(b"partial")
            entered.set()
            assert unblock.wait(timeout=5)
            raise OSError("copy interrupted")
        return original(source, target)

    monkeypatch.setattr(cache.shutil, "copyfile", fail_first_copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(owned.acquire, str(source), sha)
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(owned.acquire, str(source), sha)
        finally:
            unblock.set()
        with pytest.raises(OSError, match="copy interrupted"):
            first.result(timeout=5)
        path = Path(second.result(timeout=5))
    assert len(calls) == 2 and file_digest(path) == sha
    assert owned.refs == {sha: 1}
    assert not owned._reservations and not owned._key_locks
    assert not list(owned.root.glob("*.tmp"))
    owned.release(sha)


def test_failed_marker_write_rolls_back_new_cache_file(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    sha = file_digest(source)
    owned = cache.RunVideoCache(str(tmp_path / "cache"), max_bytes=5, reserve_bytes=0)
    original = cache.os.replace

    def fail_marker(source, target):
        if str(target).endswith(".verified.json"):
            raise OSError("marker rename failed")
        return original(source, target)

    monkeypatch.setattr(cache.os, "replace", fail_marker)
    with pytest.raises(OSError, match="marker rename failed"):
        owned.acquire(str(source), sha)
    assert not list(owned.root.glob("*.mp4")) and not list(owned.root.glob("*.tmp"))
    assert not owned.refs and not owned.paths and not owned.owned
    assert not owned._reservations and not owned._key_locks
    monkeypatch.setattr(cache.os, "replace", original)
    owned.acquire(str(source), sha)
    owned.release(sha)


def test_release_is_not_blocked_by_another_fingerprints_copy(tmp_path, monkeypatch):
    sources = [tmp_path / f"source-{i}.mp4" for i in range(2)]
    for i, source in enumerate(sources):
        source.write_bytes(bytes([i]) * 5)
    first_sha, second_sha = [file_digest(source) for source in sources]
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    first_path = Path(owned.acquire(str(sources[0]), first_sha))
    original, entered, unblock = cache.shutil.copyfile, threading.Event(), threading.Event()

    def blocked_copy(source, target):
        entered.set()
        assert unblock.wait(timeout=5)
        return original(source, target)

    monkeypatch.setattr(cache.shutil, "copyfile", blocked_copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        copying = pool.submit(owned.acquire, str(sources[1]), second_sha)
        try:
            assert entered.wait(timeout=5)
            pool.submit(owned.release, first_sha).result(timeout=3)
            assert not first_path.exists()
        finally:
            unblock.set()
        copying.result(timeout=5)
    owned.release(second_sha)
    assert not owned.refs and not owned.paths and not owned.owned
    assert not owned._reservations and not owned._key_locks


def test_driver_and_workers_share_one_path_across_source_suffixes(tmp_path):
    from ego_pipeline.operators import OperatorRunner

    sources = [tmp_path / "video.mp4", tmp_path / "same-video.mov"]
    for source in sources:
        source.write_bytes(b"same content")
    sha = file_digest(sources[0])
    owned = cache.RunVideoCache(str(tmp_path / "cache"), reserve_bytes=0)
    runner = OperatorRunner(str(tmp_path / "tasks"), {"cache_dir": str(owned.root)})
    try:
        selected = owned.acquire(str(sources[0]), sha)
        assert owned.acquire(str(sources[1]), sha) == selected
        assert runner._local_video(str(sources[1]), sha) == selected
        assert runner._local_video(str(sources[0]), sha) == selected
        owned.release(sha)
        assert Path(selected).exists()
        owned.release(sha)
        assert not Path(selected).exists()
        assert not list(owned.root.glob("*.mp4")) and not list(owned.root.glob("*.mov"))
        # 新源再次获取时仍用固定路径，Worker 中的旧路径记录也能正确恢复。
        assert owned.acquire(str(sources[1]), sha) == selected
        assert runner._local_video(str(sources[1]), sha) == selected
        owned.release(sha)
        assert not Path(selected).exists()
    finally:
        runner.close()


def test_cross_suffix_workers_copy_once_without_directory_scans(tmp_path, monkeypatch):
    sources = [tmp_path / "a.mp4", tmp_path / "b.mov"]
    for source in sources:
        source.write_bytes(b"same content")
    sha = file_digest(sources[0])
    root = tmp_path / "cache"
    original, start, copies = cache.shutil.copyfile, threading.Barrier(2), []

    def counted_copy(source, target):
        copies.append(target)
        return original(source, target)

    def no_scan(*args, **kwargs):
        raise AssertionError("cache target resolution must not scan directories")

    def stage(source):
        start.wait(timeout=5)
        return cache.stage_local(str(source), sha, str(root))

    monkeypatch.setattr(cache.shutil, "copyfile", counted_copy)
    with monkeypatch.context() as guarded:
        guarded.setattr(Path, "glob", no_scan)
        guarded.setattr(Path, "iterdir", no_scan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = [f.result(timeout=10) for f in [pool.submit(stage, source) for source in sources]]
    assert paths[0] == paths[1] and len(copies) == 1
    assert file_digest(paths[0]) == sha
    assert len(list(root.glob("*.mp4"))) + len(list(root.glob("*.mov"))) == 1


def test_legacy_cache_is_adopted_in_place_and_never_removed_as_owned(tmp_path, monkeypatch):
    source = tmp_path / "source.mov"
    source.write_bytes(b"existing video")
    sha = file_digest(source)
    root = tmp_path / "cache"
    root.mkdir()
    legacy = root / (sha + ".mov")
    legacy.write_bytes(source.read_bytes())
    alias = tmp_path / "alias.mp4"
    alias.write_bytes(source.read_bytes())
    owned = cache.RunVideoCache(str(root), reserve_bytes=0)

    def no_copy(*args):
        raise AssertionError("legacy content must be reused in place")

    monkeypatch.setattr(cache.shutil, "copyfile", no_copy)
    assert owned.acquire(str(source), sha) == str(legacy)
    assert cache.stage_local(str(alias), sha, str(root)) == str(legacy)
    owned.release(sha)
    assert legacy.read_bytes() == source.read_bytes()
    assert not (root / (sha + ".mp4")).exists()


def test_invalid_path_registry_fails_without_copying_or_escaping(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    sha = file_digest(source)
    root = tmp_path / "cache"
    root.mkdir()
    (root / (sha + ".cache-path.json")).write_text(json.dumps({
        "schema_version": 1, "sha256": sha, "filename": "../source.mp4"}))
    with pytest.raises(ValueError, match="路径登记"):
        cache.stage_local(str(source), sha, str(root))
    assert not list(root.glob("*.mp4"))
    assert source.read_bytes() == b"video"
