"""节点本地按内容缓存 MP4；不展开为长期 JPEG。"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .contracts import file_digest

SIGNATURE_STABLE_NS = 1_000_000_000


def _signature(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _verified(target: Path, marker: Path, fingerprint: str) -> bool:
    """只有稳定期后做过完整校验，才能复用 stat；近期同 tick 改写仍须校验内容。"""
    if not target.is_file():
        return False
    signature = _signature(target)
    try:
        evidence = json.loads(marker.read_text())
        verified_at = evidence.get("verified_at_ns")
        if (evidence.get("sha256") == fingerprint and evidence.get("stat") == signature
                and isinstance(verified_at, int) and not isinstance(verified_at, bool)
                and max(signature[-2:]) + SIGNATURE_STABLE_NS <= verified_at <= time.time_ns()):
            return True
    except (OSError, ValueError, AttributeError):
        pass
    # 必须保存校验开始时间。仅等到下次访问时文件变老，不能排除之前同 tick 已发生改写。
    verified_at = time.time_ns()
    if file_digest(target) != fingerprint:
        return False
    if _signature(target) != signature:
        return False
    _mark(target, marker, fingerprint, signature=signature, verified_at_ns=verified_at)
    return True


def _mark(target: Path, marker: Path, fingerprint: str, *, signature: list[int] | None = None,
          verified_at_ns: int | None = None) -> None:
    temporary = marker.with_name(marker.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"sha256": fingerprint,
                                         "stat": _signature(target) if signature is None else signature,
                                         "verified_at_ns": time.time_ns() if verified_at_ns is None else verified_at_ns}))
        os.replace(temporary, marker)
    finally:
        temporary.unlink(missing_ok=True)


def _cache_target(root: Path, source: str, fingerprint: str) -> Path:
    """调用方持有指纹文件锁；只读取固定登记文件，不扫描同名前缀的缓存。"""
    location = root / (fingerprint + ".cache-path.json")
    if location.exists():
        try:
            record = json.loads(location.read_text())
            filename = record["filename"]
            if (record["schema_version"] != 1 or record["sha256"] != fingerprint
                    or not isinstance(filename, str) or Path(filename).name != filename
                    or filename != fingerprint + Path(filename).suffix.lower()
                    or filename == fingerprint + ".lock"):
                raise ValueError("invalid cache target")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError("缓存路径登记无效，拒绝另建副本或访问目录外文件") from exc
        return root / filename
    # 没有登记的旧缓存仍使用原后缀和原位置，首次访问后固定下来。
    target = root / (fingerprint + Path(source).suffix.lower())
    if target.name == fingerprint + ".lock":
        raise ValueError("视频文件后缀不得与缓存锁文件冲突")
    temporary = location.with_name(location.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"schema_version": 1, "sha256": fingerprint, "filename": target.name}))
        os.replace(temporary, location)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def stage_local(source: str, fingerprint: str, cache_dir: str | None) -> str:
    if not cache_dir:
        return source
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / (fingerprint + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = _cache_target(root, source, fingerprint)
        marker = root / (target.name + ".verified.json")
        if _verified(target, marker, fingerprint):
            return str(target)
        temporary = root / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            shutil.copyfile(source, temporary)
            if file_digest(temporary) != fingerprint:
                raise ValueError(f"缓存复制时文件内容发生变化：{source}")
            os.replace(temporary, target)
            _mark(target, marker, fingerprint)
        finally:
            temporary.unlink(missing_ok=True)
        return str(target)


class RunVideoCache:
    """每轮独立 MP4 缓存；会话持有引用，只有本对象新建且零引用的文件可清理。"""

    def __init__(self, root: str, *, max_bytes: int = 200 * 1024**3, reserve_bytes: int = 10 * 1024**3):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.reserve_bytes = max_bytes, reserve_bytes
        self.refs: dict[str, int] = {}
        self.paths: dict[str, Path] = {}
        self.owned: set[str] = set()
        self.lock = threading.RLock()
        self.owner = uuid.uuid4().hex
        self._reservations: dict[str, int] = {}
        self._key_locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def _fingerprint_lock(self, fingerprint: str):
        # 连等待者也计数；最后一个调用离开才回收锁，避免同一指纹出现两把锁。
        with self.lock:
            key_lock, users = self._key_locks.get(fingerprint, (threading.Lock(), 0))
            self._key_locks[fingerprint] = key_lock, users + 1
        try:
            with key_lock:
                yield
        finally:
            with self.lock:
                _, users = self._key_locks[fingerprint]
                if users == 1:
                    del self._key_locks[fingerprint]
                else:
                    self._key_locks[fingerprint] = key_lock, users - 1

    def _remove_owned(self, fingerprint: str, target: Path) -> None:
        # 不持全局锁等待文件锁或删除。保留锁和路径登记，后续重建仍使用同一路径。
        with (self.root / (fingerprint + ".lock")).open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            target.unlink(missing_ok=True)
            (self.root / (target.name + ".verified.json")).unlink(missing_ok=True)

    def acquire(self, source: str, fingerprint: str) -> str:
        with self._fingerprint_lock(fingerprint):
            with self.lock:
                if fingerprint in self.paths:
                    self.refs[fingerprint] += 1
                    try:
                        self._persist()
                    except BaseException:
                        self.refs[fingerprint] -= 1
                        raise
                    return str(self.paths[fingerprint])
            with (self.root / (fingerprint + ".lock")).open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                target = _cache_target(self.root, source, fingerprint)
            with self.lock:
                size = Path(source).stat().st_size
                used = sum(p.stat().st_size for p in self.paths.values() if p.exists())
                reserved = sum(self._reservations.values())
                if used + reserved + size > self.max_bytes:
                    raise OSError("本轮 MP4 缓存达到容量上限")
                existed = target.exists()
                # 即使目标已存在，内容损坏也可能需要临时副本。保守预留整份复制空间。
                if shutil.disk_usage(self.root).free - reserved - size < self.reserve_bytes:
                    raise OSError("数据盘剩余空间不足以保留缓存安全余量")
                self._reservations[fingerprint] = size
            try:
                # 复制和完整内容校验只占本指纹的锁，不阻塞其他视频准备。
                path = Path(stage_local(source, fingerprint, str(self.root)))
                with self.lock:
                    used = sum(p.stat().st_size for p in self.paths.values() if p.exists())
                    pending = sum(self._reservations.values()) - self._reservations[fingerprint]
                    if used + pending + path.stat().st_size > self.max_bytes:
                        raise OSError("复制后文件大小超过本轮 MP4 缓存容量上限")
                    self.paths[fingerprint] = path
                    self.refs[fingerprint] = 1
                    if not existed:
                        self.owned.add(fingerprint)
                    try:
                        self._persist()
                    except BaseException:
                        # acquire 没成功返回，调用方不会 release；撤销本次登记。
                        self.refs.pop(fingerprint, None)
                        self.paths.pop(fingerprint, None)
                        self.owned.discard(fingerprint)
                        raise
                    self._reservations.pop(fingerprint)
                return str(path)
            except BaseException:
                if not existed:
                    self._remove_owned(fingerprint, target)
                raise
            finally:
                with self.lock:
                    self._reservations.pop(fingerprint, None)

    def release(self, fingerprint: str) -> None:
        with self._fingerprint_lock(fingerprint):
            with self.lock:
                if self.refs.get(fingerprint, 0) <= 0:
                    raise ValueError("缓存引用重复释放")
                if self.refs[fingerprint] > 1:
                    self.refs[fingerprint] -= 1
                    try:
                        self._persist()
                    except BaseException:
                        self.refs[fingerprint] += 1
                        raise
                    return
                target = self.paths[fingerprint]
                owned = fingerprint in self.owned
            if owned:
                self._remove_owned(fingerprint, target)
            with self.lock:
                self.paths.pop(fingerprint)
                self.owned.discard(fingerprint)
                del self.refs[fingerprint]
                self._persist()

    def _persist(self) -> None:
        target = self.root / f"references-{self.owner}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pid": os.getpid(), "refs": self.refs,
                                         "owned": sorted(self.owned)}))
        os.replace(temporary, target)
