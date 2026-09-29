"""节点本地按内容缓存 MP4；不展开为长期 JPEG。"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
import uuid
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
    temporary.write_text(json.dumps({"sha256": fingerprint,
                                     "stat": _signature(target) if signature is None else signature,
                                     "verified_at_ns": time.time_ns() if verified_at_ns is None else verified_at_ns}))
    os.replace(temporary, marker)


def stage_local(source: str, fingerprint: str, cache_dir: str | None) -> str:
    if not cache_dir:
        return source
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / (fingerprint + Path(source).suffix.lower())
    marker = root / (target.name + ".verified.json")
    with (root / (fingerprint + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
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
        import threading

        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.reserve_bytes = max_bytes, reserve_bytes
        self.refs: dict[str, int] = {}
        self.paths: dict[str, Path] = {}
        self.owned: set[str] = set()
        self.lock = threading.RLock()
        self.owner = uuid.uuid4().hex

    def acquire(self, source: str, fingerprint: str) -> str:
        # 准备并发最多两路；登记引用和容量检查必须和首次复制是同一事务。
        with self.lock:
            target = self.root / (fingerprint + Path(source).suffix.lower())
            already_registered = fingerprint in self.paths
            previous_refs = self.refs.get(fingerprint, 0)
            if fingerprint not in self.paths:
                size = Path(source).stat().st_size
                used = sum(p.stat().st_size for p in self.paths.values() if p.exists())
                if used + size > self.max_bytes:
                    raise OSError("本轮 MP4 缓存达到容量上限")
                existed = target.exists()
                if not existed and shutil.disk_usage(self.root).free - size < self.reserve_bytes:
                    raise OSError("数据盘剩余空间不足以保留缓存安全余量")
                path = Path(stage_local(source, fingerprint, str(self.root)))
                self.paths[fingerprint] = path
                if not existed:
                    self.owned.add(fingerprint)
            self.refs[fingerprint] = previous_refs + 1
            try:
                self._persist()
            except OSError:
                # acquire 未成功返回，调用方不能释放这次引用；在这里回滚。
                if previous_refs:
                    self.refs[fingerprint] = previous_refs
                else:
                    self.refs.pop(fingerprint, None)
                if not already_registered:
                    if fingerprint in self.owned:
                        with (self.root / (fingerprint + ".lock")).open("a+") as lock:
                            fcntl.flock(lock, fcntl.LOCK_EX)
                            target.unlink(missing_ok=True)
                            (self.root / (target.name + ".verified.json")).unlink(missing_ok=True)
                        self.owned.remove(fingerprint)
                    self.paths.pop(fingerprint, None)
                raise
            return str(self.paths[fingerprint])

    def release(self, fingerprint: str) -> None:
        with self.lock:
            if self.refs.get(fingerprint, 0) <= 0:
                raise ValueError("缓存引用重复释放")
            self.refs[fingerprint] -= 1
            if not self.refs[fingerprint]:
                target = self.paths.pop(fingerprint)
                if fingerprint in self.owned:
                    # 所有任务都结束后才释放。保留 lock 文件，避免 flock inode 竞争。
                    with (self.root / (fingerprint + ".lock")).open("a+") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        target.unlink(missing_ok=True)
                        (self.root / (target.name + ".verified.json")).unlink(missing_ok=True)
                    self.owned.remove(fingerprint)
                del self.refs[fingerprint]
            self._persist()

    def _persist(self) -> None:
        target = self.root / f"references-{self.owner}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pid": os.getpid(), "refs": self.refs,
                                         "owned": sorted(self.owned)}))
        os.replace(temporary, target)
