"""完整会话动态领取：本地 SQLite、租约栅栏与共享只追加恢复镜像。"""

from __future__ import annotations

import fcntl
import json
import math
import re
import sqlite3
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .contracts import Task, canonical_json, digest
from .store import TaskStore, write_json

NETWORK_FILESYSTEMS = {"nfs", "nfs4", "cifs", "smbfs", "smb3", "fuse.sshfs", "ceph", "glusterfs", "lustre", "afs"}
TERMINAL = {"succeeded", "failed"}


class ClusterError(RuntimeError):
    """可通过控制协议返回的失败。"""


class FencedLease(ClusterError):
    """该租约已到期、已被重新分配或属于另一节点。"""


class CapacityError(ClusterError):
    """该节点当前没有所需容量。"""


def filesystem_type(path: Path, mountinfo: str | None = None) -> str:
    """Linux 以最长匹配挂载点识别真实文件系统；Mac 使用 stat。"""
    resolved = path.resolve()
    if mountinfo is None:
        mounts = Path("/proc/self/mountinfo")
        if mounts.exists():
            mountinfo = mounts.read_text()
    if mountinfo is not None:
        best: tuple[int, str] = (-1, "unknown")
        for line in mountinfo.splitlines():
            before, separator, after = line.partition(" - ")
            if not separator:
                continue
            fields, tail = before.split(), after.split()
            if len(fields) < 5 or not tail:
                continue
            point = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), fields[4])
            mount = Path(point)
            if resolved == mount or resolved.is_relative_to(mount):
                best = max(best, (len(point), tail[0]))
        return best[1]
    existing = resolved
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    probe = subprocess.run(["stat", "-f", "%T", str(existing)], capture_output=True, text=True, check=False)
    return probe.stdout.strip().lower() if probe.returncode == 0 else "unknown"


def require_local_database(path: Path) -> None:
    kind = filesystem_type(path)
    if kind in NETWORK_FILESYSTEMS or kind.startswith(("fuse.gluster", "fuse.ceph")):
        raise ValueError(f"控制数据库必须放节点本地磁盘，当前文件系统是 {kind}")
    if kind == "unknown" and any(part.startswith("efs") for part in path.resolve().parts):
        raise ValueError("不能将控制数据库放 EFS")


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    gpu_ids: tuple[int, ...] = tuple(range(8))
    asset_version: str = ""
    cpu_budget: int = 64
    active_limit: int = 7
    prefetch_limit: int = 2
    cached_fingerprints: tuple[str, ...] = ()
    workload: str = "session"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.node_id):
            raise ValueError("无效 node_id")
        if any(type(x) is not int or x < 0 for x in self.gpu_ids) or len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("GPU 标识必须互不重复且非负")
        for name in ("cpu_budget", "active_limit", "prefetch_limit"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.workload not in {"session", "long_video"}:
            raise ValueError("workload 必须是 session 或 long_video")
        cpu_limit, active_limit = (128, 8) if self.workload == "long_video" else (64, 7)
        if self.cpu_budget > cpu_limit or self.active_limit > active_limit or self.prefetch_limit > 2:
            raise ValueError(f"{self.workload} 每节点最多 {cpu_limit} CPU、{active_limit} 活动会话、2 预取会话")
        if any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in self.cached_fingerprints):
            raise ValueError("本地缓存身份必须是完整 SHA256")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> NodeSpec:
        data = dict(value)
        data["gpu_ids"] = tuple(data.get("gpu_ids", range(8)))
        data["cached_fingerprints"] = tuple(data.get("cached_fingerprints", ()))
        return cls(**data)


@dataclass(frozen=True)
class Lease:
    session_id: str
    node_id: str
    epoch: int
    payload: dict[str, Any]
    deadline: float
    status: str = "leased"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Lease:
        return cls(**value)


def verify_export(output_root: Path, key: str, session_id: str) -> dict[str, Any]:
    """核验成功提交点及整条上游链；不信任请求方提供的成功状态。"""
    if not output_root.is_dir():
        raise ClusterError("产物根目录不存在")
    store = TaskStore(output_root)
    initial = store.lookup(key, verify=True)
    if initial is None:
        raise ClusterError("导出提交不存在或损坏")
    export_task = Task.from_dict(initial["task"])
    clip = export_task.inputs.get("session", {}).get("clip")
    parent = clip.get("source_id") if isinstance(clip, dict) else None
    fingerprints = export_task.inputs.get("fingerprints", {})
    if clip and (clip.get("clip_id") != session_id or not parent or parent == session_id
                 or clip.get("source_fingerprint") != fingerprints.get("video_path")):
        raise ClusterError("导出片段父源或指纹不匹配")
    parent_tasks = {}
    if clip:
        clip_index = store.lookup(export_task.upstream.get("index", ""), verify=True)
        if clip_index is None:
            raise ClusterError("片段索引缺失")
        source_index = clip_index["task"]["upstream"].get("source_index")
        calibration = export_task.upstream.get("calibration")
        if not source_index or not calibration:
            raise ClusterError("片段缺少指定源准备依赖")
        parent_tasks = {source_index: "index", calibration: "calibration"}
    seen: dict[str, dict[str, Any]] = {}
    visiting: set[str] = set()

    def visit(task_key: str) -> dict[str, Any]:
        if task_key in seen:
            return seen[task_key]
        if task_key in visiting:
            raise ClusterError("上游任务形成环")
        result = store.lookup(task_key, verify=True)
        if result is None:
            raise ClusterError("提交或上游产物不存在、损坏或尚未成功")
        task = Task.from_dict(result["task"])
        parent_task = parent and parent_tasks.get(task_key) == task.stage
        if task.key != task_key or (task.session_id != session_id and not parent_task):
            raise ClusterError("提交任务身份不匹配")
        if clip:
            actual_clip = task.inputs.get("session", {}).get("clip")
            if parent_task:
                if task.stage == "calibration" and task.upstream.get("index") != source_index:
                    raise ClusterError("源标定与源索引不一致")
                actual = task.inputs.get("fingerprints", {})
                if (actual_clip is not None or not actual.get("video_path")
                        or any(fingerprints.get(k) != v for k, v in actual.items())):
                    raise ClusterError("父源上游指纹不一致")
            elif task.stage != "hand_temporal" and actual_clip != clip:
                raise ClusterError("上游片段范围不一致")
        attempt_id = result.get("attempt_id")
        if not isinstance(attempt_id, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
            raise ClusterError("提交尝试身份不合法")
        attempt_output = (store.directory(task_key) / "attempts" / attempt_id / "output").resolve()
        if any(not Path(item["path"]).resolve().is_relative_to(attempt_output)
               for item in result["artifacts"].values()):
            raise ClusterError("产物不在该成功尝试目录内")
        if task_key not in seen:
            visiting.add(task_key)
            for upstream in task.upstream.values():
                visit(upstream)
            visiting.remove(task_key)
            seen[task_key] = result
        return result

    result = visit(key)
    export = Task.from_dict(result["task"])
    if export.stage != "export":
        raise ClusterError("完整会话提交必须指向 export 任务")
    deps = export.upstream
    required = {"index", "calibration", "camera"}
    if not required.issubset(deps) or not any(k.startswith("hands_") for k in deps):
        raise ClusterError("export 缺少完整几何上游")
    if export.config.get("hand_temporal", {}).get("enabled") and "hand_temporal" not in deps:
        raise ClusterError("export 缺少整会话去抖上游")
    return {"task_key": key, "attempt_id": result["attempt_id"], "verified_tasks": len(seen),
            "finished_at": result["finished_at"], "output_root": str(output_root)}


class ClusterController:
    """每台节点领完整会话；运行租约过期不自动重派，防止两台同时推理。"""

    def __init__(self, db_path: str | Path, mirror_dir: str | Path,
                 output_roots: list[str | Path], lease_seconds: float = 30,
                 clock: Callable[[], float] = time.time):
        self.db_path, self.mirror_dir = Path(db_path).resolve(), Path(mirror_dir).resolve()
        require_local_database(self.db_path)
        if not math.isfinite(lease_seconds) or lease_seconds < 5:
            raise ValueError("租约必须至少 5 秒")
        if not output_roots:
            raise ValueError("必须明确允许的产物根目录")
        self.output_roots = tuple(Path(p).resolve() for p in output_roots)
        self.lease_seconds, self.heartbeat_seconds, self.clock = lease_seconds, 5, clock
        self._mutex = threading.RLock()
        self._locks: list[Any] = []
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        try:
            for path in (self.db_path.with_suffix(self.db_path.suffix + ".lock"), self.mirror_dir / "controller.lock"):
                stream = path.open("a+")
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    stream.close()
                    raise ClusterError("同一控制数据库或恢复镜像已有运行控制器") from exc
                self._locks.append(stream)
            self.db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None, check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS meta (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, value TEXT NOT NULL, hash TEXT NOT NULL);
            """)
            self._restore()
            self._flush()
            self._expire()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._mutex:
            if hasattr(self, "db"):
                self.db.close()
                del self.db
            for stream in self._locks:
                fcntl.flock(stream, fcntl.LOCK_UN)
                stream.close()
            self._locks = []

    def __enter__(self) -> ClusterController:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get(self, table: str, key: str) -> dict[str, Any] | None:
        row = self.db.execute(f"SELECT value FROM {table} WHERE id=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _all(self, table: str) -> list[dict[str, Any]]:
        return [json.loads(row[0]) for row in self.db.execute(f"SELECT value FROM {table} ORDER BY id")]

    def _apply(self, event: dict[str, Any]) -> None:
        for table in ("sessions", "nodes", "meta"):
            for key, value in event.get(table, {}).items():
                self.db.execute(f"INSERT OR REPLACE INTO {table}(id,value) VALUES (?,?)", (key, canonical_json(value)))

    def _restore(self) -> None:
        previous = "0" * 64
        files = sorted(self.mirror_dir.glob("event-*.json"))
        for expected, path in enumerate(files, 1):
            item = json.loads(path.read_text())
            event, hashed = item["event"], item["sha256"]
            if event["seq"] != expected or event["previous"] != previous or digest(event) != hashed:
                raise ClusterError("恢复镜像不连续或校验失败")
            previous = hashed
            local = self.db.execute("SELECT hash FROM events WHERE seq=?", (expected,)).fetchone()
            if local and local[0] != hashed:
                raise ClusterError("本地数据库与共享恢复镜像分叉")
            if not local:
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    self._apply(event)
                    self.db.execute("INSERT INTO events VALUES (?,?,?)", (expected, canonical_json(event), hashed))
                    self.db.execute("COMMIT")
                except BaseException:
                    self.db.execute("ROLLBACK")
                    raise
        self._mirrored = len(files)
        rows = list(self.db.execute("SELECT seq,value,hash FROM events ORDER BY seq"))
        previous = "0" * 64
        for expected, (seq, raw, hashed) in enumerate(rows, 1):
            event = json.loads(raw)
            if seq != expected or event["previous"] != previous or digest(event) != hashed:
                raise ClusterError("本地恢复事件校验失败")
            previous = hashed

    def _flush(self) -> None:
        for seq, raw, hashed in self.db.execute("SELECT seq,value,hash FROM events WHERE seq>? ORDER BY seq", (self._mirrored,)):
            path = self.mirror_dir / f"event-{seq:012d}.json"
            value = {"event": json.loads(raw), "sha256": hashed}
            if path.exists() and json.loads(path.read_text()) != value:
                raise ClusterError("共享镜像内容冲突")
            if not path.exists():
                write_json(path, value)
            self._mirrored = seq

    def _record(self, kind: str, *, sessions: dict[str, Any] | None = None,
                nodes: dict[str, Any] | None = None, meta: dict[str, Any] | None = None) -> None:
        self._flush()  # 上一写入未镜像时，不能继续发出租约。
        row = self.db.execute("SELECT seq,hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        seq, previous = (row[0] + 1, row[1]) if row else (1, "0" * 64)
        event = {"seq": seq, "previous": previous, "kind": kind, "at": self.clock(),
                 "sessions": sessions or {}, "nodes": nodes or {}, "meta": meta or {}}
        hashed = digest(event)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self._apply(event)
            self.db.execute("INSERT INTO events VALUES (?,?,?)", (seq, canonical_json(event), hashed))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self._flush()

    def _expire(self) -> None:
        changes = {}
        now = self.clock()
        for session in self._all("sessions"):
            if session["status"] in {"leased", "running"} and session["deadline"] <= now:
                session["status"] = "queued" if session["status"] == "leased" else "quarantined"
                session["expired_at"] = now
                changes[session["session_id"]] = session
        if changes:
            self._record("expired", sessions=changes)

    def _prepare(self) -> None:
        self._flush()
        self._expire()

    def enqueue(self, session_id: str, payload: dict[str, Any], cost: float = 1) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", session_id):
            raise ValueError("无效 session_id")
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("cost 必须是有限正数")
        canonical_json(payload)
        with self._mutex:
            self._prepare()
            if self._get("meta", "source_batch"):
                raise ClusterError("长视频批次必须原子发布已准备片段")
            old = self._get("sessions", session_id)
            if old:
                if old["payload"] != payload or old["cost"] != cost:
                    raise ClusterError("同一会话 ID 不得更改输入或成本")
                return self._public_session(old)
            item = {"session_id": session_id, "payload": payload, "cost": cost, "status": "queued", "epoch": 0,
                    "node_id": None, "deadline": 0, "enqueued_at": self.clock(), "started_at": None, "owner": None}
            self._record("enqueue", sessions={session_id: item})
            return self._public_session(item)

    def configure_sources(self, owners: dict[str, str]) -> dict[str, Any]:
        """固定本批源与准备节点；空片段队列不能让消费者提前退出。"""
        if not owners or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", k)
                             or not isinstance(v, str) or not v for k, v in owners.items()):
            raise ValueError("必须指定合法的源 ID 和准备节点")
        with self._mutex:
            self._prepare()
            old = self._get("meta", "source_batch")
            if old:
                if old["owners"] != owners:
                    raise ClusterError("已配置批次不能更改源或准备节点")
            elif self._all("sessions"):
                raise ClusterError("片段批次必须在领活前配置")
            else:
                self._record("configure_sources", meta={"source_batch": {"owners": owners}, **{
                    "source:" + sid: {"source_id": sid, "node_id": node, "status": "pending", "clip_ids": []}
                    for sid, node in owners.items()}})
            return self.status()

    def source_status(self, source_id: str) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            source = self._get("meta", "source:" + source_id)
            if source is None:
                raise ClusterError("源不在本批清单中")
            return {**source, "clips": {sid: self._public_session(self._get("sessions", sid))
                                       for sid in source["clip_ids"]}}

    def publish_source_clips(self, source_id: str, node_id: str,
                             clips: list[dict[str, Any]]) -> dict[str, Any]:
        """同一事务登记全部片段与源准备完成，重复相同发布可安全恢复。"""
        if not clips:
            raise ValueError("不能发布空片段列表")
        updates = {}
        for entry in clips:
            sid, payload, cost = entry["session_id"], entry["payload"], entry["cost"]
            if (not re.fullmatch(r"clip-[0-9a-f]{32}", sid) or sid in updates
                    or type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0):
                raise ValueError("片段 ID、唯一性或成本无效")
            if (payload.get("schema") != "long-video.prepared-clip.v1"
                    or payload.get("source", {}).get("session_id") != source_id
                    or payload.get("clip", {}).get("clip_id") != sid
                    or payload["clip"].get("source_id") != source_id):
                raise ValueError("片段与父源身份不匹配")
            canonical_json(payload)
            updates[sid] = {"session_id": sid, "payload": payload, "cost": cost, "status": "queued", "epoch": 0,
                            "node_id": None, "deadline": 0, "enqueued_at": self.clock(), "started_at": None, "owner": None}
        publication = digest(clips)
        with self._mutex:
            self._prepare()
            source = self._get("meta", "source:" + source_id)
            if source is None or source["node_id"] != node_id:
                raise ClusterError("源准备节点不匹配")
            self._node(node_id)
            if source["status"] == "published" and source["publication"] == publication:
                return self.source_status(source_id)
            if source["status"] != "pending" or any(self._get("sessions", sid) for sid in updates):
                raise ClusterError("源已终结或片段已存在，拒绝冲突发布")
            source.update(status="published", clip_ids=list(updates), publication=publication)
            self._record("publish_source_clips", sessions=updates, meta={"source:" + source_id: source})
            return self.source_status(source_id)

    def fail_source(self, source_id: str, node_id: str, error: str) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            source = self._get("meta", "source:" + source_id)
            if source is None or source["node_id"] != node_id or source["status"] not in {"pending", "failed"}:
                raise ClusterError("只能由准备节点结束未发布的源")
            if source["status"] == "pending":
                source.update(status="failed", error=str(error)[:4096])
                self._record("fail_source", meta={"source:" + source_id: source})
            return self.source_status(source_id)

    def register(self, node: NodeSpec | dict[str, Any], observed_rate: float | None = None) -> dict[str, Any]:
        node = NodeSpec.from_dict(node) if isinstance(node, dict) else node
        if observed_rate is not None and (not math.isfinite(observed_rate) or observed_rate <= 0):
            raise ValueError("observed_rate 必须是有限正数")
        with self._mutex:
            self._prepare()
            old = self._get("nodes", node.node_id)
            if old and old["spec"]["asset_version"] != node.asset_version:
                if any(s["node_id"] == node.node_id and s["status"] in {"leased", "running", "quarantined"}
                       for s in self._all("sessions")):
                    raise ClusterError("还有未释放会话时不能变更节点资产版本")
            item = {"spec": node.to_dict(), "last_seen": self.clock(),
                    "observed_rate": observed_rate or (old or {}).get("observed_rate", 1.0),
                    "completed": (old or {}).get("completed", 0)}
            self._record("register", nodes={node.node_id: item})
            return self.status(node.node_id)

    def _node(self, node_id: str) -> dict[str, Any]:
        value = self._get("nodes", node_id)
        if value is None:
            raise ClusterError("节点尚未注册")
        return value

    def _capacity(self, node_id: str) -> dict[str, Any]:
        node = self._node(node_id)
        spec = node["spec"]
        sessions = [s for s in self._all("sessions") if s["node_id"] == node_id]
        active = sum(s["status"] in {"running", "quarantined"} for s in sessions)
        prefetched = sum(s["status"] == "leased" for s in sessions)
        return {"active": active, "prefetched": prefetched,
                "active_capacity": max(0, spec["active_limit"] - active),
                "prefetch_capacity": max(0, spec["prefetch_limit"] - prefetched),
                "observed_rate": node["observed_rate"]}

    @staticmethod
    def _lease(item: dict[str, Any]) -> Lease:
        return Lease(item["session_id"], item["node_id"], item["epoch"], item["payload"], item["deadline"], item["status"])

    def claim(self, node_id: str) -> Lease | None:
        with self._mutex:
            self._prepare()
            node = self._node(node_id)
            if (self._get("meta", "control") or {}).get("draining", False):
                return None
            capacity = self._capacity(node_id)
            if capacity["prefetch_capacity"] <= 0:
                return None
            queued = [s for s in self._all("sessions") if s["status"] == "queued"]
            if not queued:
                return None
            sessions = self._all("sessions")
            peers = [n for n in self._all("nodes") if n["spec"]["node_id"] != node_id
                     and self.clock() - n["last_seen"] <= self.lease_seconds
                     and self._capacity(n["spec"]["node_id"])["active_capacity"] > 0]

            def projected(n: dict[str, Any], session: dict[str, Any]) -> float:
                ident = n["spec"]["node_id"]
                remaining = sum(s["cost"] for s in sessions
                                if s["node_id"] == ident and s["status"] in {"leased", "running"})
                fingerprints = session["payload"].get("fingerprints", {})
                values = fingerprints.values() if isinstance(fingerprints, dict) else ()
                hit = bool(set(n["spec"]["cached_fingerprints"]).intersection(values))
                return (remaining + session["cost"] * (0.9 if hit else 1.0)) / max(n["observed_rate"], 1e-9)

            def score(session: dict[str, Any]) -> tuple[float, float, str]:
                own = projected(node, session)
                # 选择交给本节点相较其他就绪节点最划算的会话；同速时长任务先行。
                alternative = min((projected(peer, session) for peer in peers), default=own)
                return (own - alternative, -session["cost"], session["session_id"])

            item = min(queued, key=score)
            item.update(status="leased", node_id=node_id, epoch=item["epoch"] + 1,
                        deadline=self.clock() + self.lease_seconds, claimed_at=self.clock(), started_at=None, owner=None)
            node["last_seen"] = self.clock()
            self._record("claim", sessions={item["session_id"]: item}, nodes={node_id: node})
            return self._lease(item)

    def _fence(self, lease: Lease | dict[str, Any], states: set[str]) -> dict[str, Any]:
        lease = Lease.from_dict(lease) if isinstance(lease, dict) else lease
        item = self._get("sessions", lease.session_id)
        if item is None or item["node_id"] != lease.node_id or item["epoch"] != lease.epoch:
            raise FencedLease("租约归属或代号已改变")
        if item["status"] not in states:
            raise FencedLease(f"租约当前状态不接受该操作：{item['status']}")
        return item

    def start(self, lease: Lease | dict[str, Any], owner: dict[str, Any] | None = None) -> Lease:
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"leased", "running"})
            if item["status"] == "running":
                if item["owner"] != owner:
                    raise FencedLease("不能变更运行会话的进程归属")
                return self._lease(item)
            if self._capacity(item["node_id"])["active_capacity"] <= 0:
                raise CapacityError("节点活动会话已达上限")
            if owner is not None:
                if type(owner.get("pid")) is not int or owner["pid"] <= 0 or type(owner.get("start_ticks")) is not int:
                    raise ValueError("owner 必须包含 pid 和 start_ticks")
            item.update(status="running", started_at=self.clock(), deadline=self.clock() + self.lease_seconds,
                        owner=owner)
            self._record("start", sessions={item["session_id"]: item})
            return self._lease(item)

    def renew(self, lease: Lease | dict[str, Any]) -> Lease:
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"leased", "running"})
            item["deadline"] = self.clock() + self.lease_seconds
            node = self._node(item["node_id"])
            node["last_seen"] = self.clock()
            self._record("renew", sessions={item["session_id"]: item}, nodes={item["node_id"]: node})
            return self._lease(item)

    def release(self, lease: Lease | dict[str, Any]) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"leased"})
            item.update(status="queued", deadline=0, released_at=self.clock())
            self._record("release", sessions={item["session_id"]: item})
            return self._public_session(item)

    def _allowed_output(self, output_root: str | Path) -> Path:
        path = Path(output_root).resolve()
        if not any(path == root or path.is_relative_to(root) for root in self.output_roots):
            raise ClusterError("产物根目录不在控制器配置的允许范围")
        return path

    def _verified(self, item: dict[str, Any], output_root: str | Path, key: str) -> dict[str, Any]:
        root = self._allowed_output(output_root)
        payload = item["payload"]
        if payload.get("schema") == "long-video.prepared-clip.v1":
            result = TaskStore(root).lookup(key, verify=True)
            if result is None:
                raise ClusterError("片段导出不存在或损坏")
            upstream = result["task"]["upstream"]
            index = TaskStore(root).lookup(upstream.get("index", ""), verify=True)
            if (upstream.get("calibration") != payload["calibration_key"] or index is None
                    or index["task"]["upstream"].get("source_index") != payload["source_index_key"]):
                raise ClusterError("导出未引用领取片段的源准备产物")
            inputs = result["task"]["inputs"]
            if (inputs.get("session", {}).get("clip") != payload["clip"]
                    or inputs.get("fingerprints") != payload["fingerprints"]):
                raise ClusterError("导出与领取片段不匹配")
        return verify_export(root, key, item["session_id"])

    def commit(self, lease: Lease | dict[str, Any], output_root: str | Path, export_task_key: str) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"running", "succeeded"})
        # 可能读取大文件；不能在这里持有调度锁而阻塞其他节点续租。
        verified = self._verified(item, output_root, export_task_key)
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"running", "succeeded"})
            if item["status"] == "succeeded":
                if item["result"] != verified:
                    raise ClusterError("同一租约已经提交不同结果")
                return self._public_session(item)
            node = self._node(item["node_id"])
            elapsed = max(self.clock() - item["started_at"], 1e-6)
            rate = item["cost"] / elapsed
            node["observed_rate"] = rate if not node["completed"] else 0.3 * rate + 0.7 * node["observed_rate"]
            node["completed"] += 1
            item.update(status="succeeded", finished_at=self.clock(), result=verified)
            self._record("commit", sessions={item["session_id"]: item}, nodes={item["node_id"]: node})
            return self._public_session(item)

    def fail(self, lease: Lease | dict[str, Any], error: str) -> dict[str, Any]:
        """调用方只在本会话所有任务停止后调用；不在控制层自动重试确定性失败。"""
        with self._mutex:
            self._prepare()
            item = self._fence(lease, {"running", "failed"})
            if item["status"] == "failed":
                return self._public_session(item)
            item.update(status="failed", finished_at=self.clock(), error=str(error)[:4096])
            self._record("fail", sessions={item["session_id"]: item})
            return self._public_session(item)

    def confirm_stopped(self, session_id: str, epoch: int, evidence: dict[str, Any]) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            item = self._get("sessions", session_id)
            if item is None or item["epoch"] != epoch or item["status"] != "quarantined":
                raise FencedLease("只有当前隔离会话可以确认退出")
            if evidence.get("node_id") != item["node_id"] or evidence.get("stopped") is not True:
                raise ClusterError("需要原节点已停止的核验记录")
            checked = evidence.get("checked_at")
            if not isinstance(checked, (float, int)) or not item["expired_at"] <= checked <= self.clock():
                raise ClusterError("退出核验必须晚于租约到期")
            if item.get("owner") is not None and evidence.get("owner") != item["owner"]:
                raise ClusterError("退出证据中的 PID/start_ticks 不匹配")
            if not evidence.get("evidence_id"):
                raise ClusterError("退出核验必须保存可追溯 evidence_id")
            item.update(status="queued", deadline=0, stop_evidence=evidence)
            self._record("confirmed_stopped", sessions={session_id: item})
            return self._public_session(item)

    def recover_success(self, session_id: str, output_root: str | Path, export_task_key: str) -> dict[str, Any]:
        """提交点之后进程退出时只核验已有完整产物，不重新执行成功工作。"""
        with self._mutex:
            self._prepare()
            item = self._get("sessions", session_id)
            if item is None or item["status"] not in {"queued", "quarantined", "succeeded"}:
                raise ClusterError("仍有有效执行租约，不允许旁路恢复提交")
            original_epoch, original_node = item["epoch"], item["node_id"]
        verified = self._verified(item, output_root, export_task_key)
        with self._mutex:
            self._prepare()
            item = self._get("sessions", session_id)
            if (item is None or item["status"] not in {"queued", "quarantined", "succeeded"}
                    or item["epoch"] != original_epoch or item["node_id"] != original_node):
                raise FencedLease("核验期间会话已被重新领取，不能旁路提交")
            if item["status"] == "succeeded" and item["result"] != verified:
                raise ClusterError("会话已有不同成功结果")
            if item["status"] != "succeeded":
                item.update(status="succeeded", finished_at=self.clock(), result=verified, recovered=True)
                self._record("recover_success", sessions={session_id: item})
            return self._public_session(item)

    def drain(self) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            self._record("drain", meta={"control": {"draining": True, "drain_at": self.clock()}})
            return self.status()

    @staticmethod
    def _public_session(item: dict[str, Any]) -> dict[str, Any]:
        return {key: item[key] for key in ("session_id", "status", "node_id", "epoch", "deadline", "started_at")}

    def status(self, node_id: str | None = None) -> dict[str, Any]:
        with self._mutex:
            self._prepare()
            sessions = self._all("sessions")
            states = ("queued", "leased", "running", "quarantined", "succeeded", "failed")
            counts = {state: sum(item["status"] == state for item in sessions) for state in states}
            result = {"counts": counts, "total": len(sessions), "done": all(s["status"] in TERMINAL for s in sessions),
                      "draining": (self._get("meta", "control") or {}).get("draining", False),
                      "lease_seconds": self.lease_seconds, "heartbeat_seconds": self.heartbeat_seconds,
                      "at": self.clock()}
            batch = self._get("meta", "source_batch")
            if batch:
                sources = [self._get("meta", "source:" + sid) for sid in batch["owners"]]
                result["source_counts"] = {state: sum(s["status"] == state for s in sources)
                                           for state in ("pending", "published", "failed")}
                result["done"] = result["done"] and not result["source_counts"]["pending"]
            if node_id is not None:
                result["node"] = {"node_id": node_id, **self._capacity(node_id)}
            return result
