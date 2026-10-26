"""任务与会话契约。路径在提交端解析，Worker 只接收可序列化的数据。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    """完整内容指纹，避免仅凭路径/mtime 复用已被替换的数据。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Session:
    session_id: str
    video_path: str
    right_video_path: str | None = None
    calibration_path: str | None = None
    imu_path: str | None = None
    imported_camera_path: str | None = None
    imported_hands_path: str | None = None
    tags: list[str] = field(default_factory=list)
    allowed_intervals: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.session_id):
            raise ValueError("session_id 只能包含字母、数字、下划线、短横线和点，最长 128 字符")
        if self.imu_path and not self.right_video_path:
            raise ValueError("v0.1 的 IMU 路线要求双目视频；纯单目 IMU 请先移除 imu_path")
        if self.allowed_intervals is not None:
            validate_allowed_intervals(self.allowed_intervals)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.allowed_intervals is None:
            value.pop("allowed_intervals")
        return value

    def fingerprints(self) -> dict[str, str]:
        return {
            key: file_digest(value)
            for key, value in asdict(self).items()
            if key.endswith("_path") and value is not None
        }


def validate_allowed_intervals(intervals: Any) -> None:
    """白名单必须有序且不重叠；源帧与 PTS 的对应关系在索引后再次核对。"""
    if not isinstance(intervals, list) or not intervals:
        raise ValueError("allowed_intervals 必须是非空区间白名单")
    previous_time, previous_frame, seen = -math.inf, -1, set()
    for interval in intervals:
        if not isinstance(interval, dict):
            raise ValueError("获准区间必须是对象")
        identifier = interval.get("interval_id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("获准区间 interval_id 必须非空且唯一")
        seen.add(identifier)
        start, end = interval.get("start_s"), interval.get("end_s")
        frames = interval.get("source_frame_range")
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (start, end)) or start < previous_time or end <= start
                or not isinstance(frames, list) or len(frames) != 2
                or any(type(v) is not int for v in frames)
                or frames[0] < max(0, previous_frame) or frames[1] <= frames[0]):
            raise ValueError("获准区间须为有序、不重叠的有限原 PTS 和源帧区间")
        if "entry_id" in interval and (not isinstance(interval["entry_id"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", interval["entry_id"])):
            raise ValueError("获准区间 entry_id 无效")
        previous_time, previous_frame = end, frames[1]


def read_sessions(path: str | Path) -> list[Session]:
    source = Path(path).resolve()
    sessions: list[Session] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            for key, value in list(item.items()):
                if key.endswith("_path") and value is not None:
                    p = Path(value).expanduser()
                    p = p if p.is_absolute() else source.parent / p
                    if not p.is_file():
                        raise ValueError(f"文件不存在：{p}")
                    item[key] = str(p.resolve())
            session = Session(**item)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{source}:{line_number}: {exc}") from exc
        if session.session_id in seen:
            raise ValueError(f"重复的 session_id：{session.session_id}")
        seen.add(session.session_id)
        sessions.append(session)
    if not sessions:
        raise ValueError("会话清单为空")
    return sessions


@dataclass(frozen=True)
class Resources:
    cpus: float = 1
    gpus: float = 0
    memory_gb: float = 1
    gpu_memory_gb: float = 0

    def __post_init__(self) -> None:
        if self.cpus <= 0 or min(self.gpus, self.memory_gb, self.gpu_memory_gb) < 0:
            raise ValueError("资源需求无效")


@dataclass(frozen=True)
class TaskIdentity:
    """任务语义：源内容、原帧区间、质量参数与不可变模型版本，不放执行路径。"""

    source_fingerprints: dict[str, str]
    frame_range: tuple[int, int] | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    model_versions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_fingerprints or any(
            not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
            for v in self.source_fingerprints.values()
        ):
            raise ValueError("v2 任务身份需要完整 SHA256 源指纹")
        if self.frame_range is not None:
            start, end = self.frame_range
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
                raise ValueError("frame_range 必须是整数原帧区间")
            if start < 0 or end <= start:
                raise ValueError("frame_range 必须是非空左闭右开原帧区间")
        canonical_json(asdict(self))


@dataclass(frozen=True)
class ExecutionSpec:
    """执行地点与命令只留账，不参与逻辑任务键。"""

    node_id: str = ""
    python: str = ""
    command: tuple[str, ...] = ()
    local_cache: str = ""
    run_dir: str = ""
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    session_id: str
    stage: str
    inputs: dict[str, Any]
    config: dict[str, Any]
    upstream: dict[str, str] = field(default_factory=dict)
    resources: Resources = field(default_factory=Resources)
    code_version: str = "0.1.0"
    key_version: int = 1
    logical_identity: TaskIdentity | None = None
    execution: ExecutionSpec | None = None

    def __post_init__(self) -> None:
        if self.key_version not in (1, 2):
            raise ValueError("不支持的任务键版本")
        if self.key_version == 2 and self.logical_identity is None:
            raise ValueError("v2 任务必须显式提供 logical_identity")
        if self.key_version == 1 and self.logical_identity is not None:
            raise ValueError("logical_identity 仅适用于 v2，避免误以为旧键已切换")

    @property
    def key(self) -> str:
        if self.key_version == 2:
            return digest({"key_version": 2, "stage": self.stage,
                           "identity": asdict(self.logical_identity),
                           "upstream": self.upstream, "code_version": self.code_version})
        return digest(
            {
                "session_id": self.session_id,
                "stage": self.stage,
                "inputs": self.inputs,
                "config": self.config,
                "upstream": self.upstream,
                "code_version": self.code_version,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        value = dict(data)
        value["resources"] = Resources(**value.get("resources", {}))
        if value.get("logical_identity") is not None:
            identity = dict(value["logical_identity"])
            if identity.get("frame_range") is not None:
                identity["frame_range"] = tuple(identity["frame_range"])
            value["logical_identity"] = TaskIdentity(**identity)
        if value.get("execution") is not None:
            execution = dict(value["execution"])
            execution["command"] = tuple(execution.get("command", ()))
            value["execution"] = ExecutionSpec(**execution)
        return cls(**value)
