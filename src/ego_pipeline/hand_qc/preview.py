"""已登记标注的惰性只读回放；不执行图像质检，不读写质检 SQLite。"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..contracts import digest, file_digest
from ..geometry import load_hand_track
from . import SCHEMA
from .geometry_view import _hand_breaks, prepare_geometry
from .service import INPUT_PATHS, collect
from .settings import validate
from .vision import _probe_video, _projection, load_timestamp_map, project


def _signature(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _optional_signature(path):
    try:
        return _signature(path)
    except OSError:
        return None


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


class _PreviewFrames:
    """只缓存原始数组；按请求窗口即时组装几何，不运行后量化。"""

    def __init__(self, track, source, mapping, cfg):
        source = dict(source)
        if mapping is not None:
            gaps = (np.flatnonzero(np.diff(mapping["source_frame_indices"]) != 1) + 1).tolist()
            source["break_frames"] = sorted(set(source.get("break_frames", []) + gaps))
        self.track, self.source, self.mapping = track, source, mapping
        self.timestamps = track.timestamps_s
        dt = np.diff(self.timestamps)
        self.end_times = np.r_[
            self.timestamps[1:], self.timestamps[-1] + (np.median(dt) if len(dt) else 1 / 30)
        ]
        if source.get("clip"):
            self.end_times[-1] = source["clip"]["end_s"]
        self.segments = np.cumsum(_hand_breaks(track, None, cfg, source), axis=0)
        indices = mapping["source_frame_indices"] if mapping is not None else None
        self.geometry, self.attach = prepare_geometry(source, track, cfg, source_frame_indices=indices)
        self.projection = {"enabled": False}
        self.video = {}

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = {
            "frame_index": index,
            "source_frame_index": index + self.source.get("clip", {}).get("frame_start", 0),
            "timestamp_s": float(self.timestamps[index]),
            "end_s": float(self.end_times[index]),
            "image_status": "not_checked",
            "hands": [],
        }
        if self.mapping is not None:
            row.update(
                source_frame_index=int(self.mapping["source_frame_indices"][index]),
                video_timestamp_s=float(self.mapping["preview_timestamps_s"][index]),
            )
        for h, side in enumerate(("left", "right")):
            valid = bool(self.track.valid[index, h])
            hand = {
                "side": side,
                "valid": valid,
                "inferred": bool(self.track.inferred[index, h]),
                "segment_id": int(self.segments[index, h]),
                "metrics": {},
                "projected": None,
                "projection_state": "not_checked",
                "flow_state": "not_checked",
            }
            if self.projection["enabled"]:
                uv = project(self.track.joints_camera[index, h], self.projection) if valid else None
                hand["projected"] = (
                    [[float(v) if np.isfinite(v) else None for v in xy] for xy in uv]
                    if uv is not None
                    else None
                )
                hand["projectable"] = np.isfinite(uv).all(axis=1).tolist() if uv is not None else [False] * 21
                hand["projection_state"] = "annotation_missing" if not valid else "nonprojectable"
                if uv is not None:
                    inside = (
                        (uv[:, 0] >= 0)
                        & (uv[:, 0] < self.video["width"])
                        & (uv[:, 1] >= 0)
                        & (uv[:, 1] < self.video["height"])
                    )
                    hand["projection_state"] = "in_frame" if inside.any() else "outside_image"
            row["hands"].append(hand)
        return self.attach(row)


class AnnotationPreview:
    """reports 为轻量列表；report/frame 方法仅加载被选中的片段。"""

    def __init__(self, root, *, max_cached_clips=2):
        if type(max_cached_clips) is not int or not 1 <= max_cached_clips <= 2:
            raise ValueError("预览最多缓存 1 到 2 个片段")
        self.root = Path(root).resolve()
        self.max_cached_clips = max_cached_clips
        self.lock = threading.RLock()
        self._binding = None
        self._sources = {}
        self._config = {}
        self._clips = OrderedDict()
        self._fingerprints = {}

    def _bind(self, snapshot):
        snapshot = Path(snapshot).resolve()
        if not re.fullmatch(r"[A-Za-z0-9-]+", snapshot.name) or snapshot.parent != self.root / "hand-qc-runs":
            raise ValueError("预览批次不在当前工作目录内")
        active_path = self.root / "active-input.json"
        active = json.loads(active_path.read_text())
        if not isinstance(active, dict) or active.get("run_id") != snapshot.name:
            raise ValueError("预览输入没有绑定当前批次")
        raw_path, expected = active.get("manifest_path"), active.get("manifest_sha256")
        if not isinstance(raw_path, str) or not raw_path or "://" in raw_path or not _sha(expected):
            raise ValueError("预览输入清单路径或 SHA256 无效")
        manifest = (active_path.parent / Path(raw_path).expanduser()).resolve(strict=True)
        provenance_path, config_path = snapshot / "provenance.json", snapshot / "config.json"
        provenance = json.loads(provenance_path.read_text())
        if (
            not isinstance(provenance, dict)
            or provenance.get("run_id") != snapshot.name
            or provenance.get("manifest_sha256") != expected
        ):
            raise ValueError("预览清单与当前批次来源摘要不一致")
        signatures = (
            _signature(active_path),
            _signature(provenance_path),
            _signature(config_path),
            _signature(manifest),
        )
        binding = (str(snapshot), str(manifest), expected, *signatures)
        if binding != self._binding:
            self._binding = None
            self._sources, self._clips, self._fingerprints = {}, OrderedDict(), {}
            if file_digest(manifest) != expected:
                raise ValueError("预览清单内容已变化")
            sources = collect(manifest)
            for source in sources:
                for name in ("clip", "precheck_admission", "annotation_import"):
                    if source.get(name) is not None and not isinstance(source[name], dict):
                        raise ValueError(f"预览 {name} 必须为对象")
            config = validate(json.loads(config_path.read_text()))
            if not _sha(provenance.get("config_sha256")) or digest(config) != provenance["config_sha256"]:
                raise ValueError("预览配置与当前批次来源摘要不一致")
            if (
                signatures[-1] != _signature(manifest)
                or file_digest(manifest) != expected
                or signatures[0] != _signature(active_path)
                or signatures[1] != _signature(provenance_path)
                or signatures[2] != _signature(config_path)
            ):
                raise ValueError("预览输入在加载时发生变化")
            self._sources = {source["id"]: source for source in sources}
            self._config, self._binding = config, binding
        return snapshot

    def _stub(self, snapshot, source):
        report = {
            "source_id": source["id"],
            "source": copy.deepcopy(source),
            "run_id": snapshot.name,
            "schema_version": SCHEMA,
            "status": "not_checked",
            "qc_state": "pending",
            "preview_only": True,
            "read_only": True,
            "is_ground_truth": False,
            "errors": [],
            "coverage": {},
            "source_fingerprints": {},
            "vision": {"timeline_status": "not_checked"},
            "capabilities": {
                "camera_pose": False,
                "world_fusion": False,
                "raw_comparison": False,
                "distance_statistics": False,
            },
        }
        if source.get("recording_id"):
            report["recording_id"] = source["recording_id"]
        clip = source.get("clip")
        if isinstance(clip, dict):
            for name in ("start_s", "end_s"):
                value = clip.get(name)
                if type(value) in (float, int) and math.isfinite(value):
                    report[name] = value
        return report

    def reports(self, snapshot):
        """列出绑定清单全部条目；此时不加载 NPZ，也不扫描媒体内容。"""
        with self.lock:
            active_path = self.root / "active-input.json"
            if not active_path.exists():
                return {}
            active = json.loads(active_path.read_text())
            if not isinstance(active, dict):
                raise ValueError("预览输入绑定必须是对象")
            if active.get("run_id") != Path(snapshot).name:
                return {}
            snapshot = self._bind(snapshot)
            return {sid: self._stub(snapshot, source) for sid, source in self._sources.items()}

    def _fingerprint(self, path):
        path = str(Path(path).resolve(strict=True))
        before = _signature(path)
        cached = self._fingerprints.get(path)
        if cached is not None and cached[0] == before:
            return copy.deepcopy(cached[1])
        value = {"path": path, "sha256": file_digest(path), "size_bytes": before[2], "mtime_ns": before[3]}
        if _signature(path) != before:
            raise ValueError("预览输入在指纹检查期间发生变化")
        self._fingerprints[path] = before, value
        return copy.deepcopy(value)

    def _verify_import(self, source, fingerprints):
        expected = [
            source.get("source_sha256"),
            (source.get("clip") or {}).get("source_fingerprint"),
            (source.get("precheck_admission") or {}).get("source_sha256"),
        ]
        if any(
            value is not None and (not _sha(value) or value != fingerprints["video_path"]["sha256"])
            for value in expected
        ):
            raise ValueError("预览原视频 SHA256 与登记来源不一致")
        imported = source.get("annotation_import")
        if imported is None:
            return
        if not isinstance(imported, dict) or not _sha(imported.get("export_provenance_sha256")):
            raise ValueError("标注导入缺少有效的来源摘要")
        raw_path = imported.get("export_provenance_path")
        if not isinstance(raw_path, str) or not raw_path or "://" in raw_path:
            raise ValueError("标注导入来源路径无效")
        proof = self._fingerprint(raw_path)
        if proof["sha256"] != imported["export_provenance_sha256"]:
            raise ValueError("标注导入来源文件已变化")
        provenance = json.loads(Path(raw_path).read_text())
        if provenance.get("input_fingerprints", {}).get("video_path") != fingerprints["video_path"]["sha256"]:
            raise ValueError("标注来源没有绑定当前视频")
        declared_clip = provenance.get("session", {}).get("clip")
        if source.get("clip") != declared_clip:
            raise ValueError("标注来源与预览片段不一致")
        outputs = provenance.get("hand_temporal", {}).get("output_sha256", {})
        for name, key in (("hands.npz", "hands_path"), ("hands_raw.npz", "raw_hands_path")):
            if name in outputs and (key == "hands_path" or key in fingerprints) and (
                key not in fingerprints or fingerprints[key]["sha256"] != outputs[name]
            ):
                raise ValueError("预览标注与已登记导出摘要不一致")

    def _load(self, snapshot, sid):
        snapshot = self._bind(snapshot)
        if sid not in self._sources:
            raise ValueError("当前预览清单中没有这条视频")
        if sid in self._clips:
            value = self._clips[sid]
            if any(_optional_signature(path) != signature for path, signature in value[0].items()):
                self._clips.pop(sid)
                raise ValueError("预览输入已变化，请重新加载")
            self._clips.move_to_end(sid)
            return value[1:]
        source = self._sources[sid]
        paths = [source[key] for key in INPUT_PATHS if source.get(key)]
        imported_path = (source.get("annotation_import") or {}).get("export_provenance_path")
        if imported_path:
            paths.append(imported_path)
        before = {path: _optional_signature(path) for path in paths}
        required = {"video_path", "hands_path", "timestamp_map_path"}
        fingerprints, optional_errors = {}, []
        available_source = dict(source)
        for key in INPUT_PATHS:
            if not source.get(key):
                continue
            try:
                fingerprints[key] = self._fingerprint(source[key])
            except (OSError, ValueError) as exc:
                if key in required:
                    raise
                available_source.pop(key, None)
                optional_errors.append({"capability": key, "message": f"{type(exc).__name__}: {exc}"})
        self._verify_import(source, fingerprints)
        track = load_hand_track(source["hands_path"])
        mapping = load_timestamp_map(source, track)
        clip = source.get("clip")
        if clip:
            if (
                not isinstance(clip, dict)
                or mapping is not None
                or clip.get("coordinate_scope") != "independent_clip"
                or type(clip.get("frame_start")) is not int
                or clip["frame_start"] < 0
                or type(clip.get("frame_end")) is not int
                or clip["frame_end"] - clip["frame_start"] != len(track.timestamps_s)
                or not len(track.timestamps_s)
                or clip.get("start_s") != float(track.timestamps_s[0])
                or type(clip.get("end_s")) not in (int, float)
                or not math.isfinite(clip["end_s"])
                or clip["end_s"] <= float(track.timestamps_s[-1])
            ):
                raise ValueError("预览片段或时间映射与原始标注不一致")
        frames = _PreviewFrames(track, available_source, mapping, self._config)
        report = self._stub(snapshot, source)
        report.update(
            source_fingerprints=fingerprints,
            start_s=frames[0]["timestamp_s"],
            end_s=frames[-1]["end_s"],
            scale_status=track.scale_status,
            scale_id=track.scale_id,
        )
        vision = report["vision"]
        vision.update(
            probe_scope="first_frame_only",
            image_frames=0,
            aligned_frames=0,
            flow_pairs=0,
            errors=[],
            timestamp_mapping={
                "kind": "explicit_source_preview_pts" if mapping is not None else "source_pts",
                "verified_by_full_video_scan": False,
            },
        )
        if mapping is not None:
            vision["timestamp_mapping"]["source_to_media_offset_s"] = float(
                mapping["source_timestamps_s"][0] - mapping["preview_timestamps_s"][0]
            )
        try:
            video = _probe_video(source["video_path"])
            calibration = (
                json.loads(Path(available_source["calibration_path"]).read_text())
                if available_source.get("calibration_path")
                else None
            )
            projection = _projection(calibration, video)
            vision.update(video=video, projection=projection)
            frames.projection = projection
            frames.video = video
        except Exception as exc:
            vision["projection"] = {"enabled": False, "notice": "预览投影不可用；未执行图像质检。"}
            vision["errors"].append(f"preview_projection_unavailable: {type(exc).__name__}: {exc}")
        report["geometry"] = frames.geometry
        report["geometry"].setdefault("errors", []).extend(optional_errors)
        if optional_errors:
            report["geometry"]["status"] = "partial"
        report["geometry"].update(preview_only=True)
        report["geometry"]["capabilities"]["distance_statistics"] = False
        report["capabilities"] = copy.deepcopy(report["geometry"]["capabilities"])
        report["coverage"] = {
            "coordinate_frames": len(frames),
            "image_frame_states": {"not_checked": len(frames)},
            "valid_hand_frames": int(track.valid.sum()),
            "inferred_hand_frames": int(track.inferred.sum()),
            "flow_checked_hand_pairs": 0,
            "unchecked_intervals": [],
            "full_timeline_scanned": False,
        }
        if any(_optional_signature(path) != signature for path, signature in before.items()):
            raise ValueError("预览输入在加载时发生变化")
        self._clips[sid] = before, report, frames
        while len(self._clips) > self.max_cached_clips:
            self._clips.popitem(last=False)
        return report, frames

    def report(self, snapshot, sid):
        with self.lock:
            return copy.deepcopy(self._load(snapshot, sid)[0])

    def frame_window(self, snapshot, sid, start, end, limit=2000):
        if (
            any(type(value) not in (int, float) or not math.isfinite(value) for value in (start, end))
            or end <= start
            or end - start > 30
            or type(limit) is not int
            or not 1 <= limit <= 2000
        ):
            raise ValueError("预览帧查询窗口须在 0 到 30 秒内，且限制为 1 到 2000 帧")
        with self.lock:
            frames = self._load(snapshot, sid)[1]
            first = bisect_left(frames.timestamps, start)
            last = bisect_left(frames.timestamps, end)
            selected = [frames[i] for i in range(first, min(last, first + limit))]
            return {"frames": selected, "truncated": last - first > limit}

    def exact_frame(self, snapshot, sid, *, index=None, timestamp=None):
        if (index is None) == (timestamp is None):
            raise ValueError("请选择帧号或时间")
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError("帧号无效")
        if timestamp is not None and (type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
            raise ValueError("时间必须为有限秒数")
        with self.lock:
            frames = self._load(snapshot, sid)[1]
            i = index if index is not None else bisect_right(frames.timestamps, timestamp) - 1
            if not 0 <= i < len(frames):
                raise ValueError("该时间或帧号没有标注帧")
            row = frames[i]
            if timestamp is not None and not row["timestamp_s"] <= timestamp < row["end_s"]:
                raise ValueError("时间超出可用帧范围")
            return copy.deepcopy(row)

    def statistics(self, snapshot):
        with self.lock:
            self._bind(snapshot)
            return {
                "status": "unavailable",
                "preview_only": True,
                "qc_state": "pending",
                "groups": [],
                "reason": "标注预览尚未完成后质检，不从质检数据库生成统计。",
            }
