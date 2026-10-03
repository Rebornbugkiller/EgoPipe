"""只供独立研究的本机粗任务字幕；不会改变几何任务或生产 caption。"""

from __future__ import annotations

import ipaddress
import math
import time
import urllib.request
from copy import deepcopy
from typing import Any, Callable
from urllib.parse import urlsplit

from .caption import VLLMCaptioner
from .contracts import digest
from .media import caption_windows, sample_frame_indices

WINDOW_S = 240.0
OVERLAP_S = 20.0
SAMPLE_FPS = 0.2
MAX_IMAGES = 64
MAX_TASK_S = 900.0


def validate_local_endpoint(value: str) -> str:
    """研究入口只发往本机 vLLM，不允许公网、内网其他机器或带凭据地址。"""
    if not isinstance(value, str):
        raise ValueError("粗 caption 服务地址必须是字符串")
    parsed = urlsplit(value)
    try:
        local = parsed.hostname == "localhost" or ipaddress.ip_address(parsed.hostname or "").is_loopback
        valid_port = parsed.port is None or 0 < parsed.port <= 65535
    except ValueError:
        local, valid_port = False, False
    if (parsed.scheme not in {"http", "https"} or not local or not valid_port
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("粗 caption 仅允许无凭据的 localhost/loopback HTTP(S) 服务地址")
    return value.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise ValueError("粗 caption 拒绝 HTTP 重定向，只调用配置的本机服务")


def coarse_windows(index: dict[str, Any], window_s: float = WINDOW_S) -> list[dict[str, Any]]:
    if isinstance(window_s, bool) or not isinstance(window_s, (int, float)) or not math.isfinite(window_s):
        raise ValueError("粗 caption 窗口必须是有限数值")
    if not OVERLAP_S < window_s <= WINDOW_S:
        raise ValueError("粗 caption 窗口必须大于 20 秒且不超过 240 秒")
    windows = caption_windows(index, window_s, OVERLAP_S, SAMPLE_FPS)
    if any(len(window["frame_indices"]) > MAX_IMAGES for window in windows):
        raise ValueError("粗 caption 每次最多 64 张图片")
    return windows


def merge_coarse_tasks(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """只连接跨窗口、同任务/物体且时间重叠的证据；空白区间不补造任务。"""
    candidates = []
    for row in windows:
        if row.get("status") != "succeeded":
            continue
        window = row["window"]
        for segment in row["response"]["segments"]:
            start, end = segment["start_s"], segment["end_s"]
            if not window["start_s"] <= start < end <= window["end_s"] + 1e-6:
                raise ValueError("粗任务区间超出来源窗口")
            candidates.append({"start_s": start, "end_s": end, "task": segment["action"],
                "object": segment["object"], "descriptions": [segment["caption"]],
                "source_window_ids": [window["window_id"]],
                "boundary_ambiguous": bool(segment.get("boundary_ambiguous")
                    or row["response"].get("boundary_ambiguous"))})
    merged: list[dict[str, Any]] = []
    for item in sorted(candidates, key=lambda value: (value["start_s"], value["end_s"], value["task"])):
        match = next((old for old in reversed(merged)
            if old["task"] == item["task"] and old["object"] == item["object"]
            and old["end_s"] >= item["start_s"] and old["start_s"] <= item["end_s"]
            and not set(old["source_window_ids"]).intersection(item["source_window_ids"])), None)
        if match is None:
            merged.append(deepcopy(item))
        else:
            match["start_s"] = min(match["start_s"], item["start_s"])
            match["end_s"] = max(match["end_s"], item["end_s"])
            match["source_window_ids"].extend(item["source_window_ids"])
            match["descriptions"] = list(dict.fromkeys(match["descriptions"] + item["descriptions"]))
            match["boundary_ambiguous"] |= item["boundary_ambiguous"]
    bounded = []
    for item in merged:
        left = item["start_s"]
        while left < item["end_s"]:
            right = min(left + MAX_TASK_S, item["end_s"])
            task = {**item, "start_s": left, "end_s": right,
                "coarse_interval_s": [item["start_s"], item["end_s"]],
                "split_for_duration_limit": item["end_s"] - item["start_s"] > MAX_TASK_S}
            task["task_id"] = "coarse-" + digest(task)[:24]
            bounded.append(task)
            left = right
    return sorted(bounded, key=lambda value: (value["start_s"], value["end_s"], value["task"]))


class CoarseCaptioner(VLLMCaptioner):
    """复用现有模型调用和严格响应校验，仅更改研究提示与稀疏采样。"""

    def __init__(self, config: dict[str, Any]):
        if not isinstance(config.get("model"), str) or not config["model"].strip():
            raise ValueError("粗 caption 必须显式填写当前本机服务的 model 名称")
        fixed = {"sample_fps": SAMPLE_FPS, "overlap_s": OVERLAP_S, "max_images": MAX_IMAGES,
                 "task_max_s": MAX_TASK_S, "review_enabled": False}
        for key, expected in fixed.items():
            if key in config and config[key] != expected:
                raise ValueError(f"粗 caption 的 {key} 固定为 {expected}")
        if config.get("api_key_env"):
            raise ValueError("粗 caption 研究入口不读取在线 API 密钥")
        cfg = {**config, **fixed, "base_url": validate_local_endpoint(
            config.get("base_url", "http://127.0.0.1:8000/v1"))}
        self.window_s = cfg.get("window_s", WINDOW_S)
        coarse_windows({"timestamps_s": [0.0], "end_s": 1.0, "duration_s": 1.0}, self.window_s)
        super().__init__(cfg)
        self.request_count = 0
        self.http_seconds = 0.0
        self.deadline_monotonic: float | None = None
        # 避免 HTTP_PROXY 或服务重定向把本机研究输入交给其他地址。
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _instruction(self, duration_s: float) -> str:
        return (
            "把第一视角视频按当前正在完成的粗任务分段，例如做饭、收拾桌面、维修物品。"
            "每张图约间隔 5 秒，只依据实际可见证据；不要推断两张图之间的细微动作。"
            "一个任务可含多个动作，只有任务目标明显变化才切分；每张图前有窗口相对秒数。"
            '只返回严格 JSON 对象：{"segments":[{"start_s":0,"end_s":1,'
            '"hand":"none","action":"粗任务名称","object":"主要对象或unknown",'
            '"caption":"可见任务的简短描述","confidence":0.5,"boundary_ambiguous":true}],'
            '"boundary_ambiguous":false}。action 填粗任务，hand 固定 none。'
            f"start_s/end_s 为本窗口相对秒数，范围 [0, {duration_s:.9f}]，开始必须早于结束。"
            "无法辨识任务或没有可见动作时返回空 segments，不为覆盖时间而编造任务。"
            "边界不清楚时标记 boundary_ambiguous=true；confidence 仅为模型自评。"
        )

    def _open_request(self, request, timeout_s):
        validate_local_endpoint(request.full_url)
        if self.deadline_monotonic is not None:
            timeout_s = min(timeout_s, self.deadline_monotonic - time.monotonic())
            if timeout_s <= 0:
                raise TimeoutError("粗 caption 已到截止时间，不再发起本机请求")
        self.request_count += 1
        started = time.perf_counter()
        try:
            return self._opener.open(request, timeout=timeout_s)
        finally:
            self.http_seconds += time.perf_counter() - started

    def _infer(self, request, start_s, end_s, sample_fps):
        if not 0 < end_s - start_s <= WINDOW_S or sample_fps != SAMPLE_FPS:
            raise ValueError("粗 caption 仅接受至多 240 秒窗口、0.2fps 采样")
        times = request.get("full_timestamps_s", request.get("video_index", {}).get("timestamps_s"))
        if times is None:
            raise ValueError("粗 caption 缺少完整源 PTS")
        if len(sample_frame_indices(times, start_s, end_s, sample_fps)) > MAX_IMAGES:
            raise ValueError("粗 caption 每次最多 64 张图片")
        return super()._infer(request, start_s, end_s, sample_fps)

    def research(self, request: dict[str, Any], *, seconds: float = 600,
                 on_window: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 14400:
            raise ValueError("粗 caption 研究预算必须大于 0 且不超过 4 小时")
        index = request["video_index"]
        windows = coarse_windows(index, self.window_s)
        started = time.perf_counter()
        self.deadline_monotonic = time.monotonic() + seconds
        initial_calls, initial_http = self.request_count, self.http_seconds
        rows, status = [], "complete"
        try:
            for window in windows:
                if time.monotonic() >= self.deadline_monotonic:
                    status = "deadline"
                    break
                began, calls = time.perf_counter(), self.request_count
                row = {"window": window}
                try:
                    response, indices = self._infer(request, window["start_s"], window["end_s"], SAMPLE_FPS)
                    row.update(status="succeeded", response=response, sampled_frame_indices=indices)
                except Exception as exc:
                    row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    status = "failed"
                row.update(wall_seconds=time.perf_counter() - began,
                           http_requests=self.request_count - calls)
                rows.append(row)
                if on_window is not None:
                    on_window(row)
                if status != "complete":
                    break  # 失败成本保留，不追加自动重试，也不影响任何几何入口。
        finally:
            self.deadline_monotonic = None
        return {"schema_version": "coarse_caption.research.v1", "status": status,
            "research_only": True, "time_reference": "source_pts_seconds", "model": self.model,
            "model_revision": self.config.get("model_revision"),
            "geometry_dependency": False, "usable_for_automatic_filtering": False,
            "settings": {"window_s": self.window_s, "overlap_s": OVERLAP_S,
                         "sample_fps": SAMPLE_FPS, "max_images": MAX_IMAGES, "task_max_s": MAX_TASK_S},
            "windows": rows, "planned_windows": len(windows), "unstarted_windows": len(windows) - len(rows),
            "tasks": merge_coarse_tasks(rows), "wall_seconds": time.perf_counter() - started,
            "added_caption_requests": self.request_count - initial_calls,
            "http_open_seconds": self.http_seconds - initial_http,
            "added_caption_window_seconds": sum(row["wall_seconds"] for row in rows),
            "complete_labeled_video_hours": 0,
            "note": "稀疏粗任务仅作候选；空输出不是静止证明。新增调用、失败和耗时单列，不计完整产能。"}
