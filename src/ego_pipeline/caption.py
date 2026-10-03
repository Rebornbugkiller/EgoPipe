"""通过本地 vLLM 生成动作片段，并保留抽帧与复核记录。"""

from __future__ import annotations

import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import Any

import av

from .decoding import validate_decoder_threads
from .media import caption_windows, iter_frames, sample_frame_indices

__all__ = ["VLLMCaptioner", "caption_windows", "merge_captions", "parse_caption_response"]


class CaptionServiceUnavailable(ValueError):
    """本轮已无法恢复服务；保持永久失败，外层不重复花窗口重试额度。"""


def _http_error_details(exc: Exception) -> dict[str, Any]:
    """只读一次有限长度的服务错误正文，供算子和成本记录共同保存。"""
    if not isinstance(exc, urllib.error.HTTPError):
        return {}
    saved = getattr(exc, "_caption_http_error_details", None)
    if saved is not None:
        return dict(saved)
    details: dict[str, Any] = {"http_status": exc.code}
    try:
        body = exc.read(65537)
        details.update(http_error_body=body[:65536].decode("utf-8", errors="replace"),
                       http_error_body_truncated=len(body) > 65536)
    except Exception as read_error:
        # 诊断读取失败不能遮住最初的 HTTP 状态和失败原因。
        details["http_error_body_read_error"] = type(read_error).__name__
    finally:
        try:
            exc.close()
        except Exception:
            pass
    exc._caption_http_error_details = details
    return dict(details)


def _wait_service_ready(timeout_s: float) -> float:
    """恢复时暂停当前 HTTP 窗口，返回剩余请求预算；未启用就绪门时保持原行为。"""
    state_path = os.environ.get("EGO_CAPTION_GATE_STATE")
    if not state_path:
        return timeout_s
    expected_round = os.environ.get("EGO_CAPTION_GATE_ROUND_ID")
    try:
        round_deadline = float(os.environ["EGO_CAPTION_GATE_DEADLINE"])
    except (KeyError, ValueError) as exc:
        raise CaptionServiceUnavailable("caption 就绪门缺少有效的本轮截止时间") from exc
    if not expected_round or not Path(state_path).is_absolute() or not math.isfinite(round_deadline):
        raise CaptionServiceUnavailable("caption 就绪门缺少有效的本轮身份或绝对状态路径")
    request_deadline = time.monotonic() + timeout_s
    last_unknown = "状态尚未可用"
    while True:
        until_round = round_deadline - time.time()
        if until_round <= 0:
            raise CaptionServiceUnavailable("caption 已到本轮截止时间")
        remaining = min(until_round, request_deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError(f"等待 caption 服务就绪超过本次请求预算：{last_unknown}")
        try:
            state = json.loads(Path(state_path).read_text())
            if not isinstance(state, dict):
                raise ValueError("状态不是 JSON 对象")
            if state.get("round_id") != expected_round or state.get("caption_gate_deadline") != round_deadline:
                last_unknown = "状态属于其他轮次或截止时间不匹配"
            elif state.get("caption_recovery_status") in {"exhausted", "cleanup_blocked", "deadline"}:
                raise CaptionServiceUnavailable(f"caption 服务无法继续恢复：{state['caption_recovery_status']}")
            elif state.get("status") in {"finished", "error", "interrupted", "deadline", "caption_unavailable"}:
                raise CaptionServiceUnavailable("caption 所属轮次已经结束")
            elif state.get("status") not in {"starting", "running"}:
                last_unknown = "状态尚未证明本轮正在运行"
            else:
                status = state.get("caption_recovery_status")
                generations = state.get("caption_generations")
                if (status == "ready" and isinstance(generations, list) and generations
                        and isinstance(generations[-1], dict) and generations[-1].get("status") == "ready"):
                    # 文件读取也占请求预算；到时的 ready 不能让新 HTTP 请求越过截止。
                    until_round = round_deadline - time.time()
                    if until_round <= 0:
                        raise CaptionServiceUnavailable("caption 已到本轮截止时间")
                    remaining = min(until_round, request_deadline - time.monotonic())
                    if remaining > 0:
                        return remaining
                last_unknown = "服务正在恢复" if status == "starting" else "状态尚未证明服务就绪"
        except CaptionServiceUnavailable:
            raise
        except (OSError, ValueError, TypeError) as exc:
            last_unknown = f"状态暂不可读：{type(exc).__name__}"
        remaining = min(round_deadline - time.time(), request_deadline - time.monotonic())
        if remaining > 0:
            time.sleep(min(0.25, remaining))


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值")
    return float(value)


def _load_json(text: str) -> Any:
    def invalid_constant(value: str) -> None:
        raise ValueError(f"JSON 中不允许 {value}")

    return json.loads(text, parse_constant=invalid_constant)


def parse_caption_response(text: str, start_s: float, end_s: float) -> dict[str, Any]:
    """只接受 JSON；模型时间为窗口相对秒数，产物时间转换成源 PTS。"""
    data = _load_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise TypeError("caption 响应必须是包含 segments 数组的 JSON 对象")
    ambiguous = data.get("boundary_ambiguous", False)
    if not isinstance(ambiguous, bool):
        raise TypeError("boundary_ambiguous 必须是布尔值")
    result = []
    for segment in data["segments"]:
        if not isinstance(segment, dict):
            raise TypeError("segment 必须是 JSON 对象")
        left = _number(segment.get("start_s"), "start_s")
        right = _number(segment.get("end_s"), "end_s")
        if not 0 <= left < right <= end_s - start_s + 1e-6:
            raise ValueError("caption 时间不在当前窗口内，或开始时间不早于结束时间")
        hand = segment.get("hand")
        if hand not in {"left", "right", "both", "none"}:
            raise ValueError("hand 必须是 left/right/both/none")
        for key in ("action", "object", "caption"):
            if not isinstance(segment.get(key), str) or not segment[key].strip():
                raise ValueError(f"caption 的 {key} 必须是非空字符串（未知物体用 unknown）")
        normalized = {key: segment[key].strip() for key in ("action", "object", "caption")}
        normalized.update({"start_s": start_s + left, "end_s": min(end_s, start_s + right), "hand": hand})
        if "confidence" in segment:
            confidence = _number(segment["confidence"], "confidence")
            if not 0 <= confidence <= 1:
                raise ValueError("confidence 必须在 0 到 1 之间，仅为模型自评值")
            normalized["confidence"] = confidence
        if "boundary_ambiguous" in segment:
            if not isinstance(segment["boundary_ambiguous"], bool):
                raise ValueError("片段 boundary_ambiguous 必须是布尔值")
            normalized["boundary_ambiguous"] = segment["boundary_ambiguous"]
        result.append(normalized)
    return {
        "schema_version": "0.1.0",
        "time_reference": "source_pts_seconds",
        "segments": sorted(result, key=lambda row: (row["start_s"], row["end_s"], row["hand"])),
        "boundary_ambiguous": ambiguous,
    }


def _jpeg_data_url(rgb: Any, max_image_edge: int) -> str:
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    ratio = min(1.0, max_image_edge / max(frame.width, frame.height))
    width = max(2, int(frame.width * ratio) // 2 * 2)
    height = max(2, int(frame.height * ratio) // 2 * 2)
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height = width, height
    codec.pix_fmt = "yuvj420p"
    frame = frame.reformat(width=width, height=height, format="yuvj420p")
    packets = list(codec.encode(frame)) + list(codec.encode(None))
    return (
        "data:image/jpeg;base64," + base64.b64encode(b"".join(bytes(packet) for packet in packets)).decode()
    )


class VLLMCaptioner:
    """一个实例复用配置；HTTP 服务负责模型常驻，网络错误由外层任务重试。"""

    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.decoder_threads = validate_decoder_threads(self.config.get("decoder_threads", 0))
        self.model = self.config.get("model", "Qwen/Qwen3.5-9B")
        self.base_url = self.config.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url 必须是 HTTP(S) 地址")
        self.timeout = _number(self.config.get("timeout_s", 180), "timeout_s")
        self.sample_fps = _number(self.config.get("sample_fps", 2), "sample_fps")
        self.threshold = _number(
            self.config.get("review_confidence_threshold", 0.5), "review_confidence_threshold"
        )
        self.review_window_s = _number(self.config.get("review_window_s", 6), "review_window_s")
        self.max_image_edge = int(self.config.get("max_image_edge", 768))
        if self.timeout <= 0 or self.sample_fps <= 0 or self.review_window_s <= 0:
            raise ValueError("timeout_s、sample_fps 和 review_window_s 必须为正数")
        if not 0 <= self.threshold <= 1 or self.max_image_edge < 2:
            raise ValueError("复核阈值或图像尺寸无效")

    def _instruction(self, duration_s: float) -> str:
        return (
            "按时间描述第一视角视频中的可见动作，禁止编造被遮挡动作。每张图前有窗口相对秒数。"
            '只返回严格 JSON 对象：{"segments":[{"start_s":0,"end_s":1,'
            '"hand":"right","action":"拿起","object":"杯子",'
            '"caption":"右手拿起杯子","confidence":0.8,"boundary_ambiguous":false}],'
            '"boundary_ambiguous":false}。start_s/end_s 是本窗口相对秒数，'
            f"范围为 [0, {duration_s:.9f}]，开始必须早于结束。"
            "hand 只允许 left/right/both/none；不确定物体写 unknown；无可辨识动作返回空 segments。"
            "动作变化才切分，同一只手可以连续多次执行同名动作，保留它们各自时间。"
            "confidence 只是自评，不是统计置信概率；不确定动作边界时 boundary_ambiguous=true。"
        )

    def _open_request(self, request: urllib.request.Request, timeout_s: float):
        return urllib.request.urlopen(request, timeout=timeout_s)

    def _infer(
        self,
        request: dict[str, Any],
        start_s: float,
        end_s: float,
        sample_fps: float,
    ) -> tuple[dict[str, Any], list[int]]:
        timestamps = request.get("full_timestamps_s")
        if timestamps is None:
            timestamps = request.get("video_index", {}).get("timestamps_s")
        if timestamps is None:
            raise ValueError("caption 请求需要 full_timestamps_s 或 video_index 完整时间轴")
        indices = sample_frame_indices(timestamps, start_s, end_s, sample_fps)
        if not indices:
            raise ValueError("caption 窗口内没有可采样帧")
        instruction = self._instruction(end_s - start_s)
        content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        # 仅采用冻结配置；请求不能覆盖。默认不新增调用参数，保留旧入口/测试兼容。
        decode_options = {"decoder_threads": self.decoder_threads} if self.decoder_threads else {}
        for idx, timestamp, rgb in iter_frames(
            request["video_path"],
            indices[0],
            indices[-1] + 1,
            timestamps_s=timestamps,
            selected_indices=indices,
            **decode_options,
        ):
            content.append({"type": "text", "text": f"窗口相对时间 {timestamp - start_s:.9f} 秒"})
            content.append(
                {"type": "image_url", "image_url": {"url": _jpeg_data_url(rgb, self.max_image_edge)}}
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": int(self.config.get("max_tokens", 2048)),
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Content-Type": "application/json"}
        key_env = self.config.get("api_key_env")
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise ValueError(f"配置的 API key 环境变量未设置：{key_env}")
            headers["Authorization"] = f"Bearer {key}"
        http_request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, allow_nan=False).encode(),
            headers=headers,
            method="POST",
        )
        # 就绪门只等待，不在这里重试 HTTP；错误仍交给算子共享的有限重试额度。
        with self._open_request(http_request, _wait_service_ready(self.timeout)) as response:
            body = _load_json(response.read().decode("utf-8"))
        try:
            choice = body["choices"][0]
            if choice.get("finish_reason") not in (None, "stop"):
                raise ValueError(f"caption 响应未完整结束：{choice.get('finish_reason')}")
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("caption message.content 必须是文本 JSON")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("vLLM 响应缺少 choices[0].message.content") from exc
        return parse_caption_response(text, start_s, end_s), indices

    def run(self, request: dict[str, Any]) -> dict[str, str]:
        window = request["window"]
        start_s, end_s = (
            _number(window["start_s"], "window.start_s"),
            _number(window["end_s"], "window.end_s"),
        )
        if start_s >= end_s:
            raise ValueError("caption 窗口开始必须早于结束")
        index = request.get("video_index")
        if index and (
            start_s < index["timestamps_s"][0]
            or end_s > index.get("end_s", index["timestamps_s"][0] + index["duration_s"]) + 1e-6
        ):
            raise ValueError("caption 窗口超出视频时间轴")
        initial, sampled = self._infer(request, start_s, end_s, self.sample_fps)
        segments = deepcopy(initial["segments"])
        uncertain = [
            s for s in segments if s.get("boundary_ambiguous") or s.get("confidence", 1) < self.threshold
        ]
        review: dict[str, Any] = {"performed": False, "confidence_is_model_self_report": True}
        needs_review = bool(uncertain or initial["boundary_ambiguous"])
        if needs_review and self.config.get("review_enabled", True):
            if uncertain:
                chosen = min(uncertain, key=lambda s: s.get("confidence", 1))
                center = (chosen["start_s"] + chosen["end_s"]) / 2
            else:
                internal_boundaries = [s["end_s"] for s in segments if start_s < s["end_s"] < end_s]
                center = internal_boundaries[0] if internal_boundaries else (start_s + end_s) / 2
            review_start = max(start_s, center - self.review_window_s / 2)
            review_end = min(end_s, review_start + self.review_window_s)
            review_start = max(start_s, review_end - self.review_window_s)
            corrected, review_indices = self._infer(request, review_start, review_end, 8)
            # 局部复核只替换本区间；原片段跨边界时保留区间外的部分。
            retained = []
            for segment in segments:
                if segment["end_s"] <= review_start or segment["start_s"] >= review_end:
                    retained.append(segment)
                    continue
                if segment["start_s"] < review_start:
                    retained.append({**segment, "end_s": review_start, "clipped_by_review": True})
                if segment["end_s"] > review_end:
                    retained.append({**segment, "start_s": review_end, "clipped_by_review": True})
            segments = retained + [{**s, "locally_reviewed": True} for s in corrected["segments"]]
            review = {
                "performed": True,
                "start_s": review_start,
                "end_s": review_end,
                "sample_fps": 8,
                "frame_indices": review_indices,
                "confidence_is_model_self_report": True,
                "boundary_ambiguous": corrected["boundary_ambiguous"],
                "remaining_uncertain": corrected["boundary_ambiguous"]
                or any(
                    s.get("boundary_ambiguous") or s.get("confidence", 1) < self.threshold for s in segments
                ),
            }
        source = {
            "window_id": str(window["window_id"]),
            "start_s": start_s,
            "end_s": end_s,
            "model": self.model,
        }
        for segment in segments:
            segment["sources"] = [source]
        result = {
            "schema_version": "0.1.0",
            "time_reference": "source_pts_seconds",
            "model": self.model,
            "window": window,
            "sampled_frame_indices": sampled,
            "initial_response": initial,
            "review": review,
            "needs_review": needs_review,
            "segments": sorted(segments, key=lambda s: (s["start_s"], s["end_s"], s["hand"])),
        }
        output = Path(request["output_dir"]).resolve()
        output.mkdir(parents=True, exist_ok=True)
        destination = output / "captions.json"
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        return {"captions": str(destination)}


def merge_captions(paths: list[str | Path], output_path: str | Path, *, source_id: str | None = None) -> str:
    """只合并跨窗口、同主体语义且时间 IoU >= 0.7 的重复片段。"""
    documents = [_load_json(Path(path).read_text(encoding="utf-8")) for path in paths]
    if any(isinstance(value, dict) and value.get("schema_version") == "embodied.caption.v2"
           for value in documents):
        from .embodied_caption import CAPTION_SCHEMA, _write, merge_embodied_documents

        if any(not isinstance(value, dict) or value.get("schema_version") != CAPTION_SCHEMA
               for value in documents):
            raise ValueError("不能混合合并旧版和具身双语 caption")
        # 新版使用任务内重叠中点归属；子集允许不完整，供几何片段再做投影。
        return _write(Path(output_path), merge_embodied_documents(documents))
    candidates: list[dict[str, Any]] = []
    windows = []
    for path in paths:
        data = _load_json(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise TypeError("caption 文件必须包含 segments 数组")
        if data.get("time_reference") != "source_pts_seconds":
            raise ValueError("合并 caption 时必须显式声明 source_pts_seconds 时间轴")
        window = data.get("window", {})
        windows.append({"path": str(Path(path).resolve()), "window": window, "review": data.get("review")})
        for raw in data["segments"]:
            segment = deepcopy(raw)
            if source_id is not None:
                from .contracts import digest
                segment["source_action_ids"] = [digest({"source_id": source_id,
                    "window": {k: window[k] for k in ("start_s", "end_s") if k in window},
                    **{k: raw[k] for k in ("start_s", "end_s", "hand", "action", "object", "caption")}})]
            start = _number(segment.get("start_s"), "start_s")
            end = _number(segment.get("end_s"), "end_s")
            if start >= end:
                raise ValueError("caption 时间区间无效")
            # 复用严格语义校验，只把绝对时间临时转换为零起点。
            parse_caption_response(
                json.dumps({"segments": [{**segment, "start_s": 0, "end_s": end - start}]}), start, end
            )
            if window and not (window["start_s"] <= start < end <= window["end_s"] + 1e-6):
                raise ValueError("caption 片段超出来源窗口")
            segment["sources"] = segment.get("sources") or [{"path": str(Path(path).resolve()), **window}]
            candidates.append(segment)
    merged: list[dict[str, Any]] = []
    for segment in sorted(candidates, key=lambda s: (s["start_s"], s["end_s"], s["hand"])):
        found = None
        for other in reversed(merged):
            if any(other[key] != segment[key] for key in ("hand", "action", "object")):
                continue
            identities = {json.dumps(s, sort_keys=True) for s in other["sources"]}
            if any(json.dumps(s, sort_keys=True) in identities for s in segment["sources"]):
                continue
            overlap = min(other["end_s"], segment["end_s"]) - max(other["start_s"], segment["start_s"])
            union = max(other["end_s"], segment["end_s"]) - min(other["start_s"], segment["start_s"])
            if overlap > 0 and overlap / union >= 0.7:
                found = other
                break
        if found is None:
            merged.append(segment)
        else:
            found["start_s"] = min(found["start_s"], segment["start_s"])
            found["end_s"] = max(found["end_s"], segment["end_s"])
            found["sources"].extend(segment["sources"])
            if source_id is not None:
                found["source_action_ids"] = sorted(set(found["source_action_ids"] + segment["source_action_ids"]))
            if found["caption"] != segment["caption"]:
                found.setdefault("alternative_captions", []).append(segment["caption"])
    result = {
        "schema_version": "0.1.0",
        "time_reference": "source_pts_seconds",
        "windows": windows,
        "merge_policy": "cross_window_same_hand_action_object_temporal_iou_ge_0.7",
        "segments": sorted(merged, key=lambda s: (s["start_s"], s["end_s"], s["hand"])),
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return str(destination)
