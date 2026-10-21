"""本地 OpenAI-compatible 视频推理接口；无 GPU/torch 依赖。"""
from __future__ import annotations

import json
import math
import os
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path

from .settings import validate_settings


class CaptionError(ValueError):
    def __init__(self, message, *, raw_response=None, kind="invalid_output"):
        super().__init__(message)
        self.raw_response = raw_response
        self.kind = kind


class CaptionServiceError(CaptionError):
    pass


def parse_response(text, duration_s):
    """只接受最终 JSON；格式合格不意味着语义准确。"""
    if not isinstance(text, str) or not text.strip():
        raise CaptionError("模型没有返回标注正文", raw_response=text)
    clean = text.strip()
    if clean.startswith("<think>") and "</think>" in clean:
        clean = clean.split("</think>", 1)[1].strip()
    if clean.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
        if not match:
            raise CaptionError("模型 Markdown JSON 围栏不完整", raw_response=text)
        clean = match.group(1)
    try:
        payload = json.loads(clean, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, TypeError) as exc:
        raise CaptionError("模型正文不是有效 JSON", raw_response=text) from exc
    if isinstance(payload, list):
        segments, links = payload, []
    elif isinstance(payload, dict) and not set(payload) - {"segments", "links"} and "segments" in payload:
        segments, links = payload["segments"], payload.get("links", [])
    else:
        raise CaptionError("模型 JSON 需要动作数组或 segments/links 对象", raw_response=text)
    if not isinstance(segments, list) or len(segments) > 10000:
        raise CaptionError("segments 必须为有界数组", raw_response=text)
    normalized = []
    for segment in segments:
        if (not isinstance(segment, dict) or not {"start", "end", "caption"} <= set(segment)
                or set(segment) - {"start", "end", "caption", "uncertain", "continues_before", "continues_after"}):
            raise CaptionError("动作段字段不符合 schema", raw_response=text)
        start, end = segment["start"], segment["end"]
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in (start, end)):
            raise CaptionError("动作时间必须是有限秒数", raw_response=text)
        if not 0 <= start < end <= duration_s + 1e-6:
            raise CaptionError("动作时间越界或起止顺序错误", raw_response=text)
        caption = segment["caption"]
        if (not isinstance(caption, str) or not caption.strip() or len(caption) > 10000
                or not re.search(r"[A-Za-z]{2,}", caption) or re.search(r"[\u3400-\u9fff]", caption)):
            raise CaptionError("动作描述必须为非空英文", raw_response=text)
        flags = {}
        for flag in ("uncertain", "continues_before", "continues_after"):
            value = segment.get(flag, False)
            if type(value) is not bool:
                raise CaptionError(f"{flag} 必须为布尔值", raw_response=text)
            flags[flag] = value
        normalized.append({"start": float(start), "end": min(float(end), float(duration_s)),
                           "caption": caption.strip(), **flags})
    if not isinstance(links, list) or len(links) > 10000:
        raise CaptionError("links 必须为有界数组", raw_response=text)
    seen = set()
    for link in links:
        if not isinstance(link, dict) or set(link) != {"left_id", "right_id", "same_action"}:
            raise CaptionError("跨窗 links 字段不符合 schema", raw_response=text)
        ids = link["left_id"], link["right_id"]
        if any(not isinstance(value, str) or not value or len(value) > 128 for value in ids) or ids[0] == ids[1]:
            raise CaptionError("links 需要不同的动作编号", raw_response=text)
        if link["same_action"] is not None and type(link["same_action"]) is not bool:
            raise CaptionError("links.same_action 必须为 true/false/null", raw_response=text)
        pair = frozenset(ids)
        if pair in seen:
            raise CaptionError("links 包含重复动作对", raw_response=text)
        seen.add(pair)
    return {"segments": normalized, "links": links, "parsed": payload}


class CaptionClient:
    def __init__(self, settings):
        self.settings = validate_settings(settings)
        self.model = self.settings["model"]
        if not self.model["runtime_revision"]:
            raise ValueError("运行 Caption 前必须填写 model.runtime_revision，固定实际推理环境")
        self._verified = False

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.model["api_key_env"]:
            credential = os.environ.get(self.model["api_key_env"])
            if not credential:
                raise ValueError("配置的模型鉴权环境变量未设置")
            headers["Authorization"] = "Bearer " + credential
        return headers

    def _verify_model(self):
        if self._verified:
            return
        request = urllib.request.Request(self.model["base_url"].rstrip("/") + "/models",
                                         headers=self._headers(), method="GET")
        raw = None
        try:
            with urllib.request.urlopen(request, timeout=self.model["timeout_s"]) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("models 响应过大")
            metadata = json.loads(raw)
            if self.model["id"] not in [item["id"] for item in metadata["data"]]:
                raise CaptionServiceError("模型服务名称与配置不匹配，拒绝串用其他模型", raw_response=metadata,
                                          kind="model_mismatch")
        except CaptionServiceError:
            raise
        except urllib.error.HTTPError as exc:
            body = exc.read(1024 * 1024).decode("utf-8", errors="replace")
            raise CaptionServiceError(f"查询模型身份 HTTP {exc.code}", raw_response=body,
                                      kind="http_error") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise CaptionServiceError("查询模型服务超时", kind="timeout") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise CaptionServiceError("无法查询模型服务身份", kind="network") from exc
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise CaptionServiceError("模型服务身份响应无效", raw_response=raw.decode(
                "utf-8", errors="replace") if raw else None, kind="model_metadata") from exc
        self._verified = True

    def generate(self, proxy_path, *, duration_s, instructions):
        path = Path(proxy_path).resolve()
        if not path.is_file() or not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("模型输入需要有效的代理视频和持续时间")
        self._verify_model()
        text = (f"The supplied video has an effective duration of {duration_s:.9f} seconds. "
                "Report times relative to the beginning of this video. Do not output events beyond its effective "
                "duration, and do not infer hidden operations. Return JSON only, without reasoning.\n" + instructions)
        payload = {"model": self.model["id"], "messages": [
            {"role": "system", "content": "You annotate visible manipulation actions in English."},
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": path.as_uri()}},
                {"type": "text", "text": text}]}],
            "temperature": self.model["temperature"], "max_tokens": self.model["max_tokens"],
            "seed": self.model["seed"], "stream": False,
            "media_io_kwargs": {"video": {"num_frames": -1, "fps": -1}},
            "mm_processor_kwargs": {"do_sample_frames": False},
            **self.settings["inference_params"]}
        request = urllib.request.Request(self.model["base_url"].rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload, allow_nan=False).encode(), headers=self._headers(),
                                         method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.model["timeout_s"]) as response:
                raw = response.read(32 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as exc:
            raw = exc.read(1024 * 1024).decode("utf-8", errors="replace")
            raise CaptionServiceError(f"模型服务 HTTP {exc.code}", raw_response=raw, kind="http_error") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise CaptionServiceError("模型服务请求超时", kind="timeout") from exc
        except (urllib.error.URLError, OSError) as exc:
            kind = "timeout" if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)) else "network"
            raise CaptionServiceError("模型服务连接失败", kind=kind) from exc
        if len(raw) > 32 * 1024 * 1024:
            raise CaptionServiceError("模型响应超过 32 MiB", kind="response_too_large")
        try:
            response = json.loads(raw)
            if response.get("model", self.model["id"]) != self.model["id"]:
                raise CaptionServiceError("模型响应名称与配置不匹配", raw_response=response, kind="model_mismatch")
            choice = response["choices"][0]
            if choice.get("finish_reason") not in (None, "stop"):
                raise CaptionError("模型输出被截断或未正常结束", raw_response=response)
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "\n".join(block["text"] for block in content if block.get("type") == "text")
            parsed = parse_response(content, duration_s)
        except CaptionError as exc:
            exc.raw_response = response
            raise
        except (ValueError, TypeError, KeyError, IndexError, UnicodeDecodeError, AttributeError) as exc:
            raise CaptionError("模型服务未返回有效的 Chat Completion", raw_response=raw.decode(
                "utf-8", errors="replace")) from exc
        return {"raw_response": response, "text": content, **parsed, "usage": response.get("usage", {})}
