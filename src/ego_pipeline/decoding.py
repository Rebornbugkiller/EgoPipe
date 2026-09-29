"""有界解码线程候选；默认不改变 FFmpeg 的线程策略。"""

from __future__ import annotations

from typing import Any


def validate_decoder_threads(value: Any) -> int:
    """0 保留旧方式，1–4 显式限制帧/切片解码线程。"""
    if type(value) is not int or not 0 <= value <= 4:
        raise ValueError("decoder_threads 必须是 0–4 的整数；0 保留旧解码方式")
    return value


def configure_decoder(stream: Any, threads: int = 0) -> None:
    """复用旧 decode-candidate 的 AUTO 策略，显式限线程而非自动占满 CPU。"""
    threads = validate_decoder_threads(threads)
    if threads:
        # 必须在首帧解码/seek 前设置。AUTO 允许帧间并行，但仍输出展示顺序。
        stream.codec_context.thread_count = threads
        stream.thread_type = "AUTO"
