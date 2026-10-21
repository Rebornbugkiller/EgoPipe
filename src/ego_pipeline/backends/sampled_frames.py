"""用已索引的原 PTS 独立定位采样帧，复用原解码器及严格时间校验。"""

from __future__ import annotations

from .common import BackendError, iter_video_frames, timeline


def iter_sampled_video_frames(request, selected, *, decoder_threads=0, decoder_flush_on_close=False):
    if type(decoder_flush_on_close) is not bool:
        raise BackendError("decoder_flush_on_close 必须是布尔值")
    times, start, end = timeline(request)
    indices = sorted(selected)
    if any(type(index) is not int or not start <= index < end for index in indices):
        raise BackendError("稀疏定位帧号必须在当前已索引区间内")
    if len(set(indices)) != len(indices):
        raise BackendError("稀疏定位不能重复采样帧")
    for index in indices:
        sample = dict(request)
        sample.update(frame_start=index, frame_end=index + 1,
                      timestamps_s=[float(times[index - start])])
        kwargs = {"decoder_flush_on_close": decoder_flush_on_close}
        if decoder_threads:
            kwargs["decoder_threads"] = decoder_threads
        frames = iter(iter_video_frames(sample, **kwargs))
        try:
            value = next(frames, None)
            if value is None or value[0] != index or next(frames, None) is not None:
                raise BackendError("稀疏定位必须恰好返回指定源 PTS 的一帧")
            yield value
        finally:
            if hasattr(frames, "close"):
                frames.close()
