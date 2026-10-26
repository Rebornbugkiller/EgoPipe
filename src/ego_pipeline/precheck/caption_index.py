"""从登记派发账本生成 Caption 只读索引，不创建或改写标注结果。"""

from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing
from html import escape

JOB_KEY = re.compile(r"[0-9a-f]{64}")


def _text(value):
    return escape(str(value), quote=True)


def _union_duration(intervals):
    end = None
    total = 0.0
    for lo, hi in sorted(intervals):
        if end is None or lo >= end:
            total += hi - lo
        elif hi > end:
            total += hi - end
        end = hi if end is None else max(end, hi)
    return total


def render_caption_index(view) -> str:
    """只列完成且证明有效的 Caption；无效记录保留原因，不当作无数据。"""
    verified, invalid = [], []
    sources = {}
    ledger_error = None
    try:
        with closing(view._connect()) as db:
            keys = [
                row[0]
                for row in db.execute(
                    "SELECT job_key FROM jobs WHERE route=? AND state=? ORDER BY updated DESC, job_key",
                    ("caption", "complete"),
                )
            ]
    except (OSError, ValueError, sqlite3.Error) as exc:
        keys = []
        ledger_error = str(exc)

    for key in keys:
        try:
            if not isinstance(key, str) or not JOB_KEY.fullmatch(key):
                raise ValueError("账本中的作业编号无效，不能生成结果链接")
            job = view.job(key)
            if job["job_key"] != key or job["route"] != "caption" or job["state"] != "complete":
                raise ValueError("登记任务的身份、用途或完成状态已变化")
            entry = job["entry"]
            lo, hi = entry["start_s"], entry["end_s"]
            if (
                any(type(value) not in {int, float} or not math.isfinite(value) for value in (lo, hi))
                or hi <= lo
                or not math.isfinite(hi - lo)
            ):
                raise ValueError("登记的原始 PTS 区间无效")
            source_sha = entry["source_sha256"]
            if not isinstance(source_sha, str) or not JOB_KEY.fullmatch(source_sha):
                raise ValueError("登记的原片指纹无效")
            source_id = entry.get("source_session_id") or entry.get("source_id") or source_sha
            if not isinstance(source_id, str):
                raise ValueError("登记的来源编号无效")
            # Delegates receipt, annotation-root and exact original-interval checks to DispatchView.
            view.caption(job)
            verified.append((key, source_id, lo, hi))
            sources.setdefault((source_sha, source_id), []).append((lo, hi))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            invalid.append((key, str(exc)))

    duration = math.fsum(_union_duration(intervals) for intervals in sources.values())
    summary = (
        '<dl class="summary" aria-label="Caption 结果汇总">'
        f'<div><dt>已核验任务数</dt><dd id="verified-count">{len(verified)}</dd></div>'
        f'<div><dt>去重原片数</dt><dd id="source-count">{len(sources)}</dd></div>'
        f'<div><dt>已标区间并集时长</dt><dd id="duration-seconds">{duration:.3f} 秒</dd></div></dl>'
    )
    if verified:
        rows = "".join(
            '<tr><td class="source">' + _text(source_id) + '</td><td class="pts">'
            + f"{lo:.3f} – {hi:.3f} 秒</td><td><code>" + _text(key) + "</code></td>"
            + f'<td><a href="/dispatch/jobs/{key}/caption/">查看 Caption</a></td></tr>'
            for key, source_id, lo, hi in verified
        )
        results = (
            '<div class="table-scroll"><table><caption>已完成并核验的 Caption 任务</caption>'
            '<thead><tr><th scope="col">来源</th><th scope="col">原始 PTS 区间</th>'
            '<th scope="col">任务编号</th><th scope="col">结果</th></tr></thead>'
            '<tbody>' + rows + '</tbody></table></div>'
        )
    elif invalid:
        results = '<p class="notice">有登记为已完成的 Caption 任务，但当前均未通过结果核验，不能提供播放链接。</p>'
    elif ledger_error is None:
        results = '<p class="notice">当前派发账本中还没有已完成的 Caption 结果。</p>'
    else:
        results = ""
    if ledger_error is not None:
        results += '<section class="errors" role="alert"><h2>派发账本读取失败</h2><p>'
        results += _text(ledger_error) + '</p></section>'
    if invalid:
        results += '<section class="errors"><h2>待处理：结果核验失败（' + str(len(invalid)) + '）</h2>'
        results += '<p>这些记录未计入上方汇总；请核对登记回执和结果文件。</p><ul>'
        results += "".join('<li><code>' + _text(key) + '</code><p>' + _text(reason) + '</p></li>'
                           for key, reason in invalid)
        results += '</ul></section>'
    return '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Caption 标注结果</title><style>
:root{font-family:system-ui,sans-serif;color:#203047;background:#f5f7fb;line-height:1.6}
body{max-width:1200px;margin:0 auto;padding:24px}h1{margin:0;font-size:25px}h2{font-size:18px}
.intro,.hint{color:#56677a}.summary{display:flex;flex-wrap:wrap;gap:16px;margin:24px 0}
.summary div{background:white;border:1px solid #dde4ed;border-radius:10px;padding:14px 20px;min-width:140px}
dt{font-size:14px;color:#56677a}dd{font-size:24px;font-weight:650;margin:4px 0 0}
.table-scroll{overflow:auto;background:white;border:1px solid #dde4ed;border-radius:10px}
table{border-collapse:collapse;width:100%;text-align:left}caption{text-align:left;padding:14px;font-weight:650}
th,td{padding:12px;border-top:1px solid #e5eaf0;vertical-align:top}th{background:#edf2f8}
code{font-size:12px;overflow-wrap:anywhere}.source{overflow-wrap:anywhere}.pts{white-space:nowrap}
a{color:#155eb1;white-space:nowrap}.notice,.errors{padding:16px;background:white;border:1px solid #dde4ed;
border-radius:10px}.errors{margin-top:24px;border-color:#e5be80}.errors li+li{margin-top:16px}
.errors p{overflow-wrap:anywhere}.hint{font-size:14px}@media(max-width:600px){body{padding:14px}}
</style></head><body><h1>Caption 标注结果 · 只读</h1>
<p class="intro">按更新时间从新到旧展示派发账本中已完成的任务。同一原片的不同标注区间分别保留，可逐项查看。</p>
<p class="hint">这里只查看已有标注，不会启动任务或修改结果。任务完成和结果核验不代表标注后质量合格。</p>
''' + summary + '''<p class="hint">时间使用原始视频的 PTS。汇总按原片指纹和来源编号去重，同源重叠区间只计一次。</p>
''' + results + '</body></html>'
