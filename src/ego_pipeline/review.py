"""生成没有外部依赖的本地标注回放页；只保存抽样坐标，不复制视频像素。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import av
import numpy as np

from .geometry import GeometryError, load_camera_track, load_hand_track, scales_compatible


def _json(path: str | Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"JSON 不允许非有限数值：{value}")

    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise TypeError("输入 JSON 必须是对象")
    return value


def _sample_indices(timestamps: np.ndarray) -> list[int]:
    """只减少回放数据，保留原始帧号和 PTS；间隔至少为 0.1 秒。"""
    indices = []
    last = -math.inf
    for index, timestamp in enumerate(timestamps):
        if timestamp >= last + 0.1 - 1e-9:
            indices.append(index)
            last = timestamp
    return indices


def _probe_video(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("回放源没有视频流")
        stream = container.streams.video[0]
        frame = next(container.decode(stream), None)
        if frame is None or frame.pts is None or frame.time_base is None:
            raise ValueError("回放源没有可解码且带 PTS 的首帧")
        rotation = stream.metadata.get("rotate", "0")
        has_display_matrix = any("DISPLAYMATRIX" in str(item.type) for item in frame.side_data)
        return {
            "width": frame.width,
            "height": frame.height,
            "first_pts_s": float(frame.pts * frame.time_base),
            "fps": float(stream.average_rate) if stream.average_rate else None,
            "rotation": str(rotation),
            "has_display_matrix": has_display_matrix,
        }


def _projection(calibration: dict[str, Any] | None, video: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"enabled": False, "notice": "没有内参；可以播放视频并检查状态，暂不叠加关节。"}
    if calibration is None:
        return result
    camera = calibration.get("camera")
    if not isinstance(camera, dict):
        raise TypeError("calibration 必须包含 camera 对象")
    names = ("width", "height", "fx", "fy", "cx", "cy")
    try:
        values = np.asarray([camera[key] for key in names], dtype=float)
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError("calibration.camera 缺少有限数值的 width,height,fx,fy,cx,cy") from error
    if not np.isfinite(values).all() or np.any(values[:4] <= 0):
        raise ValueError("标定尺寸和焦距必须为有限正数")
    result["intrinsics"] = dict(zip(names, values.tolist(), strict=True))
    result["source"] = str(calibration.get("source", "unknown"))
    if values[0] != video["width"] or values[1] != video["height"]:
        result["notice"] = "标定分辨率与源视频不一致，已关闭关节叠加；请先检查缩放、裁切和内参。"
        return result
    distortion = np.asarray(camera.get("distortion", []), dtype=float)
    if distortion.ndim != 1 or not np.isfinite(distortion).all():
        raise ValueError("distortion 必须是一维有限数值数组")
    model = camera.get("distortion_model", "none")
    allowed = {"none", "pinhole", "opencv", "brown_conrady", "radial_tangential"}
    if model not in allowed or np.any(distortion != 0):
        result["notice"] = "源视频存在畸变或非针孔投影，已关闭关节叠加；请提供校正后的视频和对应针孔内参。"
        return result
    if video["rotation"] not in {"0", "0.0"} or video["has_display_matrix"]:
        result["notice"] = "视频带旋转显示元数据，已关闭关节叠加；请先显式旋转画面并同步更新内参。"
        return result
    result.update(enabled=True, notice="针孔投影已启用。绿色是左手，蓝色是右手；虚线表示补全结果。")
    return result


def _project_joints(joints: np.ndarray, valid: np.ndarray, projection: dict[str, Any]) -> list[Any]:
    result: list[Any] = [[None] * 21 for _ in range(2)]
    if not projection["enabled"]:
        return result
    intrinsic = projection["intrinsics"]
    for hand in range(2):
        if not valid[hand]:
            continue
        for joint, point in enumerate(joints[hand]):
            x, y, z = point
            if not np.isfinite(point).all() or z <= 1e-8:
                continue
            u = intrinsic["fx"] * x / z + intrinsic["cx"]
            v = intrinsic["fy"] * y / z + intrinsic["cy"]
            if math.isfinite(u) and math.isfinite(v):
                result[hand][joint] = [round(float(u), 3), round(float(v), 3)]
    return result


def _caption_data(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"segments": [], "tasks": []}
    content = _json(path)
    if content.get("time_reference") != "source_pts_seconds":
        raise ValueError("caption 必须声明 time_reference=source_pts_seconds，避免错轴同步")
    segments = content.get("segments")
    if not isinstance(segments, list):
        raise TypeError("caption 必须包含 segments 数组")
    result = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise TypeError("caption 片段必须是对象")
        start, end = segment.get("start_s"), segment.get("end_s")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start >= end
        ):
            raise ValueError("caption 起止时间必须是有限数值且递增")
        if not isinstance(segment.get("caption"), str):
            raise TypeError("caption 内容必须是字符串")
        for name in ("caption_zh", "caption_en", "task_id", "skill"):
            if name in segment and not isinstance(segment[name], str):
                raise TypeError(f"{name} 必须是字符串")
        if "caption_zh" in segment and segment["caption"] != segment["caption_zh"]:
            raise ValueError("caption 必须与 caption_zh 一致")
        # 来源区间、裁切记录和动作 ID 也是回放质检的依据，不能在这里丢掉。
        result.append(dict(segment))
    tasks = content.get("tasks", [])
    if not isinstance(tasks, list) or any(not isinstance(task, dict) for task in tasks):
        raise TypeError("tasks 必须是对象数组")
    for task in tasks:
        start, end = task.get("start_s"), task.get("end_s")
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end) or start >= end):
            raise ValueError("任务起止时间必须是有限数值且递增")
        if not all(isinstance(task.get(name), str) for name in ("task_id", "task_zh", "task_en")):
            raise TypeError("任务必须包含字符串 task_id、task_zh 和 task_en")
    return {**content, "segments": sorted(result, key=lambda segment: (segment["start_s"], segment["end_s"])),
            "tasks": tasks}


def _captions(path: str | Path | None) -> list[dict[str, Any]]:
    """保留旧调用接口；几何叠加和纯字幕回放共用同一份原始字段。"""
    return _caption_data(path)["segments"]


def _caption_review_fields(content: dict[str, Any]) -> dict[str, Any]:
    return {
        "captions": content["segments"],
        "tasks": content.get("tasks", []),
        "task_description_zh": content.get("task_description_zh", ""),
        "task_description_en": content.get("task_description_en", ""),
        "caption_metadata": {key: value for key, value in content.items() if key != "segments"},
    }


def create_review(
    video_path: str | Path,
    camera_path: str | Path,
    hands_path: str | Path,
    calibration_path: str | Path | None,
    captions_path: str | Path | None,
    output_dir: str | Path,
    synthetic: bool = False,
    clip: dict[str, Any] | None = None,
) -> str:
    """返回 index.html 的绝对路径；目录可由 python -m http.server 提供回放。"""
    source = Path(video_path).expanduser().resolve(strict=True)
    camera = load_camera_track(camera_path)
    hands = load_hand_track(hands_path)
    if not len(camera.timestamps_s):
        raise GeometryError("空轨迹无法生成回放")
    if not np.array_equal(camera.timestamps_s, hands.timestamps_s):
        raise GeometryError("回放的相机和手必须使用精确相同的时间轴")
    video = _probe_video(source)
    if clip is not None:
        if (clip.get("coordinate_scope") != "independent_clip"
                or clip.get("frame_end", 0) - clip.get("frame_start", 0) != len(camera.timestamps_s)
                or clip.get("start_s") != float(camera.timestamps_s[0])
                or clip.get("end_s", 0) <= camera.timestamps_s[-1]
                or camera.timestamps_s[0] < video["first_pts_s"]):
            raise GeometryError("虚拟片段来源与轨迹时间轴不一致")
    elif abs(camera.timestamps_s[0] - video["first_pts_s"]) > 1e-9:
        raise GeometryError("轨迹首帧 PTS 与源视频不一致，拒绝猜测回放偏移")
    calibration = _json(calibration_path) if calibration_path is not None else None
    projection = _projection(calibration, video)
    captions = _caption_data(captions_path)
    frames = []
    for index in _sample_indices(camera.timestamps_s):
        frames.append(
            {
                "frame_index": index,
                "source_frame_index": index + (clip["frame_start"] if clip else 0),
                "timestamp_s": float(camera.timestamps_s[index]),
                "camera_valid": bool(camera.valid[index]),
                "hand_valid": hands.valid[index].tolist(),
                "hand_inferred": hands.inferred[index].tolist(),
                "segment_id": int(camera.segment_ids[index]),
                "camera_position": camera.positions[index].tolist() if camera.valid[index] else None,
                "projected_joints": _project_joints(
                    hands.joints_camera[index], hands.valid[index], projection
                ),
            }
        )
    result = {
        "schema_version": "ego.review.v1",
        "synthetic": bool(synthetic),
        "video_name": source.name,
        "video": video,
        "source_start_s": float(camera.timestamps_s[0]),
        "video_start_s": video["first_pts_s"],
        "clip": clip,
        "source_end_s": float(camera.timestamps_s[-1]),
        "original_frame_count": len(camera.timestamps_s),
        "review_max_fps": 10,
        "projection": projection,
        "camera_scale": {"status": camera.scale_status, "id": camera.scale_id},
        "hand_scale": {"status": hands.scale_status, "id": hands.scale_id},
        "world_fusion_allowed": scales_compatible(camera, hands),
        "frames": frames,
        **_caption_review_fields(captions),
    }
    return _write_review(source, output_dir, result)


def create_caption_review(
    video_path: str | Path,
    captions_path: str | Path,
    output_dir: str | Path,
    *,
    video_index: dict[str, Any] | None = None,
) -> str:
    """仅凭源视频与字幕生成回放，不要求相机、手部或标定产物。"""
    from .media import index_video

    source = Path(video_path).expanduser().resolve(strict=True)
    index = index_video(source) if video_index is None else video_index
    video = _probe_video(source)
    timestamps = np.asarray(index.get("timestamps_s", []), dtype=float)
    if (Path(index.get("video_path", "")).expanduser().resolve() != source
            or timestamps.ndim != 1 or not len(timestamps) or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
            or index.get("frame_count") != len(timestamps)
            or index.get("start_s") != timestamps[0] or timestamps[0] != video["first_pts_s"]
            or index.get("width") != video["width"] or index.get("height") != video["height"]):
        raise ValueError("字幕回放索引与源视频路径、尺寸或 PTS 不一致")
    end_s = index.get("end_s")
    if (isinstance(end_s, bool) or not isinstance(end_s, (int, float))
            or not math.isfinite(end_s) or end_s <= timestamps[-1]):
        raise ValueError("字幕回放索引的结束时间必须覆盖末帧")
    captions = _caption_data(captions_path)
    result = {
        "schema_version": "ego.review.v1",
        "caption_only": True,
        "synthetic": False,
        "video_name": source.name,
        "video": video,
        "source_start_s": index["start_s"],
        "video_start_s": video["first_pts_s"],
        "source_end_s": index["end_s"],
        "clip": None,
        "original_frame_count": index["frame_count"],
        "review_max_fps": None,
        "projection": {"enabled": False, "notice": "纯字幕回放：按视频原始时间戳同步任务与动作。"},
        "frames": [],
        **_caption_review_fields(captions),
    }
    return _write_review(source, output_dir, result)


def _write_review(source: Path, output_dir: str | Path, result: dict[str, Any]) -> str:
    # 在写文件前严格序列化，保证失败时不会留下含 NaN 的半成品页面。
    serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    link = destination / "source.mp4"
    if link.is_symlink():
        if link.resolve() != source:
            link.unlink()
            link.symlink_to(source)
    elif link.exists():
        raise FileExistsError(f"回放目录已有非符号链接的 source.mp4，拒绝覆盖：{link}")
    else:
        link.symlink_to(source)
    for name, content in (("review.json", serialized), ("index.html", _HTML)):
        target = destination / name
        temporary = destination / ("." + name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
    return str(destination / "index.html")


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'">
<title>Ego 标注回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111822;color:#e8eef5;font:15px/1.6 system-ui,sans-serif}
main{max-width:1320px;margin:auto;padding:24px}h1{font-size:24px;margin:0 0 6px}p{margin:6px 0}
.muted{color:#aebdcd}.warning{background:#553916;color:#fff1cf;border:1px solid #c39243;padding:12px;border-radius:8px;margin:12px 0}
.synthetic{background:#722a42;color:white;font-weight:700;font-size:18px;padding:14px;border-radius:8px;margin:12px 0}
.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(270px,1fr);gap:18px}.panel{background:#1b2735;padding:16px;border-radius:10px}
.stage{position:relative;width:100%;background:#05080c}.stage video{display:block;width:100%;height:auto}.stage canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
button,input,select{font:inherit}select{background:#111822;color:#fff;border:1px solid #52677b;padding:4px}button{border:0;border-radius:6px;padding:7px 14px;background:#327da8;color:white;cursor:pointer}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}input[type=range]{width:100%;accent-color:#6ad0af}
input[type=number]{width:86px;background:#111822;color:#fff;border:1px solid #52677b;padding:4px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,monospace;background:#111822;padding:12px;border-radius:6px}
#caption{font-size:19px;white-space:pre-wrap;overflow-wrap:anywhere;min-height:70px}#task,#summary{white-space:pre-wrap;overflow-wrap:anywhere}.left{color:#6ae0ad}.right{color:#72b4ff}
label{display:inline-flex;align-items:center;gap:6px}.legend{margin:8px 0}small{color:#aebdcd}
@media(max-width:850px){.layout{grid-template-columns:1fr}main{padding:14px}}
</style>
</head>
<body><main>
<h1>Ego 标注回放</h1><p id="name" class="muted">正在加载回放数据…</p>
<div id="synthetic" class="synthetic" hidden>合成工程样例 · 这是人为构造的演示数据，不是模型预测结果。</div>
<div id="notice" class="warning" role="status"></div>
<div class="layout"><section class="panel">
<div class="stage"><video id="video" preload="metadata" src="./source.mp4" playsinline></video><canvas id="overlay"></canvas></div>
<div class="controls"><button id="play" type="button">播放</button><button id="previous" type="button">上一采样帧</button><button id="next" type="button">下一采样帧</button>
<label id="show-label"><input id="show" type="checkbox" checked>叠加关节</label></div>
<input id="seek" type="range" min="0" max="1" step="0.001" value="0" aria-label="视频时间">
<p id="time" class="muted"></p><p id="legend" class="legend"><span class="left">● 左手</span>　<span class="right">● 右手</span>　虚线：补全结果</p>
<small id="sampling"></small>
<div class="controls"><label>显示同步微调（秒）<input id="offset" type="number" value="0" step="0.033333"></label></div>
<small>默认把视频播放的 0 秒对应到源首帧 PTS。若浏览器处理视频起始偏移有差异，可手动微调；不会修改标注。</small>
</section><aside class="panel">
<div class="controls"><label>字幕语言<select id="language"><option value="zh">中文</option><option value="en">英文</option><option value="both">双语</option></select></label></div>
<p class="muted">任务摘要</p><p id="summary"></p>
<p class="muted">当前任务</p><p id="task"></p>
<p class="muted">当前动作</p><p id="caption">当前没有动作 caption。</p><pre id="status"></pre>
<div id="geometry-info">
<p class="muted">尺度与来源</p><pre id="scales"></pre>
<small>叠加图用于检查投影和时序。画面看起来对齐，不代表 3D 尺度已通过验证。</small>
</div>
</aside></div>
</main>
<script>
'use strict';
const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), context = canvas.getContext('2d');
let data = null, frameIndex = 0;
const edges = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const scaleNames = {relative:'相对单位',metric_estimated:'模型估计米制',metric_calibrated:'标定米制'};
function offset(){ const value = Number($('offset').value); return Number.isFinite(value) ? value : 0; }
function sourceTime(){ return video.currentTime + data.video_start_s + offset(); }
function closest(time){
  const frames = data.frames; let lo = 0, hi = frames.length - 1;
  while(lo < hi){ const mid = (lo + hi) >> 1; if(frames[mid].timestamp_s < time) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(frames[lo-1].timestamp_s-time) <= Math.abs(frames[lo].timestamp_s-time) ? lo-1 : lo;
}
function statusText(valid, inferred){ return valid ? (inferred ? '有效 · 补全' : '有效 · 观测') : '无效'; }
function languageText(zh, en){
  const mode = $('language')?.value || 'zh';
  if(mode === 'en') return en || '尚无英文标注';
  if(mode === 'both') return [zh || '尚无中文标注', en || '尚无英文标注'].join('\n');
  return zh || '尚无中文标注';
}
function displayRange(item){ return `${(item.start_s-data.video_start_s).toFixed(3)}–${(item.end_s-data.video_start_s).toFixed(3)} 秒`; }
function drawCaptions(time){
  const segments = data.captions.filter(item => item.start_s <= time && time < item.end_s);
  const tasks = (data.tasks || []).filter(item => item.start_s <= time && time < item.end_s);
  if($('summary')) $('summary').textContent=languageText(data.task_description_zh, data.task_description_en);
  if($('task')) $('task').textContent=tasks.length ? tasks.map(item => `${item.task_id} · ${displayRange(item)}\n${languageText(item.task_zh,item.task_en)}`).join('\n\n') : '当前没有任务标注。';
  $('caption').textContent = segments.length ? segments.map(item => {
    const metadata=[item.task_id ? `任务：${item.task_id}` : '',item.skill ? `技能：${item.skill}` : ''].filter(Boolean).join(' · ');
    return `${languageText(item.caption_zh || item.caption,item.caption_en)}\n[${displayRange(item)}]${metadata ? '\n'+metadata : ''}`;
  }).join('\n\n') : '当前没有动作 caption。';
}
function draw(){
  if(!data) return;
  const time = sourceTime();
  drawCaptions(time);
  if(data.caption_only){
    $('seek').value = String(video.currentTime);
    $('time').textContent = `播放 ${video.currentTime.toFixed(3)} 秒 · 源 PTS ${time.toFixed(6)} 秒`;
    $('status').textContent = '纯字幕回放 · 时间区间包含开始、不包含结束。';
    return;
  }
  frameIndex = closest(time); const frame = data.frames[frameIndex];
  const stale = Math.abs(frame.timestamp_s-time) > 0.11;
  context.clearRect(0,0,canvas.width,canvas.height);
  if(data.projection.enabled && $('show').checked && !stale){
    for(let hand=0; hand<2; hand++){
      if(!frame.hand_valid[hand]) continue;
      const points = frame.projected_joints[hand];
      context.strokeStyle = hand===0 ? '#6ae0ad' : '#72b4ff'; context.fillStyle = context.strokeStyle;
      context.lineWidth = Math.max(2, canvas.width/480); context.setLineDash(frame.hand_inferred[hand] ? [9,6] : []);
      for(const [a,b] of edges){ if(!points[a] || !points[b]) continue; context.beginPath(); context.moveTo(...points[a]); context.lineTo(...points[b]); context.stroke(); }
      context.setLineDash([]);
      for(const point of points){ if(!point) continue; context.beginPath(); context.arc(point[0],point[1],Math.max(2.5,canvas.width/400),0,2*Math.PI); context.fill(); }
    }
  }
  $('seek').value = String(video.currentTime);
  $('time').textContent = `播放 ${video.currentTime.toFixed(3)} 秒 · 源 PTS ${time.toFixed(6)} 秒 · 标注帧 ${frame.frame_index} / PTS ${frame.timestamp_s.toFixed(6)} 秒`;
  $('status').textContent = `相机：${frame.camera_valid ? '有效' : '无效'}\n左手：${statusText(frame.hand_valid[0],frame.hand_inferred[0])}\n右手：${statusText(frame.hand_valid[1],frame.hand_inferred[1])}\n轨迹段：${frame.segment_id}\n${stale ? '当前时刻无邻近采样标注，已隐藏叠加' : '回放采样偏差：'+(frame.timestamp_s-time).toFixed(3)+' 秒'}`;
}
function seekFrame(step){ if(!data || !data.frames.length) return; video.pause(); const i = Math.max(0,Math.min(data.frames.length-1,frameIndex+step)); video.currentTime = Math.max(0,data.frames[i].timestamp_s-data.video_start_s-offset()); draw(); }
$('play').addEventListener('click',()=> { if(video.paused) video.play().catch(error => {$('notice').textContent='播放失败：'+error.message;}); else video.pause(); });
$('previous').addEventListener('click',()=>seekFrame(-1)); $('next').addEventListener('click',()=>seekFrame(1));
$('seek').addEventListener('input',()=> { video.currentTime=Number($('seek').value); draw(); });
$('offset').addEventListener('input',draw); $('show').addEventListener('change',draw);
$('language')?.addEventListener('change',draw);
function clipBounds(){
  if(!data) return;
  $('seek').min=String(data.source_start_s-data.video_start_s);
  $('seek').max=String((data.clip ? data.clip.end_s : data.source_end_s)-data.video_start_s);
  video.currentTime=data.source_start_s-data.video_start_s;
}
video.addEventListener('loadedmetadata',()=> { clipBounds(); draw(); });
video.addEventListener('timeupdate',()=> { if(data && data.clip && sourceTime() >= data.clip.end_s) video.pause(); });
for(const event of ['timeupdate','seeked','pause']) video.addEventListener(event,draw);
video.addEventListener('play',()=>{$('play').textContent='暂停';}); video.addEventListener('pause',()=>{$('play').textContent='播放';});
video.addEventListener('error',()=>{$('notice').textContent='浏览器无法播放源视频。请检查 MP4 编码是否受支持，以及 source.mp4 符号链接是否可读取。';});
function animate(){ if(!video.paused) draw(); requestAnimationFrame(animate); } requestAnimationFrame(animate);
fetch('./review.json').then(response => {if(!response.ok) throw new Error('HTTP '+response.status); return response.json();}).then(value => {
  data=value; canvas.width=data.video.width; canvas.height=data.video.height;
  $('name').textContent=data.video_name; $('synthetic').hidden=!data.synthetic;
  $('notice').textContent=data.projection.notice+(data.clip ? ' 本片使用独立局部坐标，不与相邻片段连续。' : '');
  if(data.caption_only){
    for(const id of ['previous','next','show-label','legend','geometry-info']) if($(id)) $(id).hidden=true;
    $('sampling').textContent=`源视频共 ${data.original_frame_count} 帧，字幕保持原始 PTS；不加载几何结果。`;
  }else{
    $('sampling').textContent=`仅回放标注抽样至不超过 ${data.review_max_fps}fps，共 ${data.frames.length} 个采样帧；原始 ${data.original_frame_count} 帧的导出时间轴保持不变。`;
    const describe = item => `${scaleNames[item.status] || item.status}\n共同尺度标识：${item.id || '无'}`;
    $('scales').textContent=`相机：${describe(data.camera_scale)}\n\n手部：${describe(data.hand_scale)}\n\n内参来源：${data.projection.source || '无'}\n世界系融合：${data.world_fusion_allowed ? '尺度契约允许' : '禁止，未建立共同尺度'}`;
  }
  if(Number.isFinite(video.duration)) clipBounds(); draw();
}).catch(error => {$('notice').textContent='无法加载回放数据：'+error.message+'。请在本目录运行 python -m http.server，并用 http://127.0.0.1:8000/ 打开。';});
</script></body></html>
"""
