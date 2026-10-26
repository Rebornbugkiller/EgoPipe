/* Handpose 回放：只读已有标注，窗口数值不承担质量裁决。 */
const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const QC_BASE = '/hand-qc';
const initialParams = new URLSearchParams(location.search);
let activeRun = initialParams.get('run'), batch = null, report = null, frames = [], current = null;
let generation = 0, seekRequest = 0, syncRequest = 0, windowRequest = 0, windowPromise = null, pendingWindow = null;
let windowStart = -Infinity, windowEnd = -Infinity, pinnedFrame = null, scene = null, tableKey = null;
let windowController = null, windowMetric = null, lastInspectorAt = -Infinity;
let playbackIntent = false, mediaBuffering = false, resumeEpoch = 0;
let detailFrame = null, detailPending = null, detailEpoch = 0;
let histogramRows = [], histogramEdges = [];
const pendingGets = new Set();
const parents = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];
const colors = ['#42b8ff', '#ff6a62'];
const metricNames = {
  wrist_residual: '腕短时残差', finger_residual: '手指短时残差', rotation_residual_deg: '旋转残差',
  flow_residual: '投影与光流残差', flow_observed_motion: '光流位移', flow_projected_motion: '投影位移',
  bone_length: '骨段长度', bone_ratio: '骨段／掌长比例', bone_change: '骨长变化',
  bone_ratio_change: '骨段比例变化', joint_bend_deg: '关节弯曲', boundary_displacement: '断段重现位移',
  camera_left: '相机→左腕距离', camera_right: '相机→右腕距离', left_right: '双腕距离',
  wrist_speed: '腕速度', wrist_acceleration: '腕加速度', wrist_angular_speed_deg_s: '腕旋转速度',
  wrist_world_speed: '腕世界坐标速度', camera_speed: '相机速度', camera_acceleration: '相机加速度',
  camera_angular_speed_deg_s: '相机旋转速度',
};
const coordinateMetrics = ['wrist_residual', 'finger_residual', 'flow_residual', 'rotation_residual_deg',
  'bone_length', 'bone_ratio', 'bone_change', 'bone_ratio_change', 'joint_bend_deg',
  'flow_observed_motion', 'flow_projected_motion', 'boundary_displacement'];
const geometryMetrics = ['camera_left', 'camera_right', 'left_right', 'wrist_speed', 'wrist_acceleration',
  'wrist_angular_speed_deg_s', 'wrist_world_speed', 'camera_speed', 'camera_acceleration', 'camera_angular_speed_deg_s'];
const states = {complete:'计算完成', partial:'部分完成', failed:'计算失败', checked:'已计算',
  not_checked:'未计算', in_frame:'投影在画面内', outside_image:'投影在画面外',
  annotation_missing:'没有有效标注', nonprojectable:'无法投影', flow_unavailable:'光流不可计算',
  projection_unavailable:'投影不可计算', timeline_unavailable:'时间轴未对齐', check_failed:'计算失败'};
const stateName = value => states[value] || value || '未提供';
const text = (id, value) => { $(id).textContent = value; };
const finite = value => typeof value === 'number' && Number.isFinite(value);
const fmt = (value, digits = 4) => finite(value) ? value.toFixed(digits) : '—';
function scaleUnit(scale) { return scale?.unit === 'relative_unit' || scale?.status === 'relative' ? '相对单位' : scale?.unit === 'm' ? 'm' : scale?.unit || '单位未提供'; }
function handScale() { return $('variant').value === 'raw' ? report?.geometry?.raw_hand_scale : report?.geometry?.hand_scale; }
function geometryOf(frame) { return $('variant').value === 'raw' ? frame?.geometry?.raw : frame?.geometry; }
function origin() { return report?.vision?.timestamp_mapping?.source_to_media_offset_s || 0; }
function timeNow() { return video.currentTime + origin(); }
function scoped(url) {
  const value = new URL(url, location.origin);
  if (activeRun) value.searchParams.set('run', activeRun);
  return QC_BASE + value.pathname + value.search;
}
async function api(url, controller = new AbortController()) {
  pendingGets.add(controller);
  try {
    const response = await fetch(scoped(url), {signal: controller.signal});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || `请求失败（${response.status}）`);
    return result;
  } finally { pendingGets.delete(controller); }
}
function safe(fn) { return (...args) => Promise.resolve(fn(...args)).catch(error => { if (error.name !== 'AbortError') text('notice', error.message); }); }
function option(target, value, label) { const o = document.createElement('option'); o.value = value; o.textContent = label; target.append(o); }
function metadata() { return {geometry: report?.geometry || {}, projection: report?.vision?.projection, frames}; }
function updateUrl(frame = null) {
  if (!batch) return;
  const query = new URLSearchParams({run: activeRun, id: $('source').value});
  if (frame) query.set('frame', frame.frame_index);
  history.replaceState(null, '', `${QC_BASE}/review?${query}`);
  if (parent !== window) parent.postMessage({type:'qc-context', view:'review', run:activeRun, source_id:$('source').value, sources:batch.sources.length}, location.origin);
}
function navigation() {
  const source = $('source'), total = source.options.length, index = source.selectedIndex;
  text('sourcePosition', `第 ${index < 0 ? 0 : index + 1} / ${total} 条`);
  source.disabled = !total;
  $('prevSource').disabled = index <= 0;
  $('nextSource').disabled = index < 0 || index >= total - 1;
}
function clearPicture() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const original = $('originalFrame'); original.getContext('2d').clearRect(0, 0, original.width, original.height);
}
function draw(frame, forceInspector = false) {
  current = frame;
  const width = video.videoWidth || report?.vision?.video?.width || 640;
  const height = video.videoHeight || report?.vision?.video?.height || 360;
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  $('stage').style.aspectRatio = `${width}/${height}`;
  $('originalStage').style.aspectRatio = `${width}/${height}`;
  ctx.clearRect(0, 0, width, height);
  const original = $('originalFrame');
  if (original.width !== width || original.height !== height) { original.width = width; original.height = height; }
  const picture = video.paused && pinnedFrame && $('still').style.display === 'block' ? $('still') : video;
  try { original.getContext('2d').drawImage(picture, 0, 0, width, height); } catch (_) { /* 等待原视频或精确帧解码。 */ }
  scene?.update(frame, metadata());
  if (!frame) {
    tableKey = null;
    text('frameInfo', '当前时间没有对齐的标注；未观测区间不补帧。');
    text('cameraPose', '当前时间没有对齐的相机标注'); text('frameDistances', ''); text('rotationMatrix', ''); text('valueContext', '当前时间未观测');
    $('values').replaceChildren(); $('metricCards').replaceChildren();
    $('prev').disabled = true; $('next').disabled = true; chart();
    return;
  }
  if ($('showPred').checked) for (const [h, hand] of frame.hands.entries()) {
    const points = hand.projected;
    if (!Array.isArray(points)) continue;
    ctx.strokeStyle = colors[h]; ctx.fillStyle = colors[h]; ctx.lineWidth = Math.max(2, width / 600);
    ctx.setLineDash(hand.inferred ? [7, 5] : []);
    for (let j = 0; j < points.length; j++) {
      const point = points[j]; if (!Array.isArray(point) || !point.every(finite)) continue;
      const previous = points[parents[j]];
      if (Array.isArray(previous) && previous.every(finite)) { ctx.beginPath(); ctx.moveTo(...point); ctx.lineTo(...previous); ctx.stroke(); }
      ctx.beginPath(); ctx.arc(...point, Math.max(2, width / 500), 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.setLineDash([]);
  // 骨架跟随每个解码帧；数值表和窗口曲线只需低频刷新，暂停时立即显示完整原帧数值。
  const now = Date.now();
  if (!forceInspector && !video.paused && now - lastInspectorAt < 160) return;
  lastInspectorAt = now;
  text('frameInfo', `源帧 ${frame.source_frame_index} · 原 PTS ${fmt(frame.timestamp_s, 6)} 秒 · 标注帧 ${frame.frame_index} · ${stateName(frame.image_status)}`);
  $('frameIndex').value = frame.frame_index;
  $('jumpTime').value = fmt(frame.timestamp_s, 6);
  $('prev').disabled = frame.frame_index <= 0;
  const frameCount = report?.coverage?.coordinate_frames ?? report?.geometry?.frame_count;
  $('next').disabled = finite(frameCount) && frame.frame_index >= frameCount - 1;
  const detailed = detailFrame?.frame_index === frame.frame_index ? detailFrame : frame;
  pose(frame); values(detailed); chart();
  if (video.paused && !mediaBuffering && frame._playbackOnly && detailed !== detailFrame) safe(() => loadFrameDetails(frame))();
}
async function loadFrameDetails(frame) {
  if (!report || !frame || detailFrame?.frame_index === frame.frame_index) return;
  const gen = generation, sid = report.source_id, epoch = detailEpoch, request = seekRequest;
  if (detailPending?.generation === gen && detailPending.source_id === sid && detailPending.frame_index === frame.frame_index && detailPending.epoch === epoch && detailPending.request === request) return detailPending.promise;
  const promise = (async () => {
    const row = await api(`/api/frame?id=${encodeURIComponent(sid)}&frame=${frame.frame_index}`);
    if (gen !== generation || epoch !== detailEpoch || request !== seekRequest || !video.paused || mediaBuffering || current?.frame_index !== frame.frame_index) return;
    detailFrame = row; tableKey = null; draw(row, true);
  })();
  const pending = {generation:gen, source_id:sid, frame_index:frame.frame_index, epoch, request, promise};
  detailPending = pending;
  try { await promise; } finally { if (detailPending === pending) detailPending = null; }
}
function pose(frame) {
  const camera = frame.geometry?.camera, g = geometryOf(frame), unit = scaleUnit(handScale());
  text('cameraPose', camera?.valid
    ? `相机位置（${scaleUnit(report?.geometry?.camera_scale)}） ${camera.position?.map(v => fmt(v)).join(' / ')}\n旋转 xyz（度） ${camera.euler_xyz_deg?.map(v => fmt(v, 2)).join(' / ') || '未提供'} · 坐标段 ${camera.segment_id ?? '未提供'}`
    : '当前帧未提供有效相机位姿');
  text('frameDistances', `相机→左腕 ${fmt(g?.distances?.camera_left)} ${unit}\n相机→右腕 ${fmt(g?.distances?.camera_right)} ${unit} · 双腕 ${fmt(g?.distances?.left_right)} ${unit}`);
  text('rotationMatrix', camera?.rotation ? camera.rotation.map(row => row.map(v => fmt(v, 6)).join('  ')).join('\n') + '\nR_world_camera；位置按独立坐标段查看。相机系腕速度包含相机运动。' : '没有相机旋转矩阵。');
}
function values(frame) {
  const key = `${generation}:${frame.frame_index}`; if (tableKey === key) return; tableKey = key;
  const target = $('values'); target.replaceChildren();
  for (const hand of frame.hands) for (const [name, item] of Object.entries(hand.metrics || {})) {
    const row = document.createElement('tr');
    for (const value of [hand.side === 'left' ? '左手' : '右手', metricNames[name] || name, `${item.unit || '未提供'} · ${item.element_kind || ''}`]) {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    }
    const cell = document.createElement('td'), details = document.createElement('details'), summary = document.createElement('summary');
    const vals = item.values || [], ids = item.element_ids || [], reasons = item.reasons || [];
    summary.textContent = `${vals.filter(finite).length} / ${vals.length} 个可计算元素 · 展开完整数值`;
    const list = document.createElement('div'); list.className = 'element-values';
    vals.forEach((value, i) => { const line = document.createElement('span'); line.textContent = `${ids[i] ?? i}: ${finite(value) ? Number(value).toPrecision(6) : '— · ' + (reasons[i] || '未提供')}`; list.append(line); });
    details.append(summary, list); cell.append(details); row.append(cell); target.append(row);
  }
  text('valueContext', `原 PTS ${fmt(frame.timestamp_s, 6)} · ${frame._playbackOnly ? '当前曲线指标；暂停后加载本帧完整数值' : '方法 ' + (frame.hands[0]?.metrics?.bone_length?.method_version || '只读标注预览')}`);
  const cards = $('metricCards'); cards.replaceChildren();
  const camera = frame.geometry?.camera;
  for (const [title, lines] of [
    ['数据与尺度', [`手部：${scaleUnit(report?.geometry?.hand_scale)}；相机：${scaleUnit(report?.geometry?.camera_scale)}`, `标注 ${report?.coverage?.coordinate_frames ?? report?.geometry?.frame_count ?? '—'} 帧；本帧补全 左 ${frame.hands[0]?.inferred ? '是' : '否'} / 右 ${frame.hands[1]?.inferred ? '是' : '否'}`]],
    ['本帧坐标状态', frame.hands.map(hand => `${hand.side === 'left' ? '左' : '右'}手 ${hand.valid ? '有效标注' : '无有效标注'} · 坐标段 ${hand.segment_id ?? '—'}`)],
    ['时间变化', [`左腕速度 ${fmt(frame.geometry?.motion?.left_speed)}；右腕 ${fmt(frame.geometry?.motion?.right_speed)}`, `相机速度 ${fmt(camera?.speed)}；加速度 ${fmt(camera?.acceleration)}`]],
    ['图像测量', frame.hands.map(hand => `${hand.side === 'left' ? '左' : '右'}：${stateName(hand.projection_state)}；光流 ${stateName(hand.flow_state)}`)],
  ]) { const card = document.createElement('div'); card.className = 'quality-card'; const heading = document.createElement('strong'); heading.textContent = title; card.append(heading); for (const line of lines) { const p = document.createElement('p'); p.textContent = line; card.append(p); } cards.append(card); }
}
async function loadWindow(t, force = false) {
  if (!force && windowPromise && video.paused && !mediaBuffering && pendingWindow && (t < pendingWindow.start || t >= pendingWindow.end)) force = true;
  // 播放只保留一个在途窗口。慢响应不能被后续播放帧不停淘汰；明确跳转才取消旧窗口。
  if (windowPromise && !force && pendingWindow?.generation === generation && pendingWindow.source_id === report.source_id) return windowPromise;
  if (force) windowController?.abort();
  const ticket = ++windowRequest, gen = generation, sid = report.source_id;
  const metric = selectedMetric(), start = Math.max(report.start_s, t - 1);
  // Reserve four seconds of wall-clock lead even while the original media
  // competes for the tunnel; scale the horizon with playback speed (<= 30 s API window).
  const end = Math.min(report.end_s, t + Math.min(28, Math.max(8, 12 * (video.playbackRate || 1))));
  if (!(end > start)) return;
  const controller = new AbortController(); windowController = controller;
  pendingWindow = {generation:gen, source_id:sid, start, end, metric};
  const promise = (async () => {
    let data;
    try { data = await api(`/api/frames?id=${encodeURIComponent(sid)}&start=${start}&end=${end}&detail=playback&metric=${encodeURIComponent(metric)}`, controller); }
    catch (error) { if (gen !== generation || ticket !== windowRequest) return; throw error; }
    if (gen !== generation || ticket !== windowRequest) return;
    frames = data.frames || [];
    if (data.detail === 'playback') for (const frame of frames) frame._playbackOnly = true;
    windowStart = start; windowEnd = end; windowMetric = metric; tableKey = null;
    if (data.truncated && frames.length) windowEnd = frames.at(-1).timestamp_s;
    populateElements(); windowStatistics(); chart();
  })();
  windowPromise = promise;
  try { await promise; } finally { if (ticket === windowRequest) { windowPromise = null; pendingWindow = null; windowController = null; } }
}
function frameRight(frame) {
  return finite(frame?.source_end_s) ? frame.source_end_s : frame?.end_s;
}
async function retainLastFrame(t, syncTicket) {
  // Only a genuine container endpoint may retain the last observed frame.
  // The 1 ms tolerance handles container timescale rounding, not a missing frame.
  const epsilon = .001;
  const mediaEnd = finite(video.duration) ? video.duration + origin() : null;
  if (!video.ended && !(finite(mediaEnd) && Math.abs(t - mediaEnd) <= epsilon)) return false;
  const count = report?.geometry?.frame_count ?? report?.coverage?.coordinate_frames;
  if (!Number.isInteger(count) || count <= 0) return false;
  const gen = generation, request = seekRequest;
  let last = frames.find(frame => frame.frame_index === count - 1);
  if (!last) last = await api(`/api/frame?id=${encodeURIComponent(report.source_id)}&frame=${count - 1}`);
  if (gen !== generation || request !== seekRequest || syncTicket !== syncRequest) return false;
  const right = frameRight(last);
  if (!finite(right) || t < last.timestamp_s || Math.abs(t - right) > epsilon) return false;
  video.pause(); draw(last); return true;
}
async function sync(t) {
  const syncTicket = ++syncRequest;
  if (!report || !finite(report.start_s) || !finite(report.end_s)) return;
  // 浏览器媒体时钟可能按微秒舍入；只对片段起点前 1 微秒内的舍入误差对齐。
  // 不改原始 PTS，也不把这点容差用于片段内部的缺失区间。
  if (t < report.start_s && report.start_s - t <= 1e-6) t = report.start_s;
  if (video.paused && pinnedFrame) { draw(pinnedFrame); return; }
  const gen = generation, request = seekRequest;
  if (t < report.start_s || t >= report.end_s) {
    const retained = await retainLastFrame(t, syncTicket);
    if (gen !== generation || request !== seekRequest || syncTicket !== syncRequest) return;
    if (!retained) draw(null);
    if (t >= report.end_s) video.pause();
    return;
  }
  if (t < windowStart || t >= windowEnd) {
    const epoch = resumeEpoch;
    if (!video.paused) { playbackIntent = true; mediaBuffering = true; video.pause(); }
    // 不把上一帧骨架贴在后续视频上。视频停在真实媒体时间，窗口就绪后再一起继续。
    draw(null); text('frameInfo', '正在缓冲当前时间的骨架…');
    try {
      await loadWindow(t);
      if (gen !== generation || request !== seekRequest || syncTicket !== syncRequest) return;
      if (t < windowStart || t >= windowEnd) await loadWindow(t);
    }
    catch (error) {
      if (gen === generation && request === seekRequest && syncTicket === syncRequest) {
        mediaBuffering = false; playbackIntent = false; resumeEpoch++;
        text('frameInfo', '骨架缓冲失败；视频已暂停，可重新播放或跳转重试。');
      }
      throw error;
    }
    if (gen !== generation || request !== seekRequest || syncTicket !== syncRequest) return;
    const row = frames.findLast(f => f.timestamp_s <= t + 1e-5);
    if (row && t < frameRight(row)) {
      draw(row, true);
      if (mediaBuffering && playbackIntent && epoch === resumeEpoch) { mediaBuffering = false; await video.play(); }
    } else {
      mediaBuffering = false; playbackIntent = false;
      draw(null); text('frameInfo', '当前时间没有对齐的标注；未观测区间不补帧。');
    }
    return;
  }
  // 提前加载下一段，但当前窗口仍可用时不等待网络。
  if (windowEnd < report.end_s && t >= windowEnd - Math.max(4, (video.playbackRate || 1) * 4) && !windowPromise) safe(() => loadWindow(t))();
  if (gen !== generation || request !== seekRequest || syncTicket !== syncRequest || (video.paused && pinnedFrame)) return;
  const row = frames.findLast(f => f.timestamp_s <= t + 1e-5);
  if (row && t < frameRight(row)) {
    draw(row);
    if (mediaBuffering && playbackIntent) { mediaBuffering = false; await video.play(); }
  }
  else { const retained = await retainLastFrame(t, syncTicket); if (gen === generation && request === seekRequest && syncTicket === syncRequest && !retained) draw(null); }
}
async function seekFrame({index, timestamp}) {
  if (!report) return;
  const ticket = ++seekRequest, gen = generation, sid = report.source_id;
  const query = index !== undefined ? `frame=${index}` : `time=${timestamp}`;
  const row = await api(`/api/frame?id=${encodeURIComponent(sid)}&${query}`);
  if (ticket !== seekRequest || gen !== generation) return;
  playbackIntent = false; mediaBuffering = false; resumeEpoch++; detailEpoch++;
  video.pause(); pinnedFrame = row; detailFrame = row;
  video.currentTime = row.video_timestamp_s ?? row.timestamp_s - origin();
  const still = $('still'); still.style.display = 'none';
  still.onload = () => { if (ticket === seekRequest && gen === generation && video.paused) { still.style.display = 'block'; draw(row); } };
  still.onerror = () => { if (ticket !== seekRequest || gen !== generation) return; still.style.display = 'none'; text('notice', '原帧解码失败，不能用这张图作为逐帧证据。'); };
  still.src = scoped(`/api/still?id=${encodeURIComponent(sid)}&frame=${row.frame_index}`);
  draw(row); updateUrl(row);
  await loadWindow(row.timestamp_s, true);
  if (ticket === seekRequest && gen === generation && video.paused) draw(row);
}
async function step(delta) {
  if (!report) return;
  if (!current) return seekFrame({timestamp: report.start_s});
  const next = current.frame_index + delta, count = report.geometry?.frame_count ?? report.coverage?.coordinate_frames;
  if (next < 0 || (finite(count) && next >= count)) return;
  return seekFrame({index: next});
}
function clearSource() {
  playbackIntent = false; mediaBuffering = false; resumeEpoch++; detailEpoch++;
  video.pause(); video.removeAttribute('src'); video.load();
  for (const controller of pendingGets) controller.abort();
  generation++; seekRequest++; syncRequest++; windowRequest++; windowPromise = null; pendingWindow = null;
  report = null; frames = []; current = null; pinnedFrame = null; tableKey = null;
  detailFrame = null; detailPending = null; windowController = null; windowMetric = null; lastInspectorAt = -Infinity;
  windowStart = -Infinity; windowEnd = -Infinity;
  $('still').removeAttribute('src'); $('still').style.display = 'none'; clearPicture(); scene?.clear();
  for (const id of ['values', 'metricCards', 'distanceSamples', 'statisticsTable']) $(id).replaceChildren();
  for (const id of ['chart', 'distanceHistogram']) { const c = $(id); c.getContext('2d').clearRect(0, 0, c.width, c.height); }
  text('windowInfo', '正在加载播放窗口…'); text('chartInfo', ''); text('histogramInfo', '');
  text('frameInfo', '正在加载所选视频…'); text('cameraPose', '相机位姿加载中'); text('frameDistances', '');
}
async function selectSource(initial = false) {
  navigation(); clearSource(); const gen = generation, sid = $('source').value;
  const next = await api('/api/source?id=' + encodeURIComponent(sid));
  if (gen !== generation || $('source').value !== sid) return;
  report = next;
  $('annotationContent').hidden = false;
  video.src = scoped('/api/video?id=' + encodeURIComponent(sid));
  text('notice', [stateName(report.status) + '（执行状态）', ...(report.errors || []), report.vision?.projection?.notice].filter(Boolean).join(' · '));
  if (!finite(report.start_s) || !finite(report.end_s)) { text('frameInfo', '该来源尚没有可定位的标注时间范围。'); return; }
  const raw = report.geometry?.capabilities?.raw_comparison || report.capabilities?.raw_comparison;
  $('variant').options[1].disabled = !raw;
  if (!raw && $('variant').value === 'raw') $('variant').value = 'exported';
  video.currentTime = report.start_s - origin();
  await loadWindow(report.start_s, true);
  if (gen !== generation) return;
  if (frames.length) draw(frames[0]);
  updateUrl();
  if (initial && initialParams.has('frame') && /^\d+$/.test(initialParams.get('frame'))) await seekFrame({index: Number(initialParams.get('frame'))});
  else if (initial && initialParams.has('time') && finite(Number(initialParams.get('time')))) await seekFrame({timestamp: Number(initialParams.get('time'))});
}
async function moveSource(delta) {
  const source = $('source'), next = source.selectedIndex + delta;
  if (next < 0 || next >= source.options.length) return;
  source.selectedIndex = next; await selectSource();
  $('sourceControls').scrollIntoView({block:'start'});
}
function selectedMetric() { return $('metric').value; }
function metricItems(frame) {
  const name = selectedMetric();
  if (coordinateMetrics.includes(name)) return frame.hands.map((hand, h) => {
    const item = hand.metrics?.[name], index = item?.element_ids?.indexOf(Number($('metricElement').value));
    return {value: index >= 0 ? item.values[index] : null, side: h, unit: item?.unit, segment: hand.segment_id};
  });
  const g = geometryOf(frame), camera = frame.geometry?.camera;
  if (name.startsWith('camera_') && !['camera_left', 'camera_right'].includes(name)) return [{value: camera?.[name.slice(7)], side:2, unit: name.includes('angular') ? 'deg/s' : scaleUnit(report?.geometry?.camera_scale) + (name.includes('acceleration') ? '/s²' : '/s'), segment:camera?.segment_id}];
  if (['camera_left', 'camera_right', 'left_right'].includes(name)) return [{value:g?.distances?.[name], side:name === 'camera_right' ? 1 : 0, unit:scaleUnit(handScale()), segment:JSON.stringify(frame.hands.map(h => h.segment_id))}];
  return ['left', 'right'].map((side, h) => ({value:g?.motion?.[side + '_' + name.slice(6)], side:h, unit:name.includes('angular') ? 'deg/s' : scaleUnit(handScale()) + (name.includes('acceleration') ? '/s²' : '/s'), segment:frame.hands[h]?.segment_id}));
}
function populateElements() {
  const metric = selectedMetric(), before = $('metricElement').value;
  $('elementControl').hidden = !coordinateMetrics.includes(metric);
  if (!coordinateMetrics.includes(metric)) return;
  const item = frames.flatMap(frame => frame.hands).find(hand => hand.metrics?.[metric])?.metrics[metric];
  const ids = item?.element_ids || [];
  $('metricElement').replaceChildren();
  for (const id of ids) option($('metricElement'), String(id), `${item.element_kind === 'bone' ? '骨段' : item.element_kind === 'joint' ? '关节' : '手'} ${id}`);
  if (ids.map(String).includes(before)) $('metricElement').value = before;
}
function chart() {
  const c = $('chart'), g = c.getContext('2d'); g.clearRect(0, 0, c.width, c.height);
  const series = frames.map(frame => ({frame, items:metricItems(frame)}));
  const good = series.flatMap(x => x.items).map(x => x.value).filter(finite);
  const low = good.length ? Math.min(0, ...good) : 0, high = good.length ? Math.max(...good) : 1, range = high - low || 1;
  const project = (t, value) => [40 + (t - windowStart) / (windowEnd - windowStart || 1) * (c.width - 54), 140 - (value - low) / range * 120];
  for (const side of [0, 1, 2]) {
    g.strokeStyle = colors[side] || '#d5e4dc'; g.lineWidth = 2; g.beginPath(); let previous = null;
    for (const {frame, items} of series) {
      const item = items.find(x => x.side === side);
      if (!finite(item?.value)) { previous = null; continue; }
      const point = project(frame.timestamp_s, item.value);
      if (previous && previous.segment === item.segment && previous.sourceFrame + 1 === frame.source_frame_index && Math.abs(previous.end - frame.timestamp_s) < 1e-6) g.lineTo(...point);
      else g.moveTo(...point);
      previous = {segment:item.segment, sourceFrame:frame.source_frame_index, end:frame.end_s};
    } g.stroke();
  }
  if (current && current.timestamp_s >= windowStart && current.timestamp_s <= windowEnd) { const x = project(current.timestamp_s, low)[0]; g.strokeStyle = '#8ba398'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(x, 12); g.lineTo(x, 146); g.stroke(); g.setLineDash([]); }
  g.fillStyle = '#a8bab0'; g.font = '12px system-ui'; g.fillText(fmt(high, 3), 1, 14); g.fillText(fmt(low, 3), 1, 140);
  g.fillText(fmt(windowStart, 2) + ' s', 40, 164); g.fillText(fmt(windowEnd, 2) + ' s', c.width - 85, 164);
  const unit = series.flatMap(x => x.items).find(x => x.unit)?.unit || '未提供';
  text('chartInfo', `${metricNames[selectedMetric()] || selectedMetric()} · ${unit} · ${good.length} 个可计算值；只显示当前播放窗口，点击曲线定位原帧。`);
}
function distanceRows(metric) { return frames.map(frame => ({frame, value:geometryOf(frame)?.distances?.[metric]})).filter(row => finite(row.value)); }
function windowStatistics() {
  text('windowInfo', `原 PTS [${fmt(windowStart, 3)}, ${fmt(windowEnd, 3)}) · ${frames.length} 帧`);
  const target = $('statisticsTable'); target.replaceChildren();
  const table = document.createElement('table'), head = document.createElement('tr');
  for (const label of ['距离', '可计算 / 窗口帧', '最小值 ↗', '最大值 ↗', '均值', '单位']) { const th = document.createElement('th'); th.textContent = label; head.append(th); } table.append(head);
  for (const name of ['camera_left', 'camera_right', 'left_right']) {
    const rows = distanceRows(name), row = document.createElement('tr');
    for (const label of [metricNames[name], `${rows.length} / ${frames.length}`]) { const td = document.createElement('td'); td.textContent = label; row.append(td); }
    for (const mode of ['min', 'max']) {
      const td = document.createElement('td');
      const extreme = rows.reduce((best, item) => !best || (mode === 'min' ? item.value < best.value : item.value > best.value) ? item : best, null);
      if (extreme) { const button = document.createElement('button'); button.textContent = fmt(extreme.value); button.title = `源帧 ${extreme.frame.source_frame_index} · PTS ${extreme.frame.timestamp_s}`; button.onclick = safe(() => seekFrame({index:extreme.frame.frame_index})); td.append(button); } else td.textContent = '—'; row.append(td);
    }
    for (const value of [rows.length ? fmt(rows.reduce((sum, item) => sum + item.value, 0) / rows.length) : '—', scaleUnit(handScale())]) { const td = document.createElement('td'); td.textContent = value; row.append(td); } table.append(row);
  } target.append(table); histogram();
}
function histogram() {
  const key = $('distributionMetric').value, c = $('distanceHistogram'), g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height); histogramRows = distanceRows(key); histogramEdges = [];
  $('distanceSamples').replaceChildren();
  if (!histogramRows.length) { text('histogramInfo', '当前窗口没有可计算的距离。缺测不填零。'); return; }
  const numbers = histogramRows.map(row => row.value), min = Math.min(...numbers), max = Math.max(...numbers), span = max - min || Math.max(Math.abs(min) * .02, .01);
  const start = max === min ? min - span / 2 : min, count = 12, bins = Array(count).fill(0);
  histogramEdges = Array.from({length:count + 1}, (_, i) => start + span * i / count);
  for (const value of numbers) bins[Math.min(count - 1, Math.max(0, Math.floor((value - start) / span * count)))]++;
  const height = Math.max(...bins, 1), width = (c.width - 54) / count;
  g.fillStyle = key === 'camera_right' ? colors[1] : colors[0];
  bins.forEach((value, i) => g.fillRect(40 + i * width, 140 - value / height * 125, Math.max(1, width - 2), value / height * 125));
  g.fillStyle = '#a8bab0'; g.font = '12px system-ui'; g.fillText(String(height), 2, 14); g.fillText(fmt(histogramEdges[0], 3), 40, 164); g.fillText(fmt(histogramEdges.at(-1), 3), c.width - 80, 164);
  text('histogramInfo', `${metricNames[key]} · ${scaleUnit(handScale())} · 当前窗口 ${numbers.length} 个值；点击柱子定位原帧。`);
}
function bind() {
  $('source').onchange = safe(() => selectSource());
  $('prevSource').onclick = safe(() => moveSource(-1)); $('nextSource').onclick = safe(() => moveSource(1));
  $('prev').onclick = safe(() => step(-1)); $('next').onclick = safe(() => step(1));
  $('play').onclick = safe(async () => {
    if (mediaBuffering && playbackIntent) { playbackIntent = false; mediaBuffering = false; resumeEpoch++; return; }
    if (video.paused) { playbackIntent = true; await video.play(); }
    else { playbackIntent = false; resumeEpoch++; video.pause(); }
  });
  $('speed').onchange = () => { video.playbackRate = Number($('speed').value); };
  $('jumpToTime').onclick = safe(() => { const value = Number($('jumpTime').value); if (!$('jumpTime').value || !finite(value)) throw Error('请输入原视频 PTS'); return seekFrame({timestamp:value}); });
  $('jumpToFrame').onclick = safe(() => { const value = Number($('frameIndex').value); if (!$('frameIndex').value || !Number.isInteger(value) || value < 0) throw Error('请输入非负整数帧号'); return seekFrame({index:value}); });
  $('showPred').onchange = () => draw(current);
  $('sceneMode').onchange = () => scene?.setMode($('sceneMode').value);
  for (const id of ['sceneSkeleton', 'sceneAxes', 'sceneTrajectory', 'sceneDistances']) $(id).onchange = () => scene?.setOptions({skeleton:$('sceneSkeleton').checked, axes:$('sceneAxes').checked, trajectory:$('sceneTrajectory').checked, distances:$('sceneDistances').checked});
  $('resetScene').onclick = () => scene?.reset();
  $('variant').onchange = () => { scene?.setOptions({variant:$('variant').value}); if (current) { scene?.update(current, metadata()); pose(current); } windowStatistics(); chart(); };
  $('metric').onchange = safe(async () => {
    populateElements(); chart();
    if (!report || windowMetric === selectedMetric()) return;
    const gen = generation;
    await loadWindow(timeNow(), true);
    if (gen !== generation) return;
    await sync(timeNow());
  }); $('metricElement').onchange = chart;
  $('distributionMetric').onchange = histogram;
  $('chart').onclick = safe(event => { if (!frames.length) return; const rect = $('chart').getBoundingClientRect(); const fraction = Math.min(.999999, Math.max(0, ((event.clientX - rect.left) / rect.width * 800 - 40) / 746)); return seekFrame({timestamp:windowStart + fraction * (windowEnd - windowStart)}); });
  $('distanceHistogram').onclick = event => {
    if (!histogramEdges.length) return;
    const rect = $('distanceHistogram').getBoundingClientRect(), i = Math.max(0, Math.min(11, Math.floor(((event.clientX - rect.left) / rect.width * 800 - 40) / 746 * 12)));
    const rows = histogramRows.filter(row => row.value >= histogramEdges[i] && (i === 11 ? row.value <= histogramEdges[i + 1] : row.value < histogramEdges[i + 1]));
    const target = $('distanceSamples'); target.replaceChildren();
    for (const row of rows.slice(0, 30)) { const button = document.createElement('button'); button.textContent = `源帧 ${row.frame.source_frame_index} · PTS ${fmt(row.frame.timestamp_s, 6)} · ${fmt(row.value)} ${scaleUnit(handScale())}`; button.onclick = safe(() => seekFrame({index:row.frame.frame_index})); target.append(button); }
    if (rows.length > 30) { const p = document.createElement('p'); p.textContent = `此柱共 ${rows.length} 帧，显示前30帧；整批查询请用条件选数。`; target.append(p); }
    else if (!rows.length) text('distanceSamples', '这个距离区间没有命中帧。');
  };
  video.addEventListener('play', () => { if (video.paused) return; playbackIntent = true; mediaBuffering = false; detailEpoch++; seekRequest++; pinnedFrame = null; $('still').style.display = 'none'; });
  video.addEventListener('pause', () => {
    if (!video.paused || mediaBuffering) return;
    playbackIntent = false; resumeEpoch++;
    safe(() => sync(timeNow()))();
  });
  video.addEventListener('seeking', () => {
    const exactPinnedSeek = pinnedFrame && Math.abs(video.currentTime - (pinnedFrame.video_timestamp_s ?? pinnedFrame.timestamp_s - origin())) <= 1e-5;
    if (exactPinnedSeek) return;
    playbackIntent = !video.paused; mediaBuffering = false; resumeEpoch++; detailEpoch++;
    pinnedFrame = null; seekRequest++; syncRequest++; $('still').style.display = 'none';
    // 原生进度条跳转会让在途窗口失去目标，取消后按新媒体时间重新加载。
    windowController?.abort(); windowRequest++; windowPromise = null; pendingWindow = null; windowController = null;
  });
  video.addEventListener('seeked', safe(() => sync(timeNow())));
  video.addEventListener('loadeddata', safe(() => sync(timeNow())));
  video.addEventListener('ended', safe(() => sync(timeNow())));
  if (video.requestVideoFrameCallback) {
    const tick = (_, frame) => { safe(() => sync(frame.mediaTime + origin()))(); video.requestVideoFrameCallback(tick); }; video.requestVideoFrameCallback(tick);
  } else video.addEventListener('timeupdate', safe(() => sync(timeNow())));
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== parent || event.data?.type !== 'qc-pause') return;
    playbackIntent = false; mediaBuffering = false; resumeEpoch++; video.pause();
  });
}
async function initialize() {
  bind();
  for (const key of [...coordinateMetrics, ...geometryMetrics]) option($('metric'), key, metricNames[key]);
  try { batch = await api('/api/batch'); }
  catch (error) { $('batchUnavailable').hidden = false; $('annotationContent').hidden = true; $('sourceControls').hidden = true; text('notice', activeRun ? `所选批次 ${activeRun} 未能加载：${error.message}` : `还没有可显示的标注批次：${error.message}`); return; }
  activeRun = batch.run_id;
  for (const [i, source] of batch.sources.entries()) { const category = Array.isArray(source.category) ? source.category.join(' / ') : ''; option($('source'), source.id, `${i + 1}. ${category ? category + ' · ' : ''}${source.video_id || source.id} · ${stateName(source.status)}`); }
  navigation();
  if (!batch.sources.length) { text('notice', '这个批次没有可显示的标注。'); return; }
  const requestedSource = initialParams.get('id');
  const missingSource = initialParams.has('id') && !batch.sources.some(source => source.id === requestedSource);
  if (missingSource) {
    clearSource(); $('source').value = ''; $('source').selectedIndex = -1; navigation();
    $('annotationContent').hidden = true;
    text('notice', `没有找到原来源 ${requestedSource || '（空编号）'}，可能已被清理。请从列表手动选择其他来源。`);
    text('frameInfo', '没有找到原来源'); text('cameraPose', ''); text('windowInfo', '');
  } else if (initialParams.has('id')) $('source').value = requestedSource;
  // 视频加载与 3D 初始化互不阻塞，WebGL 不可用时仍能查看原片与数值。
  const sceneTask = import('/hand-qc/static/scene.js').then(module => {
    scene = module.createGeometryViews({handContainer:$('handScene'), sceneContainer:$('worldScene'), onStatus:value => text('sceneStatus', value.message)});
    if (current) scene.update(current, metadata());
  }).catch(error => text('sceneStatus', `3D 未能启动：${error.message}。原视频与数值仍可查看。`));
  if (!missingSource) await selectSource(true);
  await sceneTask;
}
initialize().catch(error => text('notice', error.message));
