// UI reads only the selected immutable batch; geometric calculations live in Python.
const METRICS = {camera_left: '相机 → 左腕', camera_right: '相机 → 右腕', left_right: '左腕 ↔ 右腕'};
const COLORS = {camera_left: '#42b8ff', camera_right: '#ff6a62', left_right: '#e8c96d'};
const fmt = (v, digits = 4) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '不可计算';
const percent = (n, total) => total ? `${(100 * n / total).toFixed(1)}%` : '未统计';
const scaleLabel = scale => scale?.status === 'metric_estimated' || scale?.scale_status === 'metric_estimated' ? '模型估计米' : scale?.status === 'metric_calibrated' || scale?.scale_status === 'metric_calibrated' ? '标定米' : '相对单位';
const stateLabel = value => ({in_frame:'画面内',outside_image:'画面外',annotation_missing:'缺标注',nonprojectable:'不可投影',not_checked:'未检查',checked:'已检查',unobservable:'不可判定',projection_unavailable:'投影不可用',flow_unavailable:'光流不可用'}[value] || value || '未检查');
export function histogramRange(edges, index) {
  let upper = edges[index + 1];
  if (index < edges.length - 2) {
    // API accepts closed ranges; use the preceding float for NumPy's half-open bins.
    if (upper === 0) upper = -Number.MIN_VALUE;
    else { const view = new DataView(new ArrayBuffer(8)); view.setFloat64(0, upper);
      view.setBigUint64(0, view.getBigUint64(0) + (upper > 0 ? -1n : 1n)); upper = view.getFloat64(0); }
  }
  return {min_value: edges[index], max_value: upper};
}
function el(tag, value, cls) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
function option(select, value, label) {
  const node = el('option', label); node.value = value; select.append(node);
}
export function curveValue(frame, metric, variant = 'exported') {
  const geometry = variant === 'raw' ? frame?.geometry?.raw : frame?.geometry;
  if (metric in METRICS) return geometry?.distances?.[metric] ?? null;
  if (metric === 'camera_speed') return frame?.geometry?.camera?.speed ?? null;
  if (metric === 'camera_angular_speed_deg_s') return frame?.geometry?.camera?.angular_speed_deg_s ?? null;
  return geometry?.motion?.[metric] ?? null;
}
export function curveTimestamp(clientX, rect, start, end) {
  const x = (clientX - rect.left) / rect.width * 900;
  return start + Math.min(.999999, Math.max(0, (x - 40) / (900 - 52))) * (end - start);
}
export async function createDashboard({api, scoped, getState, seekFrame, selectSource}) {
  const $ = id => document.getElementById(id), root = $('geometryDashboard');
  root.innerHTML = `<div class="dashboard-head"><h2>距离分布与质量指标</h2><div class="download-links"><a id="downloadStats">下载统计 JSON</a><a id="downloadDistances">下载逐帧 CSV</a></div></div>
    <div class="stat-controls">
      <label>范围 <select id="statScope"><option value="source">当前视频</option><option value="batch">整个批次</option></select></label>
      <label>版本 <select id="statVariant"><option value="exported">当前待检标注</option><option value="raw">原始对照</option></select></label>
      <label><input id="statInferred" type="checkbox">包含补全结果</label>
      <label>尺度分组 <select id="statGroup"></select></label>
      <button id="refreshStatistics">刷新统计</button>
    </div>
    <p id="statisticsNotice" class="stat-notice" role="status"></p>
    <div id="statisticsTable" class="stat-summary"></div>
    <div class="distributions"><div><div class="row"><strong>全量距离分布</strong><select id="distributionMetric"></select></div>
      <canvas id="distanceHistogram" class="plot" width="900" height="180"></canvas><p id="histogramInfo" class="plot-caption"></p>
      <div id="distanceSamples" class="samples"></div><button id="moreDistanceSamples" hidden>下一页匹配帧</button></div>
      <div><div class="row"><strong>当前时间窗曲线</strong><select id="geometryCurveMetric"></select></div>
      <canvas id="distanceCurve" class="plot" width="900" height="180"></canvas><p id="distanceCurveInfo" class="plot-caption"></p>
      <p class="muted">全批次分布使用全部标注帧；曲线只加载当前时间窗。空白表示不可计算。点击极值、曲线或分布可定位原帧。</p></div></div>
    <div id="qualityCards" class="quality-grid"></div>`;
  for (const [key, label] of Object.entries(METRICS)) {
    option($('distributionMetric'), key, label); option($('geometryCurveMetric'), key, label);
  }
  for (const [key, label] of Object.entries({left_speed:'左腕速度（包含相机运动）',right_speed:'右腕速度（包含相机运动）',
    camera_speed:'相机速度', left_angular_speed_deg_s:'左腕旋转速度（度/秒）',right_angular_speed_deg_s:'右腕旋转速度（度/秒）',camera_angular_speed_deg_s:'相机旋转速度（度/秒）'})) option($('geometryCurveMetric'),key,label);
  let scene = null, report = null, frames = [], start = 0, end = 1, data = null;
  let request = 0, samplesRequest = 0, sampleFilter = null, sampleOffset = 0;
  const notify = error => { if (error.name !== 'AbortError') $('statisticsNotice').textContent = error.message; };
  const handler = fn => (...args) => Promise.resolve(fn(...args)).catch(notify);
  try {
    const {createGeometryViews} = await import('./scene.js');
    scene = createGeometryViews({handContainer:$('handScene'),sceneContainer:$('worldScene'),onStatus: status => {$('sceneStatus').textContent = `${typeof status === 'string' ? status : status.message} · 轨迹显示当前加载时间窗`;}});
  } catch (error) {
    $('sceneStatus').textContent = `3D 不可用：${error.message}。视频和统计仍可查看。`;
  }
  function params() {
    const p = new URLSearchParams({variant:$('statVariant').value,population:$('statInferred').checked?'all':'observed'});
    if ($('statScope').value === 'source' && report) p.set('id',report.source_id);
    return p;
  }
  const groups = () => data?.groups || [];
  const group = () => groups().find(g => String(g.group_id ?? g.id) === $('statGroup').value) || groups()[0];
  function metricStats(key) { return group()?.metrics?.[key] || group()?.distances?.[key] || {}; }
  const unit = () => scaleLabel(group() || report?.geometry?.hand_scale);
  function showNotice() {
    const messages = [];
    for(const error of report?.geometry?.errors||[])messages.push(`${error.capability}：${error.message}`);
    if (data?.status === 'unavailable') messages.push(data?.reason === 'legacy_schema' ? '旧批次未包含距离统计，请生成新批次。' : '所选版本没有可用的距离统计。');
    if (data?.conflicts?.length) messages.push(`发现 ${data.conflicts.length} 处重叠标注冲突；受影响分组合计已停止，请在清单中只保留一个版本。`);
    if (group()?.status === 'conflict') messages.push('当前分组有冲突，合计不可用。');
    if (data?.population === 'observed' || !$('statInferred').checked) messages.push('主统计：有效且非补全。');
    if (groups().length) messages.push(`按原始帧计数 · ${unit()} · 当前版本 ${$('statVariant').selectedOptions[0].textContent}`);
    $('statisticsNotice').textContent = messages.join(' ');
  }
  function links() {
    const p=params();if(group()?.group_id)p.set('group_id',group().group_id);
    $('downloadStats').href=scoped('/api/export-geometry?'+p+'&format=json');
    $('downloadDistances').href=scoped('/api/export-geometry?'+p+'&format=csv');
  }
  async function locate(sample) {
    if (!sample) return;
    if (sample.source_id !== getState().report?.source_id) await selectSource(sample.source_id);
    await seekFrame(sample.frame_index !== undefined ? {index:sample.frame_index} : {timestamp:sample.timestamp_s});
  }
  function extremeCell(stats, key) {
    const cell = el('td'), value = stats[key];
    const sample = typeof value === 'object' && value !== null ? value : stats[`${key}_sample`] || stats[`${key}_location`];
    const number = typeof value === 'object' && value !== null ? value.value : value;
    if (sample && Number.isFinite(number)) {
      const button = el('button',fmt(number)); button.title = `${sample.source_id} · 源帧 ${sample.source_frame_index} · ${sample.timestamp_s} 秒`;
      button.onclick = handler(()=>locate(sample)); cell.append(button);
    } else cell.textContent = fmt(number);
    return cell;
  }
  function renderTable() {
    const target = $('statisticsTable'); target.replaceChildren();
    if (!groups().length) { target.append(el('p','没有可合并的距离统计。原有视频与人工复核仍然可用。','stat-empty')); return; }
    const table=el('table'), header=el('tr');
    for(const label of ['距离','有效 / 总帧','缺失 / 补全','覆盖','最小值 ↗','最大值 ↗','均值','标准差','P5','P50','P95','P99']) header.append(el('th',label));
    table.append(header);
    for(const [key,label] of Object.entries(METRICS)) {
      const stats=metricStats(key), row=el('tr');
      const n=stats.count ?? stats.n ?? stats.valid_count ?? 0, total=stats.total_frames ?? group()?.total_frames ?? 0;
      row.append(el('td',label),el('td',`${n} / ${total}`),el('td',`${stats.invalid_frames ?? '—'} / ${stats.inferred_frames ?? '—'}`),el('td',percent(n,total)),extremeCell(stats,'min'),extremeCell(stats,'max'));
      for(const k of ['mean','std','p5','p50','p95','p99']) row.append(el('td',fmt(stats[k] ?? (k==='p5'?stats.p05:k==='p50'?stats.median:undefined))));
      table.append(row);
    }
    target.append(table);
  }
  function histogram() {
    const canvas=$('distanceHistogram'), g=canvas.getContext('2d'), key=$('distributionMetric').value;
    g.clearRect(0,0,canvas.width,canvas.height);
    const hist=metricStats(key).histogram || {}, counts=hist.counts || [], edges=hist.edges || hist.bin_edges || [];
    const max=Math.max(1,...counts), left=40, width=canvas.width-left-12, height=canvas.height-34;
    g.fillStyle=COLORS[key];
    counts.forEach((n,i)=>{const w=width/counts.length;g.fillRect(left+i*w,height-height*n/max,Math.max(1,w-1),height*n/max);});
    g.fillStyle='#a8bab0';g.font='12px system-ui';g.fillText(String(max),2,13);g.fillText('0',17,height);
    if(edges.length){g.fillText(fmt(edges[0]),left,height+22);g.fillText(fmt(edges.at(-1)),canvas.width-70,height+22);}
    $('histogramInfo').textContent=counts.length?`${METRICS[key]} · ${unit()} · ${counts.reduce((a,b)=>a+b,0)} 个有效帧；点击柱子查看该区间的原帧。`:'没有可计算的分布。';
  }
  function drawCurve() {
    const c=$('distanceCurve'),g=c.getContext('2d'),key=$('geometryCurveMetric').value,variant=$('statVariant').value;
    g.clearRect(0,0,c.width,c.height);
    const observed=!$('statInferred').checked;
    function eligible(row) {
      if(!observed) return true;
      const hs=variant==='raw'?row.geometry?.raw?.inferred:row.hands?.map(h=>h.inferred);
      if(key==='camera_left'||key.startsWith('left_')) return !hs?.[0];
      if(key==='camera_right'||key.startsWith('right_')) return !hs?.[1];
      return key==='left_right'?!hs?.some(Boolean):true;
    }
    const values=frames.map(f=>eligible(f)?curveValue(f,key,variant):null), good=values.filter(v=>v!==null&&Number.isFinite(v));
    const max=Math.max(1e-9,...good),min=Math.min(0,...good),span=max-min || 1;
    g.strokeStyle=COLORS[key] || '#75d1b3';g.lineWidth=2;g.beginPath();let active=false, previous=null;
    frames.forEach((f,i)=>{
      const v=values[i];
      const segments=JSON.stringify([f.hands?.map(h=>h.segment_id),f.geometry?.camera?.segment_id]);
      if(v===null||!Number.isFinite(v)){active=false;previous=null;return;}
      if(previous && previous.segments!==segments) active=false;
      const x=40+(f.timestamp_s-start)/(end-start||1)*(c.width-52), y=145-(v-min)/span*125;
      if(active)g.lineTo(x,y);else g.moveTo(x,y);active=true;previous={segments};
    });g.stroke();g.fillStyle='#a8bab0';g.font='12px system-ui';g.fillText(fmt(max,2),2,14);g.fillText(fmt(min,2),2,145);
    g.fillText(start.toFixed(2)+' s',40,170);g.fillText(end.toFixed(2)+' s',c.width-75,170);
    const cameraMetric=key.startsWith('camera_')&&!Object.hasOwn(METRICS,key);
    const metricUnit=key.includes('angular')?'度/秒':key.includes('speed')?`${cameraMetric?scaleLabel(report?.geometry?.camera_scale):scaleLabel(report?.geometry?.hand_scale)}/秒`:unit();
    $('distanceCurveInfo').textContent=`${start.toFixed(3)}–${end.toFixed(3)} 秒 · ${metricUnit} · ${good.length} 个可计算值`;
  }
  function quality(row) {
    const target=$('qualityCards');target.replaceChildren(); if(!report)return;
    const coverage=report.coverage||{},geo=report.geometry||{},camera=row?.geometry?.camera,hs=row?.hands||[];
    const cards=[['数据完整性',[
      `标注 ${coverage.coordinate_frames ?? '—'} 帧；有效手 ${coverage.valid_hand_frames ?? '—'} 个手帧`,
      `补全 ${coverage.inferred_hand_frames ?? '—'} 个手帧；相机 ${camera?.valid?'当前有效':'当前不可用'}`,
      `相机覆盖 ${geo.camera_coverage ? percent(geo.camera_coverage.valid_frames,geo.camera_coverage.total_frames) : '未提供'}；轨迹段 ${geo.camera_coverage?.segment_count??'—'}；跟踪置信度 ${geo.camera_coverage?.tracking_confidence_available?'由模型提供':'未提供'}`,
      `尺度：手 ${scaleLabel(geo.hand_scale)}；相机 ${geo.camera_scale?scaleLabel(geo.camera_scale):'未提供'}`,
      `世界融合：${geo.capabilities?.world_fusion?'可用':'不可用，按独立坐标查看'}`]],
      ['空间结构',hs.length?hs.flatMap(h=>[`${h.side==='left'?'左':'右'}：骨长变化 ${fmt(h.metrics?.bone_change?.value,3)}；比例变化 ${fmt(h.metrics?.bone_ratio_change?.value,3)}`,`弯曲 ${fmt(h.metrics?.joint_bend_deg?.value,1)}° · ${h.flags?.map(flag=>getState().batch?.labels?.[flag]||flag).join('、')||'本帧无状态线索'}`]):['本帧无坐标指标']],
      ['时间变化',[
        `左腕 ${fmt(row?.geometry?.motion?.left_speed,3)}；右腕 ${fmt(row?.geometry?.motion?.right_speed,3)} ${scaleLabel(geo.hand_scale)}/秒（包含相机运动）`,
        `相机 ${fmt(camera?.speed,3)} ${geo.camera_scale?scaleLabel(geo.camera_scale):'未提供'}/秒；旋转 ${fmt(camera?.angular_speed_deg_s,2)} 度/秒`,
        `腕旋转 左 ${fmt(row?.geometry?.motion?.left_angular_speed_deg_s,2)} / 右 ${fmt(row?.geometry?.motion?.right_angular_speed_deg_s,2)} 度/秒`]],
      ['视频一致性',[
        report.vision?.projection?.enabled?'针孔投影可用':report.vision?.projection?.notice||'投影未提供',
        ...hs.map(h=>`${h.side==='left'?'左':'右'}：${stateLabel(h.projection_state)}；光流 ${stateLabel(h.flow_state)}；残差 ${fmt(h.metrics?.flow_residual?.value,3)} / 掌长`),
        `模型内部投影残差 左 ${fmt(row?.geometry?.diagnostics?.projection_rmse_px?.[0],2)} / 右 ${fmt(row?.geometry?.diagnostics?.projection_rmse_px?.[1],2)} px；检测分数 ${row?.geometry?.diagnostics?.detection_score?.map(v=>fmt(v,3)).join(' / ')||'未提供'}`,
        '来源：已有 NPZ 模型自检与原视频光流。它们不表示三维精度。']]];
    for(const [title,lines] of cards){const card=el('div',undefined,'quality-card');card.append(el('strong',title));for(const line of lines)card.append(el('p',line));target.append(card);}
  }
  async function refresh() {
    if(!report)return;const ticket=++request, sid=report.source_id;
    $('statisticsNotice').textContent='正在汇总全部标注帧…';
    const value=await api('/api/statistics?'+params());if(ticket!==request||report?.source_id!==sid)return;
    data=value;const selected=$('statGroup').value;$('statGroup').replaceChildren();
    for(const g of groups())option($('statGroup'),g.group_id??g.id,`${scaleLabel(g)} · ${g.source_ids?.join(', ')||''}`);
    if([...$('statGroup').options].some(o=>o.value===selected))$('statGroup').value=selected;
    links();
    sampleFilter=null;$('distanceSamples').replaceChildren();$('moreDistanceSamples').hidden=true;
    showNotice();renderTable();histogram();drawCurve();
  }
  async function samples(reset=false) {
    if(!sampleFilter)return;const ticket=++samplesRequest;
    if(reset)sampleOffset=0;
    const p=params();for(const [k,v]of Object.entries(sampleFilter))p.set(k,v);p.set('offset',sampleOffset);p.set('limit',30);
    const response=await api('/api/distance-samples?'+p);if(ticket!==samplesRequest)return;
    const target=$('distanceSamples');target.replaceChildren();const rows=response.records||[];
    for(const row of rows){const button=el('button',`${row.source_id} · 源帧 ${row.source_frame_index} · PTS ${fmt(row.timestamp_s)} · ${fmt(row.value)} ${row.unit||unit()}`);button.onclick=handler(()=>locate(row));target.append(button);}
    if(!rows.length)target.append(el('p','这个区间没有匹配帧。'));
    $('moreDistanceSamples').hidden=!(response.has_more ?? (response.next_offset!==null&&response.next_offset!==undefined));
    sampleOffset=response.next_offset ?? sampleOffset+rows.length;
  }
  $('distanceHistogram').onclick=handler(event=>{
    const hist=metricStats($('distributionMetric').value).histogram||{},edges=hist.edges||hist.bin_edges||[],counts=hist.counts||[];
    if(!counts.length)return;const rect=$('distanceHistogram').getBoundingClientRect(),x=(event.clientX-rect.left)/rect.width*900;
    const index=Math.min(counts.length-1,Math.max(0,Math.floor((x-40)/(900-52)*counts.length)));
    sampleFilter={metric:$('distributionMetric').value,...histogramRange(edges,index),group_id:group()?.group_id??group()?.id};return samples(true);
  });
  $('moreDistanceSamples').onclick=handler(()=>samples());
  $('distanceCurve').onclick=handler(event=>{if(!frames.length)return;return seekFrame({timestamp:curveTimestamp(event.clientX,$('distanceCurve').getBoundingClientRect(),start,end)});});
  for(const id of ['statScope','statVariant','statInferred'])$(id).onchange=handler(async()=>{samplesRequest++;scene?.setOptions({variant:$('statVariant').value});await refresh();draw(getState().current);});
  $('refreshStatistics').onclick=handler(refresh);$('statGroup').onchange=()=>{showNotice();renderTable();histogram();links();samplesRequest++;sampleFilter=null;$('distanceSamples').replaceChildren();$('moreDistanceSamples').hidden=true;};
  $('distributionMetric').onchange=()=>{histogram();$('geometryCurveMetric').value=$('distributionMetric').value;drawCurve();};
  $('geometryCurveMetric').onchange=drawCurve;
  $('sceneMode').onchange=()=>scene?.setMode($('sceneMode').value);
  for(const id of ['sceneSkeleton','sceneAxes','sceneTrajectory','sceneDistances'])$(id).onchange=()=>scene?.setOptions({skeleton:$('sceneSkeleton').checked,axes:$('sceneAxes').checked,trajectory:$('sceneTrajectory').checked,distances:$('sceneDistances').checked});
  $('resetScene').onclick=()=>scene?.reset();
  function draw(row) {
    const g=row?.geometry,camera=g?.camera;
    $('cameraPose').textContent=camera?.valid?`相机世界位置 XYZ [${camera.position.map(v=>fmt(v)).join(', ')}] ${scaleLabel(report?.geometry?.camera_scale)}\n旋转 xyz [${camera.euler_xyz_deg?.map(v=>fmt(v,1)).join(', ')}]°${camera.euler_singular?'（欧拉角不唯一，以矩阵为准）':''} · 段 ${camera.segment_id}`:'相机位姿不可用';
    const selectedGeometry=$('statVariant').value==='raw'?g?.raw:g;
    $('frameDistances').textContent=Object.entries(METRICS).map(([k,label])=>`${label} ${fmt(selectedGeometry?.distances?.[k])} ${scaleLabel(report?.geometry?.hand_scale)}`).join('　');
    $('rotationMatrix').textContent=`R_world_camera，相机到本段世界；OpenCV x 向右、y 向下、z 向前。欧拉角：固定轴外禀 xyz。\n${camera?.rotation?.map(r=>r.map(v=>fmt(v,6)).join('  ')).join('\n')||'未提供'}\n各轨迹段以首个有效相机帧为原点，独立片段不拼接。`;
    scene?.update(row,{geometry:report?.geometry,projection:report?.vision?.projection,frames});quality(row);
  }
  function clear() {
    request++;samplesRequest++;data=null;report=null;frames=[];scene?.clear();
    $('statisticsTable').replaceChildren();$('distanceSamples').replaceChildren();$('qualityCards').replaceChildren();
    $('statisticsNotice').textContent='正在加载所选视频…';$('cameraPose').textContent='';$('frameDistances').textContent='';$('rotationMatrix').textContent='';
    for(const id of ['distanceHistogram','distanceCurve']){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height);}
  }
  return {draw,clear,setFrames(next,a,b){frames=next;start=a;end=b;drawCurve();},setSource(next){report=next;
    const caps=next.geometry?.capabilities||{};$('sceneMode').querySelector('[value=fused]').disabled=!caps.world_fusion;
    $('sceneMode').querySelector('[value=world]').disabled=!caps.camera_pose;$('statVariant').querySelector('[value=raw]').disabled=!caps.raw_comparison;
    if($('statVariant').value==='raw'&&!caps.raw_comparison)$('statVariant').value='exported';
    $('sceneMode').value=caps.world_fusion?'fused':'camera';scene?.setOptions({variant:$('statVariant').value});scene?.setMode($('sceneMode').value);quality(null);refresh().catch(notify);},dispose(){request++;samplesRequest++;scene?.dispose();}};
}
