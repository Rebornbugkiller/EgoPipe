const QC_BASE = '/hand-qc';
const $ = id => document.getElementById(id);
const stateNames = {running: '执行中', completed: '执行结束', complete: '量化完成', partial: '部分项未完成', failed: '执行失败', interrupted: '已中断', in_progress: '量化未完成', preview: '标注可回放', not_checked: '待量化 · 标注可回放', unavailable: '暂不可回放'};
const initialRun = new URLSearchParams(location.search).get('run');
const PAGE_SIZE = 25;
let state = null, defaults = {}, pending = false, refreshing = false, selectedRun = initialRun,
  browseData = null, browseGeneration = 0, sourcePage = 0, batchSignature = '', sourceSignature = '';
const el = (tag, text, cls) => { const node = document.createElement(tag); if (text !== undefined) node.textContent = text; if (cls) node.className = cls; return node; };
const seconds = value => value == null || !Number.isFinite(Number(value)) ? '—' : `${Number(value).toFixed(1)} 秒`;
const viewerUrl = (run, id) => QC_BASE + '/review?run=' + encodeURIComponent(run) + (id ? '&id=' + encodeURIComponent(id) : '');
function message(text = '') { $('message').textContent = text; }
async function api(path, body) {
  const response = await fetch(QC_BASE + path, body ? {method: 'POST', headers: {'Content-Type': 'application/json', 'X-QC-Token': state.token}, body: JSON.stringify(body)} : {});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || `请求失败：${response.status}`);
  return data;
}
function controls() { $('submitTask').disabled = !state || pending || state.jobs.some(job => job.status === 'running'); }
function batchIsRunning(runId) { return !!state?.jobs.some(job => job.status === 'running' && job.run_id === runId); }
function batchLabel(batch) { return batch.lifecycle === 'completed' ? '已结束' : batchIsRunning(batch.run_id) ? '运行中' : '量化未完成 · 可回放'; }
function batches() {
  const result = new Map();
  for (const batch of state?.batches || []) result.set(batch.run_id, {...batch, lifecycle: 'completed'});
  for (const batch of state?.active_runs || []) result.set(batch.run_id, {...batch, lifecycle: 'in_progress'});
  return [...result.values()].sort((a, b) => b.run_id.localeCompare(a.run_id));
}
function link(text, run, id) { const node = el('a', text); node.href = viewerUrl(run, id); return node; }
function selectOptions(node, values, emptyLabel, previous = node.value) {
  node.replaceChildren();
  if (emptyLabel !== null) { const option = el('option', emptyLabel); option.value = ''; node.append(option); }
  for (const [value, label] of values) { const option = el('option', label); option.value = value; node.append(option); }
  if (values.some(([value]) => value === previous)) node.value = previous;
  else node.value = emptyLabel === null ? values[0]?.[0] || '' : '';
}
function notifyRun() {
  if (!selectedRun) return;
  $('visualizationLink').href = viewerUrl(selectedRun);
  $('openSelected').href = viewerUrl(selectedRun);
  const url = new URL(location.href); url.searchParams.set('run', selectedRun);
  history.replaceState(null, '', url.pathname + url.search + url.hash);
  if (parent !== window) parent.postMessage({type: 'qc-context', view: 'tasks', run: selectedRun, sources: browseData?.sources.length || 0}, location.origin);
}
function jobCard(job) {
  const box = el('div', undefined, 'job'), row = el('div', undefined, 'row');
  row.append(el('strong', '标注后量化'), el('span', stateNames[job.status] || job.status, 'badge'));
  box.append(row, el('p', new Date(job.created_s * 1000).toLocaleString('zh-CN'), 'muted'));
  if (job.status === 'running') {
    const p = job.progress || {};
    box.append(el('p', `${p.phase || '处理中'}${p.source_id ? ' · ' + p.source_id : ''}${p.total ? ` · 已结束 ${p.completed || 0}/${p.total} 条` : ''}`));
    const bar = el('progress'); bar.setAttribute('aria-label', '任务执行中'); box.append(bar);
  }
  if (job.summary) box.append(el('p', `${job.summary.sources} 条片段 · ${seconds(job.summary.video_duration_s)} · 耗时 ${seconds(job.summary.elapsed_s)}`));
  if (job.error) box.append(el('p', job.error, 'notice'));
  if (job.run_id) box.append(link('查看骨架与 3D →', job.run_id));
  return box;
}
function renderBatches() {
  const all = batches();
  $('batchRows').replaceChildren();
  for (const batch of all) {
    const row = el('tr'), unfinished = batch.lifecycle !== 'completed', running = unfinished && batchIsRunning(batch.run_id), p = batch.progress || {}, statuses = batch.statuses || {};
    row.append(el('td', batch.run_id), el('td', unfinished ? running ? `${p.processed_clips || 0}/${p.total_clips ?? '—'} 条已处理` : `可回放 ${p.available_clips || 0} 条 / 共 ${p.total_clips ?? '—'} 条` : `${batch.sources} 条 / ${seconds(batch.video_duration_s)}`),
      el('td', unfinished ? running ? `运行中 · 可回放 ${p.available_clips || 0} 条` : '量化未完成 · 只读可回放' : `完整 ${statuses.complete || 0} · 部分 ${statuses.partial || 0} · 失败 ${statuses.failed || 0}`), el('td', seconds(batch.elapsed_s)));
    const actions = el('td'); actions.append(link('查看骨架与 3D →', batch.run_id)); row.append(actions); $('batchRows').append(row);
  }
  $('noBatches').hidden = all.length > 0;
  // An explicit missing run stays selected so a cleaned URL cannot silently jump to another batch.
  if (!selectedRun && all.length) selectedRun = all[0].run_id;
  const choices = all.map(batch => [batch.run_id, batch.run_id + ' · ' + batchLabel(batch)]);
  if (selectedRun && !all.some(batch => batch.run_id === selectedRun)) choices.unshift([selectedRun, selectedRun + ' · 不存在或已清理']);
  selectOptions($('browseRun'), choices, null, selectedRun);
  notifyRun();
}
function categories() {
  const rows = browseData?.sources || [];
  const first = [...new Set(rows.map(row => row.category?.[0]).filter(Boolean))].sort();
  selectOptions($('category1'), first.map(value => [value, value]), '全部分类');
  secondCategories();
}
function secondCategories() {
  const first = $('category1').value;
  const second = [...new Set((browseData?.sources || []).filter(row => !first || row.category?.[0] === first).map(row => row.category?.[1]).filter(Boolean))].sort();
  selectOptions($('category2'), second.map(value => [value, value]), '全部分类');
}
function renderSources() {
  const first = $('category1').value, second = $('category2').value, query = $('sourceSearch').value.trim().toLowerCase();
  const rows = (browseData?.sources || []).filter(row => (!first || row.category?.[0] === first) && (!second || row.category?.[1] === second) && (!query || [row.id, row.video_id, ...(row.category || [])].filter(Boolean).join(' ').toLowerCase().includes(query)));
  sourcePage = Math.min(sourcePage, Math.max(0, Math.ceil(rows.length / PAGE_SIZE) - 1));
  $('sourceRows').replaceChildren();
  for (const row of rows.slice(sourcePage * PAGE_SIZE, (sourcePage + 1) * PAGE_SIZE)) {
    const tr = el('tr'), name = el('td');
    name.append(el('span', row.video_id || row.id, 'source-name'));
    if (row.video_id && row.video_id !== row.id) name.append(el('small', '片段 ' + row.id, 'source-meta'));
    const clip = row.clip || {}, range = Array.isArray(clip.source_frame_range) ? `帧 [${clip.source_frame_range.join(', ')})` : Number.isFinite(clip.start_s) && Number.isFinite(clip.end_s) ? `[${clip.start_s}, ${clip.end_s}) 秒` : '原视频时间轴';
    tr.append(name, el('td', row.category?.filter(Boolean).join(' / ') || '未提供分类'), el('td', range), el('td', stateNames[row.status] || row.status || '未提供'));
    const action = el('td'); action.append(link('查看骨架与 3D →', selectedRun, row.id)); tr.append(action); $('sourceRows').append(tr);
  }
  $('sourceNotice').textContent = browseData ? `${browseData.sources.length} 条片段 · 当前条件 ${rows.length} 条${browseData.lifecycle === 'in_progress' ? ' · 只读可回放（量化未完成）' : ''}` : selectedRun ? '该批次来源尚未加载。' : '暂无可查看批次。';
  if (browseData && !rows.length) { const tr = el('tr'), td = el('td', browseData.sources.length ? '没有符合当前分类或搜索条件的片段。' : '该批次暂无可回放片段。', 'empty'); td.colSpan = 5; tr.append(td); $('sourceRows').append(tr); }
  $('sourcePage').textContent = rows.length ? `${sourcePage * PAGE_SIZE + 1}–${Math.min((sourcePage + 1) * PAGE_SIZE, rows.length)} / ${rows.length}` : '0 条';
  $('sourcePrev').disabled = sourcePage === 0;
  $('sourceNext').disabled = (sourcePage + 1) * PAGE_SIZE >= rows.length;
}
async function loadSources() {
  const generation = ++browseGeneration, run = selectedRun;
  if (!run) { browseData = null; renderSources(); return; }
  $('sourceNotice').textContent = '正在加载原视频与分类…';
  try {
    const data = await api('/api/batch?run=' + encodeURIComponent(run));
    if (generation !== browseGeneration || run !== selectedRun) return;
    data.sources = (data.sources || []).map(row => ({...row, category: Array.isArray(row.category) ? row.category : []}));
    const next = JSON.stringify(data.sources);
    browseData = data;
    if (sourceSignature !== run + next) { sourceSignature = run + next; categories(); }
    renderSources(); notifyRun();
  } catch (error) {
    if (generation !== browseGeneration || run !== selectedRun) return;
    browseData = null; $('sourceRows').replaceChildren(); renderSources(); $('sourceNotice').textContent = error.message;
  }
}
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const first = !state, data = await api('/api/workbench');
    state = data;
    if (first) { defaults = data.defaults || {}; $('frameLimit').value = defaults.max_image_frames || ''; }
    $('batchCount').textContent = data.batches.length;
    $('sourceCount').textContent = data.batches[0]?.sources ?? '—';
    $('durationCount').textContent = seconds(data.batches[0]?.video_duration_s);
    $('taskCount').textContent = data.jobs.filter(job => job.status === 'running').length;
    $('outputDir').textContent = '结果目录：' + data.output_dir;
    const next = JSON.stringify([data.batches, data.active_runs, data.jobs]);
    if (batchSignature !== next) { batchSignature = next; renderBatches(); $('taskList').replaceChildren(...data.jobs.map(jobCard)); if (!data.jobs.length) $('taskList').append(el('p', '暂无网页任务。命令行批次也会出现在下方列表。', 'empty')); }
    await loadSources(); controls();
  } finally { refreshing = false; }
}
async function action(fn) { try { await fn(); } catch (error) { message(error.message); } finally { controls(); } }
function inputMode() {
  const single = $('inputMode').value === 'single';
  $('singleFields').hidden = !single; $('manifestFields').hidden = single;
  for (const node of $('singleFields').querySelectorAll('input,select')) node.disabled = !single;
  $('manifestPath').disabled = single; $('manifestPath').required = !single;
}
$('inputMode').onchange = inputMode;
$('taskForm').onsubmit = event => {
  event.preventDefault();
  if (pending || !state || state.jobs.some(job => job.status === 'running')) return;
  action(async () => {
    pending = true; controls();
    try {
      const config = {...defaults, max_image_frames: $('frameLimit').value ? Number($('frameLimit').value) : null};
      const body = {kind: 'check', config, config_path: $('configPath').value.trim() || null};
      if ($('inputMode').value === 'manifest') body.manifest_path = $('manifestPath').value.trim();
      else {
        const source = {id: $('sourceId').value.trim(), video_path: $('videoPath').value.trim(), hands_path: $('handsPath').value.trim()};
        for (const [node, key] of [['calibrationPath', 'calibration_path'], ['cameraPath', 'camera_path'], ['rawHandsPath', 'raw_hands_path'], ['timestampMapPath', 'timestamp_map_path'], ['recordingId', 'recording_id'], ['videoId', 'video_id'], ['importId', 'import_id'], ['sourceSha256', 'source_sha256']]) if ($(node).value.trim()) source[key] = $(node).value.trim();
        if (source.source_sha256) source.source_sha256 = source.source_sha256.toLowerCase();
        body.sources = [source];
      }
      await api('/api/jobs', body); message('任务已提交。进度按片段更新，结果会保存到新的量化批次。'); await refresh();
    } finally { pending = false; }
  });
};
$('browseRun').onchange = () => { selectedRun = $('browseRun').value; sourcePage = 0; browseData = null; notifyRun(); action(loadSources); };
$('category1').onchange = () => { sourcePage = 0; secondCategories(); renderSources(); };
$('category2').onchange = () => { sourcePage = 0; renderSources(); };
$('sourceSearch').oninput = () => { sourcePage = 0; renderSources(); };
$('sourcePrev').onclick = () => { sourcePage--; renderSources(); };
$('sourceNext').onclick = () => { sourcePage++; renderSources(); };
$('refresh').onclick = () => action(refresh);
action(refresh);
setInterval(() => { if (!document.hidden) action(refresh); }, 3000);
