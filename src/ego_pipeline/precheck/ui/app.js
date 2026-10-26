const raw = document.querySelector('#raw');
const modules = ['precheck', 'metrics', 'hand-qc', 'caption'];
const frames = Object.fromEntries(['metrics', 'hand-qc', 'caption'].map(name => [name, document.getElementById(`${name}-frame`)]));
const initialParams = new URLSearchParams(location.search);
const initialModule = modules.includes(location.hash.slice(1)) ? location.hash.slice(1) :
  initialParams.has('qc_view') ? 'hand-qc' : modules.includes(document.body.dataset.defaultModule) ? document.body.dataset.defaultModule : 'precheck';
const runs = {};
const sourceIds = {};
const runOwner = ['hand-qc', 'caption'].includes(initialParams.get('run_scope')) ? initialParams.get('run_scope') : initialParams.has('qc_view') ? 'hand-qc' : initialModule;
if (runOwner === 'hand-qc' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(initialParams.get('id') || '')) sourceIds['hand-qc'] = initialParams.get('id');
if (initialParams.has('run') && ['hand-qc', 'caption'].includes(runOwner)) {
  runs[runOwner] = initialParams.get('run');
  // Keep the batch owner explicit when a user changes tabs and reloads the shell.
  const url = new URL(location.href); url.searchParams.set('run_scope', runOwner);
  history.replaceState(null, '', url.pathname + url.search + url.hash);
}
let rawLoaded = false;

async function load() {
  const label = document.getElementById('batch');
  try {
    const response = await fetch('/api/batch');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '技术扫描批次请求失败');
    label.textContent = data.snapshot ? `${data.name} / ${data.snapshot} · ${data.rows.length} 条` : '尚未加载新版原始扫描批次';
    const rows = document.getElementById('rows');
    rows.replaceChildren();
    for (const item of data.rows) {
      const tr = document.createElement('tr');
      for (const value of [item.name, item.duration_s, item.routes.handpose.decision, item.metric_computation_status]) {
        const td = document.createElement('td'); td.textContent = String(value ?? '缺测'); tr.append(td);
      }
      const td = document.createElement('td'), button = document.createElement('button');
      button.textContent = '查看数值';
      button.onclick = async () => {
        try {
          const response = await fetch(`/api/report/${encodeURIComponent(item.source_id)}?snapshot=${encodeURIComponent(data.snapshot)}`);
          const result = await response.json();
          if (!response.ok) throw new Error(result.error || '数值报告读取失败');
          const detail = document.getElementById('detail'); detail.hidden = false;
          detail.querySelector('pre').textContent = JSON.stringify(result, null, 2);
          detail.querySelector('video').src = `/media/${encodeURIComponent(item.source_id)}?snapshot=${encodeURIComponent(data.snapshot)}`;
        } catch (error) { label.textContent = error.message; }
      };
      td.append(button); tr.append(td); rows.append(tr);
    }
    rawLoaded = true;
  } catch (error) { label.textContent = `技术扫描加载失败：${error.message}`; }
}
function targetFor(name) {
  const url = new URL(name === 'metrics' ? '/metrics' : name === 'caption' ? '/caption/' : initialParams.get('qc_view') === 'tasks' ? '/hand-qc/' : '/hand-qc/review', location.origin);
  if (runs[name]) url.searchParams.set('run', runs[name]);
  if (name === 'hand-qc' && initialParams.get('qc_view') !== 'tasks' && sourceIds[name]) url.searchParams.set('id', sourceIds[name]);
  return url.pathname + url.search;
}
function show() {
  const selected = modules.includes(location.hash.slice(1)) ? location.hash.slice(1) : initialModule;
  raw.hidden = selected !== 'precheck';
  const title = document.getElementById('module-title');
  if (title) title.textContent = {'precheck':'原始数值','metrics':'条件选数','hand-qc':'Handpose 标注','caption':'Caption 标注'}[selected];
  for (const link of document.querySelectorAll?.('nav a[href]') || []) {
    const active = link.getAttribute('href') === '#' + selected;
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current');
  }
  for (const [name, frame] of Object.entries(frames)) {
    frame.hidden = name !== selected;
    if (name === selected) {
      if (!frame.getAttribute('src')) frame.src = targetFor(name);
    } else if (frame.contentWindow) frame.contentWindow.postMessage({type: name === 'caption' ? 'caption-pause' : 'qc-pause'}, location.origin);
  }
  if (selected === 'precheck') { if (!rawLoaded) load(); }
  else raw.querySelectorAll('video').forEach(video => video.pause());
}
window.addEventListener('message', event => {
  if (event.origin !== location.origin || event.source !== frames['hand-qc'].contentWindow || frames['hand-qc'].hidden) return;
  const data = event.data;
  if (!data || data.type !== 'qc-context' || !['tasks', 'review'].includes(data.view) || typeof data.run !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(data.run)) return;
  if (data.source_id != null && (typeof data.source_id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(data.source_id))) return;
  runs['hand-qc'] = data.run;
  if (data.source_id) sourceIds['hand-qc'] = data.source_id; else delete sourceIds['hand-qc'];
  const url = new URL(location.href); url.searchParams.set('run', data.run); url.searchParams.set('run_scope', 'hand-qc'); url.searchParams.set('qc_view', data.view); url.searchParams.delete('qc_tab');
  if (data.source_id && data.view === 'review') url.searchParams.set('id', data.source_id); else url.searchParams.delete('id');
  history.replaceState(null, '', url.pathname + url.search + url.hash);
});
document.getElementById('refresh').addEventListener('click', load);
window.addEventListener('hashchange', show);
if (!modules.includes(location.hash.slice(1))) location.hash = initialModule;
show();
