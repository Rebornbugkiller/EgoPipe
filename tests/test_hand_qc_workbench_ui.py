"""工作台保留批次、分类导航和任务草稿；不依赖浏览器或真实数据。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "src/ego_pipeline/hand_qc/static/workbench.js"
HTML = SCRIPT.parent.parent / "workbench.html"


def test_workbench_preserves_original_layout_and_available_controls():
    html = HTML.read_text()
    assert 'class="shell"' in html and 'class="stats"' in html and 'class="layout"' in html
    assert 'id="taskForm"' in html and 'id="taskList"' in html and 'id="batchRows"' in html
    assert 'id="sourceBrowser"' in html and 'id="category1"' in html and 'id="category2"' in html
    assert '/hand-qc/static/workbench.js' in html
    assert not any(token in html for token in ('id="evaluation"', 'id="calibrate"', 'id="evalRun"', 'id="eventCount"'))


def test_workbench_batch_navigation_filtering_forms_and_async_guards():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    harness = r"""
const vm=require('node:vm'),assert=require('node:assert/strict');
const script=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
class Element {
 constructor(tag='div'){this.tag=tag;this.value='';this.textContent='';this.children=[];this.disabled=false;this.hidden=false;this.required=false;this.attrs={};}
 append(...items){this.children.push(...items)}
 replaceChildren(...items){this.children=[...items]}
 setAttribute(k,v){this.attrs[k]=v}
 querySelectorAll(){return []}
 set innerHTML(v){throw Error('unsafe HTML rendering')}
}
const tick=()=>new Promise(resolve=>setImmediate(resolve));
async function settle(){for(let i=0;i<8;i++)await tick()}
const source=(i,category=['厨房','切菜'])=>({id:'clip-'+i,video_id:'video-'+Math.floor(i/2),category,status:'complete',clip:{source_frame_range:[i*10,i*10+10]}});
function setup(search='', custom={}) {
 const nodes=new Map();const get=id=>{if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id)};
 get('inputMode').value='single';
 const requests=[],messages=[],calls=[];
 const data={token:'csrf',defaults:{max_gap_s:.2,max_image_frames:null,row_group_size:4096},output_dir:'/out',jobs:[],batches:[{run_id:'z-complete',sources:30,statuses:{complete:30},video_duration_s:60,elapsed_s:3}],active_runs:[{run_id:'a-active',lifecycle:'in_progress',progress:{available_clips:1,processed_clips:1,total_clips:3}}]};
 const rows={'z-complete':{run_id:'z-complete',sources:Array.from({length:30},(_,i)=>source(i,i<26?['厨房','切菜']:['装配','螺丝']))},'a-active':{run_id:'a-active',lifecycle:'in_progress',sources:[source(99)]}};
 const fetch=async(url,options={})=>{
  calls.push(url);
  if(options.method==='POST'){requests.push({url,body:JSON.parse(options.body),headers:options.headers});return custom.post?custom.post(url,options):{ok:true,json:async()=>({id:'job-new'})}}
  if(url==='/hand-qc/api/workbench')return {ok:true,json:async()=>data};
  const run=new URL(url,'http://localhost').searchParams.get('run');
  if(custom.batch)return custom.batch(run,rows);
  return {ok:!!rows[run],json:async()=>rows[run]||{error:'该旧批次已清理'}};
 };
 const window={};const context={URL,URLSearchParams,location:{search,href:'http://localhost/hand-qc/'+search,origin:'http://localhost'},history:{replaceState(...args){calls.push(args.at(-1))}},parent:{postMessage(v){messages.push(v)}},window,document:{hidden:false,getElementById:get,createElement:tag=>new Element(tag)},fetch,setInterval(){},Date,Map,Set};
 vm.createContext(context);vm.runInContext(script,context);
 return {context,nodes,get,requests,messages,calls,data,rows,read:code=>vm.runInContext(code,context)};
}
(async()=>{
 const app=setup();await settle();
 assert.equal(app.get('batchCount').textContent,1);
 assert.equal(app.get('sourceCount').textContent,30);
 assert.equal(app.get('durationCount').textContent,'60.0 秒');
 assert.equal(app.get('batchRows').children.length,2,'unfinished and finished batches stay visible');
 const activeBatch=()=>app.get('batchRows').children.find(row=>row.children[0].textContent==='a-active');
 assert.equal(activeBatch().children[2].textContent,'量化未完成 · 只读可回放','an unfinished directory is not evidence of a running process');
 assert.match(activeBatch().children[1].textContent,/可回放 1 条/);assert.doesNotMatch(activeBatch().children[1].textContent,/已处理/);
 assert.equal(app.get('taskCount').textContent,0);
 assert.match(app.get('browseRun').children.find(option=>option.value==='a-active').textContent,/量化未完成/);
 app.data.jobs=[{id:'job-elsewhere',status:'running',run_id:'different-run',created_s:1,progress:{phase:'准备输入',completed:0,total:5}}];await app.read('refresh()');
 assert.equal(activeBatch().children[2].textContent,'量化未完成 · 只读可回放','a running job for another batch cannot label this batch running');
 assert.equal(app.get('taskCount').textContent,1);
 app.data.jobs=[{id:'job-active',status:'running',run_id:'a-active',created_s:1,progress:{phase:'量化中',completed:1,total:3}}];await app.read('refresh()');
 assert.match(activeBatch().children[2].textContent,/^运行中/,'a matching running job supports the running label');
 assert.match(activeBatch().children[1].textContent,/1\/3 条已处理/);
 assert.match(app.get('taskList').children[0].children[2].textContent,/量化中.*已结束 1\/3 条/,'real job progress stays visible');
 app.data.jobs=[{id:'job-active',status:'interrupted',run_id:'a-active',created_s:1}];await app.read('refresh()');
 assert.equal(activeBatch().children[2].textContent,'量化未完成 · 只读可回放','an interrupted job does not stay running');
 app.data.jobs=[];await app.read('refresh()');

 assert.equal(app.get('sourceRows').children.length,25);
 assert.equal(app.get('sourcePage').textContent,'1–25 / 30');
 app.get('sourceNext').onclick();assert.equal(app.get('sourceRows').children.length,5);
 assert.equal(app.get('sourceRows').children[0].children.at(-1).children[0].href,'/hand-qc/review?run=z-complete&id=clip-25');
 app.get('category1').value='装配';app.get('category1').onchange();
 assert.equal(app.get('sourceRows').children.length,4);
 assert.equal(app.get('category2').children[1].value,'螺丝');
 app.get('sourceSearch').value='clip-28';app.get('sourceSearch').oninput();assert.equal(app.get('sourceRows').children.length,1);
 app.get('sourceId').value='draft';app.get('videoPath').value='/data/v.mp4';app.get('handsPath').value='/data/h.npz';
 await app.read('refresh()');assert.equal(app.get('sourceId').value,'draft','polling must not reset input drafts');
 assert.equal(app.get('sourceSearch').value,'clip-28');assert.equal(app.get('category1').value,'装配');
 app.get('videoId').value='formal-video';app.get('importId').value='formal-import';app.get('sourceSha256').value='a'.repeat(64);
 app.get('cameraPath').value='/data/c.npz';
 app.get('taskForm').onsubmit({preventDefault(){}});app.get('taskForm').onsubmit({preventDefault(){}});await settle();
 assert.equal(app.requests.length,1,'duplicate submit cannot start a second job');
 assert.equal(app.requests[0].url,'/hand-qc/api/jobs');assert.equal(app.requests[0].headers['X-QC-Token'],'csrf');
 const request=app.requests[0].body;assert.equal(request.kind,'check');assert.equal(request.sources[0].video_id,'formal-video');assert.equal(request.sources[0].camera_path,'/data/c.npz');assert.equal(request.sources[0].source_sha256,'a'.repeat(64));
 assert.equal(request.config.max_gap_s,.2);assert.ok(!('split' in request.sources[0]));
 app.get('inputMode').value='manifest';app.get('inputMode').onchange();assert.equal(app.get('singleFields').hidden,true);assert.equal(app.get('manifestPath').required,true);
 app.get('manifestPath').value='/data/list.jsonl';app.get('taskForm').onsubmit({preventDefault(){}});await settle();assert.equal(app.requests.at(-1).body.manifest_path,'/data/list.jsonl');
 assert.ok(!('sources' in app.requests.at(-1).body));
 const missing=setup('?run=deleted');await settle();assert.equal(missing.get('browseRun').value,'deleted');assert.match(missing.get('visualizationLink').href,/run=deleted$/);assert.equal(missing.get('sourceNotice').textContent,'该旧批次已清理');assert.equal(missing.get('sourceRows').children.length,0);
 const waiting=new Map();const race=setup('?run=z-complete',{batch:async(run,rows)=>await new Promise(resolve=>waiting.set(run,()=>resolve({ok:true,json:async()=>rows[run]})))});await settle();
 race.get('browseRun').value='a-active';race.get('browseRun').onchange();await settle();
 waiting.get('a-active')();await settle();assert.match(race.get('sourceNotice').textContent,/只读可回放/);assert.doesNotMatch(race.get('sourceNotice').textContent,/运行中/);
 waiting.get('z-complete')();await settle();assert.equal(race.read('browseData.run_id'),'a-active');assert.match(race.get('openSelected').href,/run=a-active$/);
 assert.equal(race.get('sourceRows').children[0].children.at(-1).children[0].href,'/hand-qc/review?run=a-active&id=clip-99');
 assert.ok(!app.calls.some(url=>typeof url==='string'&&/statistics|export-geometry|distance-samples|evaluate/.test(url)),'workbench must not call retired bulk/quality endpoints');
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    result = subprocess.run([node, "-e", harness], input=json.dumps(SCRIPT.read_text()), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
