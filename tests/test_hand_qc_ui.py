"""原四区回放的行为回归：原PTS、补全骨架、窗口数值与跨源请求。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def test_original_four_views_and_controls_are_present_without_retired_review():
    html = (ROOT / "src/ego_pipeline/hand_qc/ui.html").read_text()
    for key in ("originalFrame", "overlay", "handScene", "worldScene", "sceneSkeleton", "sceneAxes",
                "sceneTrajectory", "sceneDistances", "resetScene", "speed", "jumpTime", "frameIndex",
                "distanceHistogram", "statisticsTable", "metricElement", "values"):
        assert f'id="{key}"' in html
    assert 'aria-label="同步标注视图"' in html
    assert "虚线为补全" in html
    assert "当前加载的播放窗口" in html
    assert all(key not in html for key in ('id="events"', 'id="saveAudit"', 'id="reviewer"'))


def test_frame_navigation_paused_scrub_source_races_and_window_metrics():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    script = (ROOT / "src/ego_pipeline/hand_qc/static/viewer.js").read_text().rsplit(
        "initialize().catch", 1)[0]
    harness = r"""
const vm=require('node:vm'),assert=require('node:assert/strict');
const script=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const nodes=new Map(),messages=[],sceneCalls=[],drawCalls=[];
function element(tag='div'){
 const n={tag,children:[],style:{},hidden:false,disabled:false,checked:true,value:'',options:[],
  selectedIndex:0,width:800,height:170,textContent:'',listeners:new Map(),attributes:new Map(),
  append(...items){this.children.push(...items);if(this.tag==='select'){this.options.push(...items);if(!this.value&&items[0])this.value=String(items[0].value)}},
  replaceChildren(...items){this.children=[];this.options=[];this.value='';this.append(...items)},
  getContext(){return graphics},scrollIntoView(){},getBoundingClientRect(){return {left:0,width:800}},
  addEventListener(name,fn){this.listeners.set(name,fn)},getAttribute(name){return this.attributes.get(name)},
  removeAttribute(name){this.attributes.delete(name);if(name==='src')this.src=''},load(){},
  pause(){this.paused=true;this.pauseCalls=(this.pauseCalls||0)+1},play(){this.paused=false;this.listeners.get('play')?.();return Promise.resolve()}};
 return n;
}
const graphics={clearRect(){},drawImage(){drawCalls.push('original')},setLineDash(values){drawCalls.push(values)},
 beginPath(){},moveTo(){},lineTo(){},stroke(){},arc(){},fill(){},fillRect(){},fillText(){}};
function get(id){if(!nodes.has(id))nodes.set(id,element(['source','variant','metric','metricElement','sceneMode','distributionMetric','speed'].includes(id)?'select':'div'));return nodes.get(id)};
const video=get('video');video.paused=true;video.currentTime=7.1;video.videoWidth=640;video.videoHeight=360;
get('variant').value='exported';get('variant').options=[{},{}];get('metric').value='bone_length';get('distributionMetric').value='camera_left';
get('source').options=[{value:'alpha'},{value:'beta'}];get('source').value='alpha';
const parent={postMessage:(data)=>messages.push(data)};
const context={URL,URLSearchParams,AbortController,document:{getElementById:get,createElement:element},
 location:{origin:'http://localhost',search:'?run=test&id=beta&frame=2'},history:{replaceState(){}},parent,
 window:{addEventListener:(name,fn)=>get('window').listeners.set(name,fn)},
 fetch:async()=>{throw Error('unexpected request')}};
vm.createContext(context);vm.runInContext(script,context);context.calls=sceneCalls;context.messages=messages;
const frame=(i,t)=>({frame_index:i,source_frame_index:100+i,timestamp_s:t,end_s:t+.05,image_status:'checked',
 hands:['left','right'].map((side,h)=>({side,valid:true,inferred:h===1,segment_id:1,projected:[[1,2],[4,5]],
 metrics:{bone_length:{values:[h+1,h+2],valid:[true,true],element_ids:[1,2],element_kind:'bone',unit:'m',reasons:[null,null],method_version:'v4'}}})),
 geometry:{valid:[true,true],inferred:[false,true],distances:{camera_left:i+1,camera_right:i+2,left_right:.2},motion:{left_speed:i+.2},camera:{valid:true,position:[0,0,0],rotation:[[1,0,0],[0,1,0],[0,0,1]],segment_id:0},raw:{distances:{camera_left:100+i}}}});
context.a=frame(0,7);context.b=frame(1,7.05);context.c=frame(2,7.1);
vm.runInContext("batch={run_id:'test',sources:[{id:'alpha'},{id:'beta'}]};activeRun='test';report={source_id:'alpha',start_s:7,end_s:7.15,vision:{video:{first_pts_s:7},projection:{enabled:true}},geometry:{frame_count:3,hand_scale:{unit:'m'},raw_hand_scale:{unit:'m'}}};frames=[a,b,c];windowStart=7;windowEnd=7.15;scene={update:(f,m)=>calls.push({frame:f,metadata:m}),clear(){},setOptions(){},setMode(){},reset(){}};bind();populateElements()",context);
(async()=>{
 await vm.runInContext('sync(7.1)',context);
 assert.equal(vm.runInContext('current.frame_index',context),2);
 assert.equal(vm.runInContext('origin()',context),0,'first_pts must not be applied as a second offset');
 assert.equal(sceneCalls.at(-1).metadata.frames.length,3);
 assert.equal(sceneCalls.at(-1).metadata.projection.enabled,true);
 assert(drawCalls.some(x=>Array.isArray(x)&&x.join(',')==='7,5'),'inferred skeleton must be dashed');
 assert(drawCalls.includes('original'),'original no-overlay canvas must follow the video');
 assert.equal(get('frameDistances').textContent.includes('3.0000'),true);
 vm.runInContext('windowStatistics()',context);
 const table=get('statisticsTable').children[0];assert.equal(table.children.length,4);
 const extreme=table.children[1].children[2].children[0];assert.equal(extreme.textContent,'1.0000');
 context.fetch=async(url)=>({ok:true,json:async()=>url.includes('/api/frame?')?context.c:{frames:[context.a,context.b,context.c]}});
 await vm.runInContext('seekFrame({index:2})',context);
 assert.equal(video.currentTime,7.1,'exact seek uses original PTS when no preview map exists');
 get('still').onload();assert.equal(get('still').style.display,'block');
 await video.listeners.get('seeked')();assert.equal(get('still').style.display,'block');
 video.currentTime=7.05;video.listeners.get('seeking')();await video.listeners.get('seeked')();
 assert.equal(get('still').style.display,'none');assert.equal(vm.runInContext('current.frame_index',context),1);
 // Endpoints retain the actual last frame, never a blank tail or an interior gap.
 vm.runInContext('pinnedFrame=null',context);video.duration=7.15;video.ended=true;video.currentTime=7.15;
 context.c.source_end_s=7.15;await vm.runInContext('sync(7.15)',context);
 assert.equal(vm.runInContext('current.frame_index',context),2,'normal ended keeps last skeleton and values');
 video.ended=false;video.currentTime=7.1;await vm.runInContext('sync(7.1)',context);
 assert.equal(vm.runInContext('current.frame_index',context),2,'manual seek to last real timestamp still works');
 vm.runInContext('frames=[a]',context);video.ended=true;video.currentTime=7.15;
 await vm.runInContext('sync(7.15)',context);
 assert.equal(vm.runInContext('current.frame_index',context),2,'endpoint loads last row if outside current cache');
 vm.runInContext('frames=[a,b,c];report.end_s=7.4;windowEnd=7.4',context);
 context.c.end_s=7.4;context.c.source_end_s=7.12;video.duration=7.4;video.currentTime=7.4;
 await vm.runInContext('sync(7.4)',context);assert.equal(vm.runInContext('current',context),null,'blank video tail is not filled');
 video.ended=false;video.currentTime=7.2;await vm.runInContext('sync(7.2)',context);
 assert.equal(vm.runInContext('current',context),null,'source_end_s wins over extended annotation end_s');
 video.ended=false;context.a.source_end_s=7.03;video.currentTime=7.04;
 await vm.runInContext('sync(7.04)',context);assert.equal(vm.runInContext('current',context),null,'interior observation gap stays empty');
 context.a.source_end_s=7.05;context.c.source_end_s=7.15;context.c.end_s=7.15;
 vm.runInContext('report.end_s=7.15;windowEnd=7.15',context);video.duration=7.15;
 const pause=video.pauseCalls||0;
 get('window').listeners.get('message')({origin:'http://elsewhere',source:parent,data:{type:'qc-pause'}});assert.equal(video.pauseCalls,pause);
 get('window').listeners.get('message')({origin:'http://localhost',source:parent,data:{type:'qc-pause'}});assert.equal(video.pauseCalls,pause+1);
 const pending=new Map();context.fetch=async(url)=>url.includes('/api/source?')?await new Promise(resolve=>pending.set(new URL(url,'http://localhost').searchParams.get('id'),resolve)):{ok:true,json:async()=>({frames:[context.a,context.b,context.c]})};
 const response=id=>({ok:true,json:async()=>({source_id:id,status:'complete',start_s:7,end_s:7.15,vision:{},geometry:{frame_count:3}})});
 get('source').value='alpha';const alpha=vm.runInContext('selectSource()',context);
 get('source').value='beta';get('source').selectedIndex=1;const beta=vm.runInContext('selectSource()',context);
 pending.get('beta')(response('beta'));await beta;pending.get('alpha')(response('alpha'));await alpha;
 assert.equal(vm.runInContext('report.source_id',context),'beta');assert.match(video.src,/id=beta/);
 assert.equal(messages.at(-1).source_id,'beta');
 vm.runInContext('draw(null)',context);
 assert.equal(get('values').children.length,0,'gap must not show previous frame values');
 assert.equal(get('metricCards').children.length,0);
 assert.equal(get('frameDistances').textContent,'');
 assert.equal(get('prev').disabled,true);
 vm.runInContext("report.vision={timestamp_mapping:{source_to_media_offset_s:7}}",context);
 assert.equal(vm.runInContext('origin()',context),7,'explicit preview mapping is authoritative');
 // A pending window can be shared only while it covers the requested time.
 const windows=new Map(),windowCalls=[];
 context.near=frame(200,10);context.far=frame(1600,80);context.nextNear=frame(220,11);
 context.fetch=url=>new Promise(resolve=>{const start=Number(new URL(url,'http://localhost').searchParams.get('start'));windowCalls.push(start);windows.set(start,resolve)});
 const ok=body=>({ok:true,json:async()=>body});
 vm.runInContext("report={source_id:'alpha',start_s:0,end_s:100,vision:{},geometry:{frame_count:2001}};frames=[];current=null;pinnedFrame=null;windowStart=-Infinity;windowEnd=-Infinity;windowPromise=null;pendingWindow=null",context);
 video.paused=true;video.ended=false;video.duration=100;
 const oldWindow=vm.runInContext('sync(10)',context),newWindow=vm.runInContext('sync(80)',context);
 assert.deepEqual(windowCalls,[9,79],'paused cross-window scrub must start a new request');
 windows.get(79)(ok({frames:[context.far]}));await newWindow;
 assert.equal(vm.runInContext('current.frame_index',context),1600);
 windows.get(9)(ok({frames:[context.near]}));await oldWindow;
 assert.equal(vm.runInContext('current.frame_index',context),1600,'late old window must not clear or replace new seek');
 assert.equal(vm.runInContext('windowStart',context),79);
 windowCalls.length=0;windows.clear();
 vm.runInContext('frames=[];windowStart=-Infinity;windowEnd=-Infinity',context);
 const sharedA=vm.runInContext('sync(10)',context),sharedB=vm.runInContext('sync(11)',context);
 assert.deepEqual(windowCalls,[9],'overlapping targets may share one pending window');
 windows.get(9)(ok({frames:[context.near,context.nextNear]}));await Promise.all([sharedA,sharedB]);
 assert.equal(vm.runInContext('current.frame_index',context),220,'latest target wins within a shared window');
 // A delayed endpoint lookup cannot repaint over a newer native media seek.
 let resolveFrame;
 context.fetch=url=>{assert.match(url,/\/api\/frame\?/);return new Promise(resolve=>{resolveFrame=resolve})};
 vm.runInContext("report={source_id:'alpha',start_s:7,end_s:7.15,vision:{},geometry:{frame_count:3}};frames=[a,b];pinnedFrame=null;windowStart=7;windowEnd=7.15",context);
 video.currentTime=7.15;video.duration=7.15;video.ended=true;
 const lateEnd=vm.runInContext('sync(7.15)',context);
 video.ended=false;video.currentTime=7.05;video.listeners.get('seeking')();await vm.runInContext('sync(7.05)',context);
 resolveFrame(ok(context.c));await lateEnd;
 assert.equal(vm.runInContext('current.frame_index',context),1,'late endpoint must not cover a newer paused seek');
 assert.equal(video.currentTime,7.05);
 assert.equal(get('still').style.display,'none');
 // The same invalidation also covers explicit frame requests and their still images.
 const lateExact=vm.runInContext('seekFrame({index:2})',context);
 video.currentTime=7.05;video.listeners.get('seeking')();await vm.runInContext('sync(7.05)',context);
 resolveFrame(ok(context.c));await lateExact;
 assert.equal(vm.runInContext('current.frame_index',context),1);
 assert.equal(video.currentTime,7.05,'stale exact-frame response must not move media time');
 assert.equal(get('still').style.display,'none','stale exact-frame response must not restore its still');
 // Reopening the viewer consumes the source id, not the first row in the batch.
 assert.equal(vm.runInContext("initialParams.get('id')",context),'beta');
 const sourceCalls=[];
 context.fetch=async url=>{
  if(url.includes('/api/batch'))return ok({run_id:'test',sources:[{id:'alpha'},{id:'beta'}]});
  if(url.includes('/api/source?')){const id=new URL(url,'http://localhost').searchParams.get('id');sourceCalls.push(id);return ok({source_id:id,start_s:7,end_s:7.15,vision:{},geometry:{frame_count:3}})}
  if(url.includes('/api/frames?'))return ok({frames:[context.a,context.b,context.c]});
  throw Error('unexpected initialization request '+url);
 };
 const reopen=async id=>{
  get('source').replaceChildren();get('source').selectedIndex=0;sourceCalls.length=0;
  if(id===null)vm.runInContext("initialParams.delete('id')",context);
  else {context.requestedId=id;vm.runInContext("initialParams.set('id',requestedId)",context)}
  vm.runInContext("initialParams.delete('frame');initialParams.delete('time')",context);
  await vm.runInContext('initialize()',context);
 };
 await reopen('deleted');
 assert.deepEqual(sourceCalls,[],'missing explicit source must never silently load another video');
 assert.equal(vm.runInContext('report',context),null);assert.equal(vm.runInContext('frames.length',context),0);
 assert.equal(video.src,'');assert.equal(get('source').value,'');assert.equal(get('source').selectedIndex,-1);
 assert.equal(get('source').disabled,false,'users can manually pick a surviving source');
 assert.equal(get('annotationContent').hidden,true);assert.equal(get('values').children.length,0);
 assert.match(get('notice').textContent,/没有找到原来源 deleted/);
 await reopen('beta');assert.deepEqual(sourceCalls,['beta']);assert.equal(vm.runInContext('report.source_id',context),'beta');
 await reopen(null);assert.deepEqual(sourceCalls,['alpha']);assert.equal(vm.runInContext('report.source_id',context),'alpha');
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    result = subprocess.run([node, "-e", harness], input=json.dumps(script), capture_output=True,
                            text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_hand_view_framing_covers_both_slots_without_resetting_for_side_switches():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    path = json.dumps(str(ROOT / "src/ego_pipeline/hand_qc/static/scene_math.js"))
    script = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const m=await import('data:text/javascript;base64,'+readFileSync(PATH).toString('base64'));
const points=(scale,position)=>Array.from({length:21},(_,i)=>[
 position[0]+i*.004*scale,position[1]-i*.003*scale,position[2]+(i%2)*.025*scale]);
const hands=[points(1,[2,3,4]),points(1.1,[20,-10,50])];
const frame=valid=>({hands:valid.map(value=>({valid:value})),geometry:{joints_camera:hands}});
const left=frame([true,false]),right=frame([false,true]);
const extent=Math.max(m.handExtent(left),m.handExtent(right));
const first=m.handSlotLayout(extent),next=m.handSlotLayout(m.handExtent(right),first.size);
assert.deepEqual(next.bounds,first.bounds,'left/right availability must not move fitted bounds');
assert.equal(next.grows,false,'side switch keeps manual OrbitControls framing');
assert.equal(m.handSlotLayout(extent*1.1,first.size).grows,false,'minor size jitter must not reset view');
assert.equal(m.handSlotLayout(extent*2,first.size).grows,true,'a large scale change can safely refit');
assert.equal(m.handExtent(frame([false,false])),0,'invalid hand arrays are not invented observations');
const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
for(const aspect of [580/260,1,.7]) {
 const fit=m.perspectiveFit(...first.bounds,{aspect,fill:.76});
 for(let h=0;h<2;h++)for(const p of m.centeredHand(hands[h],[(h?1:-1)*first.size*1.1,0,0])) {
  const relative=m.subtract(p,fit.center),depth=fit.distance-dot(relative,fit.backward);
  const x=Math.abs(dot(relative,fit.right)/(depth*Math.tan(20*Math.PI/180)*aspect));
  const y=Math.abs(dot(relative,fit.screenUp)/(depth*Math.tan(20*Math.PI/180)));
  assert.ok(x<.760001&&y<.760001,'either observed hand must stay within the viewport');
 }
}
""".replace("PATH", path)
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True,
                            text=True, timeout=15)
    assert result.returncode == 0, result.stderr
