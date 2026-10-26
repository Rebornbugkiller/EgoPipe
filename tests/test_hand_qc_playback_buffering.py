"""慢窗口、播放意图和轻量回放的真实前端行为回归。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def test_slow_playback_prefetch_buffer_resume_and_full_paused_values():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    root = Path(__file__).parents[1]
    script = (root / "src/ego_pipeline/hand_qc/static/viewer.js").read_text().rsplit(
        "initialize().catch", 1
    )[0]
    harness = r"""
const vm=require('node:vm'),assert=require('node:assert/strict');
const script=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
let clock=1000,tableRebuilds=0,sceneFrames=[],plays=0;
const windowListeners=new Map();
const nodes=new Map(),graphics={clearRect(){},drawImage(){},setLineDash(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},arc(){},fill(){},fillRect(){},fillText(){}};
function element(tag='div') { return {tag,style:{},children:[],options:[],value:'',checked:true,disabled:false,width:800,height:170,listeners:new Map(),
 append(...items){this.children.push(...items);if(tag==='select'){this.options.push(...items);if(!this.value&&items[0])this.value=String(items[0].value)}},
 replaceChildren(...items){if(this===get('values'))tableRebuilds++;this.children=[];this.options=[];this.value='';this.append(...items)},
 getContext(){return graphics},addEventListener(name,fn){this.listeners.set(name,fn)},removeAttribute(){},load(){},scrollIntoView(){},getBoundingClientRect(){return {left:0,width:800}},
 pause(){this.paused=true},play(){plays++;this.paused=false;this.listeners.get('play')?.();return Promise.resolve()}}; }
function get(id){if(!nodes.has(id))nodes.set(id,element(['source','variant','metric','metricElement','distributionMetric'].includes(id)?'select':'div'));return nodes.get(id)}
const video=get('video');video.paused=false;video.currentTime=2;video.duration=100;video.playbackRate=1;video.videoWidth=640;video.videoHeight=360;
get('variant').value='exported';get('metric').value='bone_length';get('distributionMetric').value='camera_left';
const requests=[];
const context={URL,URLSearchParams,AbortController,Date:{now:()=>clock},document:{getElementById:get,createElement:element},
 location:{origin:'http://localhost',search:'?run=test'},history:{replaceState(){}},parent:{postMessage(){}},window:{addEventListener:(name,fn)=>windowListeners.set(name,fn)},
 fetch:(url,options)=>new Promise((resolve,reject)=>{const request={url,options,resolve,reject};requests.push(request);options?.signal?.addEventListener('abort',()=>{const e=Error('aborted');e.name='AbortError';reject(e)})})};
vm.createContext(context);vm.runInContext(script,context);context.sceneFrames=sceneFrames;
const metric=value=>({values:[value],element_ids:[1],unit:'m',element_kind:'bone',reasons:[null],method_version:'v4'});
const frame=(i,t,metrics={bone_length:metric(i)})=>({frame_index:i,source_frame_index:i,timestamp_s:t,end_s:t+.1,image_status:'checked',
 hands:['left','right'].map(side=>({side,valid:true,inferred:false,segment_id:0,projected:[[1,2]],metrics})),
 geometry:{distances:{camera_left:1,camera_right:2,left_right:1},motion:{},camera:{valid:false}}});
context.f20=frame(20,2);context.f21=frame(21,2.1);context.f31=frame(31,3.1);context.f50=frame(50,5);
context.f51=frame(51,5.1);context.f90=frame(90,9);context.f98=frame(98,9.8);
const evaluate=code=>vm.runInContext(code,context),ok=body=>({ok:true,json:async()=>body});
const settle=async()=>{for(let i=0;i<12;i++)await Promise.resolve()};
evaluate("report={source_id:'alpha',start_s:0,end_s:100,vision:{},geometry:{frame_count:1000,hand_scale:{unit:'m'}}};frames=[f20,f21,f31,f50,f51,f90,f98];windowStart=0;windowEnd=5;scene={update:(f)=>sceneFrames.push(f?.frame_index??null),clear(){}};bind();playbackIntent=true");
(async()=>{
 // Prefetch starts two seconds before the edge and does not block cached skeletons.
 video.currentTime=3.1;await evaluate('sync(3.1)');
 assert.equal(requests.length,1);assert.equal(evaluate('current.frame_index'),31);assert.equal(video.paused,false);
 const query=new URL(requests[0].url,'http://localhost').searchParams;
 assert.equal(query.get('detail'),'playback');assert.equal(query.get('metric'),'bone_length');
 video.currentTime=5.1;const buffered=evaluate('sync(5.1)');
 assert.equal(evaluate('current'),null,'an old skeleton must clear at a missing window');
 assert.equal(video.paused,true,'media and skeleton buffer together');
 assert.equal(requests.length,1,'playback never supersedes a slow prefetch');
 requests[0].resolve(ok({detail:'playback',frames:[context.f31,context.f50,context.f51,context.f90,context.f98]}));await buffered;
 assert.equal(evaluate('current.frame_index'),51);assert.equal(video.paused,false);assert.equal(plays,1);
 video.listeners.get('pause')();assert.equal(evaluate('playbackIntent'),true,'a queued old pause event cannot cancel resumed playback');
 // Heavy table/chart refreshes are throttled while every available skeleton still updates.
 clock=2000;evaluate('draw(f20)');const before=tableRebuilds,sceneBefore=sceneFrames.length;
 clock=2010;evaluate('draw(f21)');assert.equal(tableRebuilds,before);assert.equal(sceneFrames.length,sceneBefore+1);
 video.paused=true;evaluate('draw(f21)');assert.equal(tableRebuilds,before+1,'paused frames update inspector immediately');
 // A user cancelling buffer playback must never be automatically resumed by a late response.
 evaluate('windowStart=0;windowEnd=5;frames=[f20];mediaBuffering=false;playbackIntent=true');video.paused=false;video.currentTime=5.1;
 const userBuffer=evaluate('sync(5.1)');assert.equal(requests.length,2);assert.equal(evaluate('mediaBuffering'),true);
 await get('play').onclick();assert.equal(evaluate('playbackIntent'),false);
 requests[1].resolve(ok({detail:'playback',frames:[context.f51]}));await userBuffer;await settle();
 assert.equal(video.paused,true);assert.equal(plays,1,'cancelled buffer cannot restart media');
 assert.equal(requests.length,3,'paused compact rows request exactly one full-frame detail');
 const detail=requests[2];assert.match(detail.url,/\/api\/frame\?/);
 const full=frame(51,5.1,{bone_length:metric(51),finger_residual:metric(123)});
 detail.resolve(ok(full));await settle();assert.equal(get('values').children.length,4,'all per-hand metrics return on pause');
 // A late full-detail response cannot repaint after source/seek invalidation.
 context.compact=frame(90,9);context.compact._playbackOnly=true;video.currentTime=9;
 evaluate('detailFrame=null;draw(compact,true)');assert.equal(requests.length,4);
 evaluate('clearSource()');requests[3].resolve(ok(frame(90,9,{bone_length:metric(999)})));await settle();
 assert.equal(evaluate('current'),null);assert.equal(evaluate('detailFrame'),null);
 // Native scrubbing cancels the in-flight request; unrelated source PTS are never reused.
 evaluate("report={source_id:'alpha',start_s:0,end_s:100,vision:{},geometry:{frame_count:1000}};frames=[];windowStart=-Infinity;windowEnd=-Infinity");
 const old=evaluate('loadWindow(2)');assert.equal(requests.length,5);
 video.currentTime=80;video.listeners.get('seeking')();
 assert.equal(requests[4].options.signal.aborted,true);await old.catch(e=>assert.equal(e.name,'AbortError'));
 assert.equal(evaluate('windowPromise'),null);
 // Parent workbench tab switches also cancel a pending automatic resume.
 evaluate('frames=[f20];windowStart=0;windowEnd=5');video.paused=false;video.currentTime=5.1;
 const tabBuffer=evaluate('sync(5.1)'),tabRequest=requests.at(-1);
 windowListeners.get('message')({origin:'http://localhost',source:context.parent,data:{type:'qc-pause'}});
 tabRequest.resolve(ok({frames:[context.f51]}));await tabBuffer;
 assert.equal(video.paused,true);assert.equal(plays,1);assert.equal(evaluate('mediaBuffering'),false);
 // Failed loading leaves a clear, user-retryable pause rather than a stuck auto-resume state.
 evaluate('frames=[f20];windowStart=0;windowEnd=5');video.paused=false;video.currentTime=5.1;
 const failedBuffer=evaluate('sync(5.1)'),failedRequest=requests.at(-1);
 failedRequest.reject(Error('network unavailable'));await failedBuffer.catch(e=>assert.equal(e.message,'network unavailable'));
 assert.equal(video.paused,true);assert.equal(evaluate('mediaBuffering'),false);assert.equal(evaluate('playbackIntent'),false);
 assert.match(get('frameInfo').textContent,/缓冲失败/);
 // A later sync may find the new window already loaded; it still owns buffered resume.
 evaluate('frames=[f51];windowStart=0;windowEnd=20;mediaBuffering=true;playbackIntent=true');video.currentTime=5.1;
 await evaluate('sync(5.1)');assert.equal(video.paused,false);assert.equal(plays,2);
 // Changing a curve requests that metric while keeping skeleton/geometry playback intact.
 get('metric').value='joint_bend_deg';video.currentTime=5.1;
 const changedMetric=get('metric').onchange(),metricRequest=requests.at(-1);
 assert.equal(new URL(metricRequest.url,'http://localhost').searchParams.get('metric'),'joint_bend_deg');
 metricRequest.resolve(ok({detail:'playback',frames:[frame(51,5.1,{joint_bend_deg:metric(45)})]}));await changedMetric;
 assert.equal(evaluate('current.frame_index'),51);assert.match(get('chartInfo').textContent,/关节弯曲/);
 // Chrome rounds media.currentTime to microseconds at a nonzero clip start.
 const clipStart=240.00643333333332;
 context.boundaryFirst=frame(2400,clipStart);context.boundaryNext=frame(2401,clipStart+.1);context.clipStart=clipStart;
 evaluate("report={source_id:'alpha',start_s:clipStart,end_s:clipStart+.2,vision:{},geometry:{frame_count:2402}};frames=[boundaryFirst,boundaryNext];windowStart=clipStart;windowEnd=clipStart+.2;pinnedFrame=null;detailFrame=null;mediaBuffering=false;playbackIntent=false");
 video.paused=true;video.currentTime=240.006433;
 await evaluate('sync(video.currentTime)');assert.equal(evaluate('current.frame_index'),2400,'sub-microsecond start rounding still shows the actual first annotation');
 assert.equal(video.currentTime,240.006433,'viewer must not rewrite the media clock');
 assert.equal(context.boundaryFirst.timestamp_s,clipStart,'original annotation PTS stays exact');
 await evaluate('sync(clipStart-2e-6)');assert.equal(evaluate('current'),null,'times over one microsecond before the clip stay outside');
 context.boundaryFirst.source_end_s=clipStart+.05;
 await evaluate('sync(clipStart+.05+3e-7)');assert.equal(evaluate('current'),null,'the start-only tolerance never fills an interior PTS gap');
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    result = subprocess.run(
        [node, "-e", harness], input=json.dumps(script), capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr
