"""Browser-independent checks for frontend values and histogram drill-through boundaries."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_review_playback_and_seeking_keep_nonzero_source_pts():
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    ui = Path(__file__).resolve().parents[1] / "src/ego_pipeline/hand_qc/ui.html"
    source = ui.read_text()
    origin = re.search(r"    function origin\(\) \{.*?\n    \}", source, re.S)[0]
    clock = re.search(r"    function timeNow\(\) \{.*?\n    \}", source, re.S)[0]
    tick = re.search(r"    function tick\(_, metadata\) \{.*?\n    \}", source, re.S)[0]
    seek = source[source.index("    async function seekFrame("):source.index("    async function step(")]
    script = r"""
      const vm = require('node:vm');
      const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
      const frame = {frame_index: 3, timestamp_s: 1558.0398166667};
      const nodes = new Map(['jumpTime','still','stage'].map(id => [id,
        {style:{},scrollIntoView(){}}]));
      const samples = [], decoded = [];
      const context = {video:{currentTime:1558.00645,pause(){this.paused=true},
        requestVideoFrameCallback(callback){this.callback=callback}},
        report:{source_id:'real-source',vision:{video:{first_pts_s:1557.9897666667}}},
        $:id=>nodes.get(id),sync:t=>samples.push(t),run:fn=>fn,
        api:async()=>frame,draw:row=>decoded.push(row),scoped:url=>url,loadWindow:async()=>{}};
      vm.createContext(context);
      vm.runInContext('let seekRequest=0,generation=0,pinnedFrame,stopAt;\n'+input,context);
      if(vm.runInContext('timeNow()',context)!==1558.00645)throw Error('playback PTS shifted');
      vm.runInContext('tick(0,{mediaTime:1558.0231333333})',context);
      if(samples[0]!==1558.0231333333)throw Error('frame callback PTS shifted');
      (async()=>{
        await vm.runInContext('seekFrame({index:3})',context);
        if(context.video.currentTime!==frame.timestamp_s)throw Error('seek PTS shifted');
        if(!context.video.paused||decoded[0]!==frame)throw Error('exact frame lost');
        if(!nodes.get('still').src.includes('frame=3'))throw Error('wrong decoded frame');
        context.report.vision.timestamp_mapping={source_to_media_offset_s:1557.9897666667};
        context.video.currentTime=.05;
        if(Math.abs(vm.runInContext('timeNow()',context)-1558.0397666667)>1e-9)throw Error('mapped playback PTS');
        frame.video_timestamp_s=.05005;
        await vm.runInContext('seekFrame({index:3})',context);
        if(context.video.currentTime!==frame.video_timestamp_s)throw Error('mapped seek PTS');
      })().catch(error=>{console.error(error);process.exitCode=1});
    """
    subprocess.run(["node", "-e", script], input=json.dumps(origin + clock + tick + seek),
                   check=True, capture_output=True, text=True)


def test_dashboard_matches_histogram_boundaries_and_missing_values():
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    module = Path(__file__).resolve().parents[1] / "src/ego_pipeline/hand_qc/static/dashboard.js"
    script = """
      import {histogramRange, curveValue, curveTimestamp} from MODULE;
      const first = histogramRange([0, 1, 2], 0), last = histogramRange([0, 1, 2], 1);
      const negative = histogramRange([-1, 0, 1], 0);
      const f = {geometry: {distances: {camera_left: 0.75}, camera: {speed: 4},
        raw: {distances: {camera_left: 0.5}}}};
      if (!(first.max_value < 1 && first.max_value >= 1 - Number.EPSILON)) throw Error('bucket overlap');
      if (last.max_value !== 2 || last.min_value !== 1 || negative.max_value >= 0) throw Error('bucket end');
      if (curveValue(f, 'camera_left') !== .75 || curveValue(f, 'camera_left', 'raw') !== .5) throw Error('variant mix');
      if (curveValue({}, 'camera_left') !== null || curveValue(f, 'right_speed') !== null) throw Error('missing filled');
      if (curveValue(f, 'camera_speed') !== 4) throw Error('camera motion lost');
      const rect = {left: 10, width: 450};
      if (curveTimestamp(30, rect, 20, 26) !== 20) throw Error('plot margin changed timestamp');
      if (curveTimestamp(242, rect, 20, 26) !== 23) throw Error('plot midpoint changed timestamp');
    """.replace("MODULE", json.dumps(module.as_uri()))
    subprocess.run(["node", "--input-type=module", "-e", script], check=True, capture_output=True, text=True)


def _run_source_navigation(scenario):
    """Exercise the actual review functions with controllable request completion."""
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    ui = Path(__file__).resolve().parents[1] / "src/ego_pipeline/hand_qc/ui.html"
    source = ui.read_text()
    functions = []
    for name in ("updateSourceNavigation", "moveSource", "selectSource", "save"):
        match = re.search(rf"    (?:async )?function {name}\([^\n]*\) \{{.*?\n    \}}", source, re.S)
        assert match is not None, f"Missing review navigation function: {name}"
        functions.append(match[0])
    script = r"""
      const assert = require('node:assert/strict');
      const vm = require('node:vm');
      const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
      const nodes = new Map();
      function node(id) {
        if (!nodes.has(id)) nodes.set(id, {disabled:false, textContent:'', value:'', style:{},
          removeAttribute(){},replaceChildren(){},scrollIntoView(){},getContext(){return {clearRect(){}}}});
        return nodes.get(id);
      }
      const sources = [{id:'alpha'}, {id:'beta'}, {id:'gamma'}];
      const source = node('source');
      source.options = sources.map(row => ({value:row.id, textContent:row.id}));
      let index = 0;
      Object.defineProperties(source, {
        selectedIndex:{get(){return index},set(value){index=value}},
        value:{get(){return source.options[index]?.value || ''},set(value){
          index=source.options.findIndex(option=>option.value===value);
        }},
      });
      const requests=[], saves=[], draws=[], sourceReports=[], aborts=[];
      const context = {$:node, text:(id,value)=>node(id).textContent=value,
        name:value=>value, performance:{now:()=>100}, scoped:value=>value,
        canvas:{width:640,height:360}, ctx:{clearRect(){}},
        video:{currentTime:0, pause(){this.paused=true},removeAttribute(){this.src=''},load(){}},
        dashboard:{clear(){},setSource(row){sourceReports.push(row.source_id)}},
        api:async(url, body)=>{
          if(url.startsWith('/api/source?'))return await new Promise((resolve,reject)=>{
            requests.push({sid:new URL(url,'http://localhost').searchParams.get('id'),resolve,reject});
          });
          if(url==='/api/review')return await new Promise((resolve,reject)=>saves.push({body,resolve,reject}));
          if(url==='/api/reviews')return [];
          throw Error('Unexpected endpoint: '+url);
        },
        renderIssues(){}, listEvents(){}, origin:()=>0,
        draw:row=>draws.push(row?.source_id ?? null),
      };
      vm.createContext(context);
      vm.runInContext(`let batch={sources:[]},report,frames=[],reviews=[],eventPage=0,generation=0,
        windowRequest=0,loading=false,windowStart=-Infinity,windowEnd=-Infinity,selected=null,
        current=null,pinnedFrame=null,seekRequest=0,issues=[],stopAt=null,reviewStarted=0,
        savingReview=false,pendingGets=new Set(),holdWindows=false,windows=[];
        async function loadWindow(){
          const sid=report.source_id, gen=generation;
          if(holdWindows) await new Promise(resolve=>windows.push({sid,resolve}));
          if(gen===generation)frames=[{source_id:sid}];
        }
      `+input.functions,context);
      const evaluate=code=>vm.runInContext(code,context);
      const settle=()=>new Promise(setImmediate);
      const response=(sid,timed=false)=>({source_id:sid,status:'ok',errors:[],
        ...(timed?{start_s:0,end_s:1}:{})});
      const count=(current,total)=>assert.match(String(node('sourcePosition').textContent),
        new RegExp('(?:^|\\D)'+current+'\\s*/\\s*'+total+'(?:\\D|$)'));
      context.initialSources=sources;
      context.abortSpy=()=>aborts.push(true);
      (async()=>{
        await eval('(async()=>{'+input.scenario+'})()');
        process.stdout.write('scenario completed');
      })().catch(error=>{console.error(error);process.exitCode=1});
    """
    result = subprocess.run(["node", "-e", script],
                            input=json.dumps({"functions": "\n".join(functions), "scenario": scenario}),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "scenario completed", "Navigation scenario did not finish"


def test_review_source_navigation_handles_empty_single_and_end_boundaries():
    _run_source_navigation(r"""
      source.options=[];source.selectedIndex=-1;
      evaluate('updateSourceNavigation()');
      count(0,0);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,true);
      assert.equal(source.disabled,true);
      await evaluate('moveSource(1)');
      assert.equal(requests.length,0);
      evaluate('batch.sources=initialSources.slice(0,1)');
      source.options=sources.slice(0,1).map(row=>({value:row.id,textContent:row.id}));source.selectedIndex=0;
      evaluate('updateSourceNavigation()');count(1,1);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,true);
      assert.equal(source.disabled,false);
      await evaluate('moveSource(-1)');await evaluate('moveSource(1)');
      assert.equal(requests.length,0);
      evaluate('batch.sources=initialSources');
      source.options=sources.map(row=>({value:row.id,textContent:row.id}));
      evaluate('updateSourceNavigation()');count(1,3);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,false);
      source.selectedIndex=2;evaluate('updateSourceNavigation()');count(3,3);
      assert.equal(node('prevSource').disabled,false);
      assert.equal(node('nextSource').disabled,true);
      await evaluate('moveSource(1)');assert.equal(requests.length,0);
    """)


def test_review_source_navigation_keeps_latest_choice_when_requests_finish_in_reverse():
    _run_source_navigation(r"""
      evaluate('batch.sources=initialSources; pendingGets.add({abort:abortSpy})');
      const beta=evaluate('moveSource(1)');
      const gamma=evaluate('moveSource(1)');
      assert.equal(source.value,'gamma');count(3,3);
      assert.deepEqual(requests.map(row=>row.sid),['beta','gamma']);
      assert.ok(aborts.length>=1);
      // Ignore cancellation deliberately: stale completion must still be harmless.
      requests[1].resolve(response('gamma'));await gamma;
      requests[0].resolve(response('beta'));await beta;
      assert.equal(evaluate('report.source_id'),'gamma');
      assert.deepEqual(sourceReports,['gamma']);
      assert.match(context.video.src,/id=gamma/);count(3,3);
      assert.equal(node('nextSource').disabled,true);
      // This is the same path used by a statistics sample that selects another video.
      source.value='alpha';const drill=evaluate('selectSource()');
      count(1,3);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,false);
      requests[2].resolve(response('alpha'));await drill;
      assert.equal(evaluate('report.source_id'),'alpha');count(1,3);
    """)


def test_review_source_navigation_ignores_stale_initial_frame_window():
    _run_source_navigation(r"""
      evaluate('batch.sources=initialSources;holdWindows=true');
      const beta=evaluate('moveSource(1)');
      requests[0].resolve(response('beta',true));await settle();
      assert.equal(evaluate('windows.length'),1);
      const gamma=evaluate('moveSource(1)');
      requests[1].resolve(response('gamma',true));await settle();
      evaluate('windows[1].resolve()');await gamma;
      assert.deepEqual(draws,['gamma']);
      evaluate('windows[0].resolve()');await beta;
      assert.deepEqual(draws,['gamma']);
      assert.equal(evaluate('report.source_id'),'gamma');count(3,3);
    """)


@pytest.mark.parametrize("reject_save", [False, True])
def test_review_source_navigation_is_locked_during_save_and_restores_boundaries(reject_save):
    _run_source_navigation(r"""
      evaluate('batch.sources=initialSources;report={source_id:"alpha"}');
      const saving=evaluate('save({source_id:"alpha",kind:"audit"})');
      const saved=saving.then(()=>null,error=>error);
      assert.equal(source.disabled,true);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,true);
      await evaluate('moveSource(1)').catch(()=>{});
      assert.equal(source.value,'alpha');assert.equal(requests.length,0);
      // Programmatic selection must obey the same save lock as visible controls.
      source.value='gamma';
      await assert.rejects(evaluate('selectSource()'),/保存/);
      assert.equal(source.value,'alpha');assert.equal(requests.length,0);count(1,3);
      if(REJECT_SAVE)saves[0].reject(Error('Save failed'));
      else saves[0].resolve({saved:true});
      const error=await saved;
      assert.equal(Boolean(error),REJECT_SAVE);
      assert.equal(source.disabled,false);
      assert.equal(node('prevSource').disabled,true);
      assert.equal(node('nextSource').disabled,false);count(1,3);
    """.replace("REJECT_SAVE", json.dumps(reject_save)))
