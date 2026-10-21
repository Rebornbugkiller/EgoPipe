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
