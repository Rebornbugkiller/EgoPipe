"""验证 3D 展示的坐标方向与断段；不依赖浏览器或 WebGL 驱动。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "src/ego_pipeline/hand_qc/static"


def test_scene_math_camera_axes_distances_and_track_breaks():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    path = json.dumps(str(STATIC / "scene_math.js"))
    script = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const math = await import('data:text/javascript;base64,' + readFileSync(PATH).toString('base64'));
const r = [[0,-1,0],[1,0,0],[0,0,1]], t = [3,4,5];
assert.deepEqual(math.axisSegments(t,r,1), [[[3,4,5],[3,5,5]],[[3,4,5],[2,4,5]],[[3,4,5],[3,4,6]]]);
const a = [0.1,0.2,0.5], b = [-0.2,0.1,0.7];
assert.ok(Math.abs(math.distance(a,b) - math.distance(math.transform(r,t,a),math.transform(r,t,b))) < 1e-12);
assert.ok(Math.abs(math.distance([0,0,0],a) - math.distance(t,math.transform(r,t,a))) < 1e-12);
const frustum = math.frustumSegments({width:640,height:480,fx:320,fy:320,cx:320,cy:240},2);
assert.equal(frustum.length,8);
assert.deepEqual(frustum[0],[[0,0,0],[-2,-1.5,2]]);
assert.ok(frustum.flat().every(point=>point[2]>=0));
assert.equal(math.frustumSegments({fx:0},1).length,0);
const hand = Array.from({length:21},(_,i)=>[2+i*.01,3,4]);
assert.deepEqual(math.centeredHand(hand,[1,0,0])[0],[1,0,0]);
assert.equal(math.centeredHand([[NaN,0,0]]),null);
assert.equal(math.BONES.length,20);
assert.equal(math.unitLabel({status:'relative'}),'相对单位');
const frame = (i,segment=0,valid=true) => ({frame_index:i,timestamp_s:i*.1,hands:[{valid:true,inferred:false,segment_id:1},{valid:true,inferred:false,segment_id:1}],geometry:{camera:{valid,segment_id:segment,position:[i,0,0]},world_joints:[[[i,1,0]],[[i,2,0]]]}});
let frames = [frame(0),frame(1),frame(2,1),frame(3,1)];
assert.equal(math.trajectorySegments(frames,0).camera.length,1);
assert.equal(math.trajectorySegments(frames,1).camera.length,1);
frames = [frame(0),frame(1,0,false),frame(2),frame(5)];
assert.equal(math.trajectorySegments(frames,0).camera.length,0);
frames = [frame(0),frame(1)]; frames[1].hands[0].inferred=true;
let paths=math.trajectorySegments(frames,0);
assert.equal(paths.left.length,0); assert.equal(paths.right.length,1);
frames[1].timestamp_s=1;
assert.equal(math.trajectorySegments(frames,0).camera.length,0);
frames = [frame(0),frame(1)]; frames[1].geometry.camera.break_before=true;
paths = math.trajectorySegments(frames,0);
assert.equal(paths.camera.length,0); assert.equal(paths.left.length,0); assert.equal(paths.right.length,0);
frames = [frame(0),frame(1)];
for(const row of frames) row.geometry.raw={valid:[true,true],inferred:[false,false],world_joints:row.geometry.world_joints,motion:{left_speed:null,right_speed:0}};
paths=math.trajectorySegments(frames,0,'raw');
assert.equal(paths.left.length,0); assert.equal(paths.right.length,1);
frames[1].geometry.raw.motion.left_speed=0;
assert.equal(math.trajectorySegments(frames,0,'raw').left.length,1);
// Wide, short panels should fill the available projection, not use a box diagonal as distance.
const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
for(const aspect of [580/260,1,0.7]) {
 const fit=math.perspectiveFit([-.3,-.08,-.03],[.3,.08,.09],{aspect,fill:.76});
 let maximumNdc=0;
 for(let mask=0;mask<8;mask++) {
  const p=[[-.3,.3],[-.08,.08],[-.03,.09]].map((values,i)=>values[(mask>>i)&1]);
  const relative=math.subtract(p,fit.center),depth=fit.distance-dot(relative,fit.backward);
  const x=Math.abs(dot(relative,fit.right)/(depth*Math.tan(20*Math.PI/180)*aspect));
  const y=Math.abs(dot(relative,fit.screenUp)/(depth*Math.tan(20*Math.PI/180)));
  assert.ok(x<=.760001 && y<=.760001); maximumNdc=Math.max(maximumNdc,x,y);
 }
 assert.ok(maximumNdc>.759);
}
const sceneFit=math.perspectiveFit([0,-.1,0],[.1,.1,.7],{aspect:580/260,direction:[1,-.55,-.65],fill:.72});
const cameraPoint=[0,0,0],wristPoint=[0,0,.7];
function screenX(point){const q=math.subtract(point,sceneFit.center);return dot(q,sceneFit.right)/((sceneFit.distance-dot(q,sceneFit.backward))*Math.tan(20*Math.PI/180)*(580/260));}
assert.ok(Math.abs(screenX(cameraPoint)-screenX(wristPoint))>.45);
""".replace("PATH", path)
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_vendor_modules_are_local_and_version_is_pinned():
    assert (STATIC / "vendor/VERSION").read_text().strip() == "0.180.0"
    controls = (STATIC / "vendor/OrbitControls.js").read_text()
    assert "from './three.module.js'" in controls
    assert "from 'three'" not in controls
    assert "MIT License" in (STATIC / "vendor/LICENSE").read_text()
    assert (STATIC / "vendor/three.core.js").is_file()
