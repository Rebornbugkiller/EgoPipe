"""运行真实工作台 JS，检查模块路由、异步批次错误和 iframe 状态保留。"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ego_pipeline.precheck.web import CAPTION_SHELL_SCRIPT

UI = Path(__file__).parents[1] / "src/ego_pipeline/precheck/ui"
HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const classList = () => {
  const values = new Set();
  return {add:x=>values.add(x),remove:x=>values.delete(x),contains:x=>values.has(x),
    toggle:(x,on)=>on?values.add(x):values.delete(x)};
};
function element(id) {
  return {id, hidden:['global-error','hand-qc-view','caption-view','toast','detail-content'].includes(id),
    textContent:id==='batch-name'?'加载中':'', value:'', disabled:false, options:[{},{}],
    attrs:{}, classList:classList(), sourceWrites:0, events:{}, messages:[],
    contentWindow:{dirty:true}, addEventListener(type,fn){(this.events[type]??=[]).push(fn)},
    getAttribute(name){return this.attrs[name]??null}, setAttribute(name,value){this.attrs[name]=value},
    removeAttribute(name){delete this.attrs[name]},
    set src(value){this.attrs.src=value;this.sourceWrites++},get src(){return this.attrs.src},
    pause(){},load(){},querySelectorAll(){return []}};
}
const nodes = new Map(input.ids.map(id=>[id,element(id)]));
const get = id => nodes.get(id) ?? null;
for (const id of ['hand-qc-frame','caption-frame']) {
  get(id).contentWindow.postMessage=(message,origin)=>get(id).messages.push({message,origin});
}
let currentHash = input.hash || '', fail = input.fail || false, releaseFirst;
const listeners = {};
const location = {origin:'http://localhost:8766',search:input.search||'',
  get href(){return this.origin+'/'+this.search+currentHash},
  get hash(){return currentHash},
  set hash(value){const next=value.startsWith('#')?value:'#'+value;
    if(next!==currentHash){currentHash=next;queueMicrotask(()=>{
      for(const fn of listeners.hashchange||[])fn();
    })}}
};
const document = {getElementById:get,querySelectorAll:()=>[],
  querySelector:selector=>selector.startsWith('[data-status=')?element(selector):null,
  body:{classList:classList(),dataset:input.defaultModule?{defaultModule:input.defaultModule}:{}}};
const batch = {snapshot:input.snapshot??null,name:'可用预检批次',mode:'report',
  rules_revision:'test-revision',rows:[]};
const response = () => ({ok:!fail,status:fail?500:200,
  json:async()=>fail?{error:'预检批次请求失败'}:batch});
let firstRequest = true;
const context = {document,location,URLSearchParams,URL,console,setTimeout,clearTimeout,queueMicrotask,
  history:{replaceState(_state,_unused,target){const url=new URL(target,location.origin);location.search=url.search;}},
  window:{addEventListener(type,fn){(listeners[type]??=[]).push(fn)}},
  fetch:async()=>{
    if(input.deferFirst&&firstRequest){firstRequest=false;await new Promise(resolve=>{releaseFirst=resolve});}
    return response();
  }};
vm.createContext(context);
const settle = async()=>{await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));};
(async()=>{
  vm.runInContext(input.app+'\n'+input.shell,context);
  await settle();
  if(input.deferFirst){location.hash=input.beforeResolveHash;await settle();releaseFirst();await settle();}
  const retainedBatch = vm.runInContext('state.batch',context);
  vm.runInContext("state.drafts.set('one:caption', {evidence:'尚未保存的人工说明'})",context);
  if(input.updateFail){fail=true;await vm.runInContext('refresh()',context);await settle();}
  if(input.switchModules){
    for(const hash of ['#hand-qc','#precheck','#caption']){location.hash=hash;await settle();}
  }
  if(input.message){
    const event={data:input.message,origin:input.foreignOrigin?'https://elsewhere.example':location.origin,
      source:input.foreignSource?{}:get('hand-qc-frame').contentWindow};
    for(const fn of listeners.message||[])fn(event);
  }
  console.log(JSON.stringify({hash:location.hash,batchName:get('batch-name').textContent,
    search:location.search,
    batchDate:get('batch-date').textContent,
    batchTitle:get('batch-name').title||'',refreshDisabled:get('refresh').disabled,
    captionVisible:!get('caption-view').hidden,handVisible:!get('hand-qc-view').hidden,
    precheckVisible:!get('precheck-view').hidden,captionSrc:get('caption-frame').src||null,
    handSrc:get('hand-qc-frame').src||null,captionSourceWrites:get('caption-frame').sourceWrites,
    captionStateRetained:get('caption-frame').contentWindow.dirty,
    captionPause:get('caption-frame').messages.some(x=>x.message.type==='caption-pause'),
    handPause:get('hand-qc-frame').messages.some(x=>x.message.type==='qc-pause'),
    batchRetained:vm.runInContext('state.batch',context)===retainedBatch,
    draft:vm.runInContext("state.drafts.get('one:caption').evidence",context)}));
})().catch(error=>{console.error(error.stack);process.exitCode=1});
"""


def run_shell(**options):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用，不能运行工作台 JavaScript 行为回归")
    ids = re.findall(r'id="([^"]+)"', (UI / "index.html").read_text())
    ids += ["nav-caption", "module-caption", "caption-view", "caption-frame"]
    caption_only = options.get("defaultModule") == "caption"
    value = {
        **options,
        "ids": ids,
        "app": (UI / "app.js").read_text(),
        "shell": CAPTION_SHELL_SCRIPT.replace("CAPTION_ONLY_DEFAULT", str(caption_only).lower()),
    }
    result = subprocess.run([node, "-e", HARNESS], input=json.dumps(value), capture_output=True,
                            text=True, check=True, timeout=10)
    return json.loads(result.stdout)


@pytest.mark.parametrize("default_module,search,hash_value,expected_hash,expected_src", [
    ("caption", "", "", "#caption", "/caption/"),
    ("caption", "?run=history-one&unused=ignored", "", "#caption", "/caption/?run=history-one"),
    ("caption", "?run=history-one&qc_view=review", "", "#hand-qc", None),
    ("hand-qc", "", "", "#hand-qc", None),
    ("precheck", "", "", "#precheck", None),
    ("precheck", "?run=history-one", "", "#hand-qc", None),
    ("caption", "?run=history-one", "#precheck", "#precheck", None),
    ("unknown", "", "", "#precheck", None),
    (None, "", "", "#precheck", None),
])
def test_shell_default_module_and_explicit_links_do_not_route_caption_to_hand_qc(
    default_module, search, hash_value, expected_hash, expected_src,
):
    result = run_shell(defaultModule=default_module, search=search, hash=hash_value)
    assert result["hash"] == expected_hash
    assert result["captionSrc"] == expected_src
    assert result["captionVisible"] == (expected_hash == "#caption")
    assert result["handVisible"] == (expected_hash == "#hand-qc")
    assert result["precheckVisible"] == (expected_hash == "#precheck")
    assert not result["refreshDisabled"]


def test_parent_batch_failure_leaves_caption_available_with_explicit_sidebar_error():
    result = run_shell(defaultModule="caption", fail=True)
    assert result["hash"] == "#caption" and result["captionVisible"]
    assert result["batchName"] == "预检加载失败"
    assert result["batchTitle"] == "预检批次请求失败"
    assert result["captionSourceWrites"] == 1
    assert not result["refreshDisabled"]


def test_batch_update_failure_keeps_loaded_data_drafts_and_caption_iframe():
    result = run_shell(defaultModule="caption", snapshot="snapshot-one", updateFail=True)
    assert result["batchName"] == "预检更新失败"
    assert result["batchRetained"]
    assert result["draft"] == "尚未保存的人工说明"
    assert result["captionVisible"] and result["captionSourceWrites"] == 1
    assert not result["refreshDisabled"]


def test_late_batch_response_does_not_override_user_module_selection():
    result = run_shell(defaultModule="precheck", deferFirst=True, beforeResolveHash="#caption")
    assert result["hash"] == "#caption" and result["captionVisible"]
    assert not result["handVisible"] and not result["precheckVisible"]
    assert result["captionSourceWrites"] == 1


def test_module_switching_pauses_media_without_reloading_iframe_or_losing_drafts():
    result = run_shell(defaultModule="caption", switchModules=True)
    assert result["hash"] == "#caption" and result["captionVisible"]
    assert result["captionSourceWrites"] == 1
    assert result["captionStateRetained"]
    assert result["captionPause"] and result["handPause"]
    assert result["draft"] == "尚未保存的人工说明"


@pytest.mark.parametrize("search,expected", [
    ("", "/hand-qc/review"),
    ("?run=saved-run&qc_view=review", "/hand-qc/review?run=saved-run"),
    ("?run=saved-run&qc_view=tasks", "/hand-qc/?run=saved-run"),
    ("?run=saved-run&qc_tab=evaluation", "/hand-qc/?run=saved-run#evaluation"),
])
def test_hand_module_opens_visualization_and_keeps_task_links(search, expected):
    result = run_shell(defaultModule="hand-qc", search=search)
    assert result["handVisible"] and result["handSrc"] == expected


@pytest.mark.parametrize("options,accepted", [
    ({}, True), ({"foreignOrigin": True}, False), ({"foreignSource": True}, False),
])
def test_selected_hand_batch_updates_shareable_shell_link_only_from_its_frame(options, accepted):
    result = run_shell(defaultModule="hand-qc", message={"type": "qc-context", "view": "review",
                                                        "run": "selected-run"}, **options)
    assert ("run=selected-run" in result["search"]) is accepted
    assert result["handVisible"] and result["draft"] == "尚未保存的人工说明"


def test_review_context_drops_stale_evaluation_tab_and_ignores_hidden_or_invalid_messages():
    message = {"type": "qc-context", "view": "review", "run": "selected-run"}
    result = run_shell(defaultModule="hand-qc", search="?qc_tab=evaluation", message=message)
    assert "qc_tab" not in result["search"] and "qc_view=review" in result["search"]
    assert run_shell(defaultModule="caption", message=message)["search"] == ""
    assert run_shell(defaultModule="hand-qc", message={**message, "run": "../outside"})["search"] == ""


def test_hand_and_caption_run_ids_do_not_cross_modules():
    hand = run_shell(defaultModule="hand-qc", search="?run=hand-run&qc_view=review", switchModules=True)
    assert hand["handSrc"] == "/hand-qc/review?run=hand-run"
    assert hand["captionSrc"] == "/caption/"
    caption = run_shell(defaultModule="caption", search="?run=caption-run", switchModules=True)
    assert caption["captionSrc"] == "/caption/?run=caption-run"
    assert caption["handSrc"] == "/hand-qc/review"


def test_hand_sidebar_shows_the_loaded_annotation_batch_instead_of_empty_precheck():
    result = run_shell(defaultModule="hand-qc", message={"type": "qc-context", "view": "review",
                                                        "run": "selected-run", "sources": 20})
    assert result["batchName"] == "手部标注" and result["batchDate"] == "20 段视频"
    assert result["batchTitle"] == "selected-run"
