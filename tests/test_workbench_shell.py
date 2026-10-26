"""运行真实工作台 JS：模块独立路由、回放时钟链接与未保存 Caption 状态。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parents[1] / "src/ego_pipeline/precheck/ui"
HARNESS = r"""
const fs=require('node:fs'),vm=require('node:vm');
const input=JSON.parse(fs.readFileSync(0,'utf8')),listeners={},nodes={};
function element(id){return nodes[id]??=( {id,hidden:id!=='raw',attrs:{},textContent:'',sourceWrites:0,messages:[],children:[],paused:0,
 contentWindow:{dirty:true,postMessage(message,origin){nodes[id].messages.push({message,origin});}},
 getAttribute(name){return this.attrs[name]??null;},set src(value){this.attrs.src=value;this.sourceWrites++;},get src(){return this.attrs.src;},
 addEventListener(){},replaceChildren(){this.children=[];},append(value){this.children.push(value);},pause(){this.paused++;},
 querySelectorAll(){return [element('video')];},querySelector(name){return element(name);}} );}
for(const id of ['raw','batch','rows','detail','refresh','caption-frame','hand-qc-frame','metrics-frame'])element(id);
let hash=input.hash||'',search=input.search||'',fail=input.fail||false,requests=0,releaseFirst;
const location={origin:'http://localhost:8766',get href(){return this.origin+'/'+search+hash;},get hash(){return hash;},set hash(value){const next=value.startsWith('#')?value:'#'+value;if(next!==hash){hash=next;queueMicrotask(()=>{for(const fn of listeners.hashchange||[])fn();});}},get search(){return search;}};
const context={document:{body:{dataset:{defaultModule:input.defaultModule}},getElementById:element,querySelector:selector=>element(selector.slice(1)),createElement:element},
 location,URL,URLSearchParams,console,queueMicrotask,
 history:{replaceState(_s,_t,target){const url=new URL(target,location.origin);search=url.search;}},
 window:{addEventListener(name,fn){(listeners[name]??=[]).push(fn);}},
 fetch:async()=>{requests++;if(input.deferFirst&&requests===1)await new Promise(resolve=>releaseFirst=resolve);return {ok:!fail,json:async()=>fail?{error:'synthetic failure'}:{snapshot:'one',name:'raw',rows:[]}};}};
vm.createContext(context);const settle=async()=>{await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));};
(async()=>{vm.runInContext(input.app,context);await settle();
 if(input.deferFirst){location.hash='#caption';await settle();releaseFirst();await settle();}
 if(input.switchModules){for(const target of ['#hand-qc','#precheck','#caption']){location.hash=target;await settle();}}
 if(input.switchTo){location.hash=input.switchTo;await settle();}
 if(input.message){const event={data:input.message,origin:input.foreignOrigin?'https://elsewhere.example':location.origin,source:input.foreignSource?{}:element('hand-qc-frame').contentWindow};for(const fn of listeners.message||[])fn(event);}
 console.log(JSON.stringify({hash,search,requests,rawVisible:!element('raw').hidden,batch:element('batch').textContent,
  captionVisible:!element('caption-frame').hidden,handVisible:!element('hand-qc-frame').hidden,metricsVisible:!element('metrics-frame').hidden,
  captionSrc:element('caption-frame').src||null,handSrc:element('hand-qc-frame').src||null,metricsSrc:element('metrics-frame').src||null,
  captionWrites:element('caption-frame').sourceWrites,handWrites:element('hand-qc-frame').sourceWrites,
  captionRetained:element('caption-frame').contentWindow.dirty,captionPaused:element('caption-frame').messages.some(x=>x.message.type==='caption-pause'),
  handPaused:element('hand-qc-frame').messages.some(x=>x.message.type==='qc-pause')}));
})().catch(error=>{console.error(error.stack);process.exitCode=1;});
"""


def run_shell(**options):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 不可用")
    result = subprocess.run(
        [node, "-e", HARNESS],
        input=json.dumps({**options, "app": (UI / "app.js").read_text()}),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "default,search,hash_value,expected,src",
    [
        ("caption", "", "", "#caption", "/caption/"),
        ("caption", "?run=caption-one", "", "#caption", "/caption/?run=caption-one"),
        ("caption", "?run=hand-one&qc_view=review", "", "#hand-qc", None),
        ("hand-qc", "", "", "#hand-qc", None),
        ("precheck", "", "", "#precheck", None),
        ("caption", "?run=caption-one", "#precheck", "#precheck", None),
        ("unknown", "", "", "#precheck", None),
        (None, "", "", "#precheck", None),
    ],
)
def test_default_and_explicit_module_routes(default, search, hash_value, expected, src):
    result = run_shell(defaultModule=default, search=search, hash=hash_value)
    assert result["hash"] == expected and result["captionSrc"] == src
    assert result["captionVisible"] == (expected == "#caption")
    assert result["handVisible"] == (expected == "#hand-qc")
    assert result["rawVisible"] == (expected == "#precheck")


def test_raw_request_failure_does_not_block_caption_or_create_its_requests():
    result = run_shell(defaultModule="caption", fail=True)
    assert result["captionVisible"] and result["captionWrites"] == 1 and result["requests"] == 0


def test_late_raw_response_cannot_change_user_selected_module():
    result = run_shell(defaultModule="precheck", deferFirst=True)
    assert result["captionVisible"] and not result["rawVisible"] and result["captionWrites"] == 1


def test_switching_keeps_caption_iframe_drafts_and_pauses_both_players():
    result = run_shell(defaultModule="caption", switchModules=True)
    assert result["captionVisible"] and result["captionWrites"] == 1 and result["handWrites"] == 1
    assert result["captionRetained"] and result["captionPaused"] and result["handPaused"]


@pytest.mark.parametrize(
    "search,expected",
    [
        ("", "/hand-qc/review"),
        ("?run=saved&qc_view=review", "/hand-qc/review?run=saved"),
        ("?run=saved&qc_view=tasks", "/hand-qc/?run=saved"),
    ],
)
def test_hand_replay_and_batch_links_are_preserved(search, expected):
    result = run_shell(defaultModule="hand-qc", search=search)
    assert result["handVisible"] and result["handSrc"] == expected


@pytest.mark.parametrize(
    "options,accepted", [({}, True), ({"foreignOrigin": True}, False), ({"foreignSource": True}, False)]
)
def test_only_own_visible_hand_frame_can_update_shareable_context(options, accepted):
    result = run_shell(
        defaultModule="hand-qc",
        message={"type": "qc-context", "view": "review", "run": "selected"},
        **options,
    )
    assert ("run=selected" in result["search"]) == accepted


def test_hand_context_rejects_hidden_frames_and_invalid_run_ids():
    message = {"type": "qc-context", "view": "review", "run": "../outside"}
    assert run_shell(defaultModule="hand-qc", message=message)["search"] == ""
    assert run_shell(defaultModule="caption", message={**message, "run": "selected"})["search"] == ""


def test_caption_and_hand_batch_ids_do_not_cross_modules():
    hand = run_shell(defaultModule="hand-qc", search="?run=hand-run&qc_view=review", switchModules=True)
    assert hand["handSrc"] == "/hand-qc/review?run=hand-run" and hand["captionSrc"] == "/caption/"
    caption = run_shell(defaultModule="caption", search="?run=caption-run", switchModules=True)
    assert caption["captionSrc"] == "/caption/?run=caption-run" and caption["handSrc"] == "/hand-qc/review"


@pytest.mark.parametrize("origin,target", [("hand-qc", "caption"), ("caption", "hand-qc")])
def test_switching_modules_then_reloading_preserves_batch_owner(origin, target):
    search = "?run=hand-run&qc_view=review&id=one" if origin == "hand-qc" else "?run=caption-run"
    switched = run_shell(defaultModule=origin, search=search, switchTo="#" + target)
    refreshed = run_shell(defaultModule=origin, search=switched["search"], hash=switched["hash"])
    assert refreshed["captionSrc" if target == "caption" else "handSrc"] == (
        "/caption/" if target == "caption" else "/hand-qc/review"
    )
    returned = run_shell(defaultModule=origin, search=refreshed["search"], hash="#" + origin)
    assert returned["handSrc" if origin == "hand-qc" else "captionSrc"] == (
        "/hand-qc/review?run=hand-run&id=one" if origin == "hand-qc" else "/caption/?run=caption-run"
    )


def test_legacy_hand_link_already_switched_to_caption_does_not_claim_hand_batch():
    result = run_shell(defaultModule="precheck", search="?run=hand-run&qc_view=review&id=one", hash="#caption")
    assert result["captionSrc"] == "/caption/" and "run_scope=hand-qc" in result["search"]


def test_metrics_has_its_own_iframe_without_starting_annotation_modules():
    result = run_shell(defaultModule="precheck", hash="#metrics")
    assert result["metricsVisible"] and result["metricsSrc"] == "/metrics"
    assert result["captionSrc"] is None and result["handSrc"] is None


def test_source_deep_link_is_kept_in_hand_frame_and_parent_context():
    result = run_shell(defaultModule="hand-qc", search="?run=sample-run&qc_view=review&id=one")
    assert result["handSrc"] == "/hand-qc/review?run=sample-run&id=one"
    updated = run_shell(defaultModule="hand-qc", message={
        "type": "qc-context", "view": "review", "run": "sample-run", "source_id": "two"})
    assert "id=two" in updated["search"]
    invalid = run_shell(defaultModule="hand-qc", message={
        "type": "qc-context", "view": "review", "run": "sample-run", "source_id": "../outside"})
    assert invalid["search"] == ""
