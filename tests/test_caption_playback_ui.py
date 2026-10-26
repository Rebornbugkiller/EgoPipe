"""Run the real Caption review script against controllable DOM and media stubs."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[1] / "src/ego_pipeline/caption/ui.html"


def run_ui(scenario):
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    html = UI.read_text()
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    startup = "render();refresh().catch(e=>message(e.message,true));"
    assert script.rstrip().endswith(startup), "Unexpected Caption startup; update the UI harness"
    script = script.rstrip()[:-len(startup)]
    harness = r"""
      const assert=require('node:assert/strict'),vm=require('node:vm');
      const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
      let rebuilds=0,scrollWrites=0,layoutReads=0,positionWrites=0;
      const nodes=new Map(),callbacks=new Map(),timers=new Map(),requests=[],windowHandlers=new Map();
      class TextNode {
        constructor(text){this.nodeType=3;this.textContent=String(text)}
      }
      class Element {
        constructor(tag='div',id=''){
          this.nodeType=1;this.tagName=tag.toUpperCase();this.id=id;this.childNodes=[];this.style={};this.dataset={};
          this.textContent='';this.value='';this.checked=false;this.disabled=false;
          this.hidden=false;this.className='';this.attributes={};this.clientTop=0;
          this.clientHeight=id==='segments'?100:0;this._scrollTop=0;
          this.classList={
            toggle:(name,force)=>{
              const values=new Set(this.className.split(/\s+/).filter(Boolean));
              const active=force===undefined?!values.has(name):force;
              if(active)values.add(name);else values.delete(name);
              this.className=[...values].join(' ');return active;
            },
            contains:name=>this.className.split(/\s+/).includes(name),
          };
        }
        get children(){return this.childNodes.filter(child=>child.nodeType===1)}
        append(...elements){for(let element of elements){
          if(typeof element==='string')element=new TextNode(element);
          element.parentElement=this;this.childNodes.push(element);
        }}
        appendChild(element){this.append(element);return element}
        replaceChildren(...elements){rebuilds++;this.childNodes=[];this.append(...elements)}
        get textContent(){return this.childNodes.map(child=>child.textContent).join('')}
        set textContent(value){
          const text=value==null?'':String(value);this.childNodes=[];
          if(text)this.append(new TextNode(text));if(this.id==='position')positionWrites++;
        }
        set innerHTML(_){throw Error('Caption content must be built with safe text nodes')}
        querySelectorAll(selector){
          const found=[];
          const matches=element=>selector.startsWith('.')?element.classList.contains(selector.slice(1)):
            element.tagName===selector.toUpperCase();
          for(const child of this.children){if(matches(child))found.push(child);found.push(...child.querySelectorAll(selector))}
          return found;
        }
        setAttribute(name,value){this.attributes[name]=String(value)}
        getAttribute(name){return name==='src'?(this.src||null):(this.attributes[name]??null)}
        removeAttribute(name){delete this.attributes[name];if(name==='src')this.src=''}
        get scrollTop(){return this._scrollTop}
        set scrollTop(value){
          assert.equal(this.id,'segments','Only the action list may scroll');
          scrollWrites++;this._scrollTop=value;
        }
        getBoundingClientRect(){
          layoutReads++;
          if(this.id==='segments')return {top:100,height:this.clientHeight};
          const list=nodes.get('segments');
          return {top:100+list.children.indexOf(this)*40-list.scrollTop,height:40};
        }
        scrollIntoView(){throw Error('Playback must not scroll the entire page')}
        focus(){}
      }
      function node(id){
        if(!nodes.has(id)){
          const element=new Element('div',id),tag=input.html.match(new RegExp('<[^>]+\\bid="'+id+'"[^>]*>'))?.[0]||'';
          element.checked=/\bchecked(?:\s|>)/.test(tag);
          if(id==='playbackRate'||id==='playbackQuality'){
            const select=input.html.match(new RegExp('<select id="'+id+'">([\\s\\S]*?)<\\/select>'))?.[1]||'';
            element.value=select.match(/<option value="([^"]+)"[^>]*\bselected(?:\s|>)/)?.[1]||'';
          }
          nodes.set(id,element);
        }
        return nodes.get(id);
      }
      const media=node('video');
      Object.assign(media,{currentTime:0,paused:true,ended:false,playbackRate:1,src:'',
        pause(){const changed=!this.paused;this.paused=true;if(changed)this.onpause?.()},
        play(){this.paused=false;this.ended=false;this.onplay?.();return Promise.resolve()},
        load(){this.currentTime=0;this.loads=(this.loads||0)+1},
      });
      Object.defineProperty(media,'src',{get(){return this._src||''},set(value){
        this._src=value;this.currentTime=0;this.srcAssignments=(this.srcAssignments||0)+1;
      }});
      Object.defineProperty(media,'currentSrc',{get(){return this.src}});
      let nextCallback=0;
      const context={document:{getElementById:node,createElement:tag=>new Element(tag),
          createTextNode:text=>new TextNode(text),querySelectorAll:selector=>{
            const [parent,child]=selector.split(' ');
            assert.ok(parent.startsWith('#')&&child,'Unsupported document selector: '+selector);
            return node(parent.slice(1)).querySelectorAll(child);
          }},
        location:{search:'',origin:'http://127.0.0.1:8766'},URLSearchParams,structuredClone,confirm:()=>true,
        crypto:{randomUUID:()=>String(nextCallback++)},
        requestAnimationFrame:callback=>{const id=++nextCallback;callbacks.set(id,callback);return id},
        cancelAnimationFrame:id=>callbacks.delete(id),
        setTimeout:(callback,delay)=>{const id=++nextCallback;timers.set(id,{callback,delay});return id},
        clearTimeout:id=>timers.delete(id),
        window:{addEventListener:(type,handler)=>windowHandlers.set(type,handler),
          scrollTo(){throw Error('Page scrolled')}},
        fetch:async(url,options)=>new Promise((resolve,reject)=>requests.push({url,options,resolve,reject})),
      };
      vm.createContext(context);vm.runInContext(input.script,context);
      const evaluate=code=>vm.runInContext(code,context);
      const settled=()=>new Promise(setImmediate);
      function install(segments){
        context.fixture=segments.map((segment,i)=>({id:'segment-'+i,caption:'Action '+i,
          review_status:'unreviewed',review_reasons:[],...segment}));
        evaluate(`state.result={source:{start_s:10,end_s:40},result_version:'version',status:'succeeded'};
          state.segments=structuredClone(fixture);state.canPlay=true;state.readOnly=false;
          state.sid='existing';state.pendingMediaTime=null;state.selected=0;state.dirty=false;
          state.stopAt=null;state.playingIndex=-1;render()`);
      }
      function result(sid,offset=10){return {run_id:'run-'+sid,read_only:false,can_play:true,
        result:{source:{start_s:offset,end_s:offset+10},result_version:'version-'+sid,status:'succeeded'},
        review:{revision:0,segments:[{id:'s-'+sid,start_s:offset+2,end_s:offset+4,
          caption:'Action '+sid,review_status:'unreviewed',review_reasons:[]}]}}}
      function complete(request,value){request.resolve({ok:true,json:async()=>value})}
      (async()=>{
        await eval('(async()=>{'+input.scenario+'})()');
        process.stdout.write('scenario completed');
      })().catch(error=>{console.error(error);process.exitCode=1});
    """
    result = subprocess.run(["node", "-e", harness],
                            input=json.dumps({"html": html, "script": script, "scenario": scenario}),
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "scenario completed", "Caption UI scenario did not finish"


def test_caption_playback_uses_source_offset_and_half_open_intervals():
    run_ui(r"""
      install([{start_s:10,end_s:12},{start_s:12,end_s:14},{start_s:15,end_s:21},
        {start_s:16,end_s:17},{start_s:16,end_s:18}]);
      for(const [time,index] of [[10,0],[11.999,0],[12,1],[14,-1],[15,2],[16,3],[17,4],[18,2],[21,-1]]){
        media.currentTime=time-10;media.ontimeupdate();
        assert.equal(evaluate('sourceTime()'),time);
        assert.equal(evaluate('state.playingIndex'),index,'Wrong action at '+time);
        assert.equal(node('segments').children.filter(row=>row.classList.contains('playing')).length,index<0?0:1);
      }
      media.currentTime=2;media.onseeking();assert.equal(evaluate('state.playingIndex'),1);
      assert.match(node('position').textContent,/12\.000/);
      media.currentTime=4;media.onseeked();assert.equal(evaluate('state.playingIndex'),-1);
    """)


def test_caption_playback_preserves_editor_and_only_scrolls_when_action_changes():
    run_ui(r"""
      install(Array.from({length:6},(_,i)=>({start_s:10+i*2,end_s:12+i*2})));
      node('caption').value='Unfinished draft';node('caption').oninput();
      const before=evaluate('JSON.stringify(state.segments)'),baseline=rebuilds;
      const rows=[...node('segments').children],bars=[...node('timeline').children];
      media.currentTime=6.25;media.ontimeupdate();
      assert.equal(evaluate('state.playingIndex'),3);assert.equal(evaluate('state.selected'),0);
      assert.equal(evaluate('state.dirty'),true);assert.equal(node('caption').value,'Unfinished draft');
      assert.equal(evaluate('JSON.stringify(state.segments)'),before);
      assert.equal(rows[0].classList.contains('active'),true);
      assert.equal(rows[3].classList.contains('playing'),true);
      assert.equal(bars[3].classList.contains('playing'),true);
      assert.equal(rows[3].attributes['aria-current'],'true');
      assert.equal(node('segments').scrollTop,60);assert.equal(scrollWrites,1);
      const reads=layoutReads;
      for(let i=0;i<5;i++){media.currentTime=6.3+i*.1;media.ontimeupdate()}
      assert.equal(scrollWrites,1);assert.equal(layoutReads,reads);
      assert.equal(rebuilds,baseline);assert.equal(node('segments').children[3],rows[3]);
      assert.equal(node('timeline').children[3],bars[3]);
      const writes=positionWrites;media.ontimeupdate();media.onseeked();
      assert.equal(positionWrites,writes,'An unchanged playback position should not mutate the DOM');
      media.currentTime=12;media.onseeked();assert.equal(evaluate('state.playingIndex'),-1);
      assert.equal(rows[3].classList.contains('playing'),false);
      assert.equal(rows[3].attributes['aria-current'],undefined);
      assert.equal(node('caption').value,'Unfinished draft');
    """)


def test_caption_follow_toggle_keeps_highlight_without_scrolling():
    run_ui(r"""
      install(Array.from({length:6},(_,i)=>({start_s:10+i*2,end_s:12+i*2})));
      assert.equal(node('followPlayback').checked,true);
      node('followPlayback').checked=false;node('followPlayback').onchange();
      media.currentTime=8.25;media.onseeking();
      assert.equal(evaluate('state.playingIndex'),4);
      assert.equal(node('segments').children[4].classList.contains('playing'),true);
      assert.equal(node('timeline').children[4].classList.contains('playing'),true);
      assert.equal(scrollWrites,0);
      node('followPlayback').checked=true;node('followPlayback').onchange();
      assert.equal(node('segments').scrollTop,100);assert.equal(scrollWrites,1);
      media.currentTime=8.5;media.ontimeupdate();assert.equal(scrollWrites,1);
    """)


def test_caption_playback_rate_is_explicit_and_animation_stops_when_paused():
    run_ui(r"""
      install([{start_s:10,end_s:12},{start_s:12,end_s:14}]);
      assert.equal(node('playbackRate').value,'1');assert.equal(media.playbackRate,1);
      const before=evaluate('JSON.stringify(state.segments)');
      for(const rate of ['1.5','2','1']){
        node('playbackRate').value=rate;node('playbackRate').onchange();
        assert.equal(media.playbackRate,Number(rate));
      }
      node('playbackRate').value='4';node('playbackRate').onchange();assert.equal(media.playbackRate,1);
      await media.play();assert.equal(callbacks.size,1);
      const [id,tick]=callbacks.entries().next().value;callbacks.delete(id);
      media.currentTime=2.5;tick();assert.equal(evaluate('state.playingIndex'),1);
      assert.equal(callbacks.size,1);media.pause();assert.equal(callbacks.size,0);
      assert.equal(evaluate('JSON.stringify(state.segments)'),before);
    """)


@pytest.mark.parametrize("stale_failure", [False, True])
def test_caption_switch_pauses_old_media_and_ignores_stale_source_requests(stale_failure):
    run_ui(r"""
      install([{start_s:10,end_s:12}]);await media.play();
      node('playbackQuality').value='original';
      const first=evaluate('load("first")'),second=evaluate('load("second")');
      assert.equal(media.paused,true);assert.equal(callbacks.size,0);assert.equal(media.src,'');
      assert.equal(evaluate('state.playingIndex'),-1);
      assert.equal(evaluate('state.result'),null);
      assert.equal(requests.length,2);
      complete(requests[1],result('second',100));await second;
      const metadata=media.onloadedmetadata;
      if(STALE_FAILURE)requests[0].reject(Error('Old request failed'));
      else complete(requests[0],result('first',10));
      await first;
      assert.equal(evaluate('state.sid'),'second');assert.match(media.src,/id=second/);
      assert.equal(media.onloadedmetadata,metadata);media.onloadedmetadata();
      assert.equal(media.currentTime,2);assert.equal(evaluate('sourceTime()'),102);
      assert.equal(evaluate('state.playingIndex'),0);assert.equal(evaluate('state.dirty'),false);
      assert.equal(node('caption').value,'Action second');assert.equal(media.paused,true);
    """.replace("STALE_FAILURE", json.dumps(stale_failure)))


def test_caption_quality_switch_preserves_time_editing_and_playback_state():
    run_ui(r"""
      install(Array.from({length:6},(_,i)=>({start_s:10+i*2,end_s:12+i*2})));
      assert.equal(node('playbackQuality').value,'preview');
      node('caption').value='Draft survives quality changes';node('caption').oninput();
      media.currentTime=6.25;media.ontimeupdate();
      const before=evaluate('JSON.stringify(state.segments)'),baseline=rebuilds;
      node('playbackQuality').value='original';node('playbackQuality').onchange();
      assert.equal(evaluate('sourceTime()'),16.25);assert.equal(media.currentTime,0);
      assert.match(media.src,/quality=original/);media.onloadedmetadata();
      assert.equal(media.currentTime,6.25);assert.equal(evaluate('state.pendingMediaTime'),null);
      await media.play();node('playbackQuality').value='preview';node('playbackQuality').onchange();
      assert.equal(media.paused,true);assert.equal(callbacks.size,0);
      assert.equal(evaluate('sourceTime()'),16.25);
      assert.match(requests[0].url,/playback\?id=existing/);
      complete(requests[0],{state:'ready',preview_url:'/caption/api/media?id=existing&quality=preview'});
      await settled();assert.match(media.src,/quality=preview/);media.onloadedmetadata();
      assert.equal(media.currentTime,6.25);assert.equal(media.paused,false);assert.equal(callbacks.size,1);
      assert.equal(evaluate('state.selected'),0);assert.equal(evaluate('state.dirty'),true);
      assert.equal(node('caption').value,'Draft survives quality changes');
      assert.equal(evaluate('JSON.stringify(state.segments)'),before);assert.equal(rebuilds,baseline);
    """)


def test_caption_old_preview_and_pending_poll_cannot_replace_new_source():
    run_ui(r"""
      install([{start_s:10,end_s:12}]);
      const preview=evaluate('configureMedia(1.25)');
      assert.match(requests[0].url,/playback\?id=existing/);
      node('playbackQuality').value='original';const next=evaluate('load("second")');
      complete(requests[1],result('second',100));await next;
      const metadata=media.onloadedmetadata;
      complete(requests[0],{state:'ready',preview_url:'/caption/api/media?id=existing&quality=preview'});
      await preview;
      assert.match(media.src,/id=second/);assert.match(media.src,/quality=original/);
      assert.equal(media.onloadedmetadata,metadata);media.onloadedmetadata();
      assert.equal(evaluate('sourceTime()'),102);assert.equal(evaluate('state.sid'),'second');
      node('playbackQuality').value='preview';const poll=evaluate('configureMedia(2)');
      complete(requests[2],{state:'pending',retry_after_s:2});await poll;
      assert.equal(timers.size,1);
      node('playbackQuality').value='original';const final=evaluate('load("third")');
      assert.equal(timers.size,0);
      complete(requests[3],result('third',200));await final;
      assert.match(media.src,/id=third/);assert.equal(evaluate('state.sid'),'third');
    """)


@pytest.mark.parametrize(("caption", "actions"), [
    ("  The left hand picks up the cup, puts it down, opens the lid and inserts a rod.\n",
     ["picks up", "puts", "down", "opens", "inserts"]),
    ("The hands picked up a box, pressed down its flaps, and are inserting a rod.",
     ["picked up", "pressed down", "inserting"]),
    ("Opening the box, the person is picking up a rod but never closes the lid.",
     ["Opening", "picking up", "never closes"]),
    ("The person is placing them back down and uses both hands to guide a rod.",
     ["placing", "back down", "guide"]),
])
def test_caption_action_words_are_marked_without_changing_display_or_copy_text(caption, actions):
    run_ui(r"""
      const caption=CAPTION,expected=ACTIONS;
      install([{start_s:10,end_s:12,caption}]);
      const display=node('segments').children[0].children[1],preview=node('action-preview');
      assert.equal(node('highlightActions').checked,true);
      const marked=display.querySelectorAll('strong');
      assert.deepEqual(marked.map(element=>element.textContent),expected);
      assert.ok(marked.every(element=>element.classList.contains('atomic-action')));
      // Selection/copy reads the same text; no markup or inserted separators enter the prose.
      assert.equal(display.textContent,caption);assert.equal(preview.textContent,caption);
      assert.equal(node('caption').value,caption);
      assert.equal(evaluate('state.segments[0].caption'),caption);
      assert.equal(evaluate('state.segments[0].review_status'),'unreviewed');
      assert.equal(evaluate('state.dirty'),false);
    """.replace("CAPTION", json.dumps(caption)).replace("ACTIONS", json.dumps(actions)))


def test_caption_highlight_avoids_common_nouns_and_preserves_html_as_plain_text():
    run_ui(r"""
      const noun='The left hand is in place beside the opening of the box and a set of rods from the stack, near the open box and an empty cover.';
      const hostile='The hand picks up <img src=x onerror="alert(1)"> & <script>alert(2)</script>  😄.\n';
      install([{start_s:10,end_s:12,caption:noun},{start_s:12,end_s:14,caption:hostile}]);
      const first=node('segments').children[0].children[1],second=node('segments').children[1].children[1];
      assert.deepEqual(first.querySelectorAll('strong'),[]);
      assert.equal(first.textContent,noun);assert.equal(second.textContent,hostile);
      assert.deepEqual(second.querySelectorAll('strong').map(element=>element.textContent),['picks up']);
      assert.deepEqual(second.querySelectorAll('img'),[]);assert.deepEqual(second.querySelectorAll('script'),[]);
      assert.equal(evaluate('state.segments[1].caption'),hostile);
      assert.equal(requests.length,0,'Reading highlights must not call a model or backend');
    """)


def test_caption_highlight_toggle_and_live_edit_keep_following_and_unsaved_draft():
    run_ui(r"""
      install(Array.from({length:6},(_,i)=>({start_s:10+i*2,end_s:12+i*2,
        caption:'The hand picks up item '+i+'.'})));
      const rows=[...node('segments').children],bars=[...node('timeline').children];
      const draft='The hand opens a box and inserts a rod.  Draft stays here.';
      node('caption').value=draft;node('caption').oninput();
      assert.equal(rows[0].children[1].textContent,draft);
      assert.equal(node('action-preview').textContent,draft);
      assert.deepEqual(node('action-preview').querySelectorAll('strong').map(element=>element.textContent),
        ['opens','inserts']);
      media.currentTime=6.25;media.ontimeupdate();
      assert.equal(evaluate('state.playingIndex'),3);assert.equal(node('segments').scrollTop,60);
      const before=evaluate('JSON.stringify(state)'),scroll=node('segments').scrollTop;
      for(const enabled of [false,true]){
        node('highlightActions').checked=enabled;node('highlightActions').onchange();
        assert.equal(rows[0].children[1].querySelectorAll('strong').length,enabled?2:0);
        assert.equal(node('action-preview').querySelectorAll('strong').length,enabled?2:0);
        assert.equal(rows[0].children[1].textContent,draft);assert.equal(node('caption').value,draft);
        assert.equal(evaluate('JSON.stringify(state)'),before);
        assert.equal(node('segments').scrollTop,scroll);
        assert.equal(node('segments').children[0],rows[0]);assert.equal(node('timeline').children[3],bars[3]);
        assert.equal(rows[3].classList.contains('playing'),true);
      }
      media.currentTime=8.25;media.onseeking();
      assert.equal(evaluate('state.playingIndex'),4);assert.equal(node('segments').scrollTop,100);
      assert.equal(evaluate('state.selected'),0);assert.equal(evaluate('state.dirty'),true);
      assert.equal(node('caption').value,draft);assert.equal(node('action-preview').textContent,draft);
      assert.equal(requests.length,0);
    """)


def test_caption_preparing_preview_has_playable_original_before_status_arrives():
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      const pending=evaluate('configureMedia(1.25)');
      assert.match(media.src,/id=existing/);assert.match(media.src,/quality=original/);
      assert.equal(typeof media.onloadedmetadata,'function');media.onloadedmetadata();
      assert.equal(media.currentTime,1.25);await media.play();media.currentTime=3.75;
      complete(requests[0],{state:'preparing',queued:true,retry_after_s:2});await pending;
      assert.match(media.src,/quality=original/);assert.equal(media.paused,false);
      assert.equal(media.currentTime,3.75);assert.equal(evaluate('sourceTime()'),13.75);
      assert.match(node('media-status').textContent,/暂用原画/);assert.equal(timers.size,1);
    """)


@pytest.mark.parametrize("paused_at_ready", [False, True])
def test_caption_ready_preview_uses_latest_playhead_and_pause_state_without_touching_draft(paused_at_ready):
    run_ui(r"""
      install(Array.from({length:6},(_,i)=>({start_s:10+i*2,end_s:12+i*2})));
      node('caption').value='Unsaved draft survives ready preview';node('caption').oninput();
      const before=evaluate('JSON.stringify(state.segments)'),baseline=rebuilds;
      const pending=evaluate('configureMedia(1.25)');
      const oldMetadata=media.onloadedmetadata;oldMetadata();await media.play();
      complete(requests[0],{state:'preparing',retry_after_s:1});await pending;
      media.currentTime=6.75;media.ontimeupdate();if(PAUSED_AT_READY)media.pause();
      const [timerId,timer]=timers.entries().next().value;timers.delete(timerId);
      const ready=timer.callback();
      complete(requests[1],{state:'ready',preview_url:'/caption/api/media?id=existing&quality=preview'});
      await ready;
      assert.match(media.src,/quality=preview/);assert.equal(evaluate('state.pendingMediaTime'),6.75);
      const currentMetadata=media.onloadedmetadata;oldMetadata();
      assert.equal(evaluate('state.pendingMediaTime'),6.75);assert.equal(media.currentTime,0);
      currentMetadata();assert.equal(media.currentTime,6.75);
      assert.equal(evaluate('sourceTime()'),16.75);assert.equal(media.paused,PAUSED_AT_READY);
      assert.equal(evaluate('state.selected'),0);assert.equal(evaluate('state.dirty'),true);
      assert.equal(node('caption').value,'Unsaved draft survives ready preview');
      assert.equal(evaluate('JSON.stringify(state.segments)'),before);assert.equal(rebuilds,baseline);
      oldMetadata();assert.equal(media.currentTime,6.75);assert.equal(media.paused,PAUSED_AT_READY);
    """.replace("PAUSED_AT_READY", json.dumps(paused_at_ready)))


@pytest.mark.parametrize("failed_request", [False, True])
def test_caption_preview_failure_keeps_original_playing(failed_request):
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      const pending=evaluate('configureMedia(1.25)');media.onloadedmetadata();await media.play();
      media.currentTime=4.5;const assignments=media.srcAssignments;
      if(FAILED_REQUEST)requests[0].reject(Error('Network failed'));
      else complete(requests[0],{state:'failed',error:'Encoder failed'});
      await pending;
      assert.match(media.src,/quality=original/);assert.equal(media.currentTime,4.5);
      assert.equal(media.paused,false);assert.equal(media.srcAssignments,assignments);
      assert.match(node('media-status').textContent,/继续用原画/);
      assert.equal(evaluate('state.pendingMediaTime'),null);
    """.replace("FAILED_REQUEST", json.dumps(failed_request)))


def test_caption_preview_status_network_retries_are_bounded_without_reloading_original():
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      let pending=evaluate('configureMedia(1.25)');media.onloadedmetadata();await media.play();
      media.currentTime=4.5;const assignments=media.srcAssignments;
      for(let attempt=0;attempt<4;attempt++){
        requests[attempt].reject(Error('Network failed'));await pending;
        assert.equal(media.srcAssignments,assignments);assert.equal(media.currentTime,4.5);
        assert.equal(media.paused,false);
        if(attempt<3){
          assert.equal(timers.size,1);
          const [timerId,timer]=timers.entries().next().value;timers.delete(timerId);pending=timer.callback();
        }else assert.equal(timers.size,0);
      }
      assert.equal(requests.length,4);assert.match(node('media-status').textContent,/继续用原画/);
    """)


def test_caption_preview_media_error_falls_back_once_and_original_error_is_explicit():
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      node('caption').value='Draft remains after decode failure';node('caption').oninput();
      const pending=evaluate('configureMedia(.5,true)');
      complete(requests[0],{state:'ready',preview_url:'/caption/api/media?id=existing&quality=preview'});
      await pending;media.onloadedmetadata();assert.equal(media.paused,false);
      media.currentTime=5.5;const previewError=media.onerror;previewError();
      assert.match(media.src,/quality=original/);assert.match(node('media-status').textContent,/已切回原画/);
      const assignments=media.srcAssignments,originalMetadata=media.onloadedmetadata,originalError=media.onerror;
      previewError();assert.equal(media.srcAssignments,assignments);
      assert.equal(media.onloadedmetadata,originalMetadata);
      originalMetadata();assert.equal(media.currentTime,5.5);assert.equal(media.paused,false);
      originalError();originalError();assert.equal(media.srcAssignments,assignments);
      assert.match(node('media-status').textContent,/原画.*无法播放/);
      assert.match(node('message').textContent,/视频加载失败/);
      assert.equal(node('message').classList.contains('error'),true);
      assert.equal(evaluate('state.selected'),0);assert.equal(evaluate('state.dirty'),true);
      assert.equal(node('caption').value,'Draft remains after decode failure');assert.equal(timers.size,0);
    """)


def test_caption_stale_metadata_error_and_preview_response_cannot_modify_new_source():
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      const old=evaluate('configureMedia(1.25,true)'),oldMetadata=media.onloadedmetadata,oldError=media.onerror;
      node('playbackQuality').value='original';const next=evaluate('load("second")');
      complete(requests[1],result('second',100));await next;
      const currentMetadata=media.onloadedmetadata,currentError=media.onerror,assignments=media.srcAssignments;
      oldMetadata();oldError();
      assert.equal(evaluate('sourceTime()'),102);assert.equal(evaluate('state.pendingMediaTime'),2);
      assert.equal(media.paused,true);assert.equal(media.srcAssignments,assignments);
      complete(requests[0],{state:'ready',preview_url:'/caption/api/media?id=existing&quality=preview'});await old;
      assert.match(media.src,/id=second/);assert.equal(media.onloadedmetadata,currentMetadata);
      assert.equal(media.onerror,currentError);currentMetadata();
      assert.equal(media.currentTime,2);assert.equal(media.paused,true);
      oldMetadata();oldError();assert.equal(media.currentTime,2);assert.equal(media.paused,true);
      assert.equal(node('caption').value,'Action second');assert.equal(evaluate('state.sid'),'second');
    """)


@pytest.mark.parametrize("cancel_autoplay", [False, True])
def test_caption_segment_play_can_wait_for_original_metadata_and_shell_pause_cancels_autoplay(cancel_autoplay):
    run_ui(r"""
      install([{start_s:10,end_s:20}]);
      const pending=evaluate('configureMedia(1.25)');
      complete(requests[0],{state:'preparing',retry_after_s:2});await pending;
      node('play').onclick();assert.equal(evaluate('state.playWhenReady'),true);
      if(CANCEL_AUTOPLAY)windowHandlers.get('message')({origin:context.location.origin,data:{type:'caption-pause'}});
      media.onloadedmetadata();assert.equal(media.currentTime,0);
      assert.equal(media.paused,CANCEL_AUTOPLAY);assert.equal(evaluate('state.playWhenReady'),false);
    """.replace("CANCEL_AUTOPLAY", json.dumps(cancel_autoplay)))
