"""运行实际快捷键、工具栏、删片与回执闭包，分别控制 DOM 重挂和桥回执的到达顺序。"""
import shutil
import subprocess
import unittest

from highlight_agent.frontend.nle_controls import EDITOR_EVENTS_JS, TOOLBAR_JS
from highlight_agent.frontend.nle_menu import MENU_JS
from highlight_agent.frontend.nle_shortcuts import SHORTCUT_JS
from highlight_agent.frontend.nle_state import STATE_JS


_DOM = r'''
const assert = require('node:assert/strict'), sent = [], listeners = {}, warnings = [];
let now = 1000, drag, editorDialog, projectOp, restorePending, framePending, recentEdit;
let timelineClick = '', timelineHover = '', popup = null, pendingUploads = [];
Date.now = () => now;
const watch = (event, cb) => (listeners[event] ??= []).push(cb);
const body = {}, window = {NLE:{mem:{}, kfSel:-1}, addEventListener:watch}, S = window.NLE;
const old = [{start:0,end:.05},{start:.25,end:.3333333333333333,title:'原片'}];
const data = {textContent:JSON.stringify(old)}, reply = {}, page = {value:'a'.repeat(64)};
const d = {track:'edit', taskId:'A', trackId:'t1', render:'1', mediaKey:'media',
           duration:'1', fps:'120', sel:'-1', selSet:'[0,1]'};
const button = act => ({dataset:{act}, disabled:true, closest:s=>s==='[data-act]'?buttons[act]:null});
const buttons = {undo:button('undo'),redo:button('redo'),del:button('del')};
const bridge = id => ({dispatchEvent(e){if(e.type==='input')sent.push({id,...JSON.parse(this.value)});}});
const edit = bridge('edit'), sync = bridge('sync'), monitor = {paused:true,currentSrc:'video.mp4'};
const track = {dataset:d, isConnected:true, querySelector:query, querySelectorAll:()=>[]};
function query(s) {
  if (s==='.tl-wrap') return track;
  if (s==='.tl-data') return data;
  if (s==='.tl-kfdata') return {textContent:'[]'};
  if (s==='#nle_monitor') return {querySelector:()=>monitor};
  if (s.startsWith('#workspace_page')) return page;
  if (s.startsWith('#frame_reply')) return reply;
  if (s.startsWith('#tl_edit')) return edit;
  if (s.startsWith('#tl_sync')) return sync;
  if (s.includes('.pop-wrap')) return popup;
  if (s.startsWith('.tl-btn')) return buttons[s.match(/data-act=['"]([^'"]*)/)[1]];
}
const document = {activeElement:body, addEventListener:watch, querySelector:query, querySelectorAll:()=>[]};
const setInterval=()=>{}, cancelPinDrag=()=>{}, paintSel=()=>{}, noteFile=s=>warnings.push(s);
const processing=()=>false, ownsProcessing=()=>true, settingsHub={key(){}}, stepSettingRadio=()=>{};
const frameWritePending=()=>!!historyPending || changingTrack(), editingLocked=frameWritePending;
const action = (code, fields={}) => handleEditorKey({target:document.activeElement, code, ...fields,
  preventDefault(){},stopImmediatePropagation(){}});
function tick() { wrap(); receiveHistory(); syncToolbar(monitor,false); }
function start(empty=false) {
  tick();
  if (!empty) S.undo.push('old');
  tick(); action('Delete'); now+=160; tick();
  assert.deepEqual(sent.map(x=>x.id),['edit']); assert.deepEqual(sent[0].edl,[]);
}
function ack(n,ok=true) { reply.value=JSON.stringify({history:true,n,ok}); tick(); }
function render(edl=[],n=sent[0].n) {
  d.render=String(+d.render+1); d.editN=String(n); d.selSet='[]';
  data.textContent=JSON.stringify(edl); tick();
}
const undo=()=>action('KeyZ',{ctrlKey:true});
function clickUndo() {
  assert.equal(buttons.undo.disabled,false);
  listeners.click.forEach(cb=>cb({target:buttons.undo}));
}
'''


@unittest.skipUnless(shutil.which('node'), 'Node.js required for editor interaction tests')
class FastUndo(unittest.TestCase):
    def js(self, scenario):
        code = _DOM + STATE_JS + MENU_JS + SHORTCUT_JS + TOOLBAR_JS + EDITOR_EVENTS_JS + scenario
        result = subprocess.run(['node', '-'], input=code, capture_output=True, encoding='utf-8', timeout=12)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_ack_before_render_waits_and_only_replays_own_edit(self):
        self.js(r'''
        start(); undo(); undo(); action('KeyZ',{metaKey:true});
        const n=sent[0].n;
        assert.deepEqual(S.undo,['old']); assert.equal(sent.length,1);
        ack(n+10); assert.deepEqual(S.undo,['old']);
        ack(n); assert.equal(sent.length,1); assert.deepEqual(S.undo,['old']);
        render([],n+1); assert.equal(sent.length,1);
        render(old,n); assert.equal(sent.length,1);
        render(); tick();
        assert.deepEqual(sent.map(x=>x.id),['edit','sync']);
        assert.deepEqual(sent[1].edl,old); assert.deepEqual(sent[1].base,[]);
        assert.deepEqual(sent[1].selSet,[0,1]); assert.equal(sent[1].task_id,'A');
        assert.equal(sent[1].track_id,'t1'); assert.equal(S.undo.length,2); assert.equal(S.redo.length,0);
        undo(); render(old,sent[1].n); ack(sent[1].n); tick();
        assert.deepEqual(S.undo,['old']); assert.equal(S.redo.length,1);
        assert.deepEqual(JSON.parse(S.redo[0]).edl,[]); assert.equal(sent.length,2);
        ''')

    def test_recut_uses_one_slot_and_moves_only_on_matching_receipt(self):
        self.js(r'''
        const box = {value:''}, originalQuery = document.querySelector;
        document.querySelector = s => s.startsWith('#undo_push') ? box :
          s.startsWith('#undo_limit_value') ? {value:'1'} : originalQuery(s);
        function syncClipCard() {}
        monitor.pause = () => { monitor.paused = true; };
        tick();
        const owner = S.mem[S.curTrack];
        owner.t = .25;
        const recut = {task_id:'A', track_id:'t1', kind:'recut', token:'a'.repeat(32)};
        box.value = JSON.stringify({nonce:41, snap:recut}); tick();
        assert.equal(JSON.parse(S.undo[0]).t,.25);
        assert.equal(owner.t,0);
        owner.t = .15;
        recut.token = 'b'.repeat(32);
        box.value = JSON.stringify({nonce:42, snap:recut}); tick(); tick();
        assert.equal(S.undo.length,1);
        assert.equal(JSON.parse(S.undo[0]).token,recut.token);
        applyHistory(true);
        assert.equal(sent[0].token,recut.token);
        assert.deepEqual(sent[0].base,old.map(c=>[c.start,c.end]));
        assert.equal(sent[0].undo,true);
        assert.equal('edl' in sent[0],false);
        ack(sent[0].n,false);
        assert.equal(S.undo.length,1); assert.equal(S.redo.length,0);
        applyHistory(true); ack(sent[0].n);
        assert.equal(S.undo.length,1);
        ack(sent[1].n);
        assert.equal(S.undo.length,0); assert.equal(S.redo.length,1);
        assert.equal(owner.t,.15);
        applyHistory(false); assert.equal(sent[2].undo,false); ack(sent[2].n);
        assert.equal(S.undo.length,1); assert.equal(S.redo.length,0);
        assert.equal(owner.t,0);
        ''')

    def test_empty_stack_button_or_meta_before_receipt(self):
        for trigger in ('clickUndo()', "action('KeyZ',{metaKey:true})"):
            with self.subTest(trigger=trigger):
                self.js('start(true);' + trigger + r''';
                render(); assert.equal(sent.length,1); assert.equal(S.undo.length,0);
                ack(sent[0].n); tick(); assert.equal(sent.length,2);
                assert.deepEqual(sent[1].edl,old); assert.equal(S.undo.length,1);
                ack(sent[1].n,false); assert.equal(S.undo.length,1); assert.equal(S.redo.length,0);
                ''')

    def test_failed_or_expired_write_never_undoes_older_entry(self):
        for fail in ("ack(sent[0].n,false)", "now+=61000; tick(); ack(sent[0].n)"):
            with self.subTest(fail=fail):
                self.js('start(); undo(); ' + fail + r''';
                render(); tick(); assert.deepEqual(S.undo,['old']); assert.equal(S.redo.length,0);
                assert.equal(sent.length,1); assert.equal(historyPending,null);
                ''')

    def test_intervening_context_switch_cancels_even_after_return(self):
        for change in ("d.taskId='B';tick();d.taskId='A'", "d.trackId='t2';tick();d.trackId='t1'",
                       "d.mediaKey='changed';tick();d.mediaKey='media'", "page.value='b'.repeat(64)",
                       "popup={};tick();popup=null", "editorDialog={};tick();editorDialog=null",
                       "projectOp={};tick();projectOp=null", "S.replacingSource=true;tick();S.replacingSource=false",
                       "document.activeElement={tagName:'TEXTAREA'};tick();document.activeElement=body",
                       "S.mem['A|t1']={undo:['new'],redo:[]}"):
            with self.subTest(change=change):
                self.js('start(); undo(); ' + change + r''';
                render(); ack(sent[0].n); tick(); assert.equal(sent.length,1);
                assert.equal(S.redo.length,0);
                if(S.undo[0]==='new') assert.deepEqual(S.undo,['new']);
                else assert.equal(S.undo[0],'old');
                ''')

    def test_no_queue_for_input_composition_repeat_or_redo(self):
        self.js(r'''
        start(); document.activeElement={isContentEditable:true};undo();document.activeElement=body;
        editorDialog={};undo();editorDialog=null;
        action('KeyZ',{ctrlKey:true,repeat:true});action('KeyZ',{metaKey:true,isComposing:true});
        action('KeyZ',{shiftKey:true,ctrlKey:true});render();ack(sent[0].n);
        assert.equal(sent.length,1); assert.equal(S.undo.length,2);
        undo(); assert.equal(sent.length,2);assert.deepEqual(sent[1].edl,old);
        ''')

    def test_split_menu_and_exact_cut(self):
        self.js(r'''
        tick();S.selSet=new Set([0]);S.sel=0;
        function validBounds(){return true}
        function canAssess(){return false}
        const pos=2/120;
        assert(clipMenuOptions(track,{idx:0,t:.025}).html.includes("data-m='split'"));
        doSplit(track,0,pos);
        assert.deepEqual(sent[0].edl.map(c=>[c.start,c.end]),[[0,pos],[pos,.05],[.25,old[1].end]]);
        ''')
