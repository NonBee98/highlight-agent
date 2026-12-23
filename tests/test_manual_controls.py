"""按真实可视像素建片；按鼠标增量精调，原片和未动端保持精确。"""

import shutil
import subprocess
import unittest

from highlight_agent.frontend.nle_menu import MENU_JS
from highlight_agent.frontend.nle_pins import PINS_JS
from highlight_agent.frontend.nle_timeline import DRAG_JS


_DOM = r'''
const assert = require('node:assert/strict');
const document = {addEventListener(){}}, window = {addEventListener(){},NLE:{curTrack:'a|edit'}};
const w = {dataset:{taskId:'a',trackId:'edit'}}, monitor = {currentTime:0,pause(){}};
const vp = {clientWidth:1000}, box = {width:1000,left:-200};
const track = {getBoundingClientRect:()=>box};
const pins = [0,1].map(()=>({dataset:{at:'40'},style:{left:'40%'},closest:()=>w}));
const clip = {dataset:{idx:'0'},style:{left:'20%',width:'20%'},isConnected:true};
const grip = left=>({closest:()=>({classList:{contains:()=>left}})});
const event = (x,shift=false)=>({button:0,buttons:1,clientX:x,clientY:5,shiftKey:shift,preventDefault(){}});
const dur = ()=>100, fps = ()=>25, snap = (t,f)=>Math.max(0,Math.round(t*f)/f);
const vid = ()=>monitor, compMode = ()=>false, wrap = ()=>w, editingLocked = ()=>false;
const hideHover = ()=>{}, editorDialog = null, projectOp = null, restorePending = null;
const q = s=>({'.tl-track':track,'.tl-edit':track,'.tl-vp':vp,'.tl-wrap':w}[s] || s.startsWith('#frame_request'));
const qa = s=>s==='.tl-pin'?pins:[];
let edl=[], commits=[], history=0, notice, nleUiScale=1, bridgeSeq=0, editScrollLeft=0;
const edlOf = ()=>structuredClone(edl), snapshot = ()=>history++, pushEdl = (_,v)=>commits.push(v);
const pushIdx = i=>notice=i, push = (_,v)=>commits.push(v), scoped = (_,payload)=>payload;
const near = (a,b)=>assert(Math.abs(a-b)<1e-8, `${a} != ${b}`);
'''


@unittest.skipUnless(shutil.which('node'), 'Node.js required for script tests')
class ManualControls(unittest.TestCase):
    def run_js(self, body):
        code = _DOM + PINS_JS + MENU_JS + DRAG_JS + body
        result = subprocess.run(['node'], input=code, capture_output=True, encoding='utf-8', timeout=12)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_visible_fraction_zoom_and_scale(self):
        self.run_js(r'''
        for (const [width, zoom, scale] of [[1000,1,1],[500,1,1.25],[800,4,1],[480,8,1.5]]) {
          vp.clientWidth=width; box.width=width*zoom; nleUiScale=scale;
          createClipAtPlayhead(w);
          const [c]=commits.at(-1), px=(c.end-c.start)*box.width/dur();
          assert.equal(c.start,0); assert(px>=Math.max(80*scale,.12*width)-1e-8);
          assert(px<Math.max(80*scale,.12*width)+box.width/dur()/fps()+1e-8);
        }
        assert.equal(history,4);
        ''')

    def test_clamp_to_first_gap_preserve_exact_edges_and_full_track(self):
        self.run_js(r'''
        edl=[{start:0,end:12.000231},{start:16.123456,end:79.98654}];
        monitor.currentTime=1;createClipAtPlayhead(w);
        const [first,c,last]=commits[0];assert.deepEqual([first,last],edl);
        assert.equal(c.start,first.end);assert.equal(c.end,last.start);
        monitor.currentTime=100;createClipAtPlayhead(w);
        assert.equal(commits[1][2].start,88);assert.equal(commits[1][2].end,100);
        edl=[{start:0,end:100}];createClipAtPlayhead(w);
        assert.equal(notice,-99);assert.equal(history,2);assert.equal(commits.length,2);
        ''')

    def test_trim_both_ends_no_jump_clamp_and_cancel(self):
        self.run_js(r'''
        edl=[{start:20.000123,end:40.000456},{start:46.00123,end:80}];
        const start=left=>beginClipGesture({...event(190),target:grip(left)},w,clip);
        start(false);
        for (const [x,shift,expected] of [[210,false,42],[210,true,42],[230,true,42.4],
                                         [230,false,42.4],[250,false,44.4]]) {
          near(updateClipEdge(event(x,shift),w,fps()),expected);
          assert.equal(drag.edl[0].start,edl[0].start);
        }
        cancelTrim();assert.equal(clip.style.width,'20%');assert.equal(history,0);
        start(false);finishTrim(event(390),w,fps());
        assert.equal(commits[0][0].end,edl[1].start);assert.deepEqual(commits[0][1],edl[1]);
        start(true);finishTrim(event(230,true),w,fps());
        assert.equal(commits[1][0].start,20.8);assert.equal(commits[1][0].end,edl[0].end);
        assert.equal(history,2);
        ''')

    def test_trim_one_frame_at_120fps_without_moving_other_edge(self):
        self.run_js(r'''
        edl=[{start:20.000123,end:40.000456}];
        beginClipGesture({...event(190),target:grip(false)},w,clip);
        updateClipEdge(event(-180),w,120);
        near(drag.edl[0].end,20.000123 + 1/120);
        assert.equal(drag.edl[0].start,edl[0].start);
        cancelTrim();
        ''')

    def test_trim_discarded_on_reused_track_or_render(self):
        self.run_js(r'''
        edl=[{start:20,end:40}];
        for (const prop of ['taskId','trackId','render']) {
          const original = w.dataset[prop];
          beginClipGesture({...event(190),target:grip(false)},w,clip);
          updateClipEdge(event(212,true),w,25);
          w.dataset[prop] = 'replacement';
          clip.style.width='5%';clip.dataset.end='25';
          finishTrim(event(248,true),w,25);
          assert.equal(drag,null);assert.equal(history,0);assert.equal(commits.length,0);
          assert.equal(clip.style.width,'5%');assert.equal(clip.dataset.end,'25');
          w.dataset[prop] = original;
        }
        ''')

    def test_pin_off_center_pickup_scroll_cancel_and_single_release(self):
        self.run_js(r'''
        beginPinDrag(event(205),pins[0]);updatePinDrag(event(245,true),false);
        for(const p of pins){near(parseFloat(p.style.left),40.8);assert.equal(p.dataset.at,'40');}
        cancelPinDrag();assert(pins.every(p=>p.style.left==='40%'));assert.equal(commits.length,0);
        beginPinDrag(event(205),pins[0]);updatePinDrag(event(225),false);
        updatePinDrag(event(204),true);assert.equal(commits.length,0);
        assert(pins.every(p=>p.style.left==='40%'));
        beginPinDrag(event(205),pins[1]);updatePinDrag(event(225),false);
        updatePinDrag(event(205,true),false); // 鼠标已回起点，但精调后的目标不在原位。
        for(const p of pins)near(parseFloat(p.style.left),41.6);
        box.left-=10;updatePinDrag(event(205),true);assert.equal(commits.length,1);
        assert.equal(commits[0].op,'move_pin');assert.equal(commits[0].from_at,40);
        near(commits[0].to_at,42.6);assert.equal(history,0);
        ''')
