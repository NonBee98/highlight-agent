"""Exercise the shipped gallery closure, with deterministic monitor and decoder events."""
import shutil
import subprocess
import unittest

from highlight_agent.frontend.clip_gallery import GALLERY_JS


_DOM = r'''
const assert = require('node:assert/strict');
let w, monitor, seeks = 0, players = [], restorePending = null;
const window = {NLE:{selSet:new Set()}}, editorDialog = null, projectOp = null, drag = null;
class Element {
  constructor(tag) {
    Object.assign(this, {tag, dataset:{}, attrs:{}, children:[], isConnected:true, offsetHeight:60});
  }
  get offsetTop() { return Math.floor(+this.dataset.idx / 2) * 60; }
  setAttribute(name, value) { this.attrs[name] = value; }
  remove() { if (this.parent) this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; }
  insertBefore(child, next) {
    child.remove(); child.parent = this;
    this.children.splice(next ? this.children.indexOf(next) : this.children.length, 0, child);
  }
  appendChild(child) { this.insertBefore(child, null); }
  prepend(child) { this.insertBefore(child, this.children[0]); }
  closest() { return this; }
  getContext() {
    return {drawImage: src => { this.pixel = src.tag === 'video' ? [src.src, src.currentTime] : src.pixel; }};
  }
}
class Player extends Element {
  constructor() { super('video'); players.push(this); this.readyState = 2; this.videoWidth = 800; this.videoHeight = 450; }
  set currentTime(t) { this.time = t; seeks++; }
  get currentTime() { return this.time; }
  removeAttribute() { this.src = ''; }
  load() { this.released = true; }
}
const document = {createElement: tag => tag === 'video' ? new Player() : new Element(tag)};
const grid = Object.assign(new Element('grid'), {scrollTop:0, clientHeight:120, clientWidth:240}), count = {};
function q(s, root) {
  if (s === '.tl-wrap') return w;
  if (s.endsWith('.gallery-grid')) return grid;
  if (s.endsWith('.gallery-count')) return count;
  if (s.startsWith('.tl-clip[')) return root.blocks[+s.split('"')[1]];
}
const qa = (s,r) => r.blocks, edlOf = r => r.edl, vid = () => monitor, wrap = () => w;
const presentationTime = t => t, jumps = [], seekClipStart = (_,i) => jumps.push(i);
function select(_, i) { window.NLE.selSet = new Set(window.NLE.selSet.has(i) ? [] : [i]); }
const A = 'blob:video-a', B = 'blob:video-b', one = [0,1,0,.96], two = [1,2,1,1.96];
function mount(task, track, url, ranges = [one], selected = []) {
  w = {dataset:{taskId:task, trackId:track, track:track === 'source' ? 'src' : 'edit'},
       edl:ranges.map(([start,end]) => ({start,end})),
       blocks:ranges.map(([start,end,firstPts,lastPts],idx) => ({title:track,
         dataset:{idx:String(idx), start:String(start), end:String(end), firstPts:String(firstPts), lastPts:String(lastPts)}}))};
  if (!monitor || monitor.src !== url) monitor = {src:url,currentSrc:url,readyState:2,paused:true};
  window.NLE.selSet = new Set(selected);
}
const tick = () => galleryTick(w,monitor,w.edl), button = (i=0) => grid.children[i];
const image = (i=0) => button(i)?.children.find(c => c.tag === 'canvas');
function pending() {
  const p = players.at(-1);
  if (p?.onloadedmetadata) p.onloadedmetadata();
  return p;
}
function finish(n=5) {
  for (let i=0; i<n; i++) { tick(); const p = pending(); if (p?.onseeked) p.onseeked(); }
}
'''


@unittest.skipUnless(shutil.which('node'), 'Node.js required for gallery interactions')
class GalleryCacheTest(unittest.TestCase):
    def run_js(self, script):
        result = subprocess.run(['node', '-'], input=_DOM + GALLERY_JS + script,
                                encoding='utf-8', capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_inspect_thumbnail_only_in_folded_live_workspace(self):
        self.run_js("""
        let folded=false, shown=[], stopped=0, menuEl;
        const infoOption='切片信息', hideMenu=()=>{menuEl=null};
        function mountMenu(x,y,text) { assert.equal(text,infoOption);menuEl={x,y}; }
        function inspectorTarget(track,i) { return folded ? {block:track.blocks[i],i} : null; }
        function bindInspector(menu,hit) { shown.push([menu.x,menu.y,hit.i]); }
        mount('p','t1',A,[one,two],[0]);finish();monitor.pause=()=>stopped++;
        const ev = {target:button(1),clientX:19,clientY:86,preventDefault(){},stopPropagation(){}};
        const context = grid.oncontextmenu;
        context(ev); assert.equal(stopped,0); assert.equal(menuEl,undefined);
        folded=true; context(ev); assert.deepEqual(shown,[[19,86,1]]);
        assert.equal(stopped,1); assert.deepEqual(jumps,[]);
        // Stale thumbnails must never resolve by the old index alone.
        w.edl[1].end+=.2; context(ev); assert.equal(shown.length,1);
        mount('p','source',A,[]);tick();assert.equal(grid.oncontextmenu,null);
        context(ev);assert.equal(shown.length,1);
        """)

    def test_tracks_duplicate_ranges_and_selection(self):
        self.run_js('''
        mount('p','t1',A,[one,two],[0]); finish(); assert.equal(seeks,2);
        const old = button(), oldImage = image(), oldClick = grid.onclick;
        mount('p','t2',A,[two,one,one],[1]); tick();
        assert.deepEqual(image()?.pixel,[A,1.48]); assert.deepEqual(image(1)?.pixel,[A,.48]);
        assert.notEqual(button(1),old); assert.notEqual(image(1),oldImage);
        assert.notEqual(image(1),image(2)); assert.deepEqual(image(1).pixel,image(2).pixel);
        assert.equal(button().attrs['aria-pressed'],'false'); assert.equal(button(1).attrs['aria-pressed'],'true');
        assert.equal(button(1).title,'#2 · t2'); oldClick({target:old}); grid.onclick({target:old});
        assert.deepEqual(jumps,[]); grid.onclick({target:button()}); assert.deepEqual(jumps,[0]);
        mount('p','source',A,[]); tick(); assert.equal(grid.children.length,0);
        mount('p','t1',A,[one,two]); finish(); assert.equal(seeks,2); assert.equal(players.length,1);
        ''')

    def test_projects_and_out_of_order_monitor(self):
        self.run_js('''
        mount('p','t',A); finish();
        mount('q','t',A); tick(); assert(!image()); // 新时间轴先到，仍是上个项目的监视器
        monitor.src = B; tick(); assert(!image());
        monitor.currentSrc = B; monitor.readyState = 0; tick(); assert(!image());
        monitor.readyState = 2; finish(); assert.deepEqual(image().pixel,[B,.48]);
        mount('p','t',B); finish(); assert(!image()); assert.equal(seeks,2);
        monitor.src = monitor.currentSrc = A; tick(); assert.deepEqual(image()?.pixel,[A,.48]);
        monitor.src = monitor.currentSrc = B; tick(); assert(!image()); // 监视器先到，旧时间轴仍在
        mount('q','t',B); tick(); assert.deepEqual(image()?.pixel,[B,.48]);
        mount('same','t',B); finish(); assert.deepEqual(image().pixel,[B,.48]);
        assert.equal(seeks,2); assert.equal(players.length,2);
        ''')

    def test_exact_cuts_pts_invalid_and_partial_hit(self):
        self.run_js('''
        mount('p','t',A,[one,two]); finish();
        mount('p','t',A,[[0,1.0000001,0,.96],two]); tick();
        assert(!image()); assert.deepEqual(image(1).pixel,[A,1.48]); finish(); assert.equal(seeks,3);
        mount('p','t',A,[[0,1,.01,.95],two]); finish(); assert.equal(seeks,4); // 相同中点
        mount('p','t',A,[one,two]); w.blocks[0].dataset.noFrame = '1'; finish(); assert(!image());
        mount('p','t',A,[one,two]); w.blocks[0].dataset.end = '2'; finish(); assert(!image());
        mount('p','t',A,[one,two]); w.blocks[0].dataset.firstPts = ''; finish(); assert(!image());
        mount('p','other',A,[[0,.99,0,.96],two]); tick(); assert(!image());
        assert.deepEqual(image(1)?.pixel,[A,1.48]); finish(); assert.equal(seeks,5);
        mount('p','t',A,[one,two]); finish(); assert.equal(seeks,5);
        mount('p','t',B); finish(); assert.equal(seeks,6); assert.deepEqual(image().pixel,[B,.48]);
        ''')

    def test_source_track_and_slow_project_switch(self):
        self.run_js('''
        mount('p','t',A); monitor.duration = 20; w.dataset.duration = '20'; finish();
        mount('q','t',A); w.dataset.duration = '30'; finish(); assert(!image());
        monitor.src = monitor.currentSrc = B; monitor.duration = 30; finish();
        assert.deepEqual(image().pixel,[B,.48]); assert.equal(seeks,2);
        mount('r','source',A,[]); finish();
        mount('q','t',A); finish(); assert(!image()); assert.equal(seeks,2);
        mount('q','t',B); tick(); assert.deepEqual(image()?.pixel,[B,.48]);
        mount('p','t',A); tick(); assert.deepEqual(image()?.pixel,[A,.48]);
        assert.equal(seeks,2);
        ''')

    def test_late_frame_and_restore(self):
        self.run_js('''
        mount('p','t',A); tick(); const old = pending(), late = old.onseeked;
        mount('q','t',B); late(); assert(!image()); tick(); assert(old.released);
        late(); assert(!image()); finish(); assert.deepEqual(image().pixel,[B,.48]);
        mount('p','t',A); tick(); assert(!image()); finish(); assert.equal(seeks,3);
        restorePending = {}; tick(); assert.equal(grid.children.length,0);
        restorePending = null; mount('q','t',B); finish(); assert.equal(seeks,3);
        mount('q','t',B,[two]); tick(); const stale = pending().onseeked;
        w.blocks[0].dataset.lastPts = '1.90'; stale(); assert(!image());
        tick(); stale(); assert(!image()); finish(); assert.deepEqual(image().pixel,[B,1.45]);
        ''')

    def test_lru_and_visible_window(self):
        self.run_js('''
        const clips = Array.from({length:300},(_,i) => [i,i+1,i,i+.96]);
        mount('p','t',A,clips); finish(20); assert.equal(seeks,8);
        for(let i=0;i<300;i+=4) { grid.scrollTop = i/2*60; finish(10); }
        assert.equal(seeks,300); assert(grid.children.filter((_,i)=>image(i)).length<=64);
        mount('p','other',A,[clips[299],clips[0]]); tick();
        assert.deepEqual(image()?.pixel,[A,299.48]); assert(!image(1)); finish(); assert.equal(seeks,301);
        // 300 帧 + 重取第 0 帧后，192 项缓存里最早的是 109。使用它应淘汰 110 而不是 109。
        mount('p','touch',A,[clips[109],clips[1]]); finish(); assert.equal(seeks,302);
        const recent = image().pixel;
        mount('p','check',A,[clips[109],clips[110]]); tick();
        assert.deepEqual(image()?.pixel,recent); assert(!image(1));
        ''')
