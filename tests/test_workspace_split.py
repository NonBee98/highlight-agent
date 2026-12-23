"""Offline divider interactions, including the editor's document-capture shortcuts."""

import json
import shutil
import subprocess
import unittest

from highlight_agent.frontend.nle_assets import NLE_JS
from highlight_agent.frontend.workspace_split import SPLIT_CSS, SPLIT_JS


class SplitAssets(unittest.TestCase):
    def test_only_gutters_and_local_css_pixels(self):
        for name in ('left', 'right', 'timeline'):
            self.assertIn(f'[data-ha-split={name}]', SPLIT_CSS)
        for name in ('left', 'right'):
            self.assertIn(f'button[data-ha-fold={name}]', SPLIT_CSS)
        self.assertIn('.nle-side[hidden] { display: none !important;', SPLIT_CSS)
        self.assertIn('.nle-side[hidden] + [data-ha-rail]', SPLIT_CSS)
        self.assertIn('flex: 0 0 48px', SPLIT_CSS)
        self.assertIn('button[data-ha-action=open] { margin-top: auto;', SPLIT_CSS)
        self.assertIn('var(--ha-gutter)', SPLIT_CSS)
        self.assertIn(':focus-visible', SPLIT_CSS)
        self.assertNotRegex(SPLIT_CSS, r'\b(?:zoom|transform)\s*:|position:\s*fixed')
        self.assertNotRegex(SPLIT_JS, r'setInterval|devicePixelRatio|nleUiScale|\.NLE\b')


@unittest.skipUnless(shutil.which('node'), 'Node.js required for script tests')
class SplitInteraction(unittest.TestCase):
    def run_js(self, script):
        result = subprocess.run(['node', '-e', _DOM + script], input=json.dumps(NLE_JS),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_deferred_mount_gaps_defaults_and_stacking(self):
        self.run_js(r'''
        const page = boot();
        const {row, center, left, right, bars, sizes, resize, saved, doc} = page;
        assert.equal(row.children[0], left); assert.equal(row.children.at(-1), right);
        assert.deepEqual(bars().map(b=>b.attrs.role), ['separator','separator','separator']);
        for (const b of bars()) { assert.equal(b.tabIndex, 0); assert(b.attrs['aria-label']); }
        for (const [name, dir, edge, base] of [['left','vertical','left',238],
            ['right','vertical','right',284], ['timeline','horizontal','bottom',260]]) {
          const b = page.bar(name);
          assert.equal(b.attrs['aria-orientation'], dir); assert.equal(b.style[edge], base+'px');
          assert.equal(+b.attrs['aria-valuenow'], base);
          b.fire('pointermove', {clientX:200,clientY:200}); b.fire('pointerdown'); b.fire('pointerup');
        }
        assert.deepEqual(sizes, {}); assert.equal(saved.size, 0);
        resize(750); assert.equal(bars().length, 0);
        resize(1400, true); assert.equal(bars().length, 0);
        doc.fullscreenElement = center; resize(1400); assert.equal(bars().length, 0);
        doc.fullscreenElement = null;
        resize(1400); resize(1400); assert.equal(bars().length, 3);
        assert.equal(center.children.at(-1), page.timeline);
        assert.deepEqual(sizes, {});
        ''')

    def test_inspector_mounts_after_its_column(self):
        self.run_js(r'''
        const page = boot(new Map(), true);
        assert.equal(page.bar('right').style.right, page.right.getBoundingClientRect().width+'px');
        assert.deepEqual(page.sizes, {});
        ''')

    def test_pane_resize_without_window_resize_or_drag_feedback(self):
        self.run_js(r'''
        const {bar, reflow, sizes, prefs} = boot();
        const right = bar('right');
        reflow({right:290.2, left:243.6, timeline:267.6});
        assert.equal(right.style.right, '290.2px');
        assert.equal(bar('left').style.left, '243.6px');
        assert.equal(bar('timeline').style.bottom, '267.6px');
        assert.deepEqual(sizes, {});
        right.fire('pointerdown'); right.fire('pointermove', {clientX:80});
        reflow({left:250}); // Divider movement and an unrelated panel layout in the same delivery.
        assert.equal(sizes['--ha-right-size'], '310px'); assert.deepEqual(prefs(), {});
        right.fire('pointerup', {clientX:70}); reflow({});
        assert.deepEqual(prefs(), {right:320}); assert.equal(right.style.right, '320px');
        right.fire('dblclick'); assert.equal(right.style.right, '290.2px');
        ''')

    def test_pointer_directions_capture_cancel_and_reset(self):
        self.run_js(r'''
        const {bar, sizes, key, win, saved, prefs} = boot();
        for (const [name, prop, expected] of [['left','clientX',268], ['right','clientX',314],
                                               ['timeline','clientY',290]]) {
          const b = bar(name), pt = {[prop]:name==='left' ? 130 : 70};
          assert.equal(b.attrs['aria-label'], {left:'左栏宽度',right:'右栏宽度',timeline:'时间轴高度'}[name]);
          assert.equal(b.title, b.attrs['aria-label']+'（双击复位）');
          const css = '--ha-'+name+'-size';
          for (const cancel of ['pointercancel','lostpointercapture','Escape','blur']) {
            b.fire('pointerdown'); b.fire('pointermove', {...pt,pointerId:2});
            assert.equal(sizes[css], undefined);
            b.fire('pointermove', pt); assert.equal(sizes[css], expected+'px');
            assert.equal(prefs()[name], undefined);
            if (cancel === 'Escape') key(cancel); else if (cancel==='blur') win.fire(cancel); else b.fire(cancel);
            b.fire('pointerup', pt); assert.equal(sizes[css], undefined);
          }
          b.fire('pointerdown'); b.fire('pointermove', pt); b.fire('pointerup', pt);
          assert.equal(prefs()[name], expected);
        }
        assert.deepEqual(prefs(), {left:268, right:314, timeline:290});
        bar('right').fire('pointerdown'); bar('right').fire('pointermove',{clientX:160}); key('Escape');
        assert.equal(sizes['--ha-right-size'], '314px');
        bar('left').fire('dblclick'); assert.deepEqual(prefs(), {right:314, timeline:290});
        bar('right').focus(); key('Enter'); assert.deepEqual(prefs(), {timeline:290});
        bar('timeline').fire('dblclick'); assert.equal(saved.size, 0); assert.deepEqual(sizes, {});
        ''')

    def test_focused_arrows_do_not_reach_real_editor_seek_handler(self):
        self.run_js(r'''
        const {bar, key, prefs, doc, win, video, row} = boot();
        const state = () => JSON.stringify([win.NLE.sel, [...win.NLE.selSet], win.NLE.undo,
            win.NLE.redo, win.NLE.zoom, win.NLE.dispT, video.currentTime, video.pauses]);
        const before = state();
        bar('left').focus(); key('ArrowRight'); key('ArrowLeft',{shiftKey:true});
        bar('right').focus(); key('ArrowLeft');
        bar('timeline').focus(); key('ArrowUp'); key('ArrowRight');
        assert.deepEqual(prefs(), {left:243,right:290,timeline:266});
        key('Enter'); bar('left').fire('dblclick');
        assert.equal(state(), before);
        row.inert = true; key('ArrowUp'); row.inert = false;
        assert.deepEqual(prefs(), {right:290});
        doc.activeElement = row; key('ArrowRight'); // Positive control: editor still seeks.
        assert.equal(video.currentTime, 8); assert.equal(video.pauses, 1);
        ''')

    def test_fold_controls_keep_rail_space_and_editor_state(self):
        self.run_js(r'''
        const {row,left,center,right,fold,bars,bar,key,win,doc,video,vp,saved,reflow} = boot();
        const s=win.NLE, track=s.mounted, original=bar('left'), L=fold('left'), R=fold('right');
        left.scrollTop=75; right.scrollTop=62;
        const state=()=>JSON.stringify([s.curTrack,s.sel,[...s.selSet],s.undo,s.redo,s.zoom,s.dispT,
          video.currentTime,video.pauses,video.paused,vp.scrollLeft,left.scrollTop,right.scrollTop]);
        const before=state(), width=()=>center.getBoundingClientRect().width, initial=width();
        for(const [b,pane] of [[L,left],[R,right]]){
          assert.equal(b.tagName,'BUTTON'); assert.equal(b.type,'button');
          assert.equal(b.attrs['aria-controls'],pane.id); assert.equal(b.attrs['aria-expanded'],'true');
          assert(b.title && b.title===b.attrs['aria-label']); assert.match(b.innerHTML,/<svg /);
        }
        const title=L.title;
        L.focus(); key('Space'); reflow({});
        assert(left.hidden && !right.hidden); assert.equal(bar('left').dataset.collapsed,'1');
        assert.equal(width(),initial+238-48); assert.equal(L.attrs['aria-expanded'],'false');
        assert.notEqual(L.title,title); assert.equal(L.title,L.attrs['aria-label']);
        assert.equal(doc.activeElement,L); assert.equal(state(),before);
        R.focus(); key('Enter'); reflow({});
        assert.equal(bars().length,3); assert.equal(bar('right').dataset.collapsed,'1'); assert.equal(width(),row.getBoundingClientRect().width-48-8);
        assert.equal(doc.activeElement,R); assert.equal(state(),before);
        L.fire('click'); assert(!left.hidden && right.hidden); assert.equal(bar('left'),original);
        R.fire('click'); assert.equal(width(),initial); assert.equal(saved.size,0);
        assert.equal(row.children[0],left); assert.equal(row.children.at(-1),right);
        assert.equal(s.mounted,track); assert.equal(state(),before);
        doc.activeElement=row; key('Space'); assert.equal(video.pauses,1); // Outside the buttons, normal playback.
        ''')

    def test_embedded_buttons_separate_click_drag_and_cancel(self):
        self.run_js(r'''
        for (const name of ['left','right']) {
          const page=boot(), b=page.bar(name), button=page.fold(name), pane=page[name];
          const initial=+b.attrs['aria-valuenow'], x=name==='left'?125:75;
          assert.equal(button.parentNode,b);
          assert(!page.timeline.children.includes(button));
          const down=()=>b.fire('pointerdown',{target:button});
          const up=clientX=>{
            b.fire('pointerup',{clientX});
            button.fire('click',{detail:1});
          };
          down(); up(x); assert(!pane.hidden); assert.equal(page.prefs()[name],initial+25);
          down(); b.fire('pointermove',{clientX:x}); up(100); assert(!pane.hidden);
          down(); b.fire('pointermove',{clientY:120}); up(100); assert(!pane.hidden);
          down(); page.key('Escape'); up(100); assert(!pane.hidden);
          down(); up(102); assert(pane.hidden); assert.equal(button.parentNode,b);
          down(); b.fire('pointermove',{clientX:x}); page.key('Escape'); up(x);
          assert(pane.hidden); assert.equal(page.prefs()[name],initial+25);
          down(); up(100); assert(!pane.hidden); assert.equal(+b.attrs['aria-valuenow'],initial+25);
          b.fire('dblclick'); assert.equal(+b.attrs['aria-valuenow'],initial);
        }
        ''')

    def test_restore_bars_click_drag_cancel_and_keyboard(self):
        self.run_js(r'''
        for (const side of ['left','right']) {
          const p=boot(), b=p.bar(side), fold=p.fold(side), pane=p[side], sign=side==='left'?1:-1;
          const drag=side==='left'?230:-295;
          b.fire('pointerdown'); b.fire('pointerup',{clientX:100+8*sign});
          const width=p.prefs()[side]; fold.click(); assert(pane.hidden);
          assert.match(b.title,/点击展开/); assert.equal(b.attrs['aria-valuenow'],'0');
          b.fire('pointerdown'); b.fire('pointerup',{clientX:102});
          assert(!pane.hidden); assert.equal(+b.attrs['aria-valuenow'],width);
          fold.click(); b.fire('pointerdown'); b.fire('pointermove',{clientX:100+drag});
          assert(!pane.hidden); p.key('Escape'); assert(pane.hidden); assert.equal(p.prefs()[side],width);
          assert(p.prefs()[side+'Folded']); b.fire('pointerdown'); b.fire('pointerup',{clientX:100+drag});
          assert(!pane.hidden); assert.equal(p.prefs()[side],side==='left'?278:295);
          assert(!p.prefs()[side+'Folded']); fold.click(); b.focus(); p.key('Space');
          assert(!pane.hidden); assert.equal(p.video.pauses,0);
          fold.click(); b.focus(); p.key('Enter'); assert(!pane.hidden);
        }
        ''')

    def test_collapsed_rail_actions_and_native_keyboard_activation(self):
        self.run_js(r'''
        const {rail,fold,action,left,doc,video,key,controls,clicked,win,mutate}=boot();
        const L=fold('left'); assert(!rail()); L.focus(); key('Enter');
        assert.equal(rail().tagName,'NAV'); assert(rail().attrs['aria-label']);
        assert.deepEqual(rail().children.map(b=>b.dataset.haAction || b.dataset.haFold),
          ['import','prep','advanced','gallery','open','save','settings']);
        for(const b of rail().children){
          assert.equal(b.type,'button'); assert.equal(b.tagName,'BUTTON');
          assert(b.title && b.attrs['aria-label']===b.title); assert.match(b.innerHTML,/<svg aria-hidden="true"/);
        }
        assert.equal(doc.activeElement,L); assert.deepEqual(clicked,[]);
        assert.equal(action('prep').title, '开始预处理');
        assert.equal(action('advanced').title, '开始高级处理');
        assert(action('save').disabled); action('save').click();
        controls['#save_project'].disabled=false; mutate(); assert(!action('save').disabled);
        action('import').click(); action('prep').focus(); key('Space'); action('advanced').focus(); key('Enter');
        action('open').click(); action('save').click(); action('settings').focus(); key('Space');
        assert.deepEqual(clicked,['#video_src input[type=file]','#prep_start','#advanced_start',
          '#open_project','#save_project','#assess_cfg_btn']);
        assert(left.hidden); assert.equal(video.pauses,0);
        action('gallery').focus(); key('Space');
        assert(!rail() && !left.hidden); assert.equal(doc.activeElement,controls['#clip_gallery .gallery-grid']);
        assert.equal(doc.activeElement.scrolled,'nearest'); assert.equal(win.NLE.sel,2);
        assert.equal(video.currentTime,7); assert.equal(video.pauses,0); assert.equal(clicked.length,6);
        L.focus(); key('Enter'); key('Space'); assert(!rail()); assert.equal(doc.activeElement,L);
        ''')

    def test_settings_keyboard_focus_returns_after_switching_categories(self):
        self.run_js(r'''
        const {fold,action,doc,controls,clicked,key,video,win}=boot();
        fold('left').click(); const b=action('settings'); b.focus();
        const panels=[{},{}], query=doc.querySelector; doc.body={};
        doc.querySelector=s=>s==='.pop-wrap:not(.pop-hidden)' ? doc.popup : query(s);
        doc.querySelectorAll=s=>s==='.pop-wrap' ? panels : [];
        controls['#assess_cfg_btn'].addEventListener('click',()=>doc.activeElement=doc.popup=panels[0]);
        let changed,disconnected=false;
        win.MutationObserver=class {
          constructor(fn){changed=fn;}
          observe(panel,opts){assert(panels.includes(panel) && opts.attributeFilter.includes('class'));}
          disconnect(){disconnected=true;}
        };
        key('Space'); assert.equal(doc.activeElement,panels[0]);
        doc.activeElement=doc.popup=panels[1]; changed(); assert(!disconnected);
        doc.popup=null; doc.activeElement=doc.body; changed(); assert(disconnected);
        assert.equal(doc.activeElement,b); assert.equal(video.pauses,0); assert.deepEqual(clicked,['#assess_cfg_btn']);
        ''')

    def test_rail_rechecks_replaced_disabled_and_blocked_targets(self):
        self.run_js(r'''
        const {rail,fold,action,doc,row,bar,controls,control,clicked,mutate}=boot();
        fold('left').click(); const prep=action('prep');
        controls['#prep_start'].getAttribute=k=>k==='aria-busy'?'true':null;
        mutate(); assert.equal(prep.attrs['aria-busy'],'true'); assert(prep.disabled);
        controls['#prep_start'].getAttribute=()=>null;
        controls['#prep_start'].disabled=true; prep.click(); assert(prep.disabled);
        control('#prep_start'); mutate(); assert(!prep.disabled);
        delete controls['#video_src input[type=file]']; control('#video_src button[title=Clear]'); mutate();
        assert(action('import').disabled); action('import').click();
        delete controls['#advanced_start']; mutate(); assert(action('advanced').disabled);
        controls['#open_project'].disabled=true; mutate(); assert(action('open').disabled);
        row.inert=true; prep.click(); row.inert=false;
        doc.popup={}; prep.click(); action('gallery').click(); doc.popup=null; assert(rail());
        bar('right').fire('pointerdown'); prep.click(); bar('right').fire('pointercancel');
        assert.deepEqual(clicked,[]);
        prep.click(); fold('left').click(); prep.click(); assert.deepEqual(clicked,['#prep_start']);
        ''')

    def test_double_fold_reload_breakpoints_dialog_and_manual_sizes(self):
        self.run_js(r'''
        const a=boot();
        for(const [name,k] of [['left','ArrowRight'],['right','ArrowLeft'],['timeline','ArrowUp']]){
          a.bar(name).focus(); a.key(k);
        }
        const sizes={...a.sizes};
        a.fold('left').fire('click'); a.fold('right').fire('click');
        const b=boot(a.saved,true);
        const both=()=>{
          assert(b.left.hidden && b.right.hidden); assert.deepEqual(b.sizes,sizes);
          assert(![...b.timeline.children,...b.rail().children].some(x=>x.dataset.haFold));
          for(const name of ['left','right']) assert.equal(b.fold(name).parentNode,b.bar(name));
          assert.equal(b.row.children.filter(el=>el.dataset.haRail).length,1);
          assert.equal(b.bars().length,3); assert(b.bar('timeline'));
        };
        both(); const stored=b.prefs(); b.resize(960);
        assert(b.left.hidden && b.right.hidden && b.rail()); assert.deepEqual(b.prefs(),stored);
        assert.equal(b.center.getBoundingClientRect().width,b.row.getBoundingClientRect().width-48-8);
        b.resize(700); assert(!b.left.hidden && !b.right.hidden);
        assert(!b.fold('left') && !b.rail());
        b.resize(1400); both();
        b.doc.fullscreenElement=b.center; b.resize(1400); assert(!b.fold('right') && !b.rail());
        b.doc.fullscreenElement=null; b.resize(1400); both();
        b.doc.popup={}; b.fold('left').fire('click'); both(); b.doc.popup=null;
        for(let i=0;i<3;i++){b.fold('right').fire('click'); b.fold('right').fire('click'); both();}
        for(const name of ['right','left']){b.fold(name).focus(); b.key('Space');}
        assert.equal(b.bars().length,3); assert.deepEqual(b.sizes,sizes);
        const l=b.bar('left'); l.fire('pointerdown'); l.fire('pointerup',{clientX:132});
        assert.equal(b.prefs().left,276); assert.equal(b.prefs().right,290);
        const c=boot(b.saved); assert(!c.left.hidden && !c.right.hidden); assert.equal(c.sizes['--ha-left-size'],'276px');
        ''')

    def test_reload_narrow_limits_and_storage_failures(self):
        self.run_js(r'''
        const {saved, bar, prefs} = boot();
        for (const name of ['left','right','timeline']) {
          const b = bar(name), pos = name==='left' ? 3000 : -3000;
          b.fire('pointerdown'); b.fire('pointerup', {clientX:pos,clientY:pos});
          assert.equal(prefs()[name], +b.attrs['aria-valuemax']);
        }
        const initial = prefs(), p = boot(saved);
        for (const [k,v] of Object.entries(initial)) assert.equal(p.sizes['--ha-'+k+'-size'], v+'px');
        p.resize(960); assert(p.center.getBoundingClientRect().width >= 440);
        p.resize(640); assert.deepEqual(p.sizes, {});
        p.resize(1400); assert.deepEqual(p.prefs(), initial);
        for (const [k,v] of Object.entries(initial)) assert.equal(p.sizes['--ha-'+k+'-size'], v+'px');
        for (const name of ['left','right','timeline']) {
          const b = p.bar(name), pos = name==='left' ? -3000 : 3000;
          b.fire('pointerdown'); b.fire('pointerup', {clientX:pos,clientY:pos});
        }
        assert.deepEqual(p.prefs(), {left:205, right:242, timeline:240});
        for (const text of ['{', 'null', '[]', '{"left":"240","right":1e300,"timeline":-1}']) {
          saved.set([...saved.keys()][0], text); assert.deepEqual(boot(saved).sizes, {});
        }
        const blocked = boot(null); blocked.bar('left').focus(); blocked.key('ArrowRight');
        assert.equal(blocked.sizes['--ha-left-size'], '244px');
        blocked.key('Enter'); assert.deepEqual(blocked.sizes, {});
        blocked.fold('left').fire('click'); assert(blocked.left.hidden);
        saved.set([...saved.keys()][0], '{"leftFolded":"true","rightFolded":1}');
        const bad=boot(saved); assert(!bad.left.hidden && !bad.right.hidden);
        ''')


_DOM = r'''
const vm = require('node:vm'), assert = require('node:assert/strict');
const source = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
function boot(saved=new Map(), lateInfo=false) {
  const sizes = {}, frames = [], natural = {}, observed = new Set();
  let mounted=false, stacked=false, wait, observe, onControls;
  class Node {
    listeners = {}; children = []; dataset = {}; style = {}; attrs = {};
    addEventListener(k,fn,cap){ (this.listeners[k] ??= []).push({fn,cap}); }
    fire(k,props={},capture=false){
      const e = {target:this,button:0,pointerId:1,clientX:100,clientY:100,preventDefault(){this.defaultPrevented=true;},
        stopPropagation(){this.stopped=true;}, ...props};
      for(const {fn,cap} of this.listeners[k]||[]) if(!capture || cap===true || cap?.capture) fn(e);
      return e;
    }
    setAttribute(k,v){this.attrs[k]=String(v);}
    appendChild(el){el.remove();el.parentNode=this;this.children.push(el);}
    insertBefore(el, before){el.remove();el.parentNode=this;this.children.splice(this.children.indexOf(before),0,el);}
    remove(){
      if(!this.parentNode)return;
      if(doc.activeElement===this || this.children.includes(doc.activeElement))doc.activeElement=null;
      this.parentNode.children.splice(this.parentNode.children.indexOf(this),1);this.parentNode=null;
    }
    click(){if(!this.disabled)this.fire('click');}
    scrollIntoView(opts){this.scrolled=opts.block;}
    focus(){doc.activeElement=this;}
    setPointerCapture(id){this.pointer=id;} hasPointerCapture(id){return id===this.pointer;}
    releasePointerCapture(){delete this.pointer;}
    closest(){return null;} querySelector(){return null;} querySelectorAll(){return [];}
  }
  const [win,doc,row,left,center,right,monitor,timeline,track] = Array.from({length:9},()=>new Node());
  const video = {currentTime:7,paused:false,pauses:0,pause(){this.pauses++;}};
  const vp = {scrollLeft:108}; track.querySelector=s=>s==='.tl-vp' ? vp : null;
  track.dataset={taskId:'one',trackId:'edit',preview:'1',duration:'20'};
  const bars=()=>[...row.children,...center.children].filter(el=>el.dataset.haSplit);
  const bar=name=>bars().find(el=>el.dataset.haSplit===name);
  const rail=()=>row.children.find(el=>el.dataset.haRail==='left');
  const fold=name=>bar(name)?.children.find(el=>el.dataset.haFold===name);
  const action=name=>rail()?.children.find(el=>el.dataset.haAction===name);
  const controls={}, clicked=[];
  function control(selector,disabled=false){
    const el=controls[selector]=new Node();el.disabled=disabled;
    el.addEventListener('click',()=>clicked.push(selector));return el;
  }
  left.querySelector=s=>controls[s]||null;
  for(const s of ['#video_src input[type=file]','#prep_start','#advanced_start','#clip_gallery .gallery-grid',
      '#open_project','#assess_cfg_btn','#prep_cfg_btn','#route_cfg_btn','#render_btn'])control(s);
  control('#save_project',true);
  const prefs=()=>JSON.parse([...saved.values()][0] || '{}');
  for (const [parent,kids] of [[row,[left,center,right]],[center,[monitor,timeline]]]) {
    parent.children=kids; kids.forEach(el=>el.parentNode=parent);
  }
  row.style={setProperty(k,v){sizes[k]=v;},removeProperty(k){delete sizes[k];}};
  row.querySelector=s=>({'.nle-side:first-child':left,'.nle-side:last-child':right,'.nle-center':center,
                        '[data-ha-split]':bars()[0]})[s];
  center.querySelector=s=>({'#monitor_tl_box':monitor,'#tl_container':timeline})[s];
  right.querySelector=s=>!lateInfo && s===':scope > #clip_info' ? info : null;
  const info = new Node();
  doc.createElement=tag=>Object.assign(new Node(),{tagName:tag.toUpperCase()}); doc.documentElement=new Node();
  doc.querySelector=s=>mounted ? ({'#main_row':row,'.tl-wrap':track,'#nle_monitor':{querySelector:()=>video},
    '.pop-wrap:not(.pop-hidden), dialog[open]':doc.popup})[s] || null : null;
  const box=(x,y,width,height)=>({left:x,top:y,width,height,right:x+width,bottom:y+height});
  const width=name=>parseFloat(sizes['--ha-'+name+'-size']) || natural[name] ||
      (name==='left' || lateInfo ? Math.max(205,Math.round(win.innerWidth*.17)) : Math.max(242,Math.round(win.innerWidth*.203)));
  row.getBoundingClientRect=()=>box(0,0,win.innerWidth-20,740);
  left.getBoundingClientRect=()=>left.hidden ? box(0,0,0,0) : box(0,0,width('left'),740);
  right.getBoundingClientRect=()=>right.hidden ? box(0,0,0,0) : box(win.innerWidth-20-width('right'),stacked?760:0,width('right'),740);
  center.getBoundingClientRect=()=>{
    const x=left.hidden ? (rail()?48+8:0) : width('left')+8, end=right.hidden ? 0 : width('right')+8;
    return box(x,0,win.innerWidth-20-x-end,740);
  };
  const strip=()=>parseFloat(sizes['--ha-timeline-size'])||natural.timeline||260;
  monitor.getBoundingClientRect=()=>box(0,0,800,732-strip());
  timeline.getBoundingClientRect=()=>box(0,740-strip(),800,strip());
  win.innerWidth=1400; win.requestAnimationFrame=fn=>frames.push(fn);
  win.MutationObserver=class {
    constructor(fn){this.fn=fn;}
    observe(el,opts){
      if(el===doc)wait=this.fn;
      if(el===left){
        assert(opts.childList && opts.subtree && opts.attributes && opts.attributeFilter.includes('disabled'));
        onControls=this.fn;
      }
    }
    disconnect(){if(wait===this.fn)wait=null;if(onControls===this.fn)onControls=null;}
  };
  win.ResizeObserver=class {constructor(fn){observe=fn;} observe(el){observed.add(el);}};
  win.localStorage={getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v),removeItem:k=>saved.delete(k)};
  vm.runInNewContext(source,{window:win,document:doc,setInterval(){},clearInterval(){},setTimeout(){},clearTimeout(){}});
  Object.assign(win.NLE,{mounted:track,curTrack:'one|edit',sel:2,selSet:new Set([2]),zoom:2,dispT:7,undo:[1],redo:[2]});
  function flush(){ assert.equal(frames.length,1); frames.shift()(); assert.equal(frames.length,0); }
  assert.equal(bars().length,0); mounted=true; wait();
  if(lateInfo){
    if(frames.length)flush();
    assert.equal(bars().length,0,'right rail still uses the left rail CSS until #clip_info mounts');
    lateInfo=false; wait();
  }
  assert.equal(wait,null); flush();
  function resize(w,wrap=false){win.innerWidth=w;stacked=wrap;win.fire('resize');observe([{target:row}]);flush();}
  function reflow(next){
    Object.assign(natural,next);
    const entries=[left,right,timeline].filter(el=>observed.has(el)).map(target=>({target}));
    if(entries.length) observe(entries);
    assert.equal(frames.length,0,'panel observations must not reset or reschedule the workspace');
  }
  function key(k,extra={}){
    const ev=win.fire('keydown',{key:k,code:k,target:doc.activeElement,...extra},true);
    const result=ev.stopped ? ev : doc.fire('keydown',ev,true);
    // Approximate the native click only if the editor did not prevent activation.
    if(!result.defaultPrevented && ev.target?.tagName==='BUTTON' && ['Enter','Space'].includes(k))ev.target.click();
  }
  return {win,doc,row,left,center,right,timeline,bars,bar,fold,sizes,key,video,vp,resize,reflow,saved,prefs,
          rail,action,controls,clicked,control,mutate:()=>onControls()};
}
'''