"""Offline checks for the composed editor assets (no Gradio, display or model)."""

import json
import re
import shutil
import subprocess
import unittest

from highlight_agent.frontend.nle_assets import NLE_CSS, NLE_JS
from highlight_agent.frontend.ui_scale import _design_css, with_ui_scale


class EditorCSS(unittest.TestCase):
    def test_dimensions_and_literals(self):
        source = '''/* 19px */ .badge[title="12px"] { content:'-2px';
            background:url(data:image/svg+xml,12px) center/16px no-repeat;
            font:600 13px/1.3 Arial; inset:-.8px 0 20% -4px;
            width:min(640px,100vw - 32px); height:calc(100dvh - 24px); }'''
        converted = _design_css(source)
        for literal in ('/* 19px */', '[title="12px"]', "content:'-2px'",
                        'url(data:image/svg+xml,12px)', '20%', '100vw', '100dvh'):
            self.assertIn(literal, converted)
        for size in ('16', '13', '-.8', '-4', '640', '32', '24'):
            self.assertIn(f'calc({size}px * var(--nle-ui,1))', converted)

    def test_breakpoints_and_scale_use_the_same_reference(self):
        js, css = with_ui_scale('window.ready = true;', '''
            @media(max-width:1120px), (max-height:700px){.side {gap:5px;}}
            @container card (max-width: 300px) {.field {height:22px;}}
            @media (prefers-reduced-motion: reduce) {.a {animation:none;}}''')
        self.assertEqual(1, js.count('window.ready = true;'))
        self.assertEqual(1, css.count('prefers-reduced-motion'))
        self.assertNotRegex(css, r'@(?:media|container)[^{]*var\(')
        for page in (80, 90, 100, 110, 125, 150):
            with self.subTest(page=page):
                selector = ':root:not([data-nle-page])' if page == 125 else f':root[data-nle-page="{page}"]'
                if page != 125:
                    value = re.search(re.escape(selector) + r'\{--nle-ui:([.\d]+);', css)
                    self.assertAlmostEqual(float(value[1]) * page, 125)
                for prefix, px in (('@media(max-width:', 1120), ('@container card (max-width: ', 300)):
                    query = re.search(re.escape(prefix) + r'([.\d]+)px[^{]*\{\s*' +
                                      re.escape(f':where({selector} *)'), css)
                    self.assertAlmostEqual(float(query[1]) * page / 100, px * 1.25, places=5)

    def test_gradio_can_prefix_each_flat_selector(self):
        source = '''@media (max-height: 630px) {
          /* #nle-tab, literal */ #nle-tab, #main_row :is(#prep_row, #route_row) { gap: 4px; }
          .side-box:has(> :is(.a, .b))::after, button[title="a,b"] { content: '#nle-tab, x'; }
        }
        @container gallery (max-height: 100px) { #clip_gallery .gallery-head { padding: 5px; } }'''
        css = _design_css(source)
        self.assertIn(':where(#nle-tab){@container gallery', css)
        for page in (80, 90, 100, 110, 125, 150):
            root = ':root:not([data-nle-page])' if page == 125 else f':root[data-nle-page="{page}"]'
            guard = f':where({root} *)'
            self.assertEqual(css.count(guard), 5)
            self.assertIn(f'/* #nle-tab, literal */ {guard}#nle-tab, {guard}#main_row :is(#prep_row, #route_row)', css)
            self.assertIn(f'{guard}.side-box:has(> :is(.a, .b))::after, button{guard}[title="a,b"]', css)
            self.assertIn(f'{guard}#clip_gallery .gallery-head', css)
        self.assertEqual(css.count("content: '#nle-tab, x'"), 6)

    def test_complete_editor_styles(self):
        self.assertNotRegex(NLE_CSS, r'\bzoom\s*:|@(?:media|container)[^{]*var\(')
        self.assertEqual(NLE_CSS.count('{'), NLE_CSS.count('}'))
        for selector, size in (('.tl-toolbar', 36), ('.nle-tc-in', 24), ('.settings-nav button', 44),
                               ('.project-actions button', 36), ('#editor_dialog button', 36),
                               ('#clip_info .ci-desc #ci_desc', 130), ('.gallery-count', 12),
                               ('#trace_log textarea', 12), ('.ci-title + div[style*="font-size"]', 12)):
            with self.subTest(selector=selector):
                self.assertRegex(NLE_CSS, re.escape(selector) + rf'[^{{]*\{{[^}}]*calc\({size}px \* var\(--nle-ui,1\)\)')
        self.assertIn('height: calc(100dvh - calc(10px * var(--nle-ui,1))); min-height: 0 !important', NLE_CSS)
        self.assertIn('@media (max-height: 655px)', NLE_CSS)
        self.assertIn('@media (max-height: 524px)', NLE_CSS)
        self.assertIn('repeat(3,max-content) minmax(calc(30px * var(--nle-ui,1)),1fr)', NLE_CSS)
        self.assertIn('@media (max-width: 1155px) {\n  :where(:root[data-nle-page="100"] *)#nle-tab', NLE_CSS)
        self.assertIn('@container gallery (max-height: 80px) {\n  :where(:root:not([data-nle-page]) *)#main_row', NLE_CSS)


@unittest.skipUnless(shutil.which('node'), 'Node.js required for script tests')
class EditorJS(unittest.TestCase):
    def run_node(self, test):
        result = subprocess.run(['node', '-e', _DOM + test], input=json.dumps(NLE_JS),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cold_load_and_changes_with_independent_dpi(self):
        self.run_node(r'''
        for (const [width, height, chrome, dpi] of [[1920,1080,143,1], [1600,1000,142,1.25],
                                                    [1366,768,143,1], [2048,1250,143,1.5]]) {
          const dims = p => ({outerWidth:width, innerWidth: Math.round(width * 100 / p),
            outerHeight:height, innerHeight:Math.round((height - chrome) * 100 / p),
            devicePixelRatio:dpi * p / 100});
          const editor = boot(dims(100));
          for (const p of [100,110,125,150,100,90,80,100]) {
            const fresh = boot(dims(p));
            editor.resize(dims(p));
            for (const instance of [editor, fresh]) {
              assert.equal(instance.page(), p, `${width} @ ${dpi}, page ${p}`);
              assert.equal(instance.win.NLE.zoom, 1);
            }
          }
        }
        const editor = boot({outerWidth:1936, devicePixelRatio:2});
        assert.equal(editor.page(), 100); // Window frame, not a 200% page.
        editor.resize({devicePixelRatio:1}); // Moving to another monitor.
        assert.equal(editor.page(), 100);
        editor.resize({innerWidth:1200}); // Docked inspector, same DPR.
        assert.equal(editor.page(), 100);
        editor.resize({innerWidth:960, innerHeight:469, devicePixelRatio:2});
        assert.equal(editor.page(), 125); // No compensation for 200% accessibility zoom.
        ''')

    def test_embeds_pinch_and_missing_browser_apis(self):
        self.run_node(r'''
        for (const overrides of [{top:{}}, {outerWidth:0}, {outerHeight:937}, {innerWidth:1490},
              {navigator:{userAgent:'Android Chrome/141 Mobile'}}, {navigator:{userAgent:'Electron/37 Chrome/139'}},
              {visualViewport:{scale:2}}, {visualViewport:null}, {CSS:null}, {navigator:null}]) {
          assert.equal(boot(overrides).page(), 125);
        }
        assert.equal(boot({}, {}).win.NLE.zoom, 1);
        const editor = boot();
        editor.win.visualViewport.scale = 1.6;
        editor.resize({innerWidth:1280, innerHeight:625, devicePixelRatio:1.5});
        assert.equal(editor.page(), 100);
        editor.win.visualViewport.scale = 1;
        editor.resize({});
        assert.equal(editor.page(), 150);
        for (const ctrlKey of [true, false]) editor.dispatch('wheel', {ctrlKey, metaKey:!ctrlKey,
          target:{closest(){throw Error('Browser zoom must not enter timeline wheel handling');}},
          preventDefault(){throw Error('Pinch blocked');}});
        ''')

    def test_ruler_preserves_position_and_edit_state(self):
        self.run_node(r'''
        const editor = boot({innerWidth:1536, innerHeight:750, devicePixelRatio:1.25});
        const state = editor.win.NLE;
        Object.assign(state, {zoom:2, sel:1, selSet:new Set([1,2]), undo:[{id:1}], redo:[{id:2}], dispT:3});
        const before = JSON.stringify([state.zoom, state.sel, [...state.selSet], state.undo, state.redo, state.dispT]);
        let width = 680, ticks;
        const vp = {scrollLeft:200, get clientWidth(){return width;}, get scrollWidth(){return 2*width;},
          getBoundingClientRect:()=>({width})};
        const ruler = {getBoundingClientRect:()=>({width:2*width}), querySelector:()=>ticks,
          replaceChildren(node){ticks=node;}};
        const timeline = {dataset:{duration:'20'}, querySelector:s=>s==='.tl-vp' ? vp : ruler};
        editor.doc.querySelector=s=>s==='.tl-wrap' ? timeline : null;
        editor.resize({});
        const labels = () => ticks.children.map(t=>t.firstElementChild.textContent);
        const expected = labels();
        assert.equal(expected.length, 7);
        width *= 1.25;
        editor.resize({innerWidth:1920, innerHeight:937, devicePixelRatio:1});
        assert.equal(vp.scrollLeft, 250);
        assert.deepEqual(labels(), expected);
        editor.resize({});
        assert.equal(vp.scrollLeft, 250);
        assert.equal(before, JSON.stringify([state.zoom, state.sel, [...state.selSet], state.undo, state.redo, state.dispT]));
        ''')


_DOM = r'''
const vm = require('node:vm'), assert = require('node:assert/strict');
const code = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
function boot(overrides={}, root={dataset:{}}) {
  const events = {}, handlers = {};
  const win = {outerWidth:1920, innerWidth:1920, outerHeight:1080, innerHeight:937,
    devicePixelRatio:1, visualViewport:{scale:1}, CSS:{supports:()=>true},
    navigator:{userAgent:'Mozilla/5.0 Chrome/141.0.0.0 Safari/537.36'},
    addEventListener(type, fn){(events[type] ??= []).push(fn);}};
  win.top = win;
  Object.assign(win, overrides);
  const doc = {documentElement:root, querySelector:()=>null, querySelectorAll:()=>[],
    addEventListener(type, fn){(handlers[type] ??= []).push(fn);},
    createElement:()=>({style:{}, children:[], appendChild(el){this.children.push(el);this.firstElementChild ??= el;}})};
  vm.runInNewContext(code, {window:win, document:doc, setInterval(){}, clearInterval(){}, setTimeout(){}, clearTimeout(){}});
  return {win, doc, page:()=>Number(root.dataset?.nlePage || 125),
    resize(dimensions){Object.assign(win, dimensions); events.resize.forEach(fn=>fn());},
    dispatch(event, data){handlers[event].forEach(fn=>fn(data));}};
}
'''

if __name__ == '__main__':
    unittest.main()
