"""Shared workspace sizing in the composed editor. No Gradio server or display."""

import json
import re
import shutil
import subprocess
import unittest

from highlight_agent.frontend.desktop_layout import DESKTOP_CSS
from highlight_agent.frontend.nle_assets import NLE_CSS, NLE_JS
from highlight_agent.frontend.workspace_split import SPLIT_CSS, SPLIT_JS

if __package__:
    from .test_ui_scale import _DOM
else:
    from test_ui_scale import _DOM


class DesktopStyles(unittest.TestCase):
    def test_workspace_and_splitter_use_css_pixels(self):
        self.assertTrue(NLE_CSS.endswith(DESKTOP_CSS + '\n' + SPLIT_CSS))
        self.assertTrue(NLE_JS.endswith(SPLIT_JS + '\n})();\n'))
        self.assertNotRegex(DESKTOP_CSS, r'\b(?:zoom|transform)\s*:|data-nle-|settings-panel')
        self.assertRegex(DESKTOP_CSS, r'#main_row\s*\{\s*--nle-ui: 1;')
        for key in ('left', 'right', 'timeline'):
            self.assertIn(f'var(--ha-{key}-size, clamp(', DESKTOP_CSS)
        self.assertIn('height: var(--ha-strip)', DESKTOP_CSS)
        self.assertIn('font-size: calc(11px * var(--ha-mark-scale))', DESKTOP_CSS)
        self.assertIn('width: calc(2px * var(--ha-mark-scale))', DESKTOP_CSS)

    def test_sidebar_sections_do_not_compete_for_fixed_height(self):
        self.assertIn('minmax(70px,1fr) repeat(4,max-content)', DESKTOP_CSS)
        self.assertRegex(DESKTOP_CSS, r'#clip_info \.ci-desc #ci_desc\s*\{\s*height: auto;')
        self.assertNotIn('overflow: hidden', DESKTOP_CSS)

    def test_native_css_budgets(self):
        # Check the authored viewport terms, not rendered pixels: real layout,
        # scrollbar sizes and platform fonts are covered by browser QA.
        def length(prefix, unit, size):
            pattern = re.escape(prefix) + r'clamp\((\d+)px, ([\d.]+)' + unit + r', (\d+)px\)'
            match = re.search(pattern, DESKTOP_CSS)
            self.assertIsNotNone(match, prefix)
            lower, percent, upper = map(float, match.groups())
            return min(upper, max(lower, size * percent / 100))

        for width, height in ((960, 720), (1280, 648), (1366, 768), (1433, 787), (1600, 900), (2048, 1152)):
            with self.subTest(width=width, height=height):
                left = length('var(--ha-left-size, ', 'vw', width)
                right = length('var(--ha-right-size, ', 'vw', width)
                strip = length('var(--ha-timeline-size, ', 'dvh', height)
                edge = length('--ha-edge: ', 'dvh', height)
                gutter = length('--ha-gutter: ', 'vw', width)
                row_gap = length('--ha-row-gap: ', 'vw', width)
                inset = length('--ha-inset: ', 'vw', width)
                column = height - 2 * edge - 2 * (inset + 1)
                card = length('flex-basis: ', '%', column)
                center = width - 2 * (edge + gutter) - left - right
                preview = height - 2 * edge - strip - row_gap - 12
                self.assertGreaterEqual(center, 440)
                self.assertTrue(205 <= left <= 288 and 242 <= right <= 338)
                self.assertGreaterEqual(strip - 114, 32 + 72 + 16)  # ruler, track, scrollbar
                self.assertGreaterEqual(column - 10 - card, 132)  # log accordion
                self.assertGreater(preview, strip)
                if width in (1366, 1433):
                    self.assertTrue(250 <= strip <= 275)
                    self.assertTrue(455 <= preview <= 485)
                if width == 1433:
                    self.assertTrue(235 <= left <= 245 and 285 <= right <= 300)
                    self.assertTrue(850 <= center <= 875)


@unittest.skipUnless(shutil.which('node'), 'Node.js required for script tests')
class DesktopBrowser(unittest.TestCase):
    def test_same_ruler_scaling_across_desktops(self):
        script = r'''
        for (const navigator of [
          {platform:'MacIntel', userAgent:'Mozilla/5.0 Chrome/141.0.0.0 Safari/537.36'},
          {platform:'MacIntel', userAgent:'Mozilla/5.0 Version/18.0 Safari/605.1.15'},
          {platform:'MacIntel', userAgent:'Mozilla/5.0 Firefox/142.0'},
          {userAgentData:{platform:'macOS', mobile:false}, userAgent:'Chromium/141'},
          {platform:'Win32', userAgent:'Chrome/141.0'},
          {platform:'Linux x86_64', userAgent:'Firefox/142.0'},
        ]) {
          const editor = boot({navigator, devicePixelRatio:2});
          let ticks;
          const vp = {scrollLeft:0, clientWidth:728, scrollWidth:728, getBoundingClientRect:()=>({width:728})};
          const ruler = {getBoundingClientRect:()=>({width:728}), querySelector:()=>ticks,
                         replaceChildren(node){ticks=node;}};
          const timeline = {dataset:{duration:'21'}, querySelector:s=>s==='.tl-vp' ? vp : ruler};
          editor.doc.querySelector = s=>s==='.tl-wrap' ? timeline : null;
          for (const page of [100, 125, 150, 90, 100]) {
            editor.resize({innerWidth:1920 * 100 / page, innerHeight:937 * 100 / page, devicePixelRatio:page / 100});
            assert.equal(editor.page(), page);
            assert.equal(ticks.children.length, 1 + Math.floor(vp.clientWidth / (104 * (125 / page))));
            assert.equal(editor.win.NLE.zoom, 1);
          }
        }
        '''
        result = subprocess.run(['node', '-e', _DOM + script], input=json.dumps(NLE_JS),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()