"""Compose the responsive workspace with the editor's scalable component styles.

The workspace and its splitters use viewport CSS pixels. Dialogs, ruler labels,
hover previews and playhead sizing still share the original JS sizing reference.
"""

import json
import re


_REFERENCE = 125
_STEPS = (80, 90, 100, 110, 125, 150)

# Run before the editor/Gradio resize handlers, including on a direct page load at
# non-default zoom. A sidebar or docked inspector is not a change of page zoom.
# Never infer the initial zoom from the display's devicePixelRatio.
_SETUP = r"""
let nleUiScale = 1;
(function () {
  const w = window, root = document.documentElement;
  if (!root || !root.dataset || w.top !== w || !w.visualViewport || !w.addEventListener) return;
  // Window chrome cannot indicate page zoom in mobile browsers or webviews.
  const ua = w.navigator?.userAgent || '';
  if (!ua || /Mobile|Android|Electron|\bwv\b/i.test(ua)
      || w.navigator.userAgentData?.mobile || !w.CSS?.supports?.('selector(&)')) return;

  const steps = __STEPS__, reference = __REFERENCE__;
  let last;
  function update() {
    if (w.visualViewport.scale !== 1) return; // Keep touch/trackpad magnification intact.
    const {outerWidth, innerWidth, outerHeight, innerHeight, devicePixelRatio: dpr} = w;
    if (![outerWidth, innerWidth, outerHeight, innerHeight].every(v => Number.isFinite(v) && v > 0)) return;
    const full = document.fullscreenElement || w.matchMedia?.('(display-mode: fullscreen)').matches;
    const page = steps.find(p => {
      const frame = outerWidth - innerWidth * p / 100;
      const bars = outerHeight - innerHeight * p / 100;
      return frame >= -2 && frame <= Math.min(32, outerWidth * .05)
          && bars >= (full ? -2 : 28) && bars <= 260;
    });
    const bars = page && outerHeight - innerHeight * page / 100;
    if (last && dpr > 0 && dpr === last.dpr && (!page ||
        (page !== last.page && Math.abs(bars - last.bars) > 24))) return;
    last = page ? {page, dpr, bars} : null;
    // Unsupported steps (notably accessibility zoom above 150%) use native sizing.
    const scale = page ? reference / page : 1;
    if (nleUiScale === scale) return;
    nleUiScale = scale;
    if (scale === 1) delete root.dataset.nlePage;
    else root.dataset.nlePage = String(page);
  }
  update();
  w.addEventListener('resize', update, {capture: true, passive: true});
  w.addEventListener('pageshow', update);
  w.visualViewport.addEventListener?.('resize', update, {passive: true});
})();
"""

# Gradio defines these single-length tokens on the host. Capture their actual
# values *above* the editor before shadowing them locally, not on html/body.
_THEME_LENGTHS = (
    'text-xs', 'text-sm', 'text-md', 'text-lg', 'body-text-size', 'input-text-size',
    'block-label-text-size', 'block-info-text-size', 'block-title-text-size',
    'button-small-text-size', 'button-large-text-size', 'dropdown-arrow-size',
    'spacing-xs', 'spacing-sm', 'spacing-md', 'spacing-lg', 'layout-gap',
)


def _theme_css() -> str:
    inherited = ''.join(f'--nle-base-{name}:var(--{name});' for name in _THEME_LENGTHS)
    scaled = ''.join(f'--{name}:calc(var(--nle-base-{name}) * var(--nle-ui));'
                     for name in _THEME_LENGTHS)
    return (f':where(:root[data-nle-page]) .gradio-container {{{inherited}}}\n'
            f':where(:root[data-nle-page]) #nle-tab {{{scaled}font-size:calc(100% * var(--nle-ui));}}\n')


_EXTRA_CSS = """
/* HTML from the Python clip card has an inline 12px empty-state label. */
#main_row #clip_info .ci-title + div[style*="font-size"] { font-size: 12px !important; }
#main_row :is(#vid_acc, #log_acc) > .label-wrap span { font-size: 14px !important; }

/* A 768-high desktop can have just 500 design px below the browser toolbar.
   Do not push the last row out of view with the old 500px + padding minimum. */
@media (max-height: 524px) {
  #nle-tab { padding-block: 5px; }
  #nle-tab #main_row { height: calc(100dvh - 10px); min-height: 0 !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: 3px !important; overflow-y: auto; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :is(.side-box,#vid_acc) { padding-block: 3px !important; }
  #main_row #vid_acc #video_src:has(tr.file) { --upload-height: 46px; }
  #main_row .nle-center { gap: 5px !important; }
}
/* Do not let auto tracks shrink the titles or action buttons inside Gradio's
   clipped groups. The side column can scroll on still shorter viewports. */
@media (max-height: 630px) {
  #main_row .nle-side:has(> #clip_gallery):has(> #project_row) {
    grid-template-rows: repeat(3,max-content) minmax(30px,1fr) repeat(4,max-content);
  }
  #main_row #vid_acc #video_src:not(:has(tr.file)) { --upload-height: clamp(52px, 100dvh - 491px, 80px); }
}
/* Keep even the first thumbnail reachable as a whole. Rows beyond it still
   scroll within the gallery, independently of the controls below. */
@container gallery (max-height: 80px) {
  #main_row #clip_gallery .gallery-panel { padding-block: 2px; }
  #clip_gallery button.gallery-item { max-height: calc(100cqh - 6px); }
  #clip_gallery .gallery-item canvas { object-fit: contain; }
}
/* Give the three columns room to shrink together; only the toolbar may need
   local horizontal scrolling when extra actions appear. */
@media (max-width: 924px) {
  #nle-tab { padding-inline: 8px; min-width: 0 !important; }
  #nle-tab #main_row { gap: 6px !important; }
  #main_row .nle-side { flex-basis: clamp(200px, 24vw, 216px) !important; min-width: 0 !important; }
  #main_row .nle-side:last-child { flex-basis: 26vw !important; }
  #main_row :is(.nle-center, #monitor_wrap, #tl_container > *, .tl-panel > .block) { min-width: 0 !important; }
  #nle-tab #main_row .nle-side > :is(.side-box, #vid_acc, #clip_info, #log_acc) { padding-inline: 6px !important; }
  #nle-tab #main_row :is(#prep_cfg_btn, #route_cfg_btn) {
    flex-basis: 32px !important; width: 32px !important; min-width: 32px !important;
  }
  #nle-tab #main_row :is(#prep_row, #route_row) .wrap:has([role="combobox"]) { padding-inline: 5px !important; }
  #main_row #output_row :is(#export_btn, #download_track) {
    flex-wrap: nowrap !important; padding-inline: 2px !important; gap: 4px; font-size: 12px !important;
  }
  #nle-tab .tl-toolbar { overflow-x: auto; scrollbar-width: thin; }
  #nle-tab .tl-toolbar .tl-btn:not(.tl-speed) { flex-shrink: 1; min-width: 18px; }
  #tl_container .tl-tracksel-box { flex-basis: 88px !important; width: 88px !important; min-width: 0 !important; }
  #tl_container .tl-tracksel .wrap { padding-inline: 3px !important; }
  #tl_container .tl-tracksel-box button { padding-inline: 3px !important; gap: 2px; }
  #tl_container .tl-panel { flex-wrap: nowrap !important; }
}
@media (max-width: 710px) {
  #nle-tab #main_row { flex-wrap: wrap !important; height: auto; }
  #main_row .nle-center { order: -1; flex: 1 0 100% !important; height: max(470px, 80dvh) !important; }
  #main_row .nle-side, #main_row .nle-side:last-child { flex: 1 1 210px !important; height: max(580px, 80dvh) !important; }
}
"""

# The input is the editor's own CSS: declarations and flat @media/@container
# groups. Keep comments, strings, data URLs and other units entirely opaque.
_LITERAL = r'''/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|url\((?:\\.|[^)\\])*\)'''
_TOKEN = re.compile(
    _LITERAL
    + r'|(?P<query>@(?:media|container)\b[^{]*\dpx[^{]*)\{(?P<body>(?:[^{}]|\{[^{}]*\})*)\}'
    r'|(?<![\w.-])(?P<length>-?(?:\d*\.)?\d+)px\b', re.S | re.I,
)


def _page_selector(step: int) -> str:
    return ':root:not([data-nle-page])' if step == _REFERENCE else f':root[data-nle-page="{step}"]'


_SELECTOR_TOKEN = re.compile(_LITERAL + r'|\{[^{}]*\}|[.#]?[\w-]+|\S', re.S)


def _guarded_rules(body: str, step: int) -> str:
    # Gradio prefixes flat rules with `.gradio-container… .contain `, including
    # parts of :is() lists. Keep them flat so their specificity still matches
    # the base rules. Test root ancestry *on* the first compound, not above it:
    # #nle-tab can itself be the immediate child of .contain.
    guard = f':where({_page_selector(step)} *)'
    first, depth = True, 0

    def guard_selector(token: re.Match) -> str:
        nonlocal first, depth
        text = token[0]
        if text.startswith('/*'):
            return text
        if text in ('(', '['):
            depth += 1
        elif text in (')', ']'):
            depth -= 1
        if text.startswith('{') or (text == ',' and not depth):
            first = True
        elif first:
            first = False
            return guard + text if text[0] in '.#[:' else text + guard
        return text

    return _SELECTOR_TOKEN.sub(guard_selector, body)


def _design_css(css: str) -> str:
    def convert(token: re.Match) -> str:
        if token['length'] is not None:
            return f'calc({token[0]} * var(--nle-ui,1))'
        if not token['query']:
            return token[0]
        # var() isn't allowed in media queries. Emit only the responsive groups
        # per step, in place, with zero-specificity guards.
        body = _design_css(token['body'])
        groups = []
        for step in _STEPS:
            query = re.sub(r'(\d+(?:\.\d+)?)px\b',
                           lambda m: f'{float(m[1]) * _REFERENCE / step:.10g}px', token['query'])
            groups.append(f'{query}{{{_guarded_rules(body, step)}}}')
        rules = '\n'.join(groups)
        # Gradio keeps nested rules on a style selector but drops standalone
        # container groups. All editor query containers live below #nle-tab.
        if token['query'].lower().startswith('@container'):
            return f':where(#nle-tab){{{rules}}}'
        return rules

    return _TOKEN.sub(convert, css)


def with_ui_scale(js: str, css: str) -> tuple[str, str]:
    """Compose once after all release-specific gallery, dialog and project assets."""
    from .desktop_layout import DESKTOP_CSS
    from .workspace_split import SPLIT_JS, SPLIT_CSS

    setup = _SETUP.replace('__STEPS__', json.dumps(_STEPS)).replace('__REFERENCE__', str(_REFERENCE))
    units = ''.join(f'{_page_selector(step)}{{--nle-ui:{_REFERENCE / step:.12g};}}\n'
                    for step in _STEPS if step != _REFERENCE)
    return (';(function () {\n' + setup + js + '\n' + SPLIT_JS + '\n})();\n',
            units + _theme_css() + _design_css(css + _EXTRA_CSS) + DESKTOP_CSS + '\n' + SPLIT_CSS)
