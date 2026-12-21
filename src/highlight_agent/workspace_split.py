"""Workspace dividers, fold controls and compact left rail. CSS owns default sizes."""

SPLIT_CSS = r"""
#main_row, #main_row .nle-center { position: relative; }
#main_row [data-ha-split] {
  position: absolute; display: grid; place-items: center; box-sizing: border-box;
  padding: 0; margin: 0; min-width: 0; min-height: 0; color: #555e69;
  user-select: none; -webkit-user-select: none; touch-action: pinch-zoom;
}
#main_row [data-ha-split=left], #main_row [data-ha-split=right] {
  top: 0; bottom: 0; width: var(--ha-gutter); cursor: col-resize;
}
/* Keep the hit area inside the gutter, including the outer edge of a folded inspector. */
#nle-tab #main_row:has(> .nle-side:last-child[hidden]) > .nle-center { margin-right: var(--ha-gutter) !important; }
#main_row [data-ha-split][data-collapsed] { z-index: 12; }
#main_row [data-ha-split=left][data-collapsed] { left: 48px !important; }
#main_row [data-ha-split=right][data-collapsed] { right: 0 !important; }
#main_row [data-ha-split][data-collapsed]::before { height: calc(100% - 4px); width: 2px; }
#main_row [data-ha-split][data-collapsed]:is(:hover,:focus-visible,[data-active])::before { width: 3px; }
#main_row [data-ha-split=timeline] {
  left: 0; right: 0; height: var(--ha-gutter); cursor: row-resize;
}
#main_row [data-ha-split]::before {
  content: ''; width: 2px; height: 32px; background: currentColor; border-radius: 2px;
}
#main_row [data-ha-split=timeline]::before { width: 40px; height: 2px; }
#main_row [data-ha-split]:is(:hover, :focus, [data-active]) {
  color: var(--studio-gold, #f6b34a); background: #f6b34a12;
}
#main_row [data-ha-split]:focus-visible { outline: 1px solid currentColor; outline-offset: -1px; }

/* Reuse the ends of the project strip. Keep buttons outside Gradio's replaceable tab HTML. */
#nle-tab #main_row:has(#tl_container) > .nle-side[hidden] { display: none !important; }
#main_row .nle-center > #tl_container { position: relative; }
#main_row #tl_container:has(> button[data-ha-fold]) .task-tabs-bar {
  box-sizing: border-box; padding-inline: 32px !important;
}
#main_row .task-tabs { overflow-x: auto; scrollbar-width: none; }
#main_row .task-tabs > * { flex-shrink: 0; }
#main_row button[data-ha-fold] {
  position: absolute; z-index: 11; top: 7px; width: 28px; height: 28px; min-width: 0;
  padding: 0; border: 0; border-radius: 5px; background: transparent; color: #a2abba;
  display: grid; place-items: center; cursor: pointer;
}
#main_row button[data-ha-fold=left] { left: 5px; }
#main_row button[data-ha-fold=right] { right: 5px; }
#main_row button[data-ha-fold]:is(:hover, :focus-visible) { color: var(--studio-gold); background: #ffffff12; }
#main_row button[data-ha-fold]:focus-visible { outline: 2px solid currentColor; outline-offset: -2px; }
#main_row button[data-ha-fold][aria-expanded=true] .ha-open,
#main_row button[data-ha-fold][aria-expanded=false] .ha-close { display: none; }

/* A real flex item, not an overlay. Also hide it while measuring unfolded defaults. */
#main_row > [data-ha-rail] { display: none; }
#nle-tab #main_row > .nle-side[hidden] + [data-ha-rail] {
  box-sizing: border-box; display: flex; flex: 0 0 48px; flex-direction: column;
  align-items: center; gap: clamp(3px, .9dvh, 10px); height: 100%; min-height: 0; min-width: 0;
  padding: 6px 0; overflow: hidden auto; overscroll-behavior: contain; scrollbar-width: none;
  border: 1px solid #2c3138; border-radius: 8px; background: var(--studio-surface, #171a1f);
}
#main_row [data-ha-rail] button {
  position: static; display: grid; place-items: center; box-sizing: border-box; flex: none;
  width: 36px; height: 36px; min-width: 0; min-height: 0; padding: 0; margin: 0;
  border: 0; border-radius: 7px; background: transparent; color: #b8c0cb; cursor: pointer;
}
#main_row [data-ha-rail] button[data-ha-fold] { color: var(--studio-gold); background: #f6b34a12; }
#main_row [data-ha-rail] button[data-ha-action=open] { margin-top: auto; }
#main_row [data-ha-rail] button:is([data-ha-action=prep],[data-ha-action=advanced]) {
  color: var(--studio-gold); background: #f6b34a14;
}
#main_row [data-ha-rail] button[aria-busy=true] {
  color: #241907; background: var(--studio-gold); opacity: 1; cursor: progress;
}
#main_row [data-ha-rail] button:not(:disabled):is(:hover, :focus-visible) {
  background: #f6b34a20; color: var(--studio-gold, #f6b34a);
}
#main_row [data-ha-rail] button:focus-visible, #main_row #clip_gallery .gallery-grid:focus-visible {
  outline: 2px solid var(--studio-gold, #f6b34a); outline-offset: -2px;
}
#main_row [data-ha-rail] button:disabled { opacity: .38; cursor: not-allowed; }
#main_row [data-ha-rail] svg { display: block; pointer-events: none; }
#nle-tab #main_row:has(> [data-ha-rail]) #tl_container .task-tabs-bar { padding-left: 4px !important; }
"""

SPLIT_JS = r"""
;(function () {
  const w = window, d = document;
  if (!w.addEventListener || !w.requestAnimationFrame || !d.querySelector || !d.createElement) return;
  let waiting;
  function mount() {
    const row = d.querySelector('#main_row');
    const left = row?.querySelector?.('.nle-side:first-child'), right = row?.querySelector?.('.nle-side:last-child');
    const center = row?.querySelector?.('.nle-center');
    const monitor = center?.querySelector?.('#monitor_tl_box'), timeline = center?.querySelector?.('#tl_container');
    // The right rail uses the left rail's flex basis until its inspector mounts.
    if (!right?.querySelector?.(':scope > #clip_info')
        || ![row, left, center, right, monitor, timeline].every(el => el?.getBoundingClientRect)
        || !row.style?.setProperty || !row.style.removeProperty || !row.insertBefore || !center.insertBefore
        || !timeline.appendChild) return;
    waiting?.disconnect();
    if (row.querySelector('[data-ha-split]')) return;

    const key = 'highlight-agent.workspace-split.v1', prefs = {};
    const parts = [
      {name:'left', fold:'leftFolded', label:'左栏宽度', edge:'left', pane:left, before:center, min:205, cap:420},
      {name:'right', fold:'rightFolded', label:'右栏宽度', edge:'right', pane:right, before:right, min:242, cap:500},
      {name:'timeline', label:'时间轴高度', edge:'bottom', pane:timeline, before:timeline, min:240, cap:480}
    ];
    try {
      const saved = JSON.parse(w.localStorage.getItem(key));
      for (const p of parts) {
        const n = saved?.[p.name];
        if (Number.isInteger(n) && n >= p.min && n <= p.cap) prefs[p.name] = n;
        if (p.fold && saved?.[p.fold] === true) prefs[p.fold] = true;
      }
    } catch (_) {} // Storage may be unavailable even for reads.

    let drag, pending = false;
    function apply(p, value) {
      const size = value == null ? null : Math.min(p.max, Math.max(p.min, Math.round(value)));
      if (size == null) {
        if (p.fixed) row.style.removeProperty(p.prop);
      } else row.style.setProperty(p.prop, size + 'px');
      p.fixed = size != null;
      position(p, size ?? p.base);
    }
    function position(p, size) {
      p.size = size;
      p.el.style[p.edge] = p.size + 'px';
      if (p.el.dataset.collapsed) return;
      p.el.setAttribute('aria-valuenow', Math.round(p.size));
      p.el.setAttribute('aria-valuetext', Math.round(p.size) + ' 像素');
    }
    function commit(p, value) {
      apply(p, value);
      if (value == null) delete prefs[p.name];
      else prefs[p.name] = p.size;
      store();
    }
    function store() {
      try {
        if (Object.keys(prefs).length) w.localStorage.setItem(key, JSON.stringify(prefs));
        else w.localStorage.removeItem(key);
      } catch (_) {} // Keep the current session usable in private browsing.
    }
    function finish(save) {
      if (!drag) return;
      const {p, id, start, folded, moved} = drag;
      drag = null;
      delete p.el.dataset.active;
      if (p.el.hasPointerCapture?.(id)) p.el.releasePointerCapture?.(id);
      if (folded) {
        // Only commit the fold state on release. Escape/capture loss restores both values.
        if (save) delete prefs[p.fold];
        if (!save || !moved) apply(p, prefs[p.name]);
        showPart(p);
        if (save && moved) commit(p, p.size);
        else if (save) store();
      } else if (save && p.size !== start) commit(p, p.size);
      else apply(p, prefs[p.name]);
    }
    const cancel = () => finish(false);
    const blocked = () => row.inert || d.fullscreenElement || d.querySelector('.pop-wrap:not(.pop-hidden), dialog[open]');
    // Reuse the actual Gradio start buttons and their selected options. Never
    // trigger the settings gears, submit empty credentials or click File Clear.
    const rail = d.createElement('nav');
    rail.dataset.haRail = 'left';
    rail.setAttribute('aria-label', '左栏快捷操作');
    const shortcuts = [
      ['import', '导入视频', '#video_src input[type=file]', 'M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4M12 16V3m-5 5 5-5 5 5'],
      ['prep', '开始预处理', '#prep_start', 'M7.6 7.6 13 13m-5.4 3.4L19 5M9 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0M15 13l6 4-6 4z'],
      ['advanced', '开始高级处理', '#advanced_start', 'M10 3c1 6 2 8 8 9-6 1-7 3-8 9-1-6-2-8-8-9 6-1 7-3 8-9ZM19 2v6m-3-3h6M19 16v5m-2.5-2.5h5'],
      ['gallery', '切片预览', '#clip_gallery .gallery-grid', 'M3 4h7v6H3zM14 4h7v6h-7zM3 14h7v6H3zM14 14h7v6h-7z'],
      ['open', '打开项目', '#open_project', 'M3 19V5a1 1 0 0 1 1-1h5l2 3h8a1 1 0 0 1 1 1v3M3 19l3-8h16l-3 8H3Z'],
      ['save', '保存项目', '#save_project', 'M4 3h13l4 4v13a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1ZM7 3v6h9V3M7 21v-8h10v8'],
      ['settings', '设置', '#assess_cfg_btn', 'M10 2h4l.5 2.5 2 1 2.5-1 2 3.5-2 1.5v5l2 1.5-2 3.5-2.5-1-2 1L14 22h-4l-.5-2.5-2-1-2.5 1L3 16l2-1.5v-5L3 8l2-3.5 2.5 1 2-1ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0']
    ].map(([action, label, selector, path]) => {
      const button = d.createElement('button');
      button.type = 'button'; button.dataset.haAction = action;
      button.title = label; button.setAttribute('aria-label', label);
      button.innerHTML = `<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none"
          stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${path}"/></svg>`;
      rail.appendChild(button);
      function sync() {
        const target = left.querySelector(selector);
        const busy = target?.getAttribute?.('aria-busy') === 'true';
        button.setAttribute('aria-busy', String(busy));
        button.disabled = !target || busy || target.disabled || !!target.closest?.(':disabled, [aria-disabled=true], [inert]');
        return button.disabled ? null : target;
      }
      button.addEventListener('click', () => {
        if (drag || blocked() || !rail.parentNode || !left.hidden) return;
        const target = sync(); // Gradio can replace or disable the control before observer delivery.
        if (!target) return;
        if (action === 'gallery') {
          parts[0].button.click();
          if (left.hidden) return;
          target.tabIndex = -1;
          target.focus({preventScroll:true});
          target.scrollIntoView({block:'nearest'});
          return;
        }
        target.click();
        // Settings return focus to their original gear, now inside the hidden pane.
        // Wait through category switches, then return to the visible shortcut instead.
        if (selector.endsWith('_cfg_btn') && w.MutationObserver && d.querySelector('.pop-wrap:not(.pop-hidden)')) {
          const closed = new w.MutationObserver(() => {
            if (d.querySelector('.pop-wrap:not(.pop-hidden)')) return;
            closed.disconnect();
            if (rail.parentNode && !blocked() && d.activeElement === d.body) button.focus({preventScroll:true});
          });
          for (const panel of d.querySelectorAll('.pop-wrap')) closed.observe(panel, {attributeFilter:['class']});
        }
      });
      return {button, sync};
    });
    const syncRail = () => shortcuts.forEach(item => item.sync());
    const changes = typeof w.MutationObserver === 'function' ? new w.MutationObserver(syncRail) : null;
    function showRail(show) {
      if (show && !rail.parentNode) {
        const divider = parts[0].el;
        row.insertBefore(rail, divider.parentNode === row ? divider : center);
        changes?.observe(left, {subtree:true, childList:true, attributes:true,
                                attributeFilter:['disabled','aria-disabled','aria-busy','inert']});
        changes?.observe(row, {attributeFilter:['inert']});
        syncRail();
      } else if (!show && rail.parentNode) {
        changes?.disconnect();
        rail.remove();
      }
    }
    function showPart(p, preview = false) {
      const b = p.button;
      if (b) {
        const folded = !preview && prefs[p.fold] === true;
        b.title = (folded ? '展开' : '收起') + (p.name === 'left' ? '左栏' : '右栏');
        b.setAttribute('aria-label', b.title);
        b.setAttribute('aria-expanded', String(!folded));
        const focused = d.activeElement === b;
        const inRail = p.name === 'left' && folded;
        if (p.name === 'left') showRail(folded);
        if (inRail && b.parentNode !== rail) rail.insertBefore(b, shortcuts[0].button);
        if (!inRail && b.parentNode !== timeline) timeline.appendChild(b);
        p.pane.hidden = folded;
        if (focused && d.activeElement !== b) b.focus({preventScroll:true});
        const side = p.name === 'left' ? '左栏' : '右栏';
        p.el.title = folded ? '拖动调整宽度 · 点击展开' + side : p.label + '（双击复位）';
        p.el.setAttribute('aria-label', folded ? '展开' + side : p.label);
        p.el.setAttribute('aria-valuemin', folded ? 0 : p.min);
        if (folded) {
          p.el.dataset.collapsed = '1';
          p.el.setAttribute('aria-valuenow', 0);
          p.el.setAttribute('aria-valuetext', '已收起');
        } else {
          delete p.el.dataset.collapsed;
          position(p, p.size);
        }
      }
      // Absolute siblings in the gaps: never displace either :first/last-child.
      if (!p.el.parentNode) p.before.parentNode.insertBefore(p.el, p.before);
    }
    function makeButton(p) {
      const b = p.button = d.createElement('button');
      b.type = 'button'; b.dataset.haFold = p.name;
      if (!p.pane.id) p.pane.id = 'ha-' + p.name + '-panel';
      b.setAttribute('aria-controls', p.pane.id);
      b.innerHTML = `<svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none"
          stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
        <g ${p.name === 'right' ? 'transform="translate(24 0) scale(-1 1)"' : ''}>
          <rect x="2" y="4" width="20" height="16" rx="3"/><path d="M8 4v16"/>
          <path class="ha-close" d="M16 9l-3 3 3 3"/><path class="ha-open" d="M13 9l3 3-3 3"/>
        </g></svg>`;
      b.addEventListener('click', () => {
        if (drag || blocked() || !b.parentNode) return;
        if (prefs[p.fold]) delete prefs[p.fold]; else prefs[p.fold] = true;
        showPart(p);
        store();
      });
    }
    for (const p of parts) {
      const el = p.el = d.createElement('div'), horizontal = p.name === 'timeline';
      if (!el?.dataset || !el.style || !el.addEventListener || !el.setAttribute || !el.remove) return;
      const axis = horizontal ? 'clientY' : 'clientX';
      p.prop = '--ha-' + p.name + '-size';
      p.sign = p.name === 'left' ? 1 : -1;
      el.dataset.haSplit = p.name;
      el.tabIndex = 0;
      el.title = p.label + '（双击复位）';
      el.setAttribute('role', 'separator');
      el.setAttribute('aria-label', p.label);
      if (p.fold) makeButton(p);
      if (p.pane.id) el.setAttribute('aria-controls', p.pane.id);
      el.setAttribute('aria-orientation', horizontal ? 'horizontal' : 'vertical');
      el.setAttribute('aria-valuemin', p.min);
      el.addEventListener('pointerdown', e => {
        if (drag || e.button !== 0 || e.isPrimary === false || !Number.isFinite(e[axis]) || blocked()) return;
        try { el.setPointerCapture(e.pointerId); } catch (_) { return; }
        el.focus?.({preventScroll:true});
        const folded = !!p.el.dataset.collapsed;
        drag = {p, id:e.pointerId, origin:e[axis], start:p.size, folded,
                edge: folded && p.name === 'left' ? rail.offsetWidth || 48 : 0};
        el.dataset.active = '1';
        e.preventDefault();
      });
      const owns = e => drag?.p === p && drag.id === e.pointerId;
      function move(e) {
        if (!owns(e) || !Number.isFinite(e[axis])) return;
        const delta = (e[axis] - drag.origin) * p.sign;
        if (drag.folded) {
          if (!drag.moved && Math.abs(delta) < 4) return;
          if (!drag.moved) showPart(p, true);
          drag.moved = true;
          apply(p, drag.edge + delta);
        } else apply(p, Math.abs(delta) < 2 ? prefs[p.name] : drag.start + delta);
      }
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', e => { if (owns(e)) { move(e); finish(!blocked()); } });
      // Assistive technology can dispatch a click without a pointer sequence.
      el.addEventListener('click', e => { if (!e.detail && el.dataset.collapsed) p.button.click(); });
      for (const type of ['pointercancel', 'lostpointercapture'])
        el.addEventListener(type, e => { if (owns(e)) cancel(); });
      el.addEventListener('blur', cancel);
      el.addEventListener('dblclick', () => { if (!drag && !blocked()) commit(p, null); });
    }
    // The editor seeks on document capture. Consume arrows earlier, but only
    // for the focused separator; leave playback, save and undo keys alone.
    w.addEventListener('keydown', e => {
      // Keep native button activation; Space must not also play/pause the video.
      if (e.code === 'Space' && e.target === d.activeElement &&
          (e.target?.parentNode === rail || parts.some(p => p.button && p.button === e.target)))
        return e.stopPropagation();
      const p = parts.find(part => part.el === e.target);
      if (!p || d.activeElement !== p.el || blocked()) return;
      const k = e.key || e.code, reset = k === 'Enter' || k === 'Home';
      if (!drag && p.el.dataset.collapsed && (reset || k === ' ' || e.code === 'Space' ||
          k === (p.name === 'left' ? 'ArrowRight' : 'ArrowLeft'))) {
        e.stopPropagation(); e.preventDefault(); p.button.click(); return;
      }
      if (!reset && !(drag && k === 'Escape') && !/^Arrow(Left|Right|Up|Down)$/.test(k)) return;
      e.stopPropagation();
      if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      e.preventDefault();
      if (drag) { if (k === 'Escape') cancel(); return; }
      if (p.el.dataset.collapsed) return;
      if (reset) return commit(p, null);
      const keys = p.name === 'timeline' ? ['ArrowUp','ArrowDown'] : ['ArrowLeft','ArrowRight'];
      if (keys.includes(k)) commit(p, p.size + (k === keys[0] ? -1 : 1) * p.sign * (e.shiftKey ? 1 : 6));
    }, true);
    w.addEventListener('blur', cancel);

    function layout() {
      pending = false;
      cancel();
      // Read the actual CSS defaults, never the last constrained preference.
      for (const p of parts) {
        if (p.button) p.pane.hidden = false;
        if (p.fixed) { row.style.removeProperty(p.prop); p.fixed = false; }
      }
      const [l,c,r,m,t] = [left,center,right,monitor,timeline].map(el => el.getBoundingClientRect());
      if (w.innerWidth < 900 || d.fullscreenElement || w.matchMedia?.('(pointer: coarse) and (hover: none)')?.matches
          || !(l.width && c.width && r.width && t.height && m.height && t.bottom <= c.bottom + 1
               && l.right < c.left && c.right < r.left
               && l.top < c.bottom && r.top < c.bottom && c.top < l.bottom && c.top < r.bottom && m.bottom < t.top)) {
        showRail(false);
        for (const p of parts) { p.el.remove(); p.button?.remove(); }
        return;
      }
      // Even with two large saved rails keep 48% for the center. The monitor
      // gets at least half the column unless the strip is already at its floor.
      const width = l.width + c.width + r.width;
      const bases = [l.width, r.width, t.height];
      const limits = [width * .24, width * .28, (m.height + t.height) / 2];
      parts.forEach((p, i) => {
        p.base = bases[i];
        p.max = Math.min(p.cap, Math.max(Math.ceil(p.base), Math.floor(limits[i])));
        p.el.setAttribute('aria-valuemax', p.max);
        apply(p, prefs[p.name]);
        showPart(p);
      });
    }
    function schedule() {
      if (pending) return;
      pending = true;
      w.requestAnimationFrame(layout);
    }
    w.addEventListener('resize', schedule);
    d.addEventListener?.('fullscreenchange', schedule);
    if (typeof w.ResizeObserver === 'function') {
      const bounds = new w.ResizeObserver(entries => {
        if (pending) return;
        if (!parts[2].el.parentNode || entries.some(e => e.target === row)) return schedule();
        // Gradio can reflow a pane without resizing the row. Move only the
        // absolute handles here: never write observed dimensions or cancel a drag.
        for (const {target} of entries) {
          const p = parts.find(part => part.pane === target);
          if (!p || p === drag?.p) continue;
          const rect = target.getBoundingClientRect(), size = target === timeline ? rect.height : rect.width;
          if (!(size > 0) || size === p.size) continue;
          if (!p.fixed) p.base = size;
          position(p, size);
        }
      });
      for (const el of [row, left, right, timeline]) bounds.observe(el, {box:'border-box'});
    }
    schedule();
  }
  // Gradio injects this script in <head>, before rendering the row.
  if (typeof w.MutationObserver === 'function') {
    waiting = new w.MutationObserver(mount);
    waiting.observe(d, {childList:true, subtree:true});
  } else d.addEventListener?.('DOMContentLoaded', mount, {once:true});
  mount();
})();
"""
