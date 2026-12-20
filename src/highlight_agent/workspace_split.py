"""Workspace dividers and fold controls. Responsive CSS owns the default sizes."""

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
      const {p, id, start} = drag;
      drag = null;
      delete p.el.dataset.active;
      if (p.el.hasPointerCapture?.(id)) p.el.releasePointerCapture?.(id);
      if (save && p.size !== start) commit(p, p.size);
      else apply(p, prefs[p.name]);
    }
    const cancel = () => finish(false);
    const blocked = () => row.inert || d.fullscreenElement || d.querySelector('.pop-wrap:not(.pop-hidden), dialog[open]');
    function showPart(p) {
      const b = p.button;
      if (b) {
        const folded = prefs[p.fold] === true;
        b.title = (folded ? '展开' : '收起') + (p.name === 'left' ? '左栏' : '右栏');
        b.setAttribute('aria-label', b.title);
        b.setAttribute('aria-expanded', String(!folded));
        if (!b.parentNode) timeline.appendChild(b);
        p.pane.hidden = folded;
        if (folded) { p.el.remove(); return; }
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
      el.title = p.label + ' · 拖动或用方向键调整，Shift 微调，双击或按 Enter 复位';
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
        drag = {p, id:e.pointerId, origin:e[axis], start:p.size};
        el.dataset.active = '1';
        e.preventDefault();
      });
      const owns = e => drag?.p === p && drag.id === e.pointerId;
      function move(e) {
        if (!owns(e) || !Number.isFinite(e[axis])) return;
        const delta = (e[axis] - drag.origin) * p.sign;
        apply(p, Math.abs(delta) < 2 ? prefs[p.name] : drag.start + delta);
      }
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', e => { if (owns(e)) { move(e); finish(true); } });
      for (const type of ['pointercancel', 'lostpointercapture'])
        el.addEventListener(type, e => { if (owns(e)) cancel(); });
      el.addEventListener('blur', cancel);
      el.addEventListener('dblclick', () => { if (!drag && !blocked()) commit(p, null); });
    }
    // The editor seeks on document capture. Consume arrows earlier, but only
    // for the focused separator; leave playback, save and undo keys alone.
    w.addEventListener('keydown', e => {
      // Keep native button activation; Space must not also play/pause the video.
      if (e.code === 'Space' && e.target === d.activeElement && parts.some(p => p.button && p.button === e.target))
        return e.stopPropagation();
      const p = parts.find(part => part.el === e.target);
      if (!p || d.activeElement !== p.el || blocked()) return;
      const k = e.key || e.code, reset = k === 'Enter' || k === 'Home';
      if (!reset && !(drag && k === 'Escape') && !/^Arrow(Left|Right|Up|Down)$/.test(k)) return;
      e.stopPropagation();
      if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      e.preventDefault();
      if (drag) { if (k === 'Escape') cancel(); return; }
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
