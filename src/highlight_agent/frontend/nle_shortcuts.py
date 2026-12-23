"""Editor bindings shared by the recorder, dispatcher and preference validator."""
import json


# Each alternate is independently editable. Empty string means explicitly unbound.
_GROUPS = {
    '项目': (
        ('save', '保存项目', 'Mod+KeyS'),
        ('open', '打开项目', 'KeyO'),
        ('import', '导入视频', 'KeyI'),
    ),
    '时间轴': (
        ('undo', '撤销', 'Mod+KeyZ'),
        ('redo', '重做', 'Mod+Shift+KeyZ', 'Mod+KeyY', 'Mod+Shift+KeyY'),
        ('select-all', '全选切片', 'Mod+KeyA'),
        ('del', '删除所选', 'Delete', 'Backspace'),
        ('pin', '添加图钉', 'KeyP'),
    ),
    '播放': (
        ('play', '播放 / 暂停', 'Space'),
        ('prev', '上一秒', 'ArrowLeft'),
        ('next', '下一秒', 'ArrowRight'),
        ('prev-frame', '上一帧', 'Shift+ArrowLeft'),
        ('next-frame', '下一帧', 'Shift+ArrowRight'),
        ('speed', '切换倍速', 'KeyL'),
        ('slower', '降低倍速', 'BracketLeft'),
        ('faster', '提高倍速', 'BracketRight'),
        ('normal', '恢复 1×', 'Backslash'),
    ),
}
_BINDINGS = {
    action if i == 1 else f'{action}-{i}': (action, label, chord)
    for rows in _GROUPS.values() for action, label, *chords in rows
    for i, chord in enumerate(chords, 1)
}
# Store only enumerated physical codes, never KeyboardEvent.key or free-form text.
_PLAIN = [*('Key' + k for k in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'), *(f'Digit{i}' for i in range(10)),
          'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space', 'Backspace', 'Delete',
          'BracketLeft', 'BracketRight', 'Backslash', 'Comma', 'Period', 'Semicolon', 'Minus', 'Equal']
_ALLOWED = {
    '': _PLAIN, 'Shift+': [code for code in _PLAIN if code not in ('Delete', 'Backspace', 'Space')],
    'Alt+': ['Key' + k for k in 'ABCGIJKLMNOPQRSUWXYZ'] + ['Comma', 'Period'],
    'Mod+': ['KeyA', 'KeyS', 'KeyY', 'KeyZ'],
    'Mod+Shift+': ['KeyY', 'KeyZ'],
}
_CHORDS = {prefix + code for prefix, codes in _ALLOWED.items() for code in codes}


def _overrides(values):
    if not isinstance(values, dict) or not values.keys() <= _BINDINGS.keys():
        raise ValueError('unknown action')
    result, seen = {}, set()
    for slot, (_, _, default) in _BINDINGS.items():
        code = values.get(slot, default)
        if not isinstance(code, str) or (code and (code not in _CHORDS or code in seen)):
            raise ValueError('invalid or duplicate binding')
        seen.add(code)
        if code != default:
            result[slot] = code
    return result


def restore_shortcuts(settings, seq=0):
    try:
        values = _overrides(settings.get('shortcuts', {}))
    except ValueError:
        values = {}
    return json.dumps([seq, values])


def save_shortcuts(ui, request, last_seq):
    import gradio as gr

    try:
        if not isinstance(request, str) or len(request) > 2048:
            raise ValueError
        message = json.loads(request)
        if not isinstance(message, list) or len(message) != 2 or type(message[0]) is not int:
            raise ValueError
        seq, values = message
        if not last_seq < seq <= 2**53 - 1:
            return gr.skip(), last_seq
        changes = {'shortcuts': _overrides(values)}
    except (ValueError, RecursionError):
        gr.Warning('请检查按键是否重复或被系统占用。', title='快捷键未保存')
        return gr.skip(), last_seq
    if not ui._save_settings(changes):
        changes = ui._load_settings()
    return restore_shortcuts(changes, seq), seq


def shortcut_panel():
    rows = ['<div id="shortcut_editor"><div class="shortcut-tools">'
            '<span>点击按键修改 · Esc 取消</span>'
            '<button type="button" id="shortcut_reset" disabled>恢复默认</button></div>']
    for section, actions in _GROUPS.items():
        rows.append(f'<h4>{section}</h4>')
        for action, label, *chords in actions:
            note = '<small>仅轨道和标尺</small>' if action == 'select-all' else ''
            rows.append(f'<div class="shortcut-row"><span>{label}{note}</span><div class="shortcut-keys">')
            for i in range(1, len(chords) + 1):
                slot = action if i == 1 else f'{action}-{i}'
                name = label if i == 1 else f'{label} · 备用 {i - 1}'
                rows.append(f'<span class="shortcut-pair"><button type="button" disabled data-bind="{slot}" '
                            f'aria-label="修改{name}快捷键">…</button>'
                            f'<button type="button" disabled data-unbind="{slot}" aria-label="解除{name}快捷键" '
                            'title="解除绑定"><svg viewBox="0 0 24 24" aria-hidden="true">'
                            '<path d="m6 6 12 12M6 18 18 6"/></svg></button></span>')
            rows.append('</div><div class="shortcut-note" role="status"></div></div>')
    return ''.join(rows) + '</div>'


SHORTCUT_JS = r"""
  const shortcuts = (() => {
    const spec = __BINDINGS__, allowed = __ALLOWED__;
    const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform);
    const names = {Mod:mac ? 'Cmd' : 'Ctrl', Alt:mac ? 'Option' : 'Alt', Space:'空格',
      ArrowLeft:'←', ArrowRight:'→', ArrowUp:'↑', ArrowDown:'↓', BracketLeft:'[', BracketRight:']',
      Backslash:'\\', Comma:',', Period:'.', Semicolon:';', Minus:'-', Equal:'='};
    const fallback = {' ':'Space', ',':'Comma', '.':'Period', '[':'BracketLeft', ']':'BracketRight',
      '\\':'Backslash', ';':'Semicolon', '-':'Minus', '=':'Equal'};
    let overrides = {}, revision = 0, ready = false, lastReply, panel, listening;
    const slots = Object.keys(spec);
    const binding = slot => overrides[slot] ?? spec[slot][2];
    const slotFor = chord => chord && slots.find(slot => binding(slot) === chord);
    const format = chord => chord.split('+').map(part => names[part] || part.replace(/^(Key|Digit)/, '')).join('+');
    function chordFor(e) {
      if ((e.ctrlKey && e.metaKey) || e.getModifierState?.('AltGraph') || ['Dead','Process'].includes(e.key)) return '';
      let code = e.code;
      if (!code) {
        const key = e.key || '';
        code = /^[a-z]$/i.test(key) ? 'Key' + key.toUpperCase() : /^\d$/.test(key) ? 'Digit' + key : fallback[key] || key;
      }
      const prefix = (e.ctrlKey || e.metaKey ? 'Mod+' : '') + (e.altKey ? 'Alt+' : '') + (e.shiftKey ? 'Shift+' : '');
      return allowed[prefix]?.includes(code) ? prefix + code : '';
    }
    function action(e) {
      // Don't briefly activate defaults while this page is restoring a custom map.
      if (!ready && q('#shortcut_value textarea, #shortcut_value input')) {
        sync();
        if (!ready) return '';
      }
      const slot = slotFor(chordFor(e));
      return slot ? spec[slot][0] : '';
    }
    function paint() {
      if (!panel) return;
      for (const button of qa('[data-bind]', panel)) {
        const slot = button.dataset.bind, value = binding(slot), active = button === listening;
        const [id, label] = spec[slot], text = format(value) || '未设置';
        const suffix = id === slot ? '' : ' · 备用 ' + (Number(slot.slice(id.length + 1)) - 1);
        button.disabled = !ready;
        button.textContent = active ? '请按键…' : text;
        button.title = active ? 'Esc 取消' : '修改快捷键';
        button.setAttribute('aria-pressed', String(active));
        button.setAttribute('aria-label', label + suffix + ' · ' + button.textContent);
        button.nextElementSibling.disabled = !ready || !value;
      }
      q('#shortcut_reset', panel).disabled = !ready || !Object.keys(overrides).length;
    }
    function cancel() {
      if (!listening) return;
      const note = q('.shortcut-note', listening.closest('.shortcut-row'));
      if (note) note.textContent = '';
      listening = null;
      paint();
    }
    function persist(next) {
      const request = q('#shortcut_request textarea, #shortcut_request input');
      if (!request) return;
      overrides = next;
      request.value = JSON.stringify([++revision, overrides]);
      request.dispatchEvent(new Event('input', {bubbles:true}));
      paint();
      hints();
    }
    function assign(slot, chord) {
      cancel();
      if (binding(slot) === chord) return;
      const next = {...overrides, [slot]:chord};
      if (chord === spec[slot][2]) delete next[slot];
      persist(next);
    }
    function click(e) {
      const b = e.target.closest('button');
      if (!ready || !b || b.disabled) return;
      if (b.id === 'shortcut_reset') { cancel(); persist({}); }
      else if (b.dataset.unbind) assign(b.dataset.unbind, '');
      else if (b.dataset.bind) {
        if (listening === b) return cancel();
        cancel();
        b.focus({preventScroll:true}); // Safari does not focus buttons on click.
        listening = b;
        paint();
      }
    }
    function capture(e, popup) {
      if (!listening) return false;
      const b = listening;
      if (!popup?.contains(b) || e.target !== b || document.activeElement !== b || e.key === 'Tab') {
        cancel(); return false;
      }
      e.preventDefault(); e.stopImmediatePropagation();
      if (e.repeat || ['Control','Meta','Alt','Shift','AltGraph'].includes(e.key)) return true;
      if (e.key === 'Escape') { cancel(); return true; }
      const chord = chordFor(e), conflict = slotFor(chord);
      const note = q('.shortcut-note', b.closest('.shortcut-row'));
      if (!chord) note.textContent = '保留或不支持的按键，请换一个';
      else if (conflict && conflict !== b.dataset.bind) note.textContent = '已用于「' + spec[conflict][1] + '」，请先解除绑定';
      else assign(b.dataset.bind, chord);
      if (note.textContent) note.scrollIntoView({block:'nearest'});
      return true;
    }
    window.addEventListener('blur', cancel);
    function sync() {
      const reply = q('#shortcut_value textarea, #shortcut_value input')?.value;
      const current = q('#shortcut_editor');
      let dirty = false;
      if (panel !== current) {
        cancel(); panel = current;
        panel?.addEventListener('click', click);
        panel?.addEventListener('focusout', e => { if (e.target === listening) cancel(); });
        dirty = true;
      }
      if (reply && reply !== lastReply) {
        lastReply = reply;
        try {
          const [seq, saved] = JSON.parse(reply);
          if (seq === revision && saved && typeof saved === 'object') {
            overrides = saved; ready = true; dirty = true;
          }
        } catch (_) { return; }
      }
      if (dirty) { paint(); hints(); }
    }
    const targets = {
      save:'#save_project, [data-ha-action=save]', open:'#open_project, [data-ha-action=open]',
      import:'#video_src button.upload-container, [data-ha-action=import]',
      play:'#nle_monitor [aria-label="play-pause-replay-button"], [data-act=play]',
    };
    function hints() {
      const grouped = {};
      for (const slot of slots) {
        const [id] = spec[slot], value = binding(slot);
        const entries = grouped[id] ||= [];
        if (value) entries.push(format(value));
      }
      const speed = ['speed','slower','faster','normal'];
      const extra = speed.filter(id => grouped[id].length).map(id => spec[id][1] + ' ' + grouped[id][0]).join(' · ');
      for (const id of Object.keys(grouped)) {
        if (speed.includes(id) && id !== 'speed') continue;
        const hint = id === 'speed' ? extra : grouped[id].join(' / ');
        for (const el of qa(targets[id] || '.tl-btn[data-act="' + id + '"]')) {
          const base = el.id === 'open_project' ? '替换当前工作区' : el.id === 'save_project' ?
            (el.dataset.draftTime ? '已暂存至 ' + el.dataset.draftTime + ' · 保存项目' : '保存工作区') :
            id === 'del' ? '删除所选切片' : spec[id][1];
          const suffix = hint ? '（' + hint + '）' : '';
          if (id === 'speed') {
            if (el.dataset.shortcutHint !== suffix) el.dataset.shortcutHint = suffix;
            setSpeedLabel(el, window.NLE.rate || 1);
          } else if (el.title !== base + suffix) el.title = base + suffix;
        }
      }
    }
    // Gradio remounts media controls, and the collapsed rail is created separately.
    setInterval(hints, 500);
    return {action, capture, cancel, sync};
  })();
""".replace('__BINDINGS__', json.dumps(_BINDINGS, ensure_ascii=False)).replace('__ALLOWED__', json.dumps(_ALLOWED))

SHORTCUT_CSS = r"""
#nle-tab #shortcut_editor { padding-top: 10px; color: var(--panel-text); font-size: 14px; line-height: 1.5; }
#nle-tab #shortcut_editor :is(.shortcut-row,.shortcut-tools,.shortcut-keys,.shortcut-pair) {
  display: flex; align-items: center; gap: 8px; min-width: 0;
}
#nle-tab #shortcut_editor :is(.shortcut-row,.shortcut-tools) { justify-content: space-between; flex-wrap: wrap; }
#nle-tab #shortcut_editor .shortcut-tools, #nle-tab #shortcut_editor small { font-size: 13px; color: var(--hub-subtle); }
#nle-tab #shortcut_editor small { margin-left: 9px; }
#nle-tab #shortcut_editor h4 {
  font-size: 13px; line-height: 22px; font-weight: 600; color: var(--hub-subtle); margin: 12px 0 3px;
}
#nle-tab #shortcut_editor .shortcut-row { border-top: 1px solid var(--hub-edge); padding: 7px 0; }
#nle-tab #shortcut_editor .shortcut-keys { flex-wrap: wrap; justify-content: end; margin-left: auto; }
#nle-tab #shortcut_editor .shortcut-pair { gap: 2px; }
#nle-tab #shortcut_editor button {
  display: inline-flex; align-items: center; justify-content: center; box-sizing: border-box; min-height: 32px;
  padding: 4px 10px; border: 1px solid var(--panel-line); border-radius: 7px; background: var(--panel-field);
  color: var(--panel-text); font-size: 13px; line-height: 20px; font-weight: 500; cursor: pointer; white-space: nowrap;
}
#nle-tab #shortcut_editor [data-bind] { min-width: 90px; }
#nle-tab #shortcut_editor [data-unbind] { width: 32px; padding: 0; border-color: transparent; background: none; color: var(--hub-subtle); }
#nle-tab #shortcut_editor svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }
#nle-tab #shortcut_editor button:disabled { opacity: .45; cursor: not-allowed; }
#nle-tab #shortcut_editor button:enabled:hover, #nle-tab #shortcut_editor button[aria-pressed=true] {
  border-color: var(--panel-accent); color: var(--hub-highlight); background: #39322a;
}
#nle-tab #shortcut_editor button:focus-visible { outline: 2px solid var(--hub-highlight); outline-offset: 2px; }
#nle-tab #shortcut_editor .shortcut-note { flex: 0 0 100%; color: var(--hub-highlight); text-align: right; font-size: 13px; }
#nle-tab #shortcut_editor .shortcut-note:empty { display: none; }
"""
