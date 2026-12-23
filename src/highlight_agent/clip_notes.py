import hashlib
from .advanced import scene_ui


def _physical_line(values):
    return '【固定属性】' + ' · '.join(f'{label}：{values[k]}' for k, label in scene_ui.PHYSICAL.items())


def _without_fixed_line(text, physical):
    if not physical or '【固定属性】' not in text:
        return text
    line = _physical_line(physical)
    return '\n'.join(part for part in text.split('\n') if part.strip() != line)


def _manual_note(clip):
    return _without_fixed_line(_merged_desc(clip), clip.get('physical')).strip()


def _line_id(line):
    return hashlib.sha256(line.strip().encode('utf-8')).hexdigest()


def _user_note(clip):
    auto = set(clip.get('auto_lines') or [])
    return '\n'.join(s for s in _manual_note(clip).split('\n') if _line_id(s) not in auto).strip()


def _replace_description(clip, text):
    # 用户删除过的观察即使日后被重新手写，也不能再当成自动行清掉。
    updated = dict(clip, description=text, reason='')
    previous = updated.pop('auto_lines', None)
    if previous:
        present = {_line_id(line) for line in text.splitlines()}
        retained = [digest for digest in previous if digest in present]
        if retained:
            updated['auto_lines'] = retained
    return updated


def _with_observation(clip, text):
    """只替换上轮自动观察；高级处理轨原有的成片描述仍属于原片。"""
    from .agent.project_state import _text, checked_line_ids

    if not isinstance(text, str) or not text.strip() or len(text.splitlines()) != 1:
        raise ValueError('逐片观察无效')
    text = text.strip()
    if clip.get('source') == 'scene':
        # 成片描述也有 auto_lines，不能与再次处理时追加的观察混淆。
        marker = '【逐片观察】'
        auto = set(clip.get('auto_lines', ()))
        lines = [s for s in _manual_note(clip).split('\n')
                 if not (s.startswith(marker) and _line_id(s) in auto)]
        note = '\n'.join(lines).strip()
        generated = [s for s in lines if _line_id(s) in auto]
        if text not in {s.strip() for s in lines}:
            text = marker + text
    else:
        note = _user_note(clip)
        generated = []
    description = scene_ui._manual_description([note], text)
    if description == _manual_note(clip):
        return clip
    if description != note:
        generated.append(text)
    updated = dict(clip, description=description, reason='')
    updated.pop('auto_lines', None)
    if generated:
        updated['auto_lines'] = checked_line_ids(list(dict.fromkeys(map(_line_id, generated))))
    if clip.get('physical') and _physical_line(clip['physical']) in _merged_desc(clip):
        updated = _with_physical(updated, clip['physical'])
    _text(updated['description'], 65536, multiline=True)
    return updated


def _with_physical(clip, values):
    if clip.get('source') == 'preprocess':
        updated = dict(clip, physical=dict(values))
        for key in ('description', 'reason'):
            if clip.get(key):
                updated[key] = _without_fixed_line(clip[key], clip.get('physical'))
        return updated
    note = _manual_note(clip)
    line = _physical_line(values)
    return dict(clip, physical=dict(values), description=f'{note}\n{line}' if note else line, reason='')


def _merged_desc(c):
    reason = str(c.get("reason") or "").strip()
    desc = str(c.get("description") or "").strip()
    if c.get('source') == 'preprocess':
        reason = _without_fixed_line(reason, c.get('physical')).strip()
        desc = _without_fixed_line(desc, c.get('physical')).strip()
    if reason and desc and reason != desc:
        return reason + "\n" + desc
    return desc or reason
