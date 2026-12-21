import hashlib
from . import scene_ui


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
