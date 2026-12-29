"""场景高光与编辑器的边界：预处理凭据仅在服务端，剪点和固定标签不来自表单。"""
import copy
import json
import math
import os
from bisect import bisect_right
from fractions import Fraction
from html import escape
from typing import NamedTuple

from ..agent.project_state import (SCENE_GRADES as GRADES, SCENE_LEVELS as LEVELS, STORED_SCENE_GRADES,
                                  _TASK_ID, _TRACK_ID, checked_main_id, scene_timing)
from .shot_tags import SCENE_TYPE


PHYSICAL = {'blur': '模糊程度', 'motion': '画面运动', 'shake': '镜头抖动'}
STRENGTH = ('低', '中', '高', '未知')
SCENES = SCENE_TYPE[2].split()
PREP_REQUIRED = '请选择有切片的剪辑轨。'


def annotated(clip):
    return bool(clip.get('physical') or clip.get('grades') or clip.get('source') == 'scene')


def check_grades(grades, *, complete=False, history=False):
    allowed = STORED_SCENE_GRADES if history else set(GRADES)
    if (not isinstance(grades, dict) or not grades.keys() <= allowed
            or any(v not in ('', *LEVELS) for v in grades.values())
            or (complete and not all(grades.get(k) for k in ('完整性', '综合')))):
        raise ValueError('五档评分无效')
    return {k: v for k, v in grades.items() if v}


def _check_physical(values):
    if (not isinstance(values, dict) or values.keys() != PHYSICAL.keys()
            or any(v not in STRENGTH for v in values.values())):
        raise ValueError('物理标签无效')
    return dict(values)


def check_annotations(clip):
    """历史也经过白名单；不限制旧工程原有的字符串或从零开始的 seg_ids。"""
    if 'physical' in clip:
        _check_physical(clip['physical'])
    if 'grades' in clip:
        check_grades(clip['grades'], history=True)
    if 'views' in clip and (type(clip['views']) is not int or clip['views'] <= 0):
        raise ValueError('画面数无效')
    if annotated(clip) and any(type(i) is not int or i <= 0 for i in clip.get('seg_ids', [])):
        raise ValueError('切片编号无效')
    if 'main_id' in clip:
        checked_main_id(clip)


def _stamp(path):
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _bounds(clip):
    a, b = clip['start'], clip['end']
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in (a, b)) or not 0 <= a < b:
        raise ValueError('切片边界无效')
    return a, b


def prepared_clips(stats):
    """使用本轮最终切片，兼容旧版与显式诊断模式的文件回执。"""
    if 'clips' in stats:
        return stats['clips']
    with open(stats['clips_path'], encoding='utf-8') as fh:
        return json.load(fh)


def measure_final(stats, cancel):
    """只测量本次预处理的最终切片；测量值不入页面、历史和工程。"""
    from .scene_physics import measure

    video = stats['proxy']
    if not video or not os.path.isfile(video):
        raise ValueError('缺少净片，无法测量物理标签')
    stamp = _stamp(video)
    pieces = prepared_clips(stats)
    seams = tuple(stats['seams'])
    if (not isinstance(pieces, list) or not pieces or len(pieces) != stats['n_segments']
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in seams)):
        raise ValueError('预切片或接缝数据无效')
    measured = measure(video, copy.deepcopy(pieces), seams=seams, cancel_event=cancel)
    if not isinstance(measured, list) or len(measured) != len(pieces) or stamp != _stamp(video):
        raise ValueError('净片或物理标签数量已变化')
    clips = []
    last = 0
    for idx, (original, row) in enumerate(zip(pieces, measured), 1):
        start, end = _bounds(original)
        if (start < last or _bounds(row) != (start, end) or type(original['idx']) is not int
                or type(row['idx']) is not int or not original['idx'] == row['idx'] == idx):
            raise ValueError('测量结果与原始预切片不符')
        clips.append(dict(idx=idx, start=start, end=end, physical=_check_physical(row['physical'])))
        last = end
    return dict(video=video, stamp=stamp, seams=seams, clips=clips)


def prep_edl(prepared):
    return [dict(start=c['start'], end=c['end'], title=f"片段 {c['idx']}", source='preprocess',
                 description='', seg_ids=[c['idx']], physical=dict(c['physical'])) for c in prepared['clips']]


def _manual_media(task, track):
    video, duration = task['video_path'], task['duration']
    if (not isinstance(video, (str, os.PathLike)) or not os.path.isfile(video)
            or type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0):
        raise ValueError('手动切片媒体无效')
    stamp = _stamp(video)
    media = dict(video=video, stamp=stamp, duration=duration, seams=(), original=(video, stamp), timing=None)
    # 纯手动工程重开时 _scene_input 为 None，不需要、也不能恢复预处理凭据。
    if '_scene_timing' not in task and '_scene_prep' not in task and task.get('_scene_input') is None:
        return media

    # 净片只允许在另一条轨上使用；原预切片轨改来源、抹掉成员号也不能降级为手动轨。
    prior = task['_scene_prep']
    timing = scene_timing(task['_scene_timing'], duration)
    orig = task['_scene_input']
    if (prior.get('manual') or prior['track_id'] == track['id'] or not _TRACK_ID.fullmatch(prior['track_id'])
            or not isinstance(orig, (str, os.PathLike)) or not os.path.isfile(orig)):
        raise ValueError('预处理来源无效')
    original = orig, _stamp(orig)
    owner, = [t for t in task['tracks'] if t['id'] == prior['track_id']]
    seams = tuple(timing['seams'])
    if (not matches(task, owner, prior) or prior['original'] != original or prior['stamp'] != stamp
            or prior['seams'] != seams or prior['clips'][-1]['end'] != timing['end']
            or (original[1] == stamp and (seams or timing['good_intervals'] != [[0, timing['orig_duration']]]))):
        raise ValueError('净片时间映射或原片已变化')
    return dict(media, original=original, timing=timing, seams=seams)


def _manual_atoms(track):
    if track['kind'] != 'edit' or not isinstance(track['clips'], list) or not track['clips']:
        raise ValueError('缺少手动切片')
    for clip in track['clips']:
        if clip['source'] != 'manual' or clip.get('seg_ids', []) != []:
            raise ValueError('不是纯手动轨道')
        yield _bounds(clip)


def manual_snapshot(task, track, note_of=None):
    """只从当前服务端编辑轨取原子剪点；说明单独保存，不向测量或模型传递。"""
    try:
        if (not _TASK_ID.fullmatch(task['id']) or not _TRACK_ID.fullmatch(track['id'])
                or task['active_track'] != track['id']):
            return None
        current, = [t for t in task['tracks'] if t['id'] == track['id']]
        if current is not track and list(_manual_atoms(current)) != list(_manual_atoms(track)):
            return None
        media = _manual_media(task, current)
        seams, duration = media['seams'], media['duration']
        limit = media['timing']['end'] if media['timing'] else duration + .001
        clips, notes = [], []
        last = 0
        for idx, (start, end) in enumerate(_manual_atoms(current), 1):
            i = bisect_right(seams, start)
            if start < last or start >= duration or end > limit or (i < len(seams) and seams[i] < end):
                return None
            clip = current['clips'][idx - 1]
            note = note_of(clip) if note_of is not None else (clip.get('description') or clip.get('reason') or '')
            if not isinstance(note, str):
                return None
            clips.append(dict(idx=idx, start=start, end=end))
            notes.append(note)
            last = end
        return dict(manual=True, task_id=task['id'], track_id=track['id'], **media, clips=clips, notes=notes)
    except (AttributeError, TypeError, KeyError, ValueError, OSError, OverflowError):
        return None


_MANUAL_BASIS = ('task_id', 'track_id', 'video', 'stamp', 'duration', 'original', 'timing', 'seams')


def selected_snapshot(task, track, note_of=None):
    """只认当前剪辑轨的实际范围。旧成员号和模型结论不是下一轮的输入。"""
    try:
        if (not _TASK_ID.fullmatch(task['id']) or not _TRACK_ID.fullmatch(track['id'])
                or track['kind'] != 'edit' or track['id'] != task['active_track']
                or not isinstance(track['clips'], list) or not track['clips']):
            return None
        live, = [t for t in task['tracks'] if t['id'] == track['id']]
        if live is not track and live != track:
            return None
        video, duration = task['video_path'], task['duration']
        if (not os.path.isfile(video) or type(duration) not in (int, float)
                or not math.isfinite(duration) or duration <= 0):
            return None
        stamp = _stamp(video)
        timing = scene_timing(task['_scene_timing'], duration) if '_scene_timing' in task else None
        prior = task.get('_scene_prep')
        seams = tuple(timing['seams'] if timing else (prior or {}).get('seams', ()))
        if prior and (prior['task_id'] != task['id'] or prior['video'] != video
                      or prior['stamp'] != stamp or tuple(prior['seams']) != seams):
            return None
        clips, notes, identity = [], [], []
        last = 0.
        for i, c in enumerate(track['clips'], 1):
            a, b = _bounds(c)
            if a < last or a >= duration or b > duration + .001:
                return None
            clips.append(dict(idx=i, start=a, end=b))
            notes.append(note_of(c) if note_of else '')
            identity.append((c.get('source'), tuple(c.get('seg_ids') or ())))
            last = b
        return dict(manual=True, selected=tuple(identity), task_id=task['id'], track_id=track['id'],
                    video=video, stamp=stamp, original=(video, stamp), duration=duration,
                    timing=timing, seams=seams, clips=clips, notes=notes)
    except (KeyError, IndexError, TypeError, ValueError, OSError, OverflowError, AttributeError):
        return None


def manual_current(task, track, prepared):
    """后台补注或编辑描述不改变原子片身份；任意剪点或媒体映射变化均使任务过期。"""
    try:
        if not isinstance(prepared, dict) or prepared.get('manual') is not True:
            return False
        if 'selected' in prepared:
            live = selected_snapshot(task, track)
            if not live or live['selected'] != prepared['selected']:
                return False
        else:
            live = manual_snapshot(task, track, note_of=lambda _: '')
        return (live is not None and all(live[k] == prepared[k] for k in _MANUAL_BASIS)
                and isinstance(prepared['clips'], list) and len(live['clips']) == len(prepared['clips'])
                and all(type(c['idx']) is int and c['idx'] == ref['idx'] and _bounds(c) == _bounds(ref)
                        for c, ref in zip(prepared['clips'], live['clips'])))
    except (TypeError, KeyError, ValueError, OverflowError):
        return False


class _ManualMeasurement(NamedTuple):
    """只在服务端生成，深拷贝仍可核对，工程或表单中的同名字段不能充当测量。"""
    basis: tuple
    rows: tuple


def _measurement(prepared):
    basis = tuple(prepared[k] for k in _MANUAL_BASIS) + (prepared.get('selected'),)
    rows = tuple((c['idx'], *_bounds(c), _check_physical(c['physical'])) for c in prepared['clips'])
    return _ManualMeasurement(basis, rows)


def _measured(prepared):
    proof = prepared.get('_measurement')
    return isinstance(proof, _ManualMeasurement) and proof == _measurement(prepared)


def measure_manual(prepared, cancel_event=None):
    """缓存只接收剪点。以原始编号、时码和媒体戳逐项复核，不复用轨上自报的标签。"""
    from ..manual_physics import measure_cached

    def verify():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError('手动切片测量已取消')
        orig, stamp = prepared['original']
        if _stamp(prepared['video']) != prepared['stamp'] or _stamp(orig) != stamp:
            raise ValueError('手动切片媒体已变化')

    if prepared.get('manual') is not True or not prepared['clips']:
        raise ValueError('缺少手动切片')
    verify()
    pieces = [{k: c[k] for k in ('idx', 'start', 'end')} for c in prepared['clips']]
    rows = measure_cached(prepared['video'], prepared['stamp'], pieces, seams=prepared['seams'],
                          cancel_event=cancel_event, **({'edited': True} if 'selected' in prepared else {}))
    verify()
    if not isinstance(rows, list) or len(rows) != len(prepared['clips']):
        raise ValueError('手动切片测量结果不完整')
    clips = []
    for idx, (ref, row) in enumerate(zip(prepared['clips'], rows), 1):
        start, end = _bounds(ref)
        if (not isinstance(row, dict) or not {'idx', 'start', 'end'} <= row.keys()
                or type(row['idx']) is not int or type(ref['idx']) is not int
                or not row['idx'] == ref['idx'] == idx or _bounds(row) != (start, end)):
            raise ValueError('测量结果与手动切片不符')
        clips.append(dict(idx=idx, start=start, end=end, physical=_check_physical(row.get('physical'))))
    result = {key: copy.deepcopy(prepared[key]) for key in _MANUAL_BASIS}
    result.update(manual=True, clips=clips, notes=list(prepared['notes']))
    if 'selected' in prepared:
        result['selected'] = prepared['selected']
    result['_measurement'] = _measurement(result)
    return result


def matches(task, track, prepared):
    """全轨逐一核对，不按原序号补回编辑过的切片，不以工程自报的来源代替测量。"""
    try:
        if isinstance(prepared, dict) and prepared.get('manual') is True:
            return manual_current(task, track, prepared) and _measured(prepared)
        if (not prepared or task.get('_scene_prep') != prepared or track['kind'] != 'edit'
                or task['id'] != prepared['task_id'] or track['id'] != prepared['track_id']
                or task['video_path'] != prepared['video'] or _stamp(task['video_path']) != prepared['stamp']
                or not track['clips'] or len(track['clips']) != len(prepared['clips'])):
            return False
        for c, ref in zip(track['clips'], prepared['clips']):
            if (c.get('source') != 'preprocess' or _bounds(c) != _bounds(ref)
                    or c['end'] > task['duration'] + .001 or c.get('seg_ids') != [ref['idx']]
                    or type(c['seg_ids'][0]) is not int or c.get('physical') != ref['physical']):
                return False
        return True
    except (TypeError, KeyError, ValueError, OSError, OverflowError):
        return False


def _manual_description(notes, description):
    # 用户原文按片保留，不能按行清洗多行笔记。模型回显已有行时只追加新内容。
    parts = list(dict.fromkeys(note for note in notes if note))
    seen = {line.strip() for note in parts for line in note.split('\n')}
    for line in description.split('\n'):
        key = line.strip()
        if key and key not in seen:
            parts.append(line)
            seen.add(key)
    return '\n'.join(parts)


def checked_edl(result, prepared):
    """模型后端返回后、渲染前再次核对原子片并集；从可信切片重算合并标签。"""
    from .scene_physics import combine

    clips = prepared['clips']
    manual = prepared.get('manual') is True
    if manual and (not _measured(prepared) or not isinstance(prepared.get('notes'), list)
                   or len(prepared['notes']) != len(clips) or any(not isinstance(n, str) for n in prepared['notes'])):
        raise ValueError('手动切片未测量或描述不完整')
    rows = result['edl']
    scenes, reviews = result['scenes'], result['reviews']
    if (not isinstance(rows, list) or not isinstance(scenes, list) or len(rows) > len(scenes)
            or not isinstance(reviews, list) or len(reviews) != len(clips)
            or any(type(r['idx']) is not int for r in reviews)
            or {r['idx'] for r in reviews} != {c['idx'] for c in clips}
            or not isinstance(result['summary'], str) or not isinstance(result['warnings'], list)
            or any(not isinstance(w, str) for w in result['warnings'])):
        raise ValueError('场景或逐片评估不完整')
    out = []
    last = 0
    for row in rows:
        ids = row['seg_ids']
        if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                or not last < ids[0] <= ids[-1] <= len(clips) or ids != list(range(ids[0], ids[-1] + 1))):
            raise ValueError('成员不是连续且不重复的预切片')
        group = clips[ids[0] - 1:ids[-1]]
        a, b = group[0]['start'], group[-1]['end']
        if (_bounds(row) != (a, b) or any(x['end'] != y['start'] for x, y in zip(group, group[1:]))
                or ((len(group) > 1 or 'selected' not in prepared)
                    and any(a < seam < b for seam in prepared['seams']))):
            raise ValueError('高光剪点越界或跨越接缝')
        scene = row['tags']['scene_type']
        if (row['source'] != 'scene' or scene not in SCENES or not isinstance(row['description'], str)
                or type(row['views']) is not int or row['views'] < 1):
            raise ValueError('场景信息无效')
        fixed = _check_physical(combine(group))
        if row['physical'] != fixed:
            raise ValueError('固定标签被修改')
        description = row['description']
        if manual:
            description = _manual_description((prepared['notes'][i - 1] for i in ids), description)
        out.append(dict(start=a, end=b, source='scene', title=scene, seg_ids=list(ids),
                        tags={'scene_type': scene}, description=description, views=row['views'],
                        grades=check_grades(row['grades'], complete=True), physical=fixed))
        if result.get('wemm_selection') == 'extended':
            out[-1]['main_id'] = checked_main_id(row)
        last = ids[-1]
    return out


def limit_selection(edl, *, target_clips=None, target_duration=None):
    """只从已完整校验（含适用的主片审核）的 EDL 取原序子列；None 不限制该项。

    全自动保留模型决定。手动上限不作配额，综合和完整性均须至少良好。
    先比综合（回看价值），再比完整性，按此档序逐档最大化可保留的整段数，
    不用多段低档换一段高档。同档在限时时先取短片，为后续留最多余量；
    其余平局沿用原序。一次排序 O(n log n)，不枚举组合，也不量化剪点。
    """
    if target_clips is None and target_duration is None:
        return list(edl)
    if target_clips is not None and (type(target_clips) not in (int, float)
                                     or not 1 <= target_clips <= 8 or int(target_clips) != target_clips):
        raise ValueError('片段数量须为 1 到 8 的整数')
    if target_duration is not None and (type(target_duration) not in (int, float)
                                        or not 10 <= target_duration <= 60):
        raise ValueError('总时长须为 10 到 60 秒')

    # 按 EDL 中十进制秒数精确记账，不按显示精度舍入或放宽上限。
    remaining = None if target_duration is None else Fraction(str(target_duration))
    ranked = []
    for i, clip in enumerate(edl):
        grades = clip['grades']
        overall, complete = LEVELS.index(grades['综合']), LEVELS.index(grades['完整性'])
        if min(overall, complete) < LEVELS.index('良好'):
            continue
        duration = 0
        if remaining is not None:
            start, end = _bounds(clip)
            duration = Fraction(str(end)) - Fraction(str(start))
        ranked.append((-overall, -complete, duration, i))

    selected = set()
    for _, _, duration, i in sorted(ranked):
        if remaining is not None:
            if duration > remaining:
                continue
            remaining -= duration
        selected.add(i)
        if len(selected) == target_clips or remaining == 0:
            break
    return [clip for i, clip in enumerate(edl) if i in selected]


def _time(t):
    minutes, ms = divmod(round(t * 1000), 60000)
    return f'{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}'


def header(clip, head, source, *, clock=False):
    start, end = _bounds(clip)
    if not clock:
        return ("<div class='ci-title'>片段信息</div>"
                f"<div class='ci-summary'><span>{escape(head)}</span>"
                f"<span class='ci-v'>{round(start, 3)}s - {round(end, 3)}s</span>"
                f"<span>{round(end - start, 3)}s</span><span>{escape(str(source))}</span></div>")
    times = f"{_time(start)} – {_time(end)}"
    return ("<div class='ci-title'>片段信息<span class='ci-origin'>"
            f"{escape(head)} · {escape(source)}</span></div>"
            f"<div class='ci-summary'><span class='ci-v'>{times}</span>"
            f"<span class='ci-duration'>{end-start:.2f} 秒</span></div>")


def _select(label, key, value, choices, empty, *, grade=False):
    # 选项完全取自程序词表；任何未知值回到空项，绝不暗选第一档。
    kind, attr = ('grade', 'grade') if grade else ('tag', 'field')
    if value not in choices:
        value = ''
    options = ''.join(f"<option value='{v}'" + (" selected='selected'" if value == v else '')
                      + f">{v or empty}</option>" for v in ('', *choices))
    return (f"<select class='ci-in ci-{kind}' data-{attr}='{key}' aria-label='{label}'>"
            f"{options}</select>")


def card_rows(clip, scene):
    scene_control = _select('场景', 'scene_type', scene, SCENES, '未分类')
    views, ids = clip.get('views'), clip.get('seg_ids') or []
    meta = [f'{views} 个画面'] if type(views) is int and views > 0 else []
    if len(ids) > 1:
        meta.append('成员 ' + '、'.join(f'#{i}' for i in ids if type(i) is int))
    details = f"<span class='ci-members'>{' · '.join(meta)}</span>" if meta else ''
    physical = clip.get('physical') or {}
    rows = []
    for key, label in PHYSICAL.items():
        value = physical.get(key)
        text = value if value in STRENGTH else '未测'
        rows.append(f"<tr class='ci-physical' data-physical='{key}'><th scope='row'>{label}</th>"
                    f"<td data-level='{text}'><span aria-hidden='true'></span>{text}</td></tr>")
    grades = clip.get('grades') or {}
    fields = []
    for key in GRADES:
        label = '内容完整性' if key == '完整性' else key
        control = _select(label, key, grades.get(key), LEVELS, '未评', grade=True)
        fields.append(f"<label><span>{label}</span>{control}</label>")
    return ("<tbody class='ci-scene'><tr class='ci-scene-row'><th scope='row'>场景</th>"
            f"<td>{scene_control}{details}</td></tr></tbody>"
            f"<tbody class='ci-physical-list'>{''.join(rows)}</tbody>"
            "<tbody><tr><td colspan='2'><div class='ci-grades'>"
            f"{''.join(fields)}</div></td></tr></tbody>")
