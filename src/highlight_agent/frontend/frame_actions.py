import copy
import json
from . import frame_tools
from .timeline_state import (
    _active,
    _cur_task,
    _mark_track_write,
    _matches_track,
    _new_edit_track,
    _range_clip,
    _replace_task,
    _set_selection,
    _switch_media,
)
from .timeline_view import _tracksel_upd


def on_frame_edit(ui, text, state, assess_cursor=None):
    """图钉、逐帧定位与复制轨道共用短写队列；原片、标注、待覆盖范围都由服务端校验。"""
    sequence = None

    def reply(**data):
        return {'frame_reply': json.dumps(dict(n=sequence, **data), ensure_ascii=False)}

    def unique_fields(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError
        return data

    def current():
        return (bool(task and task.get('video_path')) and _cur_task(state) is task
                and state.get('active_task') == req['task_id']
                and task['active_track'] == req['track_id'] and _matches_track(task, req, assess_cursor)
                and not state.get('_source', {}).get('expired') and not ui._busy(task))

    def commit_pins(pins, result, snap=None):
        updated = dict(task, tracks=[dict(t, frame_pins=pins) if t is act else t for t in task['tracks']])
        result['tl_html'] = ui._render_task(updated, state)[0]
        if not current():
            return reply(error='操作已过期。')
        if snap is not None:
            snap.update(task_id=task['id'], track_id=act['id'])
            result['undo_push'] = json.dumps(dict(nonce=ui.time.time_ns(), snap=snap))
        _mark_track_write(req, assess_cursor)
        result['tl_state'] = _replace_task(ui._edit_state(state), updated)
        return result

    try:
        req = json.loads(text, object_pairs_hook=unique_fields) if text and len(text) <= 1000000 else None
        if (not isinstance(req, dict) or type(req.get('n')) is not int
                or not 0 < req['n'] < 2**53):
            raise ValueError
        sequence = req['n']
        task = _cur_task(state)
        if not current():
            return reply(error='项目或轨道已变化，请重试。')
        act, op = _active(task), req['op']
        keys = set(req) - {'op', 'task_id', 'track_id', 'n'}
        after = dict(task)
        if op == 'copy' and keys == {'target', 'name'}:
            original, = [r for r in task['tracks'] if r['id'] == req['target']
                         and r['name'] == req['name'] and r['kind'] == 'edit']
            if len(task['tracks']) >= 256:
                return reply(error='轨道数量已达上限。')
            fresh = _new_edit_track(after, copy.deepcopy(original['clips']))
            _set_selection(fresh, copy.deepcopy(original))
            fresh['history_limit'] = max(len(fresh['clips']), original.get('history_limit', 0))
            after.update(tracks=[*task['tracks'], fresh], active_track=fresh['id'], compilation=None)
            history = ui._tracks_undo_msg(task, after)
        elif op == 'cut' and keys == {'pair', 'bounds'}:
            if req['bounds'] != [[c['start'], c['end']] for c in act['clips']]:
                return reply(error='剪点已变化，请重新选择图钉。')
            pieces, sel = frame_tools.cut(task, act, req['pair'], _range_clip)
            if act['kind'] == 'source':
                if len(task['tracks']) >= 256:
                    return reply(error='轨道数量已达上限。')
                fresh = _new_edit_track(after, pieces)
                after.update(active_track=fresh['id'], tracks=[*task['tracks'], fresh])
            else:
                fresh = dict(act, clips=pieces)
                after['tracks'] = [fresh if t is act else t for t in task['tracks']]
            fresh.update(sel=sel, selSet=[sel], history_limit=max(len(pieces), len(act['clips']),
                                                               act.get('history_limit', 0)))
            after['compilation'] = None
            history = ui._edl_undo_msg(after, act['clips'], act)
        elif op in ('move_pin', 'move_pin_history') and keys == {'from_at', 'to_at'}:
            return _move_frame_pin(op, task, req, assess_cursor, current, reply, commit_pins)
        elif op in ('pin', 'step', 'unpin', 'pin_history'):
            return _edit_frame_pin(op, keys, task, req, assess_cursor, current, reply, commit_pins)
        else:
            raise ValueError
        if not current():
            return reply(error='操作已过期。')
        _switch_media(task, after, copy_from=req.get('target') if op == 'copy' else None)
        html, movie = ui._render_task(after, state)
        if not current():
            return reply(error='操作已过期。')
        monitor = {'monitor': movie} if task.get('video_path') != after.get('video_path') else {}
        _mark_track_write(req, assess_cursor)
        latest = _replace_task(ui._edit_state(state), after)
        return dict(reply(ok=True), tl_state=latest, tl_html=html,
                    track_sel=_tracksel_upd(after), clip_info=ui._selected_info(after),
                    undo_push=history, **monitor, **ui._btns_upd(latest))
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError):
        return reply(error='帧位置或目标轨道不可用，请重新选择。')


def _move_frame_pin(op, task, req, assess_cursor, current, reply, commit_pins):
    replay = op == 'move_pin_history'
    start = frame_tools.locate(task, req['from_at'])
    end = frame_tools.locate(task, req['to_at'])
    if start != req['from_at'] or req['to_at'] > task['duration'] or (replay and end != req['to_at']):
        raise ValueError
    if not current():
        return reply(error='操作已过期。')
    pins = list(_active(task).get('frame_pins', []))
    missing = start not in pins
    if missing and not replay:
        return reply(error='图钉已变化，请重新选择。')
    if missing or end in pins:
        _mark_track_write(req, assess_cursor)
        return reply(ok=True, changed=False)
    # 按当前帧找槽位，不重排颜色，也不恢复其他轨后来改过的图钉。
    pins[pins.index(start)] = end
    snap = None if replay else dict(kind='pin_move', from_at=start, to_at=end)
    return commit_pins(pins, reply(ok=True, changed=True, moved_to=end), snap)


def _edit_frame_pin(op, keys, task, req, assess_cursor, current, reply, commit_pins):
    replay = op == 'pin_history'
    if replay:
        if (keys != {'time', 'index', 'present'} or type(req['present']) is not bool
                or type(req['index']) is not int or not 0 <= req['index'] < 4096):
            raise ValueError
        at = frame_tools.locate(task, req['time'])
        if at != req['time']:  # 历史只能命中原帧，不能吸附到邻帧。
            raise ValueError
        present = req['present']
    else:
        if keys != {'time', 'offset'} or (op != 'step' and req['offset'] != 0):
            raise ValueError
        at = frame_tools.locate(task, req['time'], req['offset'])
        present = op == 'pin'
    if not current():
        return reply(error='操作已过期。')
    pins = list(_active(task).get('frame_pins', []))
    if op == 'step' or (op == 'pin' and at in pins):
        return reply(at=at)
    # 回放只作用于请求命中的轨道；重复回包不重新排列颜色。
    if replay and (at in pins) == present:
        _mark_track_write(req, assess_cursor)
        return reply(ok=True, changed=False)
    if present:
        if len(pins) >= 4096:
            return reply(error='图钉数量已达上限。')
        index = req['index'] if replay else len(pins)
        pins.insert(min(index, len(pins)), at)
    else:
        index = pins.index(at)
        pins.pop(index)
    result = reply(ok=True, changed=True) if replay else reply(at=at)
    snap = None if replay else dict(kind='pin', at=at, index=index, added=present)
    return commit_pins(pins, result, snap)