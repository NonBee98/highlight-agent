import json
import math
import os
import gradio as gr
from ..advanced import scene_ui
from ..agent import tools as T
from .timeline_state import (
    Clip,
    Task,
    _active,
    _cur_task,
    _input_path,
    _mark_track_write,
    _matches_track,
    _new_edit_track,
    _norm_clips,
    _park_media,
    _replace_task,
    _replay_recut,
    _set_selection,
    _source_track,
)
from .timeline_view import _tracksel_upd


def _tl_update(ui, edl, clips, src, run_dir=None, kept_pts=None,
               compilation=None, frames_dir=None, state=None,
               default_source="ai", target_task_id=None, target_track_id=None,
               strict_target=False, scene_prep=None, overwrite_track=False, global_description=None):
    duration, fps, kept_pts, thumbs = _timeline_media(ui,
        state, target_task_id, scene_prep, edl, src, run_dir, kept_pts, frames_dir)
    edl = _norm_clips(edl, default_source=default_source)
    history = {}
    if strict_target or (state and state.get("tasks")):
        # 长任务提交前必须保留独立候选，不能提前改掉资源锁持有者核对的原轨。
        state = dict(state or {})
        # target_task_id（异步落点锁）：结果写进指定标签，不改激活态，
        task = None
        if target_task_id:
            task = next((t for t in state.get("tasks", [])
                         if t.get("id") == target_task_id), None)
        # 探测和缩略图都可能耗时。严格落点在最后一次耗时操作后检查，不回退到当前轨。
        if target_task_id and not task:
            raise RuntimeError("原项目已失效，未写入处理结果")
        if strict_target and (not task or not any(
                t["id"] == target_track_id for t in task["tracks"])):
            raise RuntimeError("原项目或轨道已失效，未写入处理结果")
        if scene_prep is not None and (not task or task["active_track"] != target_track_id
                                       or not scene_ui.matches(task, _active(task), scene_prep)):
            raise ValueError(scene_ui.PREP_REQUIRED)
        original_task = task or _cur_task(state)
        task = dict(original_task)
        if "input_path" in task and (not src or src not in (task["video_path"], _input_path(task))):
            raise RuntimeError("项目素材已变化，未写入处理结果")
        if global_description is not None:
            task['global_description'] = global_description
        elif task.get('video_path') != src:
            task.pop('global_description', None)
        tracks = [dict(t) for t in task["tracks"]]
        if target_track_id in [t.get("id") for t in tracks]:
            task["active_track"] = target_track_id
        act = _active({**task, "tracks": tracks})  # 必须取拷贝轨道的引用
        if edl and scene_prep is not None and overwrite_track is not True:
            before = dict(task)
            result_track = _new_edit_track(task, edl)
            _set_selection(result_track, {} if global_description else {"sel": 0, "selSet": [0]})
            result_track["history_limit"] = len(edl)
            tracks.append(result_track)
            task.update(tracks=tracks, active_track=result_track["id"], compilation=None)
            history["undo_push"] = ui._tracks_undo_msg(before, task)
        elif edl:
            previous = act
            if act["kind"] == "source":
                act = _new_edit_track(task, edl)
                tracks.append(act)
            else:
                act = dict(act, clips=edl)
                _set_selection(act, {"sel": 0} if scene_prep and edl and not global_description else {})
                tracks = [act if t["id"] == act["id"] else t for t in tracks]
            task["active_track"] = act["id"]
            if previous["clips"] != edl or (task.get("kept_pts") or []) != kept_pts:
                history["undo_push"] = ui._edl_undo_msg(
                    task, previous["clips"], previous,
                    kept_pts=(task.get("kept_pts") or []) if (task.get("kept_pts") or []) != kept_pts else None)
                act["history_limit"] = max(previous.get("history_limit", 0), len(previous["clips"]), len(edl))
                task["compilation"] = None
        task.update({"tracks": tracks, "duration": duration, "fps": fps,
                     "kept_pts": kept_pts, "thumbs": thumbs,
                     "video_path": src})
        if compilation:
            task["compilation"] = compilation
        if clips is not None:
            task["clips"] = clips
        if task['active_track'] != original_task['active_track'] or global_description is not None:
            _park_media(original_task, task)
        state = _replace_task(state, task)
    else:
        state = dict(state or {})
        task = Task(id=ui._new_task_id(state), name="项目1", video_path=src, input_path=src,
                    tracks=[_source_track()], duration=duration, fps=fps,
                    kept_pts=kept_pts, thumbs=thumbs, compilation=compilation,
                    run_dir=run_dir, clips=clips or []).to_dict()
        if edl:
            act = _new_edit_track(task, edl)
            task["tracks"].append(act)
            task["active_track"] = act["id"]
        state.update(tasks=[task], active_task=task["id"])
    task = _cur_task(state)
    tl_html, _mon = ui._render_task(task, state)
    return {**history, "tl_html": tl_html, "tl_state": state, "clip_info": ui._selected_info(task),
            "track_sel": _tracksel_upd(task),
            "task_tabs": ui._task_tabs_html(state)}


def _timeline_media(ui, state, target_task_id, scene_prep, edl, src, run_dir, kept_pts, frames_dir):
    thumbs = []
    if scene_prep is not None:
        # 净片从预处理至高级处理未改变，复用原时间基和缩略图，避免再次探测和取整。
        target = next(t for t in state["tasks"] if t["id"] == target_task_id)
        duration, fps = target["duration"], target["fps"]
        thumbs = target.get("thumbs") or []
        kept_pts = target.get("kept_pts")
    else:
        try:
            p = T.probe_video(src)
            duration, fps = p["duration"], p["fps"] or 25.0
        except Exception:
            duration = max([c["end"] for c in edl], default=0.0)
            fps = 25.0
    kept_pts = list(kept_pts or [])
    if kept_pts and frames_dir:
        thumbs = [(round(t, 3), os.path.join(frames_dir, f"f_{i + 1:05d}.jpg"))
                  for i, t in enumerate(kept_pts)
                  if os.path.exists(os.path.join(frames_dir,
                                                 f"f_{i + 1:05d}.jpg"))]
    if not thumbs and scene_prep is None:
        thumbs = ui._ensure_thumb_strip(src, run_dir)
    return duration, fps, kept_pts, thumbs


def _edit_matches(task, payload, cursor):
    if (not _matches_track(task, payload, cursor)
            or ('n' in payload and (type(payload['n']) is not int or not 0 < payload['n'] < 2**53))):
        return False
    if 'base' not in payload:
        return True
    base = payload['base']
    return (base == [[c['start'], c['end']] for c in _active(task)['clips']]
            and all(type(t) in (int, float) for pair in base for t in pair))


def on_kf_edit(ui, text, state, assess_cursor=None):
    task = _cur_task(state)
    if not task or ui._busy(task):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update()}
    dur = task.get("duration") or 0.0
    fps = task.get("fps") or 25.0
    request = {}
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            request = payload
            if not _edit_matches(task, payload, assess_cursor):
                return {"tl_state": gr.update(), "tl_html": gr.update()}
            payload = payload.get("kf")
        elif "input_path" in task:
            return {"tl_state": gr.skip(), "tl_html": gr.skip()}
        pts = [float(x) for x in payload]
    except (TypeError, json.JSONDecodeError, ValueError):
        return {"clip_info": gr.update(value="⚠️ 关键帧数据无效，已忽略",
                                       visible=True)}
    pts = sorted(p for p in {round(p, 3) for p in pts} if 0 <= p <= dur)
    if len(pts) < 2:
        return {"clip_info": gr.update(
            value="⚠️ 关键帧至少保留 2 个，已忽略本次删除", visible=True)}
    state = ui._edit_state(state)
    task = dict(task)
    _mark_track_write(request, assess_cursor)
    task["kept_pts"] = pts
    _park_media(_cur_task(state), task)
    act = _active(task)
    if act["kind"] == "edit":
        tracks = [dict(t) for t in task["tracks"]]
        for t in tracks:
            if t["id"] == act["id"]:
                t["clips"] = ui._snap_edl_to_bounds(t["clips"], pts + [dur],
                                                 dur, fps)
        task["tracks"] = tracks
    state = _replace_task(state, task)
    tl_html, _mon = ui._render_task(task, state)
    act = _active(task)
    return {"tl_state": state, "tl_html": tl_html}


def _history_clips(data, duration, limit):
    """历史来自已有时间轴，不用当前 AI 片段按序号补字段、舍入或吸附边界。"""
    if not isinstance(data, list) or len(data) > limit:
        raise ValueError("非法历史长度")
    last = 0.
    for c in data:
        if not isinstance(c, dict) or not c.keys() <= Clip.__dataclass_fields__.keys():
            raise ValueError("非法切片字段")
        a, b = c["start"], c["end"]
        if (type(a) not in (float, int) or type(b) not in (float, int)
                or not last <= a < b <= duration + .001):
            raise ValueError("非法切片边界")
        if any(c.get(k) is not None and not isinstance(c[k], str)
               for k in ("title", "description", "reason", "source")):
            raise ValueError("非法切片信息")
        if (not isinstance(c.get("tags", {}), dict) or not isinstance(c.get("seg_ids", []), list)
                or not isinstance(c.get("scores", {}) or {}, dict)):
            raise ValueError("非法切片标签")
        scene_ui.check_annotations(c)
        if 'auto_lines' in c:
            from ..agent.project_state import checked_line_ids
            checked_line_ids(c['auto_lines'])
        last = b
    return data


def on_tl_sync(ui, text, state, assess_cursor=None):
    task = _cur_task(state)
    if not task or ui._busy(task):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update(), "render_btn": gr.update()}
    dur = task.get("duration") or 0.0
    act = _active(task)
    try:
        payload = json.loads(text)
        if not isinstance(payload, dict) or not _edit_matches(task, payload, assess_cursor):
            return {"tl_state": gr.update(), "tl_html": gr.update()}
        if payload.get('kind') == 'recut':
            rebuilt = _replay_recut(task, payload)
            html, monitor = ui._render_task(rebuilt, state)
            if (not monitor or _cur_task(state) is not task or ui._busy(task)
                    or state.get('_source', {}).get('expired')):
                raise ValueError('重切回放已过期')
            info = ui._selected_info(rebuilt)
            _mark_track_write(payload, assess_cursor)
            state = _replace_task(ui._edit_state(state), rebuilt)
            return {'tl_state': state, 'tl_html': html, 'monitor': monitor,
                    'clip_info': info, **ui._btns_upd(state)}
        new_edl = _history_clips(payload["edl"], dur, max(500, act.get("history_limit", 0)))
        if type(payload.get('restore_kf', True)) is not bool:
            raise ValueError("非法关键帧操作")
        pts = payload.get("kf", task.get("kept_pts") or [])
        if not isinstance(pts, list) or not all(type(p) in (int, float) and math.isfinite(p)
                                               and 0 <= p <= dur + .001 for p in pts):
            raise ValueError("非法关键帧")
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"tl_state": gr.skip(), "tl_html": gr.skip(),
                "clip_info": gr.update(value="⚠️ 撤销数据无效，已忽略", visible=True)}
    state = ui._edit_state(state)
    task = dict(task, kept_pts=pts) if payload.get("restore_kf", True) else dict(task)
    if payload.get("restore_kf", True):
        _park_media(_cur_task(state), task)
    if act["kind"] == "edit":
        tracks = [dict(t) for t in task["tracks"]]
        for t in tracks:
            if t["id"] == act["id"]:
                t["clips"] = new_edl
                _set_selection(t, payload)
        task["tracks"] = tracks
        # 仅撤销/重做描述和评分不改变媒体，不能让已有成片失效。
        if task.get("compilation") and (len(new_edl) != len(act["clips"]) or any(
                (a["start"], a["end"]) != (b["start"], b["end"])
                for a, b in zip(new_edl, act["clips"]))):
            task["compilation"] = None
    _mark_track_write(payload, assess_cursor)
    state = _replace_task(state, task)
    tl_html, _mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "clip_info": ui._selected_info(task),
            **ui._btns_upd(state)}


def on_tl_edit(ui, text, state, assess_cursor=None):
    task = _cur_task(state)
    if not task or ui._busy(task):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update(), "track_sel": gr.update(),
                "render_btn": gr.update(), "export_btn": gr.update()}
    dur = task.get("duration") or 0.0
    act = _active(task)
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        payload = None
    if isinstance(payload, dict):
        if not _edit_matches(task, payload, assess_cursor):
            return {"tl_state": gr.update(), "tl_html": gr.update()}
        text = json.dumps(payload.get("edl"), ensure_ascii=False)
    else:
        if "input_path" in task:
            return {"tl_state": gr.skip(), "tl_html": gr.skip()}
        payload = {}
    new = ui._sanitize_user_edl(text, dur, act["clips"], fps=task.get("fps", 25.0))
    if new is None:
        return {"clip_info": "⚠️ 时间轴数据无效，已忽略本次编辑",
                "tl_state": gr.skip(), "render_btn": gr.update(),
                "export_btn": gr.update()}

    sel_new = -1
    if len(new) > len(act["clips"]):
        old_keys = {(c["start"], c["end"]) for c in act["clips"]}
        for j, c in enumerate(new):
            if (c["start"], c["end"]) not in old_keys:
                sel_new = j
                break
    state = ui._edit_state(state)
    task = dict(task)
    tracks = [dict(t) for t in task["tracks"]]
    if act["kind"] == "source":
        if not new or len(tracks) >= 256:
            return {"tl_state": gr.update(), "tl_html": gr.update(),
                    "clip_info": gr.update(), "track_sel": gr.update(),
                    "render_btn": gr.update(), "export_btn": gr.update()}
        new_track = _new_edit_track(task, new)
        _set_selection(new_track, {"sel": sel_new, **payload})
        tracks.append(new_track)
        _mark_track_write(payload, assess_cursor)
        task.update({"tracks": tracks,
                     "active_track": tracks[-1]["id"]})
        _park_media(_cur_task(state), task)
        state = _replace_task(state, task)
        tl_html, _ = ui._render_task(task, state)
        return {"tl_state": state, "tl_html": tl_html,
                "track_sel": _tracksel_upd(task),
                "clip_info": ui._selected_info(task),
                "undo_push": ui._edl_undo_msg(task, []), **ui._btns_upd(state)}
    for t in tracks:
        if t["id"] == act["id"]:
            if new != t["clips"]:
                t["undo_stack"] = t.get("undo_stack", [])[-49:] + [
                    json.dumps(t["clips"], ensure_ascii=False)]
            t["clips"] = new
            _set_selection(t, {"sel": sel_new, **payload})
    task["tracks"] = tracks
    if task.get("compilation"):
        task["compilation"] = None
    _mark_track_write(payload, assess_cursor)
    state = _replace_task(state, task)
    tl_html, _ = ui._render_task(task, state)
    # 回执和时间轴可分批到达。只在本次编辑的 HTML 上标识序号，不写入工程或历史。
    if 'n' in payload:
        tl_html = tl_html.replace('data-render=', f"data-edit-n='{payload['n']}' data-render=", 1)
    return {"tl_state": state, "tl_html": tl_html,
            "clip_info": ui._selected_info(task), **ui._btns_upd(state)}


def on_tl_click(ui, idx, state):
    task = _cur_task(state)
    if not task:
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    try:
        payload = json.loads(idx) if isinstance(idx, str) else idx
        if not isinstance(payload, dict):
            payload = {"idx": payload}
        i = int(payload["idx"])
    except (TypeError, ValueError, KeyError):
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    if not _matches_track(task, payload):
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    if i == -99:   # 前端警告桥：添加切片无空隙（不改选中态）
        return {"tl_state": gr.update(),
                "clip_info": gr.update(value="⚠️ 当前位置已被切片占满",
                                       visible=True)}
    state = ui._edit_state(state)
    task = dict(task)
    task["tracks"] = [dict(t) for t in task["tracks"]]
    _set_selection(_active(task), {**payload, "sel": i})
    return {"tl_state": _replace_task(state, task), "clip_info": ui._selected_info(task)}