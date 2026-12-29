import filecmp
import hashlib
import json
import os
import re
import sys
import gradio as gr
from .. import upload_cache
from .editor_sessions import _local_editor
from ..workspace_sessions import current_page, runs_dir
from ..agent import acceleration as accel, tools as T
from ..agent.local_models import WEMM
from .timeline_state import (
    Task,
    _active,
    _cur_task,
    _high_water,
    _input_path,
    _local_stamp,
    _mark_track_write,
    _matches_track,
    _new_edit_track,
    _replace_task,
    _source_track,
    _switch_media,
    _unique_track_name,
)
from ..clip_notes import _manual_note
from .timeline_view import _clip_info_reset, _monitor_path, _timeline_html, _tracksel_upd


def _thumb_cache_dir(ui, src):
    # 不同目录下同名、同大小的文件不一定是同一素材。
    identity = (os.path.normcase(os.path.realpath(src)), _local_stamp(src))
    tag = hashlib.sha256(os.fsencode(repr(identity))).hexdigest()
    return os.path.join(runs_dir(ui), "thumb_cache", tag)


def _proxy_echo(v, prep):
    if isinstance(v, dict):
        v = v.get("path") or v.get("name")
    proxy = (prep or {}).get("proxy")
    if not v or not proxy:
        return False
    try:
        return os.path.samefile(proxy, v) or (
            os.path.basename(v) == os.path.basename(proxy) and filecmp.cmp(proxy, v, shallow=False))
    except (OSError, TypeError, ValueError):
        return False


def _warm_enabled(ui):
    mac = sys.platform == "darwin" and os.environ.get("HIGHLIGHT_MAC_WARM") == "1"
    return ui.SCENE_LAB and (not ui._NATIVE_DESKTOP or ui._WIN_WARM or mac)


def _discard_wemm(ui, request: gr.Request = None):
    """只清预读和闲置实例；正在分析的任务仍由自己的取消事件管理。"""
    if request and ui.app.workspace_pages.other_open(request.session_hash):
        return
    if ui._warm_enabled():
        try:
            from ..agent.wemm_runtime import discard_wemm
            discard_wemm()
        except Exception:
            pass  # 可选加速不可阻塞换源、设备设置或退出。


def _prefetch_wemm(ui, label, model, path):
    if ui._warm_enabled() and ui.ROUTE_KEY.get(label) == "f" and model == WEMM and path:
        try:
            from .. import bootstrap, model_fetch, runtime_setup
            phase, _ = runtime_setup.snapshot()
            if phase in ('running', 'failed') or not os.path.isfile(path):
                return
            if ui._WIN_WARM and (accel.preference() == "cpu" or ui.native_ai_issue("wemm")):
                return
            # ai_state 非阻塞探测跨进程安装锁和 .installing；不能只看解释器和权重。
            state = bootstrap.ai_state()
            if (state in ('busy', 'incomplete') or (state == 'missing' and phase != 'idle')
                    or (phase == 'ready' and state != 'ready')):
                return
            from ..agent.wemm_runtime import prefetch_wemm
            if not model_fetch.guard.acquire(blocking=False):
                return
            try:
                if None not in model_fetch.active.values() and runtime_setup.snapshot()[0] == phase:
                    lora = vars(ui).get('_wemm_lora')
                    if lora is None:
                        prefetch_wemm()
                    else:
                        prefetch_wemm(lora)
            finally:
                model_fetch.guard.release()
        except Exception:
            pass


def _warm_route(ui, label, model, state):
    if ui.ROUTE_KEY.get(label) != "f" or model != WEMM:
        ui._discard_wemm()
    elif state and not state.get("_source", {}).get("expired"):
        ui._prefetch_wemm(label, model, (_cur_task(state) or {}).get("video_path"))


def _workspace(state):
    if state is None:
        state = {}
    state.setdefault("tasks", [])
    state.setdefault("active_task", None)
    state.setdefault("_source", {})["workspace"] = True
    return state


def _blank(ui, state, name):
    return Task(id=ui._new_task_id(state), name=name, video_path=None,
                tracks=[_source_track()]).to_dict()


def _source_value(task):
    path = _input_path(task)
    return path if _local_stamp(path) is not None else None


def _tab_view(ui, state):
    task = _cur_task(state)
    if task:
        original = _monitor_path(task)
        preview = task.get("_preview_cache")
        if (original and original != _input_path(task) and _local_stamp(original)
                and (not preview or preview[0] != original or not _local_stamp(preview[1]))):
            task["_preview_cache"] = (original, ui.monitor.move_resource_to_block_cache(original))
        timeline, monitor = ui._render_task(task, state)
    else:
        timeline = _timeline_html([], 0, preview=False, track="src")
        monitor = None
    video = _source_value(task)
    result = {"tl_state": state, "tl_html": timeline, "monitor": monitor,
              "video": video, "prep_state": None, "p_state": None, "agent_state": None,
              "track_sel": _tracksel_upd(task) if task else gr.update(choices=["默认"], value="默认"),
              "task_tabs": ui._task_tabs_html(state),
              "clip_info": ui._selected_info(task) if task else _clip_info_reset(),
              **ui._btns_upd(state)}
    if not video:
        result["vid_acc"] = gr.Accordion(label="视频源", open=True)
        # 另一个项目还在处理时，空页不能清掉原任务的取消入口。
        with ui._job_lock:
            if not ui._TASK_JOBS:
                result.update(p_run=gr.update(value=ui.p_run.value, interactive=True),
                              start_btn=gr.update(value=ui.start_btn.value, interactive=True),
                              assess_cfg_btn=gr.update(value=ui._ASSESS_LABEL, interactive=True))
    if task and task.get("video_path") and not (monitor and video):
        result["log"] = "⚠️ 当前项目素材缺失，请检查原视频或重新导入。"
    return result


def _pending_thumbs(source, remove=None):
    pending = source.get("thumb_target", [])
    if isinstance(pending, str):
        pending = [pending]
    if remove in pending:
        pending.remove(remove)
    source["thumb_target"] = pending
    return pending


def _update_source(ui, state, task, video, media):
    # 换源分配新 ID，使旧的剪点、历史、缩略图和迟到的桥消息自然失效。
    if task and not task.get("video_path"):
        replacement = dict(task)
    else:
        replacement = _blank(ui, state, task["name"] if task else "项目1")
    if not task or task.get("_implicit"):
        replacement["_implicit"] = True
    if video:
        replacement.update(video_path=video, input_path=video, duration=media["duration"],
                           fps=media["fps"] or 25.0, _input_stamp=_local_stamp(video))
        if media.get("preview"):
            replacement["_preview_cache"] = (video, media["preview"])
    tid = replacement["id"]
    source = state["_source"]
    if task:
        state["tasks"] = [replacement if t["id"] == task["id"] else t for t in state["tasks"]]
        _pending_thumbs(source, task["id"])
    else:
        state["tasks"] = [replacement]
    state["active_task"] = tid
    if video:
        _pending_thumbs(source).append(tid)


def _import_video(ui, video, previous, route_label, model, transfer=None):
    task = transfer.task if transfer else _cur_task(previous)
    if transfer and not transfer.current(ui, previous):
        return {"tl_html": gr.skip()}
    source = (previous or {}).get("_source", {})
    if source.get("expired"):
        return {"tl_html": gr.skip()}
    if ui._busy(task):
        return {"video": _source_value(task), "log": "⚠️ 当前项目正在处理，不能更换视频。"}
    media = None
    if video:
        stamp = _local_stamp(video)
        if stamp is None:
            return {"video": _source_value(task), "log": "⚠️ 找不到导入的视频。"}
        if video == _input_path(task) and stamp == task.get("_input_stamp", stamp):
            return {"tl_html": gr.skip()}
        if not ui._TASK_JOBS:
            ui._prefetch_wemm(route_label, model, video)
        try:
            media = T.probe_video(video)
            if re.fullmatch("[a-f0-9]{64}", os.path.basename(os.path.dirname(video))):
                # 浏览器不支持的编码由 Gradio 转换。只记录最终预览，不改变原片身份。
                media["preview"] = ui.monitor.move_resource_to_block_cache(ui.monitor.postprocess(video).path)
            if not media["duration"] > 0 or media.get("width", 1) is None or _local_stamp(video) != stamp:
                raise ValueError
        except Exception:
            return {"video": _source_value(_cur_task(previous)), "log": "⚠️ 无法读取视频，请检查文件。"}
    with ui._job_lock:
        if source.get("expired") or (transfer and not transfer.current(ui, previous)):
            return {"tl_html": gr.skip()}
        if transfer and video and _local_stamp(video) != transfer.stamp:
            return {"log": "⚠️ 素材已变化，请重新导入。"}
        if _cur_task(previous) is not task or ui._busy(task):
            return {"video": _source_value(_cur_task(previous)), "log": "⚠️ 项目已变化，请重新导入。"}
        state = _workspace(previous)
        if not video and (not task or (task.get("_implicit") and len(state["tasks"]) == 1)):
            # 无标签直接上传的单片保持原有清空行为；显式新建或并列的标签则保留空页。
            source["expired"] = True
            state = None
        else:
            _update_source(ui, state, task, video, media)
    if not video and not any(t.get("video_path") for t in (state or {}).get("tasks", [])):
        ui._discard_wemm()
    result = _tab_view(ui, state)
    if not transfer:
        result.pop("video")  # legacy non-web calls supply their own File value
    return result


def on_video_change(ui, v, prep_st=None, previous=None, route_label=None, model=None,
                    request: gr.Request = None):
    page = current_page()
    if page is None and request is not None:
        yield {ui.video: _source_value(_cur_task(previous))}
        return
    if page is not None:
        transfer = upload_cache.claim(ui, page, request, v, previous)
        if not transfer:
            yield {ui.tl_html: gr.skip()}
            return
        updates = _import_video(ui, transfer.path, previous, route_label, model, transfer)
        yield {ui.outs[k]: value for k, value in updates.items()}
        return
    if isinstance(v, dict):
        v = v.get("path") or v.get("name")
    if isinstance(v, str):
        v = str(v)
    task = _cur_task(previous)
    if (not task or (prep_st or {}).get("task_id") == task["id"]) and _proxy_echo(v, prep_st):
        yield {ui.tl_html: gr.skip()}
        return
    updates = _import_video(ui, v, previous, route_label, model)
    yield {ui.outs[k]: value for k, value in updates.items()}


def clear_source(ui, command, state, request):
    page = current_page()
    if page is None and request is None:
        if command and command == (state or {}).get("active_task"):
            return next(ui.on_video_change(None, None, state))
        return {ui.tl_state: gr.skip()}
    try:
        if (not page or not page.issued or not _local_editor(request) or request.session_hash != page.session
                or not isinstance(command, str) or len(command) > 128):
            raise ValueError
        payload = json.loads(command)
        if not isinstance(payload, list) or len(payload) != 2 or not payload[0]:
            raise ValueError
        with ui._job_lock:
            transfer = upload_cache.reserve(ui, page, *payload)
        updates = _import_video(ui, None, state, None, None, transfer)
        return {ui.outs[k]: value for k, value in updates.items()}
    except ValueError:
        return {ui.video: _source_value(_cur_task(state))}


def _upload_thumbnails(ui, state):
    """异步抽帧只补发起页，不能用抽帧前的工作区快照覆盖新编辑。"""
    source = (state or {}).get("_source", {})
    with ui._job_lock:
        if not source.get("thumb_target") or source.get("expired"):
            return gr.skip()
        target = _pending_thumbs(source).pop(0)
    task = next((t for t in state["tasks"] if t["id"] == target), None)
    video = _input_path(task)
    stamp = _local_stamp(video)
    if not task or not stamp or task["video_path"] != video or task.get("thumbs"):
        return gr.skip()
    source["uploading"] = True
    try:
        thumbs = ui._ensure_thumb_strip(video, ui._thumb_cache_dir(video), n=30)
        task = next((t for t in state["tasks"] if t["id"] == target), None)
        if (thumbs and not source.get("expired") and task and stamp == _local_stamp(video)
                and task["video_path"] == video and not task.get("thumbs")):
            task["thumbs"] = thumbs
            if state["active_task"] == target:
                html = ui._render_task(task, state)[0]
                if not source.get("expired") and _cur_task(state) is task:
                    return html
        return gr.skip()
    finally:
        source.pop("uploading", None)


def _reject_track_change(task, requested=None):
    # 回填权威选项，但相同值的回声不能再次写回，也不打断监视器播放。
    corrected = (_tracksel_upd(task) if requested != _active(task)["name"]
                 else gr.update())
    return {"tl_state": gr.update(), "tl_html": gr.update(), "track_sel": corrected}


def on_add_track(ui, state, owner=None):
    task = _cur_task(state)
    if task and (not task.get("video_path") or owner not in (None, task["id"]) or len(task["tracks"]) >= 256):
        return {"tl_state": gr.skip()}
    if ui._busy(task):
        return _reject_track_change(task)
    if not task:
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "track_sel": gr.update(), "clip_info": gr.update(),
                "monitor": gr.update(), "render_btn": gr.update()}
    state = ui._edit_state(state)
    task = dict(task)
    before = dict(task)
    tracks = [dict(t) for t in task["tracks"]]
    new_tr = _new_edit_track(task, [])
    tracks.append(new_tr)
    task.update({"tracks": tracks, "active_track": tracks[-1]["id"]})
    _switch_media(before, task)
    state = _replace_task(state, task)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon, "clip_info": ui._selected_info(task),
            "undo_push": ui._tracks_undo_msg(before, task),
            **ui._btns_upd(state)}


def on_task_switch(ui, task_id, state):
    task_id = str(task_id)
    with ui._job_lock:
        if not state or state.get("_source", {}).get("expired"):
            return {"tl_state": gr.skip()}
        if task_id.startswith("sync|"):
            if state.get("active_task") == task_id[5:]:
                return {"video": _source_value(_cur_task(state)), "agent_state": None,
                        "prep_state": None, "p_state": None}
            return {"tl_state": gr.skip()}
        task_id = task_id.split("|", 1)[0]
        if not any(t["id"] == task_id for t in state.get("tasks", [])):
            return {"tl_state": gr.skip()}
        state = _workspace(state)
        state["active_task"] = task_id
    return _tab_view(ui, state)


def on_track_sel(ui, sel, state, owner=None):
    task = _cur_task(state)
    if ui._busy(task) or (task and owner not in (None, task["id"])):
        return _reject_track_change(task, sel)
    if not task:
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "monitor": gr.update(), "clip_info": gr.update(),
                "track_sel": gr.update(), "render_btn": gr.update()}
    state = ui._edit_state(state)
    task = dict(task)
    for t in task["tracks"]:
        if t["name"] == str(sel):
            task["active_track"] = t["id"]
            _switch_media(_cur_task(state), task)
            break
    state = _replace_task(state, task)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "monitor": mon, "clip_info": ui._selected_info(task),
            "track_sel": _tracksel_upd(task),
            **ui._btns_upd(state)}


def on_del_track(ui, name, state, owner=None):
    fields = str(name).split("|")
    name = fields[0]
    target = fields[2] if len(fields) == 3 else None
    noop = {k: gr.update() for k in ("tl_state", "tl_html", "track_sel",
                                     "monitor", "render_btn", "clip_info")}
    task = _cur_task(state)
    name = str(name or "").strip()
    if ui._busy(task):
        return _reject_track_change(task)
    if not task or owner not in (None, task["id"]) or not name or name == "默认":
        return noop
    state = ui._edit_state(state)
    task = dict(task)
    before = dict(task)
    tracks = [t for t in task["tracks"] if t["kind"] != "edit" or t["name"] != name
              or (target is not None and t["id"] != target)]
    if len(tracks) == len(task["tracks"]):
        return noop
    task["track_seq"] = _high_water(task["tracks"], "t", task.get("track_seq", 0))
    task["tracks"] = tracks
    if task.get("active_track") not in [t["id"] for t in tracks]:
        task["active_track"] = "source"
        _switch_media(before, task)
    state = _replace_task(state, task)
    task = _cur_task(state)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            "undo_push": ui._tracks_undo_msg(before, task),
            **ui._btns_upd(state),
            "clip_info": ui._selected_info(task)}


def _same_track_content(live, expected):
    # 只忽略选区、自动补测和由它生成的属性行；手写描述、标签、来源及剪点都参与比较。
    def content(c):
        return ({k: v for k, v in c.items() if k not in ('physical', 'reason', 'description')},
                _manual_note(c))

    return (live['id'] == expected['id'] and live['kind'] == expected['kind'] == 'edit'
            and live.get('frame_pins', []) == expected.get('frame_pins', [])
            and len(live['clips']) == len(expected['clips'])
            and all(content(c) == content(ref) for c, ref in zip(live['clips'], expected['clips'])))


def _replay_track_change(task, data, cursor):
    from ..agent.project_state import _track_number, _tracks

    fields = {'task_id', 'track_id', 'n', 'changed_id', 'active_track', 'tracks'}
    if (type(data) is not dict or not fields <= data.keys() <= fields | {'removed', 'destination'}
            or type(data['n']) is not int or not 0 < data['n'] < 2**53):
        return None
    changed, active, owner = data['changed_id'], data['active_track'], data['track_id']
    live = list(task['tracks'])
    high = _high_water(live, 't', task.get('track_seq', 0))
    if (not 0 < _track_number(changed) <= high or not _matches_track(task, data, cursor)
            or (cursor and data['n'] <= cursor.get((task['id'], changed), 0))):
        return None
    lengths = {k:v['duration'] for k,v in task.get('_track_media', {}).items()}
    tracks = _tracks(data['tracks'], active, task['duration'], bridge=True, lengths=lengths, delta=changed)
    ids = [t['id'] for t in tracks]
    if any(_track_number(tid) > high for tid in ids):
        return None
    present = next((t for t in live if t['id'] == changed), None)
    if bool(present) == (changed in ids):
        return None  # 过期或重复，绝不整表回填。
    if present:
        if owner not in (changed, active) or 'removed' not in data:
            return None
        expected = _tracks([tracks[0], data['removed']], changed, task['duration'], bridge=True, lengths=lengths)[1]
        if not _same_track_content(present, expected):
            return None  # 另一轨的旧删除重做不能删掉已继续编辑的轨道。
        # 仅撤销建轨时允许原活动轨已被删除。两端必须同意反向栈的落点；
        # 在途恢复或删除了原活动轨，不能按另一套归属提交。
        destination = data.get('destination', active)
        if owner == changed and not any(t['id'] == active for t in live):
            active = 'source'
        if destination != active:
            return None
        live.remove(present)
    else:
        if ('removed' in data or 'destination' in data or len(live) >= 256
                or owner not in ids or active not in (changed, owner)):
            return None
        pos = ids.index(changed)
        restored = tracks[pos]
        if any(t['name'] == restored['name'] for t in live):
            restored['name'] = _unique_track_name(live)
        # 只参考仍然存在的前驱；旧快照下标可能已经因别轨增删而移动。
        prior = set(ids[:pos])
        index = max(i for i, t in enumerate(live) if t['id'] in prior) + 1
        live.insert(index, restored)
    if not any(t['id'] == active for t in live):
        return None
    return _switch_media(task, dict(task, tracks=live, active_track=active, track_seq=high, compilation=None))


def on_tl_tracks_sync(ui, text, state, assess_cursor=None):
    """只合入一个经验证的增删差量，保留所有其他轨及其选区、图钉和标注。"""
    from ..agent.project_state import _unique_object

    noop = {"tl_state": gr.update(), "tl_html": gr.update()}
    task = _cur_task(state)
    if ui._busy(task):
        return _reject_track_change(task)
    if not task or not task.get("video_path") or state.get('_source', {}).get('expired'):
        return noop
    try:
        data = json.loads(text, object_pairs_hook=_unique_object)
        updated = _replay_track_change(task, data, assess_cursor)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return noop
    if not updated:
        return noop
    tl_html, mon = ui._render_task(updated, state)
    if _cur_task(state) is not task or ui._busy(task) or state.get('_source', {}).get('expired'):
        return noop
    _mark_track_write(data, assess_cursor)
    _mark_track_write(dict(data, track_id=data['changed_id']), assess_cursor)
    state = _replace_task(ui._edit_state(state), updated)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(updated), "clip_info": ui._selected_info(updated),
            "monitor": mon, **ui._btns_upd(state)}


def on_del_task(ui, task_id, state):
    task_id = str(task_id).split("|")[0]
    with ui._job_lock:
        if not state or state.get("_source", {}).get("expired"):
            return {"tl_state": gr.skip()}
        tasks = [t for t in state["tasks"] if t["id"] != task_id]
        if len(tasks) == len(state["tasks"]):
            return {"tl_state": gr.skip()}
        state = _workspace(state)
        source = state["_source"]
        ev = ui._TASK_JOBS.get(task_id)
        if ev is not None and ev.source is source:
            ui.job_cancel(task_id)  # 释放锁只能由运行中的任务在 finally 完成。
        _pending_thumbs(source, task_id)
        state["task_seq"] = _high_water(state["tasks"], "task", state.get("task_seq", 0))
        state["tasks"] = tasks
        if state.get("active_task") != task_id:
            return {"tl_state": state, "task_tabs": ui._task_tabs_html(state)}
        state["active_task"] = tasks[0]["id"] if tasks else None
    if not tasks and ui._WIN_WARM:
        ui._discard_wemm()
    return _tab_view(ui, state)


def add_project(ui, _, state, video=None):
    with ui._job_lock:
        if (state or {}).get("_source", {}).get("expired"):
            return {"tl_state": gr.skip()}
        state = _workspace(state)
        tasks = state["tasks"]
        nums = [int(m[1]) for task in tasks if (m := re.fullmatch(r"项目(\d+)", task["name"]))]
        new_task = _blank(ui, state, f"项目{max(nums, default=0) + 1}")
        state["tasks"] = tasks + [new_task]
        state["active_task"] = new_task["id"]
    return _tab_view(ui, state)


def on_task_rename(ui, text, state):
    noop = {k: gr.update() for k in ("tl_state", "task_tabs")}
    try:
        payload = json.loads(text)
        tid = str(payload["id"])
        name = str(payload["name"]).strip()
    except (TypeError, json.JSONDecodeError, KeyError):
        return noop
    if not name or not state or not state.get("tasks"):
        return noop
    state = ui._edit_state(state)
    for t in state["tasks"]:
        if t["id"] == tid:
            t["name"] = name[:20]
    return {"tl_state": state, "task_tabs": ui._task_tabs_html(state)}
