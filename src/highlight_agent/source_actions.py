import filecmp
import json
import os
import gradio as gr
from . import scene_ui
from .agent import acceleration as accel, tools as T
from .agent.local_models import WEMM
from .timeline_state import (
    Task,
    _active,
    _cur_task,
    _high_water,
    _matches_track,
    _new_edit_track,
    _replace_task,
    _source_track,
    _unique_track_name,
)
from .timeline_updates import _history_clips
from .timeline_view import _clip_info_reset, _timeline_html, _tracksel_upd


def _thumb_cache_dir(ui, src):
    base = os.path.splitext(os.path.basename(src))[0]
    try:
        tag = f"{base}_{os.path.getsize(src)}"
    except OSError:
        tag = base
    return os.path.join(ui.RUNS_DIR, "thumb_cache", tag)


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
    return ui.SCENE_LAB and (not ui._NATIVE_DESKTOP or ui._WIN_WARM)


def _discard_wemm(ui):
    """只清预读和闲置实例；正在分析的任务仍由自己的取消事件管理。"""
    if ui._warm_enabled():
        try:
            from .agent.wemm_runtime import discard_wemm
            discard_wemm()
        except Exception:
            pass  # 可选加速不可阻塞换源、设备设置或退出。


def _prefetch_wemm(ui, label, model, path):
    if ui._warm_enabled() and ui.ROUTE_KEY.get(label) == "f" and model == WEMM and path:
        try:
            from . import bootstrap, model_fetch, runtime_setup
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
            from .agent.wemm_runtime import prefetch_wemm
            if not model_fetch.guard.acquire(blocking=False):
                return
            try:
                if None not in model_fetch.active.values() and runtime_setup.snapshot()[0] == phase:
                    prefetch_wemm()
            finally:
                model_fetch.guard.release()
        except Exception:
            pass


def _warm_route(ui, label, model, state):
    if ui.ROUTE_KEY.get(label) != "f" or model != WEMM:
        ui._discard_wemm()
    elif state and not state.get("_source", {}).get("expired"):
        ui._prefetch_wemm(label, model, (_cur_task(state) or {}).get("video_path"))


def on_video_change(ui, v, prep_st=None, previous=None, route_label=None, model=None):
    if isinstance(v, dict):
        v = v.get("path") or v.get("name")
    if isinstance(v, str):
        v = str(v)  # Gradio NamedString 不能作为项目中的运行时对象保留。
    source = (previous or {}).get("_source", {})
    if v and source.get("restore_echo") == v:
        # 打开工程后，File 输出触发的 change 不能再当成一次用户上传。
        source.pop("restore_echo", None)
        ui._warm_route(route_label, model, previous)
        yield {ui.tl_html: gr.skip()}
        return
    if _proxy_echo(v, prep_st):
        yield {ui.tl_html: gr.skip()}
        return
    ui._retire_source(previous)
    reset = {ui.p_run: gr.update(value="开始预处理", interactive=True),
             ui.start_btn: gr.update(value="开始高级处理", interactive=True),
             ui.assess_cfg_btn: gr.update(value=ui._ASSESS_LABEL, interactive=True),
             ui.agent_state: None, ui.agent_prog: "", ui.prep_state: None}
    if v:
        ui._prefetch_wemm(route_label, model, v)
        tl = ui._tl_update([], [], v)
        st = tl["tl_state"]
        st["_source"] = {"video": v, "thumb_target": st["active_task"]}
        yield {**reset, ui.monitor: v, ui.tl_state: st, ui.tl_html: tl["tl_html"],
               ui.track_sel: tl["track_sel"], ui.task_tabs: tl["task_tabs"],
               ui.clip_info: _clip_info_reset(), ui.render_btn: ui._render_btn_upd(st),
               ui.export_btn: ui._export_btn_upd(st)}
        return
    ui._discard_wemm()
    yield {**reset, ui.monitor: None,
           ui.tl_state: None, ui.tl_html: _timeline_html([], 0),
           ui.track_sel: gr.update(choices=["默认"], value="默认"),
           ui.task_tabs: ui._task_tabs_html(None),
           ui.clip_info: _clip_info_reset(),
           ui.render_btn: ui._render_btn_upd(None),
           ui.export_btn: ui._export_btn_upd(None),
           ui.vid_acc: gr.Accordion(label="视频源", open=True)}


def _upload_thumbnails(ui, state):
    """只补原项目缺失的缩略图，不用上传首帧的旧快照覆盖整个 gr.State。"""
    source = (state or {}).get("_source", {})
    target = source.pop("thumb_target", None)
    if not target or source.get("expired"):
        return gr.skip()
    v = source["video"]
    source["uploading"] = True
    try:
        thumbs = ui._ensure_thumb_strip(v, ui._thumb_cache_dir(v), n=30)
        task = next((t for t in state["tasks"] if t["id"] == target), None)
        if (thumbs and not source.get("expired") and task
                and task["video_path"] == v and not task.get("thumbs")):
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


def on_add_track(ui, state):
    task = _cur_task(state)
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
    state = _replace_task(state, task)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon, "clip_info": _clip_info_reset(),
            "undo_push": ui._tracks_undo_msg(before, task),
            **ui._btns_upd(state)}


def on_task_switch(ui, task_id, state):
    if not state or not state.get("tasks"):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "monitor": gr.update(), "track_sel": gr.update(),
                "task_tabs": gr.update(),
                "clip_info": gr.update(), "render_btn": gr.update()}
    state = ui._edit_state(state)
    for t in state["tasks"]:
        if t["id"] == str(task_id):
            state["active_task"] = t["id"]
            break
    task = _cur_task(state)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "monitor": mon,
            "track_sel": _tracksel_upd(task),
            "task_tabs": ui._task_tabs_html(state),
            "clip_info": ui._selected_info(task),
            **ui._btns_upd(state)}


def on_track_sel(ui, sel, state):
    task = _cur_task(state)
    if ui._busy(task):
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
            break
    state = _replace_task(state, task)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "monitor": mon, "clip_info": ui._selected_info(task),
            "track_sel": _tracksel_upd(task),
            **ui._btns_upd(state)}


def on_del_track(ui, name, state):
    name = str(name).split("|")[0]
    noop = {k: gr.update() for k in ("tl_state", "tl_html", "track_sel",
                                     "monitor", "render_btn", "clip_info")}
    task = _cur_task(state)
    name = str(name or "").strip()
    if ui._busy(task):
        return _reject_track_change(task)
    if not task or not name or name == "默认":
        return noop
    state = ui._edit_state(state)
    task = dict(task)
    before = dict(task)
    tracks = [t for t in task["tracks"] if t["name"] != name]
    if len(tracks) == len(task["tracks"]):
        return noop
    task["track_seq"] = _high_water(task["tracks"], "t", task.get("track_seq", 0))
    task["tracks"] = tracks
    if task.get("active_track") not in [t["id"] for t in tracks]:
        task["active_track"] = "source"
    state = _replace_task(state, task)
    task = _cur_task(state)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            "undo_push": ui._tracks_undo_msg(before, task),
            **ui._btns_upd(state),
            "clip_info": ui._selected_info(task)}


def on_tl_tracks_sync(ui, text, state):
    """增删撤销只恢复变更的那条轨，其他轨可能已在自己的历史中继续编辑。"""
    noop = {"tl_state": gr.update(), "tl_html": gr.update()}
    task = _cur_task(state)
    if ui._busy(task):
        return _reject_track_change(task)
    if not task:
        return noop
    try:
        d = json.loads(text)
        tracks = d["tracks"]
        if not isinstance(tracks, list) or not tracks or not _matches_track(task, d):
            return noop
        ids = [t["id"] for t in tracks]
        for row in tracks:
            if not isinstance(row["clips"], list) or not all(isinstance(c, dict) for c in row["clips"]):
                return noop
            if any(scene_ui.annotated(c) or "views" in c for c in row["clips"]):
                _history_clips(row["clips"], task["duration"], len(row["clips"]))
        if len(set(ids)) != len(ids) or d["active_track"] not in ids:
            return noop
    except (KeyError, TypeError, ValueError):
        return noop
    task = dict(task)
    current = list(task["tracks"])
    high = _high_water(current, "t", task.get("track_seq", 0))
    changed = d.get("changed_id")
    if changed:
        if changed == "source":
            return noop
        present = any(t["id"] == changed for t in current)
        if present == (changed in ids):
            return noop  # 过期或重复的增删快照
        if present:
            current = [t for t in current if t["id"] != changed]
        else:
            pos = ids.index(changed)
            restored = dict(tracks[pos])
            if any(t["name"] == restored["name"] for t in current):
                restored["name"] = _unique_track_name(current)
            current.insert(pos, restored)
        tracks = current
    if not any(t["id"] == d["active_track"] for t in tracks):
        return noop
    task.update(tracks=tracks, active_track=d["active_track"],
                track_seq=_high_water(tracks, "t", high))
    state = _replace_task(ui._edit_state(state), task)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task), "clip_info": ui._selected_info(task),
            "monitor": mon, **ui._btns_upd(state)}


def on_del_task(ui, task_id, state):
    task_id = str(task_id).split("|")[0]
    noop = {k: gr.update() for k in ("tl_state", "tl_html", "task_tabs",
                                     "track_sel", "monitor", "render_btn",
                                     "export_btn", "clip_info", "log")}
    if not state or not state.get("tasks"):
        return noop
    reset = {}
    with ui._job_lock:
        tasks = [t for t in state["tasks"] if t["id"] != task_id]
        if len(tasks) == len(state["tasks"]) or state.get("_source", {}).get("expired"):
            return noop
        state = ui._edit_state(state)
        ev = ui._TASK_JOBS.get(task_id)
        if ev is not None and (ev.source is None or ev.source is state.get("_source")):
            ui.job_cancel(task_id)
        if getattr(ev, "assessing", False) and ev.source is state.get("_source"):
            ui._job_finish(task_id)
            reset[ui.assess_cfg_btn] = gr.update(value=ui._ASSESS_LABEL, interactive=True)
        state["task_seq"] = _high_water(state["tasks"], "task", state.get("task_seq", 0))
        state["tasks"] = tasks
    if not tasks:
        if ui._WIN_WARM:
            ui._discard_wemm()
        state["active_task"] = None
        return {**reset, "tl_state": state,
                "tl_html": _timeline_html([], 0, 25.0, preview=False,
                                          track="src"),
                "task_tabs": ui._task_tabs_html(None),
                "track_sel": gr.update(choices=["默认"], value="默认"),
                "monitor": None,
                "video": None,
                "vid_acc": gr.Accordion(label="视频源", open=False),
                "prep_state": None,
                **ui._btns_upd(None),
                "clip_info": _clip_info_reset(),
                "log": ""}
    if state.get("active_task") == str(task_id):
        state["active_task"] = tasks[0]["id"]
    task = _cur_task(state)
    tl_html, mon = ui._render_task(task, state)
    return {**reset, "tl_state": state, "tl_html": tl_html,
            "task_tabs": ui._task_tabs_html(state),
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            "clip_info": ui._selected_info(task),
            **ui._btns_upd(state)}


def add_project(ui, _, state, video):
    noop = {k: gr.update() for k in ("tl_state", "task_tabs", "tl_html",
                                     "track_sel", "monitor", "render_btn",
                                     "export_btn", "clip_info")}
    if isinstance(video, dict):
        video = video.get("path") or video.get("name")
    if isinstance(video, str):
        video = str(video)
    if not video:
        return {**noop, "log": "⚠️ 请先导入视频"}
    state = ui._edit_state(state or {"tasks": [], "active_task": None})
    tasks = state.get("tasks") or []
    import re as _re
    nums = [int(m.group(1)) for t in tasks
            if (m := _re.search(r"^项目(\d+)$", str(t.get("name", ""))))]
    nid = ui._new_task_id(state)
    n = max(nums or [0]) + 1
    try:
        p = T.probe_video(video)
        dur2, fps2 = p["duration"], p["fps"] or 25.0
    except Exception:
        dur2, fps2 = 0.0, 25.0
    try:
        thumbs = ui._ensure_thumb_strip(video, ui._thumb_cache_dir(video), n=30)
    except Exception:
        thumbs = []
    new_task = Task(id=nid, name=f"项目{n}", video_path=video,
                    tracks=[_source_track()], active_track="source",
                    duration=dur2, fps=fps2, kept_pts=[],
                    thumbs=thumbs, compilation=None, run_dir=None,
                    clips=[]).to_dict()
    state["tasks"] = tasks + [new_task]
    state["active_task"] = new_task["id"]
    task = _cur_task(state)
    tl_html, mon = ui._render_task(task, state)
    return {"tl_state": state, "task_tabs": ui._task_tabs_html(state),
            "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            **ui._btns_upd(None),
            "clip_info": _clip_info_reset(),
            "log": f"✅ 已新建项目{n}"}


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
