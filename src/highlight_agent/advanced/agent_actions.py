import functools
import json
import os
import queue
import uuid
import gradio as gr
from ..workspace_sessions import runs_dir
from ..agent import HighlightAgent, ROUTE_CLASSES, device_ui, tools as T
from ..agent.local_models import LOCAL_MODELS, WEMM
from ..agent.routes import run_route_d
from ..frontend.editor_sessions import _local_editor
from ..job_cancellation import BUSY_MESSAGE, finish_workers, start_worker
from ..processing_jobs import _fmt_event, _job_log, _prog_html, _prog_text, _todo_md
from .scene_actions import _selection_summary


def _run_options(cancel):
    return {'runs_dir': cancel.runs_dir} if hasattr(cancel, 'runs_dir') else {}


def _run_simple_route(ui, key, video, params, log_lines, progress=None,
                      kept_pts=None, frames_dir=None, tl_state=None,
                      start_task_id=None, target_track_id=None, cancel_event=None):
    cancel_event = T._render_event(cancel_event)
    runner = ROUTE_CLASSES[key](**_run_options(cancel_event))
    todos = "⬜ 等待开始"
    base = {"agent_state": None}
    state = {"frac": 0.0, "desc": ""}
    t_start = ui.time.time()
    q = queue.Queue()
    sentinel = object()

    def cb(f, d=""):
        state["frac"], state["desc"] = f, d

    def prog_now(final=False):
        if final:
            return _prog_html(1.0, "✅ 完成")
        frac = state["frac"] or 0.0
        if frac <= 0.01:
            return _prog_html(0, state["desc"] or "准备中…")
        eta = int((ui.time.time() - t_start) * (1 - frac) / frac)
        mm, ss = divmod(eta, 60)
        return _prog_html(frac, f"{state['desc']} · 预计剩余 {mm:02d}:{ss:02d}")

    def score_segments():
        try:
            for ev in runner.run(video, progress_cb=cb, cancel_event=cancel_event, **params):
                q.put(ev)
        except Exception as e:
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(sentinel)

    start_worker(cancel_event, score_segments)
    yield {**base,
           "log": "\n".join(log_lines + [f"🚀 启动路线 {key.upper()}…"]),
           "todos": todos}
    while True:
        try:
            ev = q.get(timeout=0.25)
        except queue.Empty:
            if progress is not None:  # 注意：gr.Progress 空 iterables 时是 falsy，不能用 if progress:
                progress(state["frac"], state["desc"])
            yield {**base, "log": "\n".join(log_lines), "todos": todos,
                   "agent_prog": prog_now()}
            continue
        if ev is sentinel or cancel_event.is_set():
            break
        if progress is not None:
            progress(state["frac"], state["desc"])
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            edl = runner.ctx.get("edl", [])
            src = runner.ctx.get("render_video") or runner.ctx["video_path"]
            if progress is not None:
                progress(1.0, "完成")
            # AI 产出切片 → 写回剪辑轨（源轨激活时自动新建，统一接口）。
            # 结果照落发起标签，但不写监视器、不抢视图，日志注明去向
            landing_active = (not start_task_id or not tl_state
                              or tl_state.get("active_task") == start_task_id)
            if not landing_active:
                tname = next((t.get("name") for t in tl_state["tasks"]
                              if t.get("id") == start_task_id), None)
                if tname:
                    log_lines.append(f"切片已写入「{tname}」")
                else:
                    start_task_id = None
                    target_track_id = None
            tl_done = ui._tl_update(edl, ev["clips"], src, runner.run_dir,
                                 kept_pts=kept_pts,
                                 compilation=ev["compilation"],
                                 frames_dir=frames_dir,
                                 state=tl_state,
                                 target_task_id=start_task_id,
                                 target_track_id=target_track_id)
            out_done = {**base, "log": "\n".join(log_lines), "todos": todos,
                        "agent_prog": prog_now(final=True),
                        **ui._btns_upd(tl_done["tl_state"]),
                        **tl_done}
            yield out_done
            return
        yield {**base, "log": "\n".join(log_lines), "todos": todos,
               "agent_prog": prog_now()}


def _run_agent_impl(ui, video, route, interval, target_clips, target_duration,
                    auto, prep_state, tl_state=None, progress=gr.Progress(), *,
                    local_model=WEMM, public=False, overwrite_track=False, wemm_batch=True, request=None,
                    provider_label=None, cloud_model=None, wemm_selection="original"):
    local = ui.ROUTE_KEY.get(route) == "f" and local_model in LOCAL_MODELS
    worker = ui._agent_events
    if ui.SCENE_LAB:
        cloud = None
        if ui.ROUTE_KEY.get(route) in ('d', 'e'):
            from .scene_backend import BoundSceneCloud

            if request is not None and not _local_editor(request):
                yield {'log': '⚠️ 请在本机编辑器中运行云端处理。'}
                return
            owner = ui.PROVIDER_KEYS.get(provider_label) if isinstance(provider_label, str) else None
            cloud = BoundSceneCloud(owner, cloud_model, api_key=ui._page_api_key(owner, request))
        worker = functools.partial(ui._agent_events, overwrite_track=overwrite_track, wemm_batch=wemm_batch,
                                   cloud=cloud, wemm_selection=wemm_selection if local else "original")
    yield from ui._job_stream(tl_state, public, "start_btn", worker,
                           video, route, interval, target_clips, target_duration,
                           auto, prep_state, local_model, progress=progress,
                           error_context=f"{local_model} " if local else "",
                           request=request, allow_models=local and local_model == WEMM)


def _local_events(agent, events, cancel_ev, model):
    """本地 worker 正常退出后才允许落轨，不能让提前发出的 done 掩盖后续异常。"""
    result = None
    failed = False
    for ev in events:
        if ev["type"] in ("done", "awaiting_confirmation"):
            result = ev
        else:
            failed |= ev["type"] == "error"
            yield ev
    if failed or cancel_ev.is_set():
        return
    if result is None:
        raise RuntimeError(f"{model} 未返回处理结果")
    edl = agent.ctx.get("edl") if result["type"] == "done" else result.get("edl")
    if not edl:
        raise RuntimeError(f"{model} 未生成有效切片，未写入轨道")
    yield result


def _agent_events(ui, video, route, interval, target_clips, target_duration, auto,
                  prep_state, local_model=WEMM, *, tl_state, progress, start_task_id, start_track_id,
                  cancel_ev, segments, task_video=None, scene_prep=None, overwrite_track=False, wemm_batch=True,
                  cloud=None, wemm_selection="original"):
    key = ui.ROUTE_KEY.get(route)
    if ui.SCENE_LAB:
        yield from ui._scene_events(key, local_model, scene_prep, tl_state,
                                 start_task_id, start_track_id, cancel_ev, progress,
                                 target_clips=target_clips, target_duration=target_duration,
                                 overwrite_track=overwrite_track, wemm_batch=wemm_batch, cloud=cloud,
                                 wemm_selection=wemm_selection)
        return
    if not key:
        yield {"log": "❌ 请重新选择高级处理方式"}
        return
    if task_video:
        # 恢复时原上传、净片、成片可以不同，分析和剪点必须使用当前标签页的时间基。
        video = task_video
        if prep_state and prep_state.get('task_id') != start_task_id:
            prep_state = None
    if key == "f":
        if local_model not in ui._LOCAL_CHOICES:
            yield {"log": f"❌ {ui._INVALID_LOCAL_MODEL}", "agent_state": None,
                   "agent_prog": _prog_html(0, "请选择本地模型")}
            return
        if not start_task_id or not (task_video or video):
            yield {"log": "❌ 请先导入视频"}
            return
        if prep_state and prep_state.get("task_id") not in (None, start_task_id):
            prep_state = None
        if not prep_state:
            video = task_video or video
        segments = [{"start": s["start"], "end": s["end"]} for s in segments]
        interval = 0
    prep_kwargs, prep_note = _legacy_prepared_input(key, prep_state)
    if key in ("b", "c"):
        yield from _run_scored_route(ui, key, video, interval, target_clips, prep_state, prep_kwargs,
                                     prep_note, progress, tl_state, start_task_id, start_track_id, cancel_ev)
        return
    if auto:
        # 隐藏的手动值留在本页，不能成为模型的隐含配额。B/C 已在上面独立分发。
        interval, target_clips, target_duration = 0, None, None
    if segments:
        # 多个本地项目可以在同一毫秒提交，不能共享快照文件。
        suffix = uuid.uuid4().hex if key == "f" else int(ui.time.time() * 1000)
        sp = os.path.join(runs_dir(ui), f"track_segments_{suffix}.json")
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(segments, fh, ensure_ascii=False)
        prep_kwargs = dict(prep_kwargs)
        prep_kwargs["segments_path"] = sp
        prep_note += f"📌 高级处理输入：当前轨道已有 {len(segments)} 个切片\n"
    log_lines = [prep_note] if prep_note else []
    todos = "⬜ 等待开始"

    created = yield from _create_route_agent(
        ui, key, local_model, auto, cancel_ev, progress, log_lines, prep_note, prep_kwargs)
    if created is None:
        return
    agent, prep_note = created
    base = {"agent_state": agent}

    q = queue.Queue()
    sentinel = object()

    def run_legacy_agent():
        try:
            events = agent.run(video, interval=interval or 0,
                               target_clips=target_clips, target_duration=target_duration,
                               auto=auto, **prep_kwargs)
            if key == "f":
                events = _local_events(agent, events, cancel_ev, local_model)
            for ev in events:
                q.put(ev)
        except Exception as e:
            message = device_ui.device_message(e) or str(e)
            q.put({"type": "error", "message": message})
        finally:
            q.put(sentinel)

    start_worker(cancel_ev, run_legacy_agent)
    yield {**base, "log": (prep_note + f"🚀 启动路线 {key.upper()}…"),
           "todos": todos, "agent_prog": _prog_html(0, "排队准备中…")}
    yield from _stream_legacy_updates(ui, q, sentinel, agent, key, cancel_ev, local_model, base, log_lines,
                                      video, prep_state, tl_state, start_task_id, start_track_id)


def _legacy_prepared_input(key, prep_state):
    prep_kwargs = {}
    prep_note = ""
    if prep_state and key != "b":
        if key in ("d", "e", "f"):
            prep_kwargs = {"render_video": prep_state["proxy"],
                           "segments_path": prep_state["stats"].get(
                               "segments_path")}
            if key in ("e", "f") and prep_state["stats"].get("motion_path"):
                prep_kwargs["motion_path"] = prep_state["stats"]["motion_path"]
        else:
            prep_kwargs = {"analysis_video": prep_state["proxy"],
                           "render_video": prep_state["proxy"],
                           "mapping": prep_state["mapping"]}
        prep_note = "📦 已应用预处理：工作区为删减后视频源\n"
    elif prep_state and key == "b":
        prep_note = "📦 路线 B 使用原片音频\n"
    return prep_kwargs, prep_note


def _run_scored_route(ui, key, video, interval, target_clips, prep_state, prep_kwargs, prep_note,
                      progress, tl_state, start_task_id, start_track_id, cancel_ev):
    params = {"target_clips": int(target_clips)}
    if key == "b":
        audio = (prep_state or {}).get("stats", {}).get("audio")
        if audio and os.path.exists(audio):
            params["asr_audio"] = audio
    elif key == "c":
        params.update(interval=float(interval or 0))
    params.update(prep_kwargs)
    log_lines = [prep_note] if prep_note else []
    kept_pts = (prep_state or {}).get("stats", {}).get("kept_pts")
    frames_dir = (prep_state or {}).get("stats", {}).get("frames_dir")
    yield from ui._run_simple_route(key, video, params, log_lines,
                                 progress=progress, kept_pts=kept_pts,
                                 frames_dir=frames_dir,
                                 tl_state=tl_state,
                                 start_task_id=start_task_id,
                                 target_track_id=start_track_id, cancel_event=cancel_ev)
    return


def _stream_legacy_updates(ui, q, sentinel, agent, key, cancel_ev, local_model, base, log_lines,
                           video, prep_state, tl_state, start_task_id, start_track_id):
    todos = "⬜ 等待开始"
    thoughts = []
    prog_val = ""
    tl_upd = {}
    while True:
        try:
            ev = q.get(timeout=0.25)
        except queue.Empty:
            yield {**base, "log": "\n".join(log_lines), "todos": todos,
                   "agent_prog": prog_val,
                   "thoughts": "\n\n".join(thoughts)}
            continue
        if ev is sentinel or cancel_ev.is_set():
            break
        if ev["type"] == "progress":
            prog_val = _prog_html(ev["frac"], _prog_text(ev))
        elif key == "f" and ev["type"] == "error":
            prog_val = _prog_html(0, f"{local_model} 处理失败")
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        elif ev["type"] == "thought":
            thoughts.append(f"### {ev['role']}\n{ev['text']}")
        elif ev["type"] == "awaiting_confirmation":
            summary = _selection_summary(ev["edl"])
            log_lines.append(f"⏸️ {summary} · 待确认")
            prog_val = _prog_html(1, f"等待检查 · {summary}")
        elif ev["type"] == "done":
            summary = _selection_summary(agent.ctx.get("edl", []))
            log_lines.append(f"🎉 完成 · {summary}")
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] in ("done", "awaiting_confirmation") and (usage := device_ui.usage(cancel_ev)):
            log_lines.append(usage.strip())
        kept_pts = (prep_state or {}).get("stats", {}).get("kept_pts")
        frames_dir = (prep_state or {}).get("stats", {}).get("frames_dir")
        landing_active = (not start_task_id or not tl_state
                          or tl_state.get("active_task") == start_task_id)
        if ev["type"] == "awaiting_confirmation":
            src = agent.ctx.get("render_video") or video
            # AI 产出切片 → 写回剪辑轨（源轨激活时自动新建，统一接口）
            tl_upd = {**ui._tl_update(
                ev["edl"], [p["path"] for p in ev.get("previews", [])],
                src, agent.run_dir, kept_pts=kept_pts,
                frames_dir=frames_dir, state=tl_state,
                target_task_id=start_task_id,
                target_track_id=start_track_id, strict_target=key == "f")}
            if key == "f":
                landing_active = tl_upd["tl_state"].get("active_task") == start_task_id
            if landing_active:
                tl_upd["monitor"] = src
            tl_upd.update(ui._btns_upd(tl_upd["tl_state"]))
        if ev["type"] == "done":
            src = agent.ctx.get("render_video") or video
            if not landing_active:
                tname = next((t.get("name") for t in tl_state["tasks"]
                              if t.get("id") == start_task_id), None)
                if tname:
                    log_lines.append(f"切片已写入「{tname}」")
                elif key != "f":
                    start_task_id = None
                    start_track_id = None
            tl_done = ui._tl_update(agent.ctx.get("edl", []), ev["clips"],
                                 src, agent.run_dir,
                                 kept_pts=kept_pts,
                                 compilation=ev["compilation"],
                                 frames_dir=frames_dir,
                                 state=tl_state,
                                 target_task_id=start_task_id,
                                 target_track_id=start_track_id,
                                 strict_target=key == "f")
            out_done = {**base, "log": "\n".join(log_lines),
                        "todos": todos,
                        "agent_prog": _prog_html(1.0, f"✅ 完成 · {summary}"),
                        **tl_done,
                        **ui._btns_upd(tl_done["tl_state"]),
                        "thoughts": "\n\n".join(thoughts)}
            yield out_done
            return
        upd = {**base, "log": "\n".join(log_lines), "todos": todos,
               "agent_prog": prog_val,
               "thoughts": "\n\n".join(thoughts)}
        if ev["type"] == "awaiting_confirmation":
            upd.update(tl_upd)
        yield upd


def run_compare(ui, video, noise_db, min_clip_len,
                interval, target_clips, target_duration, prep_state=None):
    key = object()
    cancel = ui._job_register(key)
    if cancel is None:
        yield {"log": BUSY_MESSAGE}
        return
    try:
        yield from _compare_routes(ui, video, noise_db, min_clip_len, interval, target_clips, prep_state, cancel)
    finally:
        finish_workers(ui, key, cancel)


def _compare_routes(ui, video, noise_db, min_clip_len, interval, target_clips, prep_state, cancel):
    log_lines = ["🚀 四路线对比模式：依次运行 A → B → C → D"]
    prep_kwargs = {}
    d_kwargs = {}
    if prep_state:
        prep_kwargs = {"analysis_video": prep_state["proxy"],
                       "render_video": prep_state["proxy"],
                       "mapping": prep_state["mapping"]}
        d_kwargs = {"render_video": prep_state["proxy"],
                    "segments_path": prep_state["stats"].get("segments_path")}
        log_lines.append("📦 已应用预处理：工作区为删减后视频源，"
                         "B 用原片音频")
    comps = {"a": None, "b": None, "c": None, "d": None}
    empty = {"agent_state": None, "compare_row": gr.update(visible=True)}

    def pack():
        return {**empty, "log": "\n".join(log_lines),
                "cmp_a": comps["a"], "cmp_b": comps["b"],
                "cmp_c": comps["c"], "cmp_d": comps["d"]}

    yield pack()
    params_map = {
        "a": {"noise_db": float(noise_db), "min_clip_len": float(min_clip_len),
              "target_clips": int(target_clips), **prep_kwargs},
        "b": {"target_clips": int(target_clips)},
        "c": {"interval": float(interval or 0),
              "target_clips": int(target_clips), **prep_kwargs},
    }
    for key in ["a", "b", "c"]:
        log_lines.append(f"\n===== 路线 {key.upper()} =====")
        yield pack()
        for upd in ui._run_simple_route(key, video, params_map[key], log_lines, cancel_event=cancel):
            if "compilation" in upd:
                comps[key] = upd["compilation"]
            merged = {**pack(), **{k: v for k, v in upd.items()
                                   if k in ("todos",)}}
            yield merged
    log_lines.append("\n===== 路线 D =====")
    yield pack()
    todos = ""
    for ev in run_route_d(video, interval=0, target_clips=None,
                          target_duration=None, auto=True, cancel_event=cancel,
                          **d_kwargs):
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            comps["d"] = ev["compilation"]
        yield {**pack(), "todos": todos}
    log_lines.append("\n✅ 四条路线已完成")
    yield pack()


def _create_route_agent(ui, key, local_model, auto, cancel_ev, progress, log_lines, prep_note, prep_kwargs):
    if key == "f":
        device_ui.check_device(cancel_ev, model=True)
        if local_model == WEMM:
            issue = yield from ui._legacy_wemm_issue(cancel_ev, log_lines, progress)
            if issue:
                yield {"log": _job_log(log_lines, '⚠️ ' + issue), "agent_state": None, "agent_prog": ""}
                return
        try:
            if local_model == WEMM:
                from .pipeline_wemm import WeMMAgent
                agent = WeMMAgent(auto=auto, cancel_event=cancel_ev, **_run_options(cancel_ev))
            else:
                from .pipeline_local import LocalVisualAgent
                agent = LocalVisualAgent(model=local_model, auto=auto, cancel_event=cancel_ev, **_run_options(cancel_ev))
        except Exception as exc:
            detail = device_ui.device_message(exc) or f"本地小模型 {local_model} 加载失败：{exc}"
            yield {"log": '\n'.join([*log_lines, '❌ ' + detail]),
                   "agent_state": None, "agent_prog": _prog_html(0, "加载失败")}
            return
        log_lines.append(f"本地小模型 {local_model} · 离线处理")
        prep_note = '\n'.join(log_lines) + '\n'
    elif key == "e":
        from .pipeline_motion import MotionAgent
        agent = MotionAgent(auto=auto, cancel_event=cancel_ev, **_run_options(cancel_ev))
        prep_note += ("📈 已载入预处理运动采样\n" if prep_kwargs.get(
            "motion_path") else "📈 无预处理运动数据，将现场做运动分析\n")
    elif key == "d":
        agent = HighlightAgent(auto=auto, cancel_event=cancel_ev, **_run_options(cancel_ev))
    return agent, prep_note
