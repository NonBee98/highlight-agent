import copy
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime
import gradio as gr
from . import scene_ui
from .agent import acceleration as accel, device_ui, tools as T
from .clip_details import _clip_tags
from .clip_notes import _merged_desc
from .processing_jobs import _fmt_event, _prog_html, _todo_md
from .timeline_state import (
    Task,
    _active,
    _cur_task,
    _matches_track,
    _replace_task,
    _source_track,
)
from .timeline_view import _clip_info_reset, _tracksel_upd


def _file_notice(message):
    return json.dumps({'n': uuid.uuid4().hex, 'message': ' '.join(message.splitlines())}, ensure_ascii=False)


def on_export_edl(ui, state):
    task = _cur_task(state)
    act = _active(task) if task else None
    if not act or act["kind"] != "edit" or not act["clips"]:
        return {"edl_out": gr.update(),
                "file_notice": _file_notice(scene_ui.PREP_REQUIRED)}
    clips = []
    for i, c in enumerate(act["clips"]):
        clips.append({"index": i + 1, "start": c["start"], "end": c["end"],
                      "duration": round(c["end"] - c["start"], 3),
                      "score": c.get("score") or 0,
                      "description": _merged_desc(c),
                      "scores": c.get("scores") or {},
                      "tags": _clip_tags(c),
                      "source": c.get("source") or "manual"})
        if ui._scene_card(c):
            clips[-1].pop("score")
            clips[-1].pop("scores")
            clips[-1].update({k: c[k] for k in ("seg_ids", "views", "physical", "grades") if k in c})
    video_base = os.path.basename(task.get("video_path") or "")
    payload = {"track": act["name"], "video": video_base, "clips": clips}
    import time as _time
    payload["_nonce"] = int(_time.time() * 1000)
    fname = os.path.splitext(video_base)[0] + ".json"
    return {"edl_out": json.dumps(payload, ensure_ascii=False),
            "file_notice": _file_notice(f"剪辑表已生成：{fname}（不含视频）")}


def _download_snapshot(text, state):
    """只接受时间轴坐标作校验，渲染源及所有剪点都取自服务端当前轨。"""
    data = json.loads(text)
    task = _cur_task(state)
    track = _active(task) if task else None
    if (not isinstance(data, dict) or set(data) != {"task_id", "track_id", "bounds", "n"}
            or type(data["n"]) is not int or not 0 < data["n"] < 2**53
            or not task or state.get("active_task") != task["id"] or not _matches_track(task, data)
            or task.get("active_track") != track["id"] or track["kind"] != "edit" or not track["clips"]
            or not task.get("video_path") or not os.path.isfile(task["video_path"])):
        raise ValueError("轨道无效")
    clips = [{"start": c["start"], "end": c["end"]} for c in track["clips"]]
    if [[c["start"], c["end"]] for c in clips] != data["bounds"]:
        raise ValueError("剪点已变化")
    last = 0
    for c in clips:
        if not last <= c["start"] < c["end"] <= task["duration"] + .001:
            raise ValueError("剪点越界")
        last = c["end"]
    if task.get("_scene_timing") is not None:
        from .agent.project_state import scene_timing
        from .agent.track_video import scene_tail_candidate
        tail = track["clips"][-1]
        if (scene_tail_candidate(tail)
                and last == scene_timing(task["_scene_timing"], task["duration"])["end"]):
            clips[-1].update(source=tail["source"], seg_ids=copy.deepcopy(tail["seg_ids"]))
    return task["id"], task["video_path"], clips, data["n"]


def _render_track(ui, video, clips, output, cancel):
    """只给本次导出提供交卡工厂；探测、选卡和 CPU 编码均不取锁。"""
    from .agent.track_video import render_track
    if not (ui._WIN_WARM and ui.SCENE_LAB) or accel.selected(cancel) == "cpu":
        return render_track(video, clips, output, cancel)
    cancel.before_encode = ui._encode_handoff
    try:
        return render_track(video, clips, output, cancel)
    finally:
        del cancel.before_encode


@contextmanager
def _encode_handoff(ui, cancel):
    # 互斥量可能先于进程退出可用。先确认旧进程已回收，再申请硬编锁。
    from .agent.wemm_windows_pool import pool
    with pool.gpu_handoff(cancel), ui._encode_mutex(cancel):
        yield


@contextmanager
def _encode_mutex(ui, cancel):
    from ctypes import wintypes as wt
    from .agent.native_runtime import _win_api

    # 与 native_runtime.acquire_gpu 同名。FFmpeg 不会自行取锁；在本线程同步等到它退出。
    create = _win_api("CreateMutexW", wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
    wait = _win_api("WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
    release = _win_api("ReleaseMutex", wt.BOOL, wt.HANDLE)
    close = _win_api("CloseHandle", wt.BOOL, wt.HANDLE)
    handle = create(None, False, r"Local\HighlightAgent_NativeAI_GPU_v1")
    if not handle:
        raise accel.DeviceError("无法建立本地显卡锁。")
    try:
        deadline = ui.time.monotonic() + 600
        while not cancel.is_set():
            status = wait(handle, 100)
            if status in (0, 0x80):
                try:
                    yield
                    return
                finally:
                    release(handle)
            if status != 0x102 or ui.time.monotonic() >= deadline:
                raise accel.DeviceError("等待本地显卡失败。")
        raise InterruptedError("视频导出已取消")
    finally:
        close(handle)


def download_track(ui, text, state):
    """只交付所选轨的合并视频。不打开新项目，不重用上一次渲染产物。"""
    try:
        tid, video, clips, seq = _download_snapshot(text, state)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        yield {ui.track_out: None, ui.file_notice: _file_notice("轨道已变化或没有切片，请重新选择后下载。"), ui.agent_prog: ""}
        return
    try:
        cancel = ui._job_register(tid, state.setdefault("_source", {}))
    except accel.DeviceError:
        yield {ui.track_out: None, ui.file_notice: _file_notice(device_ui.NOT_READY), ui.agent_prog: ""}
        return
    if cancel is None:
        yield {ui.track_out: None, ui.file_notice: _file_notice("该项目正在处理，请稍后再下载。")}
        return
    start = f"正在合成 MP4 · {len(clips)} 段"
    try:
        yield {ui.track_out: None, ui.file_notice: _file_notice(start), ui.agent_prog: _prog_html(None, start)}
        with tempfile.TemporaryDirectory(prefix="track-export-", dir=ui.RUNS_DIR) as folder:
            output = os.path.join(folder, f"track-{seq}.mp4")
            ui._render_track(video, clips, output, cancel)
            if not cancel.is_set() and not cancel.source.get("expired"):
                # Gradio 在取得下一帧前将文件移入缓存，最后一帧不重复交付。
                yield {ui.track_out: output, ui.file_notice: _file_notice("所选轨道视频已生成，等待下载。" + device_ui.usage(cancel)),
                       ui.agent_prog: _prog_html(1, "视频已生成")}
    except Exception as exc:
        if not cancel.is_set():
            message = device_ui.device_message(exc) or "视频生成失败，请检查视频和切片范围。"
            yield {ui.track_out: None, ui.file_notice: _file_notice(message),
                   ui.agent_prog: _prog_html(0, "视频生成失败")}
    finally:
        cancel.set()
        with ui._job_lock:
            if ui._TASK_JOBS.get(tid) is cancel:
                ui._job_finish(tid)
    yield {ui.track_out: gr.skip()}


def render_edited(ui, state):
    if ui._busy(_cur_task(state)):
        yield {"render_btn": gr.skip()}
        return
    try:
        yield from ui._render_edited_impl(state)
    except accel.DeviceError:
        yield {"log": "❌ " + device_ui.NOT_READY, "agent_prog": "", **ui._btns_upd(state)}
    yield {"render_btn": gr.update(value=ui._RENDER_LABEL)}


def _render_edited_impl(ui, state):
    task = _cur_task(state)
    act = _active(task) if task else None
    if not act or act["kind"] != "edit" or not act["clips"]:
        yield {"log": "⚠️ " + scene_ui.PREP_REQUIRED, "agent_prog": ""}
        return
    edl = act["clips"]
    run_dir = task.get("run_dir") or os.path.join(
        ui.RUNS_DIR, f"m_{datetime.now():%Y%m%d_%H%M%S}")
    cancel = ui._job_register(None)
    yield {"render_btn": gr.update(value="⏳ 正在生成…", interactive=False)}
    yield {"log": f"正在合成视频 · {len(edl)} 段", "agent_prog": _prog_html(None, "正在生成成片…")}
    try:
        if ui.SCENE_LAB or any(scene_ui.annotated(c) for c in edl):
            run_dir = tempfile.mkdtemp(dir=ui.RUNS_DIR, prefix="scene-render-")
            r = {"compilation": os.path.join(run_dir, "compilation.mp4"), "clips": []}
            ui._render_track(task["video_path"], edl, r["compilation"], cancel)
        else:
            r = T.render_clips(task["video_path"], edl,
                               os.path.join(run_dir, "clips"), cancel_event=cancel)
        T.export_edl(edl, os.path.join(run_dir, "edl.json"))
    except InterruptedError:
        yield {"log": "已取消生成成片。", "agent_prog": "", **ui._btns_upd(state)}
        return
    except Exception as e:
        message = device_ui.device_message(e) or "成片生成失败，请检查视频和切片范围。"
        yield {"log": "❌ " + message, "agent_prog": _prog_html(0, "成片生成失败"),
               **ui._btns_upd(state)}
        return
    comp = r["compilation"]
    state = ui._edit_state(state)
    old = dict(task)
    old["compilation"] = comp
    old["clips"] = r["clips"]
    state = _replace_task(state, old)
    try:
        p = T.probe_video(comp)
        dur2, fps2 = p["duration"], p["fps"] or 25.0
    except Exception:
        dur2, fps2 = task.get("duration", 0), task.get("fps", 25)
    new_id = ui._new_task_id(state)
    n_render = sum(1 for t in state["tasks"]
                   if str(t.get("name", "")).startswith(("成片", "渲染")))
    rname = "成片" if n_render == 0 else f"成片{n_render + 1}"
    new_task = Task(id=new_id, name=rname, video_path=comp,
                    tracks=[_source_track()], active_track="source",
                    duration=dur2, fps=fps2, kept_pts=[],
                    thumbs=ui._ensure_thumb_strip(comp, run_dir),
                    compilation=None, run_dir=run_dir, clips=[]).to_dict()
    state["tasks"].append(new_task)
    state["active_task"] = new_task["id"]
    tl_html, mon = ui._render_task(new_task, state)
    yield {"monitor": comp,
           "tl_state": state,
           "tl_html": tl_html,
           "track_sel": _tracksel_upd(new_task),
           "task_tabs": ui._task_tabs_html(state),
           **ui._btns_upd(state),
           "agent_prog": _prog_html(1, "成片已生成"),
           "log": f"成片已生成 · {len(edl)} 个切片 · {dur2:.2f} 秒 · 已打开「{rname}」" + device_ui.usage(cancel),
           "clip_info": _clip_info_reset()}


def confirm_render(ui, agent_state, tl_state):
    yield from ui._confirm_render_impl(agent_state, tl_state)


def _confirm_render_impl(ui, agent_state, tl_state):
    log_lines = ["▶️ 已确认切片，正在生成成片…"]
    _task = _cur_task(tl_state)
    act = _active(_task) if _task else None
    edl = act["clips"] if act and act["kind"] == "edit" else None
    todos = _todo_md(agent_state.todos)
    for ev in agent_state.confirm_render(edl or None):
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            src = agent_state.ctx.get("render_video") or \
                agent_state.ctx["video_path"]
            yield {"log": "\n".join(log_lines), "todos": todos,
                   "monitor": ev["compilation"],
                   **ui._tl_update(agent_state.ctx.get("edl", []),
                                ev["clips"], src, agent_state.run_dir,
                                kept_pts=(_cur_task(tl_state) or {})
                                .get("kept_pts"),
                                compilation=ev["compilation"],
                                state=tl_state)}
            return
        yield {"log": "\n".join(log_lines), "todos": todos}
