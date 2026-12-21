import copy
import glob
import html
import os
import queue
import re
import shutil
import threading
import gradio as gr
from . import scene_ui
from .agent import acceleration as accel, device_ui
from .agent.preprocess import ModelPreparationError
from .clip_notes import _user_note
from .editor_sessions import _model_session
from .timeline_state import _active, _cur_task, _local_stamp, _scene_basis


TODO_ICON = {"pending": "⬜", "in_progress": "🔄", "done": "✅"}
_SCENE_TIME_WARNING = ("⚠️ 无法核对原片或剪点，已保留原轨道和撤销历史。"
                       "请用原片新建项目再预处理。")


def _todo_md(todos):
    return "待办：" + "  ".join(
        f"{TODO_ICON.get(t['status'], '⬜')}{t['label']}" for t in todos)


def _clip_items(clips, edl):
    """底部片段画廊项：每项加 caption（标题+时间段）。"""
    items = []
    for i, c in enumerate(clips):
        if i < len(edl):
            e = edl[i]
            items.append((c, f"{e['title']}（{e['start']}s - {e['end']}s）"))
        else:
            items.append(c)
    return items


def _prog_html(frac, text):
    """非可视信箱。时间轴重建后仍能恢复当前阶段，不从旧日志猜进度。"""
    pct = "" if frac is None else max(0, min(100, round(frac * 100)))
    return f"<span class='ag-prog-txt' data-percent='{pct}'>{html.escape(str(text))}</span>"


def _prog_text(ev):
    eta = ev.get("eta_s", 0)
    mm, ss = divmod(max(0, int(eta)), 60)
    eta_txt = f"预计剩余 {mm:02d}:{ss:02d}" if eta > 0 else "即将完成"
    return (f"{ev.get('stage', '')} {ev.get('done', 0)}/{ev.get('total', 0)}"
            f" · {eta_txt}")


def _fmt_event(ev):
    """把结构化事件转成一行日志。"""
    t = ev.get("type")
    if t == "progress":
        return _prog_text(ev)
    if t == "tool_call":
        return f"🔧 调用 {ev['tool']}({ev['args']})"
    if t == "tool_result":
        return f"   ↳ {ev['tool']} 完成（{ev['duration']}s）：{ev['result']}"
    if t == "llm":
        return f"🧠 LLM 第{ev['iter']}轮 → 工具: {ev['tool_calls'] or '无'}"
    if t == "todo":
        return None
    if t == "thought":
        return None
    if t == "status":
        return f"▶️ {ev.get('message') or ev.get('state')} (run {ev.get('run_id', '')})"
    if t == "awaiting_confirmation":
        return "⏸️ 已选片，待确认"
    if t == "done":
        return "✅ 处理完成"
    if t == "error":
        return f"❌ 错误：{ev['message']}"
    return str(ev)


def prune_runs(ui, keep=10):
    try:
        exempt = {"thumb_cache", "preprocess_latest"}
        dirs = [d for d in glob.glob(os.path.join(ui.RUNS_DIR, "*"))
                if os.path.isdir(d) and os.path.basename(d) not in exempt]
        dirs.sort(key=os.path.getmtime, reverse=True)
        for d in dirs[keep:]:
            shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def _retire_source(ui, state):
    """同次上传的浅拷贝共享一个标记。仅注销本会话旧树拥有的作业。"""
    if state is None:
        return
    with ui._job_lock:
        source = state.setdefault("_source", {})
        source["expired"] = True
        for task in state.get("tasks", []):
            ev = ui._TASK_JOBS.get(task["id"])
            if ev is not None and ev.source is source:
                ev.set()
                ui._job_finish(task["id"])


def _job_register(ui, task_id, source=None):
    with ui._job_lock:
        if task_id and (task_id in ui._TASK_JOBS or (source and source.get("expired"))):
            return None  # 重复请求不能替换正在运行的取消事件
        ev = threading.Event()
        accel.bind(ev)
        ev.source = source
        if task_id:
            ui._TASK_JOBS[task_id] = ev
        return ev


def _job_finish(ui, task_id):
    with ui._job_lock:
        ev = ui._TASK_JOBS.pop(task_id, None)
        if ev is not None and hasattr(ev, 'ensure_model'):
            del ev.ensure_model, ev.model_events, ev.model_pending


def _bind_models(cancel, session, current):
    """只向已核对的任务注入补齐能力；不把请求对象或权限存入项目。"""
    events = queue.Queue()
    pending = threading.Event()

    def ensure(key):
        if cancel.is_set() or not current():
            raise InterruptedError
        downloading = False

        def report(fraction, text, milestone):
            nonlocal downloading
            if milestone and fraction is not None and '下载' in text:
                downloading = True
            events.put(('model', (fraction, text, milestone)))

        pending.set()
        try:
            from . import model_fetch
            error = model_fetch.ensure(key, cancel, report, session=session)
        except (InterruptedError, accel.DeviceError):
            raise
        except Exception as exc:
            if device_ui.device_error(exc):
                raise accel.DeviceError from None
            name = {'wemm': 'WeMM', 'mobile': 'MobileNet', 'viclip': 'ViCLIP'}[key]
            error = f'{name} 准备失败，请在「设置 → 通用 → 本地模型」检查。'
        finally:
            pending.clear()
        if cancel.is_set() or not current():
            raise InterruptedError
        if error:
            if (downloading or ('下载失败' in error and '运行库' not in error)) and '手动下载' not in error:
                error += ' 手动下载：设置 → 通用 → 本地模型。'
            raise ModelPreparationError(error)

    cancel.model_events = events
    cancel.model_pending = pending
    cancel.ensure_model = ensure


def _cancel_drained(cancel, events):
    """取消后仍收完正在下载的里程碑，但不再提交轨道或推进推理。"""
    pending = getattr(cancel, 'model_pending', None)
    return cancel.is_set() and (pending is None or not pending.is_set()) and events.empty()


def _model_update(value, logs, progress=None, *, log_key='log'):
    fraction, text, milestone = value
    # 下载器也会在文案末尾给出整数百分比，时间轴自己绘制，避免重复和提前显示 100%。
    label = re.sub(r'\s*·\s*\d+%$', '', text) if fraction is not None else text
    if progress is not None:
        progress(fraction, label)
    live = None if fraction is None else int(fraction * 100) / 100
    update = {'agent_prog': _prog_html(live, label)}
    if milestone and (not logs or text != logs[-1]):
        logs.append(text)
        update[log_key] = '\n'.join(logs)
    return update


def _wemm_issue(ui, cancel):
    if ensure := getattr(cancel, 'ensure_model', None):
        try:
            ensure('wemm')
        except ModelPreparationError as exc:
            return f'{exc} 已保留原轨道，不会自动转云。'
    if cancel.is_set():
        raise InterruptedError
    return ui.native_ai_issue('wemm')


def _job_log(stages, message):
    if stages and stages[-1] in message:
        stages = stages[:-1]
    return '\n'.join([*stages, message])


def _legacy_wemm_issue(ui, cancel, logs, progress):
    # 旧 Agent 在主生成器内构造，先异步完成补齐，不能阻塞页面或提前构造推理器。
    events = getattr(cancel, 'model_events', None)
    if events is None:
        return ui._wemm_issue(cancel)

    def check():
        try:
            issue = ui._wemm_issue(cancel)
        except InterruptedError:
            issue = '已取消，未修改轨道。'
        except Exception as exc:
            issue = device_ui.device_message(exc) or 'WeMM 检查失败，未修改轨道。'
        events.put(('done', issue))

    threading.Thread(target=check, daemon=True).start()
    while True:
        try:
            kind, value = events.get(timeout=.25)
        except queue.Empty:
            if _cancel_drained(cancel, events):
                return '已取消，未修改轨道。'
            yield {'log': gr.skip()}
            continue
        if kind == 'done':
            return '已取消，未修改轨道。' if cancel.is_set() else value
        yield _model_update(value, logs, progress)


def _busy(ui, task):
    return bool(task and task["id"] in ui._TASK_JOBS)


def _job_stream(ui, tl_state, public, button, worker, *args, progress, error_context="", request=None):
    """首个 yield 前锁定源、项目、轨道和输入；结束时只释放自己的作业。"""
    task = _cur_task(tl_state)
    track = _active(task) if task else None
    start_task_id = task["id"] if task else None
    start_track_id = track["id"] if track else None
    source = tl_state.setdefault("_source", {}) if tl_state is not None else {}
    validated = yield from _validate_job_source(
        ui, tl_state, task, source, button, public, request, args[0], start_task_id, start_track_id)
    if validated is None:
        return
    video, session, workspace_video, stamp, basis, input_stamp = validated
    prep = button == "p_run"
    log_key = "p_log" if prep else "log"
    try:
        cancel_ev = ui._job_register(start_task_id, source)
    except accel.DeviceError:
        yield {log_key: "⚠️ " + device_ui.NOT_READY}
        return
    if cancel_ev is None:
        yield {log_key: gr.skip() if source.get("expired") else "⚠️ 当前项目正在处理"}
        return
    latest = tl_state
    last_log = ''
    try:
        kwargs = dict(tl_state=tl_state, progress=progress, cancel_ev=cancel_ev,
                      start_task_id=start_task_id, start_track_id=start_track_id)
        args, selected = _capture_job_inputs(ui, task, track, prep, cancel_ev, args, kwargs, basis)
        if session:
            if not prep and not ui.SCENE_LAB:
                selected = scene_ui.selected_snapshot(task, track)
            if not prep and not selected:
                yield {log_key: scene_ui.PREP_REQUIRED, 'agent_prog': ''}
                return

            def current():
                live = next((t for t in tl_state['tasks'] if t['id'] == start_task_id), None)
                if (not live or ui._TASK_JOBS.get(start_task_id) is not cancel_ev or source.get('expired')
                        or tl_state.get('_source') is not source or live.get('active_track') != start_track_id
                        or live.get('video_path') != workspace_video or _local_stamp(workspace_video) != stamp):
                    return False
                if prep:
                    return _scene_basis(live) == basis if ui.SCENE_LAB else _local_stamp(video) == input_stamp
                return scene_ui.manual_current(live, _active(live), selected)

            _bind_models(cancel_ev, session, current)
        if public:
            other = "start_btn" if prep else "p_run"
            yield {button: gr.update(value="⏳ 处理中…", interactive=False),
                   other: gr.update(value="开始高级处理" if prep else "开始预处理", interactive=False),
                   **ui._btns_upd(None)}
        if not cancel_ev.is_set():
            state_key = ui.tl_state if prep else "tl_state"
            for update in worker(*args, **kwargs):
                if source.get("expired"):
                    break  # 旧视频的心跳、错误和结果都不能再写回。
                if isinstance(update.get(log_key), str):
                    last_log = update[log_key]
                if state_key in update:
                    if cancel_ev.is_set():
                        break  # 项目已关闭，不能将迟到结果写到另一个项目
                    latest = update[state_key]
                    if tl_state and (source.get("uploading") or any(
                            ui._busy(t) and t["id"] != start_task_id for t in tl_state["tasks"])):
                        tl_state.update(latest)
                        update[state_key] = latest = tl_state
                yield update
                if source.get("expired"):
                    break  # 在 yield 期间换源，不能继续推进尚未启动的 worker。
    except Exception as exc:
        if not public:
            raise
        if not source.get("expired"):
            message = '❌ 预处理失败，未修改轨道。' if ui.SCENE_LAB and prep else f"❌ {error_context}处理失败：{exc}"
            if device_issue := device_ui.device_message(exc):
                message = "⚠️ " + device_issue
            elif isinstance(exc, InterruptedError):
                message = '🛑 已取消，未修改轨道。'
            yield {log_key: '\n'.join(filter(None, (last_log, message)))}
    finally:
        cancel_ev.set()
        with ui._job_lock:
            if ui._TASK_JOBS.get(start_task_id) is cancel_ev:
                ui._job_finish(start_task_id)
    # close() 也会执行 finally，不能在那里 yield，否则会吞掉 GeneratorExit。
    if public and not source.get("expired"):
        yield {"p_run": gr.update(value="开始预处理", interactive=True),
               "start_btn": gr.update(value="开始高级处理", interactive=True),
               **ui._btns_upd(latest)}
    if public and source.get("expired"):
        # Gradio 流结束会重放末帧。直接 return 可能把旧的「处理中」再次发给新视频。
        yield {log_key: gr.skip()}


def _capture_job_inputs(ui, task, track, prep, cancel_ev, args, kwargs, basis):
    selected = None
    if ui.SCENE_LAB:
        if prep:
            # 原始上传组件跨标签共用；重跑只能用本标签的输入，不能用别的标签的净片。
            kwargs["start_video"] = task["video_path"]
            cancel_ev.scene_basis = basis
            cancel_ev.verify_clean = bool(task.get('_scene_timing') and not task.get('_scene_prep'))
            args = (basis[0], *args[1:])
        else:
            selected = scene_ui.selected_snapshot(task, track, note_of=_user_note)
            prepared = task.get("_scene_prep")
            if selected and scene_ui.matches(task, track, prepared):
                prepared = copy.deepcopy(prepared)
                prepared['clips'] = [dict(c, physical=dict(ref['physical'])) for c, ref in
                                     zip(selected['clips'], prepared['clips'], strict=True)]
                cancel_ev.track_notes = selected['notes']
                kwargs['scene_prep'] = prepared
            else:
                kwargs['scene_prep'] = selected
    if not prep:
        # D/E/F 读取的片段也必须来自发起轨，不能在首次 yield 后重新找激活轨。
        kwargs["task_video"] = (task or {}).get("video_path")
        kwargs["segments"] = [
            {k: c.get(k, "") for k in ("start", "end", "title")}
            for c in (track or {}).get("clips", [])]
    return args, selected


def job_cancel(ui, task_id):
    ev = ui._TASK_JOBS.get(task_id)
    if ev:
        ev.set()


def _validate_job_source(ui, tl_state, task, source, button, public, request, video, start_task_id, start_track_id):
    workspace_video = stamp = input_stamp = None
    if isinstance(video, dict):
        video = video.get("path") or video.get("name")
    wrong_video = source.get("video") and video not in (source["video"], (task or {}).get("video_path"))
    if source.get("expired") or (public and video and (not task or wrong_video)):
        yield {button: gr.skip()}
        return
    prep = button == "p_run"
    log_key = "p_log" if prep else "log"
    session = _model_session(request) if public else None
    if (ui.SCENE_LAB or session) and (not task or tl_state.get("active_task") != start_task_id
                                  or task.get("active_track") != start_track_id or not task.get("video_path")):
        yield {log_key: "⚠️ 请先导入视频", "agent_prog": ""}
        return
    if session:
        workspace_video = task['video_path']
        stamp = _local_stamp(workspace_video)
        if stamp is None or (video and video not in (workspace_video, source.get('video'))):
            yield {log_key: '⚠️ 当前素材不可用，请重新载入视频。', 'agent_prog': ''}
            return
    basis = None
    if ui.SCENE_LAB and prep:
        basis = _scene_basis(task)
        if not basis or (session and (basis[1] is None or _local_stamp(basis[0]) != basis[1])):
            yield {log_key: _SCENE_TIME_WARNING, 'agent_prog': ''}
            return
    elif session and prep:
        input_stamp = _local_stamp(video)
        if input_stamp is None:
            yield {log_key: '⚠️ 请先载入本地视频。', 'agent_prog': ''}
            return
    return video, session, workspace_video, stamp, basis, input_stamp
