import copy
import html
import queue
import re
import threading
import gradio as gr
from .advanced import scene_ui
from .agent import acceleration as accel, device_ui
from .preprocessing.preprocess import ModelPreparationError
from .clip_notes import _user_note
from .frontend.editor_sessions import _model_session
from .job_cancellation import (
    BUSY_MESSAGE, _job_finish, _job_register, _retire_source, finish_workers, issue_ticket,
    job_cancel, on_job_cancel, start_worker,
)
from .frontend.timeline_state import _active, _cur_task, _local_stamp, _replace_task, _scene_basis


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
            name = {'wemm': 'WeMM', 'mobile': 'CPUBone-Nano', 'viclip': 'ViCLIP'}[key]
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
    return (cancel.is_set() and (pending is None or not pending.is_set())
            and not any(t.is_alive() for t in getattr(cancel, 'workers', ())) and events.empty())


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

    start_worker(cancel, check)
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


def _job_stream(ui, tl_state, public, button, worker, *args, progress, error_context="", request=None,
                allow_models=True):
    """首个 yield 前锁定源、项目、轨道和输入；结束时只释放自己的作业。"""
    task = _cur_task(tl_state)
    track = _active(task) if task else None
    start_task_id = task["id"] if task else None
    start_track_id = track["id"] if track else None
    source = tl_state.setdefault("_source", {}) if tl_state is not None else {}
    validated = yield from _validate_job_source(
        ui, tl_state, task, source, button, public, request if allow_models else None,
        args[0], start_task_id, start_track_id)
    if validated is None:
        return
    video, session, workspace_video, stamp, basis, input_stamp = validated
    prep = button == "p_run"
    log_key = "p_log" if prep else "log"
    if not start_task_id:
        yield {log_key: "⚠️ 请先导入视频"}
        return
    try:
        with ui._job_lock:
            stale = (tl_state.get('_source') is not source or _cur_task(tl_state) is not task
                     or task.get('active_track') != start_track_id or source.get('expired'))
            cancel_ev = None if stale else ui._job_register(start_task_id, source)
            if cancel_ev is not None:
                cancel_ev.managed = True
    except accel.DeviceError:
        yield {log_key: "⚠️ " + device_ui.NOT_READY}
        return
    if cancel_ev is None:
        yield {log_key: gr.skip() if stale else BUSY_MESSAGE}
        return
    latest = tl_state
    last_log = ''
    started = False
    cancelled = False
    try:
        args = (video, *args[1:])
        original = (task.get('input_path'), task.get('video_path'), start_track_id,
                    copy.deepcopy(track.get('clips', [])))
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
            started = True
            other = "start_btn" if prep else "p_run"
            ticket = issue_ticket(cancel_ev, _model_session(request), start_task_id, prep)
            yield {button: gr.update(value="取消预处理" if prep else "取消高级处理", interactive=True),
                   other: gr.update(value="开始高级处理" if prep else "开始预处理", interactive=False),
                   ui.job_ticket: ticket, **ui._btns_upd(None)}
        if not cancel_ev.is_set():
            state_key = ui.tl_state if prep else "tl_state"
            for update in worker(*args, **kwargs):
                if source.get("expired"):
                    break
                if state_key in update:
                    with ui._job_lock:
                        if cancel_ev.is_set():
                            break
                        latest = _commit_job(ui, tl_state, update, state_key, cancel_ev, start_task_id, original)
                elif tl_state.get('active_task') != start_task_id:
                    update = {k: v for k, v in update.items() if k in (log_key, 'agent_prog')}
                    if not update:
                        continue
                if isinstance(update.get(log_key), str):
                    last_log = update[log_key]
                yield update
                if source.get("expired"):
                    break
    except GeneratorExit:
        cancel_ev.set()
        raise
    except Exception as exc:
        if not public:
            raise
        if not source.get("expired") and not cancel_ev.is_set():
            message = '❌ 预处理失败，未修改轨道。' if ui.SCENE_LAB and prep else f"❌ {error_context}处理失败：{exc}"
            if device_issue := device_ui.device_message(exc):
                message = "⚠️ " + device_issue
            elif isinstance(exc, InterruptedError):
                message = '🛑 已取消，未修改轨道。'
            yield {log_key: '\n'.join(filter(None, (last_log, message)))}
    finally:
        cancelled = cancel_ev.is_set() and not getattr(cancel_ev, 'committed', False)
        finish_workers(ui, start_task_id, cancel_ev)
    # close() 也会执行 finally，不能在那里 yield，否则会吞掉 GeneratorExit。
    if public and started and not source.get("expired"):
        reset = {"p_run": gr.update(value="开始预处理", interactive=True),
                 "start_btn": gr.update(value="开始高级处理", interactive=True),
                 ui.job_ticket: "", **ui._btns_upd(latest)}
        if cancelled:
            label = '预处理' if prep else '高级处理'
            if '已取消' not in last_log:
                reset[log_key] = _job_log([last_log] if last_log else [], f'🛑 {label}已取消，未修改轨道。')
            reset['agent_prog'] = ''
        yield reset
    if public and source.get("expired"):
        # Gradio 流结束会重放末帧。直接 return 可能把旧的「处理中」再次发给新视频。
        yield {log_key: gr.skip()}


def _commit_job(ui, state, update, key, ev, tid, original):
    """持锁核实最后一次耗时操作后的目标；仅合并该项目，取消与提交只能有一个成功。"""
    live = next((t for t in state['tasks'] if t['id'] == tid), None)
    result = update[key]
    after = next((t for t in result['tasks'] if t['id'] == tid), None)
    if (not live or not after or ui._TASK_JOBS.get(tid) is not ev or ev.is_set()
            or state.get('_source') is not ev.source or ev.source.get('expired')
            or (live.get('input_path'), live.get('video_path'), live.get('active_track'),
                _active(live).get('clips', [])) != original):
        raise InterruptedError
    latest = state if ev.source.get('workspace') or ev.source.get('uploading') else dict(state)
    if 'name' in live:
        after = dict(after, name=live['name'])
    update[key] = _replace_task(latest, after)
    if state['active_task'] != tid:
        # 不能用发起时的项目副本、监视器、轨道选择和共享预处理缓存覆盖新前台。
        for field in list(update):
            if field not in (key, ui.undo_push, 'undo_push', 'log', 'p_log', 'p_stats', 'agent_prog'):
                del update[field]
    ev.committed = True
    return latest


def _capture_job_inputs(ui, task, track, prep, cancel_ev, args, kwargs, basis):
    selected = None
    if prep:
        cancel_ev.merge_continuity = ui._load_settings().get('merge_continuity') is True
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


def _validate_job_source(ui, tl_state, task, source, button, public, request, video, start_task_id, start_track_id):
    workspace_video = stamp = input_stamp = None
    if isinstance(video, dict):
        video = video.get("path") or video.get("name")
    # File 是工作区共享上传框；换页后可能仍显示上一个素材，只能作为兼容性校验。
    known = (source.get('video'), (task or {}).get('input_path'), (task or {}).get('video_path'),
             (task or {}).get('_scene_input'))
    if source.get("expired") or (public and video and (not task or video not in known)):
        yield {button: gr.skip()}
        return
    prep = button == "p_run"
    log_key = "p_log" if prep else "log"
    session = _model_session(request) if public else None
    if (ui.SCENE_LAB or session) and (not task or tl_state.get("active_task") != start_task_id
                                  or task.get("active_track") != start_track_id or not task.get("video_path")):
        yield {log_key: "⚠️ 请先导入视频", "agent_prog": ""}
        return
    if task:
        video = task.get('input_path') or task.get('video_path') or source.get('video') or video
    if session:
        workspace_video = task['video_path']
        stamp = _local_stamp(workspace_video)
        if stamp is None:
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
