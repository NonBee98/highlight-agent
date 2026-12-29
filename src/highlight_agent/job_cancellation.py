"""编辑器进程共享处理槽；只有作业所有者在收完线程和临时文件后归还。"""
import json
import os
import secrets
import shutil
import tempfile
import threading

import gradio as gr

from .agent import acceleration as accel
from .frontend.editor_sessions import _model_session
from .workspace_sessions import current_page, runs_dir


# 一个服务可同时构建多个 Gradio 应用；各应用的项目表独立，重任务互斥。
_resource = threading.Lock()
BUSY_MESSAGE = "⚠️ 已有项目正在处理，请等待完成或在原页面取消。"


def _job_register(ui, task_id, source=None):
    with ui._job_lock:
        page = current_page()
        if (page and page.closing) or (source and source.get("expired")) or ui._TASK_JOBS:
            return None
        ev = threading.Event()
        accel.bind(ev)
        ev._highlight_lora = vars(ui).get("_wemm_lora")
        ev.source = source
        if task_id is None:
            # 兼容旧调用：仅取设备快照，不代表一项可执行的编辑器任务。
            return ev
        if page:
            ev.owner = page
            ev.runs_dir = runs_dir(ui)
        if not _resource.acquire(blocking=False):
            return None
        ev.owns_resource = True
        ui._TASK_JOBS[task_id] = ev
        return ev


def _job_finish(ui, task_id, owner=None):
    with ui._job_lock:
        ev = ui._TASK_JOBS.get(task_id)
        if ev is None or (owner is not None and owner is not ev):
            return
        # 关项目只发停止信号，不替生成器回收线程、解绑模型或释放处理槽。
        if getattr(ev, 'managed', False) or any(t.is_alive() for t in getattr(ev, 'workers', ())):
            return
        del ui._TASK_JOBS[task_id]
        if hasattr(ev, 'ensure_model'):
            del ev.ensure_model, ev.model_events, ev.model_pending
        if getattr(ev, 'owns_resource', False):
            ev.owns_resource = False
            _resource.release()


def _retire_source(ui, state):
    if state is None:
        return
    with ui._job_lock:
        source = state.setdefault('_source', {})
        source['expired'] = True
        for ev in ui._TASK_JOBS.values():
            if ev.source is source:
                ev.set()


def job_cancel(ui, task_id):
    """服务端关项目使用，调用方在同一锁内核实 source。"""
    with ui._job_lock:
        ev = ui._TASK_JOBS.get(task_id)
        if ev is not None:
            ev.set()


def issue_ticket(ev, session, task_id, prep):
    ev.page = session
    ev.ticket = json.dumps(['prep' if prep else 'advanced', task_id, secrets.token_hex(16)],
                           separators=(',', ':'))
    return ev.ticket


def on_job_cancel(ui, text, state, request: gr.Request):
    """取消桥无状态输出。不能从当前项目推断是哪一次点击，也不能用新票补旧请求。"""
    page = _model_session(request)
    if not page or not isinstance(text, str) or not 0 < len(text) <= 512 or not state:
        return
    with ui._job_lock:
        tid = state.get('active_task')
        ev = ui._TASK_JOBS.get(tid)
        if (ev is not None and ev.source is not None and ev.source is state.get('_source')
                and not ev.source.get('expired')
                and getattr(ev, 'page', None) == page and getattr(ev, 'ticket', None) == text
                and not getattr(ev, 'committed', False) and any(t['id'] == tid for t in state['tasks'])):
            ev.set()


def start_worker(ev, target, *args):
    if ev.is_set():
        raise InterruptedError
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    if not hasattr(ev, 'workers'):
        ev.workers = []
    ev.workers.append(thread)


def job_folder(ev, root, prefix):
    path = tempfile.mkdtemp(dir=root, prefix=prefix)
    ev.scratch = path, os.lstat(path)
    return path


def _discard_partial(ev):
    if not hasattr(ev, 'scratch') or getattr(ev, 'committed', False):
        return
    path, created = ev.scratch
    try:
        if os.path.samestat(created, os.lstat(path)) and not os.path.islink(path):
            shutil.rmtree(path)
    except OSError:
        # 只清理自己创建的目录；被占用或替换时不能按输出文件名扩大清理范围。
        pass


def finish_workers(ui, task_id, ev):
    # join 期间不得占着 _job_lock：取消请求、项目切换及其他页面的忙碌回执仍要可用。
    cancelled = ev.is_set()
    ev.set()
    for worker in getattr(ev, 'workers', ()):
        worker.join()
    if cancelled:
        _discard_partial(ev)
    with ui._job_lock:
        ev.managed = False
        ui._job_finish(task_id, ev)
