"""Server-side file grants for the local WeMM worker. No path-bearing browser inputs."""
from html import escape
import threading
import uuid

import gradio as gr

from .. import project_folder
from ..agent import wemm_lora as lora
from .editor_sessions import _model_session

_KEY = 'wemm_lora'
_BROKEN = object()
_BUSY = '正在处理，请等任务结束后再切换。'
_STALE = '其他页面已更改 LoRA，已刷新当前选择。'


def _allowed(request):
    return bool(_model_session(request)) and not any(
        str(name).lower() == 'forwarded' or str(name).lower().startswith('x-forwarded-')
        for name in request.headers)


def _init(ui):
    ui._lora_lock = threading.Lock()
    ui._lora_generation = uuid.uuid4().hex
    try:
        ui._wemm_lora = lora.restore(ui._UI_SETTINGS.get(_KEY))
    except lora.LoRAError:
        # Never silently run the stock model if an explicit saved selection is malformed.
        ui._wemm_lora = _BROKEN


def _view(ui, notice=''):
    with ui._job_lock:
        chosen = ui._wemm_lora
        if chosen is None:
            status = '原版 · 未加载 LoRA'
        elif chosen is _BROKEN:
            status = '配置无效，请重新选择或卸载。'
        else:
            path = escape(project_folder.display(chosen.path), quote=True)
            status = f'<span style="overflow-wrap:anywhere">{path}</span> · {chosen.sha256[:8]}'
        if notice:
            status += f'<br><span role="status" style="color:#ebbb78">{escape(notice)}</span>'
        return (f'<div aria-live="polite">{status}</div>',
                gr.update(value='选择 LoRA 文件' if chosen is None else '替换 LoRA', interactive=True),
                gr.update(interactive=chosen is not None), ui._lora_generation)


def _change(ui, generation, remove):
    if not ui._lora_lock.acquire(blocking=False):
        return _view(ui, '请先完成已有的文件选择。')
    try:
        with ui._job_lock:
            if generation != ui._lora_generation:
                return _view(ui, _STALE)
            if ui._TASK_JOBS:
                return _view(ui, _BUSY)
        chosen = None
        if not remove:
            try:
                path = project_folder.choose_lora()
                if path is None:
                    return _view(ui)
                chosen = lora.select(path)
            except lora.LoRAError as exc:
                return _view(ui, str(exc))
            except (ValueError, OSError):
                return _view(ui, '请在本机选择 .safetensors 文件。')
        with ui._job_lock:
            if ui._TASK_JOBS:
                return _view(ui, _BUSY)
            if chosen == ui._wemm_lora:
                return _view(ui)
            value = chosen._asdict() if chosen is not None else None
            if not ui._save_settings({_KEY: value}):
                return _view(ui, '未能保存，原选择不变。')
            ui._wemm_lora = chosen
            ui._lora_generation = uuid.uuid4().hex
            ui._discard_wemm()
            return _view(ui, '已选定，下次加载模型时合并。' if chosen else '已恢复原版，文件已保留。')
    finally:
        ui._lora_lock.release()


def panel(ui):
    _init(ui)
    with gr.Column(min_width=0, elem_classes=['detail-card', 'detail-chip'], elem_id='wemm_lora_card'):
        gr.HTML('<h3>WeMM LoRA</h3>', elem_classes=['detail-heading'])
        status = gr.HTML('读取中…', elem_id='wemm_lora_status', min_width=0)
        with gr.Row():
            choose = gr.Button('选择 LoRA 文件', interactive=False, elem_id='wemm_lora_select', min_width=125)
            unload = gr.Button('卸载', interactive=False, elem_id='wemm_lora_unload', min_width=80)
        gr.Markdown('选择 .safetensors 文件，同目录需有 adapter_config.json。', elem_classes=['modal-desc'])
    version = gr.State(None)
    outputs = [status, choose, unload, version]
    events = dict(queue=False, show_progress='hidden', api_visibility='private')

    def load_lora(request: gr.Request):
        return _view(ui) if _allowed(request) else tuple(gr.skip() for _ in outputs)

    def select_lora(generation, request: gr.Request):
        if not _allowed(request):
            return tuple(gr.skip() for _ in outputs)
        return _change(ui, generation, False)

    def unload_lora(generation, request: gr.Request):
        if not _allowed(request):
            return tuple(gr.skip() for _ in outputs)
        return _change(ui, generation, True)

    ui.app.load(load_lora, None, outputs, **events)
    choose.click(select_lora, version, outputs, **events)
    unload.click(unload_lora, version, outputs, **events)
