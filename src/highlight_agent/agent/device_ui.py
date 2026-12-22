"""Shared device defaults, safe status messages and the local editor's device picker.

Do not import Gradio on the CLI path. Hardware identity, inventory and event
snapshots belong to acceleration; no model or encoder runs in the picker.
"""
import html
import threading

from . import acceleration as accel

DEFAULT_DEVICE = 'auto'
DEFAULT_STRATEGY = 'scene_cut'
SETTING = 'accel_device'
NOT_READY = '设备不可用或不支持此操作。请在「设置 → 通用 → 加速设备」重新检测或选 CPU。'
CLI_NOT_READY = '加速设备无效、未就绪或不支持此操作。请用 highlight devices 查看设备，或指定 --device cpu。'
_STAGES = {'encode': '视频编码', 'decode': '视频解码', 'wemm': 'WeMM', 'viclip': 'ViCLIP',
           'transnet': 'TransNet', 'mobile': 'CPUBone-Nano'}

CSS = """
#nle-tab #general_pop_wrap .modal-body { --panel-gap: 10px; }
#nle-tab #general_pop_wrap #accel_row { align-items: flex-end !important; gap: 10px !important; }
#nle-tab #general_pop_wrap #accel_refresh { height: 36px; min-height: 36px; font-size: 13px; }
#nle-tab #general_pop_wrap #accel_status:not(:has([role=status]:not(:empty))) { display: none !important; }
#nle-tab #general_pop_wrap #accel_status [role=status] {
  font-size: 13px; line-height: 19px; color: var(--panel-muted); overflow-wrap: anywhere;
}
"""


def check_device(cancel, *, model=False):
    # Fail early for a removed card or a video-only adapter selected for CUDA.
    # In particular do not let these become generic model/credential errors.
    if accel.selected(cancel) not in (DEFAULT_DEVICE, 'cpu'):
        accel.candidates(cancel, model=model)


class MpsMemoryError(accel.DeviceError):
    """WeMM MPS worker reported a memory constraint on the selected device."""


def device_message(exc):
    # Some existing workers deliberately wrap errors with `raise ... from None`.
    # Inspect types only; never forward a command, path or device ID.
    for _ in range(8):
        if isinstance(exc, MpsMemoryError):
            return 'WeMM：Apple GPU 统一内存不足或超出预算。请关闭其他应用后重试，或在「设置 → 通用 → 加速设备」选 CPU。'
        if isinstance(exc, accel.DeviceError):
            return NOT_READY
        if exc is None:
            break
        exc = exc.__cause__ or exc.__context__
    return None


def device_error(exc):
    return device_message(exc) is not None


def add_report(result, cancel):
    """Preserve the old CLI JSON when no stage has reported a device."""
    devices = accel.report(cancel)
    if devices:
        result['devices'] = devices


def usage(cancel):
    """Only successful stages, never the configured preference as a result."""
    report = accel.report(cancel)
    parts = [f'{name}：{report[key]}' for key, name in _STAGES.items() if report.get(key)]
    return '\n实际设备 · ' + ' ｜ '.join(parts) if parts else ''


def device_options(refresh=False):
    try:
        choices = accel.choices(refresh=refresh)
        return choices, {d.key: d.kind for d in accel.inventory()}
    except (accel.DeviceError, OSError):
        return [('自动 · GPU 优先', DEFAULT_DEVICE), ('CPU', 'cpu')], {}


def _status(value, kinds, portable):
    if value == 'cpu':
        return ''
    if value == DEFAULT_DEVICE and not kinds:
        return '未检测到可用显卡，使用 CPU。'
    if value != DEFAULT_DEVICE and value not in kinds:
        return '显卡不可用，请重新检测或更换设备。'
    if (not portable and accel.apple_silicon() and 'videotoolbox' in kinds.values()):
        return ('本地 AI 优先使用 MPS，不可用时使用 CPU。' if value == DEFAULT_DEVICE
                else '本地 AI 使用 MPS，不可用时停止。')
    if value == DEFAULT_DEVICE:
        return '本地 AI 使用 CPU。' if not portable and 'cuda' not in kinds.values() else ''
    if not portable and kinds[value] != 'cuda':
        return '此显卡仅加速视频。本地 AI 请选择「自动」或 CPU。'
    return '显卡不可用时停止，不自动换卡。'


def panel(app, local_editor, saved, save, *, portable=False):
    import gradio as gr

    lock = threading.Lock()
    choices, kinds = device_options()
    warning = ''
    # Restore once per process. A late page load must never change another
    # tab's choice, write a setting, or re-enable a previously missing GPU.
    try:
        if type(saved) is not str or saved not in {key for _, key in choices}:
            raise accel.DeviceError('设备设置无效')
        value = accel.select(saved)
    except (accel.DeviceError, OSError):
        value = accel.select('cpu')
        warning = '原设备不可用，已使用 CPU。请重新选择显卡。'

    def status(value, kinds, notice=''):
        text = notice or warning or _status(value, kinds, portable)
        return '<div role="status" aria-live="polite">' + html.escape(text) + '</div>'

    with gr.Row(elem_id='accel_row'):
        picker = gr.Dropdown(choices, value=value, elem_id='accel_device', label='加速设备',
                             interactive=False, filterable=False, allow_custom_value=False,
                             min_width=0, scale=1)
        refresh = gr.Button('重新检测', elem_id='accel_refresh', scale=0, min_width=86)
    info = gr.HTML(status(value, kinds), elem_id='accel_status')

    def view(options, notice=''):
        choices, kinds = options
        current = accel.preference()
        # A hot-unplug is not consent to select CPU, another GPU or auto.
        value = current if current in {key for _, key in choices} else None
        return gr.update(choices=choices, value=value, interactive=True), status(current, kinds, notice)

    def allowed(request):
        return request and request.session_hash and local_editor(request)

    def load(request: gr.Request):
        if not allowed(request):
            return gr.skip(), status(None, {}, '仅允许在本机编辑器选择加速设备。')
        with lock:
            if warning:
                gr.Warning(warning, title='加速设备')
            return view(device_options())

    def detect(request: gr.Request):
        if not allowed(request):
            return gr.skip(), gr.skip()
        with lock:
            return view(device_options(refresh=True))

    def change(key, request: gr.Request):
        nonlocal warning
        if not allowed(request):
            return gr.skip(), gr.skip()
        with lock:
            options = device_options()
            if type(key) is not str or key not in {k for _, k in options[0]}:
                return view(options, '设备无效，请重新选择或检测。')
            try:
                selected = accel.select(key)
            except (accel.DeviceError, OSError):
                return view(device_options(), '切换失败，请重新检测。')
            warning = ''
            if not save(selected):
                warning = '设置未保存，设备切换仅本次有效。'
            return view(options)

    outputs = [picker, info]
    events = dict(queue=False, show_progress='hidden', api_visibility='private')
    # A Gradio warning on a nonqueued endpoint is printed only to the console.
    # Only a stale startup selection needs a queued page-load notification.
    app.load(load, None, outputs, **dict(events, queue=bool(warning)))
    refresh.click(detect, None, outputs, **events)
    # Dropdown.preprocess echoes rejected input and all option values. Bypass
    # that diagnostic; validate the exact token against our own current list.
    picker.input(change, picker, outputs, preprocess=False, trigger_mode='always_last', **events)
    return picker, info, refresh