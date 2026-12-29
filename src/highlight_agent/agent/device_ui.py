"""Shared device defaults, safe status messages and the local editor's device picker.

Do not import Gradio on the CLI path. Hardware identity, inventory and event
snapshots belong to acceleration; no model or encoder runs in the picker.
"""
import html
import re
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
    from .wemm_lora import LoRAError

    for _ in range(8):
        if isinstance(exc, LoRAError):
            return 'WeMM：LoRA 不可用，请在「设置 → 通用」重新选择或卸载。'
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


def _usage_line(parts):
    return '实际设备 · ' + ' ｜ '.join(parts)


def usage(cancel, *, omit_wemm=False):
    """Only successful stages, never the configured preference as a result."""
    report = accel.report(cancel)
    if omit_wemm:
        report.pop('wemm', None)
    parts = [f'{name}：{report[key]}' for key, name in _STAGES.items() if report.get(key)]
    return '\n' + _usage_line(parts) if parts else ''


def wemm_choice(cancel):
    # selected() 在无任务快照时回读当前偏好，不能用它还原本轮选择。
    key = getattr(cancel, '_highlight_device_key', None)
    if type(key) is not str:
        return None
    if re.fullmatch(r'gpu_[0-9a-f]{32}', key):
        return '指定显卡'
    return {'auto': '自动', 'cpu': 'CPU'}.get(key)


_WEMM_REASONS = frozenset({
    '可用显存不足，已切换', '显卡不支持原生 BF16，已切换', 'PyTorch 不支持 CUDA，已切换',
    '显卡绑定失败，已切换', '显卡身份核验失败，已切换', '显卡加载失败，已切换',
    'CUDA 不可用，已切换', 'MPS 统一内存不足，已回退', 'MPS 不可用，已回退',
})


def verified_model_name(device, info):
    """名称只能取自本轮绑定的枚举记录，worker 文本仅用于确认一致。"""
    from .wemm_devices import safe_model_name

    if device is None or info.get('device') != f'{device.kind}:0':
        return ''
    if device.kind == 'cuda':
        if not (accel._valid_uuid(device.uuid) and type(device.index) is int and 0 <= device.index < 10000):
            return ''
    elif device.kind != 'mps' or device.index != 0 or device.uuid:
        return ''
    name = safe_model_name(device.name)
    return name if name and name == safe_model_name(info.get('gpu')) else ''


def note_wemm(cancel, device, info, detail='', *, switch=''):
    """在任务握手通过后才发事件。物理序号只能来自同名、已绑定的设备字段。"""
    from .wemm_devices import diagnostic_fields

    if cancel is None or not isinstance(info, dict):
        return
    fields = diagnostic_fields(info)
    logical = fields.get('device')
    if not logical or logical.partition(':')[0] != device.kind:
        return
    name = verified_model_name(device, info)
    verified = device.kind == 'cuda' and bool(name)
    parts = []
    if verified:
        parts.append(f'GPU {device.index}')
    if name:
        parts.append(name)
    parts.append('CPU' if logical == 'cpu' else logical)
    precision = {'torch.bfloat16': 'BF16', 'torch.float16': 'FP16', 'torch.float32': 'FP32'}
    if dtype := fields.get('dtype'):
        parts.append(precision[dtype])
    if type(fields.get('lora_layers')) is int and fields['lora_layers'] > 0:
        parts.append('LoRA 已合并')
    label = ' · '.join(parts)
    if type(switch) is str and switch in _WEMM_REASONS:
        label += f'（{switch}）'
    # CLI 和旧摘要同样不能在降级时把未核准的物理序号写回去。
    if verified or device.kind == 'cpu':
        safe_detail = detail if type(detail) is str and (detail == 'BF16' or detail in _WEMM_REASONS) else ''
        accel.note(cancel, 'wemm', device, safe_detail)
    else:
        accel._record_usage(cancel, 'wemm', label)
    events = getattr(cancel, 'wemm_events', None)
    if events is not None:
        line = _usage_line([f'{_STAGES["wemm"]} 推理：{label}'])
        events.put(('wemm_device', ((device.key, logical), line)))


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
