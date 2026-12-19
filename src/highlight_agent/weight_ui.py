"""Local-only, user-initiated installation. The browser selects a key, never a path or URL."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading

import gradio as gr

from .agent import shot_features

_LABELS = {'mobile': 'MobileNet · 相邻切片合并', 'viclip': 'ViCLIP · 精细合并',
           'wemm': 'WeMM 2B · 高级处理与评估'}
_URL = 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth'
_RAW = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
_SIZE = 10306551
_guard = threading.Lock()
_active = {}


def mobile_status():
    target = shot_features._MODEL
    try:
        if target.resolve() != target or target.is_symlink():
            return 'MobileNet 路径异常，未写入'
        if not target.exists():
            return 'MobileNet 缺少权重，需下载约 10.3 MB'
        if target.is_file() and target.stat().st_size == 3706203:
            with target.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() == shot_features._SHA:
                    return 'MobileNet 已就位，校验通过'
        return 'MobileNet 校验失败，请移走异常文件再下载'
    except OSError:
        return 'MobileNet 无法读取，请检查文件权限'


def _mobile(progress, cancel):
    from .mobile_restore import restore
    from . import weight_manager as wm
    target = shot_features._MODEL
    if target.resolve() != target or target.is_symlink() or target.exists():
        return mobile_status()
    if not target.parent.is_dir():
        return '模型目录不存在，请检查安装位置'
    with tempfile.TemporaryDirectory(prefix='.mobile-', dir=target.parent) as tmp:
        raw = Path(tmp) / 'weights.pth'
        wm.download(_URL, raw, _RAW, _SIZE, lambda f, t: progress(.85*f, t), cancel)
        if cancel.is_set():
            return '已取消下载'
        progress(.9, '校验并转换 MobileNet 特征模型')
        data = restore(raw.read_bytes())
        if hashlib.sha256(data).hexdigest() != shot_features._SHA:
            return '模型完整性校验失败，未安装'
        ready = Path(tmp) / 'model.onnx'
        with ready.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if cancel.is_set():
            return '已取消下载'
        if target.parent.resolve() != target.parent:
            return '模型目录已变化，已停止'
        try:
            os.link(ready, target)
        except FileExistsError:
            return mobile_status()
    return 'MobileNet 下载完成，' + mobile_status()


def _summary(keys):
    from . import weight_manager as wm
    return '\n\n'.join(mobile_status() if k == 'mobile' else wm.status(k) for k in keys)


def panel(local_editor):
    keys = ('mobile',) if os.getenv('HIGHLIGHT_PORTABLE') == '1' else tuple(_LABELS)

    def allowed(request):
        return request and request.session_hash and local_editor(request)

    def refresh(request: gr.Request):
        if not allowed(request):
            return '仅允许在本机打开设置。', gr.skip()
        from . import weight_manager as wm
        summary = _summary(keys)
        missing = [k for k in keys if '缺少' in (mobile_status() if k == 'mobile' else wm.status(k))]
        return summary, gr.update(value=missing[0]) if missing else gr.skip()

    def fetch(key, request: gr.Request, progress=gr.Progress()):
        if not allowed(request) or type(key) is not str or key not in keys:
            return gr.skip(), '请在本机编辑器选择模型。'
        from . import weight_manager as wm
        event = threading.Event()
        with _guard:
            if _active:
                return gr.skip(), '已有模型正在下载或校验。'
            _active[request.session_hash] = event
        try:
            def report(fraction, text):
                progress(fraction, desc=text)
            try:
                result = _mobile(report, event) if key == 'mobile' else wm.install(key, report, event)
            except wm.WeightError as exc:
                result = str(exc)
            except (ValueError, OSError, RuntimeError):
                result = '安装失败，请检查磁盘、权限或文件完整性后重试。'
            return _summary(keys), result
        finally:
            with _guard:
                _active.pop(request.session_hash, None)

    def stop(request: gr.Request):
        if not allowed(request):
            return gr.skip()
        with _guard:
            event = _active.get(request.session_hash)
            if event is not None:
                event.set()
                return '正在取消，已安装的文件不会删除。'
        return '当前没有下载任务。'

    gr.Markdown('**本地模型**　只补缺失文件，不上传视频。', elem_id='weight_title')
    summary = gr.Markdown('正在检查本地文件…', elem_id='weight_status')
    picker = gr.Dropdown([(_LABELS[k], k) for k in keys], value=keys[0], show_label=False,
                         interactive=True, elem_id='weight_model', min_width=0)
    with gr.Row(elem_id='weight_actions'):
        download = gr.Button('校验并下载', elem_id='weight_install', variant='primary', min_width=90)
        check = gr.Button('重新检查', elem_id='weight_refresh', min_width=70)
        cancel = gr.Button('取消下载', elem_id='weight_cancel', min_width=70)
    note = gr.Markdown('下载源：PyTorch、Hugging Face。仅点击下载时联网。', elem_id='weight_note')
    check.click(refresh, None, [summary, picker], queue=False, show_progress='hidden', api_name=False)
    download.click(fetch, picker, [summary, note], concurrency_limit=2, api_name=False)
    cancel.click(stop, None, note, queue=False, show_progress='hidden', api_name=False)
    return check
