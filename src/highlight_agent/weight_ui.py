"""Local-only, user-initiated installation. The browser selects a key, never a path or URL."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading

import gradio as gr

from .agent import shot_features
from . import bootstrap

_LABELS = {'mobile': 'MobileNet · 相邻切片合并', 'viclip': 'ViCLIP · 精细合并',
           'wemm': 'WeMM 2B · 高级处理与评估'}
_URL = 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth'
_RAW = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
_SIZE = 10306551
_guard = threading.Lock()
_active = {}
_RUNTIME_NOTE = ('智能镜头切、WeMM 和 ViCLIP 需要独立运行库。点击后联网从 PyPI 和 PyTorch 下载并校验，'
                 '自动选择 CPU 或 CUDA，保留离线包。含智能镜头切模型，不下载 WeMM 或 ViCLIP 权重。'
                 '请预留数 GB 磁盘空间，CUDA 版建议预留 30 GB。安装不能取消，完成后请重启编辑器。')


def _runtime_note():
    if sys.platform not in ('darwin', 'win32'):
        return _RUNTIME_NOTE
    mode = 'Intel Mac 使用 CPU。' if sys.platform == 'darwin' else '自动选择 CPU 或 NVIDIA CUDA，CUDA 版建议预留 30 GB。'
    return ('仅为 WeMM 和 ViCLIP 安装独立运行库，不含模型权重或智能镜头切。' + mode +
            '点击后联网下载并校验预编译依赖，保留离线包。安装不能取消，完成后请重启编辑器。')


def mobile_status():
    if sys.platform == 'win32':
        from . import weight_manager as wm
        return wm.status('mobile')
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
    from . import weight_manager as wm
    if sys.platform == 'win32':
        return wm.install('mobile', progress, cancel)
    from .mobile_restore import restore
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


def _status(key):
    if key == 'mobile':
        return mobile_status()
    from . import weight_manager as wm
    return wm.status(key)


def _summary(keys):
    return '\n\n'.join(_status(key) for key in keys)


def panel(local_editor):
    portable = os.getenv('HIGHLIGHT_PORTABLE') == '1'
    keys = ('mobile',) if portable else tuple(_LABELS)
    runtime_note_text = _runtime_note()

    def allowed(request):
        return request and request.session_hash and local_editor(request)

    def refresh(request: gr.Request):
        if not allowed(request):
            return '仅允许在本机打开设置。', gr.skip()
        statuses = {key: _status(key) for key in keys}
        summary = '\n\n'.join(statuses.values())
        missing = [key for key, text in statuses.items() if '缺少' in text]
        return summary, gr.update(value=missing[0]) if missing else gr.skip()

    def fetch(key, request: gr.Request, progress=gr.Progress()):
        if not allowed(request) or type(key) is not str or key not in keys:
            return gr.skip(), '请在本机编辑器选择模型。'
        from . import weight_manager as wm
        event = threading.Event()
        with _guard:
            if _active:
                if None in _active.values():
                    return gr.skip(), '正在安装独立 AI 运行库，请稍后再下载模型。'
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
            if None in _active.values():
                return '「取消下载」只用于模型权重，不能取消运行库安装。'
            event = _active.get(request.session_hash)
            if event is not None:
                event.set()
                return '正在取消，已安装的文件不会删除。'
        return '当前没有下载任务。'

    def install_runtime(request: gr.Request, progress=gr.Progress()):
        if not allowed(request):
            return gr.skip(), '仅允许在本机编辑器安装。'
        with _guard:
            if _active:
                return gr.skip(), '已有安装或下载任务，请等候完成。'
            if not bootstrap.can_install_ai():
                return gr.update(visible=False), '本机不适用或已有独立环境，未修改。'
            # None denotes a non-cancellable dependency install, not a weight transfer.
            _active[request.session_hash] = None
        try:
            progress(None, desc='正在安装独立 AI 运行库，请保持编辑器运行…')
            mode = bootstrap.install_ai()
            return gr.update(visible=False), (
                f'{mode.upper()} 运行库已就位，请重启编辑器。WeMM 和 ViCLIP 权重仍需按需下载。')
        except Exception:
            # Never reflect pip arguments, server paths or remote errors into Markdown.
            return gr.update(visible=bootstrap.can_install_ai()), (
                '独立运行库安装失败，请检查网络、磁盘空间、目录权限和已有环境。' + runtime_note_text)
        finally:
            with _guard:
                _active.pop(request.session_hash, None)

    def refresh_runtime(request: gr.Request):
        # Another browser tab or the CLI may have installed it since page load.
        if not allowed(request):
            return gr.skip(), gr.skip()
        with _guard:
            if None in _active.values() or bootstrap.can_install_ai():
                return gr.skip(), gr.skip()
            return gr.update(visible=False), '检测到独立环境或已有安装目录，请重启编辑器后检查。'

    gr.Markdown('**本地模型**　只补缺失文件，不上传视频。', elem_id='weight_title')
    summary = gr.Markdown('正在检查本地文件…', elem_id='weight_status')
    picker = gr.Dropdown([(_LABELS[k], k) for k in keys], value=keys[0], show_label=False,
                         interactive=True, elem_id='weight_model', min_width=0)
    with gr.Row(elem_id='weight_actions'):
        download = gr.Button('校验并下载', elem_id='weight_install', variant='primary', min_width=90)
        check = gr.Button('重新检查', elem_id='weight_refresh', min_width=70)
        cancel = gr.Button('取消下载', elem_id='weight_cancel', min_width=70)
    note = gr.Markdown('点击下载时才连接 PyTorch。' if portable else
                       '下载源：PyTorch、Hugging Face。仅点击下载时联网。', elem_id='weight_note')
    check.click(refresh, None, [summary, picker], queue=False, show_progress='hidden', api_name=False)
    download.click(fetch, picker, [summary, note], concurrency_limit=2, api_name=False)
    cancel.click(stop, None, note, queue=False, show_progress='hidden', api_name=False)
    if not portable and bootstrap.can_install_ai():
        runtime_note = gr.Markdown(runtime_note_text, elem_id='ai_runtime_note', elem_classes=['modal-desc'])
        runtime = gr.Button('安装独立 AI 运行库', elem_id='ai_runtime_install')
        runtime.click(install_runtime, None, [runtime, runtime_note], api_visibility='private',
                      concurrency_limit=2, show_progress='minimal')
        check.click(refresh_runtime, None, [runtime, runtime_note], api_visibility='private',
                    queue=False, show_progress='hidden')
    return check
