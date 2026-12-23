"""Local-only model settings. The browser selects a key, never a path or URL."""
from html import escape
import json
import os
import sys
import threading

import gradio as gr

from .. import bootstrap, model_fetch, model_guide, runtime_setup
from .weight_panel_transfer import TransferProgress, _message, _meter, _notice, _problem

_LABELS = {'mobile': 'CPUBone-Nano · 合并预筛', 'viclip': 'ViCLIP · 精细合并',
           'wemm': 'WeMM · 选片与评估'}
_guard = model_fetch.guard
_active = model_fetch.active


def _runtime_note():
    space = '预留数 GB。' if sys.platform == 'darwin' else 'NVIDIA 显卡请预留 30 GB。'
    return '需安装 AI 组件。' + space + '安装时请勿退出。'


def _runtime_text(text):
    if text.startswith('独立 PyTorch') and text.endswith('运行库已就绪。'):
        return 'AI 组件已就绪'
    return (text.replace('独立 PyTorch 运行库和推理依赖', 'PyTorch 和相关组件')
            .replace('独立 PyTorch', 'PyTorch').replace('PyTorch 运行库', 'AI 组件（PyTorch）')
            .replace('推理依赖', '相关组件').replace('依赖包', '安装包')
            .replace('在独立进程中验证 PyTorch 和相关组件', '检查 AI 组件是否安装成功')
            .replace('模型权重', '模型文件').replace('另一进程', '另一个程序'))


def mobile_status():
    return model_fetch.mobile_status()


def _status(key):
    return mobile_status() if key == 'mobile' else model_fetch.status(key)


def _brief(key):
    text = _status(key).removeprefix(model_guide.NAMES[key] + ' ')
    if '已就位' in text:
        return '文件已齐全'
    if '已找到本地文件' in text or '缺少清单' in text:
        return '可离线导入'
    if '需下载约 ' in text:
        return '待下载 · 约 ' + text.split('需下载约 ', 1)[1]
    if '缺少权重' in text:
        return text.replace('缺少权重', '待下载')
    if '正在下载' in text:
        return '正在处理…'
    return _problem(text, '暂时无法检查，请重试')


def _auto_status(event):
    return '正在取消下载…' if event.is_set() else '当前任务正在准备模型…'


def _runtime_view(phase, text):
    clock = gr.update(active=phase == 'running')
    text = _runtime_text(text)
    if phase == 'running':
        return gr.update(visible=False), _meter('AI 组件', text), clock
    if phase == 'ready':
        return gr.update(visible=False), escape(text), clock
    available = bootstrap.can_install_ai()
    if phase == 'failed':
        return gr.update(visible=available, value='重试安装 AI 组件'), escape(text.split('。请在')[0]), clock
    if not available:
        return gr.update(visible=False), escape(text or '请重启编辑器后再检查。'), clock
    if bootstrap.offline_requested():
        return gr.update(visible=True, value='离线安装 AI 组件'), '离线模式 · 仅用本地安装包', clock
    return gr.update(visible=True), 'ViCLIP 和 WeMM 需要 AI 组件。', clock


class _PanelActions:
    """One panel's fixed policy. Mutable selection and receipts live in each session's State."""

    def __init__(self, local_editor):
        self.local_editor = local_editor
        self.portable = os.getenv('HIGHLIGHT_PORTABLE') == '1'
        self.keys = ('mobile',) if self.portable else tuple(_LABELS)
        self.runtime_note_text = _runtime_note()

    def allowed(self, request):
        session = getattr(request, 'session_hash', None)
        return type(session) is str and bool(session.strip()) and self.local_editor(request)

    def valid_key(self, key):
        return type(key) is str and key in self.keys

    def statuses(self):
        return {key: _brief(key) for key in self.keys}

    def refresh(self, request: gr.Request, box=None, preferred=None):
        if not self.allowed(request):
            return '仅允许在本机打开设置。', gr.skip()
        if box is None:
            box = {}
        with _guard:
            if box.get('pending'):
                return gr.skip(), gr.skip()
            if request.session_hash in _active:
                event = _active[request.session_hash]
                if event is None:  # Non-cancellable dependency installation.
                    return gr.skip(), gr.skip()
                box['auto'] = request.session_hash
                if 'selected' not in box and self.valid_key(preferred):
                    box['selected'] = preferred
                    return _auto_status(event), gr.update(value=preferred)
                return _auto_status(event), gr.skip()
        statuses = self.statuses()
        # Only auto-select a missing model on the first opening.
        with _guard:
            first = 'selected' not in box
            needs_setup = (k for k in self.keys if statuses[k].startswith(('待下载', '可离线导入')))
            saved = preferred if self.valid_key(preferred) else None
            selected = box.get('selected') or saved or next(needs_setup, self.keys[0])
            box.update(selected=selected, statuses=statuses)
        return escape(statuses[selected]), gr.update(value=selected) if first else gr.skip()

    def clear_receipt(self, box, request: gr.Request):
        # A disk check never clears a failed transfer’s retry link.
        if not self.allowed(request):
            return gr.skip(), gr.skip()
        with _guard:
            if box.get('pending') or box.get('retry') or request.session_hash in _active:
                return gr.skip(), gr.skip()
            box.update(meter='', result_note='')
        return '', ''

    def watch_auto(self, box, key, request: gr.Request):
        # Cancellation is not release: wait for the job to relinquish its reservation.
        idle = gr.skip(), gr.skip(), gr.skip(), gr.update(active=False), gr.skip()
        if not self.allowed(request):
            return idle
        with _guard:
            if box.get('auto') != request.session_hash or box.get('pending'):
                return idle
            event = _active.get(request.session_hash)
            if event is not None:
                return _auto_status(event), '', '', gr.update(active=True), gr.update(interactive=False)
            box.pop('auto')
        # Read files once, outside the lock. The job may have failed or stopped.
        statuses = self.statuses()
        with _guard:
            if box.get('pending'):
                return idle
            event = _active.get(request.session_hash)
            if event is not None:  # The same job started preparing its next model.
                box['auto'] = request.session_hash
                return _auto_status(event), '', '', gr.update(active=True), gr.update(interactive=False)
            selected = box.get('selected') or (key if self.valid_key(key) else self.keys[0])
            box.update(selected=selected, statuses=statuses, meter='')
            retry = box.get('retry') == selected
            note = box.get('result_note', '') if retry else ''
        label = model_guide.RETRY if retry else model_guide.ACTION
        return escape(statuses[selected]), '', note, gr.update(active=False), gr.update(interactive=True, value=label)

    def choose_weight(self, key, box, request: gr.Request):
        if not self.allowed(request) or not self.valid_key(key):
            return '', ''
        with _guard:
            box['selected'] = key
            status = box.get('statuses', {}).get(key)
            note = box.get('result_note', '') if box.get('result_key') == key else ''
            if box.get('pending') or box.get('auto'):
                return gr.skip(), gr.skip()
        return escape(status or _brief(key)), note

    def show_location(self, key, box, request: gr.Request):
        # Paths are local-only outputs; initial values would leak through /config.
        if not self.allowed(request) or not self.valid_key(key):
            return ''
        with _guard:
            failed = box.get('retry') == key
            statuses = box.get('statuses')
        info = ''
        if not self.portable:
            info = '离线模式，不自动下载。' if bootstrap.offline_requested() else '缺少模型时自动下载，不上传素材。'
            if key != 'mobile' and runtime_setup.snapshot()[0] != 'ready':
                info += self.runtime_note_text
        return model_guide.location(key, self.keys, failed=failed, statuses=statuses, info=info)

    def begin_fetch(self, key, box, request: gr.Request):
        # Freeze the click selection before the queued fetch can run.
        if not self.allowed(request) or not self.valid_key(key):
            return None, gr.skip(), gr.skip(), gr.skip(), _message('请在本机编辑器选择模型。')
        meter = _meter(model_guide.NAMES[key], '准备中')
        with _guard:
            box.pop('auto', None)
            box.update(pending=True, cancelled=False, meter=meter, retry=None, selected=key, result_note='')
        return key, gr.update(active=True), gr.update(interactive=False), meter, ''

    def weight_tick(self, box, request: gr.Request, key=None):
        if not self.allowed(request):
            return gr.skip(), gr.skip(), gr.update(active=False), gr.skip()
        with _guard:
            if box.get('auto'):
                return gr.skip(), gr.skip(), gr.update(active=False), gr.skip()
            meter = box.get('meter', '')
            messages = json.dumps(box.get('messages', []), ensure_ascii=False)
            if box.get('pending'):
                return meter, messages, gr.skip(), gr.skip()
            retry = box.get('retry')
            if key and box.get('result_key') != key:
                meter = ''
        label = model_guide.RETRY if retry and key in (None, retry) else model_guide.ACTION
        return meter, messages, gr.update(active=False), gr.update(interactive=True, value=label)

    def fetch(self, key, request, progress, box):
        if not self.allowed(request) or not self.valid_key(key):
            return gr.skip(), _message('请在本机编辑器选择模型。')
        if box is None:
            box = {}
        name = model_guide.NAMES[key]
        event = threading.Event()
        with _guard:
            if box.pop('cancelled', False):
                box.update(pending=False, meter='')
                _notice(box, f'{name}：已取消下载。')
                return gr.skip(), _message('已取消下载。')
            if _active:
                box.update(pending=False, meter='')
                if None in _active.values():
                    return gr.skip(), _message('正在安装 AI 运行库…')
                return gr.skip(), _message('正在处理其他模型…')
            _active[request.session_hash] = event
            box.update(pending=True, meter=_meter(name, '检查本地文件', 0), retry=None, selected=key)
            _notice(box, f'{name}：开始检查')
        try:
            transfer = TransferProgress(key, name, box, progress, _guard)
            result = transfer.install(event)
            return transfer.finish(result, event, self.statuses())
        finally:
            with _guard:
                box['pending'] = False
                _active.pop(request.session_hash, None)

    def stop(self, request: gr.Request, box=None):
        if not self.allowed(request):
            return gr.skip()
        with _guard:
            event = _active.get(request.session_hash)
            if event is not None:
                event.set()
                if box is not None and not box.get('pending'):
                    box['auto'] = request.session_hash
                    return gr.skip()  # watch_auto owns the cancellation and terminal status.
                return _message('正在取消下载…')
            if box and box.get('pending'):
                # The browser may cancel before the queued fetch callback starts.
                box['cancelled'] = True
                return _message('正在取消下载…')
            if box and box.get('retry'):
                return gr.skip()  # A late cancel must not hide the failure reason.
            if None in _active.values() or (not self.portable and runtime_setup.snapshot()[0] == 'running'):
                return _message('不能取消 AI 组件安装。')
        return _message('当前没有下载任务。')

    def install_runtime(self, request, progress):
        if not self.allowed(request):
            return gr.skip(), '仅允许在本机编辑器安装。', gr.skip()
        with _guard:
            if _active:
                return gr.skip(), '正在安装或下载，请等候完成。', gr.skip()
            phase, text = runtime_setup.snapshot()
            if phase in ('running', 'ready') or not bootstrap.can_install_ai():
                return _runtime_view(phase, text)
            # None denotes a non-cancellable dependency install, not a weight transfer.
            _active[request.session_hash] = None
        try:
            if phase == 'failed' or (phase == 'skipped' and not bootstrap.offline_requested()):
                runtime_setup.start(retry=True)
                return _runtime_view(*runtime_setup.snapshot())
            progress(None, desc='正在安装 AI 组件，请勿退出编辑器…')
            mode = bootstrap.install_ai()
            return gr.update(visible=False), (
                f'AI 组件已安装（{escape(bootstrap.runtime_label(mode))}），请重启编辑器。'), gr.skip()
        except Exception as exc:
            # Never reflect pip arguments, server paths or remote errors into the page.
            return _runtime_view('failed', bootstrap.safe_error(exc))
        finally:
            with _guard:
                _active.pop(request.session_hash, None)

    def refresh_runtime(self, request: gr.Request, evt: gr.EventData = None):
        if not self.allowed(request):
            return gr.skip(), gr.skip(), gr.update(active=False)
        with _guard:
            if None in _active.values():
                return gr.skip(), '正在安装 AI 组件，请勿退出编辑器…', gr.skip()
        phase, text = runtime_setup.snapshot()
        if phase == 'ready' and evt is not None and isinstance(evt.target, gr.Button):
            # Announce completion on the last timer tick, not on every opening.
            return gr.update(visible=False), gr.update(visible=False), gr.update(active=False)
        return _runtime_view(phase, text)


def _runtime_controls(actions, check, quick):
    def install_runtime(request: gr.Request, progress=gr.Progress()):
        return actions.install_runtime(request, progress)

    phase, _ = runtime_setup.snapshot()
    available = phase not in ('running', 'ready') and bootstrap.can_install_ai()
    if phase not in ('running', 'ready', 'failed', 'skipped') and not available:
        return
    runtime_note = gr.HTML('正在检查 AI 组件…', elem_id='ai_runtime_note', elem_classes=['modal-desc'],
                           visible=phase != 'ready')
    runtime = gr.Button('安装 AI 组件', elem_id='ai_runtime_install', visible=available)
    runtime_clock = gr.Timer(1, active=False)
    outputs = [runtime, runtime_note, runtime_clock]
    runtime.click(install_runtime, None, outputs, api_visibility='private',
                  concurrency_limit=2, show_progress='minimal')
    gr.on([check.click, runtime_clock.tick], actions.refresh_runtime, None, outputs,
          trigger_mode='once', **quick)


def panel(local_editor):
    actions = _PanelActions(local_editor)
    keys = actions.keys

    def fetch(key, request: gr.Request, progress=gr.Progress(), box=None):
        return actions.fetch(key, request, progress, box)

    gr.HTML('<b>本地模型</b>', elem_id='weight_title')
    picker = gr.Dropdown([(_LABELS[k], k) for k in keys], value=keys[0], label='本地模型', show_label=False,
                         interactive=True, elem_id='weight_model', min_width=0)
    with gr.Row(elem_id='weight_actions'):
        download = gr.Button(model_guide.ACTION, elem_id='weight_install', variant='primary', min_width=90)
        check = gr.Button('检查状态', elem_id='weight_refresh', min_width=70)
        cancel = gr.Button('取消下载', elem_id='weight_cancel', min_width=70)
    summary = gr.HTML('正在检查…', elem_id='weight_status')
    meter = gr.HTML('', elem_id='weight_progress')
    note = gr.HTML('', elem_id='weight_note')
    location = gr.HTML('', elem_id='weight_location')
    mailbox = gr.Textbox(elem_id='weight_notice', elem_classes=['tl-hidden'], interactive=False,
                         show_label=False, container=False)
    selection, transfer = gr.State(), gr.State({})
    clock = gr.Timer(.2, active=False)
    quick = dict(queue=False, show_progress='hidden', api_visibility='private')

    # Programmatic defaults must not overwrite a user’s saved choice.
    read_choice = '() => [null, window.NLE?.modelChoice?.() ?? null]'
    save_choice = '(key) => { window.NLE?.modelChoice?.(key); return [key, null]; }'
    inspected = check.click(actions.refresh, [transfer, picker], [summary, picker],
                            js=None if actions.portable else read_choice, **quick)
    inspected.success(actions.clear_receipt, transfer, [meter, note], **quick)
    picker.input(actions.choose_weight, [picker, transfer], [summary, note], trigger_mode='always_last',
                  js=None if actions.portable else save_choice, **quick)
    begin = download.click(actions.begin_fetch, [picker, transfer],
                           [selection, clock, download, meter, note], **quick)
    finished = begin.success(fetch, [selection, transfer], [summary, note], concurrency_limit=2,
                             show_progress='hidden', api_visibility='private')
    # Gradio groups listeners by callback identity. Bind each shared method once.
    show_location = actions.show_location
    for update in (inspected.success, picker.input, finished.success):
        update(show_location, [picker, transfer], location, trigger_mode='always_last', **quick)
    gr.on([clock.tick, picker.input], actions.weight_tick, [transfer, picker],
          [meter, mailbox, clock, download], trigger_mode='once', **quick)
    stopped = cancel.click(actions.stop, transfer, note, **quick)
    auto_clock = gr.Timer(.35, active=False)
    watch_auto = actions.watch_auto
    for update in (inspected.success, stopped.success, auto_clock.tick):
        update(watch_auto, [transfer, picker], [summary, meter, note, auto_clock, download], **quick)
    if not actions.portable:
        _runtime_controls(actions, check, quick)
    return check
