"""Local-only model settings. The browser selects a key, never a path or URL."""
from html import escape
import json
import os
import re
import sys
import threading

import gradio as gr

from . import bootstrap, model_fetch, model_guide, runtime_setup

_LABELS = {'mobile': 'MobileNet · 快速合并', 'viclip': 'ViCLIP · 精细合并',
           'wemm': 'WeMM · 选片与评估'}
_NETWORK_STAGES = ('等待网络', '正在重试', '已恢复下载')
_guard = model_fetch.guard
_active = model_fetch.active


def _runtime_note():
    space = '请预留几 GB 空间。' if sys.platform == 'darwin' else '使用 NVIDIA 显卡时建议预留 30 GB 空间。'
    return '使用 ViCLIP 和 WeMM 需要先安装 AI 组件（PyTorch）。' + space + '安装期间请勿退出编辑器。'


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


def _problem(text, fallback='下载失败，请检查网络后重试'):
    if '证书' in text or 'TLS' in text:
        return '证书校验失败，请检查系统时间和网络'
    if '代理' in text:
        return '无法使用本机代理，请检查代理端口或关闭下载代理'
    if '下载源' in text:
        return '下载源设置有误，请检查 HIGHLIGHT_MODEL_SOURCE'
    status = re.search(r'HTTP ([45][0-9]{2})\b', text)
    if status:
        return f'下载服务器返回 HTTP {status[1]}，请稍后重试'
    if '超时' in text:
        return '网络超时'
    if '中断' in text or '断开' in text:
        return '网络连接中断'
    if '空间不足' in text:
        return '磁盘空间不足，请先清理空间'
    if '原版 vendor' in text:
        return '缺少 AI 组件，请先修复安装'
    if '未找到已校验' in text:
        return '安装失败，未找到模型文件'
    if any(s in text for s in ('校验失败', '不符', '损坏', '不完整')):
        return '文件校验失败，请先移走损坏的文件'
    if any(s in text for s in ('权限', '路径', '目录')):
        return '保存失败，请检查文件夹权限'
    return fallback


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


def _message(text):
    return f'<div class="weight-message">{escape(text)}</div>'


def _meter(name, stage, percent=None):
    value = '' if percent is None else f' value="{percent}"'
    number = '' if percent is None else f'<strong>{percent}%</strong>'
    return (f'<div class="weight-stage"><span>{name} · {escape(stage)}</span>{number}</div>'
            f'<progress aria-label="{name} 总进度" max="100"{value}></progress>')


def _notice(box, text):
    # Keep a short ordered tail, not a single replaceable message: a local check
    # or a failed transfer can finish before even the first browser tick.
    messages = box.setdefault('messages', [])
    messages.append((messages[-1][0] + 1 if messages else 1, '本地模型 · ' + text))
    del messages[:-32]


def panel(local_editor):
    portable = os.getenv('HIGHLIGHT_PORTABLE') == '1'
    keys = ('mobile',) if portable else tuple(_LABELS)
    runtime_note_text = _runtime_note()

    def allowed(request):
        session = getattr(request, 'session_hash', None)
        return type(session) is str and bool(session.strip()) and local_editor(request)

    def auto_status(event):
        # The job owns its progress and log. The picker is not its model key.
        return '正在取消下载…' if event.is_set() else '当前任务正在准备模型，进度见时间轴。'

    def refresh(request: gr.Request, box=None, preferred=None):
        if not allowed(request):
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
                if 'selected' not in box and type(preferred) is str and preferred in keys:
                    box['selected'] = preferred
                    return auto_status(event), gr.update(value=preferred)
                return auto_status(event), gr.skip()
        statuses = {k: _brief(k) for k in keys}
        # Only the very first opening auto-selects a missing model.
        with _guard:
            first = 'selected' not in box
            needs_setup = (k for k in keys if statuses[k].startswith(('待下载', '可离线导入')))
            saved = preferred if type(preferred) is str and preferred in keys else None
            selected = box.get('selected') or saved or next(needs_setup, keys[0])
            box.update(selected=selected, statuses=statuses)
        return escape(statuses[selected]), gr.update(value=selected) if first else gr.skip()

    def clear_receipt(box, request: gr.Request):
        # A fresh disk check supersedes the last success/cancel receipt, but
        # never interrupts a transfer or hides a failure and its retry link.
        if not allowed(request):
            return gr.skip(), gr.skip()
        with _guard:
            if box.get('pending') or box.get('retry') or request.session_hash in _active:
                return gr.skip(), gr.skip()
            box.update(meter='', result_note='')
        return '', ''

    def watch_auto(box, key, request: gr.Request):
        # A job never returns through fetch(). Wait for it to release its
        # reservation, not merely acknowledge a cancellation request via set().
        idle = gr.skip(), gr.skip(), gr.skip(), gr.update(active=False), gr.skip()
        if not allowed(request):
            return idle
        with _guard:
            if box.get('auto') != request.session_hash or box.get('pending'):
                return idle
            event = _active.get(request.session_hash)
            if event is not None:
                return auto_status(event), '', '', gr.update(active=True), gr.update(interactive=False)
            box.pop('auto')
        # Read files once, outside the lock. The job may have failed or stopped.
        statuses = {k: _brief(k) for k in keys}
        with _guard:
            if box.get('pending'):
                return idle
            event = _active.get(request.session_hash)
            if event is not None:  # The same job started preparing its next model.
                box['auto'] = request.session_hash
                return auto_status(event), '', '', gr.update(active=True), gr.update(interactive=False)
            selected = box.get('selected') or (key if type(key) is str and key in keys else keys[0])
            box.update(selected=selected, statuses=statuses, meter='')
            retry = box.get('retry') == selected
            note = box.get('result_note', '') if retry else ''
        label = model_guide.RETRY if retry else model_guide.ACTION
        return escape(statuses[selected]), '', note, gr.update(active=False), gr.update(interactive=True, value=label)

    def choose_weight(key, box, request: gr.Request):
        if not allowed(request) or type(key) is not str or key not in keys:
            return '', ''
        with _guard:
            box['selected'] = key
            status = box.get('statuses', {}).get(key)
            note = box.get('result_note', '') if box.get('result_key') == key else ''
            if box.get('pending') or box.get('auto'):
                return gr.skip(), gr.skip()
        return escape(status or _brief(key)), note

    def show_location(key, box, request: gr.Request):
        # Never initialize HTML with the computer's path: initial values are in
        # /config. This output is not an input to any event or log callback.
        if not allowed(request) or type(key) is not str or key not in keys:
            return ''
        with _guard:
            failed = box.get('retry') == key
            statuses = box.get('statuses')
        info = '下载时只补缺少的文件，不上传视频。找不到文件夹时请按上方路径新建，不要覆盖同名文件。'
        if not portable:
            info += ('离线模式下不会自动下载。' if bootstrap.offline_requested() else '剪辑时会自动下载所需模型。')
            if key != 'mobile':
                info += 'AI 组件（PyTorch）已装好。' if runtime_setup.snapshot()[0] == 'ready' else runtime_note_text
        return model_guide.location(key, keys, failed=failed, statuses=statuses, info=info)

    def begin_fetch(key, box, request: gr.Request):
        # Freeze the selection at the click. Only this session's timer runs,
        # including while the settings overlay is closed. It never starts work.
        if not allowed(request) or type(key) is not str or key not in keys:
            return None, gr.skip(), gr.skip(), gr.skip(), _message('请在本机编辑器选择模型。')
        meter = _meter(model_guide.NAMES[key], '准备中')
        with _guard:
            box.pop('auto', None)
            box.update(pending=True, cancelled=False, meter=meter, retry=None, selected=key, result_note='')
        return key, gr.update(active=True), gr.update(interactive=False), meter, ''

    def weight_tick(box, request: gr.Request, key=None):
        if not allowed(request):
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

    def fetch(key, request: gr.Request, progress=gr.Progress(), box=None):
        if not allowed(request) or type(key) is not str or key not in keys:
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
                    return gr.skip(), _message('正在安装 AI 组件（运行库），请稍候。')
                return gr.skip(), _message('正在处理另一个模型，请稍候。')
            _active[request.session_hash] = event
            box.update(pending=True, meter=_meter(name, '检查本地文件', 0), retry=None, selected=key)
            _notice(box, f'{name}：开始检查，只下载缺少的文件。')
        try:
            downloading = verified = False
            network_stage, last_percent = None, 0

            def report(fraction, text):
                nonlocal downloading, verified, network_stage, last_percent
                # model_fetch emits 1 only after publication and a fresh check.
                # Never infer success from a translated message or a rounded %.
                if progress is not None:
                    progress(fraction, desc=escape(text))
                verified = fraction == 1
                if verified:
                    return
                stage = re.sub(r'\s*·\s*[\d.]+%$', '', text.removeprefix(name + ' · '))
                network = next((s for s in _NETWORK_STAGES if stage.startswith(s)), None)
                # A resumed transfer can deliver another block before the next
                # browser tick. Keep the recovery label with the latest bytes.
                if network_stage == '已恢复下载' and stage.startswith('下载 '):
                    network = network_stage
                    stage = network + stage.removeprefix('下载')
                if fraction is not None:
                    last_percent = min(99, max(0, int(fraction * 100)))
                percent = last_percent if network or fraction is not None else None
                # Filename and byte counts are not needed next to the aggregate bar.
                label = re.sub(r'\s+(?:[\w.-]+\.(?:json|py|bin|pth|onnx|safetensors|jinja)|SHA256SUMS)'
                               r'(?:\s*·.*)?$', '', stage)
                with _guard:
                    box['meter'] = _meter(name, label, percent)
                    # Elapsed seconds belong in the meter; only the transition
                    # belongs in the log. A later stall starts a new transition.
                    if network and network != network_stage:
                        _notice(box, f'{name}：{stage}')
                    network_stage = network
                    if not downloading and stage.startswith('下载'):
                        _notice(box, f'{name}：正在下载缺少的文件。')
                        downloading = True

            try:
                result = model_fetch.install(key, report, event)
            except TimeoutError:
                verified = False
                result = '网络连接超时，下载失败。请检查网络后重试。'
            except (ConnectionError, InterruptedError):
                verified = False
                result = '网络连接中断，下载失败。请检查网络后重试。'
            except Exception:
                verified = False
                result = '下载失败，请检查剩余空间和文件夹权限后重试。'
            statuses = {k: _brief(k) for k in keys}
            with _guard:
                note_text = ''
                if verified:
                    stage = '下载完成' if downloading else '无需下载' if '无需下载' in result else '检查通过'
                    box['meter'] = _meter(name, stage, 100)
                else:
                    box['meter'] = ''
                    if event.is_set():
                        result = '已取消下载。'
                        note_text = _message(result)
                    else:
                        if '已取消下载' in result:
                            result = '下载中断，未完成安装。请检查网络后重试。'
                        box['retry'] = key
                        link = model_guide.official_link(key, '官网手动下载')
                        note_text = (f'<div class="weight-error" role="alert">{escape(_problem(result))}。'
                                     f'{link}后按下方说明保存，点「{model_guide.RETRY}」。</div>')
                failed = box.get('retry') == key
                message = result if result.startswith(name) else f'{name}：{result}'
                _notice(box, message + (' 也可以在「设置 → 通用 → 本地模型」手动下载。' if failed else ''))
                box.update(statuses=statuses, result_key=key, result_note=note_text)
                selected = box['selected']
            return escape(statuses[selected]), note_text if selected == key else ''
        finally:
            with _guard:
                box['pending'] = False
                _active.pop(request.session_hash, None)

    def stop(request: gr.Request, box=None):
        if not allowed(request):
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
            if None in _active.values() or (not portable and runtime_setup.snapshot()[0] == 'running'):
                return _message('不能取消 AI 组件安装。')
        return _message('当前没有下载任务。')

    def runtime_view(phase, text):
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
            return gr.update(visible=True, value='离线安装 AI 组件'), '离线模式，只用本地安装包。', clock
        return gr.update(visible=True), 'ViCLIP 和 WeMM 需要 AI 组件。', clock

    def install_runtime(request: gr.Request, progress=gr.Progress()):
        if not allowed(request):
            return gr.skip(), '仅允许在本机编辑器安装。', gr.skip()
        with _guard:
            if _active:
                return gr.skip(), '正在安装或下载，请等候完成。', gr.skip()
            phase, text = runtime_setup.snapshot()
            if phase in ('running', 'ready'):
                return runtime_view(phase, text)
            if not bootstrap.can_install_ai():
                return runtime_view(phase, text)
            # None denotes a non-cancellable dependency install, not a weight transfer.
            _active[request.session_hash] = None
        try:
            if phase == 'failed' or (phase == 'skipped' and not bootstrap.offline_requested()):
                runtime_setup.start(retry=True)
                return runtime_view(*runtime_setup.snapshot())
            progress(None, desc='正在安装 AI 组件，请勿退出编辑器…')
            mode = bootstrap.install_ai()  # Also enforces the local-cache-only flags.
            return gr.update(visible=False), (
                f'AI 组件已安装（{escape(mode.upper())}）。请重启编辑器后使用。'), gr.skip()
        except Exception as exc:
            # Never reflect pip arguments, server paths or remote errors into the page.
            return runtime_view('failed', bootstrap.safe_error(exc))
        finally:
            with _guard:
                _active.pop(request.session_hash, None)

    def refresh_runtime(request: gr.Request, evt: gr.EventData = None):
        # Another browser tab or the CLI may have installed it since page load.
        if not allowed(request):
            return gr.skip(), gr.skip(), gr.update(active=False)
        with _guard:
            if None in _active.values():
                return gr.skip(), '正在安装 AI 组件，请勿退出编辑器…', gr.skip()
        phase, text = runtime_setup.snapshot()
        if phase == 'ready' and evt is not None and isinstance(evt.target, gr.Button):
            # Announce completion on the last timer tick, not on every opening.
            return gr.update(visible=False), gr.update(visible=False), gr.update(active=False)
        return runtime_view(phase, text)

    gr.HTML('<b>本地模型</b>', elem_id='weight_title')
    picker = gr.Dropdown([(_LABELS[k], k) for k in keys], value=keys[0], show_label=False,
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
    # Only the user's input event may persist a choice. Opening/checking only
    # reads the allowlisted key. Programmatic defaults do not fire .input().
    read_choice = '() => [null, window.NLE?.modelChoice?.() ?? null]'
    save_choice = '(key) => { window.NLE?.modelChoice?.(key); return [key, null]; }'
    inspected = check.click(refresh, [transfer, picker], [summary, picker],
                            js=None if portable else read_choice, **quick)
    inspected.success(clear_receipt, transfer, [meter, note], **quick)
    picker.input(choose_weight, [picker, transfer], [summary, note], trigger_mode='always_last',
                  js=None if portable else save_choice, **quick)
    begin = download.click(begin_fetch, [picker, transfer], [selection, clock, download, meter, note], **quick)
    finished = begin.success(fetch, [selection, transfer], [summary, note], concurrency_limit=2,
                             show_progress='hidden', api_visibility='private')
    for update in (inspected.success, picker.input, finished.success):
        update(show_location, [picker, transfer], location, trigger_mode='always_last', **quick)
    gr.on([clock.tick, picker.input], weight_tick, [transfer, picker], [meter, mailbox, clock, download],
          trigger_mode='once', **quick)
    stopped = cancel.click(stop, transfer, note, **quick)
    auto_clock = gr.Timer(.35, active=False)
    for update in (inspected.success, stopped.success, auto_clock.tick):
        update(watch_auto, [transfer, picker], [summary, meter, note, auto_clock, download], **quick)
    if not portable:
        phase, _ = runtime_setup.snapshot()
        available = phase not in ('running', 'ready') and bootstrap.can_install_ai()
        if phase in ('running', 'ready', 'failed', 'skipped') or available:
            runtime_note = gr.HTML('正在检查 AI 组件…', elem_id='ai_runtime_note', elem_classes=['modal-desc'],
                                   visible=phase != 'ready')
            runtime = gr.Button('安装 AI 组件', elem_id='ai_runtime_install', visible=available)
            runtime_clock = gr.Timer(1, active=False)
            outputs = [runtime, runtime_note, runtime_clock]
            runtime.click(install_runtime, None, outputs, api_visibility='private',
                          concurrency_limit=2, show_progress='minimal')
            gr.on([check.click, runtime_clock.tick], refresh_runtime, None, outputs, trigger_mode='once', **quick)
    return check
