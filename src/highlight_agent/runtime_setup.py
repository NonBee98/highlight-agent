"""One background PyTorch setup per editor. Imports and status reads do no work."""
import os
import sys
import threading
import time

from . import bootstrap


_guard = threading.Condition()
_console = None  # Only the GUI opts in. Never write into the CLI's JSON streams.


def _runtime_note(reason):
    if not bootstrap.needs_worker_python():
        return bootstrap.error_message(reason) + '。'
    if reason == 'worker-abi':
        return '本地 AI 需用 Python 3.12 单独安装。'
    problem = bootstrap._ERRORS[reason].partition('。')[0]
    return f'{problem}。用 Python 3.12 运行 python -m highlight_agent.bootstrap --repair'


def use_console(stream):
    global _console
    _console = stream


class _Attempt:
    def __init__(self, phase, text, *, install=False):
        self.status = phase, text
        self.install = install

    def publish(self, phase, text):
        with _guard:
            self.status = phase, text
            _guard.notify_all()
        console = _console
        if console is not None:
            try:
                print('[highlight-agent]', text, file=console, flush=True)
            except (ValueError, OSError):  # Closed terminal; not an installation error.
                pass

    def progress(self, text):
        self.publish('running', text)

    def run(self):
        try:
            self.prepare()
        except BaseException as exc:
            # A terminating installer must wake waiters even on SystemExit.
            self.publish('failed', bootstrap.safe_error(exc))

    def prepare(self, state=None):
        if state is None:
            state = bootstrap.ai_state()
        mode = None
        if state == 'missing' and self.install:
            if bootstrap.can_install_ai():
                self.progress('开始准备独立 PyTorch 运行库，不下载模型权重，可继续手工剪辑。')
                try:
                    mode = bootstrap.install_ai(progress=self.progress)
                except (FileExistsError, bootstrap.InstallError):
                    # Another editor may have acquired the lock after our check.
                    if bootstrap.ai_state() not in ('busy', 'ready'):
                        raise
                else:
                    if mode not in ('cpu', 'cuda'):
                        raise bootstrap.InstallError('verify')
            state = bootstrap.ai_state()
        if state == 'busy':
            self.progress('另一进程正在准备 PyTorch 运行库，正在等待校验完成…')
            while bootstrap.ai_busy():
                time.sleep(.25)
            state = bootstrap.ai_state()
            if state != 'ready':
                raise bootstrap.InstallError('subprocess')
        if state == 'ready':
            label = bootstrap.runtime_label(mode)
            label = ' ' + label if label else ''
            self.publish('ready', f'独立 PyTorch{label} 运行库已就绪。')
        elif state == 'incomplete' or mode is not None:
            self.publish('failed', _runtime_note('incomplete'))
        elif state in ('existing', 'legacy'):
            self.publish('skipped', _runtime_note(state))
        elif state == 'missing':
            text = (_runtime_note('worker-abi') if bootstrap.needs_worker_python() else
                    '离线模式，仅可使用本地安装包。' if bootstrap.offline_requested() else
                    '尚未安装 PyTorch，可在「设置 → 通用 → 本地模型」安装。')
            self.publish('skipped', text)
        else:
            self.publish('skipped', '未启用内置 PyTorch 安装器。')


_current = _Attempt('idle', '')


def snapshot():
    with _guard:
        return _current.status


def start(*, retry=False):
    """Check locally by default. Only an opt-in or explicit retry can install."""
    global _current
    with _guard:
        phase, _ = _current.status
        if phase not in ('idle', 'failed', 'skipped') or (phase != 'idle' and not retry):
            return
        if sys.platform not in ('win32', 'darwin', 'linux'):
            _current = _Attempt('skipped', '此平台不支持独立 PyTorch 运行库。')
        elif os.getenv('HIGHLIGHT_PORTABLE') == '1':
            _current = _Attempt('skipped', '便携版，未修改独立运行库。')
        elif 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            _current = _Attempt('skipped', '已指定外置解释器，未修改独立运行库。')
        else:
            install = not bootstrap.offline_requested() and (retry or os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '1')
            _current = _Attempt('running', '正在检查独立 PyTorch 运行库…', install=install)
            try:
                # Settle the ordinary local check before the panel decides
                # whether to show the install button. Never wait on a lock here.
                if not install:
                    state = bootstrap.ai_state()
                    if state != 'busy':
                        _current.prepare(state)
                        return
                # This thread only monitors the installer. The child owns the
                # transaction and can complete safely even after the GUI exits.
                threading.Thread(target=_current.run, name='highlight-runtime', daemon=True).start()
            except Exception as exc:
                _current.publish('failed', bootstrap.safe_error(exc))


def wait(cancel, report):
    """Wait for this attempt only. A job cancellation never stops shared setup."""
    with _guard:
        attempt = _current
    previous = None
    while True:
        if cancel is not None and cancel.is_set():
            raise InterruptedError('已取消等待 PyTorch 运行库。')
        with _guard:
            phase, text = attempt.status
            if phase == 'running' and text == previous:
                _guard.wait(.15)
                continue
        if phase != 'running':
            break
        if report is not None:
            report(None, text)
        previous = text
    if phase == 'failed':
        return text
    if phase == 'skipped':
        # Auto-start may be disabled while another process writes the worker.
        try:
            state = bootstrap.ai_state()
            if state == 'missing' and bootstrap.needs_worker_python():
                return _runtime_note('worker-abi')
            if state in ('busy', 'incomplete', 'existing', 'legacy'):
                return bootstrap.error_message(state) + '。'
        except Exception as exc:
            return bootstrap.safe_error(exc)
    return None