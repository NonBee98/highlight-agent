"""Local model inventory and installation for settings and verified jobs.

No UI or inference framework imports. Only model keys cross the caller boundary;
paths, file names, sources, sizes and digests come from the installed application.
"""
from contextlib import contextmanager
import os
import sys
import threading
import time

from . import weight_manager as wm


# Settings registers its own event before spawning the installer. None denotes a
# dependency install: it is never a cancellable weight download.
guard = threading.Lock()
active = {}
_NAMES = {'mobile': 'CPUBone-Nano', **wm._NAMES}
_UNSUPPORTED = '不支持的本地模型'
_BUSY = '已有模型下载、校验或运行库安装任务，请稍后再试。'
_NETWORK = ('等待网络', '正在重试', '已恢复下载')
_FAILURE = '安装失败，请检查网络、磁盘空间、目录权限或文件完整性后重试。'
_RUNTIME = '独立 AI 运行库或 PyTorch 组件未就绪，请在「设置 → 通用 → 本地模型」检查运行库。'


def _check_bundled(cancel=None):
    """Both routes use the same bundled CPU model. Never fetch the old backbone."""
    import hashlib
    from pathlib import Path
    from .preprocessing import shot_features as sf
    path = Path(__file__).parent / 'agent' / 'cpubone_nano.onnx'
    if cancel is not None:
        wm._check(cancel)
    if path != sf._MODEL or path.is_symlink() or not path.is_file():
        raise wm.WeightError('内置特征模型缺失，请恢复应用文件。')
    if sys.platform == 'win32':
        from .weight_win import reader
        stream = reader(path)
    else:
        stream = path.open('rb')
    with stream as src:
        data = src.read(sf._MAX_MODEL_BYTES + 1)
    if len(data) > sf._MAX_MODEL_BYTES or hashlib.sha256(data).hexdigest() != sf._SHA:
        raise wm.WeightError('内置特征模型校验失败，请恢复应用文件。')
    if cancel is not None:
        wm._check(cancel)
    return len(data)


def _inventory(key):
    if key == 'mobile':
        _check_bundled()
        return [], False
    missing = wm._missing(key)
    return missing, key == 'wemm' and list(missing) == [wm._MANIFEST]


def mobile_status() -> str:
    try:
        _check_bundled()
        return 'CPUBone-Nano 已就位，校验通过'
    except wm.WeightError as exc:
        return str(exc)
    except (OSError, ImportError, ValueError, RuntimeError):
        return 'CPUBone-Nano 无法检查，请恢复应用文件。'


def status(key) -> str:
    """Read-only quick check. Large snapshot hashes are checked by install/load."""
    if type(key) is not str or key not in _NAMES:
        return _UNSUPPORTED
    return mobile_status() if key == 'mobile' else wm.status(key)


def _mobile(progress, cancel):
    _check_bundled(cancel)
    progress(1., '内置模型校验通过')
    return 'CPUBone-Nano 已就位，校验通过'


@contextmanager
def _claim(session, cancel):
    # install() joins the reservation made by settings or ensure() *only* when
    # handed that exact event. A direct explicit call gets a private reservation.
    with guard:
        registered = session is None and any(event is cancel for event in active.values())
        if active and not registered:
            raise wm.WeightError(_BUSY)
        if not registered:
            owner = session if session is not None else object()
            active[owner] = cancel
    try:
        yield
    finally:
        if not registered:
            with guard:
                if active.get(owner) is cancel:
                    del active[owner]


def install(key, progress, cancel) -> str:
    """Explicit installation. The terminal progress event is the success signal."""
    if type(key) is not str or key not in _NAMES:
        return _UNSUPPORTED
    if key != 'mobile' and os.getenv('HIGHLIGHT_PORTABLE') == '1':
        return '此便携版不支持 WeMM 和 ViCLIP。'
    name = _NAMES[key]
    final = None
    phases = set()
    last = 0.

    def update(fraction, text):
        nonlocal final, last
        wm._check(cancel)
        message = f'{name} · {text}'
        if fraction == 1.:
            # Hold the terminal event until the writer has released its handles
            # and the published inventory has passed a separate read-only check.
            final = message
        else:
            # The writer announces every file. Coalesce small-file bursts while
            # still surfacing even a very short conversion or verification phase.
            phase = text.partition(' ')[0]
            now = time.monotonic()
            if text.startswith(_NETWORK) or phase not in phases or now - last >= .15:
                phases.add(phase)
                last = now
                progress(fraction, message)
        wm._check(cancel)

    try:
        wm._check(cancel)
        with _claim(None, cancel):
            result = _mobile(update, cancel) if key == 'mobile' else wm.install(key, update, cancel)
            wm._check(cancel)
            if final is None:
                return f'{name} 安装失败：{result}'
            if _inventory(key)[0]:
                return f'{name} 安装失败，未找到已校验的模型文件。'
            wm._check(cancel)
            progress(1., final)
            return result
    except InterruptedError:
        return f'{name} 已取消下载。'
    except wm.WeightError as exc:
        return f'{name} · {exc}'
    except FileExistsError:
        return f'{name} 目标文件已出现，未覆盖，请重新检查。'
    except Exception:
        # Never reflect a transport error, filesystem path or archive exception.
        return f'{name} {_FAILURE}'


def _runtime_ready(key):
    """Inspect the actual worker's interpreter and site, not the UI environment."""
    if key == 'viclip':
        from .agent import viclip_runtime as runtime
    else:
        from .agent import wemm_runtime as runtime
    python = runtime._PYTHON  # Do not resolve a venv's bin/python symlink.
    root = python.parent.parent if python.parent.name.lower() in ('scripts', 'bin') else python.parent
    site = root / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3.12/site-packages')
    packages = ('torch', 'safetensors') if key == 'viclip' else ('torch', 'safetensors', 'transformers')
    for path in (python, runtime._WORKER, *(site / pkg / '__init__.py' for pkg in packages)):
        if sys.platform == 'win32':
            from .weight_win import directory, reader
            # Reject UNC, junctions and reparse points before touching a child.
            with directory(path.parent, False), reader(path) as source:
                if not os.fstat(source.fileno()).st_size:
                    return False
        elif not path.is_file() or not path.stat().st_size:
            return False
    return (os.access(python, os.X_OK) and not os.path.lexists(root / '.installing')
            and not os.path.lexists(root.parent / '.wemm-installing'))


def _wait_runtime(key, cancel, report):
    try:
        from . import runtime_setup

        def waiting(fraction, text):
            # Runtime progress is a separate stage, not a successful weight fetch.
            report(None if fraction is None else min(fraction, .99), f'{_NAMES[key]} · {text}', False)

        issue = runtime_setup.wait(cancel, waiting)
        if issue is not None:
            return issue
        if not _runtime_ready(key):
            return _RUNTIME
    except InterruptedError:
        raise
    except Exception:
        return _RUNTIME
    return None


def ensure(key, cancel, report, *, session) -> str | None:
    """Ensure a model only for an actual local job. Never start a runtime install."""
    name = _NAMES.get(key) if type(key) is str else None

    def check():
        if cancel.is_set():
            raise InterruptedError

    def fail(reason, *, manual=False):
        check()
        message = reason if not name or reason.startswith(name) else f'{name} · {reason}'
        if manual:
            message += ' 可在「设置 → 通用 → 本地模型」查看手动下载方法。'
        report(None, message, True)
        return message

    try:
        check()
        if not name:
            return fail(_UNSUPPORTED)
        if type(session) is not str or not session.strip():
            return fail('未识别本机任务，未自动下载。')
        portable = os.getenv('HIGHLIGHT_PORTABLE') == '1'
        if portable and key != 'mobile':
            return fail('便携版不支持此模型，未自动下载。')
        with _claim(session, cancel):
            if key != 'mobile':
                issue = _wait_runtime(key, cancel, report)
                check()
                if issue is not None:
                    return fail(issue)
            missing, local = _inventory(key)
            check()
            if not missing:
                return None
            if portable:
                return fail('便携版缺少权重，请在设置中手动下载。')
            if not local and any(os.getenv(k) == '1' for k in ('HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE')):
                return fail('离线模式下缺少权重，未自动下载。', manual=True)

            first = missing[0]
            stage = '开始自动下载'
            if local:
                stage = '开始补齐本地清单' if first == wm._MANIFEST else '开始导入本地文件'
            wm._emit(lambda f, t: report(f, t, True), 0., f'{name} · {stage}', first.name, 0, first.size)
            check()
            completed = False
            previous = None

            def update(fraction, text):
                nonlocal completed, previous
                check()
                completed = fraction == 1.
                stage = text.removeprefix(name + ' · ')
                phase = next((p for p in _NETWORK if stage.startswith(p)), None)
                transition = phase is not None and phase != previous
                previous = phase
                report(fraction, text, completed or transition)

            # Recheck under the writer lock. Losing a local input between the
            # inventory and this transaction must never authorize a network GET.
            token = wm._LOCAL_ONLY.set(local)
            try:
                result = install(key, update, cancel)
            finally:
                wm._LOCAL_ONLY.reset(token)
            check()
            # No language-dependent success tests: even “未完成” contains “完成”.
            return None if completed else fail(result, manual=True)
    except InterruptedError:
        report(None, f'{name or "模型"} · 已取消下载。', True)
        raise InterruptedError('已取消下载') from None
    except wm.WeightError as exc:
        return fail(str(exc))
    except Exception:
        return fail(_FAILURE)
