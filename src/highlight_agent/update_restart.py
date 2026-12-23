"""The retiring server supervises one fresh interpreter until it can serve the editor."""
from contextlib import contextmanager, suppress
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time

from . import update_install as install
from .media_tools import StartupError
from .update_source import Failure, require


BOOT_ENV = 'HIGHLIGHT_UPDATE_HANDOFF'
BUSY = '同一安装还有其他编辑器或命令行任务，请关闭后重试。'


def _region(file, index, length=1, *, release=False):
    if not length:
        return
    file.seek(index)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, length)
    else:
        import fcntl
        cmd = fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.lockf(file, cmd, length, index)


class Lease:
    """Byte 0 gates new launches, 1..128 protect active GUIs and CLI processes."""
    def __init__(self, file, handoff):
        self.file = file
        self.handoff = handoff
        self.path = Path(sys.prefix) / '.highlight-update.lock'
        self.exclusive = False
        self._check()
        if not handoff:
            _region(file, 0)
        try:
            for slot in range(1, 129):
                try:
                    _region(file, slot)
                except OSError:
                    continue
                self.slot = slot
                break
            else:
                raise OSError
        finally:
            if not handoff:
                _region(file, 0, release=True)

    def _check(self):
        require(os.path.samestat(install._plain(self.path, False), os.fstat(self.file.fileno())), BUSY)

    def reserve(self):
        self._check()
        try:
            _region(self.file, 0)
            try:
                for start, length in ((1, self.slot - 1), (self.slot + 1, 128 - self.slot)):
                    _region(self.file, start, length)
                    _region(self.file, start, length, release=True)
            except BaseException:
                _region(self.file, 0, release=True)
                raise
            self.exclusive = True
        except OSError as exc:
            raise Failure(BUSY) from exc


@contextmanager
def running(*, gui=False):
    handoff = os.environ.pop(BOOT_ENV, '')
    try:
        install.installed_root()
    except (Failure, StartupError, ValueError, OSError):
        if handoff:
            raise StartupError('无法核对更新安装目录。') from None
        yield None  # Source checkout, global, frozen or read-only installations remain usable.
        return
    path = Path(sys.prefix) / '.highlight-update.lock'
    if not os.access(path.parent, os.W_OK) and not handoff:
        yield None
        return
    stream = None
    try:
        if handoff and (not gui or not re.fullmatch(r'[0-9a-f]{64}:[0-9a-f]{64}:[01]', handoff)):
            raise ValueError
        flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            install._plain(path, False)
            fd = os.open(path, flags)
        stream = os.fdopen(fd, 'r+b', buffering=0)
        lock = Lease(stream, handoff)
    except (OSError, Failure, ValueError):
        if stream is not None:
            stream.close()
        raise StartupError('安装正在切换或目录不可写，请稍后重试。') from None
    with stream:
        yield lock


def proof(secret):
    return hashlib.sha256(secret.encode('ascii')).hexdigest()


def _win_api(name, result, *params):
    import ctypes as ct
    api = getattr(ct.WinDLL('kernel32', use_last_error=True), name)
    api.argtypes, api.restype = params, result
    return api


def _windows_job(process):
    # The venv redirector isn't necessarily the listener. Assign it while suspended,
    # before it can spawn a child. Never kill a PID obtained from an HTTP response.
    import _winapi
    import ctypes as ct
    from ctypes import wintypes as wt
    job = _win_api('CreateJobObjectW', wt.HANDLE, wt.LPVOID, wt.LPCWSTR)(None, None)
    if not job:
        raise OSError
    try:
        assign = _win_api('AssignProcessToJobObject', wt.BOOL, wt.HANDLE, wt.HANDLE)
        resume = ct.WinDLL('ntdll.dll', winmode=0x800).NtResumeProcess
        resume.argtypes, resume.restype = (wt.HANDLE,), wt.LONG
        if not assign(job, process._handle) or resume(process._handle) != 0:
            raise OSError
        return job
    except BaseException:
        _winapi.CloseHandle(job)
        raise


def _stop(process, job):
    if job:
        from ctypes import wintypes as wt
        stop = _win_api('TerminateJobObject', wt.BOOL, wt.HANDLE, wt.UINT)
        if not stop(job, 1):
            raise OSError
    elif process.poll() is None:
        process.kill()
    process.wait(timeout=8)


def _request(port, method, path, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=1.5)
    try:
        headers = {'Origin': f'http://127.0.0.1:{port}', 'Content-Type':'application/json'}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise OSError
        limit = 8 * 1024 * 1024 if path == '/config' else 8192
        return json.loads(response.read(limit))
    finally:
        conn.close()


def _wait(proc, port, ticket, secret, version, commit, timeout):
    until = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < until:
        try:
            data = _request(port, 'GET', '/editor/update/health')
            if (isinstance(data, dict) and data.get('proof') == proof(secret) and data.get('ticket') == ticket
                    and data.get('current') == version and (not commit or data.get('commit') == commit)):
                if data.get('ready') is True:
                    return
                config = _request(port, 'GET', '/config')
                controls = [component.get('props', {}) for component in config.get('components', [])]
                if not (any(c.get('elem_id') == 'editor_update' for c in controls) and any(
                        f'>v{version}</span>' in str(c.get('value', '')) for c in controls)):
                    raise OSError
                _request(port, 'POST', '/editor/update/accept', secret)
        except (http.client.HTTPException, OSError, ValueError):
            pass
        time.sleep(.25)
    raise TimeoutError('新进程未通过健康检查。')


def launch(port, ticket, version, commit, *, rolled_back=False, timeout=60):
    secret = secrets.token_hex(32)
    env = os.environ.copy()
    env[BOOT_ENV] = f'{ticket}:{secret}:{int(rolled_back)}'
    options = {'start_new_session':True} if os.name != 'nt' else {
        'creationflags': subprocess.CREATE_NO_WINDOW | 0x4}  # CREATE_SUSPENDED
    proc = subprocess.Popen([sys.executable, '-IB', '-X', 'utf8', '-m', 'highlight_agent', '--port', str(port)],
                            env=env, close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **options)
    job = None
    try:
        if os.name == 'nt':
            job = _windows_job(proc)
        _wait(proc, port, ticket, secret, version, commit, timeout)
    except BaseException:
        _stop(proc, job)
        raise
    finally:
        if job:
            import _winapi
            _winapi.CloseHandle(job)
    # This process is about to exit. The healthy replacement now owns the port.
    return proc


def activate(prepared, current, port, ticket):
    """Called only after Uvicorn and the original media guard have both closed."""
    old_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            prepared.verify()
            with install.switch(prepared.root, prepared.stage, prepared.old, prepared.new):
                installed = install._live(prepared.root, prepared.new)
                expected = {k:v for k,v in prepared.manifest.items() if not k.endswith('/')}
                require({k:v for k,v in installed.items() if not k.endswith('/')} == expected, install.CHANGED)
                launch(port, ticket, prepared.release.version, prepared.release.commit)
        except Exception:
            # Do not run a changed original, even as a fallback.
            require(install._live(prepared.root, prepared.old) == prepared.live, install.CHANGED)
            launch(port, ticket, current, '', rolled_back=True)
            with suppress(Exception):
                prepared.discard()
            return False
        with suppress(OSError, Failure):
            prepared.retire_backup()
        return True
    finally:
        signal.signal(signal.SIGINT, old_handler)
