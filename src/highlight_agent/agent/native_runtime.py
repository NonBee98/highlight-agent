"""Small native worker primitives. Loaded by absolute path in isolated interpreters.

No torch import here. Windows venv launchers can create one redirector between
Popen and the actual interpreter. Hold kernel handles rather than polling PIDs.
"""
import ctypes as ct
import os
import platform
from pathlib import Path
import sys
import threading
import time


def available_ram():
    """Physical memory available to processes, in bytes; not swap or GPU RAM."""
    import psutil  # accelerate dependency in the isolated inference environment
    available = int(psutil.virtual_memory().available)
    if available < 0:
        raise RuntimeError('无法确认可用系统内存。')
    return available


def _valid(pid):
    return type(pid) is int and 0 < pid < 2**32


def _win_api(name, result, *params):
    api = getattr(ct.WinDLL('kernel32', use_last_error=True), name)
    api.argtypes, api.restype = params, result
    return api


def _win_parent(pid):
    # Only use IDs; do not query command lines or process environments.
    from ctypes import wintypes as wt
    class Entry(ct.Structure):
        _fields_ = [('size', wt.DWORD), ('usage', wt.DWORD), ('pid', wt.DWORD),
                    ('heap', ct.c_size_t), ('module', wt.DWORD), ('threads', wt.DWORD),
                    ('parent', wt.DWORD), ('priority', wt.LONG), ('flags', wt.DWORD),
                    ('name', wt.WCHAR * 260)]
    snapshot = _win_api('CreateToolhelp32Snapshot', wt.HANDLE, wt.DWORD, wt.DWORD)(2, 0)
    if snapshot in (None, ct.c_void_p(-1).value):
        raise ct.WinError(ct.get_last_error())
    try:
        item = Entry()
        item.size = ct.sizeof(item)
        first, advance = [_win_api(name, wt.BOOL, wt.HANDLE, ct.POINTER(Entry))
                          for name in ('Process32FirstW', 'Process32NextW')]
        ok = first(snapshot, ct.byref(item))
        while ok:
            if item.pid == pid:
                return item.parent
            ok = advance(snapshot, ct.byref(item))
        return None
    finally:
        _win_api('CloseHandle', wt.BOOL, wt.HANDLE)(snapshot)


def matches_worker(expected_pid, worker_pid):
    """Accept our own process or the direct child of its Windows redirector."""
    if not _valid(expected_pid) or not _valid(worker_pid):
        return False
    if expected_pid == worker_pid:
        return True
    return sys.platform == 'win32' and _win_parent(worker_pid) == expected_pid


def watch_parent(parent_pid):
    """Exit a one-shot worker when its owning editor exits, even while idle."""
    if not _valid(parent_pid) or parent_pid == os.getpid():
        raise RuntimeError('无效的本地编辑器进程。')
    if sys.platform == 'win32':
        from ctypes import wintypes as wt
        handle = _win_api('OpenProcess', wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)(
            0x00100000, False, parent_pid)  # SYNCHRONIZE only
        if not handle:
            raise RuntimeError('无法监控本地编辑器。')
        wait = _win_api('WaitForSingleObject', wt.DWORD, wt.HANDLE, wt.DWORD)
        try:
            if not matches_worker(parent_pid, os.getppid()) or wait(handle, 0) != 0x102:
                raise RuntimeError('编辑器已退出或进程关系异常。')
        except BaseException:
            _win_api('CloseHandle', wt.BOOL, wt.HANDLE)(handle)
            raise

        def monitor():
            wait(handle, 0xffffffff)
            os._exit(70)
    else:
        if os.getppid() != parent_pid:
            raise RuntimeError('编辑器进程已退出。')

        def monitor():
            while os.getppid() == parent_pid:
                time.sleep(.25)
            os._exit(70)
    thread = threading.Thread(target=monitor, name='editor-lifetime', daemon=True)
    thread.start()
    return thread


def acquire_gpu(root, parent_pid, timeout=600):
    """Windows worker owns this mutex until process exit; never touch CPU paths.

    One GPU lease per Windows login session even with different data roots.
    An abandoned mutex is valid: it protects no on-disk or reusable state.
    """
    if sys.platform != 'win32' or not _valid(parent_pid) or parent_pid == os.getpid():
        raise RuntimeError('该原生 GPU 路径只用于 Windows 子进程。')
    if not Path(root).is_absolute() or '..' in Path(root).parts:
        raise ValueError('运行目录无效。')
    if not matches_worker(parent_pid, os.getppid()):
        raise RuntimeError('无法确认显卡请求来源。')
    from ctypes import wintypes as wt
    create = _win_api('CreateMutexW', wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
    wait = _win_api('WaitForSingleObject', wt.DWORD, wt.HANDLE, wt.DWORD)
    deadline = time.monotonic() + timeout
    handle = create(None, False, r'Local\HighlightAgent_NativeAI_GPU_v1')
    if not handle:
        raise RuntimeError('无法建立本地显卡锁。')
    try:
        while time.monotonic() < deadline:
            result = wait(handle, 100)
            if result in (0, 0x80):
                # Deliberately never unlock before the OS tears down this worker.
                return handle
            if result != 0x102:
                raise RuntimeError('本地显卡锁失败。')
        raise TimeoutError('等待显卡超时。')
    except BaseException:
        _win_api('CloseHandle', wt.BOOL, wt.HANDLE)(handle)
        raise


# /tmp is a symlink on macOS. HOME, TMPDIR and even the data root vary by
# worker. Use the real system sticky directory and one persistent inode per uid.
_MPS_TMP = Path('/private/tmp')
_MPS_RESERVE = 4 << 30
_mps_limit = 0
_mps_driver_limit = 9_000_000_000


class MpsUnavailable(RuntimeError):
    """Only a hardware failure; never an isolation, input or validation error."""


class MpsMemoryError(MpsUnavailable):
    """Unified memory is insufficient, not an unsupported device or operator."""


def is_mps_memory_error(exc):
    return isinstance(exc, MpsMemoryError) or (
        isinstance(exc, RuntimeError) and str(exc).lower().startswith(('mps backend out of memory', 'mps out of memory')))


def _arm_mac():
    return sys.platform == 'darwin' and platform.machine().lower() == 'arm64'


def acquire_mps(root, parent_pid, timeout=600):
    """Return a non-inheritable fd. Do not unlink/unlock before worker exit."""
    if not _arm_mac() or not _valid(parent_pid) or parent_pid != os.getppid():
        raise RuntimeError('无法确认 Apple GPU 请求来源。')
    if not Path(root).is_absolute() or '..' in Path(root).parts:
        raise ValueError('运行目录无效。')
    import fcntl
    import stat
    uid = os.geteuid()
    path = _MPS_TMP / f'.highlight-agent-mps-{uid}.lock'
    directory = _MPS_TMP.lstat()
    if (_MPS_TMP.resolve(strict=True) != _MPS_TMP or not stat.S_ISDIR(directory.st_mode)
            or directory.st_uid not in (0, uid)
            or (stat.S_IMODE(directory.st_mode) & 0o022 and not directory.st_mode & stat.S_ISVTX)):
        raise RuntimeError('显卡锁目录异常。')
    # Don't open a pre-planted FIFO or device even momentarily. Recheck the
    # actual fd and its path after acquiring the lease to catch replacement.
    try:
        existing = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(existing.st_mode) or existing.st_uid != uid:
            raise RuntimeError('显卡锁文件不安全。')
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600):
            raise RuntimeError('显卡锁文件不安全。')
        deadline = time.monotonic() + timeout
        while True:
            if os.getppid() != parent_pid:
                raise RuntimeError('编辑器进程已退出。')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('等待 Apple GPU 超时。')
                time.sleep(min(.1, remaining))
        current = path.lstat()
        if (not os.path.samestat(info, current) or current.st_nlink != 1
                or current.st_uid != uid or current.st_mode != info.st_mode
                or os.getppid() != parent_pid):
            raise RuntimeError('显卡锁或父进程已变更。')
        return fd
    except BaseException:
        os.close(fd)
        raise


def is_mps_error(exc):
    if isinstance(exc, MpsUnavailable) or is_mps_memory_error(exc):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return (text.startswith(('mps backend is not available', 'mps device not found',
                             'mps backend is not supported', 'pytorch is not linked with support for mps'))
            or 'not currently implemented for the mps device' in text
            or 'not implemented for the mps backend' in text
            or (text.startswith('could not run ') and "from the 'mps' backend" in text)
            or (('not supported on mps' in text or 'not supported for mps' in text)
                and any(op in text for op in ('aten::', 'operator', 'conv3d', 'pool3d'))))


def _ram_for_mps():
    try:
        free = available_ram() - _MPS_RESERVE
    except (InterruptedError, TimeoutError, PermissionError):
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        raise MpsUnavailable('无法确认可用统一内存。') from exc
    if free <= 0:
        raise MpsMemoryError('统一内存余量不足。')
    return free


def check_mps(torch):
    if not _arm_mac() or not _mps_limit:
        raise MpsUnavailable('Apple GPU 未就绪。')
    torch.mps.synchronize()
    _ram_for_mps()
    allocated = torch.mps.current_allocated_memory()
    driver = torch.mps.driver_allocated_memory()
    if type(allocated) is not int or type(driver) is not int or not 0 < allocated <= driver:
        raise MpsUnavailable('Apple GPU 内存统计无效。')
    if allocated >= _mps_limit or driver >= _mps_driver_limit:
        raise MpsMemoryError('Apple GPU 内存超出预算。')
    return dict(mps_allocated_bytes=allocated, mps_driver_bytes=driver, mps_limit_bytes=_mps_limit)


def configure_mps(torch, *, wemm=False):
    """Called only after acquiring the lease. Probe before loading weights."""
    global _mps_limit, _mps_driver_limit
    _mps_limit = 0
    if not _arm_mac():
        raise MpsUnavailable('MPS 需要原生 Apple Silicon。')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') not in ('', '0'):
        raise RuntimeError('禁止隐式 MPS 算子降级。')
    free = _ram_for_mps()
    try:
        if not torch.backends.mps.is_available():
            raise MpsUnavailable('PyTorch MPS 不可用。')
        recommended = torch.mps.recommended_max_memory()
        # A zero fraction disables the allocator guard. Only accept a Metal byte count.
        if wemm and (type(recommended) is not int or not 0 < recommended < 1 << 64):
            raise MpsUnavailable('无法确认 Metal 建议内存额度。')
        # Unified memory: leave room for the OS plus driver and video buffers.
        cap = 9_000_000_000 if wemm else 8_000_000_000
        limit = min(cap, recommended * 4 // 5, free)
        if type(limit) is not int or limit < 1 << 30:
            raise MpsMemoryError('Apple GPU 可用内存不足。')
        torch.mps.set_per_process_memory_fraction(limit / recommended)
        test = torch.ones((1,), device='mps')
        if test.device.type != 'mps' or test.add(1).item() != 2:
            raise MpsUnavailable('Apple GPU 计算验证失败。')
        _mps_driver_limit = 10_000_000_000 if wemm else 9_000_000_000
        _mps_limit = limit
        return check_mps(torch)
    except MpsUnavailable:
        _mps_limit = 0
        raise
    except (AttributeError, RuntimeError, OSError) as exc:
        _mps_limit = 0
        if isinstance(exc, (InterruptedError, TimeoutError, PermissionError)):
            raise
        raise MpsUnavailable('Apple GPU 探测失败。') from exc