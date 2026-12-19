"""Small native worker primitives. Loaded by absolute path in isolated interpreters.

No torch import here. Windows venv launchers can create one redirector between
Popen and the actual interpreter. Hold kernel handles rather than polling PIDs.
"""
import ctypes as ct
import os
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
