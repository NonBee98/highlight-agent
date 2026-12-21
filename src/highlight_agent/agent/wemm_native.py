"""Windows / macOS 的一次性 WeMM 进程；仅依赖标准库和同包受信脚本。

macOS 由 Seatbelt 禁用网络和派生进程。Windows 禁用进程创建，网络防护仅覆盖
Python 审计事件、受控文件入口、HF 离线设置和 libav 协议白名单，不是操作系统
网络沙箱。两端都必须信任安装的解释器、原生库和固定摘要对应的模型代码；不接收
任意远程代码。私有磁盘副本不是 Linux 的 sealed memfd，不防同账户恶意进程。
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
from functools import cache
import hashlib
import math
import os
from pathlib import Path
import runpy
import shutil
import stat
import sys
import time

_GIB = 1 << 30
_MIB = 1 << 20
_POLICIES = {'darwin': 'seatbelt:network,exec,fork+python-audit',
             'win32': 'win32:no-child+python-audit:socket,exec'}


class WindowsWorker:
    """由编辑器保留实际解释器句柄，不能只杀 venv 的 python.exe 跳板。"""

    def __init__(self, proc, pid):
        from .native_runtime import matches_worker
        from ctypes import wintypes as wt

        if not matches_worker(proc.pid, pid):
            raise RuntimeError('本地 WeMM 进程身份无效')
        kernel = ct.WinDLL('kernel32.dll', winmode=0x800, use_last_error=True)
        kernel.OpenProcess.argtypes = wt.DWORD, wt.BOOL, wt.DWORD
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.TerminateProcess.argtypes = wt.HANDLE, wt.UINT
        kernel.WaitForSingleObject.argtypes = wt.HANDLE, wt.DWORD
        kernel.CloseHandle.argtypes = (wt.HANDLE,)
        self.kernel = kernel
        self.handle = kernel.OpenProcess(0x100001, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        try:
            if proc.poll() is not None or not matches_worker(proc.pid, pid):
                raise RuntimeError('本地 WeMM 进程已变化')
        except BaseException:
            kernel.CloseHandle(self.handle)
            raise

    def stop(self):
        try:
            if self.kernel.WaitForSingleObject(self.handle, 0) != 0:
                self.kernel.TerminateProcess(self.handle, 1)
                if self.kernel.WaitForSingleObject(self.handle, 5000) != 0:
                    raise RuntimeError('本地 WeMM 进程回收失败')
        finally:
            self.kernel.CloseHandle(self.handle)


def _audit(event, args):
    if (event.startswith('socket.') and event != 'socket.gethostname'
            or event in ('os.system', 'os.exec', 'os.spawn', 'os.posix_spawn', 'os.fork', 'os.forkpty',
                         'os.startfile', 'os.startfile/2', 'subprocess.Popen', '_winapi.CreateProcess',
                         'pty.spawn', 'webbrowser.open', 'urllib.Request', 'http.client.connect')):
        raise PermissionError('WeMM 离线任务禁止联网和启动外部程序')


def _seatbelt():
    system = os.uname()
    minimum = {'x86_64': 22, 'arm64': 24}.get(system.machine.lower())  # Darwin 22/24 = macOS 13/15
    if minimum is None or int(system.release.split('.')[0]) < minimum:
        raise RuntimeError('本地推理需要 Intel macOS 13+ 或 Apple 芯片 macOS 15+')
    lib = ct.CDLL('/usr/lib/libsandbox.dylib')
    init = lib.sandbox_init
    init.argtypes = (ct.c_char_p, ct.c_uint64, ct.POINTER(ct.c_char_p))
    init.restype = ct.c_int
    profile = b'(version 1)(allow default)(deny network*)(deny process-exec)(deny process-fork)'
    error = ct.c_char_p()
    if init(profile, 0, ct.byref(error)):
        if error:
            lib.sandbox_free_error(error)
        raise RuntimeError('无法启用 WeMM macOS 离线沙箱')


def _no_children():
    kernel = ct.WinDLL('kernel32.dll', winmode=0x800, use_last_error=True)
    policy = ct.c_uint32(1)  # ProcessChildProcessPolicy: NoChildProcessCreation
    apply = kernel.SetProcessMitigationPolicy
    apply.argtypes = ct.c_int, ct.c_void_p, ct.c_size_t
    if not apply(13, ct.byref(policy), ct.sizeof(policy)):
        raise OSError('无法启用 WeMM Windows 子进程限制')


def isolate(root, parent):
    if not root or not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError('本地 WeMM 必须使用独立解释器和数据目录')
    home = Path.cwd()
    if (not home.parent.samefile(Path(root) / 'runtime') or not home.name.startswith('job-')
            or any(not home.samefile(os.environ[k]) for k in ('HOME', 'TMPDIR', 'TEMP', 'TMP'))
            or Path(os.environ['HF_HOME']) != Path(os.environ['HOME']) / 'hf'
            or Path(os.environ['HF_MODULES_CACHE']) != Path(os.environ['HOME']) / 'modules'
            or os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1'):
        raise RuntimeError('本地 WeMM 临时环境无效')
    # 不接受上一任务遗留的 HF 动态模块、配置或缓存。
    for name in ('hf', 'modules'):
        _private_directory(home / name)
    if sys.platform == 'darwin':
        _seatbelt()
    elif sys.platform == 'win32':
        _no_children()
    else:
        raise RuntimeError('不支持的 WeMM 原生平台')
    sys.addaudithook(_audit)
    shared = runpy.run_path(str(Path(__file__).with_name('native_runtime.py')))
    shared['watch_parent'](parent)
    return shared


@cache
def _windows_io():
    if __package__:
        from . import project_store_windows
        return vars(project_store_windows)
    return runpy.run_path(str(Path(__file__).with_name('project_store_windows.py')))


def _private_directory(path):
    if sys.platform == 'win32':
        # 早期 Windows Python 3.12 会忽略 mkdir(0700)，显式创建受限 DACL。
        win = _windows_io()
        with win['_private']() as security:
            if not win['_mkdir'](str(path), security):
                raise ct.WinError(ct.get_last_error())
    else:
        path.mkdir(mode=0o700)


@contextmanager
def open_local(path):
    """Windows 先拒绝 UNC、映射盘、设备路径，再逐级固定目录并拒绝重解析点。"""
    if not path.is_absolute():
        raise ValueError('只允许本机文件')
    if sys.platform == 'win32':
        win = _windows_io()
        with win['_directory'](str(path.parent)) as folder:
            with os.fdopen(win['_open_read'](folder, path.name), 'rb') as fp:
                yield fp
    else:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('只允许本机普通文件')
        with open(path, 'rb', opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as fp:
            yield fp


def verified_snapshot(model, manifest_sha, destination, copy_shard):
    """只在全部 SHA-256 通过后交给 transformers；不链接或导入模型源目录。"""
    started = time.monotonic()
    with open_local(model / 'SHA256SUMS') as fp:
        manifest = fp.read(65536)
    if hashlib.sha256(manifest).hexdigest() != manifest_sha:
        raise RuntimeError('本地 WeMM 模型清单校验失败，拒绝加载')
    _private_directory(destination)
    for line in manifest.decode('ascii').splitlines():
        digest, name = line.split()
        if not name.endswith(('.py', '.json', '.jinja', '.safetensors')):
            continue
        if name != Path(name).name or '\\' in name or ':' in name:
            raise RuntimeError('本地 WeMM 模型清单路径无效')
        with open_local(model / name) as source:
            size = os.fstat(source.fileno()).st_size
            if size > (5 * _GIB if name.endswith('.safetensors') else 32 * _MIB):
                raise RuntimeError(f'本地 WeMM 文件过大：{name}')
            if shutil.disk_usage(destination).free < size + 256 * _MIB:
                raise RuntimeError('本地 WeMM 私有快照磁盘空间不足，请预留 7 GiB 可用空间')
            with (destination / name).open('xb') as target:
                actual = copy_shard(source, target)
            if actual != digest:
                raise RuntimeError(f'本地 WeMM 文件校验失败，拒绝加载：{name}')
    return time.monotonic() - started


def _peak_rss():
    if sys.platform == 'win32':
        # PROCESS_MEMORY_COUNTERS: cb, PageFaultCount, PeakWorkingSetSize, ...
        class Counters(ct.Structure):
            _fields_ = [('size', ct.c_uint32), ('faults', ct.c_uint32), ('values', ct.c_size_t * 8)]

        data = Counters(ct.sizeof(Counters))
        kernel = ct.WinDLL('kernel32.dll', winmode=0x800, use_last_error=True)
        if not kernel.K32GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(data), data.size):
            raise ct.WinError(ct.get_last_error())
        return data.values[0]
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS 单位是字节。


class CpuBudget:
    """原生按可用物理内存准入并复核峰值，不把采样检查当成 OS 硬配额。"""

    def __init__(self, available_ram):
        self.available_ram = available_ram
        # 预算相对进程启动时计算。可用量已经扣除了已驻留的解释器和运行库。
        free = self.require(8)
        self.rss_limit = _peak_rss() + free - max(_GIB, free // 8)

    def require(self, gib):
        free = self.available_ram()
        if type(free) is not int or not 0 <= free < 1 << 63:
            raise RuntimeError('无法确认可用系统内存')
        if free < gib * _GIB:
            raise RuntimeError(f'本地 WeMM CPU 此阶段至少需要 {gib} GiB 可用内存，请释放内存后重试')
        return free

    def begin(self):
        self.require(1)

    def stats(self):
        rss = _peak_rss()
        if type(rss) is not int or not 0 < rss <= self.rss_limit:
            raise RuntimeError('本地 WeMM CPU 驻留内存超过本次可用预算')
        return dict(total_mib=0, budget_mib=0, allocator_fraction=0., free_before_mib=0, free_after_mib=0,
                    peak_allocated_mib=0, peak_reserved_mib=0, peak_rss_mib=math.ceil(rss / _MIB),
                    rss_limit_mib=math.ceil(self.rss_limit / _MIB))