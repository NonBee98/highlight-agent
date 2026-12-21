"""净片 → ViCLIP-B/16。应用只做 CPU 解码；匿名缓冲区或管道一次传至多四个切片。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from fractions import Fraction
import math
import os
from pathlib import Path
import platform
from queue import Empty, Full, Queue
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from ..paths import wemm_python
from . import acceleration as accel
from .model_devices import is_cuda_uuid, model_devices


_PYTHON = wemm_python()
_WORKER = Path(__file__).with_name('viclip_worker.py').resolve()
_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_LOCK = Path(_ROOT) / 'runtime/gpu.lock' if _ROOT is not None else Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')
_TIMEOUT = 3600
_MPS_HEADER = struct.Struct('<Q8sQQQQ')
_MPS_TAG = b'MPS-F32\x01'
_STATS = ContextVar('viclip_stats', default=None)


def last_stats():
    """同一调用上下文最近一次成功推理的设备及 CUDA 峰值或 MPS 最后一批同步采样。"""
    return dict(_STATS.get() or {})


def _environment(home, gpu):
    # 保留原参数名，但 GPU 必须传完整 UUID，不能再把 True 解释为物理卡 0。
    mask = gpu or ''
    if mask and not is_cuda_uuid(mask):
        raise accel.DeviceError('ViCLIP 需要指定唯一的 CUDA 显卡')
    env = {
        **({'HIGHLIGHT_RUNTIME_ROOT': _ROOT} if _ROOT is not None else {}),
        'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': home, 'TMPDIR': home,
        'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'XDG_CACHE_HOME': home, 'TORCH_HOME': home,
        'HF_HOME': home, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1',
        'PYTORCH_JIT': '0', 'TORCHDYNAMO_DISABLE': '1', 'TORCH_COMPILE_DISABLE': '1',
        'TORCH_DEVICE_BACKEND_AUTOLOAD': '0',  # 只用内置 CPU/CUDA/MPS，不扫描或加载第三方设备插件。
        'CUDA_DISABLE_PTX_JIT': '1', 'CUDA_CACHE_DISABLE': '1',
        'CUDA_VISIBLE_DEVICES': mask,
        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
    }
    if sys.platform in ('win32', 'darwin'):
        if _ROOT is None:
            raise RuntimeError('ViCLIP 缺少本地模型数据目录')
        del env['LD_LIBRARY_PATH']
        env.update(USERNAME='highlight', TORCHINDUCTOR_CACHE_DIR=str(Path(home) / 'inductor'))
        if sys.platform == 'win32':
            # 仅查询系统目录和注册表白名单，不执行 smi、不继承应用的 PATH。
            _, system = accel._windows_smi()
            if not system.get('SystemRoot'):
                raise RuntimeError('ViCLIP 无法核实 Windows 系统目录')
            env.update(system, USERPROFILE=home, APPDATA=home, LOCALAPPDATA=home, TEMP=home, TMP=home)
        elif mask:
            raise accel.DeviceError('ViCLIP 在 Mac 上不支持 CUDA')
        else:
            env['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    return env


def _ranges(clips):
    try:
        spans = []
        for clip in clips:
            lo, hi = float(clip['start']), float(clip['end'])
            if not 0 <= lo < hi or not math.isfinite(hi):
                raise ValueError
            spans.append((lo, hi))
        return spans
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ValueError('ViCLIP 切片时间异常') from None


class _Window:
    """每个目标取首个不早于它的段内 PTS。尾部不足时只从本段最后八帧补齐。"""

    def __init__(self, start, end):
        self.end = end
        self.targets = [start + (end - start) * (k + .5) / 8 for k in range(8)]
        self.chosen = {}
        self.tail = deque(maxlen=8)

    @staticmethod
    def _rgb(frame):
        import cv2
        return cv2.resize(frame.to_ndarray(format='rgb24'), (224, 224), interpolation=cv2.INTER_LINEAR)

    def add(self, t, frame):
        n = len(self.chosen)
        if n == 8:
            return
        if t >= self.targets[n]:
            # 已命中的位置立即缩小，只保留最近的候补帧引用，不积累整段原图。
            self.chosen[t] = self._rgb(frame)
            if n == 7:
                self.tail.clear()
        else:
            self.tail.append((t, frame))

    def pixels(self):
        if not self.tail and not self.chosen:
            raise ValueError('ViCLIP 切片内没有可用画面，不能借用相邻切片的帧')
        for t, frame in reversed(self.tail):
            if len(self.chosen) == 8:
                break
            self.chosen[t] = self._rgb(frame)
        # 够八帧时不重复；不足八帧时按时间顺序均匀重复段内帧。
        images = [self.chosen[t] for t in sorted(self.chosen)]
        return np.stack([images[(2 * k + 1) * len(images) // 16] for k in range(8)])


def _samples(path, spans, check):
    import av
    pending = sorted(range(len(spans)), key=spans.__getitem__, reverse=True)
    active = {}
    # 只交给 libav 已打开的文件；不解析 URL、播放列表或外部媒体引用。
    with path.open('rb') as fp, av.open(fp, format='mp4', options={'protocol_whitelist': 'none'}) as src:
        if not src.streams.video:
            raise ValueError('ViCLIP 净片没有视频流')
        stream = src.streams.video[0]
        stream.codec_context.thread_count = 2
        # 净片 libx264 通常每帧仅一个 slice；仍用两个解码线程，按帧并行，
        # libav 按显示顺序交付。不要额外 seek、改帧率或改 RGB 转换。
        if stream.codec_context.name == 'h264':
            stream.codec_context.thread_type = 'FRAME'
        origin = Fraction(src.start_time or 0, av.time_base)
        previous = -math.inf
        for frame in src.decode(stream):
            check()
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                raise ValueError('ViCLIP 帧损坏或缺少显示时间')
            # 先减容器起点再转浮点，避免非零起点相减时把右端帧误收进来。
            t = float(frame.pts * frame.time_base - origin)
            if t <= previous:
                raise ValueError('ViCLIP 帧显示时间没有递增')
            previous = t
            while pending and spans[pending[-1]][0] <= t:
                i = pending.pop()
                active[i] = _Window(*spans[i])
            for i in tuple(active):
                if t >= active[i].end:
                    yield i, active.pop(i).pixels()
                else:
                    active[i].add(t, frame)
            if not pending and not active:
                return
        if pending:
            raise ValueError('ViCLIP 切片内没有可用画面，净片已结束')
        for i, window in active.items():
            check()
            yield i, window.pixels()


@contextmanager
def _lease(mask=''):
    """只有确认单卡后才持有项目锁，直至独立进程彻底回收。"""
    if not mask:
        yield None
        return
    if sys.platform != 'linux':
        raise accel.DeviceError('ViCLIP 不能在本平台传递显卡锁描述符')
    if not is_cuda_uuid(mask):
        raise accel.DeviceError('ViCLIP 需要指定唯一的 CUDA 显卡')
    import fcntl
    try:
        if _LOCK.resolve() != _LOCK:
            raise accel.DeviceError('ViCLIP 显卡锁路径异常')
        _LOCK.parent.mkdir(parents=True, exist_ok=True)
        lease = _LOCK.open('ab')
    except OSError:
        raise accel.DeviceError('ViCLIP 无法打开显卡锁') from None
    with lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _GPUUnavailable('ViCLIP 显卡正在使用中') from None
        except OSError:
            raise accel.DeviceError('ViCLIP 无法取得显卡锁') from None
        yield lease


class _GPUUnavailable(accel.DeviceError):
    pass


class _MPSUnavailable(_GPUUnavailable):
    pass


def _finish(proc, check, *, mps=False, awaiting=False):
    while proc.poll() is None:
        check()
        time.sleep(.03)
    check()
    if proc.returncode == 20:
        raise accel.DeviceError('ViCLIP 设备隔离启动失败')
    if mps and awaiting and proc.returncode == 26:
        # 写入遇到断管时也要检查读端；不能把残缺或多余的回执解释为硬件错误。
        if proc.stdout.read(1):
            raise accel.DeviceError('ViCLIP MPS 回执异常')
        raise _MPSUnavailable('ViCLIP MPS 忙碌、不可用、统一内存不足或缺少所需算子')
    if not mps and proc.returncode == 21:
        raise _GPUUnavailable('ViCLIP 所选显卡不可用、显存不足或不支持原生 BF16')
    if proc.returncode:
        reason = {22: '模型或源码 SHA256 校验失败' if sys.platform == 'linux' else '权重缺失或 SHA256 校验失败',
                  23: '视觉塔加载失败，请检查本地推理环境', 24: '模型推理失败',
                  25: '可用内存不足'}.get(proc.returncode, '进程异常退出')
        raise RuntimeError('ViCLIP ' + reason)


_CUDA_HEADER = struct.Struct('<7Q')  # 峰值、池峰值、预算、总量、前空闲、原有池、后空闲（字节）


def _cuda_usage(receipt, previous):
    from .viclip_worker import _MIN_CUDA
    from .wemm_worker import _cuda_capacity

    allocated, peak, limit, total, before, own, after = receipt
    if not (0 < allocated <= peak <= limit and _MIN_CUDA <= limit < total
            and own <= peak and before + own <= total and 256 << 20 <= after <= total
            and limit <= _cuda_capacity(total, before, own)
            and (not previous or (total == previous['total_bytes'] and limit <= previous['budget_bytes']
                                  and allocated >= previous['peak_allocated'] and peak >= previous['peak_reserved']))):
        raise accel.DeviceError('ViCLIP 显存统计异常')
    return dict(peak_allocated=allocated, peak_reserved=peak, budget_bytes=limit, total_bytes=total)


def _exchange(proc, count, check, *, cuda=False):
    # 严格一问一答。只写一个字节，读端即使只收到半条消息也能按时取消。
    check()
    try:
        proc.stdin.write(bytes([count]))
    except BrokenPipeError:
        _finish(proc, check)
        raise RuntimeError('ViCLIP 进程提前退出') from None
    packet = bytearray()
    size = (_CUDA_HEADER.size if cuda else 16) + count * 512 * 4
    poll = select.poll()
    poll.register(proc.stdout, select.POLLIN)
    while len(packet) < size:
        check()
        if not poll.poll(100):
            continue
        chunk = os.read(proc.stdout.fileno(), size - len(packet))
        if not chunk:
            _finish(proc, check)
            raise RuntimeError('ViCLIP 响应不完整')
        packet.extend(chunk)
    return _unpack(packet, count, cuda=cuda)


def _unpack(packet, count, *, cuda=False):
    if cuda:
        return _vectors(packet, count, _CUDA_HEADER.size), _CUDA_HEADER.unpack_from(packet)
    peaks = struct.unpack_from('<QQ', packet)
    return _vectors(packet, count, 16), peaks


def _vectors(packet, count, offset):
    vectors = np.frombuffer(packet, '<f4', offset=offset).reshape(count, 512)
    if not np.isfinite(vectors).all() or (np.abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-4).any():
        raise RuntimeError('ViCLIP 切片向量异常')
    return vectors


def _pipe_batch(proc, batch, *, mps=False, cuda=False):
    # Windows 匿名管道不能 poll；把双向阻塞 I/O 都留给同一个线程。只在
    # 收到完整响应后才提交下一批，不把像素写入工作目录或命令行。
    for part in (bytes([len(batch)]), *batch):
        view = memoryview(part).cast('B')
        while view:
            sent = proc.stdin.write(view)
            if not sent:
                raise BrokenPipeError
            view = view[sent:]
    header = 8 + _CUDA_HEADER.size if cuda else 24  # 包括实际推理进程 PID。
    size = (_MPS_HEADER.size if mps else header) + len(batch) * 512 * 4
    packet = bytearray()
    while len(packet) < size:
        try:
            chunk = proc.stdout.read(size - len(packet))
        except OSError:
            if mps and packet:
                raise accel.DeviceError('ViCLIP MPS 回执不完整') from None
            raise
        if not chunk:
            if mps and packet:
                raise accel.DeviceError('ViCLIP MPS 回执不完整')
            raise EOFError
        packet.extend(chunk)
        if mps and len(packet) >= 16 and packet[8:16] != _MPS_TAG:
            raise accel.DeviceError('ViCLIP MPS 设备或精度回执异常')
    return packet


def _native_exchange(pool, proc, batch, check, worker_pid, *, sequence=None, cuda=False):
    check()
    mps = sequence is not None
    options = {'cuda': True} if cuda else {'mps': True} if mps else {}
    future = pool.submit(_pipe_batch, proc, tuple(batch), **options)
    while not future.done():
        check()
        wait((future,), timeout=.05)
    try:
        packet = future.result()
    except (EOFError, OSError):
        _finish(proc, check, mps=mps, awaiting=True)
        raise RuntimeError('ViCLIP 响应不完整') from None
    pid, = struct.unpack_from('<Q', packet)
    from .native_runtime import matches_worker
    if not (matches_worker(proc.pid, pid) if worker_pid is None else pid == worker_pid):
        raise RuntimeError('ViCLIP 进程编号异常')
    if mps:
        _, tag, seq, allocated, driver, limit = _MPS_HEADER.unpack_from(packet)
        from .native_runtime import valid_mps_usage
        if (tag != _MPS_TAG or seq != sequence or len(batch) != 1
                or not valid_mps_usage(allocated, driver, limit)):
            raise accel.DeviceError('ViCLIP MPS 批次或内存统计异常')
        usage = dict(mps_allocated_bytes=allocated, mps_driver_bytes=driver, mps_limit_bytes=limit)
        return _vectors(packet, 1, _MPS_HEADER.size), usage, pid
    vectors, peaks = _unpack(memoryview(packet)[8:], len(batch), cuda=cuda)
    return vectors, peaks, pid


@contextmanager
def _prefetch(path, spans, check):
    """CPU 顺序抽取原来的八帧，和子进程的冷启动、推理重叠。只缓存已缩小的图。"""
    # 一组约 1.15 MiB。只预取两个窗口；传输层仍按原顺序组成四片批次。
    slots = Queue(maxsize=2)
    stop = threading.Event()
    decode_error = None

    class Stopped(Exception):
        pass

    def active():
        if stop.is_set():
            raise Stopped
        check()

    def send(value):
        while not stop.is_set():
            try:
                slots.put(value, timeout=.05)
                return
            except Full:
                continue

    def produce():
        nonlocal decode_error
        try:
            active()
            for sample in _samples(path, spans, active):
                active()
                send(sample)
        except Stopped:
            pass
        except BaseException as exc:
            decode_error = exc
            send(exc)
        finally:
            send(None)

    def consume():
        while True:
            check()
            try:
                item = slots.get(timeout=.05)
            except Empty:
                continue
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    decoder = threading.Thread(target=produce, name='viclip-samples', daemon=True)
    decoder.start()
    retry = False
    try:
        yield consume()
    except _MPSUnavailable:
        retry = True
        raise
    finally:
        stop.set()
        decoder.join()
        # 预取线程可能已遇到坏帧，而主线程仍在等设备。不能靠换设备绕过检查。
        if retry and decode_error is not None:
            raise decode_error


def _stop_windows_job(job):
    import _winapi as win
    import ctypes as ct
    from contextlib import ExitStack
    from ctypes import wintypes as wt
    from .native_runtime import _win_api

    class Members(ct.Structure):  # JOBOBJECT_BASIC_PROCESS_ID_LIST
        _fields_ = [('total', wt.DWORD), ('count', wt.DWORD), ('pids', ct.c_size_t * 64)]

    query = _win_api('QueryInformationJobObject', wt.BOOL, wt.HANDLE, wt.INT, wt.LPVOID, wt.DWORD, wt.LPVOID)
    member = _win_api('IsProcessInJob', wt.BOOL, wt.HANDLE, wt.HANDLE, ct.POINTER(wt.BOOL))
    terminate = _win_api('TerminateJobObject', wt.BOOL, wt.HANDLE, wt.UINT)
    # TerminateJobObject 返回、Job 活跃数归零时，进程仍可能占用工作目录。
    # 终止前固定成员句柄，逐个等到内核确认退出；不按任何 PID 杀进程。
    with ExitStack() as stack:
        members, handles = Members(), []
        try:
            if not query(job, 3, ct.byref(members), ct.sizeof(members), None):
                raise RuntimeError('ViCLIP 无法核实隔离进程')
            for pid in members.pids[:members.count]:
                try:
                    handle = win.OpenProcess(win.SYNCHRONIZE | 0x1000, False, pid)
                except OSError as exc:
                    if exc.winerror == 87:  # ERROR_INVALID_PARAMETER: 已退出
                        continue
                    raise
                stack.callback(win.CloseHandle, handle)
                inside = wt.BOOL()
                if not member(handle, job, ct.byref(inside)):
                    raise RuntimeError('ViCLIP 无法核实进程身份')
                if inside.value:
                    handles.append(handle)
        finally:
            if not terminate(job, 1):
                raise RuntimeError('ViCLIP 无法回收隔离进程')
        for handle in handles:
            if win.WaitForSingleObject(handle, win.INFINITE) != 0:
                raise RuntimeError('ViCLIP 无法确认进程退出')


@contextmanager
def _windows_job(proc, channel):
    """挂起启动器，先纳入本次独占的匿名 Job，再允许它派生真正的解释器。"""
    import _winapi as win
    import ctypes as ct
    from ctypes import wintypes as wt
    from .native_runtime import _win_api

    assign = _win_api('AssignProcessToJobObject', wt.BOOL, wt.HANDLE, wt.HANDLE)
    close = _win_api('CloseHandle', wt.BOOL, wt.HANDLE)
    # Popen 已关闭主线程句柄，只用它保留的进程句柄，不按响应中的 PID 打开进程。
    resume = ct.WinDLL('ntdll.dll', winmode=0x800).NtResumeProcess
    resume.argtypes, resume.restype = (wt.HANDLE,), wt.LONG
    job = _win_api('CreateJobObjectW', wt.HANDLE, wt.LPVOID, wt.LPCWSTR)(None, None)
    if not job:
        raise RuntimeError('ViCLIP 无法建立进程隔离')
    try:
        if not assign(job, proc._handle) or resume(proc._handle) != 0:
            raise RuntimeError('ViCLIP 无法启动隔离进程')
        try:
            yield
        except BaseException:
            # EOF 与阻塞读写在同一线程串行。若卡在写像素或读半包，结束本次
            # Job 才能解阻。即使跳板先退出，也检查并回收仍属本次 Job 的进程。
            try:
                eof = channel.submit(proc.stdin.close)
                win.WaitForSingleObject(proc._handle, 500)
            finally:
                _stop_windows_job(job)
            eof.result()
            raise
        finally:
            channel.shutdown(wait=True)
    finally:
        if not close(job):
            raise RuntimeError('ViCLIP 无法关闭进程隔离句柄')


@contextmanager
def _worker_lifetime(proc, channel):
    try:
        with _windows_job(proc, channel) if sys.platform == 'win32' else nullcontext():
            yield
    finally:
        # Windows 隔离建立失败时，启动器仍处于挂起状态，尚未派生解释器。
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def _run(path, spans, lease, check, selected=None, *, mask='', mps=False):
    if mps and (sys.platform != 'darwin' or platform.machine().lower() != 'arm64' or mask != ''):
        raise accel.DeviceError('ViCLIP MPS 需要原生 Apple Silicon 且不能指定 CUDA 显卡')
    native = sys.platform in ('darwin', 'win32')
    gpu = bool(mask)
    if (lease is not None) != (gpu and not native):
        raise accel.DeviceError('ViCLIP 设备与显卡锁不匹配')
    if native and not _PYTHON.is_file():
        raise RuntimeError('ViCLIP 缺少本地推理环境，请检查安装')
    rows = {i: j for j, i in enumerate(selected)} if selected is not None else None
    result = np.empty((len(spans) if rows is None else len(rows), 512), np.float32)
    transport = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='viclip-pipe') if native else
                 os.fdopen(os.memfd_create('viclip-rgb'), 'wb', buffering=0))
    with transport as channel, tempfile.TemporaryDirectory(prefix='viclip-') as home, \
            _prefetch(path, spans, check) as samples:
        cmd = [str(_PYTHON), '-IB', str(_WORKER), str(os.getpid())]
        if native:
            cmd.append('mps' if mps else 'cuda' if gpu else 'cpu')
            options = dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if sys.platform == 'win32':
                options['creationflags'] |= 0x4  # CREATE_SUSPENDED
        else:
            fd = channel.fileno()
            lock = lease.fileno() if gpu else -1
            cmd.extend([str(fd), str(lock)])
            options = dict(start_new_session=True, pass_fds=(fd, lock) if gpu else (fd,))
        check()
        with subprocess.Popen(cmd, cwd=home, env=_environment(home, mask), **options,
                              bufsize=0, close_fds=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc:
            with _worker_lifetime(proc, channel):
                indices, batch = [], []
                pid = None if native else proc.pid
                done = encoded = received = largest = 0
                usage = {}
                for i, pixels in samples:
                    check()
                    if native:
                        batch.append(pixels)
                    elif os.pwrite(fd, pixels, len(indices) * pixels.nbytes) != pixels.nbytes:
                        raise RuntimeError('ViCLIP 采样传输失败')
                    indices.append(i)
                    if mps or len(indices) == 4 or done + len(indices) == len(spans):
                        # MPS 每批一片，其他后端保持原分批。每个窗口都采样并检查，
                        # 只跳过整批均不参与比较的前向，不能重排或凑批。
                        if rows is None or any(index in rows for index in indices):
                            if mps:
                                vectors, receipt, pid = _native_exchange(channel, proc, batch, check, pid,
                                                                         sequence=encoded + 1)
                                if usage and usage['mps_limit_bytes'] != receipt['mps_limit_bytes']:
                                    raise accel.DeviceError('ViCLIP MPS 内存上限发生变化')
                                usage = receipt
                            elif native:
                                vectors, peaks, pid = _native_exchange(channel, proc, batch, check, pid, cuda=gpu)
                            else:
                                vectors, peaks = _exchange(proc, len(indices), check, cuda=gpu)
                            if gpu:
                                usage = _cuda_usage(peaks, usage)
                            if not mps and not gpu and peaks != (0, 0):
                                raise accel.DeviceError('ViCLIP CPU 隔离异常')
                            encoded += len(indices)
                            largest = max(largest, len(indices))
                            for index, vector in zip(indices, vectors):
                                if rows is None or index in rows:
                                    result[index if rows is None else rows[index]] = vector
                                    received += 1
                        done += len(indices)
                        indices.clear()
                        batch.clear()
                proc.stdin.close()
                _finish(proc, check, mps=mps)
                if mps and proc.stdout.read(1):
                    raise accel.DeviceError('ViCLIP MPS 回执长度异常')
                if done != len(spans) or received != len(result):
                    raise RuntimeError('ViCLIP 缺少切片向量')
                if gpu and proc.stdout.read(1):
                    raise accel.DeviceError('ViCLIP CUDA 回执长度异常')
                if not mps and not gpu:
                    usage = dict(peak_allocated=peaks[0], peak_reserved=peaks[1])
                return result, dict(device='mps' if mps else 'cuda' if gpu else 'cpu', pid=pid,
                                    dtype='autocast_bf16' if gpu else 'float32',
                                    batch=largest, clips=encoded, sampled=done, returned=received,
                                    **usage)


class _HandoffFailure(Exception):
    """只标记交接的进入和退出失败，与可重试的推理设备故障分开。"""


@contextmanager
def _windows_handoff(cancel):
    # 只转换交接自身的错误；_run 的设备不可用仍由原有策略处理。
    def require(action):
        try:
            action()
        except Exception as exc:
            raise _HandoffFailure from exc

    stack = ExitStack()
    require(lambda: stack.enter_context(cancel.before_viclip(cancel)))
    try:
        yield
    finally:
        require(stack.close)


def extract_centers(cleaned_path, clips, *, cancel_event=None, indices=None) -> np.ndarray:
    """返回 float32 [N,512] 单位向量。默认全量；给出 indices 时只返回这些原行。

    仍顺序检查整份净片的所有切片。仅自动模式可换设备，按完全相同的候选子集重跑。
    """
    _STATS.set(None)
    if sys.platform not in ('linux', 'darwin', 'win32'):
        raise RuntimeError('ViCLIP 需要 Linux、Windows x64 或 macOS。')
    deadline = time.monotonic() + _TIMEOUT

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError('ViCLIP 任务已取消')
        if time.monotonic() >= deadline:
            raise TimeoutError('ViCLIP 任务超时')

    check()
    spans = _ranges(clips)
    if indices is not None:
        indices = tuple(indices)
        if (any(type(i) is not int or not 0 <= i < len(spans) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError('ViCLIP 切片编号异常')
        if not indices:
            return np.empty((0, 512), np.float32)
    if not spans:
        return np.empty((0, 512), np.float32)
    mps = False
    fallback = ''
    try:
        path = Path(cleaned_path)
        if not path.is_file():
            raise ValueError('ViCLIP 需要可读的本地净片')
        devices = model_devices(cancel_event)
        for i, (device, mask) in enumerate(devices):
            mps = device.kind == 'mps'
            check()
            if mps and (device.index != 0 or device.uuid or mask != ''):
                raise accel.DeviceError('ViCLIP MPS 设备绑定无效')
            if fallback and (device.kind != 'cpu' or device.key != 'cpu' or mask != ''):
                raise accel.DeviceError('ViCLIP MPS 仅可回退到 CPU')
            try:
                guard = nullcontext()
                if mask and sys.platform == 'linux':
                    guard = _lease(mask)
                elif ((mask and sys.platform == 'win32') or mps) and getattr(cancel_event, 'before_viclip', None):
                    guard = _windows_handoff(cancel_event)
                with guard as lease:
                    check()
                    output, stats = _run(path, spans, lease, check, indices, mask=mask,
                                         **({'mps': True} if mps else {}))
            except _GPUUnavailable as exc:
                check()
                if i == len(devices) - 1 or (not mask and not mps):
                    raise
                if mps:
                    if not isinstance(exc, _MPSUnavailable) or accel.selected(cancel_event) != 'auto':
                        raise
                    fallback = str(exc) or 'ViCLIP MPS 不可用'
                continue
            check()
            detail = ''
            if mps:
                if stats.get('device') != 'mps' or stats.get('dtype') != 'float32':
                    raise accel.DeviceError('ViCLIP MPS 设备或精度不匹配')
                detail = 'FP32'
            elif fallback:
                if stats.get('device') != 'cpu':
                    raise accel.DeviceError('ViCLIP CPU 回退设备不匹配')
                stats['fallback'] = detail = fallback
            if cancel_event is not None:
                accel.note(cancel_event, 'viclip', device, detail)
            _STATS.set(stats)
            return output
    except _HandoffFailure as exc:
        # 取消优先，但不能让交接期间跨过的总时限覆盖已有错误，触发片长降级。
        if cancel_event.is_set():
            raise InterruptedError('ViCLIP 任务已取消') from None
        if isinstance(exc.__cause__, InterruptedError):
            raise exc.__cause__ from None
        raise accel.DeviceError('ViCLIP 显卡交接失败。') from exc.__cause__
    except (InterruptedError, accel.DeviceError):
        if not (mps or fallback):
            check()
        elif cancel_event is not None and cancel_event.is_set():
            raise InterruptedError('ViCLIP 任务已取消') from None
        raise
    except Exception as exc:
        if mps or fallback:
            # 上层允许普通视觉故障降级为仅修片长；这里不能掩盖错误或换算法。
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError('ViCLIP 任务已取消') from None
            message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else ''
            if not message.startswith('ViCLIP '):
                message = 'ViCLIP 任务超时' if isinstance(exc, TimeoutError) else 'ViCLIP 净片解码或独立进程运行失败'
            raise accel.DeviceError(message) from None
        check()
        if isinstance(exc, (ValueError, RuntimeError)) and str(exc).startswith('ViCLIP '):
            raise
        raise RuntimeError('ViCLIP 净片解码或独立进程运行失败') from None