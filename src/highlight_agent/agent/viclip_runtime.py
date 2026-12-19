"""净片 → ViCLIP-B/16。应用只做 CPU 解码；匿名缓冲区一次传至多四个切片。"""
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from fractions import Fraction
import math
import os
from pathlib import Path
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
_STATS = ContextVar('viclip_stats', default=None)


def last_stats():
    """同一调用上下文最近一次成功推理的设备和分配器峰值，非整卡统计。"""
    return dict(_STATS.get() or {})


def _environment(home, gpu):
    # 保留原参数名，但 GPU 必须传完整 UUID，不能再把 True 解释为物理卡 0。
    mask = gpu or ''
    if mask and not is_cuda_uuid(mask):
        raise accel.DeviceError('ViCLIP 需要指定唯一的 CUDA 显卡')
    return {
        **({'HIGHLIGHT_RUNTIME_ROOT': _ROOT} if _ROOT is not None else {}),
        'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': home, 'TMPDIR': home,
        'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'XDG_CACHE_HOME': home, 'TORCH_HOME': home,
        'HF_HOME': home, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1',
        'PYTORCH_JIT': '0', 'TORCHDYNAMO_DISABLE': '1', 'TORCH_COMPILE_DISABLE': '1',
        'TORCH_DEVICE_BACKEND_AUTOLOAD': '0',  # 只用内置 CPU/CUDA，不扫描或加载第三方设备插件。
        'CUDA_DISABLE_PTX_JIT': '1', 'CUDA_CACHE_DISABLE': '1',
        'CUDA_VISIBLE_DEVICES': mask,
        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
    }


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
        raise accel.DeviceError('ViCLIP 仅支持 Linux。')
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


def _finish(proc, check):
    while proc.poll() is None:
        check()
        time.sleep(.03)
    check()
    if proc.returncode == 20:
        raise accel.DeviceError('ViCLIP 设备隔离启动失败')
    if proc.returncode == 21:
        raise _GPUUnavailable('ViCLIP 所选显卡不可用、显存不足或不支持原生 BF16')
    if proc.returncode:
        reason = {22: '模型或源码 SHA256 校验失败',
                  23: '视觉塔加载失败', 24: '模型推理失败'}.get(proc.returncode, '进程异常退出')
        raise RuntimeError('ViCLIP ' + reason)


def _exchange(proc, count, check):
    # 严格一问一答。只写一个字节，读端即使只收到半条消息也能按时取消。
    check()
    try:
        proc.stdin.write(bytes([count]))
    except BrokenPipeError:
        _finish(proc, check)
        raise RuntimeError('ViCLIP 进程提前退出') from None
    packet = bytearray()
    size = 16 + count * 512 * 4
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
    peaks = struct.unpack_from('<QQ', packet)
    vectors = np.frombuffer(packet, '<f4', offset=16).reshape(count, 512)
    if not np.isfinite(vectors).all() or (np.abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-4).any():
        raise RuntimeError('ViCLIP 切片向量异常')
    return vectors, peaks


@contextmanager
def _prefetch(path, spans, check):
    """CPU 顺序抽取原来的八帧，和子进程的冷启动、推理重叠。只缓存已缩小的图。"""
    # 最多 64 组 8×224×224 RGB，不增加显存，不改变分批和样本顺序。
    slots = Queue(maxsize=64)
    stop = threading.Event()

    def active():
        if stop.is_set():
            raise InterruptedError
        check()

    def send(value):
        while not stop.is_set():
            try:
                slots.put(value, timeout=.05)
                return
            except Full:
                continue

    def produce():
        try:
            active()
            for sample in _samples(path, spans, active):
                active()
                send(sample)
        except BaseException as exc:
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
    try:
        yield consume()
    finally:
        stop.set()
        decoder.join()


def _run(path, spans, lease, check, selected=None, *, mask=''):
    gpu = lease is not None
    if gpu != bool(mask):
        raise accel.DeviceError('ViCLIP 设备与显卡锁不匹配')
    rows = {i: j for j, i in enumerate(selected)} if selected is not None else None
    result = np.empty((len(spans) if rows is None else len(rows), 512), np.float32)
    with tempfile.TemporaryDirectory(prefix='viclip-') as home, \
            os.fdopen(os.memfd_create('viclip-rgb'), 'wb', buffering=0) as shared, \
            _prefetch(path, spans, check) as samples:
        fd = shared.fileno()
        lock = lease.fileno() if gpu else -1
        cmd = [str(_PYTHON), '-IB', str(_WORKER), str(os.getpid()), str(fd), str(lock)]
        check()
        with subprocess.Popen(cmd, cwd=home, env=_environment(home, mask), start_new_session=True,
                              pass_fds=(fd, lock) if gpu else (fd,), bufsize=0, close_fds=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc:
            try:
                indices = []
                done = encoded = received = largest = 0
                for i, pixels in samples:
                    check()
                    if os.pwrite(fd, pixels, len(indices) * pixels.nbytes) != pixels.nbytes:
                        raise RuntimeError('ViCLIP 采样传输失败')
                    indices.append(i)
                    if len(indices) == 4 or done + len(indices) == len(spans):
                        # 保持原来所有窗口的 PTS、空段检查、采样和分批。只跳过
                        # 整批均不参与比较的前向，不能重排或凑批改变数值路径。
                        if rows is None or any(index in rows for index in indices):
                            vectors, peaks = _exchange(proc, len(indices), check)
                            encoded += len(indices)
                            largest = max(largest, len(indices))
                            for index, vector in zip(indices, vectors):
                                if rows is None or index in rows:
                                    result[index if rows is None else rows[index]] = vector
                                    received += 1
                        done += len(indices)
                        indices.clear()
                proc.stdin.close()
                _finish(proc, check)
                if done != len(spans) or received != len(result):
                    raise RuntimeError('ViCLIP 缺少切片向量')
                if gpu and not 0 < peaks[0] <= peaks[1] <= 3_000_000_000:
                    raise accel.DeviceError('ViCLIP 显存统计异常')
                if not gpu and peaks != (0, 0):
                    raise accel.DeviceError('ViCLIP CPU 隔离异常')
                return result, dict(device='cuda' if gpu else 'cpu', pid=proc.pid,
                                    dtype='autocast_bf16' if gpu else 'float32',
                                    batch=largest, clips=encoded, sampled=done, returned=received,
                                    peak_allocated=peaks[0], peak_reserved=peaks[1])
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def extract_centers(cleaned_path, clips, *, cancel_event=None, indices=None) -> np.ndarray:
    """返回 float32 [N,512] 单位向量。默认全量；给出 indices 时只返回这些原行。

    仍顺序检查整份净片的所有切片。仅自动模式可换设备，按完全相同的候选子集重跑。
    """
    _STATS.set(None)
    if sys.platform != 'linux':
        raise RuntimeError('ViCLIP 仅支持 Linux，macOS 和 Windows 请使用 MobileNet。')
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
    try:
        path = Path(cleaned_path)
        if not path.is_file():
            raise ValueError('ViCLIP 需要可读的本地净片')
        devices = model_devices(cancel_event)
        for i, (device, mask) in enumerate(devices):
            check()
            try:
                with _lease(mask) if mask else nullcontext() as lease:
                    output, stats = _run(path, spans, lease, check, indices, mask=mask)
            except _GPUUnavailable:
                check()
                if not mask or i == len(devices) - 1:
                    raise
                continue
            check()
            if cancel_event is not None:
                accel.note(cancel_event, 'viclip', device)
            _STATS.set(stats)
            return output
    except accel.DeviceError:
        check()
        raise
    except Exception as exc:
        check()
        if isinstance(exc, (ValueError, RuntimeError)) and str(exc).startswith('ViCLIP '):
            raise
        raise RuntimeError('ViCLIP 净片解码或独立进程运行失败') from None
