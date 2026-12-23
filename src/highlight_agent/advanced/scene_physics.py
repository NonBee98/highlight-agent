"""净片上的物理量，不评分、不切片。只使用片内 [start, end) 的视频 PTS。"""
import math
import struct
import tempfile
from contextlib import ExitStack, closing
from heapq import merge
from itertools import islice
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from ..preprocessing import motion


_FLOW = motion.Settings(analysis_fps=20, long_edge=320, max_points=140)
_LEVELS = ('低', '中', '高')
_FIELDS = ('blur', 'motion', 'shake')
_WORKERS = 3
_IN_FLIGHT = 2 * _WORKERS


def _check(event):
    if event is not None and event.is_set():
        raise InterruptedError('画面物理测量已取消')


def _time(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('时间必须是有限非负秒数')
    return value


def _quantile(samples, q=0.65):
    """(观测值, 时长) 的加权分位数。用持续的变化而非单次极值。"""
    target = q * sum(dt for _, dt in samples)
    for value, dt in sorted(samples):
        target -= dt
        if target <= 0:
            return value
    return None


def _level(value, medium, high):
    if value is None:
        return '未知'
    return _LEVELS[bisect_right((medium, high), value)]


def combine(items):
    """按源片时长汇总各项，保留实际观测档，不把未知当低，也不插值出新档。"""
    items = list(items)
    result = {}
    for name in _FIELDS:
        samples = []
        total = 0
        for item in items:
            dt = _time(item['end']) - _time(item['start']) if len(items) > 1 else 1
            if dt <= 0:
                raise ValueError('切片时长必须为正')
            total += dt
            label = item['physical'][name]
            if label != '未知':
                samples.append((_LEVELS.index(label), dt))
        enough = samples and sum(t for _, t in samples) >= total / 2
        result[name] = _LEVELS[_quantile(samples)] if enough else '未知'
    return result


def _gray(frame, sar, edge):
    w, h = frame.width * sar, frame.height
    scale = min(1., edge / max(w, h))
    image = frame.reformat(width=max(1, round(w * scale)), height=max(1, round(h * scale)),
                           format='gray', interpolation='AREA', threads=1).to_ndarray()
    if frame.rotation:
        image = np.ascontiguousarray(np.rot90(image, round(frame.rotation / 90)))
    return image


def _contrast(gray):
    # 均匀墙面上的细颗粒噪声不应提供清晰或静止的证据。
    return min(gray.shape) >= 24 and cv2.meanStdDev(cv2.blur(gray, (3, 3)))[1].item() >= 3.5


def _edge_ratio(gray):
    """强边缘再模糊后的梯度保留率。边缘本已宽时，增加平滑的影响较小。"""
    if not _contrast(gray):
        return None
    src = gray.astype(np.float32)

    def gradient(sigma):
        smoothed = cv2.GaussianBlur(src, (0, 0), sigma)
        x = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, scale=1/8)
        y = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, scale=1/8)
        return cv2.magnitude(x, y)[3:-3, 3:-3]

    fine = gradient(0.5)
    mean, std = cv2.meanStdDev(fine)
    peaks = (fine == cv2.dilate(fine, None)) & (fine > max(2., mean.item() + std.item()))
    y, x = np.nonzero(peaks)
    h, w = peaks.shape
    if len(x) < 24 or np.unique(4 * (y * 3 // h) + x * 4 // w).size < 3:
        return None
    return float(np.median(gradient(1.3)[y, x] / fine[y, x]))


def _change(prev, current, matrix):
    """去相机相似变换后的变化面积。排除新露出的画面、插值边缘及整体明暗漂移。"""
    h, w = prev.shape
    aligned = cv2.warpAffine(prev, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(np.ones_like(prev), matrix, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    if np.count_nonzero(valid) < 0.6 * valid.size:
        return None
    delta = cv2.subtract(current, aligned, dtype=cv2.CV_16S)
    delta = cv2.GaussianBlur(delta, (5, 5), 1.)
    bias = int(np.median(delta[::4, ::4][valid[::4, ::4]]))
    return float(np.mean(np.abs(delta[valid] - bias) > 14))


class _Pair:
    """消费 motion.measure_pair 的同一次双向 LK 和 RANSAC，保留前景轨迹。"""
    velocity = None

    def observe(self, m, prev, current, total, a, b, matrix):
        h, w = prev.shape
        residual = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
        background = a[residual <= 1.5]
        # 不能把一小块纹理或切换后偶然存活的几个角点当成相机。
        if len(background) < max(12, 0.3 * total, 0.55 * len(a)):
            return
        x, y = background.T
        if np.unique(5 * (y * 4 // h) + x * 5 // w).size < 6:
            return
        change = _change(prev, current, matrix)
        if change is None or change > 0.5:
            return
        # 去亚像素配准噪声；看残差上尾而非全图均值，少数错配不作峰值。
        pixels = max(0., float(np.quantile(residual, 0.90)) - 0.45)
        self.local = 100 * pixels / (math.hypot(w, h) * m.dt)
        self.change = change / m.dt
        # %画面对角线/s；旋转、变焦折到半径 0.3 对角线处。必须保留方向！
        self.velocity = np.array([m.vx, m.vy, 30 * math.radians(m.rotation), 0.3 * m.zoom])


def _observe(prev, gray, last, t, edge):
    """只读已缩小的灰度图；不把解码器、原帧或切片的可变状态交给工作线程。"""
    sample = (t, _edge_ratio(edge)) if edge is not None else None
    if prev is None:
        return sample, None
    pair = _Pair()
    if 0.001 <= t - last <= 0.25 and _contrast(gray) and _contrast(prev):
        motion.measure_pair(prev, gray, last, t, _FLOW, _repeat=pair)
    return sample, pair


_BLOCK = 512
_WEIGHT = struct.Struct('=dd')


def _read_rows(source, fmt, first, stop, cancel):
    # 归并的多个游标共享同一个临时文件，读下一小批时各自恢复偏移。
    while first < stop:
        _check(cancel)
        count = min(128, stop - first)
        source.seek(first * fmt.size)
        block = source.read(count * fmt.size)
        if len(block) != count * fmt.size:
            raise OSError('物理测量记录不完整')
        yield from fmt.iter_unpack(block)
        first += count


class _Rows:
    """短片只用内存。长片保留全精度观测，按原顺序重放，无需保留 Python 元组。"""
    def __init__(self, stack, width, cancel):
        self.fmt = struct.Struct('=' + 'd' * width)
        self.file = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=self.fmt.size * _BLOCK))
        self.cancel = cancel
        self.count = 0

    def append(self, row):
        self.file.write(self.fmt.pack(*row))
        self.count += 1

    def __len__(self):
        return self.count

    def __iter__(self):
        return _read_rows(self.file, self.fmt, 0, self.count, self.cancel)

    def quantile(self, column, q=.65):
        # 与 _quantile 相同的求和顺序、(值, 权重) 顺序和逐项减法，不能换成分块分位数。
        if self.count <= _BLOCK:
            return _quantile([(row[column], row[0]) for row in self], q)
        remaining = q * sum(row[0] for row in self)
        with closing(self._sorted(column)) as ordered:
            for value, weight in ordered:
                remaining -= weight
                if remaining <= 0:
                    return value
        return None

    def _sorted(self, column):
        with ExitStack() as stack:
            source = stack.enter_context(tempfile.TemporaryFile())
            rows = ((row[column], row[0]) for row in self)
            while batch := list(islice(rows, _BLOCK)):
                batch.sort()
                for row in batch:
                    source.write(_WEIGHT.pack(*row))
            width = _BLOCK
            # 每轮至多打开两个文件、16 个小读缓冲；不为每个有序段保留一个句柄。
            while width < self.count:
                stride = width * 16
                dest = stack.enter_context(tempfile.TemporaryFile()) if stride < self.count else None
                for base in range(0, self.count, stride):
                    runs = (_read_rows(source, _WEIGHT, start, min(start + width, self.count), self.cancel)
                            for start in range(base, min(base + stride, self.count), width))
                    if dest is None:
                        yield from merge(*runs)
                        return
                    for row in merge(*runs):
                        dest.write(_WEIGHT.pack(*row))
                source.close()
                source, width = dest, stride


class _Slice:
    def __init__(self, clip, pool, cancel_event, files):
        self.clip = clip
        self.pool = pool
        self.cancel_event = cancel_event
        self.pending = deque()
        self.frames = self.attempts = 0
        self.first = self.last = None
        self.edge = None
        self.edges = _Rows(files, 2, cancel_event)
        self.pairs = _Rows(files, 4, cancel_event)
        self.shake = _Rows(files, 2, cancel_event)
        self.history = deque(maxlen=3)
        self.prev = None
        self.seam = None

    def add(self, t, frame, sar, seam):
        if self.prev is None or seam != self.seam:
            self.prev = None
            self.seam = seam
            self.anchor = self.next_edge = t
            self.tick = None
        # 每个 PTS 窗内取相邻两帧，避免等间隔隔帧采样把左右往复抖动混叠为静止。
        fps = 60 if self.clip['end'] - self.clip['start'] < 0.2 else _FLOW.analysis_fps
        tick = math.floor((t - self.anchor + 1e-9) * fps / 2)
        if tick != self.tick:
            self.tick, self.in_tick = tick, 0
        if self.in_tick == 2:
            return
        self.in_tick += 1
        if len(self.pending) >= _IN_FLIGHT:
            self._consume()
        gray = _gray(frame, sar, _FLOW.long_edge)
        edge = None
        if t + 1e-9 >= self.next_edge:
            edge = _gray(frame, sar, 640)
            self.next_edge = t + 0.25
        job = self.pool.submit(_observe, self.prev, gray, self.last, t, edge)
        self.pending.append((t, self.last, job))
        if not self.frames:
            self.first = t
        self.frames += 1
        self.last, self.prev = t, gray

    def _finish_edge(self, stop):
        if self.edge is not None:
            t, ratio = self.edge
            if ratio is not None:
                self.edges.append((min(0.5, stop - t), ratio))

    def _consume(self):
        # 严格按采样顺序归并；接缝后的首帧在这里重置历史，不影响尚未归并的前段。
        t, last, job = self.pending.popleft()
        edge, pair = job.result()
        _check(self.cancel_event)
        if edge is not None:
            self._finish_edge(edge[0])
            self.edge = edge
        if pair is None:
            self.history.clear()
            return
        dt = t - last
        self.attempts += 1
        if pair.velocity is None:
            self.history.clear()
            return
        self.pairs.append((dt, pair.local, pair.change, float(np.linalg.norm(pair.velocity))))
        self.history.append((t - dt / 2, pair.velocity, dt))
        if len(self.history) == 3:
            # 中间带符号速度减去前后速度按真实时间插值得到的趋势。
            # 对交替 ±A，速度幅值为 2A/dt。用相同的时间权重还原振幅，
            # 不能直接乘中间 dt（变帧率时会夸大长间隔、淹没短间隔的抖动）。
            (a, u, da), (b, v, db), (c, w, dc) = self.history
            f = (b - a) / (c - a)
            trend = u + (w - u) * f
            amplitude = float(np.linalg.norm(v - trend)) / (2 * (1 / db + (1 - f) / da + f / dc))
            self.shake.append(((c - a) / 2, amplitude))

    def result(self):
        while self.pending:
            self._consume()
        end = self.clip['end']
        duration = end - self.clip['start']
        self._finish_edge(end)
        blur = self.edges.quantile(1, .5) if sum(w for w, _ in self.edges) >= duration * 0.4 else None
        local = change = camera = jitter = None
        tracked_time = sum(row[0] for row in self.pairs)
        if self.pairs and tracked_time >= duration * 0.35:
            local, change = (self.pairs.quantile(i) for i in (1, 2))
            camera = sum(dt * speed for dt, _, _, speed in self.pairs) / tracked_time
            if len(self.shake) >= 2 and sum(w for w, _ in self.shake) >= duration * 0.25:
                jitter = self.shake.quantile(1)
        # 两种局部证据取较强的一档：%对角线/s，变化面积占比/s。
        moving = '未知'
        if local is not None:
            moving = _LEVELS[max(bisect_right((2., 10.), local), bisect_right((0.15, 0.8), change))]
        physical = {'blur': _level(blur, 0.66, 0.81), 'motion': moving,
                    'shake': _level(jitter, 0.12, 0.4)}
        audit = {'first_pts': self.first, 'last_pts': self.last, 'frames': self.frames,
                 'blur_frames': len(self.edges), 'edge_ratio': blur, 'attempts': self.attempts,
                 'tracked': len(self.pairs), 'tracked_seconds': tracked_time,
                 'local_pct_s': local, 'change_fraction_s': change,
                 'camera_pct_s': camera, 'shake_samples': len(self.shake), 'jitter_pct': jitter}
        return dict(self.clip, physical=physical, measurements=audit)


def measure(video, clips, *, seams=(), cancel_event=None, seek=False):
    """默认顺序解码一次；人工片可回寻首片前的关键帧。两者共用原始 PTS 和片内采样。"""
    _check(cancel_event)
    clips = list(clips)
    seams = sorted(_time(t) for t in seams)
    seen = set()
    end = 0
    for item in clips:
        if not isinstance(item, dict):
            raise ValueError('切片必须是字典')
        idx = item.get('idx')
        start, stop = _time(item.get('start')), _time(item.get('end'))
        if (type(idx) is not int or idx < 1 or idx in seen or start < end or stop <= start):
            raise ValueError('切片编号或时间区间无效、重叠或未排序')
        seen.add(idx)
        end = stop
    if not clips:
        return []

    if seek:
        # 部分容器按 DTS 回寻，可能落在目标 PTS 之后。先多退一秒，仍不可靠才重开顺读。
        start = clips[0]['start']
        for target in (start, start - 1):
            if target <= 0:
                break
            result = _measure(video, clips, seams, cancel_event, target)
            if result is not None:
                return result
            _check(cancel_event)
    return _measure(video, clips, seams, cancel_event)


def _measure(video, clips, seams, cancel_event, target=None):
    pool = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix='scene-physics')
    try:
        with ExitStack() as files:
            return _decode(video, clips, seams, cancel_event, target, pool, files)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _decode(video, clips, seams, cancel_event, target, pool, files):
    out = []
    current = _Slice(clips[0], pool, cancel_event, files)
    with Path(video).open('rb') as fp, av.open(fp, options={'protocol_whitelist': 'none'}) as src:
        if not src.streams.video:
            raise ValueError('净片没有视频流')
        stream = src.streams.video[0]
        stream.codec_context.thread_count = 2
        sar = float(stream.sample_aspect_ratio or 1)
        origin = (Fraction(src.start_time, av.time_base) if src.start_time is not None
                  else (stream.start_time or 0) * stream.time_base)
        if target is not None:
            tick = math.floor((origin + Fraction(target)) / stream.time_base)
            try:
                src.seek(tick, stream=stream, backward=True, any_frame=False)
            except av.error.FFmpegError:
                return None
        previous = None
        for frame in src.decode(stream):
            _check(cancel_event)
            if frame.is_corrupt or frame.pts is None or frame.time_base is None:
                raise ValueError('视频帧损坏或缺少显示时间')
            t = float(frame.pts * frame.time_base - origin)
            if target is not None and previous is None and t > current.clip['start']:
                return None
            if previous is not None and t <= previous:
                raise ValueError('帧显示时间未严格递增')
            previous = t
            while current and t >= current.clip['end']:
                out.append(current.result())
                files.close()
                current = (_Slice(clips[len(out)], pool, cancel_event, files)
                           if len(out) < len(clips) else None)
            if not current:
                break
            if t >= current.clip['start']:
                current.add(t, frame, sar, bisect_right(seams, t))
        if previous is None:
            if target is not None:
                return None
            raise ValueError('净片没有可解码画面')
    if current:
        out.append(current.result())
        for item in clips[len(out):]:
            files.close()
            out.append(_Slice(item, pool, cancel_event, files).result())
    _check(cancel_event)
    return out