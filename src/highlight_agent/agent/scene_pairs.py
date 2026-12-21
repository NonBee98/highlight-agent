"""场景第三阶段的片内取证。只缓存本次任务的无损单片像素，不落盘。"""
from collections import OrderedDict
from fractions import Fraction
import io
import math
import os
import sys
import zlib


_SIZE = (672, 260)
_CACHE_BYTES = 8 * 1024 * 1024
_CACHE_PANELS = 16


def _stamp(stat):
    if sys.platform == 'win32':
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_birthtime_ns
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _samples(src, stream, origin, start, end, check_cancel):
    """六个等时窗各取中心及之后的首个新 PTS。尾窗不足时先补片内未选帧。"""
    a, b = Fraction(str(start)), Fraction(str(end))
    if a > 0:
        src.seek(math.floor((origin + a) / stream.time_base), stream=stream, backward=True)
    targets = [a + (b - a) * k / 12 for k in range(1, 12, 2)]
    picked, spare = [], []
    last = None
    for frame in src.decode(stream):
        check_cancel()
        if frame.pts is None or frame.is_corrupt:
            continue
        t = frame.pts * frame.time_base - origin
        # 目标用精确分数；边界则与预处理、审计共用同一秒值，防止 2/30 等
        # 时间转十进制字符串后把恰在 end 的画面错归给前片。
        stamp = float(t)
        if stamp < start:
            continue
        if stamp >= end:
            break
        if stamp == last:
            continue
        if last is not None and stamp < last:
            raise ValueError('净片画面时间戳逆序')
        last = stamp
        dest = picked if t >= targets[len(picked)] else spare
        dest.append((stamp, frame))
        # 始终至多保留六帧；常规片段命中全部目标时不会混入备用帧。
        if len(spare) + len(picked) > 6:
            spare.pop(0)
        if len(picked) == 6:
            break
    if not (picked or spare):
        raise ValueError('切片内没有可用的带时间戳画面')
    return sorted(picked + spare, key=lambda pair: pair[0])


def _panel(samples, check_cancel):
    from PIL import Image, ImageOps

    tiles = []
    for t, frame in samples:
        check_cancel()
        image = frame.to_image().convert('RGB')
        if frame.rotation:
            image = image.rotate(frame.rotation, expand=True)
        size = (448, 252) if image.width >= image.height else (252, 448)
        if not tiles:
            cols = 3 if size[0] >= size[1] else 6
            w, h = _SIZE[0] // cols, _SIZE[1] // (6 // cols)
        padded = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color='black')
        tile = ImageOps.contain(padded, (w - 4, h - 4), Image.Resampling.LANCZOS)
        tiles.append((t, tile))

    panel = Image.new('RGB', _SIZE, '#151515')
    pts = []
    for i in range(6):
        # 不足六帧时均匀复用实际画面；重复的 PTS 也原样进入审计。
        stamp, tile = tiles[(2 * i + 1) * len(tiles) // 12]
        pts.append(stamp)
        panel.paste(tile, ((i % cols) * w + (w - tile.width) // 2,
                           (i // cols) * h + (h - tile.height) // 2))
    return pts, zlib.compress(panel.tobytes(), level=1)


class PairPanels:
    """限制单任务片对像素的字节和条数；被淘汰的原片按相同 PTS 规则重取。"""

    def __init__(self, video, ranges, check_cancel):
        self.video = video
        self.ranges = ranges
        self.check_cancel = check_cancel
        self.stamp = _stamp(video.stat())
        self._cache = OrderedDict()
        self._used = 0

    def clear(self):
        self._cache.clear()
        self._used = 0

    def check(self):
        self.check_cancel()
        if _stamp(self.video.stat()) != self.stamp:
            raise RuntimeError('净片文件已变化，不能继续比较')

    def _decode(self, start, end):
        import av

        self.check()
        with self.video.open('rb') as fp:
            if _stamp(os.fstat(fp.fileno())) != self.stamp:
                raise RuntimeError('净片文件已变化，不能继续比较')
            with av.open(fp, options={'protocol_whitelist': 'none'}) as src:
                if not src.streams.video:
                    raise ValueError('净片缺少视频轨道')
                stream = src.streams.video[0]
                stream.codec_context.thread_count = 2
                origin = Fraction(src.start_time or 0, av.time_base)
                samples = _samples(src, stream, origin, start, end, self.check_cancel)
                return _panel(samples, self.check_cancel)

    def _get(self, idx):
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        pts, pixels = self._decode(*self.ranges[idx])
        if len(pixels) <= _CACHE_BYTES:
            while self._cache and (self._used + len(pixels) > _CACHE_BYTES or len(self._cache) >= _CACHE_PANELS):
                _, (_, old) = self._cache.popitem(last=False)
                self._used -= len(old)
            self._cache[idx] = pts, pixels
            self._used += len(pixels)
        return pts, pixels

    def render(self, ids):
        from PIL import Image

        self.check()
        pair = Image.new('RGB', (672, 544), '#969696')
        source_pts = []
        for i, idx in enumerate(ids):
            self.check_cancel()
            pts, pixels = self._get(idx)
            source_pts.append(list(pts))
            pair.paste(Image.frombytes('RGB', _SIZE, zlib.decompress(pixels)), (0, i * 284))
        buf = io.BytesIO()
        pair.save(buf, 'PNG', compress_level=2)
        self.check()
        return buf.getvalue(), source_pts
