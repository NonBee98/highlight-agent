"""Frame-accurate navigation and interval replacement on the original presentation clock."""
import bisect
import math
import os
from array import array
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def _index(path, stamp):
    import av
    # Keep the presentation order, not packet / decoding order. Missing packet PTS
    # and containers without a one-packet-per-frame convention need actual frames.
    def collect(decode):
        with Path(path).open('rb') as fp, av.open(fp, options={'protocol_whitelist': 'none'}) as src:
            st = src.streams.video[0]
            origin = (Fraction(src.start_time, av.time_base) if src.start_time is not None
                      else (st.start_time or 0) * st.time_base)
            ticks = array('q')
            for item in (src.decode(st) if decode else src.demux(st)):
                if not decode and not item.size:
                    continue
                if item.pts is None or item.time_base != st.time_base:
                    if decode:
                        raise ValueError('缺少帧时间戳')
                    return None
                if len(ticks) >= 3000000:
                    raise ValueError('帧索引过长')
                ticks.append(item.pts)
            if not decode and ((st.frames and st.frames != len(ticks)) or
                               st.codec_context.name not in ('h264', 'hevc', 'mpeg4', 'mjpeg', 'prores')):
                return None
            ordered = sorted(ticks)
            if not ordered or any(a >= b for a, b in zip(ordered, iter(ordered[1:]))):
                if not decode:
                    return None
                raise ValueError('帧时间戳异常')
            # Preserve the exact rational boundary in the EDL, not rounded display fps.
            unit = st.time_base
            num, den = unit.numerator, unit.denominator
            scale = den * origin.denominator
            bias = origin.numerator * den
            step = num * origin.denominator
            return array('d', ((tick * step - bias) / scale for tick in ordered if tick * step >= bias))

    times = collect(False) or collect(True)
    if not times or _stamp(path) != stamp:
        raise ValueError('视频帧已变化')
    return times


def _stamp(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _times(task):
    path = os.path.realpath(task['video_path'], strict=True)
    return _index(path, _stamp(path))


def clip_bounds(task, clips):
    """First/last presentation times in each [start, end), or None for an empty clip.

    A missing index returns None for the entire batch, not a list of empty clips.
    """
    if not clips:
        return []
    if not task or not task.get('video_path'):
        return None
    try:
        times = _times(task)
    except Exception:
        # Optional preview metadata: unreadable media must not prevent editing.
        return None
    if not times:
        return None
    result = []
    for clip in clips:
        # Unlike locate(), these are EDL cuts, not truncated browser seek times.
        # Use the very same insertion point on both sides of a shared cut.
        first = bisect.bisect_left(times, clip['start'])
        stop = bisect.bisect_left(times, clip['end'])
        result.append((times[first], times[stop - 1]) if first < stop else None)
    return result


def locate(task, t, offset=0):
    duration = task['duration']
    if (type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= duration + .01
            or type(offset) is not int or abs(offset) > 4096):
        raise ValueError('时间无效')
    times = _times(task)
    # HTMLMediaElement may truncate currentTime to a microsecond at a frame boundary.
    stop = bisect.bisect_left(times, duration)
    if not stop:
        raise ValueError('没有可用帧')
    i = max(0, min(stop - 1, bisect.bisect_right(times, t + .000001, hi=stop) - 1))
    return times[max(0, min(stop - 1, i + offset))]


def cut(task, track, pair, make_clip):
    if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
            or any(t not in track.get('frame_pins', []) or locate(task, t) != t for t in pair)):
        raise ValueError('请选择两个不同的有效图钉')
    a, b = sorted(pair)
    left, right = [], []
    for c in track['clips']:
        lo, hi = c['start'], c['end']
        if hi <= a:
            left.append(c)
        elif lo >= b:
            right.append(c)
        else:
            # Only overwrite the interval selected by the user. Neither outside
            # fragment may inherit measurements based on the untrimmed clip.
            if lo < a:
                left.append(make_clip(lo, a, c))
            if hi > b:
                right.append(make_clip(b, hi, c))
    clips = left + [make_clip(a, b, None)] + right
    if len(clips) > max(500, len(track['clips'])):
        raise ValueError('切片数量已达上限')
    return clips, len(left)


def buttons():
    paths = [('prev', '上一秒', 'M12 5 4 12l8 7z M21 5l-8 7 8 7z'),
             ('prev-frame', '上一帧', 'M5 4v16 M19 5 8 12l11 7z'),
             ('pin', '添加图钉', 'M7 3h10l-2 3v6l4 4H5l4-4V6z M12 16v6'),
             ('next-frame', '下一帧', 'M19 4v16 M5 5l11 7-11 7z'),
             ('next', '下一秒', 'M3 5l8 7-8 7z M12 5l8 7-8 7z')]
    return ''.join(f"<button class='tl-btn tl-step' type='button' data-act='{key}' title='{label}' "
                   f"aria-label='{label}'><svg viewBox='0 0 24 24' stroke='currentColor' fill='none' "
                   f"stroke-linejoin='round' stroke-linecap='round' aria-hidden='true'><path d='{path}'/>"
                   "</svg></button>" for key, label, path in paths)


def markers(points, duration):
    html = []
    for i, t in enumerate(points):
        # Reserve the green band for selection. Both ends share one original colour.
        hue = (201 + i * 137.508) % 265
        if hue >= 75:
            hue += 95
        for edge in ('top', 'bottom'):
            html.append(f"<button type='button' class='tl-pin tl-pin-{edge}' data-at='{float(t)}' "
                        f"title='图钉 · {t:.6f} 秒' aria-label='选择图钉 {i+1}' aria-pressed='false' "
                        f"style='left:{t/duration*100:.10f}%;--pin:hsl({hue:.3f} 90% 67%)'></button>")
    return ''.join(html)