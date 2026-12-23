"""人工剪点的 CPU 物理标签。后台和高级处理共同使用进程内的逐片缓存。"""
import os
import threading
from bisect import bisect_right
from collections import OrderedDict

from .advanced import scene_ui
from .advanced import scene_physics


_CACHE_LIMIT = 1024
_MAX_DECODERS = 2
_CACHE = OrderedDict()
_ACTIVE = set()
_READY = threading.Condition()


def _snapshot(clips, seams, *, edited=False):
    if not isinstance(clips, list) or not clips:
        raise ValueError('缺少人工切片')
    if not isinstance(seams, (tuple, list)):
        raise ValueError('接缝无效')
    seams = tuple(scene_physics._time(t) for t in seams)
    if any(a >= b for a, b in zip(seams, seams[1:])):
        raise ValueError('接缝未严格递增')
    pieces = []
    last = 0
    for idx, clip in enumerate(clips, 1):
        if (not isinstance(clip, dict) or type(clip.get('idx')) is not int
                or clip['idx'] != idx or 'start' not in clip or 'end' not in clip):
            raise ValueError('人工切片必须从 1 连续编号并提供起止时间')
        start, end = scene_ui._bounds(clip)
        if start < last:
            raise ValueError('人工切片重叠或未排序')
        i = bisect_right(seams, start)
        if not edited and i < len(seams) and seams[i] < end:
            raise ValueError('人工切片不能跨越剔除接缝')
        pieces.append(dict(idx=idx, start=start, end=end))
        last = end
    return pieces, seams


def _verify(video, stamp):
    if scene_ui._stamp(video) != stamp:
        raise ValueError('视频文件已变化，请重新加载')


def _labels(rows, clip):
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError('人工切片测量结果不完整')
    row = rows[0]
    if (type(row.get('idx')) is not int or row['idx'] != clip['idx']
            or scene_ui._bounds(row) != (clip['start'], clip['end'])):
        raise ValueError('测量结果与人工剪点不符')
    audit = row.get('measurements')
    if (not isinstance(audit, dict) or type(audit.get('frames')) is not int
            or audit['frames'] <= 0):
        raise ValueError(f"人工切片 {clip['idx']} 内没有可用画面")
    return scene_ui._check_physical(row.get('physical'))


def _one(path, stamp, seams, clip, cancel_event):
    # 编号可能因删除邻片而变。只缓存物理值，不缓存编号、用户描述或可变的轨道对象。
    key = path, stamp, seams, clip['start'], clip['end']
    with _READY:
        while True:
            scene_physics._check(cancel_event)
            if key in _CACHE:
                _CACHE.move_to_end(key)
                return _CACHE[key].copy()
            if key not in _ACTIVE and len(_ACTIVE) < _MAX_DECODERS:
                _ACTIVE.add(key)
                break
            _READY.wait(timeout=0.05)
    try:
        # 等待槽位期间也可能换源。解码和文件 I/O 均不持有缓存锁。
        _verify(path, stamp)
        rows = scene_physics.measure(path, [clip.copy()], seams=seams,
                                     cancel_event=cancel_event, seek=True)
        labels = _labels(rows, clip)
        _verify(path, stamp)
        scene_physics._check(cancel_event)
        with _READY:
            _CACHE[key] = labels.copy()
            if len(_CACHE) > _CACHE_LIMIT:
                _CACHE.popitem(last=False)
        return labels
    finally:
        with _READY:
            _ACTIVE.remove(key)
            _READY.notify_all()


def measure_cached(video, stamp, clips, seams=(), cancel_event=None, *, edited=False):
    """测量服务端视频上的人工切片；任一片失败、取消或换源均不返回部分轨道。"""
    scene_physics._check(cancel_event)
    if (not isinstance(stamp, tuple) or len(stamp) != 4
            or any(type(x) is not int for x in stamp)):
        raise ValueError('视频文件戳无效')
    # 用户明确合并后的片段可能跨净片接缝，仍须在接缝处重置光流跟踪。
    pieces, seams = _snapshot(clips, seams, edited=edited)
    path = os.path.realpath(video, strict=True)
    _verify(video, stamp)
    for clip in pieces:
        clip['physical'] = _one(path, stamp, seams, clip, cancel_event)
    _verify(video, stamp)
    scene_physics._check(cancel_event)
    return pieces
