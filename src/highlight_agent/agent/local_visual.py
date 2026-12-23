"""本地视觉粗剪：自动模式按连续事件或主体细节提问，手动模式保留双帧。"""
from bisect import bisect_left, bisect_right
from itertools import combinations, pairwise
import math

import av
import cv2
import numpy as np


MAX_PAIRS = 64
_MIN_SPREAD = .05


def windows(segments, black, *, auto=False):
    """从白名单扣除黑场。两侧均可单独参选，不把碎片合回整段。"""
    spans = []
    for row in segments:
        a, b = row['start'], row['end']
        for lo, hi in black:
            if hi <= a or lo >= b:
                continue
            if lo > a:
                spans.append((a, lo))
            a = max(a, hi)
        if a < b:
            spans.append((a, b))
    if len(spans) > MAX_PAIRS:
        # 只取完整窗口；没有抽到的中间区间同样是硬边界。
        spans = [spans[round(i * (len(spans) - 1) / (MAX_PAIRS - 1))] for i in range(MAX_PAIRS)]
    if not spans:
        raise ValueError('所选片段只剩持续黑场，不写入剪辑轨')
    if auto:
        # 分辨率而非成片目标：长镜头也要能分别否决准备和收尾。先覆盖每个有效区间，
        # 余下的采样额度按时长分配，接近每 1.5 秒一个分析窗；不跨剪点或黑场取样。
        parts = [1] * len(spans)
        for _ in range(MAX_PAIRS - len(spans)):
            widths = [(b - a) / (n + .5) for (a, b), n in zip(spans, parts)]
            if max(widths) <= 1.5:
                break
            parts[widths.index(max(widths))] += 1
        refined = []
        for (a, b), n in zip(spans, parts):
            edges = [a + (b - a) * i / n for i in range(n)] + [b]
            refined.extend(pairwise(edges))
        return refined
    return spans


def presentation_duration(video, nominal, check):
    """部分 VFR 文件的 duration 是解码时长，会截掉显示顺序最后几帧。"""
    with av.open(video, options={'protocol_whitelist': 'file'}) as src:
        stream = src.streams.video[0]
        if stream.duration and stream.average_rate == stream.guessed_rate:
            return nominal
        check()
        # 从尾部附近的关键帧解码到 EOF，只有确实拿到末帧时长才替换元数据。
        if nominal > 2:
            tick = (stream.start_time or 0) + int((nominal - 2) / stream.time_base)
            try:
                src.seek(tick, stream=stream)
            except av.FFmpegError:
                return nominal
        end = nominal
        for _, stop, _ in _frames(src, math.inf, check):
            if math.isfinite(stop):
                end = stop
            else:
                return nominal
        return end


def _frames(src, duration, check):
    """用下一张图的显示时间作右边界，不能按序号/平均帧率推算 VFR 剪点。"""
    stream = src.streams.video[0]
    origin = (src.start_time / av.time_base if src.start_time is not None
              else float((stream.start_time or 0) * stream.time_base))
    previous = None
    start = 0.0
    for frame in src.decode(video=0):
        check()
        if frame.pts is None or frame.is_corrupt:
            raise ValueError('视频帧损坏或缺少显示时间')
        t = float(frame.pts * frame.time_base) - origin
        if previous is not None:
            if t <= start:
                raise ValueError('视频帧时间没有递增')
            yield start, min(t, duration), previous
        if t >= duration:
            return
        previous, start = frame, t
    if previous is not None:
        end = start + float(previous.duration * previous.time_base) if previous.duration else duration
        yield start, min(end, duration), previous


def _view(frame, sar, edge=224, fmt='bgr24'):
    # 先恢复显示宽高比，再应用容器旋转。
    w, h = frame.width * sar, frame.height
    scale = edge / max(w, h)
    pic = frame.reformat(width=max(1, round(w * scale)), height=max(1, round(h * scale)),
                         format=fmt).to_ndarray()
    return np.rot90(pic, round(frame.rotation / 90))


class _MotionStream:
    """只消费已通过白名单检查的显示帧。按播放时钟取样，光流使用实际 PTS。"""

    def __init__(self, sar):
        from ..preprocessing import motion
        self.motion = motion
        self.cfg = motion.Settings(analysis_fps=5., long_edge=320)
        self.sar = sar
        self.samples = []
        self.end = None

    def add(self, frame, start, stop):
        if self.end != start:
            self.prev = None
            self.target = start
        self.end = stop
        if start + 1e-9 < self.target:
            return
        gray = _view(frame, self.sar, self.cfg.long_edge, 'gray')
        if self.prev is not None and self.prev.shape == gray.shape:
            self.samples.append(self.motion.measure_pair(self.prev, gray, self.pts, start, self.cfg))
        self.prev, self.pts = gray, start
        fps = self.cfg.analysis_fps
        self.target += (math.floor((start + 1e-9 - self.target) * fps) + 1) / fps


def _subjects(views):
    """寻找小范围相对变化；静止时展示纹理。局部只用于拼图，不给候选加分。"""
    gray = np.stack([cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views]).astype(np.float32)
    gray -= np.median(gray, axis=(1, 2), keepdims=True)
    spread = np.ptp(gray, axis=0)
    h, w = spread.shape
    local = np.maximum(spread - max(10., float(np.median(spread))), 0.)
    if not local.any():
        local = np.abs(cv2.Laplacian(gray.mean(axis=0), cv2.CV_32F))
    energy = cv2.blur(local, (max(1, w // 6), max(1, h // 6)))
    cx, cy = cv2.minMaxLoc(energy)[3] if energy.any() else (w // 2, h // 2)
    cw, ch = max(1, round(w * .4)), max(1, round(h * .4))
    x, y = min(w - cw, max(0, cx - cw // 2)), min(h - ch, max(0, cy - ch // 2))
    roi = (slice(y, y + ch), slice(x, x + cw))
    crops = [v[roi] for v in gray]

    def change(pair):
        i, j = pair
        return np.abs(crops[i] - crops[j]).mean(), j - i

    indices = max(combinations(range(len(views)), 2), key=change)
    pair = [views[i] for i in indices]
    return indices, pair + [v[roi] for v in pair], [x / w, y / h, cw / w, ch / h]


def _sheet(layout, panels, refs):
    """蓝框内是唯一待评内容。右侧或下方灰底小图只取实际相接的邻窗。"""
    h, w = panels[0].shape[:2]
    portrait = h > w
    extra = .7 if refs else 0.
    scale = min(432 / (w * (2 + extra * portrait)), 410 / (h * (2 + extra * (not portrait))))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    tiles = [cv2.resize(v, (width, height), interpolation=cv2.INTER_AREA) for v in panels]
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    blue = (200, 95, 5)
    image = cv2.copyMakeBorder(grid, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=blue)
    cv2.putText(image, f'AUTO {layout}', (6, 19), cv2.FONT_HERSHEY_SIMPLEX,
                min(.61, image.shape[1] / 230), (255, 255, 255), 2, cv2.LINE_AA)
    if refs:
        rw, rh = max(1, round(width * extra)), max(1, round(height * extra))
        axis = 1 if portrait else 0
        shape = list(image.shape)
        shape[axis] = (rw if portrait else rh) + 6
        strip = np.full(shape, 90, np.uint8)
        for k, ref in enumerate(refs):
            x = 3 if portrait else (shape[1] - len(refs) * rw) // 2 + k * rw
            y = (shape[0] - len(refs) * rh) // 2 + k * rh if portrait else 3
            strip[y:y + rh, x:x + rw] = cv2.resize(ref, (rw, rh), interpolation=cv2.INTER_AREA)
        image = np.concatenate([image, strip], axis=axis)
    return image


def _proposals(windows):
    # 相接的同一事件只投一票；其余窗逐一评细节，即使也用作相邻候选的对照。
    lo = 0
    while lo < len(windows):
        hi = lo + 1
        while hi < len(windows) and windows[hi - 1]['end'] == windows[hi]['start']:
            hi += 1
        i = lo
        while i < hi:
            j = i + 1
            focus = windows[i]['focus']
            if focus is not None:
                while j < hi and windows[j]['focus'] == focus:
                    j += 1
            refs = [k for k in (i - 1, j) if lo <= k < hi]
            yield i, j, refs
            i = j
        lo = hi


def _auto_sheets(windows, views, samples, check, audit):
    from ..advanced.event_focus import focus_windows

    check()
    signals = focus_windows(windows, samples)
    for w, signal in zip(windows, signals, strict=True):
        w.update(focus=signal['focus'], drive=signal['drive'], candidate=None)
    rows, sheets, thumbs = [], [], []
    for i, j, refs in _proposals(windows):
        check()
        members = windows[i:j]
        first, last = members[0], members[-1]
        for w in members:
            w['candidate'] = len(rows)
        row = dict(idx=len(rows), start=first['start'], end=last['end'], focus=first['focus'],
                   members=[w['idx'] for w in members], drive=max(w['drive'] for w in members),
                   window=[first['window'][0], last['window'][1]],
                   cuts=[t for w in members for t in w['cuts'][:-1]] + [last['end']],
                   context_pts=[windows[k]['pts'][len(views[k]) // 2] for k in refs])
        if first['focus'] is not None:
            # 先按真实连续性合段，再在整个事件上取序列；只有一次模型判断。
            frames = [(t, v) for w in members for t, v in zip(w['pts'], views[w['idx']])]
            times = np.linspace(frames[0][0], frames[-1][0], 4)
            seq = [min(frames, key=lambda f: abs(f[0] - t)) for t in times]
            # 均匀取图可能恰好跳过最强推进。保留始末，只把邻近的内部图移到峰窗。
            peak = max(members, key=lambda w: w['drive'])
            if not any(peak['start'] <= t < peak['end'] for t, _ in seq):
                t = (peak['start'] + peak['end']) / 2
                k = min((1, 2), key=lambda p: abs(seq[p][0] - t))
                times[k] = t
                seq[k] = min(zip(peak['pts'], views[peak['idx']]), key=lambda f: abs(f[0] - t))
            panels = [v for _, v in seq]
            row.update(layout='EVENT', pts=[t for t, _ in seq], targets=times.tolist())
        else:
            indices, panels, roi = _subjects(views[i])
            row.update(layout='DETAIL', pts=[first['pts'][p] for p in indices], roi=roi,
                       targets=[first['targets'][p] for p in indices])
        sheets.append(_sheet(row['layout'], panels, [views[k][len(views[k]) // 2] for k in refs]))
        metrics, thumb = _visual(*panels[:2])
        _, detail = _visual(*panels[2:])
        thumbs.append(np.concatenate([thumb, detail], axis=1))
        rows.append({**row, **metrics})
    if audit is not None:
        audit.extend({k: v for k, v in w.items() if k != 'cuts'} for w in windows)
    return rows, _encode_pairs(sheets, check, False), np.stack(thumbs)


def _encode_pairs(pairs, check, auto):
    # 同一条片的参照完全相同，只取白名单内已有的帧；不缩小待评双帧，不增加请求。
    overview = None
    if auto and len(pairs) >= 6 and all(p.shape == pairs[0].shape for p in pairs):
        h, w = pairs[0].shape[:2]
        refs = [pairs[len(pairs) * (2 * k + 1) // 12] for k in range(6)]
        strip = cv2.resize(np.hstack([p[:, :w // 2] for p in refs]), (w, max(1, h // 3)),
                           interpolation=cv2.INTER_AREA)
        overview = np.vstack([np.full((4, w, 3), 96, np.uint8), strip])
    images = []
    for pair in pairs:
        check()
        if overview is not None:
            pair = np.vstack([pair, overview])
        ok, data = cv2.imencode('.png', pair)
        if not ok:
            raise RuntimeError('双帧拼图编码失败')
        images.append(data.tobytes())
    return images


def extract(video, spans, duration, check, *, auto=False, audit=None):
    """顺序解码一遍。保留有限的缩略图、剪点和运动测量，不落盘图片。"""
    rows, pairs, thumbs = [], [], []
    fractions = (.1, .3, .5, .7, .9) if auto else (.25, .75)
    with av.open(video, options={'protocol_whitelist': 'file'}) as src:
        sar = float(src.streams.video[0].sample_aspect_ratio or 1)
        if auto:
            stream = _MotionStream(sar)
        frames = _frames(src, duration, check)
        cur = next(frames, None)
        for i, (a, b) in enumerate(spans):
            check()
            # 连续候选内部允许切点挪到下一帧；真实空隙前的尾帧不能越界。
            limit = b
            for lo, hi in spans[i + 1:]:
                if lo != limit:
                    break
                limit = hi
            times, views = [], [None] * len(fractions)
            targets = [a + (b - a) * f for f in fractions]
            while cur and cur[0] < b:
                start, end, frame = cur
                if start >= a and end <= limit + 1e-9 and end > start:
                    times.append(start)
                    stop = min(end, limit)
                    if auto:
                        stream.add(frame, start, stop)
                    for k, target in enumerate(targets):
                        if views[k] is None or start <= target:
                            views[k] = (start, frame)
                cur = next(frames, None)
            if not times:
                continue
            times.append(stop)
            pics = [_view(f, sar, 320 if auto else 224) for _, f in views]
            if any(v.shape != pics[0].shape for v in pics):
                raise ValueError('同一片段的画面尺寸发生变化')
            row = dict(idx=len(rows), start=times[0], end=stop, cuts=times,
                       window=[a, b], targets=targets, pts=[p for p, _ in views])
            if auto:
                pairs.append(pics)
            else:
                pairs.append(np.hstack(pics))
                metrics, thumb = _visual(*pics)
                row.update(metrics)
                thumbs.append(thumb)
            rows.append(row)
    if not rows:
        raise ValueError('白名单内没有可用的完整视频帧')
    if auto:
        return _auto_sheets(rows, pairs, stream.samples, check, audit)
    return rows, _encode_pairs(pairs, check, False), np.stack(thumbs)


def _ramp(x, low, high):
    return min(1., max(0., (float(x) - low) / (high - low)))


def _visual(left, right):
    # 亮度熵 + 边缘强度；纯色和几乎全黑的画面不因模型高分而获得额外优势。
    gray = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (left, right)]
    detail = clarity = flat = 0.
    for y in gray:
        hist = np.bincount((y >> 3).ravel()) / y.size
        p = hist[hist > 0]
        detail += .5 * _ramp(-np.sum(p * np.log2(p)), .8, 4.6) * _ramp(y.std(), 4, 32)
        edges = float(np.abs(cv2.Laplacian(cv2.GaussianBlur(y, (3, 3), .7), cv2.CV_32F)).mean())
        clarity += .5 * edges / (edges + 5.)
        flat += .5 * max(_ramp(hist.max(), .58, .95), _ramp((y < 20).mean(), .65, .98))
    # 去掉整体曝光变化；大面积剧变更可能是跳切，不能直接把帧差当成动作分。
    diff = gray[1].astype(np.float32) - gray[0]
    residual = np.abs(diff - np.median(diff))
    area = float((residual > 12).mean())
    jump = max(_ramp(area, .48, .90), _ramp(np.abs(diff).mean(), 36, 92))
    activity = _ramp(area, .003, .13) * (1. - jump)
    quality = .3 * detail + .3 * clarity + .4 * activity
    vision = .5 * quality - .32 * flat - .09 * (1 - _ramp(area, 0, .04)) - .06 * jump
    thumbs = np.stack([cv2.resize(v, (24, 16), interpolation=cv2.INTER_AREA) for v in (left, right)])
    return dict(quality=quality, activity=activity, vision=vision), thumbs.astype(np.float32) / 255.


def _centers(values):
    """有序对数优势的两组自然中心。"""
    if values[0] == values[-1]:
        return values[0], values[0]
    # 最大化组间方差，不固定分位数。直接用对数优势，避免 A 偏置时概率饱和到 1。
    splits = []
    for k, (lo, hi) in enumerate(pairwise(values), 1):
        if lo == hi:
            continue
        low = math.fsum(values[:k]) / k
        high = math.fsum(values[k:]) / (len(values) - k)
        splits.append((math.sqrt(k * (len(values) - k)) * (high - low), low, high))
    return max(splits)[1:]


def _confidence_bands(scores):
    # B 按原始符号硬否决。限制其对分层的影响，避免一个极负值抬高所有弱 A。
    weakest = min((s for s in scores if s > 0), default=0.)
    floor = max(0., weakest - math.log(10.))
    values = sorted(max(floor, s) for s in scores)
    low, high = _centers(values)
    split = low + .5 * (high - low)
    if min(scores) <= 0:
        return split, low + .25 * (high - low)

    # 全 A 时第一次分界可能只排掉少量低分离群点。再在强组内分层，
    # 只有达到最高层中心的窗口能独立成片；低一层只能给峰值提供连续画面。
    strong = [v for v in values if v >= split]
    if strong[-1] - strong[0] < _MIN_SPREAD:
        return strong[0], strong[0]
    shoulder, peak = _centers(strong)
    return peak, shoulder


def _supported(rows, scores):
    """从峰值双向扩展。弱票消耗置信余量，强票可持续支持，不能靠长串弱票过桥。"""
    keep = set()
    # 以两层中心的中点为持续支持线；每个峰的余量最多等于它到中点的距离。
    for order in (range(len(rows)), reversed(range(len(rows)))):
        credit = group = None
        for i in order:
            raw = scores[i]
            peak, support = rows[i]['peak'], rows[i]['support']
            margin = (peak - support) / 2
            if rows[i]['group'] != group:
                credit = None
            group = rows[i]['group']
            if raw <= 0 or raw < support or rows[i]['flat_scores']:
                credit = None
                continue
            if raw >= peak:
                credit = margin
            elif credit is not None:
                credit = min(margin, credit + (raw - support) - margin)
                if credit < -1e-9:
                    credit = None
            if credit is not None:
                keep.add(i)
    return keep


def _event_range(rows, run, available):
    """只在本事件真实帧界上裁一个连续窗口，不能靠平均帧率猜测 VFR 剪点。"""
    a, b = rows[run[0]]['start'], rows[run[-1]]['end']
    if available is None or b - a <= available + 1e-9:
        return a, b
    if available <= 0:
        return None
    peaks = [rows[i] for i in run if rows[i]['selection'] == 'peak']
    peak = max(peaks, key=lambda r: (r['raw'], -abs(r['start'] + r['end'] - a - b)))
    center = (peak['start'] + peak['end']) / 2
    cuts = [t for i in run for t in rows[i]['cuts'][:-1]] + [b]
    crop = _crop(cuts, center, available)
    if crop:
        return cuts[crop[0]], cuts[crop[1]]
    return None


def _grade_event_candidates(rows, scores):
    n = len(rows)
    yes = sum(s > 0 for s in scores)
    # 时间序列与局部放大是两种问题，不拿放大图的 A 偏置给完整动作定门槛。
    layouts = [r.get('layout', 'DETAIL') for r in rows]
    bands = {}
    for name in dict.fromkeys(layouts):
        values = [s for layout, s in zip(layouts, scores, strict=True) if layout == name]
        peak, support = _confidence_bands(values)
        flat = min(values) > 0 and len(values) > 1 and max(values) - min(values) < _MIN_SPREAD
        bands[name] = dict(peak=peak, support=support, flat_scores=flat)
    info = dict(a=yes, b=sum(s < 0 for s in scores), ties=scores.count(0),
                all_a=yes == n, bands=bands, duplicate_events=0)
    if len(bands) == 1:
        info.update(bands[layouts[0]])
    # 所有正票都几乎相同时，量化噪声不是峰值，不能偷换成纯运动/清晰度排序。
    if not yes:
        info['error'] = '没有候选获得模型的保留票（A），不恢复被否决的画面'
    elif yes == n and n > 1 and max(scores) - min(scores) < _MIN_SPREAD:
        info['error'] = '模型全部选择 A 且分数相同或过于接近，无法可靠区分高光'
    elif not any(s > 0 and not bands[layout]['flat_scores'] for s, layout in zip(scores, layouts)):
        info['error'] = '获得保留票的同类候选分数过于接近，无法可靠区分高光'

    group = -1
    for i, (row, raw) in enumerate(zip(rows, scores, strict=True)):
        if not i or rows[i - 1]['end'] != row['start'] or layouts[i - 1] != layouts[i]:
            group += 1
        band = bands[layouts[i]]
        vote = 'A' if raw > 0 else 'B' if raw < 0 else 'tie'
        row.update(group=group, raw=raw, vote=vote, confidence=.5 + .5 * math.tanh(abs(raw) / 2),
                   rank=(sum(s < raw for s in scores) + .5 * scores.count(raw)) / n,
                   combined=raw - band['peak'], selection='rejected' if raw <= 0 else 'weak', **band)
    return layouts, info


def _rank_distinct_events(rows, scores, layouts, thumbs, info):
    runs = []
    for i in sorted(_supported(rows, scores)):
        if not runs or rows[runs[-1][-1]]['end'] != rows[i]['start']:
            runs.append([])
        runs[-1].append(i)

    def strength(run):
        # 模型优先；仅在模型峰值、平均优势都打平时才以画质打破平局。
        return (max(scores[i] for i in run), math.fsum(scores[i] for i in run) / len(run),
                max(rows[i]['quality'] for i in run))

    def repeated(i, j):
        # 同一构图允许轻微色差，但局部主体的动作不同不能被大面积相同背景淹没。
        if layouts[i] != layouts[j]:
            return False
        delta = thumbs[i] - thumbs[j]
        return (np.square(delta).mean(axis=(1, 2, 3)).max() < .065 ** 2
                and np.square(delta[1] - delta[0]).mean() < .04 ** 2)

    # 近乎静止的边缘需有更强同画面；同票只消除完全相同的静帧副本。
    # 不给首尾位置本身扣分，也不从动作内部挖洞。
    for run in runs:
        for edge in (0, -1):
            while len(run) > 1:
                i = run[edge]
                if np.square(thumbs[i, 0] - thumbs[i, 1]).mean() > .04 ** 2:
                    break
                stronger = any(scores[j] > scores[i] and repeated(i, j) for j in run)
                identical = (layouts[i] == 'DETAIL' and np.array_equal(thumbs[i, 0], thumbs[i, 1])
                             and any(j != i and scores[j] == scores[i] and np.array_equal(thumbs[j], thumbs[i])
                                     for j in run))
                if not (stronger or identical):
                    break
                rows[run.pop(edge)]['selection'] = 'duplicate'

    kept = []
    for run in sorted(runs, key=strength, reverse=True):
        peaks = [i for i in run if scores[i] >= rows[i]['peak']]
        if not peaks:
            continue
        # 以事件为单位去重。较弱事件的每个高分镜头都已出现时才整段舍弃。
        if all(any(repeated(i, j) for event in kept for j in event) for i in peaks):
            info['duplicate_events'] += 1
            for i in run:
                rows[i]['selection'] = 'duplicate'
            continue
        kept.append(run)
        for i in run:
            rows[i].update(selection='peak' if i in peaks else 'support', order=len(kept))
    return kept


def auto_edit(rows, thumbs, scores, *, count=None, budget=None):
    """只合并有模型支持的真实相接区间。没有可辨别证据时返回空方案供上层明示失败。"""
    layouts, info = _grade_event_candidates(rows, scores)
    if 'error' in info:
        return [], info
    kept = _rank_distinct_events(rows, scores, layouts, thumbs, info)
    # kept 已按模型证据从强到弱排序。在去重之后才限量，不扩展到未入选的邻窗。
    edl = []
    for run in kept:
        span = None
        if count is None or len(edl) < count:
            available = None if budget is None else budget - math.fsum(c['end'] - c['start'] for c in edl)
            span = _event_range(rows, run, available)
        ids = []
        for i in run:
            if span and rows[i]['start'] < span[1] and rows[i]['end'] > span[0]:
                ids.append(rows[i]['idx'])
            else:
                rows[i]['selection'] = 'limited'
        if span:
            edl.append(dict(start=span[0], end=span[1], seg_ids=ids, source='ai', title='', description='',
                            reason='', tags={}, scores={}, score=None))
    if not edl:
        info['error'] = '目标时长不足以保留入选事件的一帧'
    return sorted(edl, key=lambda c: c['start']), info


def _rank(rows, thumbs, scores, count, budget):
    """中秩消除模型量纲差异；按已选画面动态扣重，只给真实相接的画面连续性分。"""
    n = len(rows)
    duplicate = np.zeros((n, n))
    link = np.zeros((n, n))
    groups = []
    for i, row in enumerate(rows):
        if not i or rows[i - 1]['end'] != row['start']:
            groups.append([])
        groups[-1].append(i)
        for j in range(i):
            distance = np.abs(thumbs[i] - thumbs[j]).mean(axis=(1, 2, 3)).max()
            duplicate[i, j] = duplicate[j, i] = 1 - _ramp(distance, .006, .06)
        if len(groups[-1]) > 1:
            gap = np.abs(thumbs[i, 0] - thumbs[i - 1, 1]).mean()
            motion = math.sqrt(row['activity'] * rows[i - 1]['activity'])
            link[i, i - 1] = link[i - 1, i] = (1 - _ramp(gap, .035, .21)) * motion * (1 - duplicate[i, i - 1])
        row['group'] = len(groups) - 1

    # 相似度矩阵必须先完整计算，首个重复片段也要计入惩罚。
    for i, row in enumerate(rows):
        raw = scores[i]
        rank = (sum(x < raw for x in scores) + .5 * scores.count(raw)) / n
        base = row['vision'] + .5 * (rank - .5) - .05 * float(duplicate[i].max())
        row.update(raw=raw, rank=rank, combined=base)

    # 一条连续区域内可以向相邻候选扩展，但不能越过白名单空档。优先保留尚能
    # 达到时长目标的组合，避免全部名额被孤立的极短片段占满。
    lengths = [rows[g[-1]]['end'] - rows[g[0]]['start'] for g in groups]
    shortest = [min(b - a for a, b in pairwise(r['cuts'])) for r in rows]
    chosen, covered = [], set()
    reserved = 0.
    count = min(n, count)
    for slot in range(count):
        options = {}
        for i, r in enumerate(rows):
            if i in chosen or reserved + shortest[i] > budget + 1e-9:
                continue
            active = covered | {r['group']}
            spare = sorted((d for g, d in enumerate(lengths) if g not in active), reverse=True)
            capacity = sum(lengths[g] for g in active) + sum(spare[:count - slot - 1])
            loss = .18 * max((float(duplicate[i, j]) for j in chosen), default=0.)
            gain = .06 * max((float(link[i, j]) for j in chosen), default=0.)
            # 完全同分时按时间分散，避免机械地取最前 K 段。
            center = (r['start'] + r['end']) / 2
            spread = min((abs(center - (rows[j]['start'] + rows[j]['end']) / 2) for j in chosen),
                         default=-abs(center - (rows[0]['start'] + rows[-1]['end']) / 2))
            value = r['combined'] - loss + gain
            options[i] = (round(min(budget, capacity), 8), value, spread, loss, gain)
        if not options:
            break
        best = max(options, key=options.get)
        _, value, _, loss, gain = options[best]
        rows[best].update(order=slot + 1, marginal=value, duplicate_loss=loss, continuation=gain)
        covered.add(rows[best]['group'])
        chosen.append(best)
        reserved += shortest[best]
    if not chosen:
        raise ValueError('目标时长不足一帧')
    return groups, sorted(chosen)


def _zones(rows, groups, chosen):
    """相接的入选段先作为整体裁边，避免中间挖洞。其余候选按距离分给相邻组。"""
    for group in groups:
        hits = [i for i in group if i in chosen]
        if not hits:
            continue
        runs = [[hits[0]]]
        for i in hits[1:]:
            if i != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(i)
        left = group[0]
        for j, run in enumerate(runs):
            right = (run[-1] + runs[j + 1][0]) // 2 if j + 1 < len(runs) else group[-1]
            cuts = [t for r in rows[left:right + 1] for t in r['cuts'][:-1]] + [rows[right]['end']]
            center = (rows[run[0]]['start'] + rows[run[-1]]['end']) / 2
            yield cuts, center, len(run)
            left = right + 1


def _crop(cuts, center, allowance):
    """在真实帧界内靠近峰值区裁剪。VFR 附近没有足够短的帧时，找最近能容纳的窗口。"""
    start = max(cuts[0], min(center - allowance / 2, cuts[-1] - allowance))
    pivot = bisect_left(cuts, start)
    for d in range(len(cuts)):
        candidates = []
        for i in (pivot - d - 1, pivot + d):
            if 0 <= i < len(cuts) - 1:
                j = bisect_right(cuts, cuts[i] + allowance + 1e-9) - 1
                if j > i:
                    candidates.append((cuts[j] - cuts[i], -abs(cuts[i] - start), i, j))
        if candidates:
            _, _, i, j = max(candidates)
            return i, j
    return None


def edit(rows, thumbs, scores, count, budget):
    groups, chosen = _rank(rows, thumbs, scores, count, budget)
    zones = sorted(_zones(rows, groups, chosen), key=lambda z: (z[0][-1] - z[0][0]) / z[2])
    slots = len(chosen)
    edl = []
    for cuts, center, size in zones:
        # 短组用不完的时间分摊给长组；相接段在整段裁切之后按真实帧界分开。
        available = budget - math.fsum(c['end'] - c['start'] for c in edl)
        crop = _crop(cuts, center, available * size / slots)
        slots -= size
        if not crop:
            continue
        first, last = crop
        size = min(size, last - first)
        indices = [first]
        for k in range(1, size):
            t = cuts[first] + (cuts[last] - cuts[first]) * k / size
            indices.append(max(indices[-1] + 1, min(last - size + k, bisect_left(cuts, t))))
        for i, j in pairwise(indices + [last]):
            a, b = cuts[i], cuts[j]
            ids = [r['idx'] for r in rows if r['end'] > a and r['start'] < b]
            edl.append(dict(start=a, end=b, seg_ids=ids, source='ai', title='', description='',
                            reason='', tags={}, scores={}, score=None))
    if not edl:
        raise ValueError('目标时长不足一帧')
    edl.sort(key=lambda c: c['start'])
    # 浮点相减累积偶尔多出几个 ulp。只收紧末尾，不移动片间连续切点。
    total = sum(c['end'] - c['start'] for c in edl)
    if total > budget:
        edl[-1]['end'] = math.nextafter(edl[-1]['end'] - (total - budget), -math.inf)
    return edl
