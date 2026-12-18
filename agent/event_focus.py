"""用已有的运镜测量提议连续纵深事件；不解码、不排名，也不决定剪点。"""
from bisect import bisect_right
from math import copysign, hypot, isfinite, radians, sqrt


_EPS = 1e-7
_RADIUS = 0.8  # 秒；局部一致性尺度，不是成片时长


def _ramp(value, low, high):
    return min(1.0, max(0.0, (value - low) / (high - low)))


def _pair(m):
    """返回带方向的径向证据。0 是已观测但无支持，None 是不可跨越的断点。"""
    try:
        if m.note or not all(map(isfinite, (m.t0, m.t1, m.mid, m.dt, m.vx, m.vy,
                                            m.zoom, m.rotation, m.tracks, m.inliers))):
            return None
        a, b = float(m.t0), float(m.t1)
        # preprocess 将时间戳重映射后保留原 dt；除毫秒舍入外的缩短意味着跨删段。
        if (not 0.04 <= m.dt <= 0.55 or abs(b - a - m.dt) > 0.001 + _EPS
                or abs(m.mid - (a + b) / 2) > 0.001 + _EPS
                or m.tracks < 12 or not 8 <= m.inliers <= m.tracks):
            return None
        speed, roll, zoom = hypot(m.vx, m.vy), abs(m.rotation), abs(m.zoom)
        if speed >= 16 or roll >= 22 or zoom >= 45:
            return None
        # 极低内点率难以相信仿射拟合；近乎全内点的整体缩放又缺少视差线索。
        # 这是视差的弱代理，不能从全局仿射量直接判定真实景深。
        ratio = m.inliers / m.tracks
        fit = _ramp(ratio, 0.10, 0.30) * (1 - 0.85 * _ramp(ratio, 0.86, 1.0))
        fit *= _ramp(m.inliers, 8, 18)
        # zoom 已是每秒 100 ln(scale)，平移为每秒对角线百分比，滚转为度/秒。
        # 在单对上惩罚摆动，避免左右甩镜或反复翻滚在取平均时互相抵消。
        z = min(zoom, 14.0)
        pan = _ramp(speed, 1 + 0.25 * z, 4 + 0.5 * z)
        spin = _ramp(roll, 2 + 0.2 * z, 8 + 0.5 * z)
        radial = sqrt(_ramp(zoom, 1.5, 8.5)) * (1 - _ramp(zoom, 32, 45))
        q = copysign(radial * fit * (1 - max(pan, spin)), m.zoom)
        # 在距中心约 1/3 对角线处将滚转换成同单位的切向速度，保留方向。
        return a, b, q, (float(m.vx), float(m.vy), radians(m.rotation) * 100 / 3)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _blocks(windows, samples):
    """窗口并集与有效连续采样求交；编号不参与相邻性判断。"""
    spans = []
    for w in windows:
        a, b = w["start"], w["end"]
        if spans and abs(spans[-1][1] - a) <= _EPS:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    j, block = 0, []
    for m in samples:
        pair = _pair(m)
        if pair is None:
            continue
        a, b = pair[:2]
        while j < len(spans) and a >= spans[j][1] - _EPS:
            j += 1
        if j == len(spans):
            break
        if a < spans[j][0] - _EPS or b > spans[j][1] + _EPS:
            continue  # 不借用跨越窗口缺口的帧对
        if block and abs(a - block[-1][1]) > _EPS:
            yield block
            block = []
        block.append(pair)
    if block:
        yield block


def _integral(block, value):
    """分段常值信号的时间积分；不让采样密度或切片粒度决定权重。"""
    ends, rates, area = [], [], [0.0]
    for row in block:
        a, b = row[:2]
        rate = value(row)
        ends.append(b)
        rates.append(rate)
        area.append(area[-1] + (b - a) * rate)

    def at(t):
        i = bisect_right(ends, t)
        if i == len(block):
            return area[-1]
        return area[i] + max(0.0, t - block[i][0]) * rates[i]

    return at


def _runs(block):
    """短时有符号积分查扩/缩一致性，两侧无符号背景抑制惯常弱移动。"""
    start, end = block[0][0], block[-1][1]
    signed = _integral(block, lambda r: r[2])
    energy = _integral(block, lambda r: abs(r[2]))
    axes = [_integral(block, lambda r, k=k: r[3][k]) for k in range(3)]
    power = _integral(block, lambda r: sum(v * v for v in r[3]))
    run = []
    for a, b, q, _ in block:
        if abs(q) < 0.25:
            continue
        t = (a + b) / 2
        lo, hi = max(start, t - _RADIUS), min(end, t + _RADIUS)
        local = (signed(hi) - signed(lo)) / (hi - lo)
        if q * local <= 0:
            continue
        left, right = max(start, t - 5), min(end, t + 5)
        flank = (energy(lo) - energy(left)) + (energy(right) - energy(hi))
        bg = flank / max(1.0, (lo - left) + (right - hi))
        score = (abs(local) - 0.28 * bg) / (1 - 0.24 * bg)
        # 时间加权方差区分稳定跟拍与同样速度、频繁反向的乱移。
        mean_square = (power(hi) - power(lo)) / (hi - lo)
        square_mean = sum(((axis(hi) - axis(lo)) / (hi - lo)) ** 2 for axis in axes)
        score *= 1 - _ramp(sqrt(max(0.0, mean_square - square_mean)), 2.8, 6.4)
        if score < 0.32:
            continue
        # 只桥接短暂的已观测弱纹理；反向推进另起事件。
        if run and (q * run[-1][2] < 0 or a - run[-1][1] > 0.55):
            yield run
            run = []
        run.append((a, b, copysign(score, q)))
    if run:
        yield run


def _events(block):
    if block[-1][1] - block[0][0] < 1.2 - _EPS:
        return
    for run in _runs(block):
        # 峰间长时间回到弱背景时分开；弱证据只能在局部一致性尺度内延续。
        threshold = max(0.60, 0.72 * max(abs(q) for _, _, q in run))
        cores = []
        for a, b, q in run:
            if abs(q) < threshold:
                continue
            if not cores or a - cores[-1][1] > 2 * _RADIUS + _EPS:
                cores.append([a, b, b - a])
            else:
                cores[-1][1] = b
                cores[-1][2] += b - a
        mids = [(a + b) / 2 for a, b, _ in run]
        for lo, hi, support in cores:
            if support < _RADIUS - _EPS:
                continue
            body = run[bisect_right(mids, lo - _RADIUS):bisect_right(mids, hi + _RADIUS)]
            duration = sum(b - a for a, b, _ in body)
            if duration >= 1.2 - _EPS and duration >= 0.65 * (body[-1][1] - body[0][0]):
                yield body


def focus_windows(windows, samples) -> list[dict]:
    """投影到原候选窗。focus 只关联相邻的同一事件，不是模型的保留决定。"""
    result = [{"drive": 0.0, "focus": None} for _ in windows]
    if not windows or not samples:
        return result
    pos = 0
    for block in _blocks(windows, samples):
        for event in _events(block):
            start, end = event[0][0], event[-1][1]
            peak = max(abs(q) for _, _, q in event)
            area = _integral(event, lambda r: abs(r[2]))
            first = None
            while pos < len(windows) and windows[pos]["end"] <= start:
                pos += 1
            for j in range(pos, len(windows)):
                w = windows[j]
                a, b = w["start"], w["end"]
                if a >= end:
                    break
                # 缺口落在窗内时不可用该窗把两侧连起来。只容许轨道外边界
                # 因帧对不齐留下少量尾差。长窗用局部重叠而非整窗稀释短事件。
                left_edge = j == 0 or a - windows[j - 1]["end"] > _EPS
                right_edge = j + 1 == len(windows) or windows[j + 1]["start"] - b > _EPS
                overlap = min(b, end) - max(a, start)
                if (block[0][0] - a > (0.25 if left_edge else _EPS)
                        or b - block[-1][1] > (0.25 if right_edge else _EPS)
                        or overlap < min(0.4 * (b - a), 0.6) - _EPS):
                    first = None
                    continue
                local = (area(b) - area(a)) / overlap
                drive = float(min(1.0, 0.6 * local + 0.4 * peak))
                if drive > result[j]["drive"]:
                    if first is None:
                        first = int(w["idx"])
                    result[j] = {"drive": drive, "focus": first}
                else:
                    first = None
    return result
