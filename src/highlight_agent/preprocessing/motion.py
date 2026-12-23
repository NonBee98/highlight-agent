"""运镜量化分析（本地 CV，无 LLM、无 GPU 依赖）。

改编自《运动曲线检测与窗口选取_V0.2.py》的核心算法（网格角点 +
双向 LK 光流 + RANSAC 部分仿射拟合），剥掉 Tk/matplotlib/人工标注，
只保留库形态，供两处复用：

1. 预处理「运动分析切」：运镜状态（S0 锁定 / S1 稳定 / M0 稳定移动 /
   M1 乱移 / NA 不可测）连贯区间作为预切段，运动采样同时落盘。
2. 高级处理「运动增强 Agent」：每个分段的客观运动摘要（平均速度/
   变焦/旋转、运动峰值时刻、乱移占比）作为文本证据注入叙事与精评。

阈值是通用的初始标定（速度单位 %对角线/s、旋转 deg/s、
变焦 100·ln(scale)/s），不按视频类型/文件名特调。
"""
import json
import math
import os
import time
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

STATE_LABELS = {"S0": "锁定", "S1": "稳定", "M0": "稳定移动",
                "M1": "乱移", "NA": "不可测"}


_UI_THREADS_CONFIGURED = False


def configure_ui_threads():
    """仅由预热版 UI 在启动工作线程前调用；独立 CLI 仍自行配置。"""
    global _UI_THREADS_CONFIGURED
    if not _UI_THREADS_CONFIGURED:
        import cv2
        cv2.setNumThreads(1)
        _UI_THREADS_CONFIGURED = True


@dataclass
class Settings:
    analysis_fps: float = 5.0     # 运动采样频率（非原帧率）
    long_edge: int = 320          # 灰度分析图长边
    max_points: int = 200         # 网格特征点上限


@dataclass
class Motion:
    t0: float
    t1: float
    mid: float
    dt: float
    vx: float = math.nan
    vy: float = math.nan
    zoom: float = math.nan
    rotation: float = math.nan
    tracks: int = 0
    inliers: int = 0
    note: str = ""

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("t0", "t1", "mid", "dt", "vx", "vy", "zoom",
                 "rotation", "tracks", "inliers", "note")}


def _gray_frame(frame, long_edge, rotation=0):
    scale = min(1.0, long_edge / max(frame.width, frame.height))
    w = max(2, round(frame.width * scale))
    h = max(2, round(frame.height * scale))
    small = frame.reformat(width=w, height=h, format="gray").to_ndarray()
    k = int(round(float(rotation or 0) / 90.0)) % 4
    return np.ascontiguousarray(np.rot90(small, k)) if k else small


def _grid_corners(gray, count):
    """网格配额特征点：防止一小块高纹理前景吃掉所有特征。"""
    import cv2
    from collections import Counter
    raw = cv2.goodFeaturesToTrack(gray, maxCorners=count * 3,
                                  qualityLevel=0.01, minDistance=5,
                                  blockSize=7)
    if raw is None:
        return None
    h, w = gray.shape
    cells, chosen = Counter(), []
    quota = max(2, math.ceil(count / 20))
    for p in raw.reshape(-1, 2):
        cell = (min(4, int(p[0] * 5 / w)), min(3, int(p[1] * 4 / h)))
        if cells[cell] < quota:
            chosen.append(p)
            cells[cell] += 1
        if len(chosen) >= count:
            break
    return np.asarray(chosen, dtype=np.float32).reshape(-1, 1, 2)


def measure_pair(prev, current, t0, t1, cfg, *, _repeat=None):
    """相邻采样帧的全局运镜测量（算法与原版一致）。"""
    import cv2
    m = Motion(t0, t1, (t0 + t1) / 2, max(t1 - t0, 1e-6))
    if prev.shape != current.shape:
        m.note = "画幅发生变化"
        return m
    p0 = _grid_corners(prev, cfg.max_points)
    if p0 is None or len(p0) < 12:
        m.note = "可跟踪角点不足"
        return m
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        30, 0.01))
    p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, current, p0, None, **lk)
    if p1 is None or ok1 is None:
        m.note = "光流跟踪失败"
        return m
    pb, ok2, _ = cv2.calcOpticalFlowPyrLK(current, prev, p1, None, **lk)
    if pb is None or ok2 is None:
        m.note = "反向跟踪失败"
        return m
    a, b = p0.reshape(-1, 2), p1.reshape(-1, 2)
    h, w = prev.shape
    good = ((ok1.ravel() > 0) & (ok2.ravel() > 0)
            & (np.linalg.norm(a - pb.reshape(-1, 2), axis=1) <= 1.5)
            & np.isfinite(b).all(axis=1)
            & (b[:, 0] >= 0) & (b[:, 0] < w) & (b[:, 1] >= 0)
            & (b[:, 1] < h))
    a, b = a[good], b[good]
    m.tracks = len(a)
    if len(a) < 12:
        m.note = "有效轨迹不足（遮挡、模糊或镜头切换）"
        return m
    matrix, mask = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0,
        maxIters=1000, refineIters=10)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        m.note = "全局运动拟合失败"
        return m
    m.inliers = int(np.count_nonzero(mask))
    if m.inliers < 8:
        m.note = "全局运动支持点不足"
        return m
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    if not 0.7 < scale < 1.4:
        m.note = "相邻采样间缩放过大"
        return m
    center = np.array([w / 2, h / 2])
    dxy = matrix[:, :2] @ center + matrix[:, 2] - center
    angle = math.atan2(matrix[1, 0], matrix[0, 0])
    factor = 100.0 / (math.hypot(w, h) * m.dt)
    m.vx, m.vy = (float(v * factor) for v in dxy)
    m.rotation = math.degrees(angle) / m.dt
    m.zoom = 100.0 * math.log(scale) / m.dt
    if _repeat is not None:
        # 旁路消费同一次双向跟踪的所有有效点（含 RANSAC 外点）。
        _repeat.observe(m, prev, current, len(p0), a, b, matrix)
    return m


def _corner_shift(matrix, w, h):
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]])
    return corners @ matrix[:, :2].T + matrix[:, 2] - corners


def _similar_gray(ref, gray, matrix, shift):
    """补偿微抖后同时检查全图和最差局部；不能让大面积静止背景淹没小主体。"""
    import cv2
    h, w = gray.shape
    delta = np.abs(shift).max()
    if delta > 2.5:
        return False
    if delta > 0.03:
        ref = cv2.warpAffine(ref, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # 略去重采样造成的无效边缘，滑窗不依赖主体落在哪个网格。
    pad = math.ceil(delta) + 2
    diff = cv2.absdiff(ref, gray)[pad:-pad, pad:-pad]
    return (cv2.mean(diff)[0] <= 4.0
            and cv2.minMaxLoc(cv2.blur(diff, (7, 7)))[1] <= 12)


def _add_rows(total, block):
    if len(block):
        # 延续上一块的累加值而不是把各块各自求和后相加。
        total[:] = np.add.accumulate(np.vstack((total, block)), axis=0)[-1]


class _RepeatRuns:
    """只压缩有连续证据的长停留。强度缩短确认时间和保留时长，不放宽安全门槛。"""

    def __init__(self, strength):
        self.minimum = 6.0 - 3.5 * strength
        self.keep = 3.5 - 2.0 * strength
        self.intervals = []
        self.anchor = None
        self.poses = tempfile.SpooledTemporaryFile(max_size=128 * 1024)

    def _record(self, row):
        self.poses.write(np.asarray(row, dtype=np.float64).tobytes())
        self.count += 1

    def _blocks(self):
        self.poses.seek(0)
        while raw := self.poses.read(1024 * 9 * 8):
            yield np.frombuffer(raw, dtype=np.float64).reshape(-1, 9)

    def _drifting(self):
        # 长静止镜头也不能常驻逐帧轨迹。按原先顺序累计各列和、路径及两端各 1/3。
        third = self.count // 3
        first = last = None
        path, head, tail, total, variance = np.zeros((5, 9))
        base = 0
        for block in self._blocks():
            if first is None:
                first = block[0].copy()
            else:
                path += np.abs(block[0] - last)
            last = block[-1].copy()
            _add_rows(path, np.abs(np.diff(block, axis=0)))
            _add_rows(head, block[:max(0, third - base)])
            _add_rows(tail, block[max(0, self.count - third - base):])
            _add_rows(total, block)
            base += len(block)
        net = np.abs(last - first)
        if np.any((net > 0.4) & (net > 0.7 * path)):
            return True
        drift = np.abs(tail / third - head / third)
        if not np.any(drift > 0.5):
            return False
        mean = total / self.count
        for block in self._blocks():
            _add_rows(variance, np.square(block - mean))
        return np.any((drift > 0.5) & (drift > 1.6 * np.sqrt(variance / self.count)))

    def finish(self):
        if self.anchor is None:
            return
        self.anchor = self.last = None
        if self.end - self.start < self.minimum or self.count < 7 or self._drifting():
            return
        self.intervals.append((self.start + self.keep, self.end))

    def observe(self, m, prev, current, total, a, b, matrix):
        import cv2
        h, w = prev.shape
        # 轨迹要足够多、分布足够广；只跟到一块纹理不能证明全图重复。
        if (min(h, w) < 24 or m.tracks < max(20, 0.8 * total)
                or m.inliers < 0.95 * m.tracks
                or np.unique((a[:, 0] * 5 // w) + 5 * (a[:, 1] * 4 // h)).size < 7):
            return self.finish()
        residual = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
        if residual.max() > 1.25 or np.count_nonzero(residual > 0.6) > 2:
            return self.finish()
        if self.anchor is None:
            if cv2.meanStdDev(prev)[1][0, 0] < 8:
                return
            self.anchor = self.last = cv2.GaussianBlur(prev, (5, 5), 1)
            self.start = self.end = m.t0
            self.transform = np.eye(2, 3)
            self.poses.seek(0)
            self.poses.truncate()
            self.count = 0
            self._record(np.r_[np.zeros(8), cv2.mean(self.anchor)[0] / 4])
        gray = cv2.GaussianBlur(current, (5, 5), 1)
        if not _similar_gray(self.last, gray, matrix, _corner_shift(matrix, w, h)):
            return self.finish()
        # 左乘相邻变换得到从同一个锚帧到当前的累计位移，绝不另跑光流。
        self.transform = matrix[:, :2] @ self.transform
        self.transform[:, 2] += matrix[:, 2]
        shift = _corner_shift(self.transform, w, h)
        if self.last is not self.anchor and not _similar_gray(
                self.anchor, gray, self.transform, shift):
            return self.finish()
        self._record(np.r_[shift.ravel(), cv2.mean(gray)[0] / 4])
        self.last, self.end = gray, m.t1


class _SampleLog:
    """预处理内部只需顺读、重放运动记录。独立 analyze 仍返回原有 list。"""
    def __init__(self, storage):
        self.storage = storage
        self.count = 0

    def append(self, sample):
        self.storage.write(json.dumps(sample.to_dict()) + '\n')
        self.count += 1

    def __len__(self):
        return self.count

    def __iter__(self):
        self.storage.seek(0)
        for line in self.storage:
            yield Motion(**json.loads(line))


def analyze(video, cfg=None, progress=None, cancel=None, *, repeat_strength=0., _samples=None):
    """顺序解码 + 稀疏运动采样；仅开启重复剔除时额外返回原片 repeat_intervals。"""
    import av
    import cv2
    cfg = cfg or Settings()
    strength = min(1., max(0., float(repeat_strength)))
    repeat = _RepeatRuns(strength) if strength else None
    observed = True
    if not _UI_THREADS_CONFIGURED:
        cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))
    samples = [] if _samples is None else _samples
    prev_gray = None
    prev_t = 0.0
    next_sample = 0.0
    duration = 0.0
    started = time.monotonic()
    last_report = 0.0
    with (repeat.poses if repeat is not None else nullcontext()), av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError("文件中没有可解码的视频流")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or stream.guessed_rate or 30)
        nominal = (float(stream.duration * stream.time_base)
                   if stream.duration else
                   (container.duration / av.time_base
                    if container.duration else 0.0))
        origin = None
        # 原运动切点仍以视频首帧为零；只有新增的剔除区间按 FFmpeg trim
        # 的容器时钟返回。音频先开始时不能把剔除点提前到视频出现之前。
        repeat_offset = None
        container_start = container.start_time if repeat is not None else None
        rotation = 0.0
        last_t = 0.0
        for frame in container.decode(stream):
            if cancel is not None and cancel.is_set():
                raise RuntimeError("运动分析已取消")
            if frame.is_corrupt:
                observed = False
                continue                    # 坏帧跳过，不中断全片分析
            native = (float(frame.pts * frame.time_base)
                      if frame.pts is not None else None)
            if origin is None:
                origin = native if native is not None else 0.0
                if repeat is not None and native is not None and container_start is not None:
                    repeat_offset = native - container_start / av.time_base
                rotation = float(getattr(frame, "rotation", 0)
                                 or stream.metadata.get("rotate", 0))
            t = (native - origin) if native is not None else last_t + 1 / fps
            # 原运镜仍按原规则补时间；剔除不能跨过坏帧、缺失/回退的 PTS 或漏采段。
            if repeat is not None and prev_gray is not None and (
                    native is None or t <= last_t or t - last_t > 1.8 / fps):
                observed = False
            if t <= last_t and last_t > 0:
                t = last_t + 1 / fps        # 非递增 PTS 修补
            last_t = t
            if prev_gray is None:
                prev_gray = _gray_frame(frame, cfg.long_edge, rotation)
                observed = native is not None
                prev_t = t
                next_sample = t + 1 / cfg.analysis_fps
                continue
            if t + 1e-7 >= next_sample:
                gray = _gray_frame(frame, cfg.long_edge, rotation)
                if repeat is not None and observed and t - prev_t <= 0.5 + 1e-7:
                    m = measure_pair(prev_gray, gray, prev_t, t, cfg, _repeat=repeat)
                    if m.note:
                        repeat.finish()
                else:
                    if repeat is not None:
                        repeat.finish()
                    m = measure_pair(prev_gray, gray, prev_t, t, cfg)
                samples.append(m)
                observed = native is not None
                prev_gray, prev_t = gray, t
                next_sample = (math.floor((t + 1e-7) * cfg.analysis_fps)
                               + 1) / cfg.analysis_fps
            now = time.monotonic()
            if progress and now - last_report > 0.5:
                frac = min(0.99, t / nominal) if nominal > 0 else 0.0
                progress(frac, f"运动分析 {t:.0f}s")
                last_report = now
        duration = last_t
        if repeat is not None:
            repeat.finish()
    if not samples:
        raise ValueError("未产生运动采样（视频过短或无法解码）")
    print(f"[motion] {len(samples)} 个运动采样，"
          f"耗时 {time.monotonic() - started:.1f}s", flush=True)
    result = {"duration": duration, "samples": samples}
    if repeat is not None:
        # 时间原点不可信时不新增删帧，不改变既有运动采样和切点。
        result["repeat_intervals"] = [] if repeat_offset is None else [
            (round(a + repeat_offset, 9), round(b + repeat_offset, 9))
            for a, b in repeat.intervals
        ]
    return result


# ---------------------------------------------------------------- 状态分类

def classify(m, sensitivity=0.5):
    """单采样运镜状态。阈值通用初始标定，不按素材特调。
    M1 乱移 ≠ 快速运镜：跟拍/快速推车是稳定移动（M0），只有极端量级
    或跟踪相干性差（inlier 比例低，画面抖动/甩镜）才判乱移——实测
    动作片快速变焦 20-30 属正常运镜，不能一概打成乱移。"""
    if m.note or not math.isfinite(m.vx):
        return "NA"
    sensitivity = max(0.0, min(1.0, float(sensitivity)))
    threshold_scale = 1.5 - sensitivity
    coherence_th = 0.15 + 0.4 * sensitivity
    mag = math.hypot(m.vx, m.vy)
    az, ar = abs(m.zoom), abs(m.rotation)
    coherence = m.inliers / max(m.tracks, 1)
    if (mag > 30 * threshold_scale or az > 35 * threshold_scale
            or ar > 40 * threshold_scale) or (coherence < coherence_th
                                             and mag > 5):
        return "M1"
    if mag < 0.4 and az < 0.4 and ar < 0.4:
        return "S0"
    if mag < 1.5 and az < 1.5 and ar < 1.5:
        return "S1"
    return "M0"


def unstable_intervals(result, sensitivity=0.5, min_dur=0.4, pad=0.1):
    duration = max(0.0, float(result.get("duration", 0.0)))
    min_dur = max(0.0, float(min_dur))
    pad = max(0.0, float(pad))
    runs = []
    start = end = None
    for m in result.get("samples", []):
        if classify(m, sensitivity) == "M1":
            if start is None:
                start = m.t0
            end = m.t1
        else:
            if start is not None and end - start + 1e-9 >= min_dur:
                runs.append((start, end))
            start = end = None
    if start is not None and end - start + 1e-9 >= min_dur:
        runs.append((start, end))
    intervals = []
    for start, end in runs:
        start = max(0.0, start - pad)
        end = min(duration, end + pad)
        if end <= start:
            continue
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    return intervals


def motion_cuts(result, min_len=1.5):
    """状态连贯区间边界 → 切点秒表。短于 min_len 的状态run并入前run。"""
    def runs():
        state = None
        for m in result["samples"]:
            current = classify(m)
            if current != state:
                if state is not None:
                    yield start, stop
                state, start = current, m.t0
            stop = m.t1
        if state is not None:
            yield start, stop

    cuts = []
    for i, (start, stop) in enumerate(runs()):
        if i and stop - start >= min_len:
            t = round(start, 3)
            if 0.5 < t < result["duration"] - 0.5:
                cuts.append(t)
    return cuts


# ---------------------------------------------------------------- 分段证据

def seg_evidence(samples, start, end):
    """[start,end] 分段的运动摘要：主状态/平均量/峰值时刻/乱移占比。
    samples 一律为 Motion 对象（json 载入方负责 Motion(**row) 还原）。"""
    sel = [m for m in samples if start <= m.mid < end]
    if not sel:
        return None
    states = [classify(m) for m in sel]
    valid = [m for m, st in zip(sel, states)
             if st != "NA" and math.isfinite(m.vx)]
    dom = max(("S0", "S1", "M0", "M1", "NA"), key=states.count)
    ev = {"state": dom, "n": len(sel),
          "m1_ratio": round(states.count("M1") / len(sel), 2)}
    if not valid:
        return ev
    def mean_abs(k):
        return round(sum(abs(getattr(m, k)) for m in valid) / len(valid), 2)
    ev["speed"] = round(sum(math.hypot(m.vx, m.vy)
                            for m in valid) / len(valid), 2)
    ev["zoom"] = mean_abs("zoom")
    ev["rotation"] = mean_abs("rotation")
    peak = max(valid, key=lambda m: math.hypot(m.vx, m.vy)
               + abs(m.zoom) + abs(m.rotation) / 5)
    ev["peak_t"] = round(peak.mid, 2)
    return ev


def evidence_text(ev):
    """注入 prompt 的一行客观运镜证据。"""
    if not ev:
        return ""
    parts = [f"运镜{STATE_LABELS.get(ev['state'], ev['state'])}"]
    if "speed" in ev:
        parts.append(f"均值速度{ev['speed']}%/s、变焦{ev['zoom']}、"
                     f"旋转{ev['rotation']}°/s")
        parts.append(f"运动峰值在{ev['peak_t']}s")
    if ev.get("m1_ratio", 0) >= 0.3:
        parts.append(f"含{ev['m1_ratio']:.0%}明显乱移")
    return "；".join(parts)