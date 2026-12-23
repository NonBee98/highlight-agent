"""本地路线的可用时间窗、连续动作边缘与复核优先级。"""
import json
from itertools import pairwise
import math
from pathlib import Path
import re
import subprocess

from .core import MAX_SEGMENTS
from .wemm_decisions import _PARTS

_MAX_WINDOW = 12.0


def _probe(path):
    # 不把 URL、清单、图像序列交给后续解码器；保留精确视频时基，不用容器音频尾长。
    import av
    if not Path(path).is_file():
        raise ValueError('需要可读的本地视频文件')
    with av.open(path, options={'protocol_whitelist': 'file'}) as src:
        if not src.streams.video or not set(src.format.name.split(',')) & {
                'mov', 'mp4', 'matroska', 'webm', 'mpegts', 'avi', 'flv', 'mpeg', 'asf', 'ogg'}:
            raise ValueError('不支持此视频容器或播放清单')
        v = src.streams.video[0]
        duration = float(v.duration * v.time_base if v.duration else (src.duration or 0) / av.time_base)
        fps = float(v.average_rate or v.guessed_rate or 0)
        if not (duration > 0 and fps > 0):
            raise ValueError('无法确定视频时长或帧率')
        return {'duration': duration, 'fps': fps, 'width': v.codec_context.width, 'height': v.codec_context.height,
                'has_audio': bool(src.streams.audio)}


def _audible(path, seg):
    """0 静音、1 有声、2 有明显的前景起伏。这里只判断信噪风险，不推断台词。"""
    import numpy as np
    r = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
                        '-ss', str(seg['start']), '-t', str(seg['end'] - seg['start']),
                        '-i', path, '-map', '0:a:0', '-ac', '1', '-ar', '16000',
                        '-f', 's16le', 'pipe:1'], check=False, capture_output=True, timeout=30)
    if r.returncode:
        raise RuntimeError('本地片段音频解码失败')
    samples = np.frombuffer(r.stdout, dtype='<i2').astype('float32') / 32768
    if not samples.size or np.max(np.abs(samples)) <= 8 / 32768:
        return 0
    if len(samples) < 4800:
        return 1
    # 30ms 窗；持续的高底噪、缺少停连、主要能量在语音频带外，均不能作背景旁白证据。
    frames = samples[:len(samples) // 480 * 480].reshape(-1, 480)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    low, high = np.percentile(rms, (10, 90))
    if low > .03 or high < 3 * max(low, .001):
        return 1
    power = abs(np.fft.rfft(frames * np.hanning(480))) ** 2
    band = power[:, 5:110].sum(axis=1) / np.maximum(1e-8, power.sum(axis=1))
    return 2 if np.median(band) >= .6 else 1


def _black_intervals(video, segments, probe, check):
    """只扫描分析窗附近。宽阈值找渐变边界，必须由持续的近纯黑核心确认。

    普通暗光没有纯黑核心；核心两侧最多各追半秒，避免把相邻夜景一起吞掉。
    FFmpeg 在文件末尾报的是最后一帧 PTS，不是开区间右端点。
    """
    fps, duration = probe['fps'], probe['duration']
    scan = []
    for seg in segments:
        a, b = max(0, int(seg['start'] - .5)), min(duration, seg['end'] + .5)
        if scan and a <= scan[-1][1] and b - scan[-1][0] <= 60:
            scan[-1] = (scan[-1][0], b)
        else:
            scan.append((a, b))
    spans = []
    for offset, stop in scan:
        check()
        filters = ('blackdetect@near=d=0.15:pic_th=0.96:pix_th=0.08,'
                   'blackdetect@core=d=0.15:pic_th=0.96:pix_th=0.015')
        r = subprocess.run(['ffmpeg', '-nostdin', '-nostats', '-v', 'info', '-threads', '2',
                            '-protocol_whitelist', 'file', '-ss', str(offset), '-t', str(stop - offset),
                            '-i', video, '-map', '0:v:0', '-an', '-filter_threads', '2', '-vf', filters,
                            '-f', 'null', '-'], check=False, capture_output=True, text=True, timeout=120)
        check()
        if r.returncode:
            raise RuntimeError('黑场检测解码失败')
        runs = {'near': [], 'core': []}
        for kind, s, e in re.findall(r'blackdetect@(near|core).*?black_start:([\d.]+) black_end:([\d.]+)', r.stderr):
            runs[kind].append((offset + float(s), offset + float(e)))
        for a, b in runs['core']:
            left, right = next(((s, e) for s, e in runs['near'] if s <= a and e >= b), (a, b))
            # 日志只有微秒精度。向坏区间外侧对齐，避免余下一帧黑屏。
            lo = math.floor(max(left, a - .5) * fps + 1e-4) / fps
            hi = math.ceil(min(right, b + .5) * fps - 1e-4) / fps
            if hi + 1 / fps + 1e-6 >= duration:
                hi = duration
            spans.append((max(0., lo), min(duration, hi)))
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1] + 1e-7:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _usable(segments, black, fps):
    """每个编号至多保留一个真实连续窗口；不拼接黑场两侧，不重编号。"""
    result = {}
    for seg in segments:
        start, end = seg['start'], seg['end']
        cursor, pieces = start, []
        for a, b in black:
            if b <= cursor or a >= end:
                continue
            if cursor < a:
                pieces.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < end:
            pieces.append((cursor, end))
        if not pieces:
            continue
        a, b = max(pieces, key=lambda p: p[1] - p[0])
        if (a, b) != (start, end) and b - a < max(1 / fps, .25 * (end - start)) - 1e-8:
            continue
        result[seg['idx']] = {**seg, 'start': a, 'end': b}
    return result


def _segments(sp, duration):
    """显式提供的分段是白名单。不能因缺文件、空表或无效数据而退回全片。"""
    if sp is not None:
        with open(sp, encoding='utf-8') as f:
            rows = json.load(f)
        if not isinstance(rows, list) or not rows:
            raise ValueError('没有可分析的轨道片段')
        ranges = sorted((float(r['start']), float(r['end'])) for r in rows)
    else:
        n = max(1, math.ceil(duration / 5))
        ranges = [(duration * i / n, duration * (i + 1) / n) for i in range(n)]
    windows, last = [], 0.0
    for a, b in ranges:
        if not (math.isfinite(b) and last <= a < b and a < duration):
            raise ValueError('分段时间非法、重叠或超出视频')
        b = last = min(duration, b)
        n = math.ceil((b - a) / _MAX_WINDOW)
        bounds = [a] + [a + (b - a) * j / n for j in range(1, n)] + [b]
        windows.extend(pairwise(bounds))
    count = len(windows)
    if count > MAX_SEGMENTS:
        # 以真实时间而非段号抽稀；不等长片段、长空档也必须保留首尾。
        mid = [(a + b) / 2 for a, b in windows]
        keep = {0, count - 1}
        while len(keep) < MAX_SEGMENTS:
            ids = sorted(keep)
            i, j = max(((i, j) for i, j in pairwise(ids) if j > i + 1),
                       key=lambda p: mid[p[1]] - mid[p[0]])
            keep.add(min(range(i + 1, j), key=lambda k: abs(2 * mid[k] - mid[i] - mid[j])))
        windows = [windows[i] for i in sorted(keep)]
    return [{'idx': i, 'start': a, 'end': b} for i, (a, b) in enumerate(windows)], count


def _dialogue(c):
    """只在发言占主导、相邻且有不同实质原话时按谈话连续性排序。"""
    valid = c['seg_descs']
    utterances = {i: text for i, text in c['speech'].items()
                  if i in valid and c['seg_tags'][i].get('scene_type') == '人物'
                  and len(re.sub(r'[\W_]', '', text)) >= 6}
    if len(utterances) * 2 < len(valid) or not any(
            i + 1 in utterances and text != utterances[i + 1] and
            c['usable'][i]['end'] == c['usable'][i + 1]['start'] for i, text in utterances.items()):
        return {}
    return {i: c['seg_tags'][i].get('speech_role') for i in utterances}


def _rank(rows, limit, parts, dialogue=None):
    """仅分配有限的复核或手动预算。不奖励首尾、阶段或时轴位置。"""
    chosen, pending = [], list(rows)
    while pending and len(chosen) < limit:
        def priority(r):
            i = r['idx']
            loss = r.get('loss', 0.)
            score = (r['total'] or 0) - 4 * loss
            if dialogue:
                connected = any(r['start'] == t['end'] or r['end'] == t['start'] for t in chosen)
                role = dialogue.get(i)
                # 不是所有素材都需要强行凑出开头和结尾，谈话尽量把同一论述保留完整。
                return (i in dialogue and role != '过渡' and loss < .3, connected,
                        score + (.75 if role == '关键信息' else 0))
            delta = min((abs(r['start'] - t['start']) for t in chosen), default=0)
            # 同分再分散抽查；不能以覆盖为由挤掉更好的内容。
            return (r.get('boundary', False), score, delta)
        best = max(pending, key=priority)
        chosen.append(best)
        pending.remove(best)
    return sorted(chosen, key=lambda r: r['start'])


def _extend_motion_core(c, ids, core, peak):
    usable, strength = c['usable'], c['intensity']
    lo, hi = core[0], core[-1]
    # 邻窗仍有同方向运动时保留动作起止，遇到静止、转向或低信息立即停。
    def flow(i):
        w = usable[i]
        return [m for m in c['motion_samples'] if w['start'] <= m.mid < w['end']
                and not m.note and math.isfinite(m.zoom)]

    for side, anchor in ((-1, lo), (1, hi)):
        other = anchor + side
        if other not in ids or (strength[other] or 0) < peak - 1:
            continue
        direction = sum(m.zoom * m.dt for m in flow(anchor))
        span = usable[other]['end'] - usable[other]['start']
        shoulder = flow(other)
        support = sum(m.dt for m in shoulder if m.zoom * direction > 0 and abs(m.zoom) > 2
                      and abs(m.rotation) < 12 and math.hypot(m.vx, m.vy) < 12)
        if support < .25 * span:
            continue
        # 相邻窗可能跨入另一视角。只在突变后确实反向运动时截断，不因瞬间颠簸裁掉动作。
        order = shoulder if side == 1 else shoulder[::-1]
        edge = usable[other]
        for j, m in enumerate(order):
            if math.hypot(m.vx, m.vy) < 45 and abs(m.rotation) < 45:
                continue
            if sum(z.dt for z in order[j:] if z.zoom * direction < 0 and abs(z.zoom) > 2) < .6:
                continue
            field, cut = ('end', m.t0) if side == 1 else ('start', m.t1)
            if edge['start'] < cut < edge['end']:
                c.setdefault('focus_edges', {})[other] = {field: cut}
            break
        lo, hi = min(lo, other), max(hi, other)
    return lo, hi


def _focus_story(c, story, starts):
    """只从模型已选的同一事件收边；没有可靠运动核心或有原话时保留原计划。"""
    from ..advanced.event_focus import focus_windows

    usable, strength = c['usable'], c['intensity']
    groups = []
    for i in story['picks']:
        if (not groups or i in starts or i != groups[-1][-1] + 1
                or usable[i - 1]['end'] != usable[i]['start']):
            groups.append([])
        groups[-1].append(i)
    excluded = set()
    for ids in groups:
        if len(ids) < 3 or any(i in c['speech'] and c['seg_tags'][i].get('scene_type') == '人物'
                              for i in ids):
            continue
        evidence = focus_windows([usable[i] for i in ids], c['motion_samples'])
        core = [i for i, e in zip(ids, evidence, strict=True) if e['focus'] is not None
                and c['seg_tags'][i].get('visual_quality') != '不可用']
        if not core:
            continue
        peak = max(strength[i] or 0 for i in ids)
        # 一致推进必须得到逐窗观察支持，不能用运镜抢掉模型看重的独立信息。
        if not peak or max(strength[i] or 0 for i in core) < peak - 1:
            continue
        lo, hi = _extend_motion_core(c, ids, core, peak)
        excluded.update(i for i in ids if not lo <= i <= hi)
    if excluded:
        story['picks'] = [i for i in story['picks'] if i not in excluded]
        story['filler'] = story['arc']['filler'] = sorted(set(story['filler']) | excluded)
        for part in _PARTS:
            story['arc'][part] = [i for i in story['arc'][part] if i not in excluded]
    return sorted(excluded)
