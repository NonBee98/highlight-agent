"""把已授权的单条轨道按 [start, end) 合成为一份 MP4，不读取编辑器状态。"""
import json
import math
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from . import acceleration as accel
from . import hardware_video as hw


# 只接收独立的本地媒体，不让清单、拼接脚本等间接打开别的输入。
_INPUT = ['-protocol_whitelist', 'file', '-format_whitelist',
          'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,avi,flv,mpeg,asf,ogg',
          '-threads', '2']
_US = 1_000_000


def _check(cancel):
    hw.check(cancel)


def _run(cmd, cancel, stdout=subprocess.DEVNULL, *, encoder=None):
    return hw.run(cmd, cancel, stdout, encoder=encoder)


def probe_streams(video, cancel):
    return json.loads(_run([
        'ffprobe', '-v', 'error', *_INPUT, '-show_entries',
        'format=start_time,duration:stream=codec_type,time_base,sample_rate,width,height,'
        'codec_name,pix_fmt,field_order,color_range,color_transfer:stream_side_data=rotation,side_data_type',
        '-of', 'json', video], cancel, subprocess.PIPE))


def _probe(video, cancel, *, dimensions=False, data=None):
    if data is None:
        data = probe_streams(video, cancel)
    fmt = data['format']
    video_stream = next(s for s in data['streams'] if s['codec_type'] == 'video')
    rate = next((int(s['sample_rate']) for s in data['streams'] if s['codec_type'] == 'audio'), None)
    info = (Fraction(fmt.get('start_time', '0')), Fraction(fmt['duration']),
            Fraction(video_stream['time_base']), rate)
    if dimensions:
        return info, (int(video_stream['width']), int(video_stream['height']))
    return info


def scene_tail_candidate(clip):
    """只认整片来源、连续正整数成员和精确百分秒尾点，不从标签或文件名推断。"""
    ids, end = clip.get('seg_ids'), clip.get('end')
    return (clip.get('source') in ('scene', 'preprocess')
            and type(ids) is list and bool(ids)
            and all(type(n) is int and 0 < n < 2**53 and n == ids[0] + i for i, n in enumerate(ids))
            and type(end) in (int, float) and math.isfinite(end)
            and (Fraction(str(end)) * 100).denominator == 1)


def _spans(clips, duration):
    spans = []
    for index, clip in enumerate(clips):
        start, end = clip['start'], clip['end']
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end)):
            raise ValueError
        start, end = Fraction(str(start)), Fraction(str(end))
        if end > duration:
            # 编辑器和原片探测分别可能把尾点舍入到毫秒、百分秒。
            if end - duration <= Fraction(1, _US) or float(end) in (
                    round(float(duration), 3), round(float(duration), 2)):
                end = duration
            # 原片按百分秒记录，净片转码后可能略短。仅此时保留原展示终点。
            elif not (index == len(clips) - 1 and start < duration
                      and end - duration <= Fraction(1, 100) and scene_tail_candidate(clip)):
                raise ValueError
        if not 0 <= start < end or (spans and start < spans[-1][1]):
            raise ValueError
        if spans and start == spans[-1][1]:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def confirm_scene_tail(video, clips, rounded_duration, cancel):
    """只读核对净片：两次探测须一致，且渲染器确实会保留超出容器的原尾点。"""
    if not clips or not scene_tail_candidate(clips[-1]):
        return False
    try:
        _, duration, _, _ = _probe(video, cancel)
        return (round(float(duration), 2) == rounded_duration
                and _spans(clips, duration)[-1][1] > duration)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, TypeError,
            KeyError, ArithmeticError, StopIteration):
        return False  # 探测失败、取消或范围不合法均不能授权使用较长尾点。


def _tick(time, unit):
    # 两端均向上取整：只允许 start <= 帧/样本 PTS < end。兼容 1/30 等浮点帧界。
    q = time / unit
    nearest = round(q)
    if abs(float(time) - float(nearest * unit)) <= 2 * math.ulp(float(time)):
        return nearest
    return math.ceil(q)


def _video_expr(rows):
    """用平衡判断树映射 PTS，区间外的帧标为 -1，紧接着丢弃。"""
    if len(rows) == 1:
        lo, hi, shift, target, stop = rows[0]
        # 仅把每段第一张片内画面提前到接缝，后续帧沿用原始相对时间（包括 VFR）。
        # 帧与下一剪点若不足半微秒，舍入时仍须保留严格递增的 PTS。
        return (f'if(between(PTS,{lo},{hi - 1}),'
                f'if(gte(PREV_INPTS,{lo}),min(PTS-({shift}),{stop - 1}),{target}),-1)')
    mid = len(rows) // 2
    return (f'if(lt(PTS,{rows[mid][0]}),{_video_expr(rows[:mid])},'
            f'{_video_expr(rows[mid:])})')


def _video_filter(spans, origin, unit, duration, tail_start):
    def frame_boundary(t):
        # settb=AVTB 先把实际视频 tick 换算成微秒，恰好半微秒时向远离零的方向舍入。
        us = _tick(origin + t, unit) * unit * _US
        return math.trunc(us + (Fraction(1, 2) if us >= 0 else Fraction(-1, 2)))

    rows = []
    total = 0
    for start, end in spans:
        # 取帧上限始终为真实净片末尾；展示时长仍按原剪点计算。
        lo, hi = frame_boundary(start), frame_boundary(min(end, duration))
        target, stop = round(total * _US), round((total + end - start) * _US)
        if lo >= hi or target >= stop:
            raise ValueError
        rows.append((lo, hi, round((origin + start - total) * _US), target, stop))
        total += end - start
    # 不使用视频 concat 估算的逐段尾帧时长：大量非整帧剪点会累积音画偏移。
    graph = (f'[0:v:0]settb=AVTB,trim=start_pts={rows[0][0]}:end_pts={rows[-1][1]},'
             f"setpts='{_video_expr(rows)}',select='gte(pts,0)',"
             'pad=ceil(iw/2)*2:ceil(ih/2)*2[v]')
    # 连续片合并后不挪动中间帧的 PTS，但尾片内必须实际有帧，不能借前片收尾。
    min_last_pts = 0
    if tail_start is not None and tail_start > spans[-1][0]:
        min_last_pts = frame_boundary(tail_start) - rows[-1][2]
    return graph, {row[3] for row in rows}, rows[-1][4], min_last_pts


def _audio_filter(spans, origin, rate, duration):
    unit = Fraction(1, rate)
    cuts = [(_tick(origin + s, unit), _tick(origin + e, unit)) for s, e in spans]
    first, last = cuts[0][0], cuts[-1][1]
    # 先按音频原采样率对齐同一容器时钟，补齐迟到、断流和短尾，再按样本精确剪切。
    source_stop = min(last, _tick(origin + duration, unit))
    graph = [f'[0:a:0]asettb=1/{rate},atrim=start_pts={first}:end_pts={source_stop},'
             f'aresample={rate}:async=1:min_hard_comp=0.001:first_pts={first},'
             f'apad=whole_len={last - first},asplit={len(cuts)}' +
             ''.join(f'[s{i}]' for i in range(len(cuts)))]
    total = 0
    for i, (start, end) in enumerate(cuts):
        # 在累计时间线上取整，防止 44.1 kHz 等逐段舍入积累漂移。差一个样本只补零。
        before = round(total * rate)
        total += spans[i][1] - spans[i][0]
        count = round(total * rate) - before
        limit = min(end, start + count)
        pad = f'apad=whole_len={count},' if limit - start < count else ''
        graph.append(f'[s{i}]atrim=start_sample={start - first}:end_sample={limit - first},'
                     f'{pad}asetpts=N/SR/TB[a{i}]')
    graph.append(''.join(f'[a{i}]' for i in range(len(cuts))) +
                 f'concat=n={len(cuts)}:v=0:a=1[a]')
    return ';'.join(graph)


def _verify(path, anchors, length, cancel, min_last_pts=0, *, trace=None):
    # ffmpeg 对某一段没有可用帧也可能返回成功；确认成片中每个接缝都有实际视频包。
    with tempfile.TemporaryFile(dir=path.parent) as pts:
        _run(['ffprobe', '-v', 'error', *_INPUT, '-select_streams', 'v:0',
              '-show_entries', 'packet=pts,dts,duration:stream=codec_name,has_b_frames,time_base',
              '-of', 'csv=p=1', str(path)], cancel, pts)
        pts.seek(0)
        hw.verify_packets(pts, anchors, length, cancel, min_last_pts, trace)


def render_track(video, clips, output, cancel_event):
    """同步导出一条已确认的有序无重叠轨道。取消抛 InterruptedError，绝不覆盖。"""
    try:
        _check(cancel_event)
        if not clips or not os.path.isabs(video) or not os.path.isfile(video):
            raise ValueError
        if os.path.lexists(output):
            raise FileExistsError
        accel.bind(cancel_event)
        media = (probe_streams(video, cancel_event) if accel.apple_silicon()
                 and accel.selected(cancel_event) != 'cpu' else None)
        (origin, duration, unit, rate), size = _probe(video, cancel_event, dimensions=True, data=media)
        spans = _spans(clips, duration)
        tail_start = Fraction(str(clips[-1]['start'])) if spans[-1][1] > duration else None
        graph, anchors, length, min_last_pts = _video_filter(spans, origin, unit, duration, tail_start)
        # 禁用 B 帧后，下一包的 PTS 即当前帧的结束；尾帧只展示到最后一个切点。
        timing = f"setts=duration='if(gt(NEXT_PTS,PTS),NEXT_PTS-PTS,{length}-PTS)'"
        audio = ['-an']
        if rate:
            graph += ';' + _audio_filter(spans, origin, rate, duration)
            audio = ['-map', '[a]', '-c:a', 'aac', '-threads:a', '1', '-b:a', '192k']

        def attempt(encoder):
            # 不复用失败的目标、剪点集合或时间戳文件。发布仍由文件系统原子拒绝覆盖。
            with tempfile.TemporaryDirectory(dir=Path(output).parent) as tmp:
                result, trace = hw.encode(_run, encoder, cancel_event, Path(tmp),
                                          [*_INPUT, '-i', video], graph, audio, timing)
                _verify(result, anchors.copy(), length, cancel_event, min_last_pts, trace=trace)
                _check(cancel_event)
                os.link(result, output)

        hw.render(cancel_event, size, attempt, decode=hw.can_decode(media))
    except FileExistsError:
        raise FileExistsError('视频导出目标已存在') from None
    except accel.DeviceError:
        _check(cancel_event)
        raise
    except Exception:
        _check(cancel_event)
        raise RuntimeError('无法导出切片视频，请检查原视频与切片范围') from None