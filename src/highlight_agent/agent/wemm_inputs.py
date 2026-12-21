"""WeMM 媒体取证、输入协议校验。解码库只在实际取证时加载。"""
import gc
import io
import math
from pathlib import Path
import zipfile

_RATE = 16000
_AUDIO_SECONDS = 16
_PAIR_PNG_LIMIT = 2 << 20


def _times(start, end, max_frames, peak_t):
    # 约 2 fps，优先组成时间对。把离运动峰最近的一个采样点移到峰上。
    count = min(max_frames, max(4, 2 * math.ceil(end - start)))
    if count > 1:
        count -= count % 2
    step = (end - start) / count
    points = [start + (i + .5) * step for i in range(count)]
    if peak_t is not None and start <= peak_t < end:
        points[min(range(count), key=lambda i: abs(points[i] - peak_t))] = peak_t
    return points


def _jpeg(frame):
    scale = min(1, 1024 / max(frame.width, frame.height))
    image = frame.to_image(width=max(1, round(frame.width * scale)),
                           height=max(1, round(frame.height * scale)))
    if frame.rotation:
        image = image.rotate(frame.rotation, expand=True)
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=93)
    return buf.getvalue()


def _frames(container, stream, origin, start, end, points):
    """从前一个关键帧解码，依真实显示时间戳取 [start, end) 内最近帧；兼容变帧率。"""
    container.seek(math.floor((origin + start) / stream.time_base), stream=stream, backward=True)
    buf, stamps = io.BytesIO(), []
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
        def emit(stamp, frame):
            if not stamps or stamp > stamps[-1]:
                zf.writestr(zipfile.ZipInfo(f'{len(stamps):05d}.jpg'), _jpeg(frame))
                stamps.append(stamp)

        prev, index = None, 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin
            if t < start:
                continue
            if t >= end:
                break
            while index < len(points) and points[index] <= t:
                point = points[index]
                if prev is not None and point - prev[0] <= t - point:
                    emit(*prev)
                else:
                    emit(t, frame)
                index += 1
            prev = (t, frame)
            if index == len(points):
                break
        if prev is not None and index < len(points):
            emit(*prev)
    if not stamps:
        raise ValueError('指定时间范围内没有可解码的视频帧')
    return buf.getvalue(), stamps


def _windows(start, end, max_frames=16, focus=None):
    """长片按时间抽取同长音画窗；两端贴边，中间一窗包含中点（或指定证据）。"""
    if end - start <= _AUDIO_SECONDS + 1e-9:
        return [[start, end]]
    count = max(3, min(_AUDIO_SECONDS // 2, max_frames // 2))
    gap = end - start - 2 * count
    target = focus if focus is not None and start <= focus < end else (start + end) / 2
    pivot = min(range(1, count - 1), key=lambda i: abs(start + 1 + i * (2 + gap / (count - 1)) - target))
    offset = min(gap, max(0., target - start - 1 - 2 * pivot))
    spans = []
    for i in range(count):
        if i <= pivot:
            shift = offset * i / pivot
        else:
            shift = offset + (gap - offset) * (i - pivot) / (count - 1 - pivot)
        left = start + 2 * i + shift
        spans.append([left, min(end, left + 2)])
    spans[-1] = [end - 2, end]
    return spans


def _points(spans, max_frames, peak_t):
    if len(spans) == 1:
        return _times(*spans[0], max_frames, peak_t)
    count = max_frames - max_frames % 2 if max_frames > 1 else 1
    points = []
    for i in range(count):
        j, frac = divmod((i + .5) * len(spans) / count, 1)
        a, b = spans[int(j)]
        points.append(a + frac * (b - a))
    if peak_t is not None and spans[0][0] <= peak_t < spans[-1][1]:
        points[min(range(count), key=lambda i: abs(points[i] - peak_t))] = peak_t
    return points


def _audio_frames(container, stream, origin, start, end, *, verify=False):
    import av
    # 以音轨而非视频 GOP 为 seek 基准。只解当前窗的前滚，不把延迟音轨搬到零点。
    first = stream.start_time
    position = math.floor((origin + max(0, start - .5)) / stream.time_base)
    if first is not None:
        position = max(first, position)
    try:
        container.seek(position, stream=stream, backward=True)
    except av.FFmpegError:
        # 一些 MKV 只有视频索引；按视频关键帧回退定位，仍只解音频包。
        video = container.streams.video[0]
        pos = math.floor((origin + max(0, start - .5)) / video.time_base)
        container.seek(pos, stream=video, backward=True)
    decoded = False
    for frame in container.decode(stream):
        if frame.time is None or frame.is_corrupt:
            raise ValueError('音轨帧损坏或缺少时间戳，无法与画面对齐')
        decoded = True
        stamp = frame.time - origin
        if stamp >= end:
            break
        if stamp + frame.samples / frame.sample_rate > start - .5:
            yield frame
    if verify and not decoded:
        # 尾段 seek 可能已在音轨结束之后。至少验证该轨能解码，不能把坏轨伪装成无声。
        if not start or next(_audio_frames(container, stream, origin, 0., math.inf), None) is None:
            raise ValueError('有音轨但无法解码，未降级为纯视频')


def _read_audio(container, stream, origin, start, end, wave, valid):
    import av
    # 独立 worker 固定 PyAV 19；兼容旧版编辑器尚无线程参数的解码库。
    options = {'threads': 1} if hasattr(av.AudioResampler, 'threads') else {}
    resampler = av.AudioResampler(format='flt', layout='mono', rate=_RATE, **options)

    next_pos = None
    tick = float(stream.time_base) * _RATE

    def put(chunk):
        nonlocal next_pos
        if chunk.time is None:
            raise ValueError('音轨缺少时间戳，无法与画面对齐')
        pos = round((chunk.time - origin - start) * _RATE)
        # MKV 时间刻度常为 1ms。相邻包的舍入误差不应反复挖掉或覆盖采样；
        # 只消除刻度内抖动，真正的缺口仍在源时间位置补零。
        if next_pos is not None and tick > 1 and abs(pos - next_pos) <= math.ceil(tick):
            pos = next_pos
        next_pos = pos + chunk.samples
        lo, hi = max(0, pos), min(len(wave), pos + chunk.samples)
        if hi > lo:
            wave[lo:hi] = chunk.to_ndarray()[0, lo - pos:hi - pos]
            valid[lo:hi] = True

    for frame in _audio_frames(container, stream, origin, start, end):
        for chunk in resampler.resample(frame):
            put(chunk)
    for chunk in resampler.resample(None):
        put(chunk)


def _audio_ranges(mask, spans, sizes, stats):
    """记录实际有音轨的半开区间。大量微小断点时以等价的定长采样位图避免膨胀。"""
    import numpy as np
    ranges = []
    offset = 0
    for (a, b), size in zip(spans, sizes, strict=True):
        valid = mask[offset:offset + size]
        offset += size
        changes = np.flatnonzero(valid[1:] != valid[:-1]) + 1
        if len(changes) > 256:
            stats['audio_valid_bits'] = np.packbits(mask, bitorder='big').tolist()
            return
        edges = ([0] if valid[0] else []) + changes.tolist() + ([size] if valid[-1] else [])
        for lo, hi in zip(edges[::2], edges[1::2], strict=True):
            ranges.append([a + lo / _RATE, min(b, a + hi / _RATE)])
    stats['audio_ranges'] = ranges


def _wave(container, stream, origin, start, end, *, stats=None, max_frames=16, peak_t=None):
    """只为本轮取证窗分配 PCM，区间和实际样点覆盖均按源时间记账。"""
    import numpy as np
    if stats is None:
        stats = {}
    spans = _windows(start, end, max_frames, peak_t)
    sizes = [max(1, round((b - a) * _RATE)) for a, b in spans]
    if sum(sizes) > _AUDIO_SECONDS * _RATE:
        raise ValueError('音频取证窗超出预算')
    wave = np.zeros(sum(sizes), dtype=np.float32)
    valid = np.zeros(len(wave), dtype=bool)
    for attempt in range(2):
        offset = 0
        for (a, b), size in zip(spans, sizes, strict=True):
            sl = slice(offset, offset + size)
            _read_audio(container, stream, origin, a, b, wave[sl], valid[sl])
            offset += size
        # PyAV Graph 与 FilterContext 形成环，释放 Python 变量不等于回收原生缓冲。
        # 仅收集本轮年轻对象，不逐片扫描常驻模型。
        gc.collect(0)
        if valid.any():
            break
        # 音轨可能只在抽样窗之间短暂出现（含无 duration 的轨道）。按真实首个
        # 相交帧重布一次音画窗，不能因为抽空就断言原片无声或借用别片声音。
        frames = _audio_frames(container, stream, origin, start, end, verify=True)
        first = next((max(start, f.time - origin) for f in frames
                      if f.time - origin + f.samples / f.sample_rate > start), None)
        frames.close()
        if first is None:
            stats.update(has_audio=False, outside_audio_stream=True, audio_ranges=[])
            return None, 0
        if attempt or len(spans) == 1:
            raise ValueError('未能提取该段的有效音频，未降级为纯视频')
        # 只移动一窗，尽量保留其余位置和中点。在音轨开始前保留少量上下文。
        middle = (start + end) / 2
        choices = [i for i in range(1, len(spans) - 1) if spans[i-1][1] <= first < spans[i+1][0]]
        if not choices:
            raise ValueError('无法将音频取证窗与画面对齐')
        idx = min(choices, key=lambda i: (spans[i][0] <= middle < spans[i][1], abs(spans[i][0] - first)))
        left = max(spans[idx-1][1], min(first - .25, spans[idx+1][0] - 2))
        spans[idx] = [left, left + 2]
    if not np.isfinite(wave).all():
        raise ValueError('音轨包含无效采样')
    stats.update(media_windows=spans, audio_window_samples=sizes)
    _audio_ranges(valid, spans, sizes, stats)
    return wave, int(valid.sum())


def _bounds(container, req):
    import av
    if not container.streams.video:
        raise ValueError('文件中没有视频轨道')
    stream = container.streams.video[0]
    start, end = req['start'] or 0., req['end']
    duration = (container.duration or 0) / av.time_base
    if not duration and stream.duration:
        duration = float(stream.duration * stream.time_base)
    if duration:
        end = duration if end is None else min(duration, end)
    if end is None or not 0 <= start < end or not math.isfinite(end):
        raise ValueError('片段超出视频时间范围或无法确定时长')
    return start, end


def audio_bounds(fp, req):
    import av
    with av.open(fp, options={'protocol_whitelist': 'none'}) as container:
        return _bounds(container, req)


def _decode_media(fp, req, stats):
    import av
    import numpy as np
    # 只交给解码器已打开的文件，禁用嵌套协议（如播放列表中的外部资源）。
    with av.open(fp, options={'protocol_whitelist': 'none'}) as container:
        start, end = _bounds(container, req)
        origin = (container.start_time or 0) / av.time_base
        source_audio = bool(container.streams.audio)
        stats.update(start=start, end=end, has_audio=source_audio, source_has_audio=source_audio)
        audio_only = req.get('audio_only', False)
        if audio_only and not req['audio']:
            raise ValueError('纯音频模式需要 audio=True')
        if audio_only and not source_audio:
            stats['skip_reason'] = 'no_audio_stream'
            return None
        if audio_only and end - start > _AUDIO_SECONDS + 1e-9:
            raise ValueError('连续听写须由 worker 逐窗请求，不能稀疏抽样')
        limit = req.get('max_frames', 16)
        if type(limit) is not int or not 1 <= limit <= 24:
            raise ValueError('本地 WeMM 单段帧数越限')
        peak_t = req.get('peak_t')
        spans = _windows(start, end, limit, peak_t)
        stats.update(media_windows=spans, sampled_windows=len(spans) > 1)
        audio = None
        if req['audio'] and source_audio:
            track = container.streams.audio[0]
            track.codec_context.thread_count = 1
            wave, copied = _wave(container, track, origin, start, end, stats=stats,
                                 max_frames=limit, peak_t=peak_t)
            if wave is not None:
                stats.update(audio_samples=len(wave), decoded_samples=copied,
                             audio_rms=float(np.sqrt(np.mean(np.square(wave)))))
                audio = (wave, _RATE)
            if audio_only:
                if wave is None or not np.any(wave):
                    stats['skip_reason'] = 'outside_audio_stream' if wave is None else 'digital_silence'
                    return None
                return {'type': 'audio', 'audio': audio}
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        spans = stats['media_windows']
        points = _points(spans, limit, peak_t)
        data, stamps = _frames(container, stream, origin, start, end, points)
        count = len(stamps)
        # 原生处理器按 ZIP 帧数 / fps 展开音频与时间占位；这里必须用取证窗
        # 的总长，不能把有限的原声补零扩到整片。EDL、审计 PTS 仍为原时间轴。
        seconds = 2 * len(spans) if len(spans) > 1 else end - start
        stats.update(pts=stamps, evidence_seconds=seconds)
        item = dict(type='video', video=data, fps=count / seconds,
                    min_frames=2, max_frames=max(2, count), num_frames=count,
                    max_pixels=262144, total_pixels=2097152)
        if audio is not None:
            item.update(type='video_audio', audio=audio)
        return item


def evidence_prompt(prompt, stats):
    if (stats.get('mode') == 'video_audio' and stats.get('media_windows')
            and stats.get('audio_samples', 0) - stats.get('decoded_samples', 0) > _RATE // 10):
        prompt = '原声只覆盖部分采样位置，缺口以静音占位。\n' + prompt
    if stats.get('sampled_windows'):
        how = '画面与原声' if stats.get('mode') == 'video_audio' else '画面'
        count = len(stats['media_windows'])
        return (f'长切片仅按先后抽取{count}个各两秒的{how}样本，时间标记为采样顺序，不是连续实录。'
                '不要推断未采样部分，也不要把采样跳变当成切镜。\n' + prompt)
    return prompt


def check_audio_budget(inputs, meta):
    if meta.get('audio_tokens', 0) > 2048 or (
            'audio_feature' in inputs and inputs['audio_feature'].numel() > 8 * 1024 * 1024):
        raise RuntimeError('本地 WeMM 音频特征或占位超出单次预算')


def prepare_inputs(processor, req, content, stats, audio_only):
    # 官方 ZIP 解码器实际给出 0..255 的 float，交给处理器只缩放一次。
    options = {}
    if stats['mode'] in ('video', 'video_audio'):
        options['videos_kwargs'] = {'do_rescale': True, 'rescale_factor': 1 / 255.0}
    inputs = processor.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=True, return_dict=True,
        return_tensors='pt', add_generation_prompt=True, enable_thinking=False, **options,
    )
    if req['video'] is not None:
        _check_metadata(inputs, stats, audio_only)
    return inputs


def _check_metadata(inputs, stats, audio_only):
    meta = inputs.media_metadata[0]
    if stats['mode'] in ('audio', 'video_audio') and (
            type(meta.get('audio_tokens')) is not int or meta['audio_tokens'] <= 0
            or 'audio_feature' not in inputs or not inputs['audio_feature'].numel()):
        raise RuntimeError('本地 WeMM 未生成音频特征，拒绝静默降级')
    check_audio_budget(inputs, meta)
    stats['audio_tokens'] = meta['audio_tokens']
    if audio_only:
        if (len(inputs.media_metadata) != 1 or meta.get('type') != 'audio'
                or not 0 < meta.get('effective_audio_tokens', 0) <= meta['audio_tokens']
                or set(inputs) != {'input_ids', 'attention_mask', 'audio_feature'}):
            raise RuntimeError('纯音频模式的有效音频 token 或输入模态不正确')
        stats.update(audio_duration=meta['duration'], effective_audio_tokens=meta['effective_audio_tokens'],
                     padding_audio_tokens=meta['padding_audio_tokens'])
    else:
        if meta['sampled_frames'] != len(stats['pts']):
            raise RuntimeError('本地 WeMM 视频帧数不匹配')
        pixels = inputs['pixel_values_videos']
        stats.update(grid=meta['grid'], pixel_range=[pixels.min().item(), pixels.max().item()])


def _check_batch_rows(rows):
    """两端共用的场景逐片协议，不接受其他阶段、任意操作或附加模型参数。"""
    fields = {'prompt', 'video', 'start', 'end', 'audio', 'audio_only', 'max_frames', 'max_new_tokens', 'peak_t'}
    if type(rows) is not list or len(rows) != 2:
        raise ValueError('本地 WeMM 批量生成只接受两条逐片请求')
    for row in rows:
        if (type(row) is not dict or set(row) != fields
                or type(row['prompt']) is not str or not row['prompt'].strip() or len(row['prompt']) > 200000
                or type(row['video']) is not str or '://' in row['video'] or not Path(row['video']).is_absolute()
                or row['audio'] is not True or row['audio_only'] is not False or row['peak_t'] is not None
                or type(row['max_frames']) is not int or row['max_frames'] != 16
                or type(row['max_new_tokens']) is not int or row['max_new_tokens'] not in (192, 256)
                or any(type(row[k]) is not float or not math.isfinite(row[k]) for k in ('start', 'end'))
                or not 0 <= row['start'] < row['end']):
            raise ValueError('本地 WeMM 批量逐片请求无效')
    a, b = rows
    if (a['video'] != b['video'] or a['max_new_tokens'] != b['max_new_tokens']
            or (a['start'], a['end']) == (b['start'], b['end'])):
        raise ValueError('本地 WeMM 批量生成需要同一视频的两个不同切片和相同的生成长度')


def _pair_image(png, prompt):
    """管道两端共用；先核对尺寸、帧数和 CRC，再实际解码像素。"""
    if type(prompt) is not str or len(prompt) > 4096 or not prompt.strip():
        raise ValueError('本地 WeMM 图片比较提示词为空或过长')
    if (type(png) is not bytes or len(png) > _PAIR_PNG_LIMIT
            or not png.endswith(b'\0\0\0\0IEND\xaeB`\x82')):
        raise ValueError('本地 WeMM 图片比较只接受小型 PNG 字节')
    from PIL import Image
    try:
        stream = io.BytesIO(png)
        with Image.open(stream, formats=['PNG']) as image:
            if image.size != (672, 544) or image.n_frames != 1 or image.is_animated:
                raise ValueError
            image.verify()
            # Pillow 校验到 IEND 后至多剩下该块的 CRC，不接收串接图片。
            if stream.read(5) not in (b'', b'\xaeB`\x82'):
                raise ValueError
        with Image.open(io.BytesIO(png), formats=['PNG']) as image:
            return image.convert('RGB')
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise ValueError('本地 WeMM 图片比较需要一张有效的 672×544 单帧 PNG') from None


def _label_ids(tokenizer):
    ids = []
    for label in ('A', 'B'):
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if (len(tokens) != 1 or type(tokens[0]) is not int or not 0 <= tokens[0] < len(tokenizer)
                or tokens[0] in tokenizer.all_special_ids or tokens[0] in ids
                or tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != label):
            raise RuntimeError('A/B 必须是两个不同且有效的单 token')
        ids.append(tokens[0])
    return ids


def _valid_pair_grid(grid):
    return (isinstance(grid, list) and len(grid) == 1 and isinstance(grid[0], list) and len(grid[0]) == 3
            and all(type(n) is int and n > 0 for n in grid[0]) and grid[0][0] == 1)
