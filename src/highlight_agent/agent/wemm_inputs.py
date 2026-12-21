"""WeMM 媒体取证、输入协议校验。解码库只在实际取证时加载。"""
import io
import math
from pathlib import Path
import zipfile

_RATE = 16000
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
    if start > 0:
        container.seek(int((origin + start) / stream.time_base), stream=stream, backward=True)
    buf, stamps = io.BytesIO(), []
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
        def emit(stamp, frame):
            if not stamps or stamp > stamps[-1]:
                zf.writestr(f'{len(stamps):05d}.jpg', _jpeg(frame))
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


def _wave(container, stream, origin, start, end):
    """按同一容器时间轴对齐，裁掉 seek 的前滚并保留音轨自身的起始延迟和空隙。"""
    import av
    import numpy as np
    if end - start > 1800:
        raise ValueError('单段音频超过 30 分钟，请先预切片')
    container.seek(int((origin + max(0, start - .5)) / stream.time_base), stream=stream, backward=True)
    resampler = av.AudioResampler(format='flt', layout='mono', rate=_RATE)
    wave = np.zeros(max(1, round((end - start) * _RATE)), dtype=np.float32)
    copied = 0

    def put(chunk):
        nonlocal copied
        if chunk.time is None:
            raise ValueError('音轨缺少时间戳，无法与画面对齐')
        pos = round((chunk.time - origin - start) * _RATE)
        lo, hi = max(0, pos), min(len(wave), pos + chunk.samples)
        if hi > lo:
            wave[lo:hi] = chunk.to_ndarray()[0, lo - pos:hi - pos]
            copied += hi - lo

    for frame in container.decode(stream):
        if frame.time is not None and frame.time - origin >= end:
            break
        for chunk in resampler.resample(frame):
            put(chunk)
    for chunk in resampler.resample(None):
        put(chunk)
    if not copied or not np.isfinite(wave).all():
        raise ValueError('有音轨但未能提取该段的有效音频，未降级为纯视频')
    return wave, copied


def _decode_media(fp, req, stats):
    import av
    import numpy as np
    # 只交给解码器已打开的文件，禁用嵌套协议（如播放列表中的外部资源）。
    with av.open(fp, options={'protocol_whitelist': 'none'}) as container:
        if not container.streams.video:
            raise ValueError('文件中没有视频轨道')
        stream = container.streams.video[0]
        origin = (container.start_time or 0) / av.time_base
        start, end = req['start'] or 0., req['end']
        duration = (container.duration or 0) / av.time_base
        if not duration and stream.duration:
            duration = float(stream.duration * stream.time_base)
        if duration:
            end = duration if end is None else min(duration, end)
        if end is None or end <= start:
            raise ValueError('片段超出视频时间范围或无法确定时长')
        stats.update(start=start, end=end, has_audio=bool(container.streams.audio))
        audio_only = req.get('audio_only', False)
        if audio_only and not container.streams.audio:
            stats['skip_reason'] = 'no_audio_stream'
            return None
        if not audio_only:
            points = _times(start, end, req['max_frames'], req['peak_t'])
            data, stamps = _frames(container, stream, origin, start, end, points)
            count = len(stamps)
            item = dict(type='video', video=data, fps=count / (end - start),
                        min_frames=2, max_frames=max(2, count), num_frames=count,
                        max_pixels=262144, total_pixels=2097152)
            stats['pts'] = stamps
        elif not req['audio']:
            raise ValueError('纯音频模式需要 audio=True')
        if req['audio'] and container.streams.audio:
            track = container.streams.audio[0]
            if audio_only and track.start_time is not None:
                first = float(track.start_time * track.time_base) - origin
                if end <= first or (track.duration and start >= first + float(track.duration * track.time_base)):
                    stats['skip_reason'] = 'outside_audio_stream'
                    return None
            wave, copied = _wave(container, track, origin, start, end)
            stats.update(audio_samples=len(wave), decoded_samples=copied,
                         audio_rms=float(np.sqrt(np.mean(np.square(wave)))))
            audio = (wave, _RATE)
            if audio_only:
                if not np.any(wave):
                    stats['skip_reason'] = 'digital_silence'
                    return None
                # 原生 audio 只接收采样数组，既不抽帧也不传容器/路径/字幕等信息。
                return {'type': 'audio', 'audio': audio}
            item.update(type='video_audio', audio=audio)
        return item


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
