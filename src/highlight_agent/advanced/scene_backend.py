"""场景选片的媒体与调用边界。选片、格式重试和 EDL 均由 scene_highlight 负责。

显式诊断模式下，calls.jsonl 中 source_pts 按 ids 分组，始终是净片秒数；stats.pts 是解码器
实际读取的时间轴（总览为独立预览的秒数）。合批仍逐条记录，顶层 elapsed_s
均摊本次调用的墙钟时间，stats 保留各行原始指标。pairs.jsonl 单独记录上下片的
净片 PTS 与 A-B 差值，不保存问题正文或图片。每次任务须使用独立 run_dir。
"""
from __future__ import annotations

from contextlib import ExitStack
from fractions import Fraction
import hashlib
from inspect import signature
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
import zipfile

from ..agent.trace import diagnostics_enabled


_BATCH = 12
_CLIP_FRAMES = 16


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('场景高光任务已取消')


def _bounds(clip):
    start, end = clip['start'], clip['end']
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
            or not 0 <= start < end):
        raise ValueError('净片切片时间无效')
    return start, end


def _pair(src, stream, origin, start, end, cancel):
    """选最接近 1/4、3/4 的有序、不同 PTS 对。VFR 也不借相邻片画面。"""
    src.seek(math.floor((origin + Fraction(start)) / stream.time_base),
             stream=stream, backward=True)
    a, b = start + (end - start) / 4, end - (end - start) / 4
    first = best = None
    cost = math.inf
    for frame in src.decode(stream):
        _check(cancel)
        if frame.pts is None or frame.is_corrupt:
            continue
        stamp = float(frame.pts * frame.time_base - origin)
        if stamp < start:
            continue
        if stamp >= end:
            break
        # 当前帧作为后帧时，只需保留之前最接近 a 的那一帧。
        if first is not None and first[0] < stamp:
            distance = abs(first[0] - a) + abs(stamp - b)
            if distance < cost:
                best, cost = (first, (stamp, frame)), distance
            if stamp >= b:
                break
        if first is None or abs(stamp - a) < abs(first[0] - a):
            first = stamp, frame
    if first is None:
        raise ValueError('切片内没有可用的带时间戳画面')
    # 只有一帧时原样重复，审计中保留两个相同 PTS，不插值、不补片外帧。
    return best or (first, first)


def make_overview(video, clips, output, *, cancel_event=None):
    """写入新的无声 2fps MP4，每片恰好占一秒。返回每片两个原始 PTS。"""
    import av

    if not 1 <= len(clips) <= _BATCH:
        raise ValueError('总览每批需要 1 至 12 个切片')
    _check(cancel_event)
    stamps = []
    with Path(video).open('rb') as fp, av.open(fp, options={'protocol_whitelist': 'none'}) as src:
        if not src.streams.video:
            raise ValueError('净片缺少视频轨道')
        stream = src.streams.video[0]
        stream.codec_context.thread_count = 2
        origin = Fraction(src.start_time or 0, av.time_base)
        with Path(output).open('xb') as dest, av.open(dest, 'w', format='mp4') as out:
            # 从像素重建，不携带文件名、字幕、元数据或其它流；避免二次有损压缩。
            preview = out.add_stream('libx264rgb', rate=2, options={'crf': '0', 'preset': 'ultrafast'})
            codec = preview.codec_context
            codec.thread_count = 2
            codec.pix_fmt = 'rgb24'
            for i, clip in enumerate(clips):
                _check(cancel_event)
                pair = _pair(src, stream, origin, *_bounds(clip), cancel_event)
                stamps.append([t for t, _ in pair])
                for j, (_, frame) in enumerate(pair):
                    scale = min(1, 1024 / max(frame.width, frame.height))
                    image = frame.to_image(width=max(1, round(frame.width * scale)),
                                           height=max(1, round(frame.height * scale)))
                    if frame.rotation:
                        image = image.rotate(frame.rotation, expand=True)
                    if i == j == 0:
                        codec.width, codec.height = image.size
                    if image.size != (codec.width, codec.height):
                        raise ValueError('净片内的画面尺寸不一致')
                    picture = av.VideoFrame.from_image(image)
                    picture.pts, picture.time_base = 2 * i + j, Fraction(1, 2)
                    out.mux(preview.encode(picture))
            out.mux(preview.encode())
    _check(cancel_event)
    return stamps


def _prompt(prompt, ids, stage, mode):
    if not ids:
        return prompt
    if stage == 1:
        if mode == 'wemm':
            order = '、'.join(f'{i}–{i + 1}秒→{idx}' for i, idx in enumerate(ids))
            return f'无声预览，每秒两帧来自同一切片。预览秒段→切片编号：{order}。\n' + prompt
        order = '、'.join(map(str, ids))
        return f'每两张图来自同一切片，按片内时间排列。各对依次对应切片编号：{order}。\n' + prompt
    media = '视频' if mode == 'wemm' else '图片（无音频）'
    return f'这是切片{ids[0]}按时间顺序采样的{media}。\n' + prompt


# 只取 worker 的媒体和运行指标，不序列化客户端、请求头、响应对象或异常正文。
_METRICS = frozenset('''start end has_audio pts audio_samples decoded_samples audio_rms audio_tokens
    source_has_audio outside_audio_stream sampled_windows media_windows evidence_seconds
    audio_window_samples audio_ranges audio_valid_bits
    grid pixel_range input_tokens output_tokens elapsed_s total_mib budget_mib allocator_fraction
    free_before_mib free_after_mib peak_allocated_mib peak_reserved_mib'''.split())
_THOUGHT_TAG = r'(?:think(?:ing)?|thoughts?|analysis|reasoning)'
# 认证赋值、密钥形状和行首的思考字段即使在描述中也不能出现。
_PRIVATE = re.compile(
    r'''(?im)(?<![a-z0-9_])(?:sk-[\w-]{12,}|bearer\s+(?:access|tokens?|secrets?|passwords?|credentials?)\b|'''
    r'''(?:authorization|authentication|auth|credentials|password|cookie|bearer|'''
    r'''(?:(?:x[_ -]?)?api|secret|private)[_ -]?key|(?:(?:access|refresh|session|api|auth|bearer)[_ -]?)?token|'''
    r'''(?:(?:client|api)[_ -]?)?secret|reasoning[_ -]?content|chain[_ -]?of[_ -]?thought)["']?\s*[:=：])'''
    rf'''|</?{_THOUGHT_TAG}\b|^[ \t>*#.-]*(?:{_THOUGHT_TAG}|cot)[*`]*\s*[:=：]''')
_AMBIGUOUS = re.compile(r'''(?i)(?<![a-z0-9_])(?:(?P<title>reasoning)(?=["']?\s*[:=：])|bearer(?=\s+\S))''')
_WORD_END = r'''(?=[\s.,;!?"'，。；：？！、”’）》】)\]]|$)'''
_PROSE = re.compile(r'\b(?:[A-Za-z]{1,20}[ \t]+){2}\Z', re.ASCII)
_SUBTITLE = re.compile(r':[ \t]+[A-Z][a-z]*[ \t]+[A-Z][a-z]+' + _WORD_END)
_DET = r'(?:an?|the|this|that|my|our|your|his|her|their)'
_NOUN = re.compile(rf'\b{_DET}(?:[ \t]+[a-z]{{1,20}}){{0,3}}[ \t]+\Z', re.I | re.ASCII)
_PREDICATE = re.compile(rf'[ \t]+(?:of[ \t]+{_DET}|is|was|has|[a-z]{{3,8}}(?:s|ed|ing))'
                        r'[ \t]+[a-z]{1,20}' + _WORD_END)
_ESCAPE = re.compile(r'\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt])')
_PRIVATE_KEYS = frozenset('''analysis think thinking thought thoughts reasoning chainofthought cot
    thoughtprocess reasoningcontent reasoningdetails reasoningtext thinkingcontent thoughtcontent
    analysiscontent apikey xapikey authorization authentication auth credentials token accesstoken
    authtoken refreshtoken apitoken sessiontoken bearer bearertoken clientsecret apisecret secret
    secretkey privatekey password'''.split())
# 不要求整段是合法 JSON：扫描围栏、截断对象以及字符串中嵌套的对象。
_FIELD = re.compile(r'''(?P<quoted>"(?:[^"\\]|\\.)*")(?P<sep>\s*[:=])?'''
                    r'''|(?:^|[,{])\s*'?(?P<bare>[\w-]+)'?\s*[:=]''', re.M)


def _metric(value):
    if isinstance(value, (list, tuple)):
        return all(_metric(v) for v in value)
    return type(value) in (int, float, bool) and math.isfinite(value)


def _audit_stats(stats):
    if not isinstance(stats, dict):
        return {}
    result = {key: stats[key] for key in _METRICS.intersection(stats) if _metric(stats[key])}
    if stats.get('mode') in ('video', 'video_audio', 'text', 'images'):
        result['mode'] = stats['mode']
    return result


def _stats(client):
    return _audit_stats(getattr(client, 'last_stats', None))


def _private_field(text):
    for match in _FIELD.finditer(text):
        key = match['bare']
        quoted = match['quoted']
        if match['sep'] or (quoted and r'\"' in quoted and '{' in quoted):
            try:
                decoded = json.loads(quoted)
            except json.JSONDecodeError:
                continue
            if not match['sep']:
                if _private_field(decoded):
                    return True
                continue
            key = decoded
        if key and re.sub(r'[\s_-]', '', key).casefold() in _PRIVATE_KEYS:
            return True
    return False


def _private_text(text):
    # 答复和回填提示共用。检查原文和转义后的文本，不修改实际传入或保存的内容。
    for depth in range(3):  # 原文、JSON 描述、描述内嵌的 JSON
        if _PRIVATE.search(text) or _private_field(text):
            return True
        for mark in _AMBIGUOUS.finditer(text):
            # 仅放行有上下文的英文副标题、带限定词且有自然后续的普通名词。
            start, end = mark.span()
            left = text[max(0, start - 96):start]
            if mark['title']:
                if mark[0].istitle() and _PROSE.search(left) and _SUBTITLE.match(text, end):
                    continue
            elif mark[0].islower() and _NOUN.search(left) and _PREDICATE.match(text, end):
                continue
            return True
        if depth == 2 or not _ESCAPE.search(text):
            break
        text = _ESCAPE.sub(lambda m: json.loads('"' + m[0] + '"'), text)
    return False


def _final(text):
    # 正常情况下两端只返回最终正文；兼容把思考标签混入正文的服务商。
    if not isinstance(text, str):
        raise TypeError('模型未返回文本')
    tag = _THOUGHT_TAG
    # 检查所有标签外的字段，避免字符串值中的闭标签截掉键名；仍只返回最后一段。
    parts = [re.split(rf'(?i)<{tag}\b', part, 1)[0] for part in re.split(rf'(?i)</{tag}\s*>', text)]
    final = parts[-1]
    if _private_text(final) or (any(parts[:-1]) and _private_text(''.join(parts))):
        raise ValueError('拒绝保存含认证或推理字段的答复')
    return final


def _validate_media(row):
    pts = row['stats'].get('pts') or []
    if row['stage'] == 1:
        if pts != [i / 2 for i in range(2 * len(row['ids']))]:
            raise RuntimeError('总览未按每片两帧送入模型')
    else:
        row['source_pts'] = [pts]
        if row['mode'] == 'wemm':
            from ..agent.wemm_inputs import evidence_prompt
            row['prompt'] = evidence_prompt(row['prompt'], row['stats'])
        start, end = row['ranges'][0]
        if (not isinstance(pts, list) or not 4 <= len(pts) <= _CLIP_FRAMES
                or not all(type(t) in (int, float) and start <= t < end for t in pts)
                or pts != sorted(set(pts))):
            raise RuntimeError('未取得 4 至 16 个按时间排列的片内画面')
        samples = row['stats'].get('decoded_samples')
        if (row['mode'] == 'wemm' and row['stats'].get('has_audio')
                and (type(samples) is not int or samples <= 0)):
            raise RuntimeError('原片有音轨但未取得片内声音')


def _is_highlight_agent(client):
    # 真正的实例已加载 core；不能为识别普通桩而导入应用配置。
    agent_type = getattr(sys.modules.get(f'{__package__.rpartition(".")[0]}.agent.core'), 'HighlightAgent', None)
    return isinstance(agent_type, type) and issubclass(type(client), agent_type)


def _vision_content(prompt, images, cancel):
    import base64

    content = [{'type': 'text', 'text': prompt}]
    for path in images:
        _check(cancel)
        data = base64.b64encode(Path(path).read_bytes()).decode('ascii')
        content.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{data}'}})
    return content


class CloudBindingError(RuntimeError):
    """仅用于提示点击时配置不完整，不包含请求或响应。"""


class BoundSceneCloud:
    """GUI 每次点击独占一个快照。缺失配置也冻结，不可晚些时候借用另一页的账号。"""
    def __init__(self, provider, model, *, api_key=None):
        from .clip_assessment import AssessmentError, _cloud_settings

        self._model = model
        try:
            self._settings = _cloud_settings(provider, model, api_key=api_key)
        except AssessmentError:
            self._settings = None

    def connect(self, stack, cancel):
        # 仅真实分析才需要凭据和连接池；在任何采样或问答前失败关闭。
        if self._settings is None:
            raise CloudBindingError('请在「设置 → 高级处理」检查云服务商、模型和 API Key，输入密钥后按回车。')
        import httpx

        self._cancel = cancel
        self._http = stack.enter_context(httpx.Client(trust_env=False, follow_redirects=False, timeout=90.))

    def _chat_text(self, prompt, *, tag, max_tokens):
        return self._complete(prompt, max_tokens)

    def _chat_vision(self, prompt, images, *, tag, max_tokens):
        return self._complete(_vision_content(prompt, images, self._cancel), max_tokens)

    def _complete(self, content, max_tokens):
        from .clip_assessment import _check_cloud_answer

        url, key = self._settings
        _check(self._cancel)
        # 固定 OpenAI 兼容协议，无 SDK 环境请求头、备用文本账号或重定向。
        response = self._http.post(url.rstrip('/') + '/chat/completions',
                                   headers={'Authorization': 'Bearer ' + key},
                                   json={'model': self._model, 'max_tokens': max_tokens,
                                         'messages': [{'role': 'user', 'content': content}]})
        if not response.is_success:
            raise RuntimeError('云端请求失败')
        answer = response.json()['choices'][0]['message']['content']
        _check_cloud_answer(answer, key)
        return '' if answer is None else answer


class _SceneCloud:
    """只复用客户端和选模；正文先过 _final，空答由场景引擎决定是否重问。"""
    def __init__(self, root, cancel, agent=None):
        if agent is None:
            from ..agent.core import HighlightAgent
            agent = HighlightAgent(run_id=root.name, runs_dir=str(root.parent), cancel_event=cancel)

        self.agent = agent
        self.cancel = cancel

    def _once(self, client, model, content, max_tokens):
        client = client.with_options(max_retries=0)
        _check(self.cancel)
        response = client.chat.completions.create(
            model=model, max_tokens=max_tokens, messages=[{'role': 'user', 'content': content}])
        from ..agent.tools import checked_reply
        return checked_reply(client, response)

    def _chat_text(self, prompt, *, tag, max_tokens):
        from ..agent.core import cheap_available, get_cheap_model, get_model

        if cheap_available():
            return self._once(self.agent.cheap_client, get_cheap_model(), prompt, max_tokens)
        return self._once(self.agent.client, get_model(), prompt, max_tokens)

    def _chat_vision(self, prompt, images, *, tag, max_tokens):
        from ..agent.core import get_model

        content = _vision_content(prompt, images, self.cancel)
        return self._once(self.agent.client, get_model(), content, max_tokens)


def _cloud_images(request, row, folder, cancel):
    # 直接复用 worker 的纯 CPU 媒体函数：相同时间对、同一边界、旋转和 JPEG。
    # 不进入 _load/_ask，不导入模型，不把音频或源文件传给多图接口。
    from ..agent.wemm_worker import _media

    data = _media(dict(request, audio=False), row['stats'])
    row['stats']['mode'] = 'images'
    _validate_media(row)
    images = []
    with zipfile.ZipFile(io.BytesIO(data['video'])) as archive:
        for i, entry in enumerate(archive.infolist()):
            _check(cancel)
            path = folder / f'{i:03d}.jpg'
            path.write_bytes(archive.read(entry))
            images.append(str(path))
    if len(images) != len(row['stats']['pts']):
        raise RuntimeError('多图数量与采样记录不符')
    return images


def _invoke(client, video, selected, row, folder, tag, cancel):
    mode, stage = row['mode'], row['stage']
    prompt, tokens = row['prompt'], row['max_new_tokens']
    request = dict(video=None, audio=False)
    if selected and stage == 1:
        preview = folder / 'preview.mp4'
        row['source_pts'] = make_overview(video, selected, preview, cancel_event=cancel)
        request.update(video=str(preview), start=0., end=float(len(selected)),
                       max_frames=2 * len(selected), peak_t=None)
    elif selected:
        start, end = row['ranges'][0]
        request.update(video=str(video), start=start, end=end, audio=mode == 'wemm',
                       max_frames=_CLIP_FRAMES, peak_t=None)
    _check(cancel)
    if mode == 'wemm':
        raw = client.ask(prompt, **request, max_new_tokens=tokens)
        row['stats'] = _stats(client)
    else:
        if selected:
            from ..agent.wemm_inputs import evidence_prompt
            images = _cloud_images(request, row, folder, cancel)
            row['prompt'] = prompt = evidence_prompt(prompt, row['stats'])
            _check(cancel)
            raw = client._chat_vision(prompt, images, tag=tag, max_tokens=tokens)
        else:
            row['stats']['mode'] = 'text'
            raw = client._chat_text(prompt, tag=tag, max_tokens=tokens)
        row['stats'] = {**_stats(client), **row['stats']}
    row['answer'] = _final(raw)
    if mode == 'wemm' and selected:
        _validate_media(row)
    _check(cancel)
    return row['answer']


def _batch_method(client):
    # 与 compare_pair 一样，不向动态属性代理索取一个并不存在的能力。
    if 'ask_batch' not in dir(client):
        return None
    method = getattr(client, 'ask_batch', None)
    if not callable(method):
        return None
    info = getattr(client, 'info', None)
    if (not isinstance(info, dict) or info.get('device') != 'cuda:0'
            or info.get('dtype') != 'torch.bfloat16'):
        return None
    return method


def _invoke_batch(method, video, rows, cancel):
    requests = []
    for row in rows:
        start, end = row['ranges'][0]
        requests.append(dict(prompt=row['prompt'], video=str(video), start=float(start), end=float(end),
                             audio=True, audio_only=False, max_frames=_CLIP_FRAMES,
                             max_new_tokens=row['max_new_tokens'], peak_t=None))
    _check(cancel)
    replies = method(requests)
    _check(cancel)
    if replies is None:
        return None
    if type(replies) is not list or len(replies) != 2:
        raise RuntimeError('WeMM 批量答复数量无效')
    # 两行均经校验才交付正文。不能借用 last_stats 或按收到的顺序猜测错位的行。
    for index, (row, reply) in enumerate(zip(rows, replies, strict=True)):
        if (type(reply) is not dict or set(reply) != {'text', 'stats'}
                or type(reply['text']) is not str or type(reply['stats']) is not dict):
            raise RuntimeError('WeMM 批量答复格式无效')
        stats = reply['stats']
        if (type(stats.get('batch_size')) is not int or stats['batch_size'] != 2
                or type(stats.get('batch_index')) is not int or stats['batch_index'] != index):
            raise RuntimeError('WeMM 批量答复行号或数量无效')
        # 只从当前已核验的批次写入批量标记，不接受逐条调用残留的标记。
        row['stats'] = dict(_audit_stats(stats), batch_size=stats['batch_size'], batch_index=stats['batch_index'])
        _validate_media(row)
    answers = [_final(reply['text']) for reply in replies]
    _check(cancel)
    for row, answer in zip(rows, answers, strict=True):
        row['answer'] = answer
    return answers


def _pair_stats(client):
    from ..agent.wemm_worker import _valid_pair_grid

    stats = getattr(client, 'last_stats', None)
    if not isinstance(stats, dict) or stats.get('mode') != 'image_pair':
        raise RuntimeError('WeMM 未确认片对图比较模式')
    result = {'mode': 'image_pair'}
    if _valid_pair_grid(stats.get('grid')):
        result['grid'] = [list(stats['grid'][0])]
    for key in ('input_tokens', 'output_tokens', 'elapsed_s', 'budget_mib',
                'peak_allocated_mib', 'peak_reserved_mib'):
        value = stats.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            result[key] = value
    return result


class _PairCallback:
    """与 ask 共用一个已进入的运行时；不重试比较，不把图片或原始响应写入日志。"""

    def __init__(self, client, panels, log):
        from .scene_anchor import DecisionTrace
        self.trace = DecisionTrace()
        self.client, self.panels, self.log = client, panels, log
        self.index = 0
        self.supplement = False
        self.failed = False

    def __call__(self, top_idx, bottom_idx, prompt, phase):
        if self.failed:
            raise RuntimeError('片对比较已失败，不能继续')
        self.failed = True  # 包括审计写入失败，不能由上层捕获后继续提交。
        self.index += 1
        row = dict(index=self.index, phase=None, ids=[], source_pts=[],
                   question_sha=None, margin=None, stats={})
        try:
            if type(phase) is not str or phase not in ('rank', 'tiebreak', 'supplement'):
                raise ValueError('片对比较阶段无效')
            row['phase'] = phase
            ids = [top_idx, bottom_idx]
            if any(type(idx) is not int or idx not in self.panels.ranges for idx in ids) or top_idx == bottom_idx:
                raise ValueError('必须比较两个不同的预处理原片号')
            row['ids'] = ids
            if (type(prompt) is not str or not 0 < len(prompt) <= 4096 or not prompt.strip()
                    or '\x00' in prompt or _private_text(prompt)):
                raise ValueError('片对比较提示词无效')
            row['question_sha'] = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
            if self.supplement and phase != 'supplement':
                raise ValueError('已进入补片比较，禁止重新比选主片')
            self.supplement = phase == 'supplement'
            png, row['source_pts'] = self.panels.render(ids)
            margin = self.client.compare_pair(png, prompt)
            self.panels.check()
            if type(margin) is not float or not math.isfinite(margin):
                raise ValueError('片对比较需要有限浮点差值')
            row['stats'] = _pair_stats(self.client)
            row['margin'] = margin
            self.trace.record(phase, top_idx, bottom_idx, prompt, margin)
        except BaseException as exc:
            row['error'] = type(exc).__name__
            raise
        finally:
            if self.log is not None:
                self.log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                self.log.flush()
        self.failed = False
        return margin


def _resolve_scene_client(stack, mode, runtime, cloud, video, ranges, root, cancel_event, run_scene, diagnostics):
    compare = None
    if mode == 'wemm':
        from .scene_pairs import PairPanels

        panels = PairPanels(video, ranges, lambda: _check(cancel_event))
        client = runtime
        if client is None:
            from ..agent.wemm_runtime import WeMMRuntime
            owner = WeMMRuntime(root, cancel_event=cancel_event)
            client = stack.enter_context(owner)
        # 只认显式提供的方法，不能让动态属性代理凭空生成一个比较接口。
        if 'compare_pair' in dir(client) and callable(client.compare_pair):
            pair_log = None
            if diagnostics:
                pair_log = stack.enter_context((root / 'pairs.jsonl').open('x', encoding='utf-8'))
            stack.callback(panels.clear)
            compare = _PairCallback(client, panels, pair_log)
        elif runtime is None and (client is owner or 'compare' in signature(run_scene).parameters):
            # 生产运行时返回自身。仅旧引擎搭配上下文注入的独立旧客户端可沿用旧协议。
            raise RuntimeError('WeMM 运行时缺少 compare_pair 片对比较能力')
    else:
        client = cloud
        if isinstance(client, BoundSceneCloud):
            client.connect(stack, cancel_event)
        elif client is None or _is_highlight_agent(client):
            client = _SceneCloud(root, cancel_event, client)
    return client, compare


def _run_logged_scene(clips, by_id, video, root, client, compare, log, mode, wemm_batch, options, run_scene):
    cancel_event = options['cancel_event']
    if compare is not None:
        options['compare'] = compare
    count = 0
    failed = sampled = False
    recent = {}
    batch_method = _batch_method(client) if mode == 'wemm' and wemm_batch is True else None

    def request_row(prompt, ids, stage, max_new_tokens):
        if compare is not None and compare.failed:
            raise RuntimeError('片对比较已失败，不能继续')
        if (type(stage) is not int or stage not in (1, 2, 3)
                or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 2048
                or not isinstance(prompt, str) or not prompt.strip() or _private_text(prompt)
                or any(type(i) is not int or i not in by_id for i in ids)
                or len(set(ids)) != len(ids) or len(ids) > _BATCH
                or (stage == 2 and len(ids) != 1) or (stage == 3 and ids)):
            raise ValueError('无效的场景模型请求')
        return dict(mode=mode, stage=stage, ids=list(ids), ranges=[_bounds(by_id[i]) for i in ids],
                    prompt=_prompt(prompt, ids, stage, mode), max_new_tokens=max_new_tokens,
                    source_pts=[], answer='', stats={})

    def verify_evidence(row):
        nonlocal sampled
        if row['stage'] != 2:
            return
        idx, = row['ids']
        stats = row['stats']
        sampled = sampled or stats.get('sampled_windows') is True
        # 每次只交错处理同一对片。包括合批预检后转逐条、单独补问和缓存未命中。
        fingerprint = tuple(stats.get(k) for k in ('pts', 'media_windows', 'has_audio', 'audio_window_samples',
                                                    'audio_ranges', 'audio_valid_bits', 'audio_rms'))
        if idx in recent and recent[idx] != fingerprint:
            raise RuntimeError('同一切片两次问答的媒体证据不一致，保留原轨道')
        if idx not in recent and len(recent) == 2:
            del recent[next(iter(recent))]
        recent[idx] = fingerprint

    def invoke(rows):
        nonlocal count, failed
        started = time.monotonic()
        declined = False
        try:
            _check(cancel_event)
            if len(rows) == 2:
                answers = _invoke_batch(batch_method, video, rows, cancel_event)
                declined = answers is None
                if not declined:
                    for row in rows:
                        verify_evidence(row)
                return answers
            row, = rows
            selected = [by_id[i] for i in row['ids']]
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                answer = _invoke(client, video, selected, row, Path(tmp),
                                 f"scene_{row['stage']}_{count+1:04d}", cancel_event)
            verify_evidence(row)
            return answer
        except BaseException as exc:
            failed = True
            for row in rows:
                row['error'] = type(exc).__name__
            raise
        finally:
            if not declined:  # 预检未执行推理；随后两次逐条调用各自记账。
                count += len(rows)
                if log is not None:
                    elapsed = (time.monotonic() - started) / len(rows)
                    for row in rows:
                        row['elapsed_s'] = elapsed
                        log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    log.flush()

    def ask(prompt, *, ids, stage, max_new_tokens):
        return invoke([request_row(prompt, ids, stage, max_new_tokens)])

    def ask_batch(prompts, *, ids, max_new_tokens):
        if (len(prompts) != 2 or len(ids) != 2 or ids[0] == ids[1]
                or max_new_tokens not in (192, 256)):
            raise ValueError('仅支持两个不同原片的同阶段观察或匹配')
        return invoke([request_row(prompt, [idx], 2, max_new_tokens)
                       for prompt, idx in zip(prompts, ids, strict=True)])

    if batch_method is not None:
        options['ask_batch'] = ask_batch

    result = run_scene(clips, ask, **options)
    if failed or (compare is not None and compare.failed):
        raise RuntimeError('存在失败的场景模型调用，不能提交结果')
    if sampled:
        note = '画面及可用原声' if mode == 'wemm' else '画面'
        result.setdefault('warnings', []).append(f'长切片按分散时间窗抽取{note}，未连续分析整段，保留原剪点。')
    return result


def analyze(video, clips, *, mode, run_dir, seams=(), cancel_event=None, progress=None,
            runtime=None, cloud=None, wemm_batch=True, on_verified=None, wemm_selection='original'):
    """同一 run_scene，单次任务独占一个运行时。注入的已进入运行时由调用方关闭。"""
    if mode not in ('wemm', 'cloud'):
        raise ValueError('场景选片模式必须是 wemm 或 cloud')
    if mode == 'wemm' and wemm_selection not in ('original', 'extended'):
        raise ValueError('WeMM 选片版本无效')
    _check(cancel_event)
    video = Path(video).resolve(strict=True)
    if not video.is_file() or not clips:
        raise ValueError('场景选片需要本地净片和预处理切片')
    by_id, ranges = {}, {}
    for clip in clips:
        idx = clip['idx']
        if type(idx) is not int or idx < 1 or idx in by_id:
            raise ValueError('切片编号无效或重复')
        ranges[idx] = _bounds(clip)
        by_id[idx] = clip
    from .scene_highlight import run_scene

    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'result.json'
    diagnostics = diagnostics_enabled()
    if output.exists() or (root / 'calls.jsonl').exists():
        raise FileExistsError('请为本次场景分析指定独立输出目录')
    options = dict(seams=seams, progress=progress, cancel_event=cancel_event)
    with ExitStack() as stack:
        log = stack.enter_context((root / 'calls.jsonl').open('x', encoding='utf-8')) if diagnostics else None
        client, compare = _resolve_scene_client(
            stack, mode, runtime, cloud, video, ranges, root, cancel_event, run_scene, diagnostics)
        if mode == 'wemm' and wemm_selection == 'extended':
            if compare is None:
                raise RuntimeError('扩展版需要 WeMM 片对比较能力')
            options['wemm_selection'] = wemm_selection
        evidence_bounds = ranges.copy()
        evidence_clips = [dict(idx=c['idx'], start=c['start'], end=c['end'], physical=dict(c['physical']))
                          for c in clips] if compare is not None else None
        evidence_seams = tuple(seams)
        result = _run_logged_scene(clips, by_id, video, root, client, compare, log, mode, wemm_batch, options, run_scene)
    _check(cancel_event)
    if mode == 'wemm' and compare is not None:
        # 仅实际启用片对比较的本地会话需要决选证据；显式旧客户端没有比较器。
        from .scene_anchor import receipt_for, validate_selection
        validate_selection(result, evidence_bounds, evidence_seams, wemm_selection=wemm_selection)
        compare.trace.verify(result)
        if any(row['physical'] != {k: clip['physical'][k] for k in ('blur', 'motion', 'shake')}
               for row, clip in zip(result['reviews'], evidence_clips, strict=True)):
            raise ValueError('分析结果与输入物理标签不一致')
        verified = receipt_for(result, evidence_clips, evidence_seams)
    with ExitStack() as stack:
        if diagnostics:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=root))
            pending = Path(tmp) / output.name
            pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
        _check(cancel_event)
        if compare is not None:
            compare.panels.check()
        if diagnostics:
            pending.replace(output)
    if compare is not None and on_verified is not None:
        on_verified(verified)
    return result
