"""路线 F：一个任务一个 WeMM 会话。仅复用 E 的测量、标签和事件协议。

不要调用基类 run、叙事或渲染：分别会启动云 ASR、访问第二供应商、按 GOP 快切。
模型按全片证据选连续看点，自动时可在窗内定入出点；程序校验边界、空档与手动预算。
"""
import json
import math
import os
import re
import shutil
import time
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

from ..preprocessing import motion as M
from . import shot_tags as ST
from ..agent import tools as T
from ..agent.config import RUNS_DIR
from ..agent.core import MAX_SEGMENTS
from ..agent.memory import save_params
from .pipeline_motion import MotionAgent
from ..agent.trace import diagnostics_enabled
from ..agent.wemm_decisions import (
    _PARTS, _SCENES, _observation, _quotation, _reply, _tag_prompt, _window,
    ReviewReply, StoryReply, parse_tags, review_prompt, story_prompt,
    _NO_TRANSCRIPT, _PHASES, _events, _number, _plan, _review, _score, _text,
)
from ..agent.wemm_segments import (
    _MAX_WINDOW, _audible, _black_intervals, _dialogue, _focus_story, _probe,
    _rank, _segments, _usable,
)

_MAX_REVIEW = 16
_MAX_FRAMES = 12
_MAX_PROMPT = 3600
_MAX_TOKENS = 512
_MODEL = 'tencent/WeMM-Video-2B'
_MEMORY_ERROR = re.compile(r'out of memory|\boom\b|显存.{0,12}(?:不足|预算|耗尽|不够)|内存不足', re.IGNORECASE)


class WeMMAgent(MotionAgent):
    _PROG_PRIOR: ClassVar[dict] = {'segments': 3., 'loading': 70., 'director': 8., 'narrative': 6., 'reviewer': 4.,
                   'editor': .1, 'render': 5.}
    _PROG_NAMES: ClassVar[dict] = {**MotionAgent._PROG_NAMES, 'segments': '载入分段与运动证据',
                   'loading': '排队或加载 WeMM 本地模型'}

    def __init__(self, auto=False, run_id=None, runs_dir=RUNS_DIR, cancel_event=None):
        # 原基类秒级目录可能撞名。先独占创建，永不复写旧任务、软链接或用户输入。
        run_id = run_id or time.strftime('%Y%m%d_%H%M%S') + '_wemm_' + uuid4().hex[:10]
        if not re.fullmatch(r'[\w-]+', run_id):
            raise ValueError('无效的任务编号')
        (Path(runs_dir) / run_id).mkdir(parents=True, exist_ok=False)
        super().__init__(auto, run_id, runs_dir, cancel_event)

    def _offline_only(self, *args, **kwargs):
        raise RuntimeError('WeMM 本地模式禁止调用在线模型或 ASR')

    client = cheap_client = property(_offline_only)
    _chat_text = _chat_vision = _start_asr = _offline_only
    _role_director = _role_narrative = _role_reviewer = _role_editor = _offline_only

    def _runtime(self):
        from ..agent.wemm_runtime import WeMMRuntime
        return WeMMRuntime(self.run_dir, cancel_event=self._cancel)

    def _check(self):
        if self._cancel is not None and self._cancel.is_set():
            raise RuntimeError('项目已关闭，任务取消')

    def _note(self, text):
        return self._emit({'type': 'status', 'state': self.state, 'run_id': self.run_id, 'message': text})

    def _local_targets(self, target_clips, target_duration):
        # 总开关兼容旧调用：连残留值的类型也不检查。关闭时只转换用户指定的维度。
        if self.auto:
            return None, None
        count = None if target_clips is None else int(target_clips)
        budget = None if target_duration is None else float(target_duration)
        if (count is not None and count < 1) or (budget is not None and not 0 < budget < math.inf):
            raise ValueError('目标片段数和时长必须为正数')
        return count, budget

    @property
    def _event_selection(self):
        """任一目标留空就按模型事件选片；是否等待确认仍只看 self.auto。"""
        params = self.ctx['params']
        return params['target_clips'] is None or params['target_duration'] is None

    def _prepare_windows(self):
        c = self.ctx
        black = _black_intervals(c['render_video'], c['segments'], c['probe'], self._check)
        c['black_intervals'] = black
        c['usable'] = _usable(c['segments'], black, c['probe']['fps'])
        c['loss'] = {i: 1 - (s['end'] - s['start']) / (c['segments'][i]['end'] - c['segments'][i]['start'])
                     for i, s in c['usable'].items()}
        if not c['usable']:
            raise ValueError('所选片段只剩持续黑场或碎帧，不写入剪辑轨')

    def _load_motion(self):
        c = self.ctx
        c.update(motion_samples=[], _ev_cache={}, seg_tags={}, seg_descs={}, speech={}, intensity={})
        try:
            if c['motion_path']:
                with open(c['motion_path'], encoding='utf-8') as f:
                    c['motion_samples'] = [M.Motion(**r) for r in json.load(f)]
            else:
                samples = M.analyze(c['render_video'], cancel=self._cancel)['samples']
                c['motion_samples'] = samples
                if diagnostics_enabled():
                    c['motion_path'] = os.path.join(self.run_dir, 'motion.json')
                    with open(c['motion_path'], 'x', encoding='utf-8') as f:
                        json.dump([m.to_dict() for m in samples], f)
        except (OSError, TypeError, ValueError, RuntimeError, KeyError, ImportError):
            self._check()
            yield self._note('运动测量不可用，降级为本地音视频证据')

    def _ask(self, runtime, tag, prompt, parse, seg=None, *, frames=12, tokens=160,
             audio_only=False, correction='只输出符合要求的完整JSON对象。'):
        """仅重试局部格式错误。运行时故障、取消、显存不足等直接向外传播。"""
        kwargs = {'video': None, 'audio': False, 'max_new_tokens': min(tokens, _MAX_TOKENS)}
        if seg is not None:
            if seg['end'] - seg['start'] > _MAX_WINDOW + 1e-8:
                raise ValueError('片段超出单次音视频预算')
            kwargs.update(video=self.ctx['render_video'], start=seg['start'], end=seg['end'])
            if audio_only:
                kwargs.update(audio=True, audio_only=True, max_new_tokens=min(tokens, 96))
            else:
                peak = (self._evidence(seg) or {}).get('peak_t')
                if peak is not None and not seg['start'] <= peak < seg['end']:
                    peak = None
                kwargs.update(peak_t=peak, max_frames=min(frames, _MAX_FRAMES))
        for attempt in (1, 2):
            self._check()
            if len(prompt) > _MAX_PROMPT:
                raise ValueError('叙事上下文超过本地预算')
            # 同步逐次问答。设备回退由运行时统一处理，本层不针对硬件错误重放请求。
            raw = runtime.ask(prompt, **kwargs)
            self._check()
            if (isinstance(raw, str) and _MEMORY_ERROR.search(raw) and
                    ('{' not in raw or '"error"' in raw)):
                raise MemoryError('显存预算不足')
            self._dump_llm(f'{tag}_{attempt}', prompt, raw, model=_MODEL)
            try:
                return parse(raw if audio_only else _reply(raw))
            except (ValueError, TypeError, KeyError, AttributeError):
                if attempt == 1:
                    prompt += '\n上次结果格式或取值有误。' + correction
                    yield self._note(f'{tag} 结果无效，仅重试本步')
        yield self._note(f'{tag} 两次未通过完整校验，仅保留有效证据')
        return None

    def _describe(self, runtime):
        c = self.ctx
        for seg in c['segments']:
            self._check()
            i = seg['idx']
            if i not in c['usable']:
                yield self._prog_unit('director')
                continue
            seg = c['usable'][i]
            prompt = ('按时间顺序看视频。只输出JSON对象，必须有三个英文键：\n'
                      'desc：30字写可见的主体细节、动作峰值与前后变化。区分主体动作和找构图、对焦、晃动。字卡黑场只说占比。\n'
                      f'scene_type：{_SCENES}只写类别名。\nintensity：事件变化或信息强度，1到10的整数。')
            obs = yield from self._ask(runtime, f'01_observe_{i:03}', prompt, _observation,
                                       seg, tokens=160)
            if obs is not None:
                yield from self._describe_window(runtime, i, seg, obs)
            yield self._prog_unit('director')
        if not c['seg_descs']:
            raise RuntimeError('WeMM 未能有效描述任何片段，不写入剪辑轨')

    def _describe_window(self, runtime, i, seg, obs):
        c = self.ctx
        desc, scene, strength = obs
        c['seg_descs'][i], c['intensity'][i] = desc, strength
        if strength is None:
            yield self._note(f'#{i} 有画面描述但无强度，保留观察，不补造分数')
        if scene == '人物':
            # 只用客观描述再判拍摄目的，不提示上一轮分类，不再次压入视频。
            question = ('判断这段记录的拍摄目的。' + _SCENES +
                        '\n仅输出一个JSON对象，键为scene_type，值为类别名。记录：' + desc)
            checked = yield from self._ask(
                runtime, f'01_focus_{i:03}', question,
                lambda d: ST.canonical_tag('scene_type', d['scene_type'], ST.SCENE_TYPE[2]), tokens=32)
            scene = checked or scene
        tags = yield from self._ask(runtime, f'01_tags_{i:03}', _tag_prompt(scene),
                                    lambda data: parse_tags(data, scene), seg, frames=8, tokens=144)
        c['seg_tags'][i] = tags or {'scene_type': scene}
        self._check()
        audio = _audible(c['render_video'], seg) if c['probe']['has_audio'] else 0
        if audio:
            # 传原始同段波形，提示中不能包含视觉描述、字幕、时间或候选台词。
            request = '只转写听清的说话原文，保留原语言，不翻译。没有清晰说话声（如只有音乐、音效或噪声）只输出 NONE。'
            quote = yield from self._ask(runtime, f'01_audio_{i:03}', request, _quotation,
                                         seg, audio_only=True, tokens=96)
            # 嘈杂环境里可能有似是而非的台词。非人物段只收具备前景证据的转写。
            if quote and (scene == '人物' or audio == 2):
                c['speech'][i] = quote
        if scene == '人物' and i not in c['speech']:
            c['seg_tags'][i]['speech_role'] = '无发言'

    def _story_lines(self, valid, speakers):
        c = self.ctx
        # 保留每个时段的摘要，不是把长片拼成一条长音视频输入或截掉末尾。
        lines = []
        limit = min(110, 3000 // len(valid) - 30)
        for i in sorted(valid):
            tags = c['seg_tags'][i]
            motion = self._evidence(c['usable'][i]) or {}
            width = limit // 2 if i in c['speech'] else limit
            gap = bool(lines) and (i - 1 not in valid or c['usable'][i - 1]['end'] != c['usable'][i]['start'])
            line = (f"{i}|{'断开|' if gap else ''}{c['seg_descs'][i][:width]}|{tags['scene_type']}"
                    f"|{tags.get('shot_size', '')}|{tags.get('visual_quality', '')}")
            if motion:
                line += '|运镜' + M.STATE_LABELS[motion['state']]
            if i in c['speech']:
                line += ('|原话:' if i in speakers else '|背景音参考:') + c['speech'][i][:width]
            lines.append(line)
        return lines

    def _story(self, runtime):
        c = self.ctx
        by_event = self._event_selection
        valid = set(c['seg_descs'])
        speakers = {i for i in c['speech'] if c['seg_tags'][i].get('scene_type') == '人物'}
        c['_speech_role_candidates'] = speakers
        lines = self._story_lines(valid, speakers)
        prompt, correction = story_prompt(valid, by_event)
        reply = StoryReply(valid, c['usable'], by_event)
        story = yield from self._ask(runtime, '02_story', prompt + '\n'.join(lines), reply.parse,
                                     tokens=96 + 9 * len(valid), correction=correction)
        veto, starts = reply.veto, reply.starts
        c['story_fallback'] = story is None
        if story is None:
            if by_event:
                raise RuntimeError('全片选片没有有效的连续事件范围，不回填未选窗口，不写入剪辑轨')
            yield self._note('叙事回退：排除明确过渡，仅凭有效观察和信息强度送本地复核')
            story = {'arc': {'filler': sorted(veto)}, 'picks': sorted(valid - veto), 'filler': sorted(veto), 'summary': ''}
        elif veto.intersection(story['picks']):
            yield self._note('两次全片判断有冲突，排除已明确否决的窗口')
            veto.update(story['filler'])
            story['picks'] = sorted(set(story['picks']) - veto)
            story['filler'] = story['arc']['filler'] = sorted(veto)
            for part in _PARTS:
                story['arc'][part] = sorted(set(story['arc'][part]) - veto)
        yield from self._record_story(story, starts, by_event)
        yield from self._speech_roles(runtime, story, speakers)
        yield from self._review_candidates(story, by_event)

    def _record_story(self, story, starts, by_event):
        c = self.ctx
        if by_event and c.get('motion_samples'):
            c['focus_excluded'] = _focus_story(c, story, starts)
            if c['focus_excluded']:
                yield self._note(f"连续动作与逐段观察一致，缩小事件范围，去掉 {len(c['focus_excluded'])} 个外围窗口。")
            for i, edge in c.get('focus_edges', {}).items():
                narrower = {**c['usable'][i], **edge}
                if (narrower['end'] - narrower['start']) * c['probe']['fps'] >= 1:
                    c['usable'][i] = narrower
                    c['_ev_cache'].clear()
                    yield self._note(f'#{i} 动作方向在视角突变后改变，仅复核连续部分。')
        c['narrative'] = story
        c['parts'] = {i: k for k in _PARTS for i in story['arc'].get(k, []) if i in story['picks']}
        c['event_starts'] = starts
        c['joined'] = {i for i in c['parts'] if i not in starts and c['parts'].get(i - 1) == c['parts'][i]
                       and c['usable'][i - 1]['end'] == c['usable'][i]['start']}

    def _speech_roles(self, runtime, story, speakers):
        c = self.ctx
        # 发言作用与阶段分类分开。只使用纯音频已确认的人物发言，序号逐一校验。
        ordered = sorted(speakers)
        for start in range(0, len(ordered), 8):
            batch = ordered[start:start + 8]
            request = (f"主线：{story['summary']}。仅按原话判断发言作用。只输出JSON对象，"
                       '每个编号作键，值只能是关键信息、情绪表达、过渡之一，不抄原话。\n' +
                       '\n'.join(f"{i}|{c['speech'][i]}" for i in batch))

            def parse_roles(data, batch=batch):
                if set(data) != {str(i) for i in batch} or not all(
                        x in ('关键信息', '情绪表达', '过渡') for x in data.values()):
                    raise ValueError('发言编号或分类错误')
                return data

            roles = yield from self._ask(runtime, f'02_speech_{start:03}', request, parse_roles, tokens=144)
            if roles:
                self._narrative_extra({'speech_roles': roles})

    def _review_candidates(self, story, by_event):
        c = self.ctx
        candidates = [{**c['usable'][i], 'total': c['intensity'][i], 'loss': c['loss'][i],
                       'boundary': by_event and (i not in c['joined'] or i + 1 not in c['joined'])}
                      for i in story['picks']]
        rows = _rank(candidates, c['review_cap'], c['parts'], None if by_event else _dialogue(c))
        # 复核上限是显存/调用保护，不是成片上限。只有完整全片决策才可直接采用未复核窗口。
        c['direct_picks'] = []
        if by_event and not c['story_fallback'] and len(rows) < len(candidates):
            c['direct_picks'] = sorted(set(story['picks']) - {r['idx'] for r in rows})
            yield self._note(f"复核 {len(rows)} 窗，另 {len(c['direct_picks'])} 窗按全片模型选择保留，不补造复核分")
        c['director'] = {'summary': story['summary'], 'picks': [{'idx': r['idx'], 'reason': c['seg_descs'][r['idx']]}
                                                            for r in rows]}
        if not rows:
            raise RuntimeError('全片均判断为过渡，没有可用高光，不写入剪辑轨')
        if story['summary']:
            yield self._emit({'type': 'thought', 'role': 'WeMM · 全片看点', 'text': story['summary']})

    def _review_context(self, i, seg, tags, by_event):
        c = self.ctx
        ev = self._evidence(seg)
        context = f"全片看点：{c['director']['summary']}。" if c['director']['summary'] else ''
        left, right = i in c['joined'], i + 1 in c['joined']
        if by_event:
            context += f"本段观察：{c['seg_descs'][i]}。"
        if (not by_event or left) and i - 1 in c['seg_descs'] and c['usable'][i - 1]['end'] == seg['start']:
            context += f"上段：{c['seg_descs'][i - 1][:36]}。"
        if (not by_event or right) and i + 1 in c['seg_descs'] and seg['end'] == c['usable'][i + 1]['start']:
            context += f"下段：{c['seg_descs'][i + 1][:36]}。"
        if ev:
            context += '本段运镜：' + M.STATE_LABELS[ev['state']] + '。'
        spoken = i in c['speech'] and tags.get('scene_type') == '人物'
        if spoken:
            context += f"本段原话：{c['speech'][i]}。"
        return context, left, right, spoken

    def _reviews(self, runtime):
        c = self.ctx
        by_event = self._event_selection
        c.update(reviews=[], scores=[])
        for pick in c['director']['picks']:
            i = pick['idx']
            seg, tags = c['usable'][i], c['seg_tags'][i]
            context, left, right, spoken = self._review_context(i, seg, tags, by_event)
            prompt, correction, choices = review_prompt(context, by_event, left, right, spoken)
            reply = ReviewReply(choices)
            result = yield from self._ask(runtime, f'03_review_{i:03}', prompt, reply.parse, seg,
                                          frames=_MAX_FRAMES, tokens=80, correction=correction)
            partial, cut = reply.partial, reply.cut
            if result is None and partial:
                yield self._note(f'复核部分回退：#{i} 仅按有效数字维度评分，缺项留空')
                result = partial
            if result is None:
                yield self._note(f'复核回退：#{i} 沿用已有选片证据，不补造四维评分')
                result = {'total': None if by_event else c['intensity'][i], 'comment': c['seg_descs'][i], 'keep': True}
            if cut and cut != '整段' and tags.get('visual_quality') != '不可用':
                rule = {'去头': '仅裁无意义的开头，终点必须为100', '去尾': '仅裁无意义的结尾，起点必须为0',
                        '中间': '仅裁无意义的两端，保留中间完整看点'}[cut]
                locate = (context + '\n本段' + rule + '。看画面定位，不要截断有效动作。以本段开头为0%，末尾为100%，'
                          '只输出JSON数组[保留起点百分比,保留终点百分比]，两个递增整数，不写百分号。')
                window = yield from self._ask(runtime, f'03_trim_{i:03}', locate,
                                              lambda p: _window(seg, p, c['probe']['fps'], cut), seg,
                                              tokens=32, correction=rule + '，只返回两个百分比整数的JSON数组。')
                if window is None:
                    yield self._note(f'复核降级：#{i} 无有效剪点，不扩大范围，跳过')
                    result['keep'] = False
                else:
                    seg = window
            if not result['comment']:
                result['comment'] = (c['speech'].get(i) if tags.get('scene_type') == '人物' else None) or c['seg_descs'][i]
            if tags.get('visual_quality') == '不可用':
                result['keep'] = False
            c['reviews'].append({**seg, **result})
            c['scores'].append(dict(timestamp=seg['start'], description=c['seg_descs'][i],
                                    reason=result['comment'], **result))
            yield self._prog_unit('reviewer')

    def _coherent(self, group):
        # 只有真实相接、同阶段（分组时已查）、同场景且评分接近的片段才共享裁剪窗。
        scores = [r['total'] for r in group]
        scenes = {self.ctx['seg_tags'][r['idx']].get('scene_type') for r in group}
        return (len(group) > 1 and None not in scores and max(scores) - min(scores) <= .5
                and len(scenes) == 1 and None not in scenes)

    @staticmethod
    def _split_window(a, b, members, slots, fps):
        """仅手动预算：先裁整段，再用窗口内部真实切点分镜。不足时少切，不制造空洞或碎帧。"""
        cuts = {a, b}
        for j in range(1, slots):
            target = a + (b - a) * j / slots
            available = [m['start'] for m in members if a < m['start'] < b and
                         all(abs(m['start'] - t) * fps >= 1 - 1e-7 for t in cuts)]
            if not available:
                break
            cuts.add(min(available, key=lambda t, target=target: abs(t - target)))
        return pairwise(sorted(cuts))

    def _clip(self, members, s, e):
        c = self.ctx
        best = max(members, key=lambda r: r['total'] or 0)
        desc = '；'.join(dict.fromkeys(c['seg_descs'][m['idx']] for m in members))
        person = c['seg_tags'][best['idx']].get('scene_type') == '人物'
        clip = {'start': s, 'end': e, 'title': c['seg_descs'][best['idx']][:18], 'description': desc,
                'reason': best['comment'] if person else desc, 'score': best['total'],
                'scores': {d: best[d] for d in T.DIMENSIONS if d in best}}
        self._attach_tags([clip], [{**m, 'start': max(s, m['start']), 'end': min(e, m['end'])}
                                   for m in members])
        return clip

    def _event_groups(self):
        c = self.ctx
        allowed = set(c['narrative']['picks']) - set(c['narrative']['filler'])
        rows = {r['idx']: r for r in c['reviews']}
        for i in c['direct_picks']:
            rows.setdefault(i, {**c['usable'][i], 'keep': True, 'total': None,
                                'comment': c['speech'].get(i) or c['seg_descs'][i]})
        groups = []
        for i in sorted(allowed.intersection(rows)):
            r, seg = rows[i], c['usable'].get(i)
            if not seg or not r['keep'] or c['seg_tags'][i].get('visual_quality') == '不可用':
                continue
            if not seg['start'] <= r['start'] < r['end'] <= seg['end']:
                raise ValueError('剪点超出有效画面')
            if i in c['joined'] and groups and groups[-1][-1]['end'] == r['start']:
                groups[-1].append(r)
            else:
                groups.append([r])
        if not groups:
            raise ValueError('没有通过复核的高光，不写入剪辑轨')
        return groups

    def _auto_edit(self):
        """先拼合模型指定的同一看点。只在触及显式上限时取舍，不按片数拆分。"""
        c = self.ctx
        groups = self._event_groups()
        count, budget = c['params']['target_clips'], c['params']['target_duration']

        def strength(row):
            # 未复核的窗口只有观察强度，不能据此给成片补造四维分数。
            return row['total'] or c['intensity'][row['idx']] or 0

        def priority(group):
            values = [strength(r) for r in group]
            return max(values), sum(values) / len(values)

        if count is not None and len(groups) > count:
            groups = sorted(groups, key=priority, reverse=True)[:count]
            groups.sort(key=lambda g: g[0]['start'])
        if budget is None:
            return [self._clip(g, g[0]['start'], g[-1]['end']) for g in groups]

        # 与手动裁剪一样按整帧扣除时长；先留强事件，只裁放不下的事件一次。
        fps = c['probe']['fps']
        remaining = budget * fps + 1e-8
        edl = []
        for g in sorted(groups, key=priority, reverse=True):
            if remaining < 1:
                break
            a, b = g[0]['start'], g[-1]['end']
            size = max(1, math.ceil((b - a) * fps - 1e-7))
            if size > remaining:
                length = math.floor(remaining) / fps
                center = (a + b) / 2
                if not self._coherent(g):
                    peak = max(g, key=lambda r: (strength(r), -abs(r['start'] + r['end'] - a - b)))
                    center = (peak['start'] + peak['end']) / 2
                left = round((center - length / 2) * fps) / fps
                a = max(a, min(left, b - length))
                b = min(b, a + length)
                g = [r for r in g if r['start'] < b and r['end'] > a]
            edl.append(self._clip(g, a, b))
            remaining -= size
        if not edl:
            raise ValueError('目标时长不足一帧')
        return sorted(edl, key=lambda clip: clip['start'])

    def _manual_groups(self, dialogue):
        c = self.ctx
        groups = []
        for r in c['reviews']:
            i = r['idx']
            if not r['keep'] or i not in c['usable']:
                continue
            if dialogue and (i not in dialogue or c['loss'][i] >= .3) and c['seg_tags'][i].get('scene_type') == '人物':
                continue  # 不为凑开端或结局而回填谈话中的无发言画面或严重黑场残段
            r = {**r, **c['usable'][i]}
            # 真实边界必须相接，禁止按连续编号跨越用户删段、漏采或否决的片段。
            if (not dialogue and groups and groups[-1][-1]['end'] == r['start'] and i in c['parts'] and
                    i not in c.get('event_starts', ()) and
                    c['parts'].get(groups[-1][-1]['idx']) == c['parts'][i]):
                groups[-1].append(r)
            else:
                groups.append([r])
        return groups

    def _manual_options(self, groups, limit):
        c = self.ctx
        # 给近似同分的连续事件预留片数，但不先切开；否则每个子组各自裁短会丢掉中间动作。
        units = [(g, 1) for g in groups]
        while sum(n for _, n in units) < limit:
            expandable = [k for k, (g, n) in enumerate(units) if len(g) > n]
            if not expandable:
                break
            j = max(expandable, key=lambda k: len(units[k][0]) / units[k][1])
            g, n = units[j]
            if self._coherent(g):
                units[j] = (g, n + 1)
            else:
                units[j:j+1] = [(g[:len(g)//2], 1), (g[len(g)//2:], 1)]
        options = []
        for g, slots in units:
            best = max(g, key=lambda r: r['total'] or 0)
            options.append({'idx': best['idx'], 'total': best['total'], 'members': g, 'slots': slots,
                            'loss': max(c['loss'][r['idx']] for r in g),
                            'start': g[0]['start'], 'end': g[-1]['end']})
        return options

    def _edit(self):
        if self._event_selection:
            return self._auto_edit()
        c = self.ctx
        fps, budget = c['probe']['fps'], c['params']['target_duration']
        remaining = math.floor(budget * fps + 1e-8)
        limit = min(c['params']['target_clips'], remaining)
        dialogue = _dialogue(c)
        groups = self._manual_groups(dialogue)
        if not groups or limit < 1:
            raise ValueError('无可用高光，或预算不足一帧')
        options = self._manual_options(groups, limit)
        chosen = _rank(options, limit, c['parts'], dialogue)
        chosen.sort(key=lambda r: (r['end'] - r['start']) / r['slots'])
        slots_left = sum(r['slots'] for r in chosen)
        edl = []
        for row in chosen:
            a, b, i = row['start'], row['end'], row['idx']
            allowance = (remaining * row['slots'] // slots_left) / fps
            slots_left -= row['slots']
            if b - a > allowance + 1e-9:
                if self._coherent(row['members']):
                    # 没有突出的单段赢家，以整件事的时间中心裁一个连续的整帧窗口。
                    left = round((a + b - allowance) * fps / 2) / fps
                elif i in dialogue:
                    left = a if any(x['end'] == a for x in chosen) else b - allowance
                else:
                    seg = c['usable'][i]
                    ev = self._evidence(seg) or {}
                    center = (seg['start'] + seg['end']) / 2
                    if ev.get('state') == 'M0':
                        center = ev.get('peak_t', center)
                    left = center - allowance / 2
                a = max(a, min(left, b - allowance))
                b = min(b, a + allowance)
            # 按整个相接窗口扣预算，内部分割点的前一段 end 就是后一段 start。
            remaining -= max(1, math.ceil((b - a) * fps - 1e-7))
            for s, e in self._split_window(a, b, row['members'], row['slots'], fps):
                members = [m for m in row['members'] if m['end'] > s and m['start'] < e]
                edl.append(self._clip(members, s, e))
        return sorted(edl, key=lambda x: x['start'])

    def _begin(self, stage, tool, args=None):
        self._check()
        yield self._prog_stage(stage, 0)  # 总量早已登记；此处只启动阶段计时
        yield self._step_begin(stage, tool, args)
        yield self._set_todo_event()
        self._check()
        return time.time()

    def _end(self, stage, tool, result, t0):
        self._check()
        yield self._step_done(stage, tool, result, t0)
        yield self._set_todo_event()
        if stage not in ('director', 'reviewer'):
            yield self._prog_unit(stage)

    def _load_windows(self, video_path, render_video, segments_path, motion_path, target_clips, target_duration):
        c = self.ctx
        self._check()
        video = os.path.abspath(render_video or video_path)
        clips, duration = self._local_targets(target_clips, target_duration)
        c.update(video_path=os.fspath(video_path), render_video=video, segments_path=segments_path,
                 motion_path=motion_path, params={'target_clips': clips,
                 'target_duration': duration, 'auto': self.auto, 'pipeline': 'wemm',
                 'preprocessed': segments_path is not None})
        save_params(self.run_dir, c['params'])
        yield self._note('WeMM 2B · 本地音视频分析，不调用在线模型或 ASR')
        yield self._set_todo_event()
        c['probe'] = _probe(video)
        c['segments'], count = _segments(segments_path, c['probe']['duration'])
        n = len(c['segments'])
        c['review_cap'] = min(n, _MAX_REVIEW) if self._event_selection else min(n, _MAX_REVIEW, clips * 2 + 2)
        self._prog_reset()
        # 包含人审后的渲染；候选确定时只缩减未开始的容量，进度不倒退、不提前到 100%。
        self._p['remain'] = {'segments': 1, 'loading': 1, 'director': n, 'narrative': 1, 'reviewer': c['review_cap'],
                                 'editor': 1, 'render': 1}
        self._p['total'] = sum(self._p['remain'].values())
        t = yield from self._begin('segments', 'load_segments')
        self._prepare_windows()
        if c['black_intervals']:
            yield self._note(f"已避开 {len(c['black_intervals'])} 处持续黑场，保留连续有效画面")
        yield from self._load_motion()
        yield from self._end('segments', 'load_segments', {'count': n, 'before_sampling': count,
                              'motion_samples': len(c['motion_samples'])}, t)
        return n

    def _analyze_windows(self, n):
        c = self.ctx
        yield self._prog_stage('loading', 0)
        yield self._note('正在排队或加载 WeMM 本地模型，首次加载可能超过一分钟，请稍候。')
        self._check()
        with self._runtime() as runtime:
            self._check()
            yield self._prog_unit('loading')
            t = yield from self._begin('director', 'WeMM_逐段观察', {'segments': n})
            yield from self._describe(runtime)
            yield from self._end('director', 'WeMM_逐段观察', {'described': len(c['seg_descs'])}, t)
            t = yield from self._begin('narrative', 'WeMM_全片叙事')
            yield from self._story(runtime)
            picks = [p['idx'] for p in c['director']['picks']]
            self._p['total'] -= c['review_cap'] - len(picks)
            self._p['remain']['reviewer'] = len(picks)
            yield from self._end('narrative', 'WeMM_全片叙事',
                                 {'picks': picks, 'filler': c['narrative']['filler']}, t)
            t = yield from self._begin('reviewer', 'WeMM_候选复核')
            yield from self._reviews(runtime)
        yield from self._end('reviewer', 'WeMM_候选复核', {'reviewed': len(c['reviews'])}, t)

    def run(self, video_path, interval=0, target_clips=4, target_duration=30,
            auto=None, analysis_video=None, render_video=None, mapping=None,
            segments_path=None, motion_path=None):
        if self.state != 'idle':
            raise RuntimeError('请为新任务创建独立 WeMMAgent')
        self.state = 'running'
        self.auto = self.auto if auto is None else auto
        c = self.ctx
        try:
            n = yield from self._load_windows(video_path, render_video, segments_path, motion_path,
                                             target_clips, target_duration)
            yield from self._analyze_windows(n)
            t = yield from self._begin('editor', '高光剪辑', c['params'])
            c['edl'] = self._edit()
            if self._event_selection:
                seconds = sum(r['end'] - r['start'] for r in c['edl'])
                yield self._note(f"自动选片：{len(c['edl'])} 段，共 {seconds:.2f} 秒")
            yield from self._end('editor', '高光剪辑', {'edl': c['edl']}, t)
            self._check()
            if not self.auto:
                # 当前 UI 在源视频上按 EDL 预览，不生成可能包含已删画面的 GOP 快切。
                self.state = 'awaiting_confirmation'
                c['previews'] = []
                yield self._emit({'type': self.state, 'edl': deepcopy(c['edl']), 'scores': c['scores'],
                                      'previews': [], 'message': 'EDL 已生成，等待确认后渲染'})
                return
            yield from self._render_and_finish()
        except Exception as exc:  # noqa: BLE001 - UI 生成器边界将运行时异常转换成 error 事件
            yield self._failure(exc)

    def _failure(self, exc):
        self.state = 'error'
        text = str(exc) or type(exc).__name__
        if isinstance(exc, MemoryError) or _MEMORY_ERROR.search(text):
            text = '显存或内存预算不足，已停止本地推理，未切换云端。请释放资源后再试。'
        for key in ('render_video', 'video_path', 'segments_path', 'motion_path'):
            path = self.ctx.get(key)
            if path:
                text = text.replace(str(path), '[本地文件]').replace(os.path.basename(path), '[本地文件]')
        return self._emit({'type': 'error', 'message': 'WeMM 本地处理失败：' + text[:500]})

    def confirm_render(self, edl=None):
        try:
            self._check()
            if self.state != 'awaiting_confirmation':
                raise ValueError('当前没有待确认的方案')
            if edl is not None:
                # 用户可修剪，但不能借确认步骤恢复空档、添加无证据的区间或绕过上限。
                last, total = 0., 0.
                params = self.ctx['params']
                if not edl or (params['target_clips'] is not None and len(edl) > params['target_clips']):
                    raise ValueError('确认片段数量无效')
                edited = []
                for item in edl:
                    a, b = float(item['start']), float(item['end'])
                    base = next((c for c in self.ctx['edl'] if c['start'] <= a < b <= c['end']), None)
                    if not base or a < last:
                        raise ValueError('确认时间超出高光区间或跨越空档')
                    last, total = b, total + b - a
                    edited.append({**base, **item, 'start': a, 'end': b})
                if params['target_duration'] is not None and total > params['target_duration'] + 1e-8:
                    raise ValueError('确认时长超出预算')
                self.ctx['edl'] = edited
            yield from self._render_and_finish()
        except Exception as exc:  # noqa: BLE001 - UI 生成器边界将运行时异常转换成 error 事件
            yield self._failure(exc)

    def _render_and_finish(self):
        c = self.ctx
        self.state = 'rendering'
        yield self._note('本地按帧渲染')
        t = yield from self._begin('render', 'render_clips', {'clips': len(c['edl'])})
        clips, comp = _render_exact(c['render_video'], c['edl'], Path(self.run_dir) / 'clips',
                                    c['probe']['has_audio'], self._check)
        self._check()
        c.update(clips=clips, compilation=comp)
        yield from self._end('render', 'render_clips', {'clips': len(clips)}, t)
        self._check()
        self.state = 'done'
        yield self._emit({'type': 'done', 'run_id': self.run_id, 'clips': clips, 'compilation': comp, 'edl_path': None})


def _render_exact(video, edl, folder, audio, check):
    """只给 WeMM 用。输入端精确 seek + 解码裁切；合集按帧拼接，避免 AAC 补齐累积错位。"""
    folder.mkdir(exist_ok=False)
    clips, inputs, filters, streams = [], [], [], []

    def encode(args, path):
        check()
        r = T._run(['ffmpeg', '-nostdin', '-v', 'error', '-n', *args,
                    '-map_metadata', '-1', '-map_chapters', '-1', '-fps_mode', 'vfr',
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-movflags', '+faststart', str(path)])
        if r.returncode or not path.is_file():
            raise RuntimeError(f'按帧渲染失败：{r.stderr[-240:]}')
        return _probe(str(path))['duration']

    for j, item in enumerate(edl):
        length = item['end'] - item['start']
        # -ss 后直接 -t 会按首帧重新起算，非整帧边界可能把 end 后一帧带回来。
        seek = max(0, int(item['start']) - 1)
        trim = f"start={item['start'] - seek:.9f}:end={item['end'] - seek:.9f}"
        args = ['-protocol_whitelist', 'file', '-ss', str(seek), '-i', video,
                '-map', '0:v:0', '-vf', f'trim={trim},setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2']
        if audio:
            args += ['-map', '0:a:0', '-af', f'atrim={trim},asetpts=PTS-STARTPTS']
        target = folder / f'clip_{j + 1:02}.mp4'
        duration = encode(args, target)
        clip = str(target)
        clips.append(clip)
        inputs.extend(['-threads', '2', '-i', clip])
        streams.append(f'[{j}:v:0]')
        if audio:
            filters.append(f'[{j}:a:0]atrim=duration={min(length, duration)},asetpts=PTS-STARTPTS[a{j}]')
            streams.append(f'[a{j}]')
    out = folder / 'compilation.mp4'
    if len(clips) == 1:
        shutil.copyfile(clips[0], out)
    else:
        filters.append(''.join(streams) + f'concat=n={len(clips)}:v=1:a={int(audio)}[v]' + ('[a]' if audio else ''))
        encode(inputs + ['-filter_complex', ';'.join(filters), '-map', '[v]'] +
               (['-map', '[a]'] if audio else []), out)
    return clips, str(out)
