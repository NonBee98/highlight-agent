"""路线 F 的纯视觉分支。只有 score_pairs 接触本次选择的本地模型。"""
from copy import deepcopy
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import re
import time
from typing import ClassVar
from uuid import uuid4

from ..agent import local_visual as visual
from ..agent.config import RUNS_DIR
from ..agent.local_models import INTERNVL, QWEN
from ..agent.memory import save_params
from ..agent.trace import diagnostics_enabled
from .pipeline_wemm import WeMMAgent, _MEMORY_ERROR, _black_intervals, _probe, _segments


_PREFIX = {QWEN: 'qwen', INTERNVL: 'internvl'}


def _local(path):
    path = os.fspath(path)
    error = '需要可读的本地文件，不支持网址或播放清单'
    if not isinstance(path, str):
        raise ValueError(error)
    if os.name == 'nt' and re.match(r'^[A-Za-z]:[/\\](?![/\\])', path):
        from ..win_media import StartupError, _local_path
        try:
            _local_path(Path(path))
        except StartupError:
            raise ValueError(error) from None
    elif re.match(r'^\s*(?:[a-zA-Z][\w+.-]*:|[/\\]{2})', path):
        raise ValueError(error)
    if not Path(path).is_file():
        raise ValueError(error)
    return os.path.abspath(path)


def _candidates(path, duration, count):
    if path is not None:
        # 缺失/无效的白名单必须失败，绝不退回整片。
        return _segments(_local(path), duration)
    if count is None:
        # 自动模式这里只分批检测黑场，实际模型窗口在扣除黑场后分配。
        n = min(visual.MAX_PAIRS, math.ceil(duration / 60))
    else:
        # 手动模式按目标数给模型留出挑选余地，选中后可在连续的有效区间内扩展。
        n = min(visual.MAX_PAIRS, max(1, int(duration / .8)), max(count * 2, math.ceil(duration / 3)))
    edges = [duration * i / n for i in range(n)] + [duration]
    return [dict(idx=i, start=edges[i], end=edges[i + 1]) for i in range(n)], n


class LocalVisualAgent(WeMMAgent):
    _PROG_NAMES: ClassVar[dict] = {'segments': '检查片段与黑场', 'frames': '提取双帧',
                                   'scoring': '排队加载与本地评分', 'editor': '选择片段', 'render': '渲染合集'}
    _PROG_PRIOR: ClassVar[dict] = {'segments': 3., 'frames': 3., 'scoring': 25., 'editor': .1, 'render': 5.}

    def __init__(self, model, auto=False, run_id=None, runs_dir=RUNS_DIR, cancel_event=None):
        if model not in _PREFIX:
            raise ValueError('请选择受支持的本地视觉模型')
        self.model = model
        run_id = run_id or f'{_PREFIX[model]}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid4().hex[:10]}'
        super().__init__(auto, run_id, runs_dir, cancel_event)
        self.todos = [dict(key=k, label=v, status='pending') for k, v in self._PROG_NAMES.items()]

    def _score(self, pairs):
        if self.model == QWEN:
            from ..agent.qwen_runtime import score_pairs
        elif self.model == INTERNVL:
            from ..agent.internvl_runtime import score_pairs
        else:
            raise ValueError('不支持的本地模型')
        self._check()
        size = len(pairs)
        if self._event_selection:
            scores = score_pairs(pairs, self.run_dir, self._cancel, auto=True)
        else:
            scores = score_pairs(pairs, self.run_dir, self._cancel)
        self._check()
        if not isinstance(scores, list) or len(scores) != size:
            raise ValueError('模型返回的评分数量与候选数量不符')
        if not all(type(x) in (float, int) and math.isfinite(x) for x in scores):
            raise ValueError('模型评分必须是有限数值')
        return scores

    def _extract_candidates(self, video, segments_path, by_event, count, budget):
        c = self.ctx
        t = yield from self._begin('segments', '检查片段')
        probe = c['probe'] = _probe(video)
        probe['duration'] = visual.presentation_duration(video, probe['duration'], self._check)
        segments, original = _candidates(segments_path, probe['duration'], None if by_event else count)
        c['segments'] = segments
        black = c['black_intervals'] = _black_intervals(video, segments, probe, self._check)
        spans = visual.windows(segments, black, auto=by_event)
        yield from self._end('segments', '检查片段', {'原始窗口': original, '避开黑场': len(black),
                                                       '待抽帧': len(spans)}, t)

        frame_label = '提取事件序列与局部对照' if by_event else '提取片段前后两帧'
        t = yield from self._begin('frames', frame_label)
        windows = []
        rows, pairs, thumbs = visual.extract(video, spans, probe['duration'], self._check,
                                             auto=by_event, audit=windows)
        if budget is not None and not any(b - a <= budget + 1e-9 for r in rows for a, b in pairwise(r['cuts'])):
            raise ValueError('目标时长不足一帧')
        c['usable'] = {r['idx']: {k: r[k] for k in ('idx', 'start', 'end')} for r in rows}
        yield from self._end('frames', frame_label, {'候选': len(rows)}, t)
        if by_event:
            events = sum(r['layout'] == 'EVENT' for r in rows)
            yield self._note(f'在 {len(windows)} 个有效窗口中，按连续动作打包 {events} 个事件，'
                             f'另有 {len(rows) - events} 个主体细节候选。相邻小图仅作对照。')
        return rows, pairs, thumbs, windows, black

    def _score_candidates(self, rows, pairs, by_event):
        t = yield from self._begin('scoring', '本地独立评分', {'模型': self.model, '候选': len(rows)})
        yield self._note('正在排队加载并逐段评分；分值为模型选择保留与舍弃的对数概率之差。')
        before = time.perf_counter()
        scores = self._score(pairs)
        score_seconds = time.perf_counter() - before
        same = len(set(scores)) == 1
        if len(rows) == 1:
            yield self._note('只有一个有效候选，模型分数无法用于比较。')
        elif same and not by_event:
            yield self._note('所有候选的模型分数相同，无法区分；本次排序只依据画面质量、变化和重复程度。')
        yield from self._end('scoring', '本地独立评分', {'最低': min(scores), '最高': max(scores),
                                                         '不同分值': len(set(scores))}, t)
        return scores, same, score_seconds

    def run(self, video_path, interval=0, target_clips=4, target_duration=30,
            auto=None, analysis_video=None, render_video=None, mapping=None,
            segments_path=None, motion_path=None):
        if self.state != 'idle':
            raise RuntimeError('请为新任务创建独立 LocalVisualAgent')
        self.state = 'running'
        self.auto = self.auto if auto is None else auto
        c = self.ctx
        try:
            self._check()
            start = time.perf_counter()
            count, budget = self._local_targets(target_clips, target_duration)
            # 与工作区保持同一时间基：预处理后只分析实际用于渲染的 cleaned 视频。
            source = _local(video_path)
            video = _local(render_video) if render_video is not None else source
            params = dict(model=self.model, pipeline=_PREFIX[self.model], target_clips=count,
                          target_duration=budget, auto=self.auto, preprocessed=segments_path is not None)
            c.update(video_path=os.fspath(video_path), render_video=video, segments_path=segments_path, params=params)
            save_params(self.run_dir, params)
            by_event = self._event_selection
            if by_event:
                self._PROG_NAMES = dict(self._PROG_NAMES, frames='提取事件与细节')
                for todo in self.todos:
                    todo['label'] = self._PROG_NAMES[todo['key']]
            self._prog_reset()
            self._p.update(remain=dict.fromkeys(self._PROG_NAMES, 1), total=len(self._PROG_NAMES))
            yield self._note(f'{self.model} · 只在本机逐段看画面，不分析声音、不生成镜头标签')
            yield self._set_todo_event()
            rows, pairs, thumbs, windows, black = yield from self._extract_candidates(
                video, segments_path, by_event, count, budget)
            scores, same, score_seconds = yield from self._score_candidates(rows, pairs, by_event)
            del pairs
            args = {'模式': '自动选片'} if by_event else {}
            if count is not None:
                args['目标片段数'] = count
            if budget is not None:
                args['总时长上限'] = budget
            t = yield from self._begin('editor', '选片与裁剪', args)
            if by_event:
                edl, selection = visual.auto_edit(rows, thumbs, scores, count=count, budget=budget)
                if selection['all_a'] and len(rows) > 1:
                    yield self._note('模型全部选择 A，可能偏向保留；在高分组内再找峰值，无法区分时不出片。')
            else:
                edl = visual.edit(rows, thumbs, scores, count, budget)
            self._check()
            for row in rows:
                del row['cuts']
            if diagnostics_enabled():
                evidence = dict(model=self.model, score_type='logit(A)-logit(B)', scores=scores,
                                scores_all_same=same, candidates=rows, black_intervals=black, edl=edl,
                                scoring_seconds=score_seconds, analysis_seconds=time.perf_counter() - start)
                if by_event:
                    evidence['windows'] = windows
                    evidence['auto_selection'] = selection
                with (Path(self.run_dir) / 'local_scores.json').open('x', encoding='utf-8') as f:
                    json.dump(evidence, f, ensure_ascii=False, indent=2, allow_nan=False)
            if by_event and not edl:
                raise ValueError(selection['error'])
            c.update(edl=edl, scores=rows, previews=[])
            duration = math.fsum(r['end'] - r['start'] for r in edl)
            if by_event:
                summary = (f"自动选片：模型建议保留 {selection['a']}/{len(rows)} 个候选，按置信度取连续看点，"
                           f"去除 {selection['duplicate_events']} 个重复事件。")
            else:
                summary = '综合模型相对排序、清晰度和画面变化，降低重复片段权重，优先保留相连画面。'
            yield self._note(f'{summary}选中 {len(edl)} 段，共 {duration:.2f} 秒。')
            yield from self._end('editor', '选片与裁剪', {'区间(秒)': [[r['start'], r['end']] for r in edl]}, t)
            self._check()
            if not self.auto:
                self.state = 'awaiting_confirmation'
                yield self._emit({'type': self.state, 'edl': deepcopy(edl), 'scores': deepcopy(rows),
                                  'previews': [], 'message': '已生成剪辑轨，可在源视频上预览和编辑后渲染'})
                return
            yield from self._render_and_finish()
        except Exception as exc:  # noqa: BLE001 - 生成器终止，UI 只有在收到成功事件后才会落轨
            yield self._failure(exc)

    def _failure(self, exc):
        self.state = 'error'
        if self._cancel is not None and self._cancel.is_set():
            reason = '任务已取消'
        elif isinstance(exc, MemoryError) or _MEMORY_ERROR.search(str(exc)):
            reason = '显存或内存不足，请释放资源后重试'
        elif isinstance(exc, TimeoutError):
            reason = '本地任务超时'
        elif isinstance(exc, (OSError, ImportError)):
            reason = f'无法读取本地视频、分段或模型依赖（{type(exc).__name__}）'
        else:
            reason = str(exc) or type(exc).__name__
            for key in ('video_path', 'render_video', 'segments_path'):
                path = self.ctx.get(key)
                if path:
                    reason = reason.replace(str(path), '[本地文件]').replace(os.path.basename(path), '[本地文件]')
        return self._emit({'type': 'error', 'message': f'{self.model} 本地处理失败：{reason[:400]}。未切换模型，未写入轨道。'})
