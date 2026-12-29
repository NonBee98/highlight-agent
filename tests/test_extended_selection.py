"""本地 WeMM 原版/扩展版：合成无声片与受控答复，不启动真实模型或云端。"""
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from highlight_agent import clip_notes, job_cancellation, processing_jobs
from highlight_agent.advanced import agent_actions, scene_actions, scene_anchor, scene_backend, scene_highlight, scene_ui
from highlight_agent.agent import project_state, wemm_runtime
from highlight_agent.frontend import export_actions, timeline_state as tl, timeline_updates, timeline_view

if __package__:
    from . import test_batch_scene as media, test_scene_observations as observations
else:
    import test_batch_scene as media
    import test_scene_observations as observations


class LocalAnswers(media._Legacy):
    """模拟模型答复。通过已有校准视频的像素核对上下片身份，不替换比较器或回执。"""
    info = {'device': 'cpu'}

    def __init__(self, *, sides=('add', 'add'), accept=True, complete=True, groups=None, tie=False):
        super().__init__()
        self.sides = sides
        self.accept = accept
        self.complete = complete
        self.groups = groups or [1, 1, 1]
        self.tie = tie
        self.pairs = []

    def ask(self, prompt, **options):
        text = super().ask(prompt, **options)
        if options['audio']:
            self.last_stats = dict(mode='video', has_audio=False, pts=self.last_stats['pts'])
        return text

    def text(self, prompt, tokens):
        idx = media._idx(prompt)
        if '按顺序看完' in prompt:
            events = [['通用', f'测试事件{s}'] for s in range(1, max(self.groups) + 1)]
            return json.dumps({'概要': '合成测试画面', '事件': events})
        if idx is not None and tokens == 256:
            row = json.loads(super().text(prompt, tokens))
            row['事件号'] = self.groups[idx-1]
            row['画面表现'] = '良好' if idx == 2 else '中等'
            return json.dumps(row)
        if '逐片评价' in prompt:
            return json.dumps({i: ['良好' if self.complete else '中等', '非常好']
                               for i in re.findall(r'原片(\d+) ', prompt)})
        if '可单选的原片号' in prompt and not self.accept:
            return json.dumps({'入选': [], '理由': '没有合适的高光'})
        return super().text(prompt, tokens)

    def vote(self, top, bottom, prompt, phase):
        self.pairs.append((phase, top, bottom, prompt))
        if phase == 'tiebreak':
            return 1.0 if top == 2 else -1.0
        if phase == 'rank':
            if self.tie:
                return 0.0
            def score(i):
                return 100 if i % 3 == 2 else -i
            return float(score(top) - score(bottom))
        side = self.sides[0 if '在它之前' in prompt else 1]
        sign = 1.0 if '方案A：加上另一段' in prompt else -1.0
        if side == 'opposed':
            return sign if '主片是A' in prompt else -sign
        return {'add': sign, 'alone': -sign, 'review': 0.0}[side]

    def compare_pair(self, png, prompt):
        with Image.open(BytesIO(png)) as pair:
            # _video 的帧号写在红色通道，每秒 8 帧。读两张首格的中心。
            top, bottom = (pair.getpixel((112, y))[0] // 8 + 1 for y in (65, 349))
        phase = 'supplement' if '方案A：' in prompt else ('tiebreak' if '二选一' in prompt else 'rank')
        self.last_stats = dict(mode='image_pair')
        return self.vote(top, bottom, prompt, phase)


def source_clips(n=3):
    clips = media._clips(range(1, n+1))
    for clip in clips:
        if clip['idx'] != 2:
            clip['physical']['blur'] = '高'
    return clips


def workspace(root, n=3):
    video = root / 'fixture.mp4'
    media._video(video)
    prepared = dict(task_id='task1', track_id='t1', video=str(video), stamp=scene_ui._stamp(video),
                    clips=source_clips(n), seams=())
    clips = scene_ui.prep_edl(prepared)
    for i, c in enumerate(clips, 1):
        c['description'] = f'手写备注{i}'
    edit = tl.Track('t1', '原轨', 'edit', clips, sel=1, selSet=[1], frame_pins=[.5])
    other = tl.Track('t2', '旁轨', 'edit', deepcopy(clips))
    task = tl.Task('task1', '合成夹具', str(video), tracks=[tl._source_track(), edit, other],
                   active_track='t1', track_seq=2, duration=13, fps=8, input_path=str(video)).to_dict()
    task['_scene_prep'] = prepared
    return dict(tasks=[task], active_task='task1', _source={'video': str(video)})


def replay(client, clips=None, seams=(), **opts):
    clips = clips or source_clips(len(client.groups))
    def ask(prompt, *, stage, ids, max_new_tokens):
        if stage == 2:
            prompt = f'这是切片{ids[0]}按时间顺序采样的视频。\n' + prompt
        return client.text(prompt, max_new_tokens)
    result = scene_highlight.run_scene(clips, ask, compare=client.vote, seams=seams, **opts)
    bounds = {c['idx']: (c['start'], c['end']) for c in clips}
    scene_anchor.validate_selection(result, bounds, seams, wemm_selection=opts.get('wemm_selection', 'original'))
    return result


class ExtendedSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips = source_clips()
        self.bounds = {c['idx']: (c['start'], c['end']) for c in self.clips}
        self.video = self.tmp / 'scene.mp4'

    def analyze(self, client, **options):
        if not self.video.exists():
            media._video(self.video)
        self.root = Path(tempfile.mkdtemp(dir=self.tmp))
        self.receipts = []
        return scene_backend.analyze(self.video, self.clips, run_dir=self.root, mode='wemm', runtime=client,
                                     on_verified=self.receipts.append, **options)

    def test_original_absent_matches_explicit_and_always_single(self):
        original, explicit = LocalAnswers(), LocalAnswers()
        result = self.analyze(original)
        self.assertEqual(result, self.analyze(explicit, wemm_selection='original'))
        self.assertEqual(original.pairs, explicit.pairs)
        self.assertEqual(result['edl'][0]['seg_ids'], [2])
        self.assertNotIn('wemm_selection', result)
        self.assertNotIn('main_id', result['edl'][0])
        self.assertEqual([s['choice'] for s in result['anchors'][0]['supplements']], ['add', 'add'])
        self.assertEqual([r['decision'] for r in result['reviews']], ['待复核', '保留', '待复核'])
        extended = LocalAnswers()
        combined = self.analyze(extended, wemm_selection='extended')
        self.assertEqual(extended.pairs, original.pairs)
        self.assertEqual(extended.calls, original.calls)
        self.assertEqual(combined['edl'][0]['seg_ids'], [1, 2, 3])
        with self.assertRaises(ValueError):
            scene_anchor.validate_selection(combined, self.bounds, ())
        with self.assertRaises(ValueError):
            scene_anchor.validate_selection(result, self.bounds, (), wemm_selection='extended')

    def test_direct_left_right_both_and_inconclusive(self):
        for choices, ids in [(('add', 'alone'), [1, 2]), (('alone', 'add'), [2, 3]),
                             (('add', 'add'), [1, 2, 3]), (('review', 'opposed'), [2]),
                             (('alone', 'alone'), [2]), (('review', 'add'), [2, 3])]:
            with self.subTest(choices=choices):
                result = replay(LocalAnswers(sides=choices), wemm_selection='extended')
                row, = result['edl']
                self.assertEqual((row['seg_ids'], row['main_id'], row['start'], row['end']),
                                 (ids, 2, ids[0] - 1, ids[-1]))
                self.assertEqual(row['grades'], result['reviews'][1]['grades'])
                self.assertEqual([r['idx'] for r in result['reviews'] if r['decision'] == '保留'], [2])
                self.assertEqual([r['idx'] for r in result['reviews'] if r['decision'] == '补入'],
                                 [i for i in ids if i != 2])
                self.assertEqual(row['views'], len(ids))
                self.assertEqual(row['physical']['blur'], '高' if len(ids) > 1 else '低')
                for i in ids:
                    self.assertIn(result['reviews'][i-1]['description'], row['description'])

    def test_no_chaining_gaps_seams_or_foreign_group(self):
        for groups, seams, start, expected in [([1, 1, 1, 1], (), 1, [1, 2, 3]),
                                               ([1, 1, 1], (1,), 1, [2, 3]),
                                               ([1, 1, 1], (2,), 1, [1, 2]),
                                               ([1, 1, 1], (.25, 2.2), 1, [2]),
                                               ([1, 1, 1], (), 1.0000001, [2, 3]),
                                               ([2, 1, 0], (), 1, [2])]:
            with self.subTest(groups=groups, seams=seams, start=start):
                client = LocalAnswers(groups=groups)
                clips = source_clips(len(groups))
                clips[1]['start'] = start
                result = replay(client, clips, seams, wemm_selection='extended')
                row, = [r for r in result['edl'] if r['scene_id'] == 1]
                self.assertEqual(row['seg_ids'], expected)
                pairs = [(a, b) for phase, a, b, _ in client.pairs if phase == 'supplement']
                self.assertEqual(len(pairs), 4 * (len(expected) - 1))
                self.assertTrue(all(2 in p and set(p) <= set(expected) for p in pairs))

    def test_no_approval_no_replacement_and_no_runoff_advice(self):
        for key in ('accept', 'complete'):
            result = replay(LocalAnswers(**{key: False}), wemm_selection='extended')
            self.assertEqual(result['edl'], [])
            self.assertNotIn('补入', [r['decision'] for r in result['reviews']])
        result = replay(LocalAnswers(tie=True), wemm_selection='extended')
        self.assertEqual(result['anchors'][0]['supplements'], [])
        self.assertEqual(result['edl'][0]['seg_ids'], [2])

    def test_backend_seal_requires_observed_four_questions_and_exact_answers(self):
        record = scene_anchor.DecisionTrace.record
        for bad in ('missing', 'menu', 'substituted', 'extra', 'swapped'):
            def record_call(trace, phase, top, bottom, prompt, value):
                if phase == 'supplement':
                    if bad == 'missing':
                        return
                    if bad == 'menu':
                        prompt += '改'
                    if bad == 'substituted':
                        value *= 2
                    if bad == 'extra':
                        record(trace, phase, top, bottom, prompt, value)
                    if bad == 'swapped':
                        top, bottom = bottom, top
                record(trace, phase, top, bottom, prompt, value)
            with self.subTest(bad=bad), patch.object(scene_anchor.DecisionTrace, 'record', record_call):
                with self.assertRaisesRegex(ValueError, '补片'):
                    self.analyze(LocalAnswers(), wemm_selection='extended')
                self.assertEqual(self.receipts, [])
                self.assertFalse((self.root / 'result.json').exists())

    def test_plausible_add_without_calls_or_terminal_audit_cannot_seal(self):
        def fabricated(main, other, *args, **kwargs):
            return dict(other=other, choice='add', deltas=[2., 2.], margins=[-1., 1., -1., 1.])
        with patch.object(scene_anchor, '_supplement', fabricated), self.assertRaisesRegex(ValueError, '补片'):
            self.analyze(LocalAnswers(), wemm_selection='extended')
        self.assertFalse(self.receipts)
        pick = scene_highlight._pick
        def unaudited(session, *args):
            result = pick(session, *args)
            session.trace.audits.clear()
            return result
        with patch.object(scene_highlight, '_pick', unaudited), self.assertRaisesRegex(ValueError, '终审'):
            self.analyze(LocalAnswers(), wemm_selection='extended')
        self.assertFalse(self.receipts)

    def test_trace_after_seal_and_receipt_bind_all_members(self):
        with patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1'):
            result = self.analyze(LocalAnswers(), wemm_selection='extended')
        pairs = media._log(self.root, 'pairs.jsonl')
        self.assertEqual([r['ids'] for r in pairs if r['phase'] == 'supplement'],
                         [[2, 1]]*2 + [[1, 2]]*2 + [[2, 3]]*2 + [[3, 2]]*2)
        self.assertTrue(all(all(i-1 <= t < i for i, pts in zip(r['ids'], r['source_pts']) for t in pts)
                            for r in pairs))
        scene_anchor.require_receipt(self.receipts, result, self.clips, ())
        result['edl'][0]['main_id'] = 1
        with self.assertRaises(ValueError):
            scene_anchor.require_receipt(self.receipts, result, self.clips, ())
        run = scene_highlight.run_scene
        def tamper(*args, **kwargs):
            value = run(*args, **kwargs)
            # 保持差值、结论和剪点完全一致，仍须被封存回执拦截。
            value['anchors'][0]['supplements'][0]['margins'][:2] = [-2.0, 0.0]
            return value
        with patch.object(scene_highlight, 'run_scene', tamper), self.assertRaisesRegex(ValueError, '模型决策后'):
            self.analyze(LocalAnswers(), wemm_selection='extended')
        self.assertEqual(self.receipts, [])

    def test_invalid_evidence_and_boundaries_rejected_even_when_omitted_by_limits(self):
        original = replay(LocalAnswers(), wemm_selection='extended')
        def validate(result, seams=(), **opts):
            scene_anchor.validate_selection(result, self.bounds, seams, wemm_selection='extended', **opts)
        for edit in [lambda v: v.update(other=True), lambda v: v.update(other=3), lambda v: v.update(choice='alone'),
                     lambda v: v.update(deltas=[2, 2]), lambda v: v.update(margins=[-1., 1., -1., float('inf')]),
                     lambda v: v.update(margins=[-1., 1., -1., 0.]), lambda v: v.pop('margins')]:
            result = deepcopy(original)
            edit(result['anchors'][0]['supplements'][0])
            with self.assertRaises(ValueError):
                validate(result, submitted=[])
        for edit in [dict(start=.01), dict(end=3.001), dict(main_id=1), dict(main_id=True), dict(views=2),
                     dict(seg_ids=[1, 2, 2]), dict(seg_ids=[1, 3]), dict(seg_ids=[3, 2, 1]), dict(seg_ids=[2]),
                     dict(seg_ids=[1, 2, 3, 4]), dict(physical=self.clips[1]['physical']), dict(grades={})]:
            result = deepcopy(original)
            result['edl'][0].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate(result, submitted=[])
        for event in (1, 2, 2.5):
            with self.assertRaises(ValueError):
                validate(original, (event,))
        for key, value in [('scene_id', 0), ('decision', '待复核'), ('decision', '保留')]:
            result = deepcopy(original)
            result['reviews'][0][key] = value
            with self.assertRaises(ValueError):
                validate(result)
        checked = scene_ui.checked_edl(original, dict(clips=self.clips, seams=()))
        validate(original, checked=checked, submitted=checked)
        validate(original, checked=checked, submitted=tl._norm_clips(checked))
        for bad in [checked*2, [dict(checked[0], main_id=1)], [dict(checked[0], seg_ids=[2], start=1, end=2)],
                    [dict(checked[0], start=False)], [dict(checked[0], end=3.0000001)]]:
            for field in ('checked', 'submitted'):
                with self.assertRaises(ValueError):
                    validate(original, **{field: bad})

    def test_legacy_without_pair_capability_and_invalid_mode_cannot_extend(self):
        with self.assertRaisesRegex(RuntimeError, '片对'):
            self.analyze(media._Legacy(), wemm_selection='extended')
        with self.assertRaises(ValueError):
            self.analyze(LocalAnswers(), wemm_selection=True)
        with self.assertRaises(ValueError):
            scene_highlight.run_scene(self.clips, lambda *_: None, wemm_selection='extended')

    def test_two_groups_budget_checks_whole_ordered_units(self):
        clips = source_clips(6)
        for i, c in enumerate(clips):
            c.update(start=2*i, end=2*i+2)
        result = replay(LocalAnswers(groups=[1]*3+[2]*3), clips, wemm_selection='extended')
        checked = scene_ui.checked_edl(result, dict(clips=clips, seams=()))
        bounds = {c['idx']: (c['start'], c['end']) for c in clips}
        self.assertEqual([c['seg_ids'] for c in checked], [[1, 2, 3], [4, 5, 6]])
        for opts in [dict(target_clips=1), dict(target_duration=10), dict(target_clips=2, target_duration=10)]:
            submitted = scene_ui.limit_selection(checked, **opts)
            self.assertEqual(submitted, checked[:1])
            scene_anchor.validate_selection(result, bounds, (), wemm_selection='extended', submitted=submitted)
        with self.assertRaises(ValueError):
            scene_anchor.validate_selection(result, bounds, (), wemm_selection='extended', submitted=checked[::-1])


class ExtendedTrack(unittest.TestCase):
    history = observations.SceneObservations.history
    reopen = observations.SceneObservations.reopen

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = workspace(self.root)
        self.client = LocalAnswers()
        ui = self.ui = SimpleNamespace(
            SCENE_LAB=True, ROUTE_KEY={'f': 'f'}, RUNS_DIR=str(self.root), _TASK_JOBS={}, time=time,
            _job_lock=threading.RLock(), _warm_enabled=lambda: False, _wemm_issue=lambda _: None,
            _busy=lambda task: False, _edit_state=dict, undo_push=object(), _scene_card=scene_ui.annotated,
            _selected_info=lambda task: tl._active(task)['sel'], _task_tabs_html=lambda state: '',
            _render_task=timeline_view._render_task, _btns_upd=lambda state: {})
        ui._job_register = partial(job_cancellation._job_register, ui)
        ui._job_finish = partial(job_cancellation._job_finish, ui)
        ui._tl_update = partial(timeline_updates._tl_update, ui)
        ui._scene_events = partial(scene_actions._scene_events, ui)
        ui._edl_undo_msg = partial(tl._edl_undo_msg, ui)
        ui._tracks_undo_msg = partial(tl._tracks_undo_msg, ui)
        self.enterContext(patch.object(scene_actions.device_ui, 'check_device'))
        self.enterContext(patch.object(scene_actions.device_ui, 'usage', return_value=''))
        self.enterContext(patch.object(wemm_runtime, 'WeMMRuntime', side_effect=lambda *a, **k: nullcontext(self.client)))

    def process(self, *, overwrite=False, count=None, duration=None, success=True):
        worker = partial(agent_actions._agent_events, self.ui, overwrite_track=overwrite, wemm_selection='extended')
        stream = processing_jobs._job_stream(self.ui, self.state, False, 'start_btn', worker,
            tl._cur_task(self.state)['video_path'], 'f', 0, count, duration, False, None, progress=None)
        updates = list(stream)
        self.assertFalse(self.ui._TASK_JOBS)
        changed = [u for u in updates if 'tl_state' in u or 'undo_push' in u]
        if not success:
            self.assertEqual(changed, [])
            return updates[-1]
        self.assertEqual(len(changed), 1, [u.get('log') for u in updates])
        self.state = changed[0]['tl_state']
        return changed[0]

    def test_approved_members_commit_and_export(self):
        for choices, ids in [(('add', 'alone'), [1, 2]), (('alone', 'add'), [2, 3]),
                             (('add', 'add'), [1, 2, 3]), (('opposed', 'review'), [2])]:
            with self.subTest(choices=choices):
                self.state, self.client = workspace(self.root), LocalAnswers(sides=choices)
                update = self.process()
                self.assertIn('#2（主片）', update['log'])
                row, = tl._active(tl._cur_task(self.state))['clips']
                self.assertEqual((row['seg_ids'], row['main_id'], row['start'], row['end']), (ids, 2, ids[0]-1, ids[-1]))
                self.assertEqual(clip_notes._user_note(row), '\n'.join(f'手写备注{i}' for i in ids))
                exported, = json.loads(export_actions.on_export_edl(self.ui, self.state)['edl_out'])['clips']
                for key in ('main_id', 'seg_ids', 'start', 'end', 'physical', 'grades', 'views'):
                    self.assertEqual(exported[key], row[key])
                with self.assertRaises(ValueError):
                    project_state.checked_main_id(dict(row, main_id=True))

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_overwrite_new_track_save_reopen_undo_and_redo(self):
        for overwrite in (False, True):
            with self.subTest(overwrite=overwrite):
                self.state = workspace(self.root)
                before = deepcopy(tl._cur_task(self.state)['tracks'])
                update = self.process(overwrite=overwrite)
                task = tl._cur_task(self.state)
                self.assertEqual(task['active_track'], 't1' if overwrite else 't3')
                original = deepcopy(tl._active(task)['clips'])
                self.assertEqual(original[0]['main_id'], 2)
                mem = self.reopen(self.history({}, update['undo_push']))
                self.assertEqual(tl._active(tl._cur_task(self.state))['clips'], original)
                mem = self.history(mem, action='undo')
                track = tl._active(tl._cur_task(self.state))
                self.assertEqual([c['seg_ids'] for c in track['clips']], [[1], [2], [3]])
                self.assertEqual(track['frame_pins'], [.5])
                for i, clip in enumerate(track['clips'], 1):
                    self.assertIn(media._description(i), clip['description'])
                mem = self.history(mem, action='undo')
                self.assertEqual(tl._active(tl._cur_task(self.state))['clips'], before[1]['clips'])
                mem = self.history(mem, action='redo')
                self.history(mem, action='redo')
                task = tl._cur_task(self.state)
                self.assertEqual(tl._active(task)['clips'], original)
                self.assertEqual(task['tracks'][2]['clips'], before[2]['clips'])

    def test_commit_rejects_tampered_result_or_queue_and_cancel_after_staging(self):
        before = deepcopy(self.state)
        drain = scene_actions._drain_scene_progress
        for key in ('main_id', 'seg_ids', 'start', 'grades', 'vote', 'decision'):
            def tamper(*args):
                value = yield from drain(*args)
                if key == 'vote':
                    value[0]['anchors'][0]['supplements'][1]['margins'][0] = -50.
                elif key == 'decision':
                    value[0]['reviews'][1]['decision'] = '删除'
                else:
                    value[1][0][key] = {'main_id': 1, 'seg_ids': [1], 'start': .45, 'grades': {}}[key]
                return value
            with self.subTest(key=key), patch.object(scene_actions, '_drain_scene_progress', tamper):
                self.assertIn('校验不符', self.process(success=False)['log'])
                self.assertEqual(self.state, before)
        apply = self.ui._tl_update
        def late(*args, **kw):
            candidate = apply(*args, **kw)
            self.ui._TASK_JOBS['task1'].set()
            return candidate
        with patch.object(self.ui, '_tl_update', side_effect=late) as updated:
            self.process(success=False)
            updated.assert_called_once()
        self.assertEqual(self.state, before)

    def test_no_write_for_missing_evidence_mid_vote_cancel_or_model_fault(self):
        before = deepcopy(self.state)
        vote = self.client.vote
        for how in ('cancel', 'nan', 'disconnect'):
            def interrupt(top, bottom, prompt, phase):
                if phase == 'supplement':
                    if how == 'cancel':
                        self.ui._TASK_JOBS['task1'].set()
                    elif how == 'nan':
                        return float('nan')
                    else:
                        raise RuntimeError('fixture disconnect')
                return vote(top, bottom, prompt, phase)
            with self.subTest(how=how), patch.object(self.client, 'vote', side_effect=interrupt):
                self.process(success=False)
                self.assertEqual(self.state, before)

    def test_real_commit_respects_duration_and_count_without_truncating_a_group(self):
        for count, duration, expected in [(None, 10, 3), (1, None, 1), (2, 10, 2), (None, 12, 4)]:
            with self.subTest(count=count, duration=duration):
                self.state = workspace(self.root, 12)
                self.client = LocalAnswers(groups=[i // 3 + 1 for i in range(12)])
                self.process(count=count, duration=duration)
                clips = tl._active(tl._cur_task(self.state))['clips']
                self.assertEqual([c['main_id'] for c in clips], [2, 5, 8, 11][:expected])
                for i, clip in enumerate(clips):
                    self.assertEqual(clip['seg_ids'], [i*3 + 1, i*3 + 2, i*3 + 3])
                    self.assertEqual((clip['start'], clip['end']), (i*3, i*3 + 3))

    def test_manual_seam_and_reprocessing_never_restore_old_members(self):
        from highlight_agent import manual_physics
        task = tl._cur_task(self.state)
        task['_scene_prep']['seams'] = (.3,)
        for c in tl._active(task)['clips']:
            c['source'] = 'manual'
            c.pop('seg_ids')
        def measure(video, stamp, rows, **kw):
            return [dict(r, physical=media._clips([1])[0]['physical']) for r in rows]
        with patch.object(manual_physics, 'measure_cached', side_effect=measure) as measured:
            self.process()
            row, = tl._active(tl._cur_task(self.state))['clips']
            self.assertEqual((row['main_id'], row['seg_ids']), (2, [2, 3]))
            self.client = LocalAnswers(groups=[1])
            self.process()
            self.assertEqual(measured.call_args.args[2], [dict(idx=1, start=1., end=3.)])
            fresh, = tl._active(tl._cur_task(self.state))['clips']
            self.assertEqual((fresh['main_id'], fresh['seg_ids']), (1, [1]))
            self.assertEqual(self.client.pairs, [])

    def test_rejected_anchor_does_not_replace_track(self):
        self.client.accept = False
        update = self.process(overwrite=True)
        self.assertIn('已保留原轨道', update['log'])
        self.assertEqual([c['seg_ids'] for c in tl._active(tl._cur_task(self.state))['clips']], [[1], [2], [3]])
