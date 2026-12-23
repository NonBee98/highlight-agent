"""离线回放阶段二：真实场景协议、提交、双栈与工程文件；不加载模型或解码器。"""
import copy
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import clip_notes
from highlight_agent.frontend import nle_state, timeline_state as tl
from highlight_agent.advanced import scene_ui
from highlight_agent.agent import project_state, project_store
from highlight_agent.advanced import scene_backend


PHYSICAL = dict(blur='低', motion='中', shake='低')
USER = '手写备注\n第二行'


class SceneObservations(unittest.TestCase):
    def setUp(self):
        from highlight_agent import manual_physics
        from highlight_agent.advanced import scene_actions
        from highlight_agent.frontend import timeline_updates, timeline_view
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        video = self.root / 'sample.mp4'
        video.write_bytes(b'\0\0\0\x10ftypisom0000')  # 工程存储只验证容器头
        refs = [dict(idx=i, start=(i-1)*12, end=i*12, physical=PHYSICAL.copy()) for i in (1, 2, 3)]
        prepared = dict(task_id='task1', track_id='t1', video=str(video), stamp=scene_ui._stamp(video),
                        clips=refs, seams=())
        clips = scene_ui.prep_edl(prepared)
        clips[1].update(description=USER, tags={'scene_type': '风景'})
        track = tl.Track('t1', '原轨', 'edit', clips, sel=1, selSet=[1], frame_pins=[5.]).to_dict()
        other = dict(copy.deepcopy(track), id='t2', name='旁轨')
        task = tl.Task('task1', '湖面', str(video), tracks=[tl._source_track(), track, other],
                       active_track='t1', duration=36, fps=25, input_path=str(video)).to_dict()
        task['_scene_prep'] = prepared
        self.state = dict(tasks=[task], active_task='task1', _source={})
        self.seen = []
        self.round = '首轮'
        self.pick = 2
        self.merge = False
        self.calls = []
        ui = self.ui = SimpleNamespace(
            SCENE_LAB=True, ROUTE_KEY={'d':'d', 'f':'f'}, RUNS_DIR=str(self.root), _SCENE_CLOUD='云端',
            _job_lock=threading.RLock(), _TASK_JOBS={}, time=time, _warm_enabled=lambda: False,
            _wemm_issue=lambda ev: None, _busy=lambda task: False, _edit_state=dict, undo_push=object(),
            _selected_info=lambda task: tl._active(task)['sel'], _task_tabs_html=lambda state: '',
            _render_task=timeline_view._render_task, _btns_upd=lambda state: {})
        ui._job_register = self.register
        ui._job_finish = lambda tid, ev: ui._TASK_JOBS.pop(tid)
        ui._tl_update = partial(timeline_updates._tl_update, ui)
        ui._scene_events = partial(scene_actions._scene_events, ui)
        ui._edl_undo_msg = partial(tl._edl_undo_msg, ui)
        ui._tracks_undo_msg = partial(tl._tracks_undo_msg, ui)
        enter = self.enterContext
        enter(patch.object(scene_actions.device_ui, 'check_device'))
        enter(patch.object(scene_actions.device_ui, 'usage', return_value=''))
        enter(patch.object(scene_backend, '_resolve_scene_client', self.client))
        enter(patch.object(scene_backend, '_invoke', self.answer))
        enter(patch.object(manual_physics, 'measure_cached',
                           lambda video, stamp, rows, **kw: [dict(row, physical=PHYSICAL) for row in rows]))

    def register(self, tid, source):
        self.ev = self.ui._TASK_JOBS[tid] = threading.Event()
        self.ev.source = source
        return self.ev

    def client(self, stack, mode, *args):
        panels = SimpleNamespace(check=lambda: None)
        compare = scene_backend._PairCallback(None, panels, None) if mode == 'wemm' else None
        return None, compare

    def answer(self, client, video, selected, row, folder, tag, cancel):
        self.calls.append(row)
        if row['stage'] == 1:
            self.ids = row['ids']
            data = {'概要': '湖上白鹭', '事件': [['风景', '白鹭起飞']]}
        elif row['stage'] == 2:
            idx, = row['ids']
            if row['max_new_tokens'] == 192:
                self.seen.extend(selected)
                data = {'开头': f'{self.round}白鹭{idx}', '后面': '展翅'}
            else:
                match = idx in (1, 2) if self.merge else idx == 2
                data = {'类别': '风景', '事件号': int(match), '画面数': 1,
                        '主体可辨度': '良好', '信息价值': '无', '画面表现': '良好'}
        elif '逐片评价' in row['prompt']:
            data = {str(i): ['中等' if self.merge else '良好', '良好'] for i in self.ids}
        elif '复核这些相邻残片' in row['prompt']:
            data = {'互补': '是', '描述': '白鹭从岸边起飞', '画面数': 1, '完整性': '良好', '综合': '良好',
                    '主体可辨度': '良好', '信息价值': '无', '画面表现': '良好'}
        else:
            data = {'入选': [1, 2] if self.merge else ([self.pick] if self.pick else []), '理由': '完整起飞'}
        row['answer'] = json.dumps(data, ensure_ascii=False)
        return row['answer']

    def process(self, *, overwrite=False, route='f', duration=None, success=True):
        from highlight_agent.advanced import agent_actions
        from highlight_agent import processing_jobs
        worker = partial(agent_actions._agent_events, self.ui, overwrite_track=overwrite)
        stream = processing_jobs._job_stream(self.ui, self.state, False, 'start_btn', worker,
            tl._cur_task(self.state)['video_path'], route, 0, None, duration, False, None, progress=None)
        updates = list(stream)
        self.assertFalse(self.ui._TASK_JOBS)
        changed = [u for u in updates if 'tl_state' in u or 'undo_push' in u]
        if not success:
            self.assertEqual(changed, [])
            return
        self.assertEqual(len(changed), 1, [u.get('log') for u in updates])
        update, = changed
        self.state = update['tl_state']
        return update

    def check_observed(self):
        track = tl._active(tl._cur_task(self.state))
        self.assertEqual((track['id'], track['sel'], track['frame_pins']), ('t1', 1, [5.]))
        self.assertEqual(len(track['clips']), 3)
        for i, c in enumerate(track['clips'], 1):
            text = f'开头：{self.round}白鹭{i}；后面：展翅'
            note = USER if i == 2 else ''
            self.assertEqual(c['description'], (note+'\n' if note else '')+text)
            self.assertEqual(clip_notes._user_note(c), note)
            self.assertEqual((c['start'], c['end'], c['seg_ids']), ((i-1)*12, i*12, [i]))
            self.assertNotIn('grades', c)

    def reopen(self, mem):
        task = tl._cur_task(self.state)
        track = tl._active(task)
        view = dict(task_id=task['id'], track_id=track['id'], sel=track['sel'], selSet=track.get('selSet', []),
                    kfSel=-1, zoom=1, scroll=0, rate=1, t=0, loop=False, mem=mem)
        doc, media = project_state.pack(self.state, view)
        saved = project_store.save_project(str(self.root), '阶段二', doc, media)
        doc, media = project_store.load_project(str(self.root), saved)
        self.state, view = project_state.unpack(doc, media, lambda state: 'task9')
        self.assertNotIn('_scene_prep', tl._cur_task(self.state))
        return view['mem']

    def test_valid_empty_result_and_limit_keep_original_cuts(self):
        original = copy.deepcopy(self.state)
        for pick, duration in ((0, None), (2, 10)):
            with self.subTest(pick=pick):
                self.state = copy.deepcopy(original)
                self.pick = pick
                update = self.process(duration=duration)
                self.check_observed()
                self.assertEqual(json.loads(update['undo_push'])['snap']['edl'], original['tasks'][0]['tracks'][1]['clips'])
                self.assertEqual(tl._cur_task(self.state)['global_description'], '湖上白鹭')
                self.assertEqual(len(tl._cur_task(self.state)['tracks']), 3)

    def test_merge_uses_final_description_not_stage_two_notes(self):
        self.merge = True
        self.process(route='d')
        task = tl._cur_task(self.state)
        result, = tl._active(task)['clips']
        self.assertEqual(result['description'], USER+'\n白鹭从岸边起飞')
        self.assertEqual(result['seg_ids'], [1, 2])
        self.assertIn('白鹭3', task['tracks'][1]['clips'][2]['description'])
        self.assertEqual(task['tracks'][2]['clips'][2]['description'], '')

    def test_reprocess_after_reopen_and_edit_does_not_consume_old_answers(self):
        self.pick = 0
        self.process()
        self.reopen({})
        self.check_observed()
        self.seen.clear()
        self.calls.clear()
        self.round = '次轮'
        self.process(route='d', overwrite=True)
        self.assertEqual([c['idx'] for c in self.seen], [1, 2, 3])
        self.assertTrue(all(set(c) == {'idx', 'start', 'end', 'physical'} for c in self.seen))
        self.assertNotIn('首轮', str(self.calls))
        self.assertNotIn('手写备注', str(self.calls))
        self.check_observed()
        task = tl._cur_task(self.state)
        clips = tl._active(task)['clips']
        clips[1]['description'] = clips[1]['description'].replace('展翅', '手写修正')
        cuts = tl._sanitize_user_edl(self.ui, '[{"start":12,"end":31}]', 36, clips)
        self.assertIn('手写修正', cuts[0]['description'])
        self.assertNotIn('白鹭3', cuts[0]['description'])
        tl._active(task)['clips'] = cuts
        self.seen.clear()
        self.process()
        self.assertEqual([(c['idx'], c['start'], c['end']) for c in self.seen], [(1, 12, 31)])

    def test_failure_and_cancellation_are_atomic(self):
        original = copy.deepcopy(self.state)
        with patch.object(scene_backend, '_invoke', side_effect=RuntimeError('无效答复')):
            self.process(success=False)
        self.assertEqual(self.state, original)
        write = self.ui._tl_update
        def cancel(*args, **kwargs):
            candidate = write(*args, **kwargs)
            self.ev.set()
            return candidate
        with patch.object(self.ui, '_tl_update', side_effect=cancel) as late:
            self.process(success=False)
        late.assert_called_once()
        self.assertEqual(self.state, original)

    def test_wrong_track_changed_bounds_and_media_expire(self):
        original = copy.deepcopy(self.state)
        analyze = scene_backend.analyze
        for cause in ('track', 'bounds', 'media', 'expired'):
            self.state = copy.deepcopy(original)
            task = tl._cur_task(self.state)
            video = Path(task['video_path'])
            task['_scene_prep']['stamp'] = scene_ui._stamp(video)
            def stale(*args, **kwargs):
                result = analyze(*args, **kwargs)
                if cause == 'track':
                    task['active_track'] = 't2'
                elif cause == 'bounds':
                    tl._active(task)['clips'][0]['start'] = .001
                elif cause == 'media':
                    video.write_bytes(video.read_bytes()+b'x')
                else:
                    self.state['_source']['expired'] = True
                return result
            with self.subTest(cause=cause), patch.object(scene_backend, 'analyze', side_effect=stale) as called:
                self.process(success=False)
                called.assert_called_once()
                self.assertFalse(any('auto_lines' in c for t in task['tracks'] for c in t['clips']))

    def history(self, mem, message='', action=None):
        # 实际双栈代码；替换 DOM 与传输，回放命令仍由编辑器的 Python 入口校验。
        from highlight_agent.frontend import source_actions, timeline_updates
        task = tl._cur_task(self.state)
        track = tl._active(task)
        request = dict(mem=mem, msg=message, action=action, task=task['id'], track=track,
                       tracks=[t['id'] for t in task['tracks']])
        js = r"""
const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const window = {NLE:{mem:data.mem}, addEventListener(){}};
const document = {addEventListener(){}, querySelector(s){
    return s.startsWith('#undo_push') ? {value:data.msg} : null;
}};
const framePending=null, projectOp=null, restorePending=null, drag=null;
""" + nle_state.STATE_JS + r"""
const S=window.NLE, t=data.track;
const w = {dataset:{taskId:data.task, trackId:t.id, trackIds:JSON.stringify(data.tracks)},
    querySelector(s){return {textContent:JSON.stringify(s==='.tl-data'?t.clips:[])};}};
wrap = () => w;
function editingLocked(){return false;}
let payload, channel;
submitTimeline = (w,id,cmd,ack) => {payload={...cmd,n:1}; channel=id; ack();};
S.curTrack=data.task+'|'+t.id;
S.sel=t.sel; S.selSet=new Set(t.selSet);
Object.assign(S, historyFor(data.task,t.id));
receiveHistory(); receiveHistory();
if (data.action==='undo') doUndo();
if (data.action==='redo') doRedo();
process.stdout.write(JSON.stringify({mem:S.mem, payload, channel}));
"""
        reply = subprocess.run(['node', '--jitless', '-e', js], input=json.dumps(request), text=True,
                               capture_output=True, timeout=10)
        self.assertEqual(reply.returncode, 0, reply.stderr)
        result = json.loads(reply.stdout)
        if action:
            callback = {'tl_tracks_sync': source_actions.on_tl_tracks_sync, 'tl_sync': timeline_updates.on_tl_sync}
            output = callback[result['channel']](self.ui, json.dumps(result['payload']), self.state)
            self.assertIn('tasks', output['tl_state'])
            self.state = output['tl_state']
        return result['mem']

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_both_history_steps_after_save_and_reopen(self):
        original = copy.deepcopy(self.state)
        for overwrite in (True, False):
            with self.subTest(overwrite=overwrite):
                self.state = copy.deepcopy(original)
                update = self.process(overwrite=overwrite)
                result = tl._active(tl._cur_task(self.state))
                self.assertEqual(result['id'], 't1' if overwrite else 't3')
                self.assertEqual([c['seg_ids'] for c in result['clips']], [[2]])
                self.assertEqual(clip_notes._user_note(result['clips'][0]), USER)
                mem = self.history({}, update['undo_push'])
                self.assertEqual(sum(len(h['undo']) for h in mem.values()), 2)
                if overwrite:
                    mem = self.reopen(mem)
                mem = self.history(mem, action='undo')
                self.check_observed()
                if not overwrite:
                    mem = self.reopen(mem)
                mem = self.history(mem, action='undo')
                self.assertEqual(tl._active(tl._cur_task(self.state))['clips'], original['tasks'][0]['tracks'][1]['clips'])
                mem = self.history(mem, action='redo')
                self.check_observed()
                self.history(mem, action='redo')
                task = tl._cur_task(self.state)
                self.assertEqual(tl._active(task)['clips'], result['clips'])
                self.assertEqual(task['tracks'][2]['clips'], original['tasks'][0]['tracks'][2]['clips'])

    def test_reprocess_the_highlight_only_and_keep_its_final_text(self):
        self.merge = True
        self.process(route='d')
        before = copy.deepcopy(tl._cur_task(self.state)['tracks'][:3])
        self.seen.clear()
        self.merge = False
        self.round = '再次'
        self.process()
        task = tl._cur_task(self.state)
        self.assertEqual([(r['idx'], r['start'], r['end']) for r in self.seen], [(1, 0, 24)])
        self.assertEqual(task['tracks'][:3], before)
        clip, = tl._active(task)['clips']
        self.assertIn('白鹭从岸边起飞', clip['description'])
        self.assertIn('再次白鹭1', clip['description'])
        self.assertEqual(clip_notes._user_note(clip), USER)

    def test_no_observations_partial_and_tampered_answers(self):
        from highlight_agent.advanced import scene_actions
        analyze = scene_backend.analyze
        def without(*args, **kwargs):
            result = analyze(*args, **kwargs)
            for row in result['reviews']:
                del row['description']
            return result
        original = copy.deepcopy(self.state)
        with patch.object(scene_backend, 'analyze', side_effect=without):
            update = self.process(route='d')
        self.assertNotIn('prior', json.loads(update['undo_push']))
        self.assertEqual(tl._cur_task(self.state)['tracks'][1], original['tasks'][0]['tracks'][1])
        self.state = copy.deepcopy(original)
        def partial_answer(*args, **kwargs):
            result = analyze(*args, **kwargs)
            del result['reviews'][-1]['description']
            return result
        with patch.object(scene_backend, 'analyze', side_effect=partial_answer):
            self.process(route='d', success=False)
        drain = scene_actions._drain_scene_progress
        def tamper(*args):
            value = yield from drain(*args)
            value[0]['reviews'][-1]['description'] = '已偷换'
            return value
        with patch.object(scene_actions, '_drain_scene_progress', tamper):
            self.process(success=False)
        self.assertEqual(self.state, original)

    def test_hand_edits_duplicate_text_and_fixed_attributes(self):
        from highlight_agent.frontend import clip_details
        self.pick = 0
        self.process()
        track = tl._active(tl._cur_task(self.state))
        clip = track['clips'][1]
        text = clip['description']
        self.ui._scene_card = partial(clip_details._scene_card, self.ui)
        def edit(c, desc):
            payload = dict(task_id='task1', track_id='t1', idx=1, n=1, start=12, end=24,
                           tags=c['tags'], grades=dict.fromkeys(scene_ui.GRADES, ''), desc=desc)
            return clip_details._manual_clip(self.ui, c, payload)[0]
        track['clips'][1] = edit(edit(clip, USER), text)
        self.assertEqual(clip_notes._user_note(track['clips'][1]), text)
        self.round = '次轮'
        self.process()
        updated = tl._active(tl._cur_task(self.state))['clips'][1]
        self.assertIn(text, updated['description'])
        self.assertIn('次轮白鹭2', updated['description'])
        manual = clip_notes._with_physical(dict(source='manual', description=USER), PHYSICAL)
        observed = clip_notes._with_observation(manual, '白鹭起飞')
        self.assertEqual(clip_notes._with_observation(observed, '白鹭起飞'), observed)
        self.assertEqual(observed['description'].count('【固定属性】'), 1)
        self.assertEqual(clip_notes._user_note(observed), USER)

    def test_background_target_and_out_of_order_review_ids(self):
        other = copy.deepcopy(tl._cur_task(self.state))
        other.pop('_scene_prep')
        other.update(id='task2', name='前台')
        self.state['tasks'].append(copy.deepcopy(other))
        analyze = scene_backend.analyze
        def switch(*args, **kwargs):
            result = analyze(*args, **kwargs)
            result['reviews'].reverse()
            self.state['active_task'] = 'task2'
            return result
        with patch.object(scene_backend, 'analyze', side_effect=switch):
            update = self.process(route='d')
        self.assertNotIn('tl_html', update)
        self.assertEqual(tl._cur_task(self.state), other)
        self.assertEqual(json.loads(update['undo_push'])['prior']['task_id'], 'task1')
        clips = self.state['tasks'][0]['tracks'][1]['clips']
        for i, c in enumerate(clips, 1):
            self.assertIn(f'白鹭{i}', c['description'])
