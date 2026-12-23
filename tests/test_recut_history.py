"""Undo a preprocessing replacement as one track-local media transition."""
import copy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent.frontend import timeline_state as tl
from highlight_agent.agent import project_state as project


@unittest.skipUnless(importlib.util.find_spec('gradio'), 'requires editor')
class RecutHistory(unittest.TestCase):
    def setUp(self):
        from highlight_agent.preprocessing import prep_actions
        from highlight_agent.frontend import timeline_updates
        self.prep = prep_actions
        self.sync = timeline_updates.on_tl_sync
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.original = self.media('original')
        edit = tl.Track('t1', '剪辑1', 'edit', clips=[dict(start=7., end=10., description='手写')],
                        frame_pins=[9.], sel=0, selSet=[0]).to_dict()
        task = tl.Task('task1', '工程', self.original, input_path=self.original, duration=10., fps=25.,
                       kept_pts=[8.], tracks=[tl._source_track(), edit], active_track='t1',
                       global_description='原始描述', track_seq=1).to_dict()
        self.state = dict(tasks=[task], active_task='task1', _source={'workspace': True})
        self.ui = SimpleNamespace(time=time, SCENE_LAB=True, _TASK_JOBS={}, _busy=lambda _: False,
                                  _edit_state=lambda state: state, _btns_upd=lambda _: {},
                                  _render_task=lambda task, _: ('html', task['video_path']),
                                  _selected_info=lambda task: tl._active(task)['clips'])
        for key in ('tl_state', 'tl_html', 'prep_state', 'monitor', 'undo_push', 'clip_info', 'log_all'):
            setattr(self.ui, key, key)
        self.cursor = {}
        self.n = 0

    @property
    def task(self):
        return self.state['tasks'][0]

    def media(self, name):
        path = self.home / (name + '.mp4')
        path.write_bytes(name.encode())
        return str(path)

    def prepare(self, name, short=True, cancel=False, fail=False, unbound=False, track_id='t1', same_clean=True):
        video = self.media(name)
        end = 4. if short else 10.
        data = dict(video=video, stamp=tl._local_stamp(video), seams=[2.] if short else [],
                    clips=[dict(idx=1, start=0., end=end, physical=dict(blur='低', motion='低', shake='低'))])
        job = SimpleNamespace(source=self.state['_source'], is_set=lambda: cancel,
                              scene_basis=tl._scene_basis(self.task), scene_measurement=data)
        if unbound:
            del job.scene_measurement
        self.ui._TASK_JOBS[self.task['id']] = job
        stats = dict(orig_duration=10., clean_duration=end, good_intervals=[[0., 2.], [8., 10.]] if short else [[0., 10.]])
        if fail:
            stats['clean_duration'] = 2.
        p = dict(orig=self.original, proxy=video, prepared=data, start_video=self.task['video_path'],
                 stats=stats, same_clean=same_clean)
        media = dict(video_path=video, duration=end, fps=30. if short else 25., kept_pts=[], thumbs=[name])
        before = copy.deepcopy(self.state)
        with patch.object(self.prep, '_probe_prepared_media', return_value=(media, None)):
            out = self.prep.send_to_editing(self.ui, p, self.original, self.state, self.task['id'], track_id)
        self.assertEqual(before, self.state)
        if fail or cancel or unbound:
            self.assertNotIn('undo_push', out)
            self.assertNotIn('tl_state', out)
            return
        self.state = out['tl_state']
        snap = json.loads(out['undo_push'])['snap']
        if track_id == 'source':
            return snap
        self.assertEqual(set(snap), {'task_id', 'track_id', 'kind', 'token'})
        self.assertEqual(snap['kind'], 'recut')
        return snap

    def replay(self, snap, undo=True, reject=False, **changes):
        self.n += 1
        payload = dict(snap, undo=undo, n=self.n, base=[[c['start'], c['end']] for c in tl._active(self.task)['clips']])
        payload.update(changes)
        before = copy.deepcopy((self.state, self.cursor))
        out = self.sync(self.ui, json.dumps(payload), self.state, self.cursor)
        if reject:
            self.assertNotIn('tasks', out['tl_state'])
            self.assertEqual((self.state, self.cursor), before)
        else:
            self.assertEqual(out['monitor'], self.task['video_path'])
            self.assertEqual(out['clip_info'], tl._active(self.task)['clips'])

    def view(self, undo, redo=()):
        key = self.task['id'] + '|t1'
        mem = {key: dict(undo=list(map(json.dumps, undo)), redo=list(map(json.dumps, redo)))}
        return dict(task_id=self.task['id'], track_id='t1', t=0, zoom=1, scroll=0, rate=1,
                    loop=False, sel=0, selSet=[0], kfSel=-1, mem=mem)

    def test_preprocessing_from_source_creates_a_track_and_leaves_the_original_intact(self):
        from functools import partial
        from highlight_agent.frontend import source_actions
        self.ui._edl_undo_msg = partial(tl._edl_undo_msg, self.ui)
        self.ui.track_sel = 'track_sel'
        self.task['active_track'] = 'source'
        self.task['tracks'][0]['frame_pins'] = [8.]
        prior = copy.deepcopy(self.task['tracks'])
        snap = self.prepare('short', track_id='source')
        self.assertEqual(self.task['tracks'][:-1], prior)
        self.assertEqual((self.task['active_track'], self.task['duration']), ('t2', 4.))
        self.assertEqual(snap['track_id'], 't2')
        self.assertNotIn('frame_pins', tl._active(self.task))
        source_actions.on_track_sel(self.ui, '默认', self.state)
        self.assertEqual((self.task['video_path'], self.task['duration']), (self.original, 10.))
        self.assertEqual(tl._active(self.task)['frame_pins'], [8.])

    def test_same_basis_and_shorter_undo_both_directions(self):
        first = self.prepare('same', short=False)
        self.assertEqual(tl._active(self.task)['frame_pins'], [9.])
        second = self.prepare('short')
        self.assertNotIn('frame_pins', tl._active(self.task))
        self.assertEqual(self.task['kept_pts'], [])
        self.replay(first, reject=True)
        self.replay(second)
        self.assertEqual(self.task['duration'], 10.)
        self.assertEqual(self.task['kept_pts'], [8.])
        self.assertEqual(self.task['thumbs'], ['same'])
        self.replay(first)
        self.assertEqual(self.task['video_path'], self.original)
        self.assertNotIn('_scene_timing', self.task)
        self.assertEqual(self.task['global_description'], '原始描述')
        self.assertEqual(tl._active(self.task)['clips'][0]['description'], '手写')
        self.replay(first, False)
        self.replay(second, False)
        self.assertEqual((self.task['fps'], self.task['duration']), (30., 4.))
        self.assertEqual(self.task['_scene_timing']['seams'], [2.])
        self.assertEqual(self.task['thumbs'], ['short'])

    def test_changed_clean_bytes_even_with_same_timing_detach_pins_and_restore_on_undo(self):
        self.prepare('old', short=False)
        step = self.prepare('replacement', short=False, same_clean=False)
        self.assertNotIn('frame_pins', tl._active(self.task))
        self.assertEqual(self.task['kept_pts'], [])
        self.replay(step)
        self.assertEqual(tl._active(self.task)['frame_pins'], [9.])
        self.assertEqual(self.task['kept_pts'], [8.])

    def test_cold_restore_and_per_revision_bounds(self):
        first = self.prepare('same', short=False)
        second = self.prepare('short')
        pin = dict(task_id='task1', track_id='t1', kind='pin', index=0, at=9., added=True)
        old = dict(task_id='task1', track_id='t1', edl=[dict(start=8., end=10.)], kf=[9.])
        with self.assertRaises(ValueError):
            project.pack(self.state, self.view([second, pin]))
        doc, media = project.pack(self.state, self.view([old, first, pin, second]))
        self.assertNotIn(str(self.home.name), json.dumps(doc))
        self.assertNotIn('_scene_prep', json.dumps(doc))
        self.state, view = project.unpack(doc, media, lambda _: 'task2')
        self.assertNotIn('timeline', json.dumps(view))
        undo = list(map(json.loads, view['mem']['task2|t1']['undo']))
        self.replay(undo.pop())
        self.assertNotIn('_scene_prep', self.task)
        self.assertEqual(tl._active(self.task)['frame_pins'], [9.])
        second['task_id'] = 'task2'
        self.state, view = project.unpack(*project.pack(self.state, self.view(undo, [second])), lambda _: 'task3')
        self.replay(json.loads(view['mem']['task3|t1']['redo'][0]), False)
        self.assertEqual(self.task['duration'], 4.)

    def test_untrusted_fields_stale_media_and_failed_runs_leave_both_stacks(self):
        snap = self.prepare('short')
        self.prepare('cancel', cancel=True)
        self.prepare('failed', fail=True)
        self.prepare('unbound', unbound=True)
        for invalid in (dict(video_path=self.original), dict(track_id='source'), dict(task_id='task9'),
                        dict(token='0' * 32), dict(base=[]), dict(undo=1), dict(n=0)):
            with self.subTest(keys=list(invalid)):
                if 'undo' in invalid:
                    self.replay(snap, undo=1, reject=True)
                else:
                    self.replay(snap, reject=True, **invalid)
        for injected in (dict(token='0' * 32), dict(timeline={'video_path': self.original}), dict(track_id='t2')):
            with self.assertRaises(ValueError):
                project.pack(self.state, self.view([{**snap, **injected}]))
        Path(self.original).write_bytes(b'replaced original')
        self.replay(snap, reject=True)

    def test_branch_and_trim_only_persist_reachable_media(self):
        self.prepare('first')
        second = self.prepare('second', short=False)
        self.replay(second)
        third = self.prepare('third')
        self.replay(second, False, reject=True)
        doc, paths = project.pack(self.state, self.view([third]))
        self.assertEqual(sum(k.startswith('recut_') for k in paths), 1)
        self.assertNotIn('second.mp4', str(paths))
        _, trimmed = project.pack(self.state, self.view([]))
        self.assertFalse(any(k.startswith('recut_') for k in trimmed))
        self.assertEqual(len(doc['view']['mem']['task1|t1']['undo']), 1)

    def test_cold_structural_replay_does_not_reapply_another_tracks_old_timebase(self):
        from highlight_agent.frontend import source_actions
        before = self.task
        with_second = dict(before)
        track = tl._new_edit_track(with_second, [dict(start=8., end=9.)])
        with_second.update(tracks=before['tracks'] + [track], active_track='t2')
        creation = json.loads(tl._tracks_undo_msg(self.ui, before, with_second))['snap']
        with_second['active_track'] = 't1'
        self.state['tasks'][0] = with_second
        recut = self.prepare('short')
        view = self.view([recut])
        view['mem']['task1|t2'] = dict(undo=[json.dumps(creation)], redo=[])
        self.state, view = project.unpack(*project.pack(self.state, view), lambda _: 'task2')
        protected = copy.deepcopy(tl._active(self.task))
        source_actions.on_track_sel(self.ui, '剪辑2', self.state)
        self.assertEqual(self.task['duration'], 10.)
        creation = json.loads(view['mem']['task2|t2']['undo'][0])
        data = dict(creation['before'], n=1, removed=creation['after']['tracks'][-1], destination='t1')
        out = source_actions.on_tl_tracks_sync(self.ui, json.dumps(data), self.state, self.cursor)
        self.assertIn('tasks', out['tl_state'])
        self.assertEqual(self.task['duration'], 4.)
        self.assertEqual(tl._active(self.task), protected)
        self.replay(json.loads(view['mem']['task2|t1']['undo'][0]))
        self.assertEqual(self.task['duration'], 10.)
        self.assertEqual(tl._active(self.task)['frame_pins'], [9.])

    def test_record_limit_and_invalid_project_revision(self):
        steps = []
        for i in range(project._MAX_STACK + 1):
            candidate = dict(self.task)
            message = tl._recut_undo_msg(self.ui, self.task, candidate)
            steps.append(json.loads(message)['snap'])
            self.state['tasks'][0] = candidate
        self.assertEqual(len(self.task['_recuts']['t1']['undo']), project._MAX_STACK)
        with self.assertRaises(ValueError):
            project.pack(self.state, self.view(steps))
        doc, media = project.pack(self.state, self.view(steps[1:]))
        stack = doc['view']['mem']['task1|t1']['undo']
        raw = json.loads(stack[-1])
        for bad in (dict(timeline=dict(raw['timeline'], video_path='other.mp4')),
                    dict(track=dict(raw['track'], frame_pins=[14.])),
                    dict(track=dict(raw['track'], id='t2')), dict(token='../../path')):
            stack[-1] = json.dumps(dict(raw, **bad))
            with self.assertRaises(ValueError):
                project.unpack(doc, media, lambda _: 'task2')

    def test_disk_project_restores_media_and_both_directions_without_analysis_credentials(self):
        from highlight_agent.frontend import project_actions, source_actions
        from highlight_agent.agent import project_store
        first = self.prepare('long', short=False)
        second = self.prepare('short')
        self.replay(second)
        self.task['global_description'] = '大船经过码头'
        doc, paths = project.pack(self.state, self.view([first], [second]))
        # 只验证存储层的容器头和字节回读，不启动解码器。
        for name in set(paths.values()):
            p = Path(name)
            p.write_bytes(b'\x00\x00\x00\x18ftypisom' + p.read_bytes())
        saved = project_store.save_project(str(self.home), '重切轨道', doc, paths)
        document, media = project_store.load_project(str(self.home), saved)
        cache = SimpleNamespace(move_resource_to_block_cache=lambda p: p,
                                postprocess=lambda p: SimpleNamespace(path=p))
        ui = SimpleNamespace(**{**vars(self.ui), 'video': cache, 'monitor': cache}, RUNS_DIR=str(self.home),
                             _ensure_thumb_strip=lambda *a, **kw: [], _new_task_id=lambda state: 'task2',
                             _task_tabs_html=lambda state: '')
        view, ready = project_actions._restored_workspace(ui, document, media)
        self.state = ready['state']
        self.assertEqual(self.task['global_description'], '大船经过码头')
        self.assertNotIn('_scene_prep', self.task)
        source_actions.on_track_sel(self.ui, '默认', self.state)
        self.assertTrue(Path(self.task['video_path']).read_bytes().endswith(b'original'))
        source_actions.on_track_sel(self.ui, '剪辑1', self.state)
        self.assertTrue(Path(self.task['video_path']).read_bytes().endswith(b'long'))
        history = view['mem']['task2|t1']
        redo = json.loads(history['redo'][0])
        self.replay(redo, False)
        self.assertEqual(self.task['duration'], 4.)
        self.assertTrue(Path(self.task['video_path']).read_bytes().endswith(b'short'))
        self.replay(redo)
        self.replay(json.loads(history['undo'][0]))
        self.assertEqual(tl._active(self.task)['frame_pins'], [9.])
        self.assertTrue(Path(self.task['video_path']).read_bytes().endswith(b'original'))

    def commit_summary(self, rows, summary, overwrite=True, current=True):
        from functools import partial
        from highlight_agent.advanced import scene_actions
        from highlight_agent.frontend import timeline_updates, timeline_view
        ui = self.ui
        ui._task_tabs_html = lambda state: ''
        ui._tl_update = partial(timeline_updates._tl_update, ui)
        ui._tracks_undo_msg = partial(tl._tracks_undo_msg, ui)
        ui._edl_undo_msg = partial(tl._edl_undo_msg, ui)
        ui._selected_info = partial(timeline_view._selected_info, ui)
        ui._clip_info_html = lambda clip, *args, **kwargs: clip['description']
        prepared = self.task['_scene_prep']
        from highlight_agent.advanced.scene_anchor import fingerprint
        result = dict(summary=summary, scenes=[{}], edl=rows,
                      reviews=[dict(idx=c['idx']) for c in prepared['clips']])
        value = result, rows, str(self.home), prepared
        binding = (scene_actions._selection_input(result, prepared, str(self.home)),
                   json.dumps(rows), (None, None), fingerprint(rows))
        before = copy.deepcopy(self.state)
        with patch.object(scene_actions.device_ui, 'usage', return_value=''):
            update, = scene_actions._commit_scene_selection(
                ui, value, lambda: current, lambda msg: dict(log=msg), 'cloud', False, '预切片',
                prepared, self.state, 'task1', 't1', overwrite, [], None, None, binding=binding)
        self.assertEqual(before, self.state)
        return update

    def test_original_summary_new_track_selection_and_source_replacement(self):
        from highlight_agent.frontend import source_actions, timeline_updates
        self.prepare('short')
        rows = [dict(start=0., end=2., description='切片内容')]
        summary = '船驶过湖面 & <b>回航</b>'
        update = self.commit_summary(rows, summary, overwrite=False)
        self.assertIn('全局描述', update['clip_info']['value'])
        self.assertIn('&lt;b&gt;回航&lt;/b&gt;', update['clip_info']['value'])
        self.state = update['tl_state']
        self.assertEqual(self.task['active_track'], 't2')
        for i in (0, -1):
            click = dict(task_id='task1', track_id='t2', idx=i, selSet=[] if i < 0 else [i])
            card = timeline_updates.on_tl_click(self.ui, click, self.state)['clip_info']['value']
            self.assertEqual('全局描述' in card, i < 0)
            self.assertEqual('切片内容' in card, i == 0)
        source_actions.on_track_sel(self.ui, '剪辑1', self.state)
        self.assertNotIn('global_description', self.task)
        source_actions.on_track_sel(self.ui, '剪辑2', self.state)
        self.assertEqual(self.task['global_description'], summary)
        self.ui._new_task_id = lambda state: 'task2'
        source_actions._update_source(self.ui, self.state, self.task, self.media('other'), dict(duration=5, fps=24))
        for key in ('global_description', '_track_media', '_recuts'):
            self.assertNotIn(key, self.task)

    def test_empty_edl_preserves_edit_and_stacks_but_stale_summary_is_ignored(self):
        from highlight_agent.frontend import timeline_view
        step = self.prepare('short')
        tl._set_selection(tl._active(self.task), {})
        self.assertNotIn('tl_state', self.commit_summary([], '已过期', current=False))
        with patch.object(self.ui, '_render_task', timeline_view._render_task), \
                patch.object(timeline_view.frame_tools, 'clip_bounds', return_value=None):
            update = self.commit_summary([], '平静的湖面')
        self.assertRegex(update['tl_html'], r"data-summary-key='[0-9a-f]{64}'")
        self.assertNotIn('平静的湖面', update['tl_html'])
        self.assertNotIn('undo_push', update)
        self.assertIn('平静的湖面', update['clip_info']['value'])
        target, = update['tl_state']['tasks']
        self.assertEqual(target['tracks'], self.task['tracks'])
        self.assertEqual(target['_recuts'], self.task['_recuts'])
        view = dict(self.view([step]), sel=-1, selSet=[])
        saved, _ = project.unpack(*project.pack(update['tl_state'], view), lambda _: 'task2')
        self.assertEqual(saved['tasks'][0]['global_description'], '平静的湖面')

    def test_overwrite_summary_is_not_shared_with_source(self):
        from highlight_agent.frontend import source_actions
        self.prepare('short')
        update = self.commit_summary([dict(start=0., end=2., description='回航')], '小船绕岛')
        self.state = update['tl_state']
        self.assertEqual(self.task['active_track'], 't1')
        self.assertIn('小船绕岛', update['clip_info']['value'])
        source_actions.on_track_sel(self.ui, '默认', self.state)
        self.assertEqual(self.task['video_path'], self.original)
        self.assertEqual(self.task['global_description'], '原始描述')
