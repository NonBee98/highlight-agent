"""Structural replay must apply one delta to the live task, not restore a stale table."""
import copy
from functools import partial
import importlib.util
import json
import time
from types import SimpleNamespace
import unittest

from highlight_agent.frontend import timeline_state as timeline
from highlight_agent.agent import project_state as projects


@unittest.skipUnless(importlib.util.find_spec('gradio'), 'requires editor')
class HistoryReplay(unittest.TestCase):
    def setUp(self):
        from highlight_agent.frontend import frame_actions, source_actions
        self.ui = SimpleNamespace(time=time, _busy=lambda _: False, _btns_upd=lambda _: {},
                                  _selected_info=lambda _: {}, _render_task=lambda *_: ('timeline', None))
        for fn in (timeline._edit_state, timeline._tracks_undo_msg, source_actions.on_add_track,
                   source_actions.on_track_sel, source_actions.on_del_track, source_actions.on_tl_tracks_sync,
                   frame_actions.on_frame_edit):
            setattr(self.ui, fn.__name__, partial(fn, self.ui))
        self.pts = [0, 1001 / 30000, 2002 / 30000, 3.2]
        task = timeline.Task('task1', '项目', 'clip.mp4', [timeline._source_track()],
                             duration=10, fps=30000 / 1001, kept_pts=list(self.pts)).to_dict()
        self.state = dict(tasks=[task], active_task=task['id'], _source={'workspace': True})
        self.cursor = {}
        self.ui.on_add_track(self.state)
        timeline._active(self.task).update(clips=[dict(start=self.pts[1], end=self.pts[2],
                                                       tags={'标注': '保留'}, description='task1')],
                                           sel=0, selSet=[0], frame_pins=[self.pts[1]])

    @property
    def task(self):
        return self.state['tasks'][0]

    @staticmethod
    def step(result):
        return json.loads(result['undo_push'])['snap']

    def replay(self, data):
        return self.ui.on_tl_tracks_sync(json.dumps(data), self.state, self.cursor)

    def refuse(self, data):
        before = copy.deepcopy((self.state, self.cursor))
        self.assertNotIn('tasks', self.replay(data)['tl_state'])
        self.assertEqual((self.state, self.cursor), before)

    def copy_track(self):
        request = dict(task_id='task1', track_id='t1', target='t1', name='剪辑1', n=1, op='copy')
        return self.step(self.ui.on_frame_edit(json.dumps(request), self.state, self.cursor))

    def test_deleted_origin_new_and_cold_redo(self):
        self.check_deleted_origin(self.step(self.ui.on_add_track(self.state)))

    def test_deleted_origin_copy_and_cold_redo(self):
        self.check_deleted_origin(self.copy_track())

    def check_deleted_origin(self, step):
        row = step['after']['tracks'][-1]
        self.assertFalse(row.get('frame_pins'))
        self.ui.on_add_track(self.state)
        other = timeline._active(self.task)
        other.update(frame_pins=[3.2], clips=[dict(start=1, end=2, tags={'轨道': '高级处理'})])
        protected = copy.deepcopy(other)
        self.ui.on_track_sel('剪辑1', self.state)
        deletion = self.step(self.ui.on_del_track('剪辑1|1|t1', self.state))
        self.ui.on_track_sel('剪辑2', self.state)
        request = dict(step['before'], n=10, removed=row, destination='source')
        self.refuse(dict(request, destination='t1'))
        self.refuse(dict(request, destination='t3'))
        self.assertIn('tasks', self.replay(request)['tl_state'])
        self.assertEqual([t['id'] for t in self.task['tracks']], ['source', 't3'])
        self.assertEqual(self.task['active_track'], 'source')
        self.assertEqual(self.task['tracks'][-1], protected)
        self.refuse(request)
        step['before']['active_track'] = step['after']['track_id'] = 'source'
        mem = {'task1|source': dict(undo=[json.dumps(deletion)], redo=[json.dumps(step)])}
        view = dict(task_id='task1', track_id='source', t=0, zoom=1, rate=1, loop=False,
                    sel=-1, selSet=[], kfSel=-1, scroll=0, mem=mem)
        self.state, restored = projects.unpack(*projects.pack(self.state, view), lambda _: 'task2')
        entry = restored['mem']['task2|source']
        self.assertEqual(json.loads(entry['undo'][0])['before']['task_id'], 'task2')
        redo = json.loads(entry['redo'][0])
        self.refuse(dict(step['after'], n=11))
        self.assertIn('tasks', self.replay(dict(redo['after'], n=12))['tl_state'])
        self.assertEqual(self.task['active_track'], 't2')
        self.assertEqual([t['id'] for t in self.task['tracks']], ['source', 't2', 't3'])
        self.assertEqual(timeline._active(self.task)['clips'], row['clips'])
        self.assertEqual(self.task['tracks'][-1]['clips'], protected['clips'])
        self.assertEqual(self.task['tracks'][-1]['frame_pins'], protected['frame_pins'])
        self.assertEqual(self.task['kept_pts'], self.pts)
        self.assertEqual(self.task['track_seq'], 3)

    def test_reject_wrong_origin_missing_guard_corrupt_and_stale_remove(self):
        step = self.copy_track()
        raw = dict(step['before'], n=20)
        raw.pop('removed', None)
        self.refuse(raw)
        row = step['after']['tracks'][-1]
        valid = dict(raw, removed=row)
        for change in (dict(task_id='task2'), dict(track_id='t1'), dict(changed_id='source'),
                       dict(n=True), dict(n=0), dict(n=2**53), dict(active_track='t19'),
                       dict(destination='source'), dict(removed=dict(row, frame_pins=[0])),
                       dict(removed=dict(row, clips=[dict(row['clips'][0], start=.033)])),
                       dict(removed=dict(row, clips=[dict(row['clips'][0], description='改写')])),
                       dict(removed=dict(row, path='untrusted')), dict(removed=dict(row, clips=[]))):
            with self.subTest(keys=list(change)):
                self.refuse({**valid, **change})
        forged = '{"n":19,' + json.dumps(valid)[1:]
        self.assertNotIn('tasks', self.ui.on_tl_tracks_sync(forged, self.state, self.cursor)['tl_state'])
        self.cursor['task1', 't2'] = 20
        self.refuse(valid)
        self.assertIn('tasks', self.replay(dict(valid, n=21))['tl_state'])
        self.refuse(dict(step['after'], n=20))
        self.refuse(dict(step['after'], n=22, removed=row))
        self.assertEqual(self.task['active_track'], 't1')

    def test_inactive_delete_redo_cannot_destroy_later_edit(self):
        self.ui.on_add_track(self.state)
        step = self.step(self.ui.on_del_track('剪辑1|1|t1', self.state))
        self.assertIn('tasks', self.replay(dict(step['before'], n=3))['tl_state'])
        self.assertEqual(self.task['active_track'], 't2')
        row = step['before']['tracks'][1]
        self.assertEqual(self.task['tracks'][1]['frame_pins'], row['frame_pins'])
        self.task['tracks'][1]['clips'][0]['tags']['标注'] = '修改'
        self.refuse(dict(step['after'], n=4, removed=row))
        self.assertEqual(self.task['kept_pts'], self.pts)

    def test_manual_keyframes_are_track_local_before_first_preprocessing(self):
        from highlight_agent.frontend import timeline_updates
        self.ui.SCENE_LAB = True
        self.ui._snap_edl_to_bounds = partial(timeline._snap_edl_to_bounds, self.ui)
        self.ui.on_add_track(self.state)
        payload = dict(task_id='task1', track_id='t2', n=1, kf=[0., 1., 3.])
        timeline_updates.on_kf_edit(self.ui, json.dumps(payload), self.state, self.cursor)
        self.assertEqual(self.task['kept_pts'], payload['kf'])
        self.ui.on_track_sel('剪辑1', self.state)
        self.assertEqual(self.task['kept_pts'], self.pts)
        self.ui.on_track_sel('剪辑2', self.state)
        self.assertEqual(self.task['kept_pts'], payload['kf'])

    def _shortened(self):
        self.task['input_path'] = 'clip.mp4'
        timeline._active(self.task).update(clips=[dict(start=7, end=9)], frame_pins=[8.])
        self.ui.on_add_track(self.state)
        old = self.task
        short = dict(old, duration=4., video_path='clean.mp4', kept_pts=[], _scene_input='clip.mp4',
                     global_description='船驶过湖面',
                     _scene_timing=dict(orig_duration=10., clean_duration=4., end=4.,
                                        good_intervals=[[0.,2.],[8.,10.]], seams=[2.]))
        timeline._park_media(old, short)
        timeline._replace_task(self.state, short)
        timeline._active(short).update(clips=[dict(start=0, end=2)], frame_pins=[1.])

    def test_cross_duration_copy_switch_and_save(self):
        self._shortened()
        req = dict(task_id='task1',track_id='t2',target='t1',name='剪辑1',n=1,op='copy')
        result = self.ui.on_frame_edit(json.dumps(req), self.state, self.cursor)
        self.assertTrue(json.loads(result['frame_reply'])['ok'])
        self.assertEqual((self.task['duration'],self.task['video_path']), (10, 'clip.mp4'))
        self.assertEqual(timeline._active(self.task)['clips'][0]['end'], 9)
        self.assertNotIn('frame_pins',timeline._active(self.task))
        self.ui.on_track_sel('剪辑2', self.state)
        self.assertEqual(self.task['duration'], 4)
        self.assertEqual(timeline._active(self.task)['frame_pins'], [1.])
        mem = {'task1|t1':dict(undo=[],redo=[],t=8.5), 'task1|t3':dict(undo=[json.dumps(self.step(result))],redo=[])}
        view = dict(task_id='task1',track_id='t2',t=0,zoom=1,rate=1,loop=False,
                    sel=-1,selSet=[],kfSel=-1,scroll=0,mem=mem)
        doc, files = projects.pack(self.state, view)
        self.assertNotIn('clip.mp4',json.dumps(doc))
        self.state, view = projects.unpack(doc,files,lambda _: 'task2')
        self.assertEqual(view['mem']['task2|t1']['t'],8.5)
        self.ui.on_track_sel('剪辑1',self.state)
        self.assertEqual(self.task['video_path'],'clip.mp4')
        self.assertEqual(timeline._active(self.task)['frame_pins'],[8.])
        self.assertNotIn('global_description',self.task)
        self.ui.on_track_sel('剪辑2',self.state)
        self.assertEqual(self.task['video_path'],'clean.mp4')
        self.assertEqual(self.task['global_description'],'船驶过湖面')
        self.assertNotIn('_scene_prep',self.task)

    def test_switching_parked_timelines_alone_is_not_a_new_edit(self):
        from highlight_agent.workspace_drafts import content_stamp
        self._shortened()
        view = dict(task_id='task1', track_id='t2', t=0, zoom=1, rate=1, loop=False,
                    sel=-1, selSet=[], kfSel=-1, scroll=0, mem={})
        original = content_stamp(projects.pack(self.state, view)[0])
        self.ui.on_track_sel('默认', self.state)
        view.update(track_id='source')
        self.assertEqual(content_stamp(projects.pack(self.state, view)[0]), original)
        self.task['_track_media']['t2']['global_description'] = '新说明'
        self.assertNotEqual(content_stamp(projects.pack(self.state, view)[0]), original)

    def test_inactive_track_duration_and_identity_are_validated(self):
        self._shortened()
        self.ui.on_track_sel('默认',self.state)
        view = dict(task_id='task1',track_id='source',t=0,zoom=1,rate=1,loop=False,
                    sel=-1,selSet=[],kfSel=-1,scroll=0,mem={})
        doc, files = projects.pack(self.state,view)
        self.assertEqual(files['track_task1_t2'],'clean.mp4')
        for key in ('cross','missing','path','overflow'):
            other=copy.deepcopy(doc); row=other['tasks'][0]
            if key=='cross':row['timelines']['source']=row['timelines']['t2']
            if key=='missing':del row['timelines']['t2']
            if key=='path':row['timelines']['t2']['video_path']='elsewhere.mp4'
            if key=='overflow':row['tracks'][2]['clips'][0]['end']=7
            with self.assertRaises(ValueError):projects.unpack(other, files, lambda _: 'task2')
        self.state, _ = projects.unpack(doc,files,lambda _: 'task2')
        self.ui.on_track_sel('剪辑2',self.state)
        self.assertEqual((self.task['duration'],self.task['video_path']),(4.,'clean.mp4'))
