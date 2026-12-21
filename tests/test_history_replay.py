"""Structural replay must apply one delta to the live task, not restore a stale table."""
import copy
from functools import partial
import importlib.util
import json
import time
from types import SimpleNamespace
import unittest

from highlight_agent import timeline_state as timeline
from highlight_agent.agent import project_state as projects


@unittest.skipUnless(importlib.util.find_spec('gradio'), 'requires editor')
class HistoryReplay(unittest.TestCase):
    def setUp(self):
        from highlight_agent import frame_actions, source_actions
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
