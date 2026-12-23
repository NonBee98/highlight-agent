"""短切片和畸形 EDL 必须全部提交或全部拒绝，回执不能谎报成功。"""
import copy
import functools
import json
from types import SimpleNamespace
import unittest

from highlight_agent.frontend import timeline_state as state, timeline_updates as updates
from highlight_agent.frontend.editor_events import _timeline_write
from highlight_agent.frontend.timeline_view import _render_task


class EditBoundary(unittest.TestCase):
    def setUp(self):
        self.ui = SimpleNamespace(
            SCENE_LAB=True, _busy=lambda task: False, _btns_upd=lambda _: {},
            _selected_info=lambda _: '', _render_task=_render_task,
            outs={key: key for key in ('frame_reply', 'tl_html', 'tl_state', 'clip_info',
                                        'track_sel', 'export_btn', 'render_btn')},
        )
        for fn in (state._edit_state, state._sanitize_user_edl):
            setattr(self.ui, fn.__name__, functools.partial(fn, self.ui))
        self.reset([(0, .05)])

    def reset(self, rows, fps=120):
        self.cursor = {}
        clips = [state.Clip(a, b, title='原片', description='手写', tags={'keep': 'yes'},
                            source='ai', seg_ids=[42]).to_dict() for a, b in rows]
        track = state.Track('t1', '剪辑1', 'edit', clips, sel=0, selSet=[0]).to_dict()
        task = state.Task('task1', '项目', None, [state._source_track(), track], active_track='t1',
                          duration=1, fps=fps, compilation='old.mp4').to_dict()
        self.data = dict(tasks=[task], active_task='task1', _source={'workspace': True})

    def clips(self):
        return state._active(state._cur_task(self.data))['clips']

    def submit(self, edl, n=1, *, replay=False, **fields):
        fn = updates.on_tl_sync if replay else updates.on_tl_edit
        payload = dict(task_id='task1', track_id='t1', n=n, edl=edl,
                       base=[[c['start'], c['end']] for c in self.clips()])
        payload.update(fields)
        submit = _timeline_write(self.ui, functools.partial(fn, self.ui))
        out = submit(json.dumps(payload), self.data, self.cursor)
        reply = json.loads(out['frame_reply'])
        self.assertEqual((reply['n'], reply['history']), (n, True))
        if reply['ok']:
            self.data = out['tl_state']
        return reply['ok']

    def test_120fps_split_and_replay(self):
        before = copy.deepcopy(self.clips())
        self.assertTrue(self.submit([dict(start=0, end=.025), dict(start=.025, end=.05)]))
        self.assertEqual([(c['start'], c['end']) for c in self.clips()], [(0, .025), (.025, .05)])
        split = copy.deepcopy(self.clips())
        self.assertTrue(self.submit(before, 2, replay=True))
        self.assertEqual(self.clips(), before)
        self.assertTrue(self.submit(split, 3, replay=True))
        self.assertEqual(self.clips(), split)

    def test_single_frame_and_unrounded_endpoints(self):
        for n, fps in enumerate((24, 25, 60, 120, 240, 30000 / 1001), 1):
            with self.subTest(fps=fps):
                a, b, c = .00012345, .00012345 + 1 / fps, .50098765
                self.reset([(a, c)], fps)
                self.assertTrue(self.submit([dict(start=a, end=b), dict(start=b, end=c)], n))
                self.assertEqual([(x['start'], x['end']) for x in self.clips()], [(a, b), (b, c)])

    def test_reject_entire_invalid_write_without_cursor_or_history_change(self):
        valid = dict(start=.5, end=.9)
        for bad in (None, False, [], {}, dict(start=False, end=.15), dict(start='0', end=.15),
                    dict(start=0), dict(start=-.1, end=.1), dict(start=.1, end=.1),
                    dict(start=.3, end=.1), dict(start=0, end=.005), dict(start=0, end=.501),
                    dict(start=0, end=float('inf')), dict(start=float('nan'), end=.1),
                    dict(start=0, end=10**400), dict(start=.91, end=1), valid):
            with self.subTest(bad=bad):
                self.reset([(0, .05), (.5, .9)])
                before = copy.deepcopy(self.data)
                self.assertFalse(self.submit([bad, valid]))
                self.assertEqual(self.data, before)
                self.assertEqual(self.cursor, {})

    def test_no_clamping_at_media_end_or_partial_commit(self):
        for edl in ([dict(start=.8, end=1.0001)], [dict(start=.6, end=.7), dict(start=.7, end=.701)],
                    [dict(start=.3, end=.45), dict(start=.1, end=.3)], [None], None, {}):
            with self.subTest(edl=edl):
                self.reset([(0, .05)])
                before = copy.deepcopy(self.data)
                self.assertFalse(self.submit(edl))
                self.assertEqual(self.data, before)
                self.assertEqual(self.cursor, {})

    def test_delete_clear_undo_preserve_untouched_short_clip(self):
        self.reset([(0, .05), (.60000012, .60123456)])
        before = copy.deepcopy(self.clips())
        self.assertTrue(self.submit([dict(before[1], description='fake', tags={}, source='manual')]))
        self.assertEqual(self.clips(), before[1:])
        self.assertTrue(self.submit([], 2))
        self.assertEqual(self.clips(), [])
        self.assertFalse(self.submit(before, 3, replay=True, base=[[0, .05]]))
        self.assertEqual(self.clips(), [])
        self.assertTrue(self.submit(before, 3, replay=True))
        self.assertEqual(self.clips(), before)
        self.assertFalse(self.submit([], 2))
        self.assertEqual(self.clips(), before)
