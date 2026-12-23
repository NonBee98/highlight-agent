"""A close beacon may still refer to the track displayed before a server-side switch."""
import copy
import json
from pathlib import Path
import secrets
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class CloseAfterSwitch(unittest.TestCase):
    def setUp(self):
        from highlight_agent import workspace_sessions
        from highlight_agent.frontend import timeline_state
        from highlight_agent.agent import project_state

        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.ui = SimpleNamespace(RUNS_DIR=str(self.home / 'runs'), _job_lock=threading.RLock(),
                                  _TASK_JOBS={}, tl_state=SimpleNamespace(_id=1))
        self.pages = workspace_sessions.Pages(self.ui)
        self.addCleanup(self.shutdown)
        media = self.home / 'clip.mp4'
        media.write_bytes(b'\x00\x00\x00\x18ftypisom' + b'0' * 128)
        self.task = dict(id='task1', name='QA', active_track='t2', track_seq=2, video_path=str(media),
                         input_path=str(media), duration=10., fps=25., kept_pts=[0., 2.],
                         tracks=[dict(id='source', kind='source', name='默认', clips=[])] + [
                             dict(id=f't{i}', kind='edit', name=f'剪辑{i}', frame_pins=[1.],
                                  clips=[dict(start=0., end=2., description='旧稿')]) for i in (1, 2)])
        self.live = dict(active_task='task1', tasks=[self.task], _source={'workspace': True})
        self.view = dict(task_id='task1', track_id='t2', t=1., zoom=2, scroll=17, rate=1, loop=False,
                         sel=0, selSet=[0], kfSel=1, mem={})
        self.secret = secrets.token_hex(32)
        self.page = self.attach('first')
        self.switch_media = timeline_state._switch_media
        self.unpack = project_state.unpack
        self.baseline()

    def shutdown(self):
        self.pages.stopping = True
        self.pages.collect()

    def attach(self, session):
        with self.pages.using(session, {1: self.live}) as page:
            page.issued = True
            self.pages.action(dict(action='attach', page=page.token, secret=self.secret))
            return page

    def baseline(self, n=1):
        from highlight_agent.frontend.project_actions import _save_project_or_export
        cmd = dict(self.command(n), action='save', task_id='task1', track_id='t2')
        with self.pages.using(self.page.session, self.page.state):
            result = _save_project_or_export(self.ui, cmd, self.live, {}, str(self.home),
                                             'manual', None, None, lambda **data: data)
        self.assertIn('saved', result)
        self.assertEqual(self.page.draft.watermark, n)
        self.assertFalse(self.page.draft.expires)

    def command(self, n=2):
        return copy.deepcopy(dict(n=n, view=self.view, edl=self.task['tracks'][2]['clips'], kf=self.task['kept_pts']))

    def switch(self, target='t1'):
        self.task = self.switch_media(self.task, dict(self.task, active_track=target))
        self.live['tasks'] = [self.task]

    def edit(self):
        self.task['tracks'][2]['clips'][0]['description'] = '最后一笔'

    def event(self, cmd, action='close'):
        return self.pages.action(dict(action=action, page=self.page.token, snapshot=cmd))

    def reopen(self):
        self.pages.collect()
        self.assertNotIn('first', self.pages.pages)
        self.live = None
        draft = self.attach('reopened').draft
        if draft.offer():
            return self.unpack(*draft.load(draft.offer()['ticket']), lambda _: 'task2')

    def test_close_preserves_latest_server_edits_without_reusing_old_selection(self):
        self.edit()
        cmd = self.command()
        self.switch()
        self.task['tracks'][1]['clips'][0]['description'] = '当前轨'
        before = copy.deepcopy((self.live, cmd))
        self.assertFalse(self.event(cmd, 'save')['saved'])
        self.event(cmd)
        self.assertEqual((self.live, cmd), before)
        state, view = self.reopen()
        self.assertEqual(state['tasks'][0]['active_track'], 't1')
        self.assertEqual(view['track_id'], 't1')
        self.assertEqual((view['sel'], view['selSet'], view['kfSel'], view['t']), (-1, [], -1, 0))
        self.assertEqual([t['clips'][0]['description'] for t in state['tasks'][0]['tracks'][1:]], ['当前轨', '最后一笔'])

    def test_parked_keyframes_and_histories_survive_close_on_source(self):
        self.task['_track_media'] = {key: dict(duration=10., fps=25., kept_pts=[0., 3.],
                                               video_path=self.task['video_path']) for key in ('source', 't1')}
        self.edit()
        cmd = self.command()
        undo = json.dumps(dict(task_id='task1', track_id='t2', edl=[], kf=[]))
        cmd['view']['mem']['task1|t2'] = dict(undo=[undo], redo=[], t=1.)
        self.switch('source')
        self.assertNotEqual(cmd['kf'], self.task['kept_pts'])
        self.event(cmd)
        state, view = self.reopen()
        self.assertEqual(view['track_id'], 'source')
        self.assertEqual(view['sel'], -1)
        self.assertEqual(state['tasks'][0]['kept_pts'], [0., 3.])
        self.assertEqual(state['tasks'][0]['_track_media']['t2']['kept_pts'], [0., 2.])
        self.assertEqual(json.loads(view['mem']['task2|t2']['undo'][0])['track_id'], 't2')

    def test_focus_only_is_clean(self):
        cmd = self.command()
        self.switch()
        self.event(cmd)
        self.assertIsNone(self.reopen())

    def test_newer_close_publishes_over_previous_autosave(self):
        self.edit()
        self.assertTrue(self.event(self.command(), 'save')['expires'])
        self.task['tracks'][2]['clips'][0]['description'] = '比暂存更新'
        cmd = self.command(3)
        self.switch()
        self.event(cmd)
        state, view = self.reopen()
        self.assertEqual(view['track_id'], 't1')
        self.assertEqual(state['tasks'][0]['tracks'][2]['clips'][0]['description'], '比暂存更新')

    def test_unexpected_view_fields_cannot_be_laundered_by_retry(self):
        self.edit()
        cmd = self.command()
        cmd['view']['path'] = '../bad'
        self.switch()
        with self.assertRaises(ValueError):
            self.event(cmd)
        self.assertIsNone(self.reopen())

    def test_replayed_sequence_cannot_replace_newer_draft(self):
        self.edit()
        self.assertTrue(self.event(self.command(4), 'save')['expires'])
        self.task['tracks'][2]['clips'][0]['description'] = '过期操作'
        cmd = self.command(3)
        self.switch()
        self.event(cmd)
        state, view = self.reopen()
        self.assertEqual(view['track_id'], 't2')
        self.assertEqual(state['tasks'][0]['tracks'][2]['clips'][0]['description'], '最后一笔')

    def test_late_close_cannot_undo_manual_save_or_clear(self):
        self.edit()
        cmd = self.command()
        self.assertTrue(self.event(cmd, 'save')['saved'])
        self.baseline(4)
        self.switch()
        self.event(dict(cmd, n=3))
        self.assertEqual(self.page.draft.watermark, 4)
        self.assertIsNone(self.reopen())

    def test_invalid_page_does_not_close_owner(self):
        self.edit()
        cmd = self.command()
        self.switch()
        with self.assertRaises(ValueError):
            self.pages.action(dict(action='close', page=secrets.token_hex(32), snapshot=cmd))
        self.assertFalse(self.page.closing)
        self.assertFalse(self.page.draft.expires)
        self.event(cmd)
        with self.assertRaises(ValueError):
            self.event(cmd)

    def test_expired_source_is_rejected(self):
        self.edit()
        cmd = self.command()
        self.switch()
        self.live['_source']['expired'] = True
        self.event(cmd)
        self.assertIsNone(self.reopen())

    def test_foreign_project_is_rejected(self):
        self.edit()
        cmd = self.command()
        cmd['view']['task_id'] = 'task2'
        self.switch()
        self.event(cmd)
        self.assertIsNone(self.reopen())

    def test_unknown_track_is_rejected(self):
        self.edit()
        cmd = self.command()
        cmd['view']['track_id'] = 't3'
        self.switch()
        self.event(cmd)
        self.assertIsNone(self.reopen())

    def test_mismatched_keyframes_are_rejected(self):
        self.edit()
        cmd = self.command()
        self.switch()
        self.event(dict(cmd, kf=[0.]))
        self.assertIsNone(self.reopen())

    def test_mismatched_edl_is_rejected(self):
        self.edit()
        cmd = self.command()
        self.switch()
        self.event(dict(cmd, edl=[]))
        self.assertIsNone(self.reopen())

    def test_close_does_not_replace_pending_recovery(self):
        self.edit()
        self.assertTrue(self.event(self.command(), 'save')['saved'])
        self.pages.action(dict(page=self.page.token, action='close'))
        self.pages.collect()
        self.live['_source'] = {'workspace': True}
        self.page = self.attach('pending')
        ticket = self.page.draft.offer()['ticket']
        self.task['tracks'][2]['clips'][0]['description'] = '不应覆盖'
        cmd = self.command(3)
        self.switch()
        self.event(cmd)
        self.assertTrue(self.page.draft.valid(ticket))
        state, _ = self.reopen()
        self.assertEqual(state['tasks'][0]['tracks'][2]['clips'][0]['description'], '最后一笔')

    def test_failed_revision_preserves_previous_snapshot(self):
        from highlight_agent.agent import project_store
        self.edit()
        self.assertTrue(self.event(self.command(), 'save')['saved'])
        self.task['tracks'][2]['clips'][0]['description'] = '未能落盘'
        cmd = self.command(3)
        self.switch()
        with patch.object(project_store, 'save_revision', side_effect=OSError), self.assertRaises(OSError):
            self.event(cmd)
        state, _ = self.reopen()
        self.assertEqual(state['tasks'][0]['tracks'][2]['clips'][0]['description'], '最后一笔')
