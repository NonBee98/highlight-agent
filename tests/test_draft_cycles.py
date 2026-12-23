"""Repeated saves, recovery and filesystem ownership, without a running editor."""
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import secrets
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import workspace_store as trees
from highlight_agent.agent import project_state, project_store as store


class LeaseCycles(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.tree = trees.Tree(self.home, 'draft-' + secrets.token_hex(16))
        self.addCleanup(self.tree.release)
        self.path = Path(self.tree.path)
        self.lease = self.path.parent / self.tree.record

    def test_recreate_only_rebinds_new_handle(self):
        self.assertTrue(self.tree.acquire(create=True))
        old = self.tree.path
        identity = old.folder_identity
        self.tree.release(remove=True)
        self.assertTrue(self.tree.acquire(create=True))
        self.assertIsNot(old, self.tree.path)
        self.assertEqual(old.folder_identity, identity)
        if identity != self.tree.path.folder_identity:  # Some filesystems immediately recycle inodes.
            self.assertRaises(ValueError, store.list_projects, old)
        self.assertEqual(store.list_projects(self.tree.path), [])
        self.assertRaises(trees.InUse, trees.Tree(self.home, self.tree.name).acquire)
        self.assertRaises(trees.InUse, self.tree.acquire, create=True)

    def retry_after_fault(self, step):
        self.tree.acquire(create=True)
        old = self.tree.path
        self.tree.release(remove=True)
        with patch.object(store, step, side_effect=OSError('disk fault')):
            self.assertRaises(OSError, self.tree.acquire, create=True)
        self.assertIs(self.tree.path, old)
        self.assertIsNone(self.tree.stream)
        self.assertFalse(self.lease.exists())
        self.assertFalse(self.path.exists())
        self.assertTrue(self.tree.acquire(create=True))

    def test_failed_lease_publication_can_retry(self):
        self.retry_after_fault('_staged')

    def test_failed_lease_read_can_retry(self):
        self.retry_after_fault('_open_read')

    def test_never_adopt_or_delete_replacement(self):
        self.tree.acquire(create=True)
        old = self.tree.path
        self.tree.release(remove=True)
        self.path.mkdir()
        sentinel = self.path / 'untouched'
        sentinel.write_bytes(b'keep')
        self.assertRaises(FileExistsError, self.tree.acquire, create=True)
        self.assertIs(self.tree.path, old)
        self.assertEqual(sentinel.read_bytes(), b'keep')
        self.assertFalse(self.lease.exists())

    def test_ordinary_acquire_does_not_upgrade_a_retired_binding(self):
        self.tree.acquire(create=True)
        self.tree.release()
        self.path.rename(self.path.with_name('prior'))
        self.lease.rename(self.lease.with_name('prior.lease'))
        fresh = trees.Tree(self.home, self.tree.name)
        fresh.acquire(create=True)
        fresh.release()
        self.assertRaises(ValueError, self.tree.acquire)
        self.assertTrue(self.path.is_dir())
        self.assertTrue(self.lease.is_file())


@unittest.skipUnless(find_spec('gradio'), 'requires editor GUI')
class DraftCycles(unittest.TestCase):
    def setUp(self):
        from highlight_agent import job_cancellation
        from highlight_agent.frontend import project_actions, timeline_state as ts
        from highlight_agent.agent import config
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(config, 'ROOT_DIR', str(self.home)))
        movie = self.home / 'cuts.mp4'
        movie.write_bytes(b'\x00\x00\x00\x18ftypisom' + b'0' * 128)
        task = ts.Task('task1', '片段', str(movie), [ts._source_track()], duration=8,
                       fps=25, input_path=str(movie), kept_pts=[0, 2, 5]).to_dict()
        self.full = [dict(start=.125, end=1.875, description='task1'), dict(start=2.25, end=4.5)]
        task['tracks'].append(ts._new_edit_track(task, self.full))
        task['active_track'] = 't1'
        self.live = dict(tasks=[task], active_task='task1', _source={'workspace': True})
        undo = json.dumps(dict(task_id='task1', track_id='t1', edl=[], kf=[0, 2, 5]))
        self.view = dict(task_id='task1', track_id='t1', t=1, zoom=1, scroll=0, rate=1,
                         loop=False, sel=-1, selSet=[], kfSel=-1, mem={'task1|t1': dict(undo=[undo], redo=[])})
        self.request = SimpleNamespace(headers={'origin': 'http://localhost', 'host': 'localhost'},
                                       client=SimpleNamespace(host='127.0.0.1'))
        ui = self.ui = SimpleNamespace(_job_lock=threading.RLock(), _TASK_JOBS={}, time=time,
                                       _task_seq=0, _task_seq_lock=threading.Lock(), _busy=lambda task: False,
                                       _render_task=lambda *_: ('', None), _selected_info=lambda *_: '',
                                       _btns_upd=lambda *_: {}, _render_btn_upd=lambda *_: None,
                                       _export_btn_upd=lambda *_: None, RUNS_DIR=str(self.home / 'runs'))
        for name in ('project_reply project_committed project_stage video monitor tl_state tl_html track_sel '
                     'task_tabs render_btn export_btn clip_info agent_state p_state prep_state assess_cursor '
                     'undo_push agent_prog').split():
            setattr(ui, name, name)
        for fn in (project_actions._open_target, job_cancellation._retire_source, ts._edit_state,
                   ts._new_task_id, ts._sanitize_user_edl):
            setattr(ui, fn.__name__, partial(fn, ui))
        ui._restored_workspace = self.prepare
        self.slot = secrets.token_hex(32)
        self.n = 0
        self.assertIsNone(self.attach('a'))

    def attach(self, session):
        from highlight_agent.workspace_sessions import Pages
        self.stage = {}
        self.pages = Pages(self.ui)  # A new registry must recover from disk alone.
        self.page = self.enterContext(self.pages.using(session, None))
        offer = self.pages.attach(self.page, self.slot)['offer']
        self.draft = self.page.draft
        self.addCleanup(self.draft.close)
        return offer

    def prepare(self, doc, media):
        state, view = project_state.unpack(doc, media, self.ui._new_task_id)
        return view, dict(state=state, movie=state['tasks'][0]['video_path'], timeline='',
                          selection=None, tabs='', info='')

    def send(self, action, **args):
        from highlight_agent.frontend.project_actions import project_action
        self.n += 1
        text = json.dumps(dict(n=self.n, action=action, **args))
        result = project_action(self.ui, text, self.live, self.stage, self.request)
        return json.loads(result['project_reply'])

    def snapshot(self):
        from highlight_agent.frontend.timeline_state import _active, _cur_task
        self.n += 1
        task = _cur_task(self.live)
        cmd = dict(n=self.n, view=self.view, edl=_active(task)['clips'], kf=task['kept_pts'])
        self.assertTrue(self.draft.snapshot(self.ui, self.live, cmd))

    def save(self):
        task = self.live['tasks'][0]
        result = self.send('save', task_id=task['id'], track_id='t1', name='cuts',
                           edl=task['tracks'][1]['clips'], view=self.view)
        self.assertIn('saved', result)
        self.assertFalse(Path(self.draft.tree.path).exists())
        return result['saved']

    def reopen(self, name, **options):
        from highlight_agent.frontend.project_actions import commit_project
        self.live = {}
        result = self.send('recover' if options else 'open', name=name, task_id='', track_id='',
                           edl=[], kf=[], **options)
        self.assertIn('ticket', result)
        self.n += 1
        text = json.dumps(dict(n=self.n, open_n=result['n'], ticket=result['ticket'], task_id='', track_id=''))
        updates = commit_project(self.ui, text, self.live, self.stage, self.request)
        self.assertEqual(json.loads(updates['project_committed']).get('ticket'), result['ticket'])
        self.live, self.view = updates['tl_state'], result['view']

    def test_stale_same_clips_request_does_not_report_or_persist_wrong_track(self):
        from highlight_agent.frontend.timeline_state import _new_edit_track
        self.snapshot()
        previous = self.draft.tree.snapshots()
        task = self.live['tasks'][0]
        current = _new_edit_track(task, self.full)
        task['tracks'].append(current)
        task['active_track'] = current['id']
        self.n += 1
        stale = dict(n=self.n, view=self.view, edl=current['clips'], kf=task['kept_pts'])
        self.assertFalse(self.draft.snapshot(self.ui, self.live, stale))
        self.assertEqual(self.draft.tree.snapshots(), previous)
        self.view = dict(self.view, track_id=current['id'])
        self.snapshot()
        self.assertNotEqual(self.draft.tree.snapshots(), previous)

    def test_same_page_permanent_saves_then_new_pins(self):
        task = self.live['tasks'][0]
        self.snapshot()
        names = []
        for i in range(3):
            names.append(self.save())
            task['tracks'][1].setdefault('frame_pins', []).append(i)
            self.view['mem']['task1|t1']['undo'].append(json.dumps(dict(
                task_id='task1', track_id='t1', kind='pin', at=i, index=i, added=True)))
            self.snapshot()
            self.assertEqual(len(self.draft.tree.snapshots()), 1)
        self.assertEqual(len(set(names)), 3)
        for i, name in enumerate(names):
            doc, _ = store.load_project(str(self.home), name)
            self.assertEqual(doc['tasks'][0]['tracks'][1].get('frame_pins', []), list(range(i)))
        self.draft.close()
        ticket = self.attach('b')['ticket']
        self.reopen('临时项目', recovery=ticket)
        self.assertEqual(self.live['tasks'][0]['tracks'][1]['frame_pins'], [0, 1, 2])
        self.assertFalse(self.draft.valid(ticket))

    def test_save_delete_undo_restores_both_stacks_and_redoes_exact_cut(self):
        from highlight_agent.frontend.timeline_updates import on_tl_edit, on_tl_sync
        self.save()
        cut = dict(task_id='task1', track_id='t1', edl=self.full[1:], kf=[0, 2, 5])
        result = on_tl_edit(self.ui, json.dumps(cut), self.live)
        self.live = result['tl_state']
        self.assertEqual(self.live['tasks'][0]['tracks'][1]['clips'], cut['edl'])
        self.live = on_tl_sync(self.ui, json.dumps(dict(cut, edl=self.full)), self.live)['tl_state']
        self.assertEqual(self.live['tasks'][0]['tracks'][1]['clips'], self.full)
        self.view['mem']['task1|t1']['redo'].append(json.dumps(cut))
        self.snapshot()
        self.draft.close()
        offer = self.attach('b')
        self.assertIsNotNone(offer, 'undo returned to saved EDL but created a redo step')
        self.reopen('临时项目', recovery=offer['ticket'])
        new = self.live['active_task']
        self.assertNotEqual(new, 'task1')
        stacks = self.view['mem'][new + '|t1']
        undo, = stacks['undo']
        redo, = stacks['redo']
        self.assertEqual([json.loads(t)['task_id'] for t in (undo, redo)], [new, new])
        self.assertEqual(self.live['tasks'][0]['tracks'][1]['clips'], self.full)
        after = on_tl_sync(self.ui, redo, self.live)['tl_state']
        self.assertEqual(after['tasks'][0]['tracks'][1]['clips'], self.full[1:])
        self.assertEqual(after['tasks'][0]['kept_pts'], cut['kf'])

    def test_cold_open_switch_selection_and_clock_are_not_history(self):
        name = self.save()
        self.reopen(name)
        new = self.live['active_task']
        self.assertNotEqual(new, 'task1')
        self.view.update(sel=0, selSet=[0], zoom=2, t=2)
        self.view['mem'][new + '|t1']['t'] = 2
        self.snapshot()
        self.assertFalse(Path(self.draft.tree.path).exists())
        self.live['tasks'][0]['active_track'] = 'source'
        self.view.update(track_id='source', sel=-1, selSet=[])
        self.view['mem'][new + '|source'] = dict(undo=[], redo=[], t=3)
        self.snapshot()
        self.assertFalse(Path(self.draft.tree.path).exists())
        # Equal depth, different operation on an inactive track.
        self.view['mem'][new + '|t1']['undo'][0] = json.dumps(dict(
            task_id=new, track_id='t1', edl=self.full[:1], kf=[0, 2, 5]))
        self.snapshot()
        self.assertTrue(Path(self.draft.tree.path).is_dir())

    def test_later_browse_then_recover_resets_only_session_folder(self):
        from highlight_agent import project_folder
        self.snapshot()
        self.draft.close()
        ticket = self.attach('b')['ticket']
        self.live = {}
        self.send('list')
        folder = self.home / 'other'
        folder.mkdir()
        grant = dict(root=str(folder), identity=project_folder._identity(str(folder)), token=secrets.token_hex(16))
        with patch.object(project_folder, 'choose', return_value=grant):
            self.assertEqual(self.send('browse')['folder'], grant['token'])
        other_stage = self.stage.copy()
        cmd = dict(task_id='', track_id='', edl=[], kf=[], name='临时项目')
        self.assertIn('error', self.send('open', **cmd))
        self.assertIs(self.stage['folder'], grant)
        self.assertIn('error', self.send('recover', **cmd, recovery=ticket, folder=grant['token']))
        self.assertIn('error', self.send('recover', **cmd, recovery='bad'))
        self.assertIs(self.stage['folder'], grant)
        folder.rename(self.home / 'moved')
        folder.mkdir()
        self.assertIn('error', self.send('open', **cmd, folder=grant['token']))
        self.reopen('临时项目', recovery=ticket)
        self.assertNotIn('folder', self.stage)
        self.assertIs(other_stage['folder'], grant)
        self.assertFalse(self.draft.valid(ticket))
        self.assertEqual(self.live['tasks'][0]['tracks'][1]['clips'], self.full)
