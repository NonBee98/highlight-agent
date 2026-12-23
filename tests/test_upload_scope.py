"""Interleave queue delivery, project changes and probes without running a server."""
import copy
from importlib.util import find_spec
import json
from pathlib import Path
import secrets
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec('gradio'), 'requires editor GUI')
class UploadScope(unittest.TestCase):
    def setUp(self):
        from highlight_agent.frontend import source_actions
        from highlight_agent import upload_cache, workspace_sessions
        self.actions, self.cache = source_actions, upload_cache
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.ui = ui = SimpleNamespace(_job_lock=threading.RLock(), _TASK_JOBS={},
                                       tl_state=SimpleNamespace(_id=1), RUNS_DIR=str(self.home / 'runs'),
                                       _prefetch_wemm=Mock(), _discard_wemm=Mock(), _new_task_id=Mock(return_value='task3'),
                                       video='video', tl_html='tl_html', outs={k:k for k in ('tl_state','video','log','tl_html')})
        ui._busy = lambda task: bool(task and task['id'] in ui._TASK_JOBS)
        self.pages = workspace_sessions.Pages(ui)
        self.addCleanup(self.shutdown)
        self.a, self.b = [dict(id=tid, name=tid, video_path='old', tracks=[{'clips':[1,2]}])
                          for tid in ('task1', 'task2')]
        self.state = dict(active_task='task1', tasks=[self.a, self.b], _source={'workspace':True})
        self.page = self.enterContext(self.pages.using('here', {1:self.state}))
        self.request = SimpleNamespace(headers={'origin':'http://localhost','host':'localhost'},
                                       client=SimpleNamespace(host='127.0.0.1'), session_hash='here')
        self.pages.register(self.request)
        self.probe = self.enterContext(patch.object(source_actions.T, 'probe_video', return_value=dict(duration=2, fps=25)))
        self.enterContext(patch.object(source_actions, '_tab_view', side_effect=lambda ui, state: {'tl_state':state}))

    def shutdown(self):
        self.pages.stopping = True
        self.pages.collect()

    def prepare(self, n):
        task = (self.state or {}).get('active_task', '')
        ticket = self.cache.reserve(self.ui, self.page, task, n)
        path = Path(self.page.runs_root()) / str(n) / 'same.mp4'
        path.parent.mkdir()
        path.write_bytes(b'container')
        ticket.path, ticket.stamp = str(path), self.actions._local_stamp(str(path))
        ticket.receipt = secrets.token_hex(32)
        self.page.transfer = ticket
        return ticket

    def deliver(self, value):
        result, = self.actions.on_video_change(self.ui, value, previous=self.state, request=self.request)
        return result

    def test_switched_after_client_accept_and_replayed(self):
        receipt = self.prepare(1).receipt
        self.state['active_task'] = self.b['id']
        before = copy.deepcopy(self.state)
        self.deliver(receipt)
        self.assertEqual(self.state, before)
        self.state['active_task'] = self.a['id']
        self.deliver(receipt)
        self.probe.assert_not_called()

    def test_page_session_origin_and_raw_path_are_not_authority(self):
        ticket = self.prepare(1)
        for value in (None, '', ticket.path, {'path':ticket.path}, '0' * 64):
            self.deliver(value)
        with patch.object(self.request, 'session_hash', 'other'):
            self.deliver(ticket.receipt)
        with patch.object(self.request, 'headers', {'origin':'null', 'host':'localhost'}):
            self.deliver(ticket.receipt)
        with self.pages.using('other', {1:self.state}):
            self.deliver(ticket.receipt)
        self.probe.assert_not_called()
        self.assertIs(self.state['tasks'][0], self.a)
        Path(ticket.path).write_bytes(b'changed on disk')
        self.deliver(ticket.receipt)
        self.probe.assert_not_called()

    def test_same_name_superseded_failed_retry_then_duplicate(self):
        first, second = self.prepare(1), self.prepare(2)
        self.deliver(first.receipt)
        self.probe.assert_not_called()
        before = copy.deepcopy(self.state)
        self.probe.side_effect = [ValueError(), dict(duration=2, fps=25)]
        self.deliver(second.receipt)
        self.deliver(second.receipt)
        self.deliver(first.receipt)
        self.assertEqual(self.state, before)
        self.probe.assert_called_once_with(second.path)
        valid = self.prepare(3)
        self.deliver(valid.receipt)
        self.deliver(valid.receipt)
        self.assertEqual(self.probe.call_count, 2)
        self.assertEqual(self.state['tasks'][0]['video_path'], valid.path)
        self.assertIs(self.state['tasks'][1], self.b)

    def test_switch_or_newer_reservation_during_probe(self):
        before = copy.deepcopy(self.state['tasks'])
        first = self.prepare(1)

        def switch(_):
            self.state['active_task'] = self.b['id']
            return dict(duration=2, fps=25)

        self.probe.side_effect = switch
        self.deliver(first.receipt)
        self.assertEqual(self.state['tasks'], before)
        self.state['active_task'] = self.a['id']
        second = self.prepare(2)
        self.probe.side_effect = lambda _: self.prepare(3) and dict(duration=2, fps=25)
        self.deliver(second.receipt)
        self.assertEqual(self.state['tasks'], before)
        self.probe.side_effect = None
        self.page.closing = True
        self.deliver(self.page.transfer.receipt)
        self.assertEqual(self.probe.call_count, 2)

    def test_clear_uses_its_own_generation(self):
        first = self.prepare(1)
        clear = lambda n: self.actions.clear_source(self.ui, json.dumps(['task1', n]), self.state, self.request)
        clear(2)
        self.deliver(first.receipt)
        self.probe.assert_not_called()
        self.assertIsNone(self.state['tasks'][0]['video_path'])
        second = self.prepare(3)
        clear(2)
        self.deliver(second.receipt)
        self.assertEqual(self.state['tasks'][0]['video_path'], second.path)
        self.assertIs(self.state['tasks'][1], self.b)

    def test_new_project_during_empty_workspace_upload_and_other_owner_busy(self):
        original = self.state
        self.page.state[1] = self.state = None
        ticket = self.prepare(1)
        self.page.state[1] = self.state = original
        self.deliver(ticket.receipt)
        self.probe.assert_not_called()
        self.ui._TASK_JOBS['task2'] = object()
        valid = self.prepare(2)
        self.deliver(valid.receipt)
        self.assertEqual(self.state['tasks'][0]['video_path'], valid.path)
        self.assertIs(self.state['tasks'][1], self.b)
        self.ui._prefetch_wemm.assert_not_called()
        self.state['active_task'] = self.b['id']
        with self.assertRaises(ValueError):
            self.prepare(3)
        self.ui._TASK_JOBS.clear()
