"""An interrupted editor must never turn a pending update into a handoff."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from highlight_agent import update_service as service


class UpdateShutdown(unittest.TestCase):
    def setUp(self):
        self.activate = self.enterContext(patch.object(service.restart, 'activate'))
        self.server = self.enterContext(patch('uvicorn.Server')).return_value
        self.updates = service.Updates(None, 'v1.6.2', 49163, SimpleNamespace(handoff='', exclusive=True))
        self.staged = self.updates.prepared = Mock()
        self.updates.ticket = 'pending'
        self.updates.phase = 'restarting'

    def assert_abandoned(self):
        self.assertTrue(self.updates.closed)
        self.staged.discard.assert_called_once_with()
        self.updates.finish()
        self.activate.assert_not_called()

    def test_ctrl_c_during_handoff_is_a_normal_exit_not_an_update(self):
        self.server.run.side_effect = KeyboardInterrupt
        self.assertIsNone(self.updates.serve(Mock()))
        self.assert_abandoned()

    def test_ctrl_c_also_retires_an_unconfirmed_update(self):
        self.updates.phase = 'ready'
        self.updates.lease.exclusive = False
        self.server.run.side_effect = KeyboardInterrupt
        self.updates.serve(Mock())
        self.assert_abandoned()

    def test_server_error_survives_cleanup_failure(self):
        error = RuntimeError('server failed')
        self.server.run.side_effect = error
        self.staged.discard.side_effect = OSError('cleanup failed')
        with self.assertRaises(RuntimeError) as caught:
            self.updates.serve(Mock())
        self.assertIs(caught.exception, error)
        self.assert_abandoned()

    def test_startup_exit_still_fails(self):
        self.server.run.side_effect = SystemExit(3)
        with self.assertRaises(SystemExit) as caught:
            self.updates.serve(Mock())
        self.assertEqual(caught.exception.code, 3)
        self.assert_abandoned()

    def test_normal_confirmed_shutdown_defers_activation_until_finish(self):
        self.updates.serve(Mock())
        self.assertTrue(self.updates.closed)
        self.staged.discard.assert_not_called()
        self.activate.assert_not_called()
        self.updates.finish()
        self.activate.assert_called_once_with(self.staged, '1.6.2', 49163, 'pending')

    def test_without_lease_preserves_top_level_runner(self):
        app = Mock()
        self.updates.lease = None
        with patch('uvicorn.run') as run:
            self.updates.serve(app)
        run.assert_called_once_with(app, host='127.0.0.1', port=49163, proxy_headers=False, access_log=False)
        self.server.run.assert_not_called()
