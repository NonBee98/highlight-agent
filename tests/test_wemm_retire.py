"""A transient sharing lock must not leak a cancelled slot, or authorize deleting its replacement."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from highlight_agent.agent import wemm_runtime as rt


def sharing():
    exc = PermissionError('fixture: transient directory handle')
    exc.winerror = 32
    return exc


class RetireTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / 'job-qa'
        self.path.mkdir()
        self.enterContext(patch.object(rt, '_CACHE', root))
        self.enterContext(patch.object(rt, '_WINDOWS', True))
        self.sleep = self.enterContext(patch.object(rt.time, 'sleep'))
        self.job = rt.WeMMRuntime(root)
        self.tmp = self.job._tmp = NS(name=str(self.path), cleanup=Mock())

    def test_wait_for_transient_windows_handle(self):
        self.tmp.cleanup.side_effect = [sharing(), sharing(), None]
        self.job.close()
        self.assertEqual(self.tmp.cleanup.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertIsNone(self.job._tmp)

    def test_directory_replaced_after_sharing_error_fails_closed(self):
        def replace(delay):
            self.path.rename(self.path.with_name('original'))
            self.path.mkdir()
            (self.path / 'unrelated').touch()
        self.sleep.side_effect = replace
        self.tmp.cleanup.side_effect = sharing()
        with self.assertRaises((RuntimeError, OSError)):
            self.job.close()
        self.tmp.cleanup.assert_called_once()
        self.assertTrue((self.path / 'unrelated').exists())

    def test_permanent_failure_stays_a_failure(self):
        self.tmp.cleanup.side_effect = sharing()
        with self.assertRaises(PermissionError):
            self.job.close()
        self.assertLess(self.tmp.cleanup.call_count, 12)
        self.assertIsNotNone(self.job._tmp)

    def test_wrong_permissions_not_retried(self):
        self.tmp.cleanup.side_effect = PermissionError('not a sharing violation')
        with self.assertRaises(PermissionError):
            self.job.close()
        self.sleep.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'Windows handle sharing')
    def test_native_shared_directory_release(self):
        tmp = self.job._tmp = tempfile.TemporaryDirectory(dir=rt._CACHE, prefix='job-')
        lock = Path(tmp.name, 'worker')
        lock.write_bytes(b'busy')
        with lock.open('rb') as stream:
            self.sleep.side_effect = lambda _: stream.close()
            try:
                self.job.close()
                self.sleep.assert_called()
                self.assertFalse(Path(tmp.name).exists())
            finally:
                stream.close()
                tmp.cleanup()
