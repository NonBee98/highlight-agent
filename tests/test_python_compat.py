"""Offline installer boundaries; do not create a venv, launch pip or probe a GPU."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap as boot, editor_wheels, native_bundle, runtime_setup


class EditorAbi(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(boot, '_safe', lambda path: path))  # POSIX lock on Windows too
        for name in ('_download', '_run', '_isolated', '_cuda'):
            self.enterContext(patch.object(boot, name, side_effect=AssertionError(name)))

    def test_download_and_install_use_identical_hashes(self):
        def inert(directory, record, offline):
            self.assertTrue(offline)
            return directory / record.rsplit('/', 1)[1]

        for system, base in (('linux', boot._LINUX), ('darwin', boot._MAC)):
            for minor in (12, 13, 14, 15):
                with self.subTest(system=system, minor=minor), patch.object(sys, 'platform', system), \
                        patch.object(sys, 'version_info', (3, minor, 0)), \
                        patch.object(os, 'confstr', return_value='glibc 2.39', create=True), \
                        patch.object(boot, '_wheel', side_effect=inert), patch.object(boot, '_verify') as verify, \
                        patch.object(boot, '_install_wheels', side_effect=InterruptedError) as install:
                    pip, wheels = boot._wheels(self.root, system, True, editor=True)
                    expected = [line for line in (boot._PIP + boot._COMMON + editor_wheels.select(base, minor)).splitlines() if line]
                    paths = [pip, *wheels]
                    self.assertEqual([p.name for p in paths], [line.rsplit('/', 1)[1] for line in expected])
                    with self.assertRaises(InterruptedError):
                        boot._install_editor(self.root, 'python', {}, pip, wheels)
                    verify.assert_called_once_with(pip, boot._PIP.split()[0])
                    self.assertEqual(install.call_args.args[-1], ['--require-hashes', *[
                        p.as_uri() + '#sha256=' + line.split()[0] for p, line in zip(paths, expected)]])
                    with self.assertRaises(boot.InstallError):
                        boot._install_editor(self.root, 'python', {}, pip, wheels[:-1])
                    install.assert_called_once()

    def test_unknown_abi_and_old_glibc_stop_before_any_wheel(self):
        with patch.object(boot, '_wheel') as download, patch.object(sys, 'platform', 'linux'):
            with patch.object(sys, 'version_info', (3, 99, 0)):
                with self.assertRaisesRegex(boot.InstallError, 'python -m pip install'):
                    boot._wheels(self.root, 'linux', False, editor=True)
            with patch.object(sys, 'version_info', (3, 15, 0)), \
                    patch.object(os, 'confstr', return_value='glibc 2.38', create=True):
                with self.assertRaisesRegex(boot.InstallError, 'glibc 2.39'):
                    boot._wheels(self.root, 'linux', False, editor=True)
            download.assert_not_called()
            self.assertFalse(list(self.root.iterdir()))

    def test_editor_and_worker_defaults_use_their_own_sites(self):
        python = self.root / 'bin/python'
        with patch.object(sys, 'version_info', (3, 14, 0)), patch.dict(os.environ, {}, clear=True):
            for minor, worker in ((14, False), (12, True)):
                site = self.root / f'lib/python3.{minor}/site-packages'
                site.mkdir(parents=True)
                boot._defaults(python, self.root, self.root, worker=worker)
                self.assertIn('HIGHLIGHT_HOME', (site / 'highlight_roots.pth').read_text('ascii'))

    def test_worker_guard_does_not_launch_an_incompatible_installer(self):
        for system in ('win32', 'linux'):
            with self.subTest(system=system), patch.object(sys, 'platform', system), \
                    patch.object(sys, 'version_info', (3, 13, 0)), \
                    patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(self.root), HIGHLIGHT_PORTABLE='0'):
                os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
                self.assertFalse(boot.can_install_ai())
                for mode in ('auto', 'cpu', 'cuda'):
                    with self.assertRaisesRegex(boot.InstallError, '3.12'):
                        boot.install_ai(mode, progress=lambda _: None)
                with patch.object(boot, 'ai_state', return_value='missing'), \
                        patch.object(runtime_setup, '_current', runtime_setup._Attempt('idle', '')) as attempt:
                    attempt.install = True
                    attempt.prepare()
                    self.assertEqual(runtime_setup.snapshot()[0], 'skipped')
                    self.assertIn('3.12', runtime_setup.wait(None, None))

    def test_intel_mac_worker_has_its_own_python_even_on_a_future_editor(self):
        with patch.object(sys, 'platform', 'darwin'), patch('platform.machine', return_value='x86_64'), \
                patch.object(sys, 'version_info', (3, 99, 0)), \
                patch.dict(os.environ, {'HIGHLIGHT_HOME': str(self.root)}, clear=True), \
                patch.object(native_bundle, 'media_platform'), patch.object(boot, 'ai_busy', return_value=False):
            self.assertTrue(boot.can_install_ai())
            self.assertIn('(3, 12)', native_bundle._PREFIX)
            self.assertIn('osx-64/python-3.12.', str(native_bundle._plan('darwin', 'cpu')[1]))