"""Simulate startup platform checks, not native filesystem or media support."""
import os
import platform
import subprocess
import sys
import sysconfig
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap, entrypoints, media_tools


class DataRootRequested(Exception):
    """Stop after the startup gate, before the host's filesystem rules apply."""


class PlatformStartup(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SYSTEM_VERSION_COMPAT='1', clear=True))
        self.enterContext(patch.object(sys, 'version_info', (3, 12, 0)))
        self.data_root = self.enterContext(patch.object(entrypoints, 'data_root', side_effect=DataRootRequested))

    def check_host(self, system, reported, expected, *, machine='x86_64', probe=None, status=0):
        def sw_vers(args, **options):
            if probe is None:
                self.fail(f'unexpected subprocess on {system}: {args}')
            self.assertEqual(tuple(args), ('/usr/bin/sw_vers', '-productVersion'))
            self.assertEqual(options['env'].get('SYSTEM_VERSION_COMPAT'), '0')
            self.assertGreater(options['timeout'], 0)
            if isinstance(probe, Exception):
                raise probe
            text = options.get('text') or options.get('encoding') or options.get('universal_newlines')
            result = subprocess.CompletedProcess(args, status, probe if text else probe.encode())
            if options.get('check'):
                result.check_returncode()
            return result

        # These strict checks are for locked installers, never editor launch.
        checks = (
            (media_tools.media_platform, expected, media_tools.StartupError),
            (bootstrap._platform, system if expected and system != 'win32' else None, RuntimeError),
        )
        for check, accepted, error in checks:
            with self.subTest(entry=check.__name__), patch.object(sys, 'platform', system), \
                    patch.object(platform, 'machine', return_value=machine), \
                    patch.object(platform, 'mac_ver', return_value=(reported, ('', '', ''), machine)), \
                    patch.object(subprocess, 'run', side_effect=sw_vers) as run:
                self.data_root.reset_mock()
                if accepted is None:
                    with self.assertRaises(error):
                        check()
                    self.data_root.assert_not_called()
                else:
                    self.assertEqual(check(), accepted)
                if probe is None:
                    run.assert_not_called()
                else:
                    run.assert_called()
                self.assertEqual(os.environ['SYSTEM_VERSION_COMPAT'], '1')

    def test_intel_compatibility_versions(self):
        for reported, actual in [('10.16', '13.6.9'), ('10.16', '13.0'), ('10.16.7', '15.2.1')]:
            with self.subTest(reported=reported, actual=actual):
                self.check_host('darwin', reported, 'osx', probe=actual + '\n')

    def test_locked_installer_rejects_old_or_unverified_macos(self):
        for output, status in [('10.16', 0), ('12.7.6', 0), ('', 0), ('13.invalid', 0), ('15.2', 1)]:
            with self.subTest(output=output, status=status):
                self.check_host('darwin', '10.16', None, probe=output + '\n', status=status)
        self.check_host('darwin', '10.16.0', None, probe=subprocess.TimeoutExpired('sw_vers', 1))

    def test_other_macs_do_not_probe(self):
        for reported, expected in [('13.0', 'osx'), ('15.2.1', 'osx'), ('12.7', None), ('10.15.7', None)]:
            with self.subTest(reported=reported):
                self.check_host('darwin', reported, expected)
        self.check_host('darwin', '10.16', None, machine='aarch64')
        self.check_host('darwin', '14.6', None, machine='arm64')
        self.check_host('darwin', '15.0', 'osx-arm64', machine='arm64')

    def test_arm_compatibility_version(self):
        self.check_host('darwin', '10.16', 'osx-arm64', machine='arm64', probe='15.2\n')
        self.check_host('darwin', '10.16', None, machine='arm64', probe='14.7\n')

    def test_windows_does_not_probe(self):
        with patch.object(os, 'name', 'nt'), patch.object(sysconfig, 'get_platform', return_value='win-amd64'):
            self.check_host('win32', '10.16', 'windows', machine='AMD64')

    def test_linux_does_not_probe(self):
        self.check_host('linux', '10.16', 'linux')

    def test_editor_selects_payload_without_platform_or_release_gate(self):
        for system, machine, payload in [('darwin', 'arm64', 'osx-arm64'), ('darwin', 'x86_64', 'osx'),
                                         ('linux', 'AMD64', 'linux'), ('linux', 'aarch64', 'linux-arm64'),
                                         ('linux', 'arm64', 'linux-arm64'), ('linux', 'riscv64', None),
                                         ('freebsd14', 'amd64', None), ('future', '', None)]:
            with self.subTest(system=system, machine=machine), patch.object(sys, 'platform', system), \
                    patch.object(platform, 'machine', return_value=machine), \
                    patch.object(platform, 'mac_ver', side_effect=AssertionError('unexpected macOS gate')), \
                    patch.object(subprocess, 'run', side_effect=AssertionError('unexpected sw_vers')):
                self.assertEqual(media_tools.editor_payload(), payload)
                with self.assertRaises(DataRootRequested):
                    entrypoints._prepare_data()

    def test_editor_minimum_is_not_an_ai_or_offline_lock(self):
        for system, media in (('linux', 'linux'), ('darwin', 'osx')):
            with patch.object(sys, 'platform', system), patch.object(platform, 'machine', return_value='x86_64'), \
                    patch.object(platform, 'mac_ver', return_value=('13.0', (), 'x86_64')):
                for minor in (13, 14, 15, 99):
                    with self.subTest(system=system, minor=minor), patch.object(sys, 'version_info', (3, minor, 0)):
                        self.assertEqual(media_tools.media_platform(), media)
                        self.assertEqual(bootstrap._platform(editor=True), system)
                        with self.assertRaises(DataRootRequested):
                            entrypoints._prepare_data()
                        if system == 'linux':
                            with self.assertRaisesRegex(bootstrap.InstallError, 'CPython 3.12'):
                                bootstrap._platform()
                        else:
                            self.assertEqual(bootstrap._platform(), 'darwin')
                with patch.object(sys, 'version_info', (3, 11, 0)):
                    self.assertEqual(media_tools.editor_payload(), media)
                    with self.assertRaises(DataRootRequested):
                        entrypoints._prepare_data()
                    with self.assertRaises(media_tools.StartupError):
                        media_tools.media_platform()
                    with self.assertRaises(bootstrap.InstallError):
                        bootstrap._platform(editor=True)
                with patch.object(sys, 'version_info', (3, 10, 0)), self.assertRaisesRegex(media_tools.StartupError, '3.11'):
                    entrypoints._prepare_data()


if __name__ == '__main__':
    unittest.main()
