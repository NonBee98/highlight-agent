"""Apple Silicon editor preflight and offline lock; no hardware or downloads."""
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename

from highlight_agent import bootstrap, editor_wheels, entrypoints, media_tools


class AppleEditorTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.machine = self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.mac = self.enterContext(patch.object(platform, 'mac_ver', return_value=('15.0', (), 'arm64')))

    def test_editor_selects_arm_payload_even_when_version_is_unavailable(self):
        self.assertEqual(media_tools.editor_payload(), 'osx-arm64')
        self.machine.return_value = 'ARM64'
        with patch.object(entrypoints, 'data_root', side_effect=FileNotFoundError):
            for version in ('10.16', '14.7.1', '26.1.0', '', '15.0beta', None):
                self.mac.return_value = (version, (), 'arm64')
                with self.subTest(version=version):
                    self.assertEqual(media_tools.editor_payload(), 'osx-arm64')
                    with self.assertRaisesRegex(media_tools.StartupError, 'HIGHLIGHT_HOME'):
                        entrypoints._prepare_data()
            self.mac.assert_not_called()

    def test_locked_installer_compatibility_probe_respects_architecture(self):
        self.enterContext(patch.object(sys, 'version_info', (3, 12, 0)))
        self.mac.return_value = ('10.16', (), '')
        with patch.object(subprocess, 'run') as run:
            self.machine.return_value = 'x86_64'
            run.return_value = subprocess.CompletedProcess([], 0, b'13.6\n')
            self.assertEqual(media_tools.media_platform(), 'osx')
            self.machine.return_value = 'arm64'
            with self.assertRaisesRegex(media_tools.StartupError, 'macOS 15'):
                media_tools.media_platform()
            run.return_value = subprocess.CompletedProcess([], 0, b'15.2\n')
            self.assertEqual(media_tools.media_platform(), 'osx-arm64')
            self.assertEqual(run.call_args.kwargs['env'], {'SYSTEM_VERSION_COMPAT': '0'})
            self.assertEqual(run.call_count, 3)

    @unittest.skipUnless(media_tools.editor_payload(), 'requires portable-ffmpeg dependency')
    def test_manifest_and_cache_id(self):
        from portable_ffmpeg import Architectures, OperatingSystems, core
        config = core.DOWNLOAD_URLS[OperatingSystems.OSX][Architectures.ARM64]
        self.assertEqual(media_tools._PAYLOADS['osx-arm64'],
                         (config.cache_id, config.sha256, config.binary_sha256))
        self.assertNotEqual(config.cache_id, media_tools._PAYLOADS['osx'][0])

    @unittest.skipUnless(os.name == 'posix' and media_tools.editor_payload(), 'POSIX extraction and cache guard')
    def test_bad_archive_never_uses_intel_or_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'ffmpeg.tar.xz').write_bytes(b'corrupt')
            intel = root / ('osx-amd64-' + media_tools._PAYLOADS['osx'][0])
            intel.mkdir()
            with patch.object(media_tools.resources, 'files', return_value=root), \
                    patch.object(urllib.request, 'urlopen', side_effect=AssertionError('unexpected download')), \
                    self.assertRaisesRegex(media_tools.StartupError, 'portable-ffmpeg-full'):
                media_tools._verified_dir(root, media_tools.editor_payload())
            self.assertTrue(intel.is_dir())

    def test_lock_matches_target_and_direct_requirements(self):
        pins = Path(__file__).resolve().parents[1] / 'requirements.txt'
        requirements = [Requirement(line) for line in pins.read_text('utf-8').splitlines()
                        if line and not line.startswith('#')]
        platforms = list(mac_platforms((15, 0), 'arm64'))
        for minor in (12, 13, 14, 15):
            with self.subTest(minor=minor), patch.object(bootstrap, '_editor_minor', return_value=minor):
                target = set(cpython_tags((3, minor), [f'cp3{minor}'], platforms))
                target.update(compatible_tags((3, minor), platforms=platforms))
                found = {}
                for row in bootstrap._editor_records('darwin'):
                    digest, path = row.split()
                    self.assertRegex(digest, r'^[0-9a-f]{64}$')
                    self.assertRegex(path, r'^[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/[\w.\-]+\.whl$')
                    name, version, _, tags = parse_wheel_filename(Path(path).name)
                    self.assertTrue(tags & target, path)
                    self.assertNotIn(name, found)
                    found[name] = version
                    if name == 'portable-ffmpeg-full':
                        self.assertTrue(path.endswith('-macosx_12_0_arm64.whl'))
                        self.assertEqual(digest, 'c146f8c37e25f964c1333a65e27c42068e2b33b727a0ad67df8b7f523329e3b6')
                expected = {parse_wheel_filename(Path(line).name)[0]
                            for line in (bootstrap._COMMON + bootstrap._MAC).splitlines() if line}
                self.assertEqual(set(found), expected | ({'audioop-lts'} if minor >= 13 else set()))
                env = {'sys_platform': 'darwin', 'platform_machine': 'arm64', 'python_version': f'3.{minor}'}
                selected = [r for r in requirements if not r.marker or r.marker.evaluate(env)]
                for name in ('numpy', 'opencv-python-headless'):
                    self.assertEqual(sum(r.name == name for r in selected), 1)
                for req in selected:
                    self.assertIn(found[req.name], req.specifier)

    def test_no_partial_lock_or_intel_fallback(self):
        self.assertEqual(editor_wheels.select(bootstrap._LINUX, 12), bootstrap._LINUX)
        for minor in (12, 15):
            with self.assertRaises(ValueError):
                editor_wheels.select(bootstrap._MAC.replace('/av-', '/unknown-'), minor)
            with self.assertRaises(ValueError):
                editor_wheels.select(bootstrap._MAC + bootstrap._MAC, minor)
        with self.assertRaises(ValueError):
            editor_wheels.select(bootstrap._MAC, 99)
        self.machine.return_value = 'x86_64'
        self.assertEqual(editor_wheels.select(bootstrap._MAC, 12), bootstrap._MAC)
