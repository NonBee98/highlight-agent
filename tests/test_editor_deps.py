"""Offline checks for editor metadata, independent of the installed versions."""
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

from highlight_agent import bootstrap, editor_wheels, windows_install


TEXT = (Path(__file__).resolve().parents[1] / 'requirements.txt').read_text('utf-8')
LOCK = (Path(__file__).resolve().parents[1] / 'requirements-windows.lock').read_text('ascii')
WINDOWS = [Requirement(line.partition(' --hash=')[0]) for line in LOCK.splitlines()
           if line and not line.startswith('#')]
DIRECT = {'av', 'fastapi', 'gradio', 'httpx', 'numpy', 'openai', 'opencv-python-headless',
          'pillow', 'portable-ffmpeg-full', 'uvicorn'}


class EditorDependencies(unittest.TestCase):
    def selected(self, system, machine, minor):
        env = {'sys_platform': system, 'platform_machine': machine, 'python_version': f'3.{minor}'}
        selected = {}
        for line in TEXT.splitlines():
            if not line or line.startswith('#'):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate(env):
                continue
            self.assertNotIn(req.name, selected)
            selected[req.name] = req.specifier
        self.assertEqual(selected.keys(), DIRECT)
        return selected

    def test_python_311_and_media_wheel_availability(self):
        for system, machine in [('win32', 'AMD64'), ('linux', 'aarch64'), ('linux', 'x86_64'),
                                ('darwin', 'x86_64'), ('darwin', 'arm64')]:
            with self.subTest(system=system, machine=machine):
                deps = self.selected(system, machine, 11)
                self.assertNotIn('18.1.0', deps['av'])
                self.assertIn('18.1.1', deps['av'])
                self.assertNotIn('19.0.1', deps['av'])
                self.assertIn('0.5.0', deps['portable-ffmpeg-full'])
                self.assertIn('19.1.0', self.selected(system, machine, 16)['av'])
        for system, machine in [('win32', 'ARM64'), ('linux', 'riscv64'), ('freebsd', 'amd64')]:
            env = {'sys_platform': system, 'platform_machine': machine, 'python_version': '3.12'}
            for line in TEXT.splitlines():
                if line.startswith('portable-ffmpeg-full'):
                    self.assertFalse(Requirement(line).marker.evaluate(env))

    def test_editor_versions(self):
        metadata = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text('utf-8'))
        self.assertEqual(metadata['project']['requires-python'], '>=3.11')
        for system, machine, lock in [('win32', 'AMD64', None), ('linux', 'x86_64', bootstrap._LINUX),
                                      ('darwin', 'x86_64', bootstrap._MAC),
                                      ('darwin', 'arm64', bootstrap._MAC)]:
            for minor in (12, 13, 14, 15):
                with self.subTest(system=system, machine=machine, minor=minor), patch('platform.machine', return_value=machine):
                    self.check_versions(system, machine, lock, minor)

    def check_versions(self, system, machine, lock, minor):
        if lock is None:
            env = {'python_version': f'3.{minor}'}
            versions = {req.name: next(iter(req.specifier)).version for req in WINDOWS
                        if not req.marker or req.marker.evaluate(env)}
        else:
            versions = {}
            with patch('sys.platform', system):
                records = editor_wheels.select(lock, minor)
            for record in (bootstrap._COMMON + records).splitlines():
                if record:
                    digest, path = record.split()
                    self.assertRegex(digest, r'^[0-9a-f]{64}$')
                    name, version, _, _ = parse_wheel_filename(Path(path).name)
                    self.assertNotIn(name, versions)
                    versions[name] = version
        self.assertEqual('audioop-lts' in versions, minor >= 13)
        deps = self.selected(system, machine, minor)
        for name, spec in deps.items():
            self.assertIn(versions[name], spec, name)
            if name == 'portable-ffmpeg-full':
                self.assertEqual(str(spec), '==0.5.0')
            else:
                self.assertCountEqual([s.operator for s in spec], ['>=', '<'])
        self.assertIn('19.0.2', deps['av'])
        self.assertNotIn('19.0.1', deps['av'])
        self.assertNotIn('20', deps['av'])
        intel_mac = system == 'darwin' and machine == 'x86_64'
        self.assertEqual('2.2.6' in deps['numpy'], intel_mac and minor < 14)
        self.assertEqual('5.1.0.95' in deps['opencv-python-headless'], not intel_mac)
        if intel_mac and minor >= 14:
            self.assertEqual(deps['numpy'], Requirement('numpy>=2.4.6,<3').specifier)
            self.assertEqual(deps['opencv-python-headless'], Requirement('opencv-python-headless>=4.11.0.86,<4.14').specifier)

    def test_windows_lock_rejects_options_and_ambiguous_files(self):
        windows_install._check_lock(LOCK)
        for bad in ('-r other', '--extra-index-url https://invalid/', 'pkg @ file:///x',
                    'pkg==1 --hash=sha256:0', 'pkg==1', 'pip==1 --hash=sha256:' + '0' * 64):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                windows_install._check_lock(LOCK + '\n' + bad)

    def test_only_audioop_can_have_the_fixed_marker(self):
        h = ' --hash=sha256:' + 'a' * 64
        base = 'pip==1' + h + '\nsetuptools==1' + h + '\n'
        audio = 'audioop-lts==0.2.2; python_version >= "3.13"'
        windows_install._check_lock(base + audio + h + '\npkg==1' + h + h.replace('a' * 64, '0' * 64))
        for bad in (audio.replace('0.2.2', '1') + h, audio.replace('3.13', '3.12') + h,
                    audio.replace('audioop-lts', 'pkg') + h, 'audioop-lts==0.2.2' + h,
                    'pkg==1' + h + h.upper(), 'pkg==1' + h + h[:-1], 'pkg==1' + h + ' ' + h,
                    'pkg==1' + h + ' --no-index', 'pkg==1' + h + h.replace('sha256:', 'sha1:'),
                    'pkg==1' + h + '\npkg==2' + h, audio + h + '\n' + audio + h):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                windows_install._check_lock(base + bad)

    def test_windows_source_grammar(self):
        windows_install._check_requirements(TEXT)
        for bad in ('--index-url https://invalid/', '-r deps.txt', '-e .', '../pkg==1',
                    r'C:\pkg.whl', 'pkg @ file:///x', 'pkg[extra]>=1,<2', 'pkg==1 --no-deps',
                    'pkg>=1,<2; sys_platform == "win32"', 'pkg>=1,<2; ', 'pkg==1\\\n--pre',
                    'pkg>=1,<2 @ https://invalid/', 'pkg==1; sys_platform == "darwin" and '
                    'platform_machine == "x86_64" --pre', 'pkg>=1,<2,', 'pkg>=1', 'pkg==1.*'):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                windows_install._check_requirements(TEXT + '\n' + bad)
