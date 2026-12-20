"""Offline checks for editor metadata, independent of the installed versions."""
from pathlib import Path
import unittest

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

from highlight_agent import bootstrap, windows_install


TEXT = (Path(__file__).resolve().parents[1] / 'requirements.txt').read_text('utf-8')
LOCK = (Path(__file__).resolve().parents[1] / 'requirements-windows.lock').read_text('ascii')
WINDOWS = dict(line.split()[0].split('==') for line in LOCK.splitlines() if line and not line.startswith('#'))
DIRECT = {'av', 'fastapi', 'gradio', 'httpx', 'numpy', 'openai', 'opencv-python-headless',
          'pillow', 'portable-ffmpeg-full', 'uvicorn'}


class EditorDependencies(unittest.TestCase):
    def selected(self, system, machine):
        env = {'sys_platform': system, 'platform_machine': machine}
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

    def test_editor_versions(self):
        for system, machine, lock in [('win32', 'AMD64', None), ('linux', 'x86_64', bootstrap._LINUX),
                                      ('darwin', 'x86_64', bootstrap._MAC)]:
            with self.subTest(system=system):
                versions = WINDOWS.copy()
                if lock is not None:
                    versions = {}
                    for record in (bootstrap._COMMON + lock).splitlines():
                        if record:
                            digest, path = record.split()
                            self.assertRegex(digest, r'^[0-9a-f]{64}$')
                            name, version, _, _ = parse_wheel_filename(Path(path).name)
                            self.assertNotIn(name, versions)
                            versions[name] = version
                deps = self.selected(system, machine)
                for name, spec in deps.items():
                    self.assertIn(versions[name], spec, name)
                    if name == 'portable-ffmpeg-full':
                        self.assertEqual(str(spec), '==0.5.0')
                    else:
                        self.assertCountEqual([s.operator for s in spec], ['>=', '<'])
                self.assertIn('19.0.2', deps['av'])
                self.assertNotIn('19.0.1', deps['av'])
                self.assertNotIn('20', deps['av'])
                self.assertEqual('2.2.6' in deps['numpy'], system == 'darwin')
                self.assertEqual('5.1.0.95' in deps['opencv-python-headless'], system != 'darwin')

    def test_windows_lock_rejects_options_and_ambiguous_files(self):
        windows_install._check_lock(LOCK)
        for bad in ('-r other', '--extra-index-url https://invalid/', 'pkg @ file:///x',
                    'pkg==1 --hash=sha256:0', 'pkg==1', 'pip==1 --hash=sha256:' + '0' * 64):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                windows_install._check_lock(LOCK + '\n' + bad)

    def test_windows_source_grammar(self):
        windows_install._check_requirements(TEXT)
        for bad in ('--index-url https://invalid/', '-r deps.txt', '-e .', '../pkg==1',
                    r'C:\pkg.whl', 'pkg @ file:///x', 'pkg[extra]>=1,<2', 'pkg==1 --no-deps',
                    'pkg>=1,<2; sys_platform == "win32"', 'pkg>=1,<2; ', 'pkg==1\\\n--pre',
                    'pkg>=1,<2 @ https://invalid/', 'pkg==1; sys_platform == "darwin" and '
                    'platform_machine == "x86_64" --pre', 'pkg>=1,<2,', 'pkg>=1', 'pkg==1.*'):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                windows_install._check_requirements(TEXT + '\n' + bad)
