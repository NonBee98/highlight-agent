"""Native installer contracts. No driver, model, service or internet access."""
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap, entrypoints, native_bundle as native, paths


class NativeLock(unittest.TestCase):
    @patch.object(platform, 'machine', lambda: 'x86_64')  # Intel conda, including on ARM hosts.
    def test_native_plans(self):
        for system, mode, suffix in [('win32', 'cpu', '+cpu'), ('win32', 'cuda', '+cu128'), ('darwin', 'cpu', '')]:
            wheels, conda, pins = native._plan(system, mode)
            for pin in ('torch==2.10.0' + suffix, 'torchvision==0.25.0' + suffix,
                        'psutil==7.2.2', 'transformers==5.2.0', 'numpy==2.2.6'):
                self.assertIn(pin, pins)
            self.assertEqual(len(pins), len(set(p.split('==')[0] for p in pins)))
            for record in [*wheels, *conda, native.lock.MICROMAMBA]:
                sha, name = record.split()
                self.assertRegex(sha, r'^[0-9a-f]{64}$')
                self.assertNotRegex(name, 'manylinux|transnet|arm64|seccomp|triton')
            if system == 'win32':
                self.assertFalse(conda)
                self.assertIn(bootstrap._PIP.strip(), wheels)
                self.assertTrue(all(w.endswith(('win_amd64.whl', 'any.whl')) for w in wheels))
            else:
                self.assertTrue(all(r.split()[1].startswith(('osx-64/', 'noarch/')) for r in conda))
                self.assertIn('pytorch-2.10.0-cpu_generic_py312', str(conda))
                self.assertNotIn('pytorch', str(wheels))
        with self.assertRaises(ValueError):
            native._plan('darwin', 'cuda')

    def test_interpreter(self):
        home = Path.cwd().absolute()
        with patch.dict(os.environ, {'HIGHLIGHT_HOME': str(home)}, clear=True):
            for system, exe in [('win32', 'Scripts/python.exe'), ('darwin', 'bin/python'), ('linux', 'bin/python')]:
                with patch.object(sys, 'platform', system):
                    self.assertEqual(paths.wemm_python(), home / '.venv-wemm' / exe)
                    with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON=str(home / 'external')):
                        self.assertEqual(paths.wemm_python(), home / 'external')
                        self.assertFalse(bootstrap.can_install_ai())
            with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON='relative'):
                with self.assertRaises(ValueError):
                    paths.wemm_python()

    def test_environment(self):
        tmp = Path.cwd().absolute()
        with patch.dict(os.environ, {'PYTHONPATH': 'bad', 'MAMBA_ROOT_PREFIX': 'bad', 'CONDA_PREFIX': 'bad',
                                     'PIP_INDEX_URL': 'bad', 'SystemRoot': 'C:\\Windows', 'HF_TOKEN': 'bad'}, clear=True):
            for system in ('win32', 'darwin'):
                with patch.object(sys, 'platform', system):
                    env = native._env(tmp)
                    self.assertNotIn('bad', env.values())
                    self.assertEqual(env['HOME'], str(tmp))
                    self.assertEqual(env['PIP_NO_INDEX'], '1')
                    self.assertEqual(env['USERNAME'], 'highlight')
                    self.assertEqual(env['TORCHINDUCTOR_CACHE_DIR'], str(tmp / 'inductor'))
                    if system == 'darwin':
                        self.assertEqual(env['SYSTEM_VERSION_COMPAT'], '0')
                        self.assertEqual(env['MAMBA_ROOT_PREFIX'], str(tmp / 'mamba'))


@unittest.skipUnless(os.name == 'posix' and sys.version_info[:2] >= (3, 12), 'POSIX path simulation')
class IntelInstaller(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / '我的 Library'
        self.enterContext(patch.dict(os.environ, {'HIGHLIGHT_HOME': str(self.home)}, clear=True))
        self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.enterContext(patch.object(platform, 'machine', return_value='x86_64'))
        self.enterContext(patch.object(platform, 'mac_ver', return_value=('13.6.9', (), 'x86_64')))
        self.enterContext(patch.object(bootstrap, '_download', side_effect=AssertionError('network')))
        self.enterContext(patch.object(bootstrap, '_cuda', side_effect=AssertionError('driver')))

    def test_startup_and_install_gate(self):
        self.assertTrue(bootstrap.can_install_ai())
        self.assertFalse(self.home.exists())
        with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON='/external/python'):
            self.assertEqual(entrypoints._prepare_data(), self.home)
            self.assertEqual(os.environ['HIGHLIGHT_RUNTIME_ROOT'], str(self.home))
            self.assertFalse(bootstrap.can_install_ai())
            with self.assertRaises(RuntimeError):
                bootstrap.install_ai('cpu')
        with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(self.home / 'other')):
            entrypoints._prepare_data()
            self.assertEqual(os.environ['HIGHLIGHT_RUNTIME_ROOT'], str(self.home / 'other'))
        (self.home / '.venv-transnet').mkdir()
        self.assertTrue(bootstrap.can_install_ai())
        (self.home / '.venv-wemm').mkdir()
        self.assertFalse(bootstrap.can_install_ai())
        with self.assertRaises(FileExistsError):
            bootstrap.install_ai('cpu')

    def test_macos_compatibility_probe(self):
        with patch.object(platform, 'mac_ver', return_value=('10.16', (), 'x86_64')), \
             patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, b'13.6.9\n')) as run:
            self.assertTrue(bootstrap.can_install_ai())
            self.assertEqual(run.call_args.kwargs['env'], {'SYSTEM_VERSION_COMPAT': '0'})

    def test_offline_and_unsupported_modes(self):
        with self.assertRaises(ValueError):
            bootstrap.install_ai('cuda')
        with self.assertRaises(FileNotFoundError):
            bootstrap.install_ai('auto', offline=True)
        self.assertFalse((self.home / '.venv-wemm').exists())
        self.assertFalse((self.home / '.venv-transnet').exists())
        with patch.object(native, 'install', return_value='cpu') as install:
            self.assertEqual(bootstrap.main(['--cpu', '--offline', '--prepare-only']), 0)
            install.assert_called_once_with('cpu', offline=True, bundle=None, prepare_only=True)

    def test_rollback_and_interpreter_boundary(self):
        self.home.mkdir(mode=0o700)
        target = self.home / '.venv-wemm'
        stage = self.home / 'prefix'
        (stage / 'bin').mkdir(parents=True)
        (stage / 'bin/python').touch()
        with patch.object(native, '_conda_prefix', return_value=stage), patch.object(bootstrap, '_run'):
            with self.assertRaises(KeyboardInterrupt):
                with native._worker(target, self.home, {}, {}, ['conda']) as python:
                    self.assertEqual(python, target / 'bin/python')
                    raise KeyboardInterrupt
            self.assertFalse(target.exists())
            (stage / 'bin').mkdir(parents=True)
            (stage / 'bin/python').symlink_to(sys.executable)
            with self.assertRaises(ValueError):
                with native._worker(target, self.home, {}, {}, ['conda']):
                    self.fail('outside interpreter')
            self.assertFalse(target.exists())
        with self.assertRaises(ValueError):
            bootstrap.install_ai('cpu', bundle=target / 'inside')
        link = self.home / 'link'
        link.symlink_to(self.home)
        with self.assertRaises(ValueError):
            bootstrap.install_ai('cpu', bundle=link / 'outside')


if __name__ == '__main__':
    unittest.main()