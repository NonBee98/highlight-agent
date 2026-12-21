"""Apple Silicon installer and restart boundaries; no network, Torch or models."""
from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap as boot, native_bundle as native, paths, runtime_setup


class AppleInstaller(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.home = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.worker = self.home / '.venv-wemm'
        self.offline = self.home / 'offline/wemm-osx-arm64'
        enter(patch.dict(os.environ, {'HIGHLIGHT_HOME': str(self.home)}, clear=True))
        enter(patch.object(sys, 'platform', 'darwin'))
        enter(patch.object(sys, 'version_info', (3, 12, 0)))
        enter(patch.object(platform, 'machine', return_value='arm64'))
        enter(patch.object(platform, 'mac_ver', return_value=('15.1', (), 'arm64')))
        for mod, name in ((boot, '_cuda'), (boot, '_download'), (boot, '_run'),
                          (boot, '_isolated'), (native, '_conda_prefix')):
            enter(patch.object(mod, name, side_effect=AssertionError(name)))
        if os.name == 'nt':  # Windows path semantics cannot exercise POSIX permissions or flock.
            enter(patch.object(boot, '_safe', lambda p: p))
            enter(patch.object(boot, '_ai_lock', side_effect=lambda *a, **kw: nullcontext()))
            enter(patch.object(native, 'private_dir', lambda p: p.mkdir(parents=True, exist_ok=True)))

    def test_apple_release_lock(self):
        records, conda, pins = native._plan('darwin', 'cpu')
        self.assertFalse(conda)
        self.assertEqual(len(records), len(set(pins)))
        self.assertIn(boot._PIP.strip(), records)
        for record in records:
            self.assertRegex(record, r'^[0-9a-f]{64} [0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/[^/ ]+-(?:any|macosx_1[1-5]_0_arm64)\.whl$')
        for pin in ('torch==2.10.0', 'torchvision==0.25.0', 'transnetv2_pytorch==1.0.5',
                    'pandas==3.1.2', 'ffmpeg_python==0.2.0', 'python_dateutil==4.0.0', 'tzdata==2026.6'):
            self.assertIn(pin, pins)
        with self.assertRaises(ValueError):
            native._plan('darwin', 'cuda')
        with patch.object(platform, 'machine', return_value='x86_64'):
            self.assertTrue(native._plan('darwin', 'cpu')[1])

    def test_abi_gate_before_install(self):
        with patch.object(sys, 'version_info', (3, 13, 0)):
            self.assertTrue(boot.needs_worker_python())
            self.assertFalse(boot.can_install_ai())
            with self.assertRaisesRegex(boot.InstallError, '3.12'):
                boot.install_ai('auto', progress=lambda text: None)
            self.assertEqual(boot.prepare_initial_ai(), 'editor-only')
            with patch.object(platform, 'machine', return_value='x86_64'):
                self.assertFalse(boot.needs_worker_python())
        self.assertTrue(boot.can_install_ai())
        self.assertEqual(boot._platform(), 'darwin')
        self.assertFalse(self.worker.exists())

    def test_cache_selection_and_integrity(self):
        seen = []
        def wheel(folder, record, offline):
            self.assertTrue(offline)
            self.assertEqual(folder, self.offline)
            seen.append(record)
            return folder / record.rsplit('/', 1)[1]
        self.offline.mkdir(parents=True)
        with patch.object(boot, '_wheel', side_effect=wheel):
            self.assertEqual(boot.main(['--auto', '--prepare-only', '--offline']), 0)
        self.assertCountEqual(seen, native._plan('darwin', 'cpu')[0])
        self.assertFalse(self.worker.exists())
        first = native._plan('darwin', 'cpu')[0][0]
        bad = self.offline / first.rsplit('/', 1)[1]
        bad.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            boot.install_ai('auto', offline=True)
        self.assertFalse(self.worker.exists())
        self.assertEqual(bad.read_bytes(), b'corrupt')

    def test_auto_native_without_conda_or_cuda(self):
        self.offline.mkdir(parents=True)
        def wheel(folder, record, offline):
            self.assertTrue(offline)
            return folder / record.rsplit('/', 1)[1]
        with patch.object(boot, '_wheel', side_effect=wheel), \
                patch.object(boot, '_run', side_effect=self.fake_venv), \
                patch.object(native, '_install_wheels', side_effect=InterruptedError) as install:
            self.assertEqual(boot.main(['--auto', '--offline']), 1)
        install.assert_called_once()
        self.assertEqual(install.call_args.args[0], self.worker / 'bin/python')
        self.assertIn('torch==2.10.0', install.call_args.args[-1])
        self.assertFalse(self.worker.exists())
        self.assertFalse(boot.ai_busy())

    def test_install_pip_and_probe(self):
        records, _, pins = native._plan('darwin', 'cpu')
        self.offline.mkdir(parents=True)
        files = {r: self.offline / r.rsplit('/', 1)[1] for r in records}
        files[boot._PIP.strip()].touch()
        with patch.object(boot, '_verify') as verify, patch.object(boot, '_run') as run:
            native._install_wheels(self.worker / 'bin/python', native._env(self.home), files, records, pins)
        verify.assert_any_call(self.home / files[boot._PIP.strip()].name, boot._PIP.split()[0])
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(verify.call_args.args[0].name, 'transnetv2-pytorch-weights.pth')
        install, check, probe = [c.args for c in run.call_args_list]
        for flag in ('--require-virtualenv', '--isolated', '--no-index', '--no-deps', '--require-hashes',
                     '--only-binary=:all:', '--no-compile'):
            self.assertIn(flag, install)
        self.assertEqual(list(install[-len(files):]), [files[r].as_uri() + '#sha256=' + r.split()[0] for r in records])
        self.assertEqual(check[-1], 'check')
        self.assertIn('transnetv2_pytorch', probe[3])
        self.assertEqual(probe[1]['CUDA_VISIBLE_DEVICES'], '')

    def fake_venv(self, python, env, *args):
        if 'venv' in args:
            self.assertIn('--copies', args)
            self.assertIn('--without-pip', args)
            root = args[-1]
            (root / 'bin').mkdir()
            (root / 'bin/python').write_bytes(b'not executable code')
            (root / 'bin/python').chmod(0o700)
            (root / 'pyvenv.cfg').write_text('version = 3.12.9\ninclude-system-site-packages = false\n')
        else:
            self.assertEqual(python, self.worker / 'bin/python')
            self.assertIn('arm64', args[1])

    def test_interrupt_rolls_back(self):
        with patch.object(boot, '_run', side_effect=self.fake_venv), self.assertRaises(KeyboardInterrupt):
            with native._worker(self.worker, self.home, {}, {}, []):
                raise KeyboardInterrupt
        self.assertFalse(self.worker.exists())

    def test_restart_and_cross_isa(self):
        site = self.worker / 'lib/python3.12/site-packages'
        with patch.object(boot, '_run', side_effect=self.fake_venv):
            with native._worker(self.worker, self.home, {}, {}, []) as python:
                for name in ('torch', 'torchvision', 'transformers', 'safetensors', 'av', 'scipy',
                             'psutil', 'accelerate', 'numpy', 'PIL', 'tokenizers', 'transnetv2_pytorch',
                             'ffmpeg', 'tqdm', 'pandas'):
                    (site / name).mkdir(parents=True)
                    (site / name / '__init__.py').write_text('raise AssertionError("worker imported")')
                for name in ('torch/_C.cpython-312-darwin.so', 'torchvision/_C.so',
                             'transnetv2_pytorch/transnetv2-pytorch-weights.pth'):
                    (site / name).write_bytes(b'inert')
                (site / 'soundfile.py').touch()
                for package, abi in [('torch-2.10.0', 'none'), ('torchvision-0.25.0', 'cp312')]:
                    info = site / (package + '.dist-info')
                    info.mkdir()
                    (info / 'WHEEL').write_text(f'Tag: cp312-{abi}-macosx_11_0_arm64\n')
                self.assertEqual(boot.ai_state(), 'incomplete')
        self.assertEqual(boot.ai_state(), 'ready')
        self.assertEqual(paths.wemm_python(), python)
        self.assertEqual(boot.transnet_python(), python)
        attempt = runtime_setup._Attempt('idle', '')
        attempt.prepare()
        self.assertEqual(attempt.status[0], 'ready')
        self.assertIn('MPS', attempt.status[1])
        with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON=str(self.home / 'external')):
            self.assertIsNone(boot.transnet_python())
            self.assertEqual(boot.ai_state(), 'external')
        with patch.object(sys, 'version_info', (3, 14, 0)), redirect_stdout(io.StringIO()) as text:
            self.assertEqual(boot.main(['--auto', '--offline']), 0)
            self.assertNotIn('CUDA', text.getvalue())
            self.assertIn('MPS', text.getvalue())
        with patch.object(platform, 'machine', return_value='x86_64'):
            self.assertNotEqual(boot.ai_state(), 'ready')
            self.assertFalse(paths.wemm_python().is_file())
            self.assertIsNone(boot.transnet_python())
        (site / 'torch-2.10.0.dist-info/WHEEL').write_text('Tag: cp312-none-macosx_10_15_x86_64\n')
        self.assertEqual(boot.ai_state(), 'incomplete')
        self.assertFalse(paths.wemm_python().is_file())
        self.assertIsNone(boot.transnet_python())


if __name__ == '__main__':
    unittest.main()
