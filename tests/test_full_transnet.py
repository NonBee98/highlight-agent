"""Native CPU smart cut: locked artifacts, read-only reuse and worker isolation."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from highlight_agent import bootstrap as boot, native_bundle as native


class SmartLock(unittest.TestCase):
    @patch.object(platform, 'machine', return_value='x86_64')
    def test_x64_plans(self, _machine):
        for system, mode in [('win32', 'cpu'), ('win32', 'cuda'), ('darwin', 'cpu')]:
            with self.subTest(system=system, mode=mode):
                base, conda, pins = native._plan(system, mode)
                records = native._smart_plan(system)
                self.assertTrue(set(base).isdisjoint(records))
                self.assertIn('numpy==2.2.6', pins)
                self.assertIn('tqdm==4.70.2', pins)
                names = []
                for line in records:
                    self.assertRegex(line, r'^[0-9a-f]{64} [0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/[^/ ]+\.whl$')
                    names.append(line.rsplit('/', 1)[1].split('-', 2)[:2])
                self.assertCountEqual(['=='.join(pair) for pair in names], [
                    'transnetv2_pytorch==1.0.5', 'ffmpeg_python==0.2.0', 'future==1.0.0',
                    'pandas==3.1.2', 'python_dateutil==4.0.0', 'tzdata==2026.6'])
                if system == 'darwin':
                    self.assertIn('osx-64/python-3.12.', str(conda))
                    self.assertIn('numpy-2.2.6-py312', str(conda))
                    self.assertIn('cp312-cp312-macosx_10_13_x86_64.whl', str(records))
                else:
                    self.assertIn('cp312-cp312-win_amd64.whl', str(records))

    def test_no_extra_install_on_linux_or_arm(self):
        with patch.object(native, '_roots', side_effect=AssertionError('installer')):
            for system in ('linux', 'darwin'):
                with patch.object(sys, 'platform', system), patch.object(platform, 'machine', return_value='arm64'):
                    native.ensure_smart_cut(offline=False, bundle=None)
                    if system == 'darwin':
                        self.assertEqual(native._smart_plan(system), ())


class NativeExtension(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.home = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.bundle = self.home / '离线 包'
        self.root = self.home / '.venv-wemm'
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home), HIGHLIGHT_RUNTIME_ROOT=str(self.home),
                         HIGHLIGHT_OFFLINE='1', HIGHLIGHT_PORTABLE='0'))
        os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
        enter(patch.object(sys, 'version_info', (3, 12, 0)))
        if os.name != 'nt':
            enter(patch.object(sys, 'platform', 'darwin'))
            enter(patch.object(platform, 'machine', return_value='x86_64'))
            enter(patch.object(platform, 'mac_ver', return_value=('13.6.9', (), 'x86_64')))
        enter(patch.object(boot, '_download', side_effect=AssertionError('network')))
        self.run_probe = enter(patch.object(boot, '_run', side_effect=AssertionError('worker execution')))
        self.folder = native._bundle_dir(self.home, self.bundle)
        self.folder.mkdir(parents=True)

    def test_offline_preparation_includes_extension_without_publishing_it(self):
        with patch.object(boot, '_wheel', side_effect=lambda folder, r, offline: folder / r.rsplit('/', 1)[1]) as wheel:
            self.assertEqual(native.install('cpu', offline=True, bundle=self.bundle, prepare_only=True), 'cpu')
        records, conda, _ = native._plan(sys.platform, 'cpu')
        if conda:
            records.extend([native.lock.MICROMAMBA, *conda])
        records.extend(native._smart_plan(sys.platform))
        self.assertCountEqual([c.args for c in wheel.call_args_list], [(self.folder, r, True) for r in records])
        self.assertFalse(self.root.exists())
        self.assertFalse(native.smart_site(self.home).exists())

    def extension(self):
        # Stand-in for the base verification; never execute a fixture interpreter.
        self.enterContext(patch.object(native, '_check_smart_base'))
        filename = 'transnetv2_pytorch/__init__.py'
        content = b'raise AssertionError("executed in editor")'
        wheel = self.folder / 'transnetv2_pytorch-1.0.5-py3-none-any.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr(filename, content)
            archive.writestr('tests/test.mp4', b'excluded')
        record = hashlib.sha256(wheel.read_bytes()).hexdigest() + ' packages/' + wheel.name
        digest = hashlib.sha256(filename.encode() + b'\0' + hashlib.sha256(content).digest()).hexdigest()
        self.enterContext(patch.object(native, '_smart_plan', return_value=(record,)))
        self.enterContext(patch.dict(native.lock.SMART_TREE, {sys.platform: digest}))
        self.root.mkdir()
        return wheel, native.smart_site(self.home)

    def test_offline_reuse_never_writes_into_prefix_or_imports_in_editor(self):
        wheel, site = self.extension()
        self.assertIsNone(boot.transnet_python())
        self.run_probe.side_effect = None
        native.ensure_smart_cut(offline=True, bundle=self.bundle)
        python = boot._wemm_at(self.home)
        self.assertEqual(boot.transnet_python(), python)
        call = self.run_probe.call_args.args
        self.assertEqual(call[0], python)
        self.assertEqual(call[1]['CUDA_VISIBLE_DEVICES'], '')
        self.assertIn('from transnetv2_pytorch import TransNetV2', call[3])
        self.assertFalse((site / 'tests').exists())
        native.ensure_smart_cut(offline=True, bundle=self.home / 'not needed')
        self.run_probe.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertTrue(wheel.is_file())

    def test_missing_corrupt_or_failed_probe_never_publishes(self):
        wheel, site = self.extension()
        self.run_probe.side_effect = subprocess.CalledProcessError(1, ['worker'])
        with self.assertRaises(subprocess.CalledProcessError):
            native.ensure_smart_cut(offline=True, bundle=self.bundle)
        wheel.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            native.ensure_smart_cut(offline=False, bundle=self.bundle)
        self.assertEqual(wheel.read_bytes(), b'broken')
        wheel.unlink()
        with self.assertRaises(FileNotFoundError):
            native.ensure_smart_cut(offline=False, bundle=self.bundle)
        self.assertFalse(site.exists())
        self.assertEqual(list(self.root.iterdir()), [])
        self.run_probe.assert_called_once()

    def test_tampering_is_rejected_not_repaired_in_place(self):
        _, site = self.extension()
        self.run_probe.side_effect = None
        native.ensure_smart_cut(offline=True, bundle=self.bundle)
        added = site / 'torch.py'
        added.write_bytes(b'bad')
        self.assertIsNone(boot.transnet_python())
        with self.assertRaises(boot.InstallError):
            native.ensure_smart_cut(offline=True, bundle=self.bundle)
        self.assertEqual(added.read_bytes(), b'bad')
        added.unlink()
        (site / 'transnetv2_pytorch/__init__.py').write_bytes(b'changed')
        self.assertIsNone(boot.transnet_python())
        self.run_probe.assert_called_once()

    def test_missing_base_external_and_portable_never_launch(self):
        with patch.object(boot, '_wheel', side_effect=AssertionError('cache')):
            with self.assertRaises(boot.InstallError):
                native.ensure_smart_cut(offline=True, bundle=self.bundle)
            for key in ('HIGHLIGHT_PORTABLE', 'HIGHLIGHT_WEMM_PYTHON'):
                with patch.dict(os.environ, {key: '1'}):
                    self.assertIsNone(boot.transnet_python())
                    with self.assertRaises(RuntimeError):
                        native.ensure_smart_cut(offline=True, bundle=self.bundle)

    @unittest.skipUnless(os.name == 'nt', 'Windows native worker')
    def test_windows_cpu_launch(self):
        from highlight_agent import win_media
        from highlight_agent.preprocessing import preprocess as prep
        tools = self.home / 'media-tools' / f'windows-amd64-{win_media._CACHE_ID}'
        tools.mkdir(parents=True)
        for name in ('ffmpeg.exe', 'ffprobe.exe'):
            (tools / name).touch()
        python = boot._wemm_at(self.home / '.ai-cuda')
        with patch.object(prep, 'transnet_python', return_value=python), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_TOKEN='private'), \
                patch.object(subprocess, 'Popen') as launch:
            proc = launch.return_value.__enter__.return_value
            proc.communicate.return_value = ('[12]', '')
            proc.returncode = 0
            self.assertEqual(prep._transnet_attempt('输入.mp4', 0.5, '', None), [12])
        argv, opts = launch.call_args.args[0], launch.call_args.kwargs
        self.assertEqual(argv[:3], [str(python), '-I', '-B'])
        self.assertEqual(argv[-4:-2], ['-1', str(native.smart_site(self.home / '.ai-cuda'))])
        self.assertTrue(Path(argv[-2]).is_absolute())
        self.assertEqual(opts['cwd'], tools)
        self.assertEqual(opts['env']['USERNAME'], 'highlight')
        self.assertEqual(opts['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertNotIn('HF_TOKEN', opts['env'])
        self.assertNotIn('PYTHONPATH', opts['env'])


if __name__ == '__main__':
    unittest.main()
