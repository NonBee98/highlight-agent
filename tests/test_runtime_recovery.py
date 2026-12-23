"""Offline upgrade and repair contracts. Workers are inert; no driver or model calls."""
from contextlib import nullcontext, redirect_stderr
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap as boot, native_bundle as native, paths, runtime_setup as setup


class Recovery(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.home = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.runtime = self.home / 'model data'
        self.slot = self.home / '.ai-repair'
        self.receipt = self.home / '.ai-repair-ready'
        self.root = self.home / '.venv-wemm'
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home), HIGHLIGHT_RUNTIME_ROOT=str(self.runtime),
                         HIGHLIGHT_PORTABLE='0', HIGHLIGHT_OFFLINE='1', CUDA_VISIBLE_DEVICES='-1'))
        for key in ('HIGHLIGHT_AUTO_RUNTIME', 'HIGHLIGHT_WEMM_PYTHON'):
            os.environ.pop(key, None)
        enter(patch.object(setup, '_current', setup._Attempt('idle', '')))
        enter(patch.object(setup, '_console', None))
        enter(patch.object(boot, '_download', side_effect=AssertionError('network')))
        enter(patch.object(boot, '_run', side_effect=AssertionError('interpreter')))
        self.cuda = enter(patch.object(boot, '_cuda', return_value=False))
        self.install = enter(patch.object(boot, '_isolated', side_effect=self.child))

    def files(self, home, mode='cpu'):
        python = paths._wemm_at(home)
        python.parent.mkdir(parents=True)
        python.write_bytes(b'never execute')
        python.chmod(0o700)
        root = python.parents[1]
        if sys.platform == 'darwin':
            (root / 'conda-meta').mkdir()
            (root / 'conda-meta/history').touch()
            site = root / 'lib/python3.12/site-packages'
            suffix = ''
        else:
            (root / 'pyvenv.cfg').touch()
            site = root / 'Lib/site-packages'
            suffix = '+cpu' if mode == 'cpu' else '+cu128'
        for name in ('torch', 'torchvision', 'transformers', 'safetensors', 'av',
                     'scipy', 'psutil', 'accelerate', 'numpy', 'PIL', 'tokenizers'):
            (site / name).mkdir(parents=True)
            (site / name / '__init__.py').write_text('raise AssertionError("imported worker")')
        (site / 'soundfile.py').write_text('raise AssertionError("imported worker")')
        (site / f'torch-2.10.0{suffix}.dist-info').mkdir()
        vision = site / f'torchvision-0.25.0{suffix}.dist-info'
        vision.mkdir()
        if sys.platform == 'win32':
            (vision / 'direct_url.json').touch()
        return site

    def child(self, mode, offline, bundle, progress, *, target_home):
        self.assertTrue(offline)
        self.assertTrue(target_home.is_relative_to(self.slot))
        self.assertFalse((target_home / '.venv-wemm').exists())
        self.files(target_home, mode)
        (target_home / '.venv-wemm/.highlight-verified').touch()
        self.assertNotEqual(paths.wemm_python(), paths._wemm_at(target_home))
        if target_home == self.slot:
            self.assertFalse(paths.wemm_python().is_file())
        return mode

    def mac(self):
        enter = self.enterContext
        enter(patch.object(sys, 'platform', 'darwin'))
        enter(patch('platform.machine', return_value='x86_64'))
        enter(patch.object(native, 'media_platform'))
        if os.name == 'nt':
            enter(patch.object(boot, '_safe', lambda path: path))
            enter(patch.object(boot, '_ai_lock', side_effect=lambda *a, **kw: nullcontext()))
            enter(patch.object(native, 'private_dir'))

    def clients(self, expected):
        self.assertEqual(paths.wemm_python(), expected)
        for name in ('wemm_runtime', 'viclip_runtime'):
            client = runpy.run_module('highlight_agent.agent.' + name)
            self.assertEqual(client['_PYTHON'], expected)
            self.assertEqual(client['_ROOT'], str(self.runtime))

    def test_intel_legacy_source_and_installed_commands_share_one_repair(self):
        # Import dependencies on the host before simulating another platform.
        from highlight_agent.agent import acceleration
        import numpy
        self.mac()
        self.files(self.home)
        self.assertEqual(boot.ai_state(), 'legacy')
        self.assertFalse(paths.wemm_python().is_file())
        self.assertEqual(boot.main(['--cpu']), 1)
        self.assertEqual(boot.prepare_initial_ai(required=True), 'cpu')
        self.assertTrue(self.receipt.samefile(self.slot / '.venv-wemm/.highlight-verified'))
        self.assertEqual(boot.main(['--auto']), 0)
        self.assertEqual(boot.main(['--repair']), 0)
        self.assertEqual(boot.main(['--cpu']), 0)
        self.assertEqual(boot.ai_state(), 'ready')
        self.clients(paths._wemm_at(self.slot))
        self.install.assert_called_once()
        self.cuda.assert_not_called()
        self.assertFalse((self.root / '.highlight-verified').exists())
        self.assertEqual(paths._wemm_at(self.home).read_bytes(), b'never execute')

    def test_intel_ambiguous_metadata_requires_explicit_repair_and_can_retry(self):
        self.mac()
        site = self.files(self.home)
        (site / 'torchvision-0.25.0+cpu.dist-info').mkdir()
        with redirect_stderr(io.StringIO()) as error:
            self.assertEqual(boot.main(['--auto']), 1)
        self.assertIn('python -m highlight_agent.bootstrap --repair', error.getvalue())
        self.install.assert_not_called()
        self.install.side_effect = boot.InstallError('cache')
        self.assertEqual(boot.main(['--repair']), 1)
        self.assertFalse(self.slot.exists())
        self.assertFalse(self.receipt.exists())
        self.install.side_effect = self.child
        self.assertEqual(boot.main(['--repair']), 0)
        self.assertEqual(boot.ai_state(), 'ready')
        self.cuda.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows paths and locks')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_windows_recovered_cpu_can_upgrade_and_fall_back(self):
        self.files(self.home)
        self.assertEqual(boot.ai_state(), 'legacy')
        cache = self.home / 'my wheels'
        self.assertEqual(boot.main(['--auto', '--bundle', str(cache)]), 0)
        self.assertEqual(self.install.call_args.args[:3], ('cpu', True, cache))
        self.clients(paths._wemm_at(self.slot))
        self.assertEqual(boot.main(['--repair']), 0)
        self.install.assert_called_once()
        self.cuda.return_value = True
        self.assertEqual(boot.main(['--auto']), 0)
        self.assertEqual(boot.main(['--cuda']), 0)
        self.assertEqual(boot.main(['--auto']), 0)
        self.assertEqual(self.install.call_count, 2)
        gpu = self.slot / '.ai-cuda'
        self.clients(paths._wemm_at(gpu))
        (gpu / '.venv-wemm/.installing').touch()
        self.clients(paths._wemm_at(self.slot))
        self.receipt.unlink()
        self.receipt.touch()  # A copy is not the verified worker's hard link.
        self.assertFalse(paths.wemm_python().is_file())
        self.assertNotEqual(boot.main(['--repair']), 0)
        self.assertEqual(self.install.call_count, 2)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows paths and locks')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_interrupted_and_unmanaged_preserved_even_after_child_failure(self):
        self.root.mkdir()
        note = self.root / 'mine'
        note.write_bytes(b'original')
        for state in ('existing', 'incomplete'):
            if state == 'incomplete':
                (self.root / '.installing').touch()
            self.assertEqual(boot.ai_state(), state)
            self.assertEqual(boot.main(['--auto']), 1)
        self.install.assert_not_called()
        def interrupted(*args, **kwargs):
            self.child(*args, **kwargs)
            raise boot.InstallError('subprocess')
        self.install.side_effect = interrupted
        self.assertEqual(boot.main(['--repair']), 1)
        self.assertFalse(self.receipt.exists())
        self.assertEqual(boot.ai_state(), 'incomplete')
        self.assertTrue((self.root / '.installing').exists())
        self.assertEqual(note.read_bytes(), b'original')
        self.assertFalse((self.root / '.highlight-verified').exists())
        abandoned = self.slot / '.venv-wemm/.highlight-verified'
        self.assertTrue(abandoned.is_file())
        self.assertFalse(paths.wemm_python().is_file())
        self.slot = self.home / '.ai-repair-1'
        self.install.side_effect = self.child
        self.assertEqual(boot.main(['--repair']), 0)
        self.assertFalse(abandoned.samefile(self.receipt))
        self.assertTrue(self.receipt.samefile(self.slot / '.venv-wemm/.highlight-verified'))
        self.clients(paths._wemm_at(self.slot))
        self.assertEqual(boot.main(['--repair']), 0)
        self.assertEqual(self.install.call_count, 2)
        self.assertEqual(note.read_bytes(), b'original')

    def test_intel_unknown_slot_and_interrupted_publication_are_never_adopted(self):
        self.mac()
        self.files(self.home)
        self.slot.mkdir()
        note = self.slot / 'mine'
        note.write_bytes(b'keep')
        self.slot = self.home / '.ai-repair-1'
        with patch.object(os, 'link', side_effect=KeyboardInterrupt):
            self.assertEqual(boot.main(['--repair']), 130)
        self.assertFalse(self.receipt.exists())
        self.assertEqual(boot.ai_state(), 'legacy')
        self.assertFalse(paths.wemm_python().is_file())
        abandoned = self.slot
        self.slot = self.home / '.ai-repair-2'
        self.assertEqual(boot.main(['--auto']), 0)
        self.assertEqual(paths.wemm_python(), paths._wemm_at(self.slot))
        self.assertEqual(paths._wemm_at(abandoned).read_bytes(), b'never execute')
        self.assertEqual(note.read_bytes(), b'keep')
        self.assertEqual(list(self.home.glob('.ai-repair*-ready')), [self.receipt])
        self.receipt.unlink()
        os.link(note, self.receipt)  # Even a hard link must match the actual marker.
        self.assertFalse(paths.wemm_python().is_file())
        self.assertEqual(boot.main(['--repair']), 1)
        self.assertTrue(self.receipt.samefile(note))
        self.assertEqual(self.install.call_count, 2)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows paths and locks')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_repair_slots_are_bounded_and_exclude_runtime_and_cache(self):
        self.root.mkdir()
        for name in boot._REPAIR_SLOTS:
            (self.home / name).mkdir()
        self.assertEqual(boot.main(['--repair']), 1)
        self.assertTrue(all(not any((self.home / n).iterdir()) for n in boot._REPAIR_SLOTS))
        spare = self.home / '.ai-repair-1'
        spare.rmdir()
        with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(spare / 'data')):
            self.assertEqual(boot.main(['--repair']), 1)
        self.assertEqual(boot.main(['--repair', '--bundle', str(spare / 'cache')]), 1)
        self.assertFalse(spare.exists())
        self.install.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows paths and locks')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_incomplete_verified_worker_is_neither_ready_nor_reused(self):
        site = self.files(self.home)
        (self.root / '.highlight-verified').touch()
        self.assertEqual(boot.ai_state(), 'ready')
        for missing in (self.root / 'pyvenv.cfg', site / 'soundfile.py', site / 'accelerate/__init__.py',
                        site / 'psutil/__init__.py', site / 'scipy/__init__.py'):
            with self.subTest(missing=missing):
                data = missing.read_bytes()
                missing.unlink()
                self.assertEqual(boot.ai_state(), 'incomplete')
                self.assertFalse(paths.wemm_python().is_file())
                self.assertEqual(boot.main(['--auto']), 1)
                self.install.assert_not_called()
                if missing.parent.name != 'scipy':
                    missing.write_bytes(data)
        self.assertEqual(boot.main(['--repair']), 0)
        self.install.assert_called_once()
        self.assertFalse((site / 'scipy/__init__.py').exists())
        self.assertEqual(boot.ai_state(), 'ready')
        self.assertEqual(paths.wemm_python(), paths._wemm_at(self.slot))

    @unittest.skipUnless(sys.platform == 'win32', 'Windows paths and locks')
    def test_busy_overrides_and_unsafe_cache_rejected_without_install(self):
        self.files(self.home)
        with native._install_lock(self.home), redirect_stderr(io.StringIO()) as error:
            self.assertEqual(boot.main(['--repair']), 1)
            self.assertEqual(boot.ai_state(), 'busy')
        self.assertIn('正在安装', error.getvalue())
        self.assertNotIn('--repair', error.getvalue())
        for options in ({'HIGHLIGHT_PORTABLE': '1'}, {'HIGHLIGHT_WEMM_PYTHON': ''},
                        {'HIGHLIGHT_RUNTIME_ROOT': str(self.slot / 'models')}):
            with patch.dict(os.environ, options):
                self.assertEqual(boot.main(['--repair']), 1)
        for cache in (self.root, self.slot, self.receipt, self.slot / 'cache'):
            self.assertEqual(boot.main(['--repair', '--bundle', str(cache)]), 1)
        for args in (['--cpu'], ['--auto'], ['--prepare-only'], [str(self.root)]):
            with self.assertRaises(SystemExit) as error:
                boot.main(['--repair', *args])
            self.assertEqual(error.exception.code, 2)
        with self.assertRaises(SystemExit):
            boot.main(['--repair'], source=self.home)
        self.install.assert_not_called()
        self.cuda.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows isolated installer')
    def test_real_offline_child_rejects_corrupt_wheel_and_releases_slot(self):
        self.root.mkdir()
        (self.root / '.installing').touch()
        folder = self.home / 'offline/wemm-win-amd64'
        folder.mkdir(parents=True)
        record = native._plan('win32', 'cpu')[0][0]
        wheel = folder / record.rsplit('/', 1)[1]
        wheel.write_bytes(b'corrupt')
        self.install.side_effect = self.real_isolated
        with redirect_stderr(io.StringIO()) as error:
            self.assertEqual(boot.main(['--repair', '--offline']), 1)
        self.assertIn('CPython 3.12' if boot.needs_worker_python() else '校验', error.getvalue())
        self.assertNotIn(str(self.home), error.getvalue())
        self.assertEqual(wheel.read_bytes(), b'corrupt')
        self.assertFalse(boot.ai_busy())
        self.assertFalse(self.slot.exists())
        self.assertFalse(self.receipt.exists())
        self.install.side_effect = self.child
        with patch.object(sys, 'version_info', (3, 12, 0)):
            self.assertEqual(boot.main(['--repair']), 0)
        self.assertEqual(boot.ai_state(), 'ready')
        self.assertTrue((self.root / '.installing').is_file())

    real_isolated = staticmethod(boot._isolated)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows native UI')
    def test_local_panel_explains_recovery_without_starting_installer(self):
        import gradio as gr
        from highlight_agent.frontend import weight_ui
        self.files(self.home)
        for state, word in [('legacy', '旧版'), ('existing', '校验标记'), ('incomplete', '未完成')]:
            if state == 'existing':
                next(self.root.rglob('direct_url.json')).unlink()
            if state == 'incomplete':
                (self.root / '.installing').touch()
            with patch.object(setup, '_current', setup._Attempt('idle', '')):
                setup.start()
                self.assertEqual(boot.ai_state(), state)
                self.assertIn('--repair', setup.wait(None, None))
                with gr.Blocks(analytics_enabled=False) as panel:
                    weight_ui.panel(lambda req: req.local)
                callbacks = {f.name: f.fn for f in panel.fns.values()}
                for name in ('refresh_runtime', 'install_runtime'):
                    button, note, _ = callbacks[name](gr.Request(session_hash='test', local=True))
                    self.assertFalse(button['visible'])
                    self.assertIn(word, note)
                    self.assertIn('python -m highlight_agent.bootstrap --repair', note)
                    self.assertNotIn(str(self.home), note)
        self.install.assert_not_called()
        self.cuda.assert_not_called()