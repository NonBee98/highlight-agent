"""Device install policy with inert workers. No model, driver or package execution."""
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from highlight_agent import bootstrap as boot, installer_cli, media_tools, native_bundle as native, paths, runtime_setup as setup

if __package__:
    from .test_bootstrap import publish_inert_worker
else:
    from test_bootstrap import publish_inert_worker


class DeviceInstall(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.home = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.slot = self.home / '.ai-cuda'
        self.runtime = self.home / 'models-root'
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home), HIGHLIGHT_RUNTIME_ROOT=str(self.runtime),
                         HIGHLIGHT_PORTABLE='0', HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0',
                         CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID'))
        for key in ('HIGHLIGHT_AUTO_RUNTIME', 'HIGHLIGHT_WEMM_PYTHON'):
            os.environ.pop(key, None)
        enter(patch.object(setup, '_current', setup._Attempt('idle', '')))
        enter(patch.object(setup, '_console', None))
        for name in ('_download', '_run', '_wheel', '_isolated'):
            enter(patch.object(boot, name, side_effect=AssertionError(name)))
        self.cuda = enter(patch.object(boot, '_cuda', side_effect=AssertionError('driver')))
        self.original_torch = sys.modules.get('torch')

    def tearDown(self):
        self.assertIs(sys.modules.get('torch'), self.original_torch)
        boot._download.assert_not_called()

    def worker(self, home, tag='cpu'):
        windows = sys.platform == 'win32'
        groups = {'.venv-wemm': ('torch', 'torchvision', 'transformers', 'safetensors', 'av',
                                 'scipy', 'psutil', 'accelerate', 'numpy', 'PIL', 'tokenizers')}
        if sys.platform == 'linux':
            groups['.venv-transnet'] = ('torch', 'transnetv2_pytorch', 'ffmpeg', 'numpy', 'tqdm')
        for folder, names in groups.items():
            root = home / folder
            python = root / ('Scripts/python.exe' if windows else 'bin/python')
            python.parent.mkdir(parents=True)
            python.write_bytes(b'inert')
            python.chmod(0o700)
            if sys.platform != 'darwin':
                (root / 'pyvenv.cfg').touch()
            site = root / ('Lib/site-packages' if windows else 'lib/python3.12/site-packages')
            for pkg in names:
                (site / pkg).mkdir(parents=True)
                (site / pkg / '__init__.py').write_text('raise AssertionError("imported worker")')
            if folder == '.venv-wemm':
                (site / 'soundfile.py').write_text('raise AssertionError("imported worker")')
            if sys.platform == 'darwin':
                (site / 'torch-2.10.0.dist-info').mkdir()
                (site / 'torchvision-0.25.0.dist-info').mkdir()
            else:
                (site / f'torch-2.10.0+{tag}.dist-info').mkdir()
        publish_inert_worker(home / '.venv-wemm')
        return paths._wemm_at(home)

    def test_default_local_check_and_settings_button(self):
        from highlight_agent.frontend import weight_ui
        import gradio as gr
        with patch.object(boot, 'needs_worker_python', lambda: False), patch.object(boot, 'install_ai') as install:
            setup.start()
            phase, text = setup.snapshot()
            self.assertEqual(phase, 'skipped')
            self.assertNotIn('外置', text)
            self.assertTrue(boot.can_install_ai())
            self.assertIsNone(setup.wait(None, None))
            self.assertFalse(list(self.home.iterdir()))
            with gr.Blocks(analytics_enabled=False) as panel:
                weight_ui.panel(lambda _: True)
            button, = [b for b in panel.blocks.values() if getattr(b, 'elem_id', '') == 'ai_runtime_install']
            self.assertTrue(button.visible)
            install.assert_not_called()
            install.side_effect = lambda **kw: self.worker(self.home) and 'cpu'
            setup.start(retry=True)
            self.assertIsNone(setup.wait(None, None))
            self.assertEqual(setup.snapshot()[0], 'ready')
            install.assert_called_once()

    def test_ready_even_offline_or_auto_disabled(self):
        self.worker(self.home)
        for options in ({}, {'HF_HUB_OFFLINE': '1'}, {'HIGHLIGHT_AUTO_RUNTIME': '0'}):
            with patch.dict(os.environ, options), patch.object(setup, '_current', setup._Attempt('idle', '')):
                setup.start()
                self.assertEqual(setup.snapshot()[0], 'ready')
                self.assertFalse(boot.can_install_ai())
        self.cuda.assert_not_called()
        boot._isolated.assert_not_called()

    def test_external_and_portable_are_not_managed(self):
        for options in ({'HIGHLIGHT_PORTABLE': '1'}, {'HIGHLIGHT_WEMM_PYTHON': ''},
                        {'HIGHLIGHT_WEMM_PYTHON': str(self.home / 'custom')}):
            with patch.dict(os.environ, options), patch.object(setup, '_current', setup._Attempt('idle', '')):
                setup.start()
                self.assertEqual(setup.snapshot()[0], 'skipped')
                self.assertEqual(boot.ai_state(), 'external')
                self.assertFalse(boot.can_install_ai())
                self.assertNotEqual(boot.main(['--auto']), 0)
        self.assertFalse(list(self.home.iterdir()))
        self.cuda.assert_not_called()

    def test_auto_rejects_unmanaged_broken_or_ambiguous_worker(self):
        exe = self.worker(self.home)
        marker = exe.parents[1] / '.highlight-verified'
        receipt = marker.read_bytes()
        marker.unlink()
        self.assertNotEqual(boot.main(['--auto']), 0)
        marker.write_bytes(receipt)
        self.assertEqual(boot.ai_state(), 'ready')
        flag = marker.with_name('.installing')
        flag.touch()
        self.assertNotEqual(boot.main(['--auto']), 0)
        flag.unlink()
        info = next(self.home.rglob('torch-*.dist-info'))
        info.with_name('torch-2.10.0+other.dist-info').mkdir()
        self.assertNotEqual(boot.main(['--auto']), 0)
        (info.parent / 'torch/__init__.py').unlink()
        self.assertNotEqual(boot.main(['--auto']), 0)
        self.assertEqual(exe.read_bytes(), b'inert')
        self.cuda.assert_not_called()
        boot._isolated.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'native Windows lock and paths')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_second_editor_explicit_mode_reuses_only_matching_verified_worker(self):
        for mode, tag, other in (('cpu', 'cpu', 'cuda'), ('cuda', 'cu128', 'cpu')):
            home = self.home / tag
            exe = self.worker(home, tag)
            args = ['--' + mode, '--bundle', str(home / 'offline'), '--offline']
            with self.subTest(mode=mode), patch.dict(os.environ, HIGHLIGHT_HOME=str(home)):
                self.assertEqual(boot.main(args), 0)
                self.assertEqual(boot.main(['--' + other]), 1)
                with self.assertRaises(FileExistsError):
                    boot.install_ai(mode)
                with native._install_lock(home):
                    self.assertEqual(boot.main(args), 1)
                for env in ({'HIGHLIGHT_PORTABLE': '1'}, {'HIGHLIGHT_WEMM_PYTHON': str(exe)}):
                    with patch.dict(os.environ, env):
                        self.assertEqual(boot.main(args), 1)
                with patch.object(native, 'install', return_value=mode) as prepare:
                    self.assertEqual(boot.main([*args, '--prepare-only']), 0)
                    prepare.assert_called_once_with(mode, offline=True, bundle=home / 'offline', prepare_only=True)
                (exe.parents[1] / '.highlight-verified').unlink()
                self.assertEqual(boot.main(args), 1)
                self.assertEqual(exe.read_bytes(), b'inert')
        self.cuda.assert_not_called()
        boot._wheel.assert_not_called()
        boot._isolated.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'native Windows lock and paths')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_clean_auto_picks_locked_wheels_and_repeat_does_not_reinstall(self):
        for gpu, tag in ((True, 'cu128'), (False, 'cpu')):
            home = self.home / tag
            home.mkdir()
            cache = home / 'cache'
            (cache / 'wemm-win-amd64').mkdir(parents=True)
            with self.subTest(gpu=gpu), patch.dict(os.environ, HIGHLIGHT_HOME=str(home)), \
                    patch.object(boot, '_cuda', return_value=gpu) as probe, \
                    patch.object(boot, '_wheel', side_effect=lambda d, r, off: d / r.split('/')[-1]) as get, \
                    patch.object(native, '_worker', return_value=nullcontext(paths._wemm_at(home))), \
                    patch.object(native, '_install_smart') as smart, \
                    patch.object(native, '_install_wheels', side_effect=lambda *args: self.worker(home, tag)) as install:
                self.assertEqual(boot.main(['--auto', '--offline', '--bundle', str(cache)]), 0)
                self.assertEqual(probe.call_args.args[0]['CUDA_VISIBLE_DEVICES'], '1')
                self.assertTrue(all(c.args[2] for c in get.call_args_list))
                self.assertIn('torch==2.10.0+' + tag, install.call_args.args[-1])
                get.reset_mock()
                self.assertEqual(boot.main(['--auto']), 0)
                install.assert_called_once()
                smart.assert_called_once()
                get.assert_not_called()
                with self.assertRaises(FileExistsError):
                    boot.install_ai('auto')

    @unittest.skipUnless(sys.platform == 'win32', 'Windows isolated child launch contract')
    @patch.object(boot, 'needs_worker_python', lambda: False)
    def test_cpu_upgrade_commits_after_child_and_both_clients_use_it(self):
        old = self.worker(self.home)
        cache = self.home / 'local wheels'
        cache.mkdir()
        self.cuda.side_effect = None
        self.cuda.return_value = True
        def launch(args, **kw):
            self.assertTrue(boot.ai_busy())
            self.assertEqual(args[0], sys.executable)
            self.assertEqual(args[-3:], ['cuda', '1', str(cache)])
            env = kw['env']
            self.assertEqual(env['HIGHLIGHT_HOME'], str(self.slot))
            self.assertEqual(env['HIGHLIGHT_RUNTIME_ROOT'], str(self.runtime))
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
            self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
            self.worker(self.slot, 'cu128')
            self.assertEqual(paths.wemm_python(), old)
            return child
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout = [b'verify\n', b'done:cuda\n']
        child.wait.return_value = 0
        with patch.object(boot, '_isolated', self.real_isolated), patch.object(subprocess, 'Popen', launch):
            self.assertEqual(boot.main(['--auto', '--bundle', str(cache), '--offline']), 0)
        new = paths._wemm_at(self.slot)
        self.assertEqual(paths.wemm_python(), new)
        self.assertEqual(boot.main(['--cuda']), 0)
        self.assertEqual(boot.main(['--cpu']), 1)
        self.assertEqual(boot.ai_state(), 'ready')
        self.assertEqual(old.read_bytes(), b'inert')
        self.assertEqual(paths.data_root(), self.home)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='-1'):
            self.assertEqual(boot.main(['--auto']), 0)
            for name in ('wemm_runtime', 'viclip_runtime'):
                client = runpy.run_module('highlight_agent.agent.' + name)
                self.assertEqual(client['_PYTHON'], new)
                self.assertEqual(client['_ROOT'], str(self.runtime))
        self.cuda.assert_called_once()
        with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON=str(old)):
            self.assertEqual(paths.wemm_python(), old)
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1'):
            self.assertEqual(paths.wemm_python(), old)
        (new.parents[1] / '.installing').touch()
        self.assertEqual(paths.wemm_python(), old)
        self.assertEqual(boot.ai_state(), 'ready')

    real_isolated = staticmethod(boot._isolated)

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_upgrade_failure_or_wrong_build_cannot_publish(self):
        if sys.platform == 'darwin':
            self.skipTest('no CUDA on macOS')
        self.cuda.side_effect = None
        self.cuda.return_value = True
        for failure in ('after-verify', 'wrong-build', 'missing-package', 'foreign-marker'):
            home = self.home / failure
            home.mkdir(mode=0o700)
            old = self.worker(home)
            def failed(mode, offline, bundle, progress, *, target_home):
                self.assertEqual(bundle, home / 'offline')
                tag = 'cu128' if sys.platform == 'win32' else 'cu129'
                self.worker(target_home, 'cpu' if failure == 'wrong-build' else tag)
                if failure == 'after-verify':
                    raise boot.InstallError('subprocess')
                if failure == 'missing-package':
                    next(target_home.rglob('av/__init__.py')).unlink()
                if failure == 'foreign-marker':
                    (home / '.ai-cuda-ready').write_bytes(b'foreign')
                return 'cuda'
            with self.subTest(failure=failure), patch.dict(os.environ, HIGHLIGHT_HOME=str(home)), \
                    patch.object(boot, '_isolated', side_effect=failed) as install:
                self.assertNotEqual(boot.main(['--auto']), 0)
                self.assertNotEqual(boot.main(['--auto']), 0)
                install.assert_called_once()
                self.assertEqual(paths.wemm_python(), old)
                self.assertEqual(boot.ai_state(), 'ready')
                if failure == 'foreign-marker':
                    self.assertEqual((home / '.ai-cuda-ready').read_bytes(), b'foreign')

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_install_lock_unsafe_cache_and_preexisting_slot(self):
        old = self.worker(self.home)
        with native._install_lock(self.home):
            self.assertNotEqual(boot.main(['--auto']), 0)
        self.assertNotEqual(boot.main(['--auto', '--bundle', str(old.parent)]), 0)
        self.cuda.side_effect = None
        self.cuda.return_value = True
        self.slot.mkdir()
        if sys.platform != 'darwin':
            self.assertNotEqual(boot.main(['--auto']), 0)
        self.assertFalse(list(self.slot.iterdir()))
        self.assertEqual(paths.wemm_python(), old)
        boot._isolated.assert_not_called()

    def test_prepare_only_stays_separate_from_auto_and_offline(self):
        self.worker(self.home)
        with patch.dict(os.environ, HF_HUB_OFFLINE='1'), patch.object(boot, '_install', return_value='cpu') as install:
            self.assertEqual(boot.main(['--auto', '--prepare-only', '--bundle', str(self.home)]), 0)
            install.assert_called_once_with('auto', offline=True, bundle=self.home, source=None, prepare_only=True)
        boot._isolated.assert_not_called()

    @contextmanager
    def source(self, system):
        # Exercise source CLI dispatch, but no venv, pip or driver.
        home = self.home / system
        (home / 'offline').mkdir(parents=True)
        source = home / 'source'
        with patch.dict(os.environ, HIGHLIGHT_HOME=str(home)), patch.object(sys, 'platform', system), \
                patch.object(boot, '_platform', return_value=system), patch.object(boot, '_safe', lambda p: p), \
                patch.object(boot, '_ai_lock', side_effect=lambda *a, **kw: nullcontext()), \
                patch.object(media_tools, 'private_dir'), patch.object(native, 'private_dir'), \
                patch.object(native, 'media_platform'), patch.object(boot, '_wheels', return_value=(None, [])), \
                patch.object(boot, '_venv', return_value=nullcontext(source / '.venv/bin/python')), \
                patch.object(boot, '_install_editor'), patch.object(boot, '_defaults'):
            os.environ.pop('HIGHLIGHT_RUNTIME_ROOT')
            if system == 'darwin' and not boot._apple_silicon():
                with patch.object(boot, 'transnet_python', return_value=paths._wemm_at(home)):
                    yield home, source
            else:
                yield home, source

    @contextmanager
    def full(self):
        # Installed identity is checked before running even the editor probe.
        site = Path(installer_cli.__file__).resolve().parents[1]
        with patch.object(sysconfig, 'get_path', return_value=str(site)), \
                patch.object(installer_cli, 'check_editor') as check:
            yield check

    def test_editor_check_is_isolated_and_requires_a_receipt(self):
        with patch.dict(os.environ, PYTHONPATH='private', OPENAI_API_KEY='private'), \
                patch.object(subprocess, 'run') as run:
            proc = run.return_value
            proc.stdout = b'editor-ok\r\n'
            proc.returncode = 0
            installer_cli.check_editor(sys.executable)
            pip, probe = run.call_args_list
            self.assertEqual(pip.args[0], [sys.executable, '-IB', '-m', 'pip', '--isolated', 'check'])
            self.assertTrue(pip.kwargs['check'])
            self.assertEqual(probe.args[0][:2], [sys.executable, '-IB'])
            self.assertIn('_probe_editor()', probe.args[0][-1])
            env = probe.kwargs['env']
            self.assertNotIn('private', env.values())
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')
            self.assertEqual(env['HIGHLIGHT_HOME'], str(self.home))
            self.assertFalse(Path(probe.kwargs['cwd']).exists())
            for code, output, reason in ((0, b'', 'editor'), (2, b'editor-ok', 'media')):
                proc.returncode, proc.stdout = code, output
                with self.assertRaises(boot.InstallError) as ctx:
                    installer_cli.check_editor(sys.executable)
                self.assertEqual(ctx.exception.reason, reason)

    def test_editor_checks_bundled_tools_not_path_fallback(self):
        from highlight_agent import entrypoints
        folder = self.home / 'media-tools' / 'verified'
        with patch.object(entrypoints, '_prepare_data', return_value=self.home), \
                patch.object(media_tools, 'media_path', return_value=nullcontext()), \
                patch.object(media_tools, 'editor_payload', return_value='bundled'), \
                patch.object(os, 'get_exec_path', return_value=[str(folder), 'untrusted']), \
                patch.object(media_tools, '_probe_tools', side_effect=media_tools.StartupError('bad')) as probe:
            with self.assertRaises(SystemExit) as stopped:
                installer_cli._exercise_editor()
            self.assertEqual(stopped.exception.code, 2)
            tools = probe.call_args.args[0]
            for name in ('ffmpeg', 'ffprobe'):
                self.assertEqual(tools[name][0], folder / (name + ('.exe' if os.name == 'nt' else '')))

    def test_full_rejects_source_shadowing_and_conflicting_modes(self):
        with patch.object(sysconfig, 'get_path', return_value=str(self.home)), \
                patch.object(installer_cli, 'check_editor') as check, patch.object(boot, '_ensure_ai') as ai, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(boot.main(['--full']), 1)
            for flag in ('--prepare-only', '--auto', '--cpu', '--cuda', '--repair', '--editor-only'):
                with self.subTest(flag=flag), self.assertRaises(SystemExit) as stopped:
                    boot.main(['--full', flag])
                self.assertEqual(stopped.exception.code, 2)
            check.assert_not_called()
            ai.assert_not_called()

    def test_full_preflight_blocks_install_on_editor_or_media_failure(self):
        with self.full() as check, patch.object(boot, '_ensure_ai') as ai, redirect_stderr(io.StringIO()) as err:
            for name in ('editor', 'media'):
                check.side_effect = boot.InstallError(name)
                self.assertEqual(boot.main(['--full']), 1)
                self.assertIn(boot.error_message(name), err.getvalue())
                self.assertIn('python -I -m highlight_agent.bootstrap --full', err.getvalue())
            check.reset_mock()
            for opts in ({'HIGHLIGHT_PORTABLE': '1'}, {'HIGHLIGHT_WEMM_PYTHON': ''}, {'HIGHLIGHT_AUTO_RUNTIME': '0'}):
                with patch.dict(os.environ, opts):
                    self.assertEqual(boot.main(['--full']), 1)
            check.assert_not_called()
            ai.assert_not_called()

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_full_checks_new_and_reused_linux_pair_and_keeps_offline_options(self):
        with self.source('linux') as (home, source), self.full() as check, \
                patch.object(boot, '_isolated', return_value='cpu') as child, \
                patch.object(native, 'ensure_smart_cut') as supplement:
            args = ['--full', '--offline', '--bundle', str(home / 'offline')]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(boot.main(args), 1)  # child said done, no worker on disk
                self.assertNotIn('已就绪', out.getvalue())
                self.assertEqual(boot.main([], source=source), 1)
            check.assert_called_once_with(sys.executable)
            self.assertEqual(child.call_args_list[0].args[:3], ('auto', True, home / 'offline'))
            child.reset_mock()
            child.side_effect = lambda *a: self.worker(home) and 'cpu'
            self.assertEqual(boot.main(args), 0)
            self.cuda.side_effect = None
            self.cuda.return_value = False
            self.assertEqual(boot.main(args), 0)
            child.assert_called_once()
            with patch.object(boot, 'transnet_python', return_value=None):
                self.assertEqual(boot.main(args), 1)
            with patch.object(boot, '_ensure_ai', return_value='cuda'):
                self.assertEqual(boot.main(args), 1)
            supplement.assert_not_called()

    def test_full_supplements_only_verified_native_workers_and_rechecks(self):
        bundle = self.home / 'offline'
        args = ['--full', '--bundle', str(bundle), '--offline']
        for system, apple in (('win32', False), ('darwin', False), ('darwin', True)):
            with self.subTest(system=system, apple=apple), self.full(), patch.object(sys, 'platform', system), \
                    patch.object(boot, '_apple_silicon', return_value=apple), \
                    patch.object(boot, '_ensure_ai', return_value='cpu'), \
                    patch.object(boot, 'ai_state', return_value='incomplete') as state, \
                    patch.object(boot, '_active_home', return_value=self.home), \
                    patch.object(boot, '_verified_mode', return_value='cpu'), \
                    patch.object(boot, 'transnet_python', return_value=None) as transnet, \
                    patch.object(native, 'ensure_smart_cut') as supplement:
                self.assertEqual(boot.main(args), 1)
                supplement.assert_not_called()
                state.return_value = 'ready'
                self.assertEqual(boot.main(args), 1)
                if apple:
                    supplement.assert_not_called()
                else:
                    supplement.assert_called_once_with(offline=True, bundle=bundle)
                    supplement.reset_mock()
                    transnet.side_effect = [None, self.home / 'python']
                    self.assertEqual(boot.main(args), 0)
                    supplement.assert_called_once_with(offline=True, bundle=bundle)
                supplement.reset_mock()
                transnet.side_effect = None
                transnet.return_value = self.home / 'python'
                self.assertEqual(boot.main(args), 0)
                supplement.assert_not_called()

    def test_intel_conda_requires_unique_locked_torch_and_vision_metadata(self):
        with patch.object(platform, 'machine', return_value='x86_64'), self.source('darwin') as (home, source):
            exe = self.worker(home)
            site = exe.parents[1] / 'lib/python3.12/site-packages'
            self.assertEqual(boot.main(['--cpu']), 0)
            self.assertEqual(boot.main(['--auto']), 0)
            self.assertEqual(boot.main(['--cuda']), 1)
            for name, version in (('torch', '2.10.0'), ('torchvision', '0.25.0')):
                with self.subTest(name=name):
                    valid = site / f'{name}-{version}.dist-info'
                    other = site / f'{name}-{version}+cpu.dist-info'
                    other.mkdir()
                    self.assertEqual(boot.main(['--auto']), 1)  # conflicting
                    valid.rmdir()
                    self.assertEqual(boot.main(['--cpu']), 1)  # wrong build
                    other.rmdir()
                    self.assertEqual(boot.main([], source=source), 1)  # missing
                    valid.touch()
                    self.assertEqual(boot.main(['--auto']), 1)  # not a directory
                    valid.unlink()
                    valid.mkdir()
                    self.assertEqual(boot.main(['--cpu'], source=source), 0)
            self.assertEqual(exe.read_bytes(), b'inert')
        self.cuda.assert_not_called()
        boot._isolated.assert_not_called()

    @patch.object(sys, 'version_info', (3, 14, 0))
    def test_new_editor_reuses_verified_windows_or_linux_worker_only(self):
        for system in (['linux', 'win32'] if os.name == 'nt' else ['linux']):
            with self.subTest(system=system), self.source(system) as (home, source):
                for flag in ('--cpu', '--cuda', '--auto', '--repair'):
                    with redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(boot.main([flag]), 1)
                    self.assertIn('CPython 3.12', err.getvalue())
                exe = self.worker(home)
                self.assertEqual(boot.ai_state(), 'ready')
                self.assertEqual(boot.main(['--cpu']), 0)
                self.assertEqual(boot.main(['--repair']), 0)
                self.assertEqual(boot.main(['--auto']), 0)
                self.assertEqual(boot.main(['--cuda']), 1)
                if system == 'linux':
                    self.assertEqual(boot.main([], source=source), 0)
                    self.assertEqual(boot.transnet_python(), home / '.venv-transnet/bin/python')
                (exe.parents[1] / '.highlight-verified').unlink()
                self.assertEqual(boot.main(['--repair']), 1)
                self.assertEqual(boot.main(['--auto']), 1)
                self.assertEqual(exe.read_bytes(), b'inert')
                self.assertFalse((home / '.ai-repair').exists())
        self.cuda.assert_not_called()
        boot._isolated.assert_not_called()

    @patch.object(sys, 'version_info', (3, 13, 0))
    def test_new_source_linux_requires_worker_but_intel_conda_still_installs(self):
        with self.source('linux') as (home, source), redirect_stderr(io.StringIO()) as err, \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(boot.main([], source=source), 1)
            self.assertIn('已保留编辑器', err.getvalue())
            self.assertIn('3.12', err.getvalue())
            self.assertNotIn('已就绪', out.getvalue())
            self.assertEqual(boot.main(['--editor-only'], source=source), 0)
            self.assertIn('highlight-agent', out.getvalue())
            for flag in ('--cpu', '--cuda'):
                self.assertEqual(boot.main([flag], source=source), 1)
            self.assertFalse((home / '.venv-wemm').exists())
            boot._isolated.assert_not_called()
        with patch.object(platform, 'machine', return_value='x86_64'), self.source('darwin') as (home, source), \
                patch.object(boot, '_isolated', side_effect=lambda *a: self.worker(home) and 'cpu') as child:
            self.assertEqual(boot.main([], source=source), 0)
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0], 'auto')
        self.cuda.assert_not_called()

    def test_cross_abi_linux_links_must_match_each_other_and_both_creator_records(self):
        with self.source('linux') as (home, source), patch.object(sys, 'version_info', (3, 15, 0)):
            self.worker(home)
            creator = home / 'python3.12'
            creator.write_bytes(b'inert')
            creator.chmod(0o700)
            cfg = f'home = {home}\nversion = 3.12.10\nexecutable = {creator}\n'
            for root in (home / '.venv-wemm', home / '.venv-transnet'):
                python = root / 'bin/python'
                python.unlink()
                if os.name == 'nt':  # No symlink privilege needed in the Windows harness.
                    os.link(creator, python)
                else:
                    python.symlink_to(creator)
                (root / 'pyvenv.cfg').write_text(cfg, encoding='utf-8')
            if os.name == 'nt':
                self.enterContext(patch.object(Path, 'is_symlink', lambda p: p.name == 'python'))
            os.environ['HIGHLIGHT_RUNTIME_ROOT'] = str(home)
            self.assertEqual(boot.ai_state(), 'ready')
            self.assertEqual(boot.transnet_python(), python)
            (root / 'pyvenv.cfg').write_text(cfg.replace('3.12.10', '3.13.1'), encoding='utf-8')
            self.assertEqual(boot.ai_state(), 'incomplete')
            self.assertIsNone(boot.transnet_python())
            (root / 'pyvenv.cfg').write_text(cfg, encoding='utf-8')
            python.unlink()
            python.write_bytes(b'changed')
            python.chmod(0o700)
            self.assertEqual(boot.ai_state(), 'incomplete')
            self.assertIsNone(boot.transnet_python())
            boot._isolated.assert_not_called()

    def test_source_full_install_cannot_report_success_for_blocked_workers(self):
        for system in ('linux', 'darwin'):
            with self.subTest(system=system), self.source(system) as (home, source):
                exe = self.worker(home)
                marker = exe.parents[1] / '.highlight-verified'
                receipt = marker.read_bytes()
                marker.unlink()
                self.assertEqual(boot.prepare_initial_ai(), 'editor-only')  # optional API
                for args in ([], ['--auto'], ['--cpu'], ['--offline']):
                    with redirect_stderr(io.StringIO()) as error:
                        self.assertEqual(boot.main(args, source=source), 1)
                    self.assertIn('安装停止', error.getvalue())
                if boot._apple_silicon():
                    self.assertTrue(receipt.startswith(b'osx-arm64-cp312:'))
                    marker.touch()  # An empty Intel marker must not validate an Apple venv.
                    self.assertEqual(boot.main(['--cpu', '--offline'], source=source), 1)
                    self.assertIsNone(boot.transnet_python())
                marker.write_bytes(receipt)
                self.assertEqual(boot.main(['--cpu', '--offline'], source=source), 0)
                if boot._apple_silicon():
                    self.assertEqual(boot.transnet_python(), exe)
                with patch.object(boot, 'ai_busy', return_value=True):
                    self.assertEqual(boot.main([], source=source), 1)
                if system == 'linux':
                    with patch.object(boot, '_transnet_at', return_value=None):
                        self.assertEqual(boot.main([], source=source), 1)
                (exe.parents[1] / '.installing').touch()
                self.assertEqual(boot.main([], source=source), 1)
                self.assertEqual(exe.read_bytes(), b'inert')
                self.assertEqual(boot.main(['--editor-only'], source=source), 0)
                for key, value in (('HIGHLIGHT_WEMM_PYTHON', str(exe)), ('HIGHLIGHT_PORTABLE', '1'),
                                   ('HIGHLIGHT_AUTO_RUNTIME', '0')):
                    with patch.dict(os.environ, {key: value}):
                        self.assertEqual(boot.main([], source=source), 1)
                        self.assertEqual(boot.main(['--editor-only'], source=source), 0)
        boot._isolated.assert_not_called()
        self.cuda.assert_not_called()

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_source_offline_needs_ai_except_mac_editor_bundle_preparation(self):
        for system in ('linux', 'darwin'):
            with self.subTest(system=system), self.source(system) as (home, source), \
                    patch.object(boot, '_isolated', side_effect=boot.InstallError('cache')) as child:
                self.assertEqual(boot.main(['--offline'], source=source), 1)
                child.assert_called_once()
                self.assertEqual(child.call_args.args[:3], ('auto', True, home / 'offline'))
                if system == 'darwin':
                    self.assertEqual(boot.main(['--offline', '--prepare-only'], source=source), 0)
                    child.assert_called_once()
                child.reset_mock()
                with patch.dict(os.environ, HIGHLIGHT_OFFLINE='1'):
                    self.assertEqual(boot.main([], source=source), 1)
                child.assert_called_once()
                self.assertEqual(child.call_args.args[:3], ('auto', True, home / 'offline'))
                self.assertFalse((home / '.venv-wemm').exists())

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_linux_auto_without_explicit_runtime_root(self):
        with self.source('linux') as (home, source):
            original = self.worker(home)
            self.cuda.side_effect = [False, True]
            self.assertEqual(boot.main(['--auto']), 0)
            self.assertEqual(paths.wemm_python(), original)
            self.assertEqual(boot.main(['--cpu']), 0)
            self.assertEqual(boot.main(['--cuda']), 1)
            self.assertEqual(boot.ai_state(), 'ready')
            self.assertNotIn('HIGHLIGHT_RUNTIME_ROOT', os.environ)
            slot = home / '.ai-cuda'

            def launch(args, **kw):
                self.assertEqual(args[-3:], ['cuda', '1', str(home / 'offline')])
                self.assertEqual(kw['env']['HIGHLIGHT_HOME'], str(slot))
                self.assertEqual(kw['env']['HIGHLIGHT_RUNTIME_ROOT'], str(home))
                self.worker(slot, 'cu129')
                child = MagicMock()
                child.__enter__.return_value = child
                child.stdout = [b'done:cuda\n']
                child.wait.return_value = 0
                return child

            with patch.object(boot, '_isolated', self.real_isolated), patch.object(subprocess, 'Popen', launch):
                self.assertEqual(boot.main(['--auto', '--offline']), 0)
            self.assertEqual(boot.main(['--auto']), 0)
            self.assertEqual(paths.data_root(), home)
            self.assertNotIn('HIGHLIGHT_RUNTIME_ROOT', os.environ)
            self.assertEqual(paths.wemm_python(), slot / '.venv-wemm/bin/python')
            self.assertEqual(boot.transnet_python(), slot / '.venv-transnet/bin/python')
            self.assertEqual(boot.ai_state(), 'ready')
            self.assertEqual(original.read_bytes(), b'inert')
            self.assertEqual(boot.main([], source=source), 0)
            self.assertEqual(os.environ['HIGHLIGHT_RUNTIME_ROOT'], str(home))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_linux_pair_selected_together_and_incomplete_pair_falls_back(self):
        with patch.object(sys, 'platform', 'linux'), patch.object(boot, '_platform', return_value='linux'), \
                patch.object(boot, '_safe', lambda p: p), patch.object(native, 'private_dir'), \
                patch.object(boot, '_ai_lock', side_effect=lambda *a, **k: nullcontext()):
            old = self.worker(self.home)
            self.cuda.side_effect = None
            self.cuda.return_value = True
            def upgrade(mode, offline, bundle, progress, *, target_home):
                self.assertTrue(offline)
                self.worker(target_home, 'cu129')
                self.assertEqual(paths.wemm_python(), old)
                return mode
            with patch.object(boot, '_isolated', upgrade), patch.dict(os.environ, HIGHLIGHT_OFFLINE='1'):
                self.assertEqual(boot.main(['--auto']), 0)
            self.assertEqual(paths.wemm_python(), self.slot / '.venv-wemm/bin/python')
            self.assertEqual(boot.transnet_python(), self.slot / '.venv-transnet/bin/python')
            self.assertEqual(boot.prepare_initial_ai(), 'cuda')
            (self.slot / '.venv-transnet/.installing').touch()
            self.assertEqual(paths.wemm_python(), old)
            self.assertEqual(boot.transnet_python(), self.home / '.venv-transnet/bin/python')


if __name__ == '__main__':
    unittest.main()
