"""First-run PyTorch orchestration. Never install a package, fetch a model or probe a GPU."""
from contextlib import contextmanager, nullcontext
import errno
import io
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from highlight_agent import bootstrap as boot, entrypoints, media_tools, native_bundle as native
from highlight_agent import runtime_setup as setup

if __package__:
    from .test_bootstrap import publish_inert_worker
else:
    from test_bootstrap import publish_inert_worker


class RuntimeSetup(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.home = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / '.venv-wemm'
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home), HIGHLIGHT_RUNTIME_ROOT=str(self.home),
                         HIGHLIGHT_PORTABLE='0', HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0',
                         HIGHLIGHT_AUTO_RUNTIME='1', CUDA_VISIBLE_DEVICES='-1'))
        os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
        self.torch = sys.modules.get('torch')
        enter(patch.object(setup, '_current', setup._Attempt('idle', '')))
        enter(patch.object(setup, '_console', None))
        self.network = enter(patch.object(boot, '_download', side_effect=AssertionError('network')))
        self.gpu = enter(patch.object(boot, '_cuda', side_effect=AssertionError('GPU')))
        self.launch = enter(patch.object(boot, '_run', side_effect=AssertionError('installation')))
        self.install = enter(patch.object(boot, 'install_ai', side_effect=AssertionError('installation')))
        if not boot._apple_silicon():
            enter(patch.object(boot, 'transnet_python', return_value=self.home / 'transnet'))

    def tearDown(self):
        self.assertIs(sys.modules.get('torch'), self.torch)
        self.network.assert_not_called()
        self.gpu.assert_not_called()
        self.launch.assert_not_called()

    def worker_files(self):
        # Inert, non-executed fixtures. The installer import probe is mocked.
        exe = self.root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b'not an interpreter')
        exe.chmod(0o700)
        site = self.root / ('Lib/site-packages' if os.name == 'nt' else 'lib/python3.12/site-packages')
        for key in ('torch', 'torchvision', 'transformers', 'safetensors', 'av',
                    'scipy', 'psutil', 'accelerate', 'numpy', 'PIL', 'tokenizers'):
            folder = site / key
            folder.mkdir(parents=True)
            (folder / '__init__.py').write_text('raise AssertionError("no imports")')
        (site / 'soundfile.py').write_text('raise AssertionError("no imports")')
        if sys.platform == 'darwin':
            (site / 'torch-2.10.0.dist-info').mkdir()
            (site / 'torchvision-0.25.0.dist-info').mkdir()
        else:
            (self.root / 'pyvenv.cfg').touch()
            (site / 'torch-2.10.0+cpu.dist-info').mkdir()
        if sys.platform == 'linux':
            other = self.home / '.venv-transnet'
            (other / 'bin').mkdir(parents=True)
            (other / 'bin/python').write_bytes(b'not an interpreter')
            (other / 'bin/python').chmod(0o700)
            (other / 'pyvenv.cfg').touch()
            site = other / 'lib/python3.12/site-packages'
            for key in ('torch', 'transnetv2_pytorch', 'ffmpeg', 'numpy', 'tqdm'):
                (site / key).mkdir(parents=True)
                (site / key / '__init__.py').write_text('raise AssertionError("no imports")')
            (site / 'torch-2.10.0+cpu.dist-info').mkdir()
        return exe

    def verified(self, *, progress):
        progress(boot._STAGES['verify'])
        self.worker_files()
        publish_inert_worker(self.root)
        return 'cpu'

    def settled(self, expected):
        with setup._guard:
            self.assertTrue(setup._guard.wait_for(lambda: setup.snapshot()[0] != 'running', 5))
            self.assertEqual(setup.snapshot()[0], expected, setup.snapshot())

    def test_only_valid_gui_starts_before_runpy(self):
        from highlight_agent import highlight_cli
        events = []
        with patch.object(setup, 'start', side_effect=lambda: events.append('setup')), \
                patch.object(entrypoints, '_prepare_data', return_value=self.home) as data, \
                patch.object(entrypoints, 'media_path', side_effect=lambda _: nullcontext()), \
                patch.object(entrypoints.runpy, 'run_module', side_effect=lambda *a, **k: events.append('gui')), \
                patch.object(highlight_cli, 'main', return_value=0):
            for args, code in [(['--help'], 0), (['-h'], 0), (['--port', '99'], 2), (['bad'], 2)]:
                with patch.object(sys, 'argv', ['highlight-agent', *args]):
                    self.assertEqual(entrypoints.gui(), code)
            data.assert_not_called()
            for arg in ('--help', 'probe', 'devices'):
                with patch.object(sys, 'argv', ['highlight', arg]):
                    self.assertEqual(entrypoints.cli(), 0)
            with patch.object(sys, 'argv', ['highlight-agent', '--port', '12345']):
                data.side_effect = media_tools.StartupError('failure')
                self.assertEqual(entrypoints.gui(), 2)
                self.assertEqual(events, [])
                data.side_effect = None
                self.assertEqual(entrypoints.gui(), 0)
                self.assertEqual(events, ['setup', 'gui'])
        self.install.assert_not_called()

    def test_idle_status_and_wait_are_passive(self):
        self.assertEqual(setup.snapshot(), ('idle', ''))
        report = Mock()
        self.assertIsNone(setup.wait(threading.Event(), report))
        report.assert_not_called()
        self.install.assert_not_called()
        self.assertFalse(list(self.home.iterdir()))

    def test_offline_portable_and_external_do_not_auto_install(self):
        for key, value in [('HIGHLIGHT_OFFLINE', '1'), ('HF_HUB_OFFLINE', '1'), ('HIGHLIGHT_PORTABLE', '1'),
                           ('HIGHLIGHT_WEMM_PYTHON', str(self.home / 'other')), ('HIGHLIGHT_WEMM_PYTHON', '')]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), \
                    patch.object(setup, '_current', setup._Attempt('idle', '')):
                setup.start()
                self.settled('skipped')
                setup.start(retry=True)
                self.settled('skipped')
                self.assertEqual(boot.prepare_initial_ai(), 'editor-only')
        self.install.assert_not_called()
        self.assertFalse(list(self.home.iterdir()))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_opt_out_only_blocks_auto_start(self):
        self.install.side_effect = self.verified
        with patch.dict(os.environ, HIGHLIGHT_AUTO_RUNTIME='0'):
            setup.start()
            self.settled('skipped')
            self.assertEqual(boot.prepare_initial_ai(), 'editor-only')
            self.install.assert_not_called()
            setup.start(retry=True)
            self.settled('ready')
        self.install.assert_called_once()
        self.assertIsNone(setup.wait(None, None))

    def test_existing_partial_or_unusable_install_is_not_repaired(self):
        python = self.worker_files()
        setup.start()
        self.settled('skipped')
        self.assertEqual(boot.prepare_initial_ai(), 'editor-only')
        (self.root / '.installing').touch()
        setup.start(retry=True)
        self.settled('failed')
        self.assertIn('未完成', setup.wait(None, None))
        self.assertEqual(python.read_bytes(), b'not an interpreter')
        self.assertTrue((self.root / '.installing').exists())
        self.install.assert_not_called()

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_no_success_without_verification_no_redownload_on_restart(self):
        self.install.side_effect = None
        self.install.return_value = 'cuda'
        setup.start()
        self.settled('failed')
        self.assertTrue(setup.wait(None, None))
        self.install.side_effect = self.verified
        setup.start(retry=True)
        self.settled('ready')
        with patch.object(setup, '_current', setup._Attempt('idle', '')):
            setup.start()
            self.settled('ready')
        self.assertEqual(self.install.call_count, 2)
        for init in self.root.rglob('torch/__init__.py'):
            init.unlink()
        self.assertEqual(boot.ai_state(), 'incomplete')

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_nonblocking_single_flight_cancel_and_progress(self):
        started, resume, cancel = (threading.Event() for _ in range(3))
        stdout, stderr = sys.stdout, sys.stderr
        updates = []

        def blocked(*, progress):
            progress(boot._STAGES['cpu'])
            started.set()
            if not resume.wait(5):
                raise TimeoutError
            return self.verified(progress=progress)

        self.install.side_effect = blocked
        try:
            setup.start()
            self.assertTrue(started.wait(3))
            self.assertEqual(setup.snapshot(), ('running', boot._STAGES['cpu']))
            for retry in (False, True):
                setup.start(retry=retry)
            with self.assertRaises(InterruptedError):
                setup.wait(cancel, lambda f, t: (updates.append((f, t)), cancel.set()))
            self.assertEqual(updates, [(None, boot._STAGES['cpu'])])
            self.assertIs(sys.stdout, stdout)
            self.assertIs(sys.stderr, stderr)
            self.assertEqual(setup.snapshot()[0], 'running')
        finally:
            resume.set()
            self.settled('ready')
        setup.start(retry=True)
        self.install.assert_called_once()
        self.assertIsNone(setup.wait(threading.Event(), None))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_failure_is_safe_and_only_explicit_retry_runs(self):
        console = io.StringIO()
        setup.use_console(console)
        self.install.side_effect = OSError(errno.ENOSPC, 'PRIVATE_TOKEN', str(self.home))
        setup.start()
        self.settled('failed')
        error = setup.wait(None, None)
        self.assertIn('磁盘空间不足', error)
        setup.start()
        self.install.assert_called_once()
        self.install.side_effect = self.verified
        setup.start(retry=True)
        self.settled('ready')
        self.assertEqual(self.install.call_count, 2)
        self.assertIn(boot._STAGES['verify'], console.getvalue())
        for text in (error, console.getvalue()):
            self.assertNotIn(str(self.home), text)
            self.assertNotIn('PRIVATE_TOKEN', text)

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_cli_stays_silent_and_gui_disconnect_is_not_cancellation(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        self.install.side_effect = self.verified
        with patch.object(sys, 'stdout', stdout), patch.object(sys, 'stderr', stderr):
            setup.start()
            self.settled('ready')
            self.assertEqual((stdout.getvalue(), stderr.getvalue()), ('', ''))
        with patch.object(boot, '_events', 7), patch.object(os, 'write', side_effect=BrokenPipeError):
            boot._stage('verify')
            boot._send('done:cpu')

    def test_concurrent_installer_owns_readiness_until_unlock(self):
        progress = threading.Event()
        original = setup._Attempt.progress

        def observe(attempt, text):
            original(attempt, text)
            if '另一进程' in text:
                progress.set()

        with patch.object(setup._Attempt, 'progress', observe), native._install_lock(self.home):
            self.assertTrue(boot.ai_busy())
            self.assertFalse(boot.can_install_ai())
            self.verified(progress=lambda _: None)
            self.assertEqual(boot.ai_state(), 'busy')
            setup.start()
            self.assertTrue(progress.wait(3))
            self.assertEqual(setup.snapshot()[0], 'running')
        self.settled('ready')
        self.install.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows directory pins')
    def test_stale_windows_lock_is_neither_deleted_nor_awaited(self):
        path = self.home / '.wemm-installing'
        path.write_bytes(b'untouched')
        setup.start()
        self.settled('failed')
        self.assertEqual(path.read_bytes(), b'untouched')
        self.install.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows directory pins')
    def test_native_marker_publish_rollback_and_no_replacement(self):
        def create(python, env, *args):
            self.assertTrue((self.root / '.installing').is_file())
            if args[0] == '-m':
                self.worker_files()

        with patch.object(boot, '_run', side_effect=create):
            with self.assertRaises(KeyboardInterrupt), native._worker(self.root, self.home, {}, {}, []):
                self.assertEqual(boot.ai_state(), 'incomplete')
                raise KeyboardInterrupt
            self.assertFalse(self.root.exists())
            with native._worker(self.root, self.home, {}, {}, []):
                self.assertEqual(boot.ai_state(), 'incomplete')
            self.assertEqual(boot.ai_state(), 'ready')
            with self.assertRaises(FileExistsError), native._worker(self.root, self.home, {}, {}, []):
                self.fail('overwrote existing worker')
            self.assertEqual(boot.ai_state(), 'ready')

    def test_child_emits_only_allowed_phases_and_clean_failure(self):
        # Exercise the real isolated interpreter, never its package installer.
        # Substitute the inner transaction BEFORE entering the child protocol.
        popen = subprocess.Popen
        stub = '''import os,sys
sys.path.insert(0,sys.argv[1])
from highlight_agent import bootstrap as boot
def fake(mode, *, offline, bundle):
    assert offline and 'PRIVATE_MARKER' not in os.environ and mode == 'cpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    assert sys.flags.isolated and sys.flags.dont_write_bytecode
    boot._stage('select')
    print('PRIVATE_MARKER stdout', flush=True)
    print('PRIVATE_MARKER stderr', file=sys.stderr, flush=True)
    boot._send('not-a-stage PRIVATE_MARKER')
    if bundle:
        raise PermissionError('PRIVATE_MARKER')
    boot._stage('verify')
    return mode
boot._install = fake
'''

        def launch(args, **options):
            args = list(args)
            args[args.index('-c') + 1] = stub + args[args.index('-c') + 1]
            return popen(args, **options)

        progress = []
        with patch.dict(os.environ, PRIVATE_MARKER='test'), patch.object(subprocess, 'Popen', launch):
            self.assertEqual(boot._isolated('cpu', True, None, progress.append), 'cpu')
            self.assertEqual(progress, [boot._STAGES['select'], boot._STAGES['verify']])
            with self.assertRaises(boot.InstallError) as ctx:
                boot._isolated('cpu', True, self.home, progress.append)
            self.assertEqual(ctx.exception.reason, 'access')
            self.assertNotIn('PRIVATE_MARKER', str(ctx.exception) + str(progress))
        self.assertFalse(list(self.home.iterdir()))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_linux_and_intel_source_keep_the_editor_separate(self):
        source = self.home / 'source'
        self.install.side_effect = None
        self.install.return_value = 'cpu'
        for system, arch in [('darwin', 'x86_64'), ('darwin', 'arm64'), ('linux', 'x86_64')]:
            editor = source / '.venv/bin/python'
            with self.subTest(system=system, arch=arch), patch.object(sys, 'platform', system), \
                    patch.object(platform, 'machine', return_value=arch), \
                    patch.object(boot, '_platform', return_value=system), patch.object(boot, '_safe', lambda p: p), \
                    patch.object(media_tools, 'private_dir'), patch.object(boot, '_wheels', return_value=(None, [])), \
                    patch.object(boot, '_venv', return_value=nullcontext(editor)) as create, \
                    patch.object(boot, '_install_editor') as build, patch.object(boot, '_defaults'), \
                    patch.object(native, '_roots', return_value=(self.home, self.root)), \
                    patch.object(boot, 'ai_busy', return_value=False):
                self.install.reset_mock()
                self.assertEqual(boot._install('auto', source=source, offline=False, bundle=None), 'cpu')
                self.assertEqual(create.call_args.args[0], source / '.venv')
                self.assertFalse(create.call_args.kwargs['installing'])
                self.assertEqual(build.call_args.args[:2], (source, editor))
                self.install.assert_called_once()
                self.assertEqual(self.install.call_args.args, ('auto',))
                self.assertEqual(self.install.call_args.kwargs['bundle'], self.home / 'offline')

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_intel_conda_and_windows_cuda_cpu_selection(self):
        cases = [('darwin', 'x86_64', True, 'cpu'), ('darwin', 'arm64', True, 'cpu'),
                 ('win32', 'AMD64', False, 'cpu'), ('win32', 'AMD64', True, 'cuda')]
        for system, arch, gpu, mode in cases:
            with self.subTest(system=system, arch=arch, gpu=gpu), patch.object(sys, 'platform', system), \
                    patch.object(platform, 'machine', return_value=arch), \
                    patch.object(native, '_roots', return_value=(self.home, self.root)), \
                    patch.object(native, '_directory'), patch.object(native, '_safe', lambda p: p), \
                    patch.object(native, '_env', return_value={}), patch.object(boot, '_cuda', return_value=gpu) as cuda, \
                    patch.object(boot, '_wheel', side_effect=lambda p, r, offline: p / r.split('/')[-1]) as wheel:
                self.assertEqual(native.install('auto', offline=True, bundle=None, prepare_only=True), mode)
                records = [c.args[1] for c in wheel.call_args_list]
                self.assertTrue(all(c.args[2] for c in wheel.call_args_list))
                if arch == 'arm64':
                    cuda.assert_not_called()
                    self.assertNotIn(native.lock.MICROMAMBA, records)
                    self.assertIn('torch-2.10.0-2-cp312-none-macosx_11_0_arm64.whl', str(records))
                    self.assertIn('transnetv2_pytorch-1.0.5-', str(records))
                    self.assertTrue(all(c.args[0] == self.home / 'offline/wemm-osx-arm64'
                                        for c in wheel.call_args_list))
                elif system == 'darwin':
                    cuda.assert_not_called()
                    self.assertIn(native.lock.MICROMAMBA, records)
                    self.assertIn('osx-64/pytorch-2.10.0-cpu_generic', str(records))
                else:
                    cuda.assert_called_once()
                    self.assertIn('torch-2.10.0+' + ('cu128' if gpu else 'cpu'), str(records))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_linux_installs_two_managed_workers_and_probes_in_children(self):
        from highlight_agent import ai_bundle

        @contextmanager
        def venv(path, env, *, installing):
            self.assertTrue(installing)
            path.mkdir()
            (path / '.installing').touch()
            yield path / 'bin/python'

        with patch.object(sys, 'platform', 'linux'), patch.object(boot, '_platform', return_value='linux'), \
                patch.object(boot, '_safe', lambda p: p), patch.object(media_tools, 'private_dir'), \
                patch.object(boot, '_wheels', return_value=(None, [])), patch.object(boot, '_venv', venv), \
                patch.object(boot, '_defaults'), patch.object(boot, '_ai_lock', return_value=nullcontext()), \
                patch.object(boot, '_cuda', return_value=True), patch.object(boot, '_run') as probe, \
                patch.object(ai_bundle, 'prepare', return_value='cuda'), patch.object(ai_bundle, 'install') as install:
            self.assertEqual(boot._install('auto', offline=True, bundle=self.home), 'cuda')
        args = install.call_args.kwargs
        self.assertEqual(args['mode'], 'cuda')
        self.assertEqual(args['editor'], self.home / '.venv-transnet/bin/python')
        self.assertEqual(args['worker'], self.root / 'bin/python')
        self.assertEqual([call.args[0] for call in probe.call_args_list], [args['editor'], args['worker']])
        self.assertTrue(all(call.args[1]['CUDA_VISIBLE_DEVICES'] == '' for call in probe.call_args_list))
        self.assertFalse(list(self.home.rglob('.installing')))
        self.assertTrue((self.root / '.highlight-verified').is_file())

    def test_shell_installer_commits_before_runtime(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/install.sh'
        text = script.read_text(encoding='utf-8')
        self.assertLess(text.index('trap - EXIT'), text.index('prepare_initial_ai()'))
        self.assertNotIn('pip_install torch', text)


if __name__ == '__main__':
    unittest.main()
