"""Linux AI installer checks. No driver, model or online access required.

Optionally set HIGHLIGHT_TEST_AI_BUNDLE to a prepared CPU cache for the real
fresh-venv, private seccomp and ViCLIP snapshot checks (needs several GB free).
"""
import ctypes
import os
from pathlib import Path
import runpy
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

if sys.platform == 'linux':
    from highlight_agent import ai_bundle as ai


@unittest.skipUnless(sys.platform == 'linux' and os.uname().machine == 'x86_64', 'Linux x86-64 only')
class BundleTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix='ai bundle ')
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.env = ai.boot._env(self.root, True)
        self.env['CUDA_VISIBLE_DEVICES'] = ''
        https = patch('http.client.HTTPSConnection', side_effect=AssertionError('network access'))
        self.network = https.start()
        self.addCleanup(https.stop)

    def test_mode_and_explicit_cuda_fail_closed(self):
        args = dict(cache=self.root, offline=True, pip=self.root / 'pip.whl', env=self.env)
        with patch.object(ai, '_collect') as collect, patch.object(ai.boot.subprocess, 'run') as run:
            self.assertEqual(ai.prepare(mode='auto', **args), 'cpu')
            run.assert_not_called()  # Empty mask must not even load the driver.
            with patch.object(ai.boot, '_cuda', return_value=True):
                self.assertEqual(ai.prepare(mode='auto', **args), 'cuda')
            with patch.object(ai.boot, '_cuda', side_effect=AssertionError('unexpected probe')):
                self.assertEqual(ai.prepare(mode='cpu', **args), 'cpu')
                collect.reset_mock()
                collect.side_effect = FileNotFoundError('missing CUDA wheel')
                with self.assertRaises(FileNotFoundError):
                    ai.prepare(mode='cuda', **args)
                self.assertEqual(collect.call_count, 1)
                self.assertEqual(collect.call_args.args[0], 'cuda')
        # Validate the bad mode independently of the editor interpreter.
        with patch.object(ai.boot, 'needs_worker_python', lambda: False), self.assertRaises(ValueError):
            ai.prepare(mode='auto-cuda', **args)
        with patch.object(ai.boot, 'needs_worker_python', lambda: True), self.assertRaisesRegex(
                ai.boot.InstallError, 'CPython 3.12'):
            ai.prepare(mode='cpu', **args)

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_locked_profiles(self):
        for mode, tag in [('cpu', 'cpu'), ('cuda', 'cu129')]:
            transnet, worker, vendor = ai._plan(mode)
            editor_pins, worker_pins = map(ai._pins, (transnet, worker))
            self.assertIn('transnetv2_pytorch==1.0.5', editor_pins)
            self.assertIn('ffmpeg_python==0.2.0', editor_pins)
            self.assertIn('numpy==2.5.5', editor_pins)
            self.assertIn('numpy==2.2.6', worker_pins)
            self.assertIn('transformers==5.2.0', worker_pins)
            self.assertIn('torchvision==0.25.0+' + tag, worker_pins)
            self.assertCountEqual(ai._pins(vendor), ['einops==0.8.1', 'timm==1.0.22'])
            for pins in (editor_pins, worker_pins):
                self.assertIn('torch==2.10.0+' + tag, pins)
                self.assertEqual('nvidia_cudnn_cu12==9.10.2.21' in pins, mode == 'cuda')
                self.assertEqual('triton==3.6.0' in pins, mode == 'cuda')
            for record in [*transnet, *worker, *vendor, ai._SECCOMP.strip()]:
                digest, suffix = record.split()
                self.assertRegex(digest, r'^[0-9a-f]{64}$')
                self.assertRegex(suffix, r'^(?:cpu|cu129|[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60})/[\w.+-]+\.whl$')

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_no_offline_fetch_or_corruption_replacement(self):
        for fetch, record in [(ai._torch_wheel, ai._plan('cuda')[0][0]),
                              (ai.boot._wheel, ai._SECCOMP.strip())]:
            with self.assertRaises(FileNotFoundError):
                fetch(self.root, record, True)
            path = self.root / ai._name(record)
            path.write_bytes(b'bad')
            for offline in (False, True):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    fetch(self.root, record, offline)
                self.assertEqual(path.read_bytes(), b'bad')
            path.unlink()
            path.symlink_to('missing')
            with self.assertRaises(ValueError):
                fetch(self.root, record, False)
        self.network.assert_not_called()

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_pip_and_vendor_preflight(self):
        bad = self.root / 'pip.whl'
        bad.write_bytes(b'not pip')
        args = dict(mode='cpu', cache=self.root, pip=bad, env=self.env)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            ai.prepare(**args, offline=True)
        vendor = self.root / 'viclip/vendor'
        vendor.mkdir(parents=True)
        sentinel = vendor / 'keep.txt'
        sentinel.write_text('untouched')
        with self.assertRaises(ai.wm.WeightError):
            ai.install(**args, editor=bad, worker=bad, runtime_root=self.root)
        self.assertEqual(sentinel.read_text(), 'untouched')
        self.assertEqual(list(vendor.iterdir()), [sentinel])

    def test_seccomp_broken_filter_never_downgrades(self):
        with patch.object(ai, '_probe', return_value=1) as probe:
            with self.assertRaisesRegex(RuntimeError, 'seccomp'):
                ai._seccomp(sys.executable, self.env, self.root / 'absent')
            self.assertEqual(probe.call_count, 1)

    def test_seccomp_system_and_broken_library(self):
        loader = runpy.run_path(str(ai._LOADER))
        with patch.object(ctypes, 'CDLL', side_effect=PermissionError('denied')) as load:
            with self.assertRaises(PermissionError):
                loader['load_seccomp']()
            load.assert_called_once_with('libseccomp.so.2')
        if loader['_system']() is None:
            self.skipTest('system libseccomp not installed')
        with patch.object(os, 'memfd_create', side_effect=AssertionError('unexpected fallback')):
            sec = loader['load_seccomp']()
            self.assertGreaterEqual(sec.seccomp_syscall_resolve_name(b'socket'), 0)
        self.assertEqual(ai._probe(sys.executable, self.env, 'libseccomp.so.2'), 0)

    def test_seccomp_missing_or_unsafe_private_library(self):
        load = runpy.run_path(str(ai._LOADER))['load_seccomp']
        private = self.root / 'lib/libseccomp.so.2'
        private.parent.mkdir()
        with (patch.object(sys, 'prefix', str(self.root)),
              patch.object(ctypes, 'CDLL', side_effect=FileNotFoundError()) as cdll):
            with self.assertRaises(FileNotFoundError):
                load()
            private.write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeError, '文件异常'):
                load()
            other = private.rename(self.root / 'other')
            private.symlink_to(other)
            with self.assertRaisesRegex(RuntimeError, '路径不安全'):
                load()
            self.assertTrue(all(call.args == ('libseccomp.so.2',) for call in cdll.call_args_list))

    @unittest.skipUnless(os.environ.get('HIGHLIGHT_TEST_AI_BUNDLE'), 'requires cached seccomp wheel')
    def test_real_seccomp_fallback(self):
        import fcntl
        cache = Path(os.environ['HIGHLIGHT_TEST_AI_BUNDLE']).resolve()
        wheel = ai.boot._wheel(cache / 'ai', ai._SECCOMP.strip(), True)
        private = self.root / 'lib/libseccomp.so.2'
        private.parent.mkdir()
        probe = ai._probe
        with patch.object(ai, '_probe', side_effect=lambda py, env, lib:
                          2 if lib == 'libseccomp.so.2' else probe(py, env, lib)):
            ai._seccomp(sys.executable, self.env, wheel, private=private.parent)
        load = runpy.run_path(str(ai._LOADER))['load_seccomp']
        real_cdll = ctypes.CDLL
        opened = []

        def only_private(name):
            if name == 'libseccomp.so.2':
                raise OSError(name + ': cannot open shared object file: No such file or directory')
            self.assertTrue(name.startswith('/proc/self/fd/'))
            fd = int(Path(name).name)
            seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
            self.assertEqual(fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals, seals)
            opened.append(fd)
            return real_cdll(name)

        with patch.object(sys, 'prefix', str(self.root)), patch.object(ctypes, 'CDLL', only_private):
            sec = load()
            self.assertGreaterEqual(sec.seccomp_syscall_resolve_name(b'execveat'), 0)
            with self.assertRaises(OSError):
                os.fstat(opened[0])
            with patch.object(fcntl, 'fcntl', side_effect=PermissionError()):
                with self.assertRaises(PermissionError):
                    load()
            blob = bytearray(private.read_bytes())
            blob[-1] ^= 1
            private.write_bytes(blob)
            with self.assertRaisesRegex(RuntimeError, '校验失败'):
                load()
            self.assertEqual(len(opened), 1)
        self.assertNotEqual(probe(sys.executable, self.env, private), 0)

    def test_venvs_must_be_distinct_and_private(self):
        python = self.root / 'venv/bin/python'
        python.parents[1].mkdir()
        (python.parents[1] / 'pyvenv.cfg').touch()
        args = dict(mode='cpu', cache=self.root, pip=self.root / 'pip.whl', env=self.env,
                    worker=python, runtime_root=self.root)
        with self.assertRaisesRegex(ValueError, '两个独立'):
            ai.install(**args, editor=python)
        with self.assertRaisesRegex(ValueError, '只能安装到独立'):
            ai.install(**args, editor=self.root / 'other/bin/python')

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_pip_invocation_only_trusted_local_wheels(self):
        records = ai._plan('cpu')[2]
        pip = self.root / 'pip.whl'
        with patch.object(ai.subprocess, 'run') as run:
            ai._install(sys.executable, pip, self.env, self.root, records, target=self.root / 'vendor')
        cmd, = run.call_args.args
        self.assertEqual(cmd[:3], [sys.executable, '-IB', '-c'])
        for flag in ('--no-compile', '--require-virtualenv', '--no-index', '--no-deps',
                     '--only-binary=:all:', '--require-hashes', '--isolated'):
            self.assertIn(flag, cmd)
        for record in records:
            self.assertIn((self.root / ai._name(record)).as_uri() + '#sha256=' + record.split()[0], cmd)
        self.assertNotIn('--find-links', cmd)

    @unittest.skipUnless(os.environ.get('HIGHLIGHT_TEST_AI_BUNDLE'), 'requires local CPU wheels')
    def test_real_offline_install(self):
        if ai.boot.needs_worker_python():
            with self.assertRaisesRegex(ai.boot.InstallError, 'CPython 3.12'):
                ai.boot.install_ai('cpu', offline=True, bundle=os.environ['HIGHLIGHT_TEST_AI_BUNDLE'])
            return
        cache = Path(os.environ['HIGHLIGHT_TEST_AI_BUNDLE']).resolve()
        pip, _ = ai.boot._wheels(cache, 'linux', True, editor=False)
        args = dict(mode='cpu', cache=cache, pip=pip, env=self.env)
        self.assertEqual(ai.prepare(**args, offline=True), 'cpu')
        wheel = cache / 'ai' / ai._name(ai._SECCOMP.strip())
        probe = ai._probe
        # Only simulate a missing system library. Execute the real fallback rules.
        with patch.object(ai, '_probe', side_effect=lambda py, env, lib:
                          2 if lib == 'libseccomp.so.2' else probe(py, env, lib)):
            with (ai.boot._venv(self.root / 'editor', self.env) as editor,
                  ai.boot._venv(self.root / 'worker', self.env) as worker):
                ai.install(**args, editor=editor, worker=worker, runtime_root=self.root)
                private = self.root / 'worker/lib/libseccomp.so.2'
                ai.boot._verify(private, ai._SEC_HASH)
                self.assertEqual(probe(worker, self.env, private), 0)
                self.assertTrue(wheel.is_file())
        runtime = self.root / 'viclip'
        ai.wm._vendor(runtime, Event())
        self.assertEqual(list(runtime.iterdir()), [runtime / 'vendor'])
        with ai.wm._directory(runtime) as fd:
            self.assertTrue(ai._existing(runtime, fd))
            init = runtime / 'vendor/einops/__init__.py'
            init.write_bytes(init.read_bytes() + b'\n')
            with self.assertRaises(ai.wm.WeightError):
                ai._existing(runtime, fd)
        self.network.assert_not_called()


if __name__ == '__main__':
    unittest.main()
