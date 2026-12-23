"""Offline bootstrap tests: no driver, downloads, real home or installed packages needed."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import bootstrap as boot


def publish_inert_worker(root):
    """Finish a non-executable test tree with the platform's real receipt format."""
    marker = root / '.highlight-verified'
    if not boot._apple_silicon():
        marker.touch(exist_ok=False)
        return

    from highlight_agent import native_bundle as native
    site = root / 'lib/python3.12/site-packages'
    (root / 'pyvenv.cfg').write_text('version = 3.12.9\ninclude-system-site-packages = false\n', 'ascii')
    for name in ('transnetv2_pytorch', 'ffmpeg', 'pandas', 'tqdm'):
        (site / name).mkdir()
        (site / name / '__init__.py').write_text('raise AssertionError("imported worker")', 'ascii')
    for name in ('torch/_C.cpython-312-darwin.so', 'torchvision/_C.so',
                 'transnetv2_pytorch/transnetv2-pytorch-weights.pth'):
        (site / name).write_bytes(b'inert')
    for package, abi in [('torch-2.10.0', 'none'), ('torchvision-0.25.0', 'cp312')]:
        wheel = site / (package + '.dist-info') / 'WHEEL'
        wheel.write_text(f'Tag: cp312-{abi}-macosx_11_0_arm64\n', 'ascii')
    records, _, _ = native._plan('darwin', 'cpu')
    with marker.open('xb') as stream:
        stream.write(native._apple_receipt(root, records))


@unittest.skipUnless(sys.platform in ('linux', 'darwin') and sys.version_info[:2] >= (3, 12),
                     'CPython 3.12+ on Linux or macOS')
class Bootstrap(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / '数据 with spaces'
        self.cache = self.root / 'bundle'
        self.cache.mkdir()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home),
                                     HIGHLIGHT_RUNTIME_ROOT=str(self.home), CUDA_VISIBLE_DEVICES=''))
        os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
        os.environ.pop('HIGHLIGHT_PORTABLE', None)
        self.enterContext(patch.object(boot, '_download', side_effect=AssertionError('network')))

    @unittest.skipUnless(sys.platform == 'linux', 'Linux-only managed environments')
    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_ai_gates_and_lock(self):
        self.assertTrue(boot.can_install_ai())
        for system in ('darwin', 'win32'):
            with patch.object(sys, 'platform', system):
                self.assertFalse(boot.can_install_ai())
                self.assertIsNone(boot.transnet_python())
        for key, value in [('HIGHLIGHT_PORTABLE', '1'), ('HIGHLIGHT_WEMM_PYTHON', '/external'),
                           ('HIGHLIGHT_RUNTIME_ROOT', '')]:
            with patch.dict(os.environ, {key: value}):
                self.assertFalse(boot.can_install_ai())
        self.home.mkdir(mode=0o700)
        with boot._ai_lock(self.home):
            with self.assertRaises(RuntimeError):
                with boot._ai_lock(self.home):
                    self.fail('concurrent installer entered')
        for name in ('.venv-transnet', '.venv-wemm'):
            (self.home / name).mkdir()
            self.assertFalse(boot.can_install_ai())
            (self.home / name).rmdir()

    @unittest.skipUnless(sys.platform == 'linux' and importlib.util.find_spec('gradio'), 'editor GUI')
    def test_gui_requires_local_click_and_preserves_weight_cancel(self):
        import gradio as gr
        from highlight_agent.frontend import weight_ui as ui
        self.enterContext(patch.object(boot, 'needs_worker_python', lambda: False))
        with gr.Blocks(analytics_enabled=False) as panel:
            ui.panel(lambda request: request.local)
        callbacks = {f.name: f.fn for f in panel.fns.values()}
        f = next(f for f in panel.fns.values() if f.name == 'install_runtime')
        self.assertEqual(len(f.inputs), 0)
        self.assertEqual(f.api_visibility, 'private')
        local = SimpleNamespace(session_hash='local', local=True)
        with patch.object(boot, 'install_ai', return_value='cpu') as install:
            for request in (SimpleNamespace(session_hash='', local=True),
                            SimpleNamespace(session_hash='other', local=False)):
                self.assertIn('本机', f.fn(request)[1])
            with patch.dict(ui._active, {'another': None}):
                self.assertIn('等候', f.fn(local)[1])
                self.assertIn('不能取消', callbacks['stop'](local))
                self.assertIn('运行库', callbacks['fetch']('mobile', local)[1])
            install.assert_not_called()
            self.assertIn('重启', f.fn(local)[1])
            install.assert_called_once_with()
            self.assertFalse(ui._active)
            with patch.dict(os.environ, HIGHLIGHT_WEMM_PYTHON='/external'):
                self.assertFalse(f.fn(local)[0]['visible'])
                self.assertFalse(callbacks['refresh_runtime'](local)[0]['visible'])
            install.assert_called_once_with()
            install.side_effect = RuntimeError('private/path')
            error = f.fn(local)[1]
            self.assertIn('失败', error)
            self.assertNotIn('private/path', error)
            self.assertFalse(ui._active)
        import threading
        event = threading.Event()
        with patch.dict(ui._active, {'local': event}):
            self.assertIn('正在取消', callbacks['stop'](local))
            self.assertTrue(event.is_set())

    @unittest.skipUnless(sys.platform == 'linux' and importlib.util.find_spec('gradio'), 'editor GUI')
    def test_transnet_probe_and_worker_command(self):
        from highlight_agent.preprocessing import preprocess
        root = self.home / '.venv-transnet'
        self.home.mkdir(mode=0o700)
        env = boot._env(self.root, True)
        with boot._venv(root, env) as python:
            self.assertIsNone(boot.transnet_python())
            site = root / 'lib/python3.12/site-packages'
            site.mkdir(parents=True, exist_ok=True)  # Inert 3.12 worker tree, not the editor's site.
            for name in ('torch', 'transnetv2_pytorch', 'ffmpeg', 'numpy', 'tqdm'):
                (site / (name + '.py')).write_text('raise AssertionError("no imports")\n')
            (root / '.installing').touch()
            self.assertIsNone(boot.transnet_python())
            (root / '.installing').unlink()
            if boot.needs_worker_python():
                self.assertIsNone(boot.transnet_python())  # No verified worker pair.
            self.enterContext(patch.object(sys, 'version_info', (3, 12, 0)))
            self.assertEqual(boot.transnet_python(), python)
            with patch.object(subprocess, 'Popen', side_effect=InterruptedError) as launch:
                with self.assertRaises(InterruptedError):
                    preprocess._transnet_attempt('video.mp4', 0.5, '', None)
            self.assertEqual(launch.call_args.args[0][:3], [str(python), '-I', '-B'])
            self.assertEqual(launch.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            os.environ.pop('HIGHLIGHT_RUNTIME_ROOT')
            self.assertIsNone(boot.transnet_python())

    def test_platform_locks(self):
        for lock, numpy, opencv in [(boot._MAC, '2.2.6', '4.12.0.88'),
                                    (boot._LINUX, '2.5.5', '5.1.0.95')]:
            versions = {}
            for line in (boot._PIP + boot._COMMON + lock).splitlines():
                if not line:
                    continue
                digest, path = line.split()
                self.assertRegex(digest, r'^[a-f0-9]{64}$')
                self.assertTrue(path.endswith('.whl'))
                name, version, _ = path.rsplit('/', 1)[-1].split('-', 2)
                self.assertNotIn(name, versions)
                versions[name] = version
            self.assertEqual(versions['numpy'], numpy)
            self.assertEqual(versions['opencv_python_headless'], opencv)
            self.assertTrue({'pip', 'setuptools', 'wheel', 'portable_ffmpeg_full'} <= versions.keys())
            self.assertNotIn('torch', versions)

    def test_missing_tampered_and_symlinked_files(self):
        data = b'test wheel'
        record = hashlib.sha256(data).hexdigest() + ' aa/bb/example.whl'
        path = self.cache / 'example.whl'
        with self.assertRaises(FileNotFoundError):
            boot._wheel(self.cache, record, True)
        path.write_bytes(data)
        self.assertEqual(boot._wheel(self.cache, record, True), path)
        path.write_bytes(b'corrupt')
        for offline in (True, False):
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                boot._wheel(self.cache, record, offline)
        self.assertEqual(path.read_bytes(), b'corrupt')
        path.unlink()
        path.symlink_to(self.cache / 'missing')
        with self.assertRaises(ValueError):
            boot._wheel(self.cache, record, False)
        with self.assertRaises(ValueError):
            boot._safe(path / 'child')

    def test_offline_and_environment_isolation(self):
        with patch.dict(os.environ, PIP_INDEX_URL='https://invalid.invalid', PYTHONPATH='/bad',
                        HTTPS_PROXY='https://invalid.invalid', PIP_TARGET='/bad'):
            env = boot._env(self.root, True)
        self.assertFalse({'PIP_INDEX_URL', 'PYTHONPATH', 'HTTPS_PROXY', 'PIP_TARGET'} & env.keys())
        self.assertEqual(env['PIP_NO_INDEX'], '1')
        self.assertEqual(env['PIP_CONFIG_FILE'], os.devnull)
        with patch.object(boot.subprocess, 'run', side_effect=AssertionError('driver')):
            self.assertFalse(boot._cuda(env))
        with patch.object(os, 'confstr', return_value='glibc 2.39', create=True), self.assertRaises(FileNotFoundError):
            boot._wheels(self.cache, 'linux', True, editor=True)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_fallback_venv_roots_and_rollback(self):
        env = boot._env(self.root, True)
        target = self.root / 'venv with spaces'
        with patch.object(boot.importlib.util, 'find_spec', return_value=None):
            with self.assertRaises(InterruptedError):
                with boot._venv(target, env) as python:
                    boot._defaults(python, self.home, self.root)
                    subprocess.run([python, '-IB', '-c',
                                    'import os,sys,importlib.util as u; '
                                    'assert os.environ["HIGHLIGHT_HOME"]==sys.argv[1]; '
                                    'assert os.environ["HIGHLIGHT_RUNTIME_ROOT"]==sys.argv[2]; '
                                    'assert sys.prefix!=sys.base_prefix and u.find_spec("pip") is None',
                                    self.home, self.root], env=env, cwd=self.root, check=True)
                    raise InterruptedError
        self.assertFalse(target.exists())
        target.mkdir()
        with self.assertRaises(FileExistsError):
            with boot._venv(target, env):
                self.fail('must not reuse an existing environment')
        self.assertTrue(target.is_dir())

    def test_mac_skips_ai(self):
        with patch.object(boot, '_platform', return_value='darwin'), \
             patch.object(boot, '_wheels', return_value=(None, [])) as wheels:
            self.assertEqual(boot._install('auto', source=self.root, bundle=self.cache,
                                           offline=True, prepare_only=True), 'editor-only')
            wheels.assert_called_once_with(self.cache, 'darwin', True, editor=True)
            # The POSIX source installer must not build a Linux worker pair on Mac.
            from highlight_agent import installer_source
            with self.assertRaises(RuntimeError):
                installer_source.install('cpu', source=None, bundle=self.cache, offline=True, prepare_only=False)
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                boot._install('cuda', source=self.root, bundle=self.cache, offline=True)

            # The installed entry dispatches to native_bundle on a real Mac. An
            # editor-only cache is not a successful CPU/MPS installation.
            if sys.platform == 'darwin' and not boot.needs_worker_python():
                with self.assertRaisesRegex(FileNotFoundError, boot._mac_bundle()):
                    boot.install_ai('cpu', offline=True, bundle=self.cache)
            else:
                with self.assertRaises(RuntimeError):
                    boot.install_ai('cpu', offline=True, bundle=self.cache)
            boot._download.assert_not_called()
            self.assertFalse((self.home / '.venv-wemm').exists())

    @unittest.skipUnless(sys.platform == 'linux', 'Linux-only AI dependency manager')
    def test_installed_ai_uses_new_environments_and_rolls_back_both(self):
        from highlight_agent import ai_bundle
        if boot.needs_worker_python():
            with self.assertRaisesRegex(boot.InstallError, 'CPython 3.12'):
                boot.install_ai(offline=True, bundle=self.cache)
            self.assertFalse(self.home.exists())
            return
        pip = self.cache / 'pip.whl'
        with patch.object(boot, '_wheels', return_value=(pip, [])) as wheels, \
             patch.object(ai_bundle, 'prepare', return_value='cpu') as prepare, \
             patch.object(ai_bundle, 'install', side_effect=RuntimeError('interrupted')) as install:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                boot.install_ai(offline=True, bundle=self.cache)
        wheels.assert_called_once_with(self.cache, 'linux', True, editor=False)
        self.assertEqual(prepare.call_args.kwargs['mode'], 'cpu')
        self.assertTrue(prepare.call_args.kwargs['offline'])
        for key, name in [('editor', '.venv-transnet'), ('worker', '.venv-wemm')]:
            self.assertEqual(install.call_args.kwargs[key], self.home / name / 'bin/python')
            self.assertFalse((self.home / name).exists())
        self.assertEqual(install.call_args.kwargs['runtime_root'], self.home)


if __name__ == '__main__':
    unittest.main()
