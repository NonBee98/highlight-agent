"""Simulated Apple Silicon self-test. No device, torch, installer or media required."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from highlight_agent import bootstrap, mac_check, media_tools, native_bundle, paths


class ModuleTest(unittest.TestCase):
    def test_module_command_rejects_non_mac_before_io(self):
        original = sys.modules.get('torch')
        with patch.dict(sys.modules), patch.object(sys, 'argv', ['mac_check', '--ai']), \
                patch.object(sys, 'platform', sys.platform if sys.platform != 'darwin' else 'linux'), \
                patch.object(tempfile, 'TemporaryDirectory') as temporary, patch.object(paths, 'data_root') as data, \
                patch.object(subprocess, 'Popen') as child, redirect_stdout(io.StringIO()) as out:
            sys.modules.pop(mac_check.__name__, None)
            with self.assertRaises(SystemExit) as done:
                runpy.run_module(mac_check.__name__, run_name='__main__')
            self.assertIs(sys.modules.get('torch'), original)
        self.assertEqual(done.exception.code, 2)
        self.assertIn('macOS', out.getvalue())
        data.assert_not_called()
        temporary.assert_not_called()
        child.assert_not_called()


class MacCheckTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.bin = self.root / 'media-tools' / 'verified'
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root), HIGHLIGHT_PORTABLE='0',
                                     HIGHLIGHT_RUNTIME_ROOT='other', PYTORCH_ENABLE_MPS_FALLBACK='1',
                                     FFREPORT='private'))
        os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
        self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.machine = self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.enterContext(patch.object(platform, 'mac_ver', return_value=('15.4', (), '')))
        self.host = self.enterContext(patch.object(media_tools, 'media_platform', return_value='osx-arm64'))
        self.enterContext(patch.object(native_bundle, '_safe', side_effect=lambda p: p))
        self.private = self.enterContext(patch.object(media_tools, 'private_dir'))
        self.media = self.enterContext(patch.object(media_tools, 'media_path',
                                                   side_effect=lambda root: patch.dict(os.environ, PATH=str(self.bin))))
        self.enterContext(patch.object(bootstrap, '_ai_lock', return_value=nullcontext()))
        self.home = self.root / '.ai-repair'
        self.enterContext(patch.object(bootstrap, '_active_home', return_value=self.home))
        self.verified = self.enterContext(patch.object(bootstrap, '_verified_mode', return_value='cpu'))
        self.run = self.enterContext(patch.object(subprocess, 'run', side_effect=self.child))
        self.reply = b'MPS1 4096 8192 8000000000\n'
        self.status = 0
        self.frames = 12
        self.audio = b'\x01\x02' * 24000

    def child(self, cmd, *, cwd, **kwargs):
        work = Path(cwd)
        if '-IB' in cmd:
            return subprocess.CompletedProcess(cmd, self.status, self.reply)
        if 'lavfi' in cmd:
            (work / 'sample.mp4').write_bytes(b'encoded')
        else:
            (work / 'video.nv12').write_bytes(b'\x10\xe0' * (320 * 192 * 3 // 4 * self.frames))
            (work / 'audio.pcm').write_bytes(self.audio)
        return subprocess.CompletedProcess(cmd, 0, b'')

    def invoke(self, args, expected):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = mac_check.main(args)
        message = out.getvalue()
        self.assertEqual(code, expected, message)
        self.assertNotIn(str(self.root), message)
        self.assertNotIn('private', message)
        self.assertEqual(list(self.root.iterdir()), [])
        return message

    def test_module_and_help_are_inert(self):
        with patch.object(sys, 'argv', ['mac_check', '--help']), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as done:
                runpy.run_path(mac_check.__file__, run_name='__main__')
        self.assertEqual(done.exception.code, 0)
        self.invoke(['private.mp4'], 2)
        self.invoke(['--a'], 2)
        self.host.assert_not_called()
        self.private.assert_not_called()
        self.run.assert_not_called()

    def test_wrong_host_stops_before_data_or_process(self):
        with patch.object(sys, 'platform', 'linux'):
            self.assertIn('macOS', self.invoke(['--ai'], 2))
        self.machine.return_value = 'x86_64'
        self.assertIn('arm64', self.invoke([], 2))
        self.private.assert_not_called()
        self.media.assert_not_called()
        self.run.assert_not_called()

    def test_version_banner_allows_preview_but_not_arbitrary_metadata(self):
        for version in ('1.5.0a1', '1.5.0b2', '1.5.0rc1', '1.5.0'):
            with self.subTest(version=version), patch.object(mac_check.metadata, 'version', return_value=version):
                self.assertTrue(self.invoke([], 0).startswith(f'Highlight Agent {version} · Python '))
        for bad in ('1.5.0a', '1.5.0a1\nprivate', '1.5.0a1+private', '1.5.0a1\x1b[0m', '1.5.0a１'):
            with self.subTest(bad=bad), patch.object(mac_check.metadata, 'version', return_value=bad):
                self.assertTrue(self.invoke([], 0).startswith('Highlight Agent 未知版本 · Python '))

    def test_verified_media_only_no_implicit_ai(self):
        text = self.invoke([], 0)
        self.assertIn('15.4', text)
        self.assertIn('arm64', text)
        self.media.assert_called_once_with(self.root)
        self.verified.assert_not_called()
        encode, decode = self.run.call_args_list
        for call in (encode, decode):
            self.assertEqual(Path(call.args[0][0]), self.bin / 'ffmpeg')
            self.assertNotIn('FFREPORT', call.kwargs['env'])
            self.assertEqual(call.kwargs['stdin'], subprocess.DEVNULL)
            self.assertGreater(call.kwargs['timeout'], 0)
            self.assertEqual(Path(call.kwargs['cwd']).parent, self.root)
        enc, dec = encode.args[0], decode.args[0]
        self.assertEqual(enc.count('lavfi'), 2)
        self.assertIn('h264_videotoolbox', enc)
        self.assertEqual(enc[enc.index('-allow_sw') + 1], '0')
        self.assertEqual(dec[dec.index('-hwaccel') + 1], 'videotoolbox')
        self.assertEqual(dec[dec.index('-hwaccel_output_format') + 1], 'videotoolbox_vld')
        self.assertIn('hwdownload,format=nv12', dec)
        self.assertIn('0:a:0', dec)

    def test_fail_closed_and_redact_errors(self):
        self.media.side_effect = media_tools.StartupError('private')
        self.assertIn('FFmpeg', self.invoke([], 1))
        self.run.assert_not_called()
        self.media.side_effect = lambda root: patch.dict(os.environ, PATH=str(self.bin))
        self.frames = 11
        self.assertIn('解码', self.invoke([], 1))
        self.frames = 12
        self.audio = bytes(48000)
        self.assertIn('解码', self.invoke([], 1))
        self.run.side_effect = subprocess.TimeoutExpired('private', 1)
        self.assertIn('超时', self.invoke([], 1))
        self.run.side_effect = subprocess.CalledProcessError(1, 'private')
        self.assertIn('编码', self.invoke([], 1))
        self.run.side_effect = KeyboardInterrupt
        self.assertIn('取消', self.invoke([], 130))

    def test_ai_managed_slot_isolated_and_budgeted(self):
        self.assertIn('8000000000', self.invoke(['--ai'], 0))
        self.verified.assert_called_once_with(self.home)
        cmd, kwargs = self.run.call_args.args[0], self.run.call_args.kwargs
        self.assertEqual(Path(cmd[0]), paths._wemm_at(self.home))
        self.assertEqual(cmd[1], '-IB')
        self.assertEqual(kwargs['env']['HIGHLIGHT_RUNTIME_ROOT'], str(self.root))
        self.assertEqual(kwargs['env']['PYTORCH_ENABLE_MPS_FALLBACK'], '0')
        self.assertNotIn('FFREPORT', kwargs['env'])
        self.status = 11
        self.assertIn('独占锁', self.invoke(['--ai'], 1))
        self.status = 0
        for reply in (b'', b'private', b'MPS1 0 0 0\n', b'MPS1 1 2 3\n', b'MPS1 4096 8192 1\n',
                      b'MPS1 1 2 11000000000\n', b'MPS1 1 10000000001 8000000000\n'):
            with self.subTest(reply=reply):
                self.reply = reply
                self.assertIn('MPS', self.invoke(['--ai'], 1))

    def test_never_start_external_or_unverified_worker(self):
        for key, value in [('HIGHLIGHT_WEMM_PYTHON', 'private'), ('HIGHLIGHT_PORTABLE', '1')]:
            with patch.dict(os.environ, {key: value}):
                self.invoke(['--ai'], 1)
        self.verified.assert_not_called()
        self.verified.side_effect = bootstrap.InstallError('verify')
        self.assertIn('bootstrap', self.invoke(['--ai'], 1))
        self.assertFalse(any('-IB' in c.args[0] for c in self.run.call_args_list))

    def test_worker_lease_before_torch_and_actual_math(self):
        trace = []
        native = runpy.run_path(str(Path(mac_check.__file__).with_name('agent') / 'native_runtime.py'))
        native['watch_parent'] = Mock()
        native['acquire_mps'] = Mock(side_effect=lambda *a, **kw: trace.append('lease') or 5)
        native['check_mps'] = Mock(wraps=native['check_mps'])
        psutil = Mock()
        psutil.virtual_memory.return_value.available = 16_000_000_000
        torch = Mock()
        torch.backends.mps.is_available.side_effect = lambda: trace.append('available') or True
        torch.mps.recommended_max_memory.return_value = 16_000_000_000
        torch.mps.set_per_process_memory_fraction.side_effect = lambda f: trace.append('configure')
        torch.mps.current_allocated_memory.return_value = 4096
        torch.mps.driver_allocated_memory.return_value = 8192
        torch.ones.return_value.device.type = 'mps'
        torch.ones.return_value.add.return_value.item.return_value = 2
        torch.mps.synchronize.side_effect = lambda: trace.append('sync')
        result = SimpleNamespace(device=SimpleNamespace(type='mps'), item=lambda: 13.0)
        tensor = Mock(device=SimpleNamespace(type='mps'))
        tensor.square.return_value.sum.return_value = result
        torch.tensor.return_value = tensor
        with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(self.root), PYTORCH_ENABLE_MPS_FALLBACK='0'), \
                patch.object(sys, 'flags', Mock(wraps=sys.flags, isolated=1, dont_write_bytecode=1)), \
                patch.dict(sys.modules, torch=torch, psutil=psutil), \
                patch.object(sys, 'addaudithook'), patch.object(runpy, 'run_path', return_value=native), \
                redirect_stdout(io.StringIO()) as out:
            with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='1'):
                self.assertNotEqual(mac_check._worker(123), 0)
            native['acquire_mps'].assert_not_called()
            self.assertEqual(mac_check._worker(123), 0)
            self.assertEqual(out.getvalue().encode(), self.reply)
            self.assertEqual(trace[0], 'lease')
            self.assertIn('available', trace)
            self.assertLess(trace.index('configure'), trace.index('sync'))
            native['acquire_mps'].assert_called_once_with(self.root, 123, timeout=10)
            torch.mps.set_per_process_memory_fraction.assert_called_once_with(0.5)
            native['check_mps'].assert_called_once_with(torch)
            torch.tensor.assert_called_once_with([2.0, 3.0], device='mps')
            psutil.virtual_memory.return_value.available = 0
            self.assertNotEqual(mac_check._worker(123), 0)
            psutil.virtual_memory.return_value.available = 16_000_000_000
            torch.mps.driver_allocated_memory.return_value = 10_000_000_000
            self.assertNotEqual(mac_check._worker(123), 0)
            torch.mps.driver_allocated_memory.return_value = 8192
            result.item = lambda: 0.0
            self.assertNotEqual(mac_check._worker(123), 0)
            result.item = lambda: 13.0
            result.device.type = 'cpu'
            self.assertNotEqual(mac_check._worker(123), 0)
            torch.backends.mps.is_available.side_effect = lambda: False
            result.device.type = 'mps'
            self.assertNotEqual(mac_check._worker(123), 0)
            self.assertEqual(out.getvalue().encode(), self.reply)
