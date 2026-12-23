"""Apple Silicon routing and worker guards; no real torch, weights or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SRC = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent'
# Allow running just the POSIX lease tests without any editor dependencies.
spec = importlib.util.spec_from_file_location('worker_native', SRC / 'native_runtime.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class ArmTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.enterContext(patch.object(platform, 'machine', return_value='arm64'))


class Devices(ArmTest):
    def setUp(self):
        from highlight_agent.agent import acceleration, model_devices, device_ui
        from highlight_agent.preprocessing import preprocess
        self.a, self.d, self.ui, self.p = acceleration, model_devices, device_ui, preprocess
        super().setUp()
        self.enterContext(patch.object(self.a, '_cache', None))
        self.enterContext(patch.object(self.a, '_default', 'auto'))
        self.query = self.enterContext(patch.object(self.a, '_query', return_value=json.dumps(
            {'SPDisplaysDataType': [{'_name': 'Apple M5', 'sppci_device_type': 'spdisplays_gpu'}]})))
        self.event = threading.Event()

    def test_single_key_no_torch_or_cuda(self):
        with patch.dict(sys.modules, {'torch': None}):
            media, = self.a.inventory(refresh=True)
            self.assertEqual(media.kind, 'videotoolbox')
            choices, kinds = self.ui.device_options()
            self.assertEqual([k for label, k in choices], ['auto', media.key, 'cpu'])
            self.assertIn('MPS', self.a.summary())
            self.assertNotIn('仅加速视频', self.ui._status(media.key, kinds, False))
            self.assertNotIn('AI 使用 CPU', self.ui._status('auto', kinds, False))
            (model, mask), cpu = self.d.model_devices(self.event)
            self.assertEqual((model.kind, model.index, model.name, model.key, mask),
                             ('mps', media.index, media.name, media.key, ''))
            self.assertEqual(self.a.cuda_mask(model), '')
            self.assertIn('MPS', model.label)
            self.assertEqual(cpu, (self.a._CPU, ''))
            with self.assertRaises(self.a.DeviceError):
                self.d.model_devices(self.event, cuda_only='legacy')
            pinned = threading.Event()
            self.a.bind(pinned, media.key)
            self.a.select('cpu')
            self.assertEqual(self.d.model_devices(pinned), ((model, ''),))
            self.assertEqual(self.a.candidates(pinned), (media,))
            self.query.return_value = ''
            with self.assertRaises(self.a.DeviceError):
                self.d.model_devices(pinned)

    def test_intel_and_forced_cpu(self):
        self.a.bind(self.event, 'cpu')
        self.assertEqual(self.d.model_devices(self.event), ((self.a._CPU, ''),))
        self.query.assert_not_called()
        with patch.object(platform, 'machine', return_value='x86_64'):
            self.assertEqual(self.d.model_devices(None), ((self.a._CPU, ''),))
            media, = self.a.inventory()
            self.a.select(media.key)
            with self.assertRaises(self.a.DeviceError):
                self.d.model_devices(None)

    def test_transnet_argv_mask_and_fallback(self):
        with patch.object(self.p, 'transnet_python', return_value=sys.executable), \
                patch.object(self.p.subprocess, 'Popen') as launch, \
                patch.object(self.p.T, 'probe_video', return_value={'fps': 25}):
            proc = launch.return_value.__enter__.return_value
            proc.communicate.return_value = ('[50]', '')
            proc.returncode = 0
            self.assertEqual(self.p.extract_transnet_cuts('video', cancel_event=self.event), [2.0])
            self.assertIn('MPS', self.a.report(self.event)['transnet'])
            call = launch.call_args
            self.assertIn('mps', call.args[0])
            self.assertEqual(call.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(call.kwargs['pass_fds'], ())
            proc.returncode = 20
            with self.assertRaises(self.a.DeviceError):
                self.p.extract_transnet_cuts('video', cancel_event=self.event)
            self.assertEqual(launch.call_count, 2)
        with patch.object(self.p, '_transnet_attempt', side_effect=[self.p._TransNetUnavailable(), []]) as attempt:
            self.p.extract_transnet_cuts('video', cancel_event=self.event)
            self.assertEqual(attempt.call_count, 2)
            self.assertIn('CPU', self.a.report(self.event)['transnet'])
            self.assertIn('MPS', self.a.report(self.event)['transnet'])

    def test_transnet_pinned_and_cancel(self):
        self.a.bind(self.event, self.a.inventory()[0].key)
        with patch.object(self.p, '_transnet_attempt', side_effect=self.p._TransNetUnavailable) as attempt:
            with self.assertRaises(self.a.DeviceError):
                self.p.extract_transnet_cuts('video', cancel_event=self.event)
            attempt.assert_called_once()
            self.event.set()
            with self.assertRaises(InterruptedError):
                self.p.extract_transnet_cuts('video', cancel_event=self.event)
            attempt.assert_called_once()

    def test_transnet_worker_holds_lease_before_torch(self):
        import runpy
        import io
        from contextlib import redirect_stdout, nullcontext
        original = runpy.run_path
        trace = []
        shared = {'watch_parent': lambda parent: trace.append('watch'),
                  'acquire_mps': Mock(side_effect=lambda root, parent: trace.append('lease') or 7),
                  'configure_mps': lambda torch: trace.append('probe'),
                  'check_mps': lambda torch: trace.append('check'), 'is_mps_error': native.is_mps_error}

        def load(path):
            return shared if Path(path).name == 'native_runtime.py' else original(path)

        torch, package = Mock(), Mock()
        torch.no_grad.return_value = nullcontext()
        model = package.TransNetV2.return_value.eval.return_value
        model.device = 'mps'
        model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type='mps'))]
        model.detect_scenes.return_value = []
        argv = [self.p.__file__, str(os.getpid()), '-1', 'mps', 'input', '0.5']
        with patch.dict(sys.modules, torch=torch, transnetv2_pytorch=package), \
                patch.object(runpy, 'run_path', side_effect=load), patch.object(sys, 'argv', argv), \
                patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(SRC), CUDA_VISIBLE_DEVICES=''), \
                patch.object(sys, 'flags', Mock(wraps=sys.flags, isolated=1, dont_write_bytecode=1)), \
                redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as result:
                original(argv[0], run_name='__main__')
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(json.loads(out.getvalue()), [])
            shared['acquire_mps'].assert_called_once_with(SRC, os.getpid())
            self.assertEqual(trace, ['watch', 'lease', 'probe', 'check', 'check'])
            shared['acquire_mps'].side_effect = PermissionError()
            with self.assertRaises(SystemExit) as result:
                original(argv[0], run_name='__main__')
            self.assertEqual(result.exception.code, 20)
            package.TransNetV2.assert_called_once_with(device='mps')

    def test_transnet_import_restores_fallback_policy_on_error(self):
        import builtins
        import warnings
        original = builtins.__import__
        key = 'PYTORCH_ENABLE_MPS_FALLBACK'

        def importer(name, *args, **kwargs):
            if name == 'transnetv2_pytorch':
                os.environ[key] = '1'
                warnings.filterwarnings('ignore', message='MPS backend')
                raise ImportError('simulated module error')
            return original(name, *args, **kwargs)

        with patch.dict(sys.modules, torch=Mock()), patch.dict(os.environ, {key: '0'}), \
                patch.object(builtins, '__import__', importer), warnings.catch_warnings():
            before = warnings.filters.copy()
            with self.assertRaises(ImportError):
                self.p._transnet_frames('input', .5, mps={'configure_mps': Mock()})
            self.assertEqual(os.environ[key], '0')
            self.assertEqual(warnings.filters, before)

    def test_transnet_explicit_device(self):
        torch, package = Mock(), Mock()
        model = package.TransNetV2.return_value
        model.eval.return_value = model
        model.device = 'cpu'
        model.parameters.side_effect = lambda: [SimpleNamespace(device=SimpleNamespace(type=model.device))]
        model.detect_scenes.return_value = [{'start_frame': 0}, {'start_frame': 5}]
        from contextlib import nullcontext
        torch.no_grad.return_value = nullcontext()
        with patch.dict(sys.modules, {'torch': torch, 'transnetv2_pytorch': package}):
            self.assertEqual(self.p._transnet_frames('input', .5), [5])
            package.TransNetV2.assert_called_once_with(device='cpu')
            torch.mps.synchronize.assert_not_called()
            model.device = 'mps'
            runtime = {'configure_mps': Mock(), 'check_mps': Mock(), 'is_mps_error': native.is_mps_error}
            self.assertEqual(self.p._transnet_frames('input', .5, mps=runtime), [5])
            package.TransNetV2.assert_called_with(device='mps')
            runtime['configure_mps'].assert_called_once_with(torch)
            runtime['check_mps'].assert_called_with(torch)
            model.detect_scenes.side_effect = ValueError('input')
            with self.assertRaises(ValueError):
                self.p._transnet_frames('input', .5, mps=runtime)

    def test_preprocess_ffmpeg_snapshot(self):
        def run(cmd, *, cancel_event):
            self.assertIs(cancel_event, self.event)
            self.assertEqual(cmd[cmd.index('-hwaccel') + 1], 'none')
            if '-filter_complex' in cmd:
                Path(cmd[-1]).touch()
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        self.a.bind(self.event, 'cpu')
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.p.T, '_run', side_effect=run) as calls, \
                patch.object(self.p.T, 'probe_video', return_value=dict(duration=5, has_audio=True)):
            self.p.preprocess_video('video', tmp, strategy='scene_cut', use_blur=False,
                                    merge_encoder='none', cancel_event=self.event)
            self.assertEqual(calls.call_count, 4)


class Budget(ArmTest):
    def setUp(self):
        super().setUp()
        self.ram = SimpleNamespace(total=24 << 30, available=16 << 30)
        self.enterContext(patch.dict(sys.modules, psutil=SimpleNamespace(virtual_memory=lambda: self.ram)))
        self.enterContext(patch.object(native, '_mps_limit', 0))
        self.torch = Mock()
        self.torch.backends.mps.is_available.return_value = True
        self.mps = self.torch.mps
        self.mps.recommended_max_memory.return_value = 18 << 30
        self.mps.current_allocated_memory.return_value = 4
        self.mps.driver_allocated_memory.return_value = 2048
        value = self.torch.ones.return_value
        value.device.type = 'mps'
        value.add.return_value.item.return_value = 2

    def test_fraction_tensor_and_monitors(self):
        native.configure_mps(self.torch)
        self.assertEqual(self.torch.ones.call_args.kwargs['device'], 'mps')
        self.mps.synchronize.assert_called()
        stats = native.check_mps(self.torch)
        self.assertEqual(stats['mps_allocated_bytes'], 4)
        self.assertEqual(stats['mps_driver_bytes'], 2048)
        limit = stats['mps_limit_bytes']
        self.assertIs(type(limit), int)
        self.assertGreater(limit, 10**10)
        self.mps.set_per_process_memory_fraction.assert_called_once_with(limit / (18 << 30))
        for allocated, driver in [(0, 2), (-1, 2), (2, 1), (True, 2), (1, True), (1, 1 << 64),
                                  (1, float('inf')), (float('nan'), 2), (None, 1)]:
            with self.subTest(allocated=allocated, driver=driver), \
                    patch.object(self.mps, 'current_allocated_memory', return_value=allocated), \
                    patch.object(self.mps, 'driver_allocated_memory', return_value=driver), \
                    self.assertRaises(native.MpsUnavailable):
                native.check_mps(self.torch)
        self.ram.available = 5 << 30  # Don't subtract already resident allocations a second time.
        self.assertEqual(native.check_mps(self.torch)['mps_limit_bytes'], limit)
        self.ram.available = 4 << 30
        with self.assertRaises(native.MpsMemoryError):
            native.check_mps(self.torch)

    def test_dynamic_limit_and_driver_guard(self):
        for wemm in (False, True):
            for total, recommended, available, expected in [
                    (8 << 30, 6 << 30, 6 << 30, 3_817_748_707),
                    (24 << 30, 18 << 30, 16 << 30, 11_453_246_122),
                    (24 << 30, 10_500_000_003, 16 << 30, 8_400_000_002),
                    (24 << 30, 18 << 30, (4 << 30) + 7_875_000_000, 7_000_000_000),
                    (256 << 30, 192 << 30, 220 << 30, 164_926_744_166)]:
                self.ram.total, self.ram.available = total, available
                self.mps.recommended_max_memory.return_value = recommended
                stats = native.configure_mps(self.torch, wemm=wemm)
                self.assertEqual(stats['mps_limit_bytes'], expected)
                self.mps.set_per_process_memory_fraction.assert_called_with(expected / recommended)
                guard = expected * 9 // 8
                self.assertLessEqual(guard, available - (2 if total == 8 << 30 else 4) * (1 << 30))
                self.assertLessEqual(guard, recommended * 9 // 10)
                self.mps.current_allocated_memory.return_value = expected - 1
                self.mps.driver_allocated_memory.return_value = guard - 1
                native.check_mps(self.torch)
                self.mps.driver_allocated_memory.return_value = guard
                with self.assertRaises(native.MpsMemoryError):
                    native.check_mps(self.torch)
                self.mps.driver_allocated_memory.return_value = guard - 1
                self.mps.current_allocated_memory.return_value = expected
                with self.assertRaises(native.MpsMemoryError):
                    native.check_mps(self.torch)
                self.mps.current_allocated_memory.return_value = 4
                self.mps.driver_allocated_memory.return_value = 2048

    def test_invalid_counters_never_set_unlimited_fraction(self):
        for wemm in (False, True):
            invalid = (float('inf'), float('nan'), 12e9, True, None, 0, -1, 1 << 64)
            for value in (*invalid, self.ram.total + 1):
                with self.subTest(wemm=wemm, recommended=value), \
                        patch.object(self.mps, 'recommended_max_memory', return_value=value), \
                        self.assertRaises(native.MpsUnavailable):
                    native.configure_mps(self.torch, wemm=wemm)
            for field, extra in [('available', self.ram.total + 1), ('total', self.ram.available - 1)]:
                for value in (*invalid, extra):
                    with self.subTest(wemm=wemm, field=field, value=value), patch.object(self.ram, field, value), \
                            self.assertRaises(native.MpsUnavailable):
                        native.configure_mps(self.torch, wemm=wemm)
        self.mps.set_per_process_memory_fraction.assert_not_called()
        self.torch.ones.assert_not_called()

    def test_parent_checks_physical_capacity_and_exact_threshold(self):
        with patch.object(native, '_mps_physical_bytes', return_value=8 << 30) as total:
            maximum = (6 << 30) * 8 // 9
            self.assertTrue(native.valid_mps_usage(1, 2, maximum))
            self.assertFalse(native.valid_mps_usage(1, 2, maximum + 1))
            self.assertFalse(native.valid_mps_usage(1, 2, maximum, wemm=True))
            total.side_effect = OSError()
            self.assertFalse(native.valid_mps_usage(1, 2, maximum))

    def test_low_ram_before_probe_and_failed_reconfigure(self):
        self.ram.available = (4 << 30) + (9 << 27)
        self.assertEqual(native.configure_mps(self.torch)['mps_limit_bytes'], 1 << 30)
        self.ram.available -= 1
        with self.assertRaises(native.MpsMemoryError):
            native.configure_mps(self.torch)
        self.mps.set_per_process_memory_fraction.assert_called_once()
        with self.assertRaises(native.MpsUnavailable):
            native.check_mps(self.torch)

    def test_no_probe_on_intel_or_low_memory(self):
        with patch.object(platform, 'machine', return_value='x86_64'), self.assertRaises(native.MpsUnavailable):
            native.configure_mps(self.torch)
        self.torch.backends.mps.is_available.assert_not_called()
        self.ram.available = 100
        with self.assertRaises(native.MpsUnavailable):
            native.configure_mps(self.torch)
        self.ram.available = 16 << 30
        self.torch.backends.mps.is_available.return_value = False
        with self.assertRaises(native.MpsUnavailable):
            native.configure_mps(self.torch)
        self.torch.ones.assert_not_called()

    def test_failure_classes(self):
        for error in (RuntimeError('MPS backend out of memory (MPS allocated: 1 GB)'),
                      NotImplementedError("The operator 'aten::abc' is not currently implemented for the MPS device."),
                      native.MpsUnavailable()):
            self.assertTrue(native.is_mps_error(error))
        for error in (InterruptedError(), TimeoutError(), ValueError('MPS backend out of memory'),
                      RuntimeError('MPS GPU lock failed'), RuntimeError('MPS manifest mismatch'),
                      RuntimeError('out of memory'), RuntimeError('CUDA out of memory'),
                      RuntimeError('invalid input shape for mps'), FileNotFoundError()):
            self.assertFalse(native.is_mps_error(error))


@unittest.skipUnless(os.name == 'posix', 'POSIX file descriptors')
class Lease(ArmTest):
    def setUp(self):
        super().setUp()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(native, '_MPS_TMP', self.path))
        self.pid = os.getppid()
        if stat.S_IMODE(self.path.stat().st_mode) & 0o022:
            with self.assertRaises(RuntimeError):
                native.acquire_mps(self.path, self.pid)
            self.skipTest('Temporary directory lacks POSIX permission bits')

    def test_cross_process_timeout_then_exit(self):
        # An independent interpreter, not a second handle inherited through fork.
        script = '''
import importlib.util, os, platform, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('worker', sys.argv[1])
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
sys.platform = 'darwin'
platform.machine = lambda: 'arm64'
native._MPS_TMP = Path(sys.argv[2])
try:
    native.acquire_mps(native._MPS_TMP / 'other', os.getppid(), timeout=.03)
except TimeoutError:
    sys.exit(23)
'''
        cmd = [sys.executable, '-IB', '-c', script, native.__file__, str(self.path)]
        fd = native.acquire_mps(self.path, self.pid)
        try:
            self.assertEqual(subprocess.run(cmd, timeout=5).returncode, 23)
        finally:
            os.close(fd)
        self.assertEqual(subprocess.run(cmd, timeout=5).returncode, 0)
        os.close(native.acquire_mps(self.path, self.pid, timeout=.1))

    def test_share_across_roots_and_close_on_exit(self):
        fd = native.acquire_mps(self.path, self.pid)
        try:
            self.assertFalse(os.get_inheritable(fd))
            with self.assertRaises(TimeoutError):
                native.acquire_mps(self.path / 'other', self.pid, timeout=.01)
        finally:
            os.close(fd)
        os.close(native.acquire_mps(self.path, self.pid))

    def test_reject_owner_and_path_and_symlink(self):
        for root, pid in [(Path('relative'), self.pid), (self.path, os.getpid()),
                          (self.path / '..', self.pid)]:
            with self.assertRaises((ValueError, RuntimeError)):
                native.acquire_mps(root, pid)
        os.close(native.acquire_mps(self.path, self.pid))
        lock, = self.path.iterdir()
        lock.unlink()
        target = self.path / 'avoid'
        lock.symlink_to(target)
        with self.assertRaises((OSError, RuntimeError)) as caught:
            native.acquire_mps(self.path, self.pid)
        self.assertFalse(native.is_mps_error(caught.exception))
        self.assertFalse(target.exists())