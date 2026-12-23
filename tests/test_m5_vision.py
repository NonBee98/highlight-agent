"""ViCLIP Apple Silicon protocol. Synthetic pixels and tensor doubles only."""
from contextlib import nullcontext
import io
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from highlight_agent.agent import acceleration as accel, model_devices, native_runtime
from highlight_agent.agent import viclip_runtime as vi, viclip_worker as worker


_MPS = accel.Device(accel._key('videotoolbox', 'Apple'), 'Apple', 'mps', 0)
_AUTO = ((_MPS, ''), (accel._CPU, ''))
_USAGE = dict(mps_allocated_bytes=400_000_000, mps_driver_bytes=600_000_000, mps_limit_bytes=6_000_000_000)
_PIXELS = np.zeros((8, 224, 224, 3), np.uint8)
_VECTOR = np.eye(1, 512, dtype='<f4')


def _packet(seq=1, pid=42, tag=b'MPS-F32\x01', usage=_USAGE, vector=_VECTOR):
    return struct.pack('<Q8sQQQQ', pid, tag, seq, *usage.values()) + vector.tobytes()


class VisionProtocol(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / 'sample'
        self.source.touch()
        self.clips = [dict(start=i, end=i + 1) for i in range(3)]
        self.cancel = Event()
        accel.bind(self.cancel, 'auto')
        self.enterContext(patch.object(native_runtime, '_mps_physical_bytes', return_value=256 << 30))
        self.enterContext(patch.object(platform, 'machine', return_value='ARM64'))
        self.enterContext(patch.multiple(vi, sys=NS(platform='darwin'), _ROOT=str(self.root), _PYTHON=self.source,
                                         _samples=lambda *args: iter(enumerate([_PIXELS] * 3)),
                                         _lease=Mock(side_effect=AssertionError)))
        self.devices = self.enterContext(patch.object(vi, 'model_devices', return_value=_AUTO))
        self.launch = self.enterContext(patch.object(vi.subprocess, 'Popen', side_effect=AssertionError))

    def run_vision(self):
        return vi.extract_centers(self.source, self.clips, indices=[2, 0], cancel_event=self.cancel)

    @staticmethod
    def process(data=b'', code=0):
        proc = Mock(pid=42, stdin=io.BytesIO(), stdout=io.BytesIO(data), returncode=code)
        proc.poll.return_value = code
        return nullcontext(proc)

    def test_mps_argv_mask_batch_order_and_report(self):
        self.launch.side_effect = [self.process(_packet() + _packet(2, vector=np.roll(_VECTOR, 2)))]
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='1', PYTORCH_MPS_HIGH_WATERMARK_RATIO='0'):
            vectors = self.run_vision()
        self.assertEqual(vectors.argmax(axis=1).tolist(), [2, 0])
        cmd, env = self.launch.call_args.args[0], self.launch.call_args.kwargs['env']
        self.assertEqual(cmd[-1], 'mps')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        self.assertNotIn('PYTORCH_MPS_HIGH_WATERMARK_RATIO', env)
        self.assertNotEqual(env.get('PYTORCH_ENABLE_MPS_FALLBACK'), '1')
        self.assertEqual(vi.last_stats(), dict(device='mps', pid=42, dtype='float32', batch=1,
                                              clips=2, sampled=3, returned=2, **_USAGE))
        self.assertIn('MPS', accel.report(self.cancel)['viclip'])

    def test_mps_large_budget_and_in_range_drift(self):
        large = dict(_USAGE, mps_driver_bytes=130 << 30, mps_limit_bytes=128 << 30)
        self.launch.side_effect = [self.process(_packet(usage=large) + _packet(2, usage=large)),
                                   self.process(_packet() + _packet(2, usage=large))]
        self.run_vision()
        self.assertEqual(vi.last_stats()['mps_limit_bytes'], 128 << 30)
        with self.assertRaisesRegex(accel.DeviceError, '内存上限发生变化'):
            self.run_vision()
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(vi.last_stats(), {})

    def test_mps_hardware_error_only_retries_in_auto(self):
        cpu = struct.pack('<QQQ', 42, 0, 0) + np.eye(3, 512, dtype='<f4').tobytes()
        self.launch.side_effect = [self.process(_packet(), 26), self.process(cpu)]
        result = self.run_vision()
        self.assertEqual([c.args[0][-1] for c in self.launch.call_args_list], ['mps', 'cpu'])
        self.assertEqual(result.argmax(axis=1).tolist(), [2, 0])
        self.assertIn('MPS', vi.last_stats()['fallback'])
        self.assertEqual(vi.last_stats()['device'], 'cpu')
        self.assertIn('MPS', accel.report(self.cancel)['viclip'])
        self.cancel = Event()
        with patch.object(accel, 'inventory', return_value=(_MPS,)):
            accel.bind(self.cancel, _MPS.key)
        self.devices.return_value = _AUTO[:1]
        self.launch.side_effect = [self.process(code=26)]
        with self.assertRaisesRegex(accel.DeviceError, 'MPS.*统一内存'):
            self.run_vision()
        self.assertEqual(self.launch.call_count, 3)
        self.assertEqual(vi.last_stats(), {})
        self.assertFalse(accel.report(self.cancel))

    def test_no_retry_for_corrupt_data_untrusted_exit_or_changed_receipt(self):
        cases = [(_packet(pid=43), 26), (_packet(tag=b'CPU-F32'), 26), (_packet()[:10], 26),
                 (_packet() + _packet(), 0), (_packet() + _packet(2, pid=43), 0),
                 (_packet() + _packet(2, usage=dict(_USAGE, mps_limit_bytes=800_000_000)), 0),
                 (_packet() + _packet(2) + b'x', 0), (_packet() + _packet(2), 26),
                 (_packet(vector=_VECTOR * np.nan), 0), (_packet(vector=2 * _VECTOR), 0)]
        cases.extend((b'', code) for code in (20, 21, 22, 23, 24, 25, -9))
        for key, value in [('mps_allocated_bytes', 0), ('mps_driver_bytes', 1),
                           ('mps_driver_bytes', _USAGE['mps_limit_bytes'] * 9 // 8),
                           ('mps_limit_bytes', (1 << 64) - 1), ('mps_limit_bytes', 256 << 30),
                           ('mps_limit_bytes', 400_000_000)]:
            cases.append((_packet(usage=dict(_USAGE, **{key: value})), 26))
        for index, (data, code) in enumerate(cases):
            with self.subTest(index=index):
                self.launch.reset_mock()
                self.launch.side_effect = [self.process(data, code)]
                with self.assertRaises(accel.DeviceError):
                    self.run_vision()
                self.assertEqual(self.launch.call_count, 1)
                self.assertEqual(vi.last_stats(), {})
                self.assertFalse(accel.report(self.cancel))

    def test_no_retry_for_cancel_or_input_error(self):
        def cancel(*args, **kwargs):
            self.cancel.set()
            raise vi._GPUUnavailable
        with patch.object(vi, '_run', side_effect=cancel) as run, self.assertRaises(InterruptedError):
            self.run_vision()
        self.assertEqual(run.call_count, 1)
        self.cancel.clear()
        with patch.object(vi, '_samples', side_effect=ValueError('ViCLIP 切片时间异常')), \
                self.assertRaisesRegex(accel.DeviceError, '切片时间异常'):
            self.launch.side_effect = [self.process(code=26)]
            self.run_vision()
        self.assertEqual(self.launch.call_count, 1)

    def test_prefetched_bad_frame_must_not_be_lost_on_mps_failure(self):
        failed = Event()

        def samples(*args):
            yield 0, _PIXELS
            failed.set()
            raise ValueError('ViCLIP 帧损坏')

        def launch(*args, **kwargs):
            self.assertTrue(failed.wait(2))
            return self.process(code=26)

        self.launch.side_effect = launch
        with patch.object(vi, '_samples', samples), self.assertRaisesRegex(accel.DeviceError, '帧损坏'):
            self.run_vision()
        self.assertEqual(self.launch.call_count, 1)

    def test_device_route_cannot_spoof_cuda_or_intel(self):
        for arch, mask in [('x86_64', ''), ('arm64', 'GPU-12345678-0000-0000-0000-000000000001')]:
            self.devices.return_value = ((_MPS, mask),)
            with patch.object(platform, 'machine', return_value=arch), self.assertRaises(accel.DeviceError):
                self.run_vision()
        self.launch.assert_not_called()

    def test_real_model_device_route_and_adjacent_merge(self):
        from highlight_agent.preprocessing import preprocess as prep, shot_features

        def render(*args):
            Path(args[-1]).write_bytes(bytes(prep._RAW_FRAME_BYTES))

        def merge(target):
            return prep._render_and_merge('unused', str(self.source), [], False,
                [dict(row, idx=i) for i, row in enumerate(self.clips, 1)], [], .5, 0, report=Mock(),
                merge_encoder='viclip', target_clips=target, cancel_event=self.cancel)

        card = accel.Device(_MPS.key, _MPS.name, 'videotoolbox', _MPS.index)
        features = [np.ones((1, 2), dtype=np.float32)] * 3
        with patch.object(accel, 'sys', vi.sys), patch.object(accel, 'inventory', return_value=(card,)), \
                patch.object(vi, 'model_devices', model_devices.model_devices), \
                patch.object(prep, '_render_cleaned', render), patch.object(shot_features, 'extract', return_value=features):
            self.assertEqual(vi.model_devices(self.cancel), _AUTO)
            for target in (0, 1):
                self.launch.side_effect = [self.process(_packet() + _packet(2) + _packet(3))]
                _, final, stats, _ = merge(target)
                self.assertEqual(len(final), 1)
                self.assertTrue(stats['visual'])
                self.assertEqual(stats['encoder'], 'viclip')
                self.assertEqual(vi.last_stats()['device'], 'mps')
            self.cancel = Event()
            accel.bind(self.cancel, card.key)
            self.launch.side_effect = [self.process(code=26)]
            with self.assertRaisesRegex(accel.DeviceError, 'MPS'):
                merge(1)
            self.assertFalse(vi.last_stats())
            self.cancel = Event()
            accel.bind(self.cancel, 'cpu')
            self.launch.side_effect = [self.process(struct.pack('<QQQ', 42, 0, 0) + _VECTOR.tobytes() * 3)]
            merge(0)
            self.assertEqual(self.launch.call_args.args[0][-1], 'cpu')
            self.assertEqual(accel.report(self.cancel)['viclip'], 'CPU')


class MpsUnavailable(RuntimeError):
    pass


class VisionWorker(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.events = []
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0'))
        self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.stream = io.BytesIO()
        self.system = NS(platform='darwin', flags=NS(isolated=True, dont_write_bytecode=True),
                         argv=['worker', '345', 'mps'], addaudithook=Mock(),
                         stdin=NS(buffer=io.BytesIO(b'\x01' + _PIXELS.tobytes())))
        self.native = dict(watch_parent=lambda pid: self.events.append('watch'),
                           _seatbelt=lambda: self.events.append('sandbox'),
                           acquire_mps=lambda root, pid, timeout=600: self.events.append((root, pid, timeout)) or 17,
                           available_ram=lambda: 5_000_000_000, MpsUnavailable=MpsUnavailable,
                           configure_mps=lambda t: self.events.append('configure'),
                           check_mps=lambda t: self.events.append('check') or _USAGE,
                           is_mps_error=lambda exc: isinstance(exc, MpsUnavailable))
        self.tensor = NS(dtype='float32', device=NS(type='mps'))
        self.torch = NS(float32='float32', tensor=Mock(return_value=self.tensor), inference_mode=nullcontext,
                        mps=NS(synchronize=lambda: self.events.append('sync')))
        self.enterContext(patch.dict(sys.modules, torch=self.torch))
        self.model = Mock()
        self.model.to.side_effect = lambda *a, **kw: self.events.append('to') or self.model
        self.model.parameters.return_value = [self.tensor]
        self.model.buffers.return_value = []
        self.load = Mock(side_effect=lambda *a: self.events.append('load') or self.model)
        self.real_encode = worker._encode
        self.encode = Mock(side_effect=lambda *a: self.events.append('encode') or _VECTOR)
        self.enterContext(patch.object(worker, '_native_lease', None, create=True))
        self.enterContext(patch.multiple(worker, _ROOT=str(self.root), sys=self.system,
            os=NS(environ=os.environ, dup=Mock(), dup2=Mock(), fdopen=lambda *a: nullcontext(self.stream), getpid=lambda: 42),
            runpy=NS(run_path=lambda name: self.native), _native_snapshot=Mock(return_value=b'verified'),
            _load=self.load, _encode=self.encode))

    def test_lease_before_torch_mps_and_exact_receipt(self):
        self.assertEqual(worker._native_main(), 0)
        self.assertEqual(worker._native_lease, 17)
        self.assertLess(self.events.index('sandbox'), self.events.index('load'))
        self.assertLess(self.events.index((self.root, 345, 600)), self.events.index('load'))
        self.assertLess(self.events.index('configure'), self.events.index('to'))
        self.assertGreaterEqual(self.events.count('check'), 2)
        self.assertLess(self.events.index('encode'), self.events.index('sync'))
        self.model.to.assert_called_once_with(device='mps', dtype='float32')
        self.assertEqual(self.encode.call_args.args[2], 'mps')
        self.assertEqual([c.kwargs['device'] for c in self.torch.tensor.call_args_list], ['mps', 'mps'])
        self.assertEqual(self.stream.getvalue(), _packet())

    def test_shared_budget_and_probe_without_hardware(self):
        self.native.update(configure_mps=native_runtime.configure_mps, check_mps=native_runtime.check_mps,
                           is_mps_error=native_runtime.is_mps_error, MpsUnavailable=native_runtime.MpsUnavailable)
        self.torch.backends = NS(mps=NS(is_available=Mock(return_value=True)))
        self.torch.mps = Mock(recommended_max_memory=Mock(return_value=10_000_000_000),
                              current_allocated_memory=Mock(return_value=_USAGE['mps_allocated_bytes']),
                              driver_allocated_memory=Mock(return_value=_USAGE['mps_driver_bytes']))
        self.torch.ones = Mock(return_value=NS(device=self.tensor.device, add=lambda n: NS(item=lambda: 1 + n)))
        ram = NS(total=24 << 30, available=16_000_000_000)
        with patch.multiple(native_runtime, sys=self.system, _mps_limit=0), \
                patch.dict(sys.modules, psutil=NS(virtual_memory=lambda: ram)):
            self.assertEqual(worker._native_main(), 0)
            self.assertEqual(self.stream.getvalue(), _packet(usage=dict(_USAGE, mps_limit_bytes=8_000_000_000)))
            self.torch.mps.set_per_process_memory_fraction.assert_called_once_with(.8)
            ram.available = 4 << 30
            self.assertEqual(worker._native_main(), 26)
            ram.available = 16_000_000_000
            self.torch.backends.mps.is_available.return_value = False
            self.assertEqual(worker._native_main(), 26)

    def test_arm_cpu_skips_mps_probe_and_lock(self):
        self.system.argv[-1] = 'cpu'
        self.assertEqual(worker._native_main(), 0)
        self.assertEqual(self.events, ['watch', 'sandbox', 'load', 'to', 'encode'])
        self.model.to.assert_called_once_with('cpu')
        self.assertEqual(self.stream.getvalue(), struct.pack('<QQQ', 42, 0, 0) + _VECTOR.tobytes())

    def test_bad_arch_mask_or_implicit_cpu_fallback_rejected_before_lock(self):
        for arch, mask, fallback in [('x86_64', '', '0'), ('arm64', 'mps', '0'), ('arm64', '', '1')]:
            with patch.object(platform, 'machine', return_value=arch), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask, PYTORCH_ENABLE_MPS_FALLBACK=fallback):
                self.assertEqual(worker._native_main(), 20)
        self.assertFalse(self.events)

    def test_hardware_failure_not_confused_with_load_or_isolation(self):
        self.native['configure_mps'] = Mock(side_effect=MpsUnavailable())
        self.assertEqual(worker._native_main(), 26)
        self.native['configure_mps'] = Mock()
        self.encode.side_effect = MpsUnavailable()
        self.assertEqual(worker._native_main(), 26)
        self.load.side_effect = MpsUnavailable()
        self.assertEqual(worker._native_main(), 23)
        worker._native_snapshot.side_effect = ValueError()
        self.assertEqual(worker._native_main(), 22)
        self.native['acquire_mps'] = Mock(side_effect=PermissionError())
        self.assertEqual(worker._native_main(), 20)
        self.assertFalse(self.stream.getvalue())

    def test_no_receipt_for_cpu_model_or_malformed_batch(self):
        self.tensor.device.type = 'cpu'
        self.assertEqual(worker._native_main(), 24)
        self.tensor.device.type = 'mps'
        self.system.stdin.buffer = io.BytesIO(b'\x02' + _PIXELS.tobytes() * 2)
        self.assertEqual(worker._native_main(), 24)
        self.assertFalse(self.stream.getvalue())
        self.encode.assert_not_called()

    def test_inputs_on_mps_and_features_checked_before_cast(self):
        x = MagicMock(device=NS(type='mps'), dtype='float32')
        for name in ('to', 'float', 'div_', 'sub_', 'permute', 'contiguous'):
            getattr(x, name).return_value = x
        features = MagicMock(device=NS(type='mps'), dtype='float32')
        features.shape = (1, 512)
        features.float.return_value = features
        features.__truediv__.return_value.cpu.return_value.numpy.return_value = _VECTOR
        self.model.return_value = features
        self.torch.from_numpy = Mock(return_value=x)
        self.torch.linalg = NS(vector_norm=Mock(return_value=np.ones((1, 1))))
        self.torch.isfinite = np.isfinite
        result = self.real_encode(self.model, _PIXELS[None], 'mps', self.tensor, self.tensor)
        self.assertTrue(np.array_equal(result, _VECTOR))
        x.to.assert_called_once_with('mps')
        x.permute.assert_called_once_with(0, 4, 1, 2, 3)
        self.model.assert_called_once_with(x)
        for tensor, attribute, wrong in [(features, 'dtype', 'float16'), (features.device, 'type', 'cpu'),
                                         (x.device, 'type', 'cpu')]:
            with patch.object(tensor, attribute, wrong), self.assertRaises(ValueError):
                self.real_encode(self.model, _PIXELS[None], 'mps', self.tensor, self.tensor)

    def test_only_recognised_mps_failures_are_retryable(self):
        self.native['is_mps_error'] = lambda exc: isinstance(exc, NotImplementedError)
        for error, expected in [(NotImplementedError(), 26), (RuntimeError(), 24),
                                (ValueError(), 24), (FloatingPointError(), 24)]:
            self.system.stdin.buffer.seek(0)
            self.encode.side_effect = error
            self.assertEqual(worker._native_main(), expected)
        self.native['acquire_mps'] = Mock(side_effect=TimeoutError())
        self.assertEqual(worker._native_main(), 26)
        self.assertFalse(self.stream.getvalue())


class VisionPipe(unittest.TestCase):
    def test_isolated_worker_framing_without_torch(self):
        # Real stdin/stdout, including redirecting stray library output away from the protocol.
        child = '''
import importlib.util, os, sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
import numpy as np
spec = importlib.util.spec_from_file_location('worker', sys.argv.pop(1))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
assert 'torch' not in sys.modules
w.sys = NS(platform='darwin', argv=sys.argv, flags=sys.flags, stdin=sys.stdin, addaudithook=sys.addaudithook)
w.platform = NS(machine=lambda: 'arm64')
t = NS(device=NS(type='mps'), dtype='fp32')
sys.modules['torch'] = NS(float32='fp32', inference_mode=nullcontext, tensor=lambda *a, **kw: t,
                          mps=NS(synchronize=lambda: None))
w.runpy = NS(run_path=lambda p: dict(watch_parent=lambda p: None, _seatbelt=lambda: None,
    acquire_mps=lambda *a, **kw: 17, configure_mps=lambda t: None, available_ram=lambda: 5_000_000_000,
    check_mps=lambda t: USAGE))
w._native_snapshot = lambda: b'checked'
w._load = lambda *a: NS(parameters=lambda: [t], buffers=lambda: [], to=lambda **kw: print('noise', flush=True))
w._encode = lambda *a: np.eye(1, 512, dtype='<f4')
sys.exit(w._main())
'''
        with tempfile.TemporaryDirectory() as root, patch.object(vi, '_ROOT', root):
            env = vi._environment(root, '')
            request = b'\x01' + _PIXELS.tobytes()
            out = subprocess.run([sys.executable, '-IB', '-c', 'USAGE = ' + repr(_USAGE) + '\n' + child,
                                  str(vi._WORKER), str(os.getpid()), 'mps'], cwd=root, env=env,
                                 input=request * 2, capture_output=True, timeout=15, check=True)
        pid, = struct.unpack_from('<Q', out.stdout)
        self.assertGreater(pid, 0)
        self.assertEqual(out.stdout, _packet(pid=pid) + _packet(2, pid=pid))
        self.assertIn(b'noise', out.stderr)
