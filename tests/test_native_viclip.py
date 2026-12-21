"""ViCLIP transport, isolation and checkpoint contract. No real torch, GPU or model."""
from contextlib import nullcontext
import hashlib
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent.agent import acceleration as accel
from highlight_agent.agent import native_runtime, viclip_runtime as runtime, viclip_worker as worker


_UUID = 'GPU-12345678-0000-0000-0000-000000000001'
_CARD = accel.Device(accel._key('cuda', _UUID), 'Test', 'cuda', 1, _UUID)


# Run the real isolated worker protocol against a tiny stand-in encoder. Do not
# patch globals in the parent, start a service, import torch or probe hardware.
_CHILD = '''
import importlib.util, os, sys
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
spec = importlib.util.spec_from_file_location('worker', WORKER)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert 'PYTHONPATH' not in os.environ
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert str(w._MODEL) not in sys.path
sys.modules['torch'] = SimpleNamespace(inference_mode=nullcontext, tensor=lambda *a, **kw: None)
model = SimpleNamespace(to=lambda device: None)

def encode(model, pixels, device, mean, std):
    assert device == 'cpu' and pixels.shape[1:] == (8, 224, 224, 3)
    assert np.all(pixels == pixels[:, :1, :1, :1, :1])
    return np.eye(512, dtype='<f4')[pixels[:, 0, 0, 0, 0]]

w._encode = encode
if len(sys.argv) == 4:  # original Linux memfd protocol
    w._serve(model, int(sys.argv[2]), False, sys.stdout.buffer)
else:
    w.sys = SimpleNamespace(platform='darwin', flags=sys.flags, argv=sys.argv,
                            stdin=sys.stdin, addaudithook=sys.addaudithook)
    w.runpy = SimpleNamespace(run_path=lambda path: dict(
        watch_parent=lambda pid: int(pid), available_ram=lambda: 4_000_000_000, _seatbelt=lambda: None))
    w._native_snapshot = lambda: b'snapshot'
    w._load = lambda code, data: model
    sys.exit(w._main())
'''


def _samples(path, spans, check):
    for i in range(len(spans)):
        check()
        yield i, np.full((8, 224, 224, 3), i, np.uint8)


class NativeViCLIPTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.script = self.root / 'test worker.py'
        self.script.write_text('WORKER = ' + repr(str(runtime._WORKER)) + '\n' + _CHILD, encoding='utf-8')
        self.enterContext(patch.multiple(runtime, _ROOT=str(self.root), _PYTHON=Path(sys.executable),
                                          _WORKER=self.script, _samples=_samples))
        self.cancel = threading.Event()
        accel.bind(self.cancel, 'cpu')
        self.clips = [dict(start=i, end=i+1) for i in range(10)]

    def _verify_batches(self):
        with patch.object(accel, 'inventory', side_effect=AssertionError), \
                patch.object(runtime, '_lease', side_effect=AssertionError):
            output = runtime.extract_centers(self.script, self.clips, cancel_event=self.cancel, indices=[9, 2])
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output.shape, (2, 512))
        self.assertEqual(output.argmax(axis=1).tolist(), [9, 2])
        stats = runtime.last_stats()
        self.assertGreater(stats.pop('pid'), 0)
        self.assertEqual(stats, dict(device='cpu', dtype='float32', batch=4, clips=6, sampled=10,
                                     returned=2, peak_allocated=0, peak_reserved=0))
        self.assertEqual(accel.report(self.cancel), {'viclip': 'CPU'})

    def test_native_real_pipe_and_cpu_only(self):
        platform = 'win32' if os.name == 'nt' else 'darwin'
        with patch.object(sys, 'platform', platform), \
                patch.object(os, 'memfd_create', create=True, side_effect=AssertionError):
            self._verify_batches()
            with patch.object(native_runtime, 'matches_worker', return_value=False), \
                    self.assertRaisesRegex(RuntimeError, '进程编号'):
                self._verify_batches()
            self.assertEqual(runtime.last_stats(), {})

    @unittest.skipUnless(sys.platform == 'win32', 'Windows worker handles')
    def test_windows_reaps_bad_pid_worker_even_if_it_ignores_eof(self):
        import _winapi as win

        self.script.write_text(
            'import os, struct, sys, time\n'
            'sys.stdin.buffer.read(1 + 8*224*224*3)\n'
            'sys.stdout.buffer.write(struct.pack("<Q", os.getpid()) + bytes(16 + 512*4))\n'
            'sys.stdout.buffer.flush()\ntime.sleep(12)\n', encoding='utf-8')
        read, handles = runtime._pipe_batch, []

        def corrupt(proc, batch):
            packet = read(proc, batch)
            pid, = struct.unpack_from('<Q', packet)
            self.assertTrue(native_runtime.matches_worker(proc.pid, pid))
            for actual in {proc.pid, pid}:
                handle = win.OpenProcess(win.SYNCHRONIZE, False, actual)
                self.addCleanup(win.CloseHandle, handle)
                handles.append(handle)
            struct.pack_into('<Q', packet, 0, 2**64 - 1)
            return packet

        start = time.monotonic()
        with patch.object(tempfile, 'tempdir', str(self.root)), patch.object(runtime, '_pipe_batch', corrupt), \
                self.assertRaisesRegex(RuntimeError, 'ViCLIP 进程编号异常'):
            runtime.extract_centers(self.script, self.clips[:1], cancel_event=self.cancel)
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(handles)
        for handle in handles:
            self.assertEqual(win.WaitForSingleObject(handle, 0), 0)
        self.assertFalse(list(self.root.glob('viclip-*')))
        self.assertFalse(any(t.name.startswith('viclip-') for t in threading.enumerate()))
        self.assertEqual(runtime.last_stats(), {})

    @unittest.skipUnless(sys.platform == 'linux' and hasattr(os, 'memfd_create'), 'Linux only')
    def test_linux_memfd_unchanged(self):
        self._verify_batches()

    def test_cancel_blocked_write_and_timeout_partial_response(self):
        platform = 'win32' if os.name == 'nt' else 'darwin'
        for consume in (False, True):
            cancel = threading.Event()
            accel.bind(cancel, 'cpu')
            script = 'import sys, time\n'
            if consume:
                script += ('sys.stdin.buffer.read(1 + 8*224*224*3)\n'
                           'sys.stdout.buffer.write(b"x")\nsys.stdout.buffer.flush()\n')
            self.script.write_text(script + 'time.sleep(12)\n', encoding='utf-8')
            with self.subTest(consume=consume), patch.object(sys, 'platform', platform), \
                    patch.object(runtime, '_TIMEOUT', .5 if consume else 6):
                start = time.monotonic()
                if not consume:
                    timer = threading.Timer(.3, cancel.set)
                    timer.start()
                    self.addCleanup(timer.cancel)
                with self.assertRaises(TimeoutError if consume else InterruptedError):
                    runtime.extract_centers(self.script, self.clips[:1], cancel_event=cancel)
                self.assertLess(time.monotonic() - start, 5)
                self.assertFalse(any(t.name.startswith('viclip-') for t in threading.enumerate()))

    def test_windows_env_and_fallback_policy(self):
        system = {'PATH': r'C:\Windows\System32', 'SystemRoot': r'C:\Windows'}
        with patch.object(sys, 'platform', 'win32'), patch.object(accel, '_windows_smi', return_value=((), system)), \
                patch.object(accel, 'inventory', return_value=(_CARD,)), \
                patch.object(runtime, '_lease', side_effect=AssertionError):
            env = runtime._environment(str(self.root), _UUID)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], _UUID)
            self.assertEqual(env['PATH'], system['PATH'])
            self.assertEqual(env['USERNAME'], 'highlight')
            self.assertEqual(env['TORCHINDUCTOR_CACHE_DIR'], str(self.root / 'inductor'))
            self.assertTrue({'LOGNAME', 'USER', 'LNAME'}.isdisjoint(env))
            self.assertNotIn('LD_LIBRARY_PATH', env)
            self.assertNotIn('PYTHONPATH', env)
            with self.assertRaises(accel.DeviceError):
                runtime._environment(str(self.root), '0')
            for selected in ('auto', _CARD.key):
                cancel = threading.Event()
                accel.bind(cancel, selected)
                with patch.object(runtime, '_run', side_effect=[runtime._GPUUnavailable(),
                                  (np.zeros((1, 512)), dict(device='cpu'))]) as run:
                    if selected == 'auto':
                        runtime.extract_centers(self.script, self.clips, cancel_event=cancel, indices=[3])
                        self.assertEqual([c.kwargs['mask'] for c in run.call_args_list], [_UUID, ''])
                        self.assertEqual(accel.report(cancel), {'viclip': 'CPU'})
                    else:
                        with self.assertRaises(accel.DeviceError):
                            runtime.extract_centers(self.script, self.clips, cancel_event=cancel, indices=[3])
                        self.assertEqual(run.call_count, 1)
                        self.assertEqual(accel.report(cancel), {})
                    self.assertTrue(all(c.args[4] == (3,) for c in run.call_args_list))

    def test_snapshot_is_immutable_and_no_code_required(self):
        model = self.root / 'viclip'
        model.mkdir()
        path = model / 'viclip.safetensors'
        path.write_bytes(b'abc')
        with patch.multiple(worker, _MODEL=model, _WEIGHTS_SHA=hashlib.sha256(b'abc').hexdigest(), _WEIGHTS_SIZE=3):
            verified = worker._native_snapshot()
            path.write_bytes(b'xyz')
            self.assertEqual(verified, b'abc')
            self.assertIs(type(verified), bytes)
            with self.assertRaises(ValueError):
                worker._native_snapshot()
            path.write_bytes(b'abcx')
            with self.assertRaises(ValueError):
                worker._native_snapshot()

    def test_load_only_validated_bytes_strict_keys_dtype(self):
        torch = SimpleNamespace(float32='f32', device=nullcontext,
                                set_num_threads=Mock(), set_num_interop_threads=Mock())
        model = Mock()
        model.state_dict.return_value = {'layer': None}
        data = b'verified snapshot'
        tensor = SimpleNamespace(dtype='f32')
        load = Mock(return_value={'vision_encoder.layer': tensor, 'text.ignore': None})
        with patch.dict(sys.modules, {'torch': torch, 'safetensors.torch': SimpleNamespace(load=load)}), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''), patch.object(worker, '_vision_tower', return_value=model):
            worker._load(None, data)
            load.assert_called_once_with(data)
            model.load_state_dict.assert_called_once_with({'layer': tensor}, strict=True, assign=True)
            for state in ({}, {'vision_encoder.layer': SimpleNamespace(dtype='f16')},
                          {'vision_encoder.layer': tensor, 'vision_encoder.extra': tensor}):
                load.return_value = state
                with self.assertRaises(ValueError):
                    worker._load(None, data)
            self.assertEqual(model.load_state_dict.call_count, 1)

    def test_lock_before_cuda_and_ram_guard(self):
        order = []
        lease = object()
        native = dict(watch_parent=lambda pid: order.append('watch'),
                      acquire_gpu=lambda root, pid: order.append(('lock', root, pid)) or lease,
                      available_ram=lambda: 1)
        fake = SimpleNamespace(platform='win32', argv=['worker', '345', 'cuda'], addaudithook=Mock(),
                               flags=SimpleNamespace(isolated=True, dont_write_bytecode=True))
        with patch.multiple(worker, sys=fake, _ROOT=str(self.root), runpy=SimpleNamespace(run_path=lambda p: native),
                            _preflight=lambda: order.append('preflight'), _native_snapshot=Mock(side_effect=AssertionError)), \
                patch.object(worker, '_native_lease', None, create=True), \
                patch.object(worker, 'os', SimpleNamespace(dup=Mock(), dup2=Mock(), fdopen=lambda *a: nullcontext())), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=_UUID):
            self.assertEqual(worker._native_main(), 25)
            self.assertIs(worker._native_lease, lease)
            self.assertEqual(order, ['watch', ('lock', self.root, 345), 'preflight'])
            fake.argv[-1] = 'cpu'
            self.assertEqual(worker._native_main(), 20)  # nonempty mask on CPU
            order.clear()
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            self.assertEqual(worker._native_main(), 25)
            self.assertEqual(order, ['watch'])

    def test_cuda_preflight_uses_free_space_not_unrelated_allocations(self):
        nv = Mock()
        nv.nvmlInit_v2.return_value = nv.nvmlDeviceGetHandleByUUID.return_value = 0

        def identity(_handle, buf, _size):
            buf.value = _UUID.encode('ascii')
            return 0

        def sample(_handle, out):
            out._obj[:] = total, free, used
            return 0

        nv.nvmlDeviceGetUUID.side_effect = identity
        nv.nvmlDeviceGetMemoryInfo.side_effect = sample
        loader = 'WinDLL' if sys.platform == 'win32' else 'CDLL'
        with patch.object(worker.ctypes, loader, return_value=nv), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=_UUID):
            total, free, used = 24 << 30, 4 << 30, 20 << 30
            worker._preflight()
            total, free, used = 4 << 30, 3 << 30, 1 << 30
            worker._preflight()
            for free, used in [(100 << 20, total - (100 << 20)), (3 << 30, total), (total + 1, 0)]:
                with self.assertRaises(RuntimeError):
                    worker._preflight()
            self.assertEqual(nv.nvmlShutdown.call_count, 5)

    def test_gpu_budget_and_identity_without_device(self):
        cuda = Mock()
        cuda.device_count.return_value = 1
        cuda.get_device_properties.return_value = SimpleNamespace(uuid=_UUID, total_memory=12_000_000_000)
        cuda.get_per_process_memory_fraction.side_effect = lambda _: cuda.set_per_process_memory_fraction.call_args.args[0]
        cuda.is_bf16_supported.return_value = True
        cuda.mem_get_info.return_value = (9_000_000_000, 12_000_000_000)
        cuda.memory_reserved.return_value = cuda.max_memory_reserved.return_value = 500_000_000
        cuda.max_memory_allocated.return_value = 400_000_000
        torch = SimpleNamespace(cuda=cuda, bfloat16='bf16', inference_mode=nullcontext, tensor=Mock(),
                                autocast=lambda *a, **kw: nullcontext())
        pixels = bytes(8 * 224 * 224 * 3)
        stream = SimpleNamespace(buffer=io.BytesIO(b'\x01' + pixels))
        output = io.BytesIO()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=_UUID), patch.dict(sys.modules, {'torch': torch}), \
                patch.object(worker, 'sys', SimpleNamespace(stdin=stream)), patch.object(worker, '_preflight'), \
                patch.object(worker, '_encode', return_value=np.eye(1, 512, dtype='<f4')):
            worker._serve(Mock(), None, True, output)
            self.assertEqual(struct.unpack_from('<QQQ', output.getvalue()), (os.getpid(), 400_000_000, 500_000_000))
            out = output.getvalue()
            proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(out))
            self.assertEqual(runtime._pipe_batch(proc, [pixels], cuda=True), out)
            packet = out[8:]
            if sys.platform == 'linux':
                reader, writer = os.pipe()
                with os.fdopen(reader, 'rb') as proc.stdout, os.fdopen(writer, 'wb', buffering=0) as fp:
                    fp.write(packet)
                    vectors, receipt = runtime._exchange(proc, 1, lambda: None, cuda=True)
            else:
                vectors, receipt = runtime._unpack(packet, 1, cuda=True)
            self.assertEqual(vectors[0, 0], 1)
            usage = runtime._cuda_usage(receipt, {})
            self.assertGreater(usage['budget_bytes'], 3_000_000_000)
            self.assertLess(usage['budget_bytes'], 9_500_000_000)
            for i, invalid in ((0, 0), (1, receipt[2] + 1), (2, receipt[3]), (4, 1), (5, receipt[1] + 1), (6, 0)):
                bad = list(receipt)
                bad[i] = invalid
                with self.subTest(field=i), self.assertRaises(accel.DeviceError):
                    runtime._cuda_usage(bad, {})
            budget = worker._configure(cuda)
            cuda.mem_get_info.return_value = (2_000_000_000, 12_000_000_000)
            narrow = worker._headroom(budget, before=True)
            narrowed = runtime._cuda_usage(narrow, usage)
            self.assertLess(narrowed['budget_bytes'], usage['budget_bytes'])
            with self.assertRaises(accel.DeviceError):
                runtime._cuda_usage(receipt, narrowed)
            cuda.max_memory_reserved.return_value = budget.limit + 1
            with self.assertRaises(worker._GPUUnavailable):
                worker._headroom(budget)
            cuda.get_device_properties.return_value.uuid = 'wrong'
            with self.assertRaises(worker._GPUUnavailable):
                worker._serve(Mock(), None, True, output)


if __name__ == '__main__':
    unittest.main()
