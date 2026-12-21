"""Apple WeMM worker/client contract. No hardware, model code or inference libraries required."""
from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
import platform
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

from highlight_agent.agent import acceleration as accel, wemm_native as native, wemm_runtime as rt, wemm_worker as worker


_CARD = accel.Device('gpu_' + '1' * 32, 'Apple M5', 'mps', 0)
_MEM = dict(mps_allocated_bytes=6_560_000_000, mps_driver_bytes=7_100_000_000, mps_limit_bytes=8_000_000_000)
_MPS = dict(device='mps:0', dtype='torch.bfloat16', **_MEM)
_CPU = dict(device='cpu', dtype='torch.bfloat16', total_mib=0, budget_mib=0, free_before_mib=0, free_after_mib=0,
            allocator_fraction=0., peak_allocated_mib=0, peak_reserved_mib=0, peak_rss_mib=6800)
_ERROR = dict(error='MPS 算子不可用', device_error='mps')


def _ready(mps=True):
    return dict(ready=dict(pid=42, dependencies_pid=42, prefetched=False, gpu=_CARD.name if mps else '',
                           offline=native._POLICIES['darwin'], attention='sdpa', manifest_sha256=worker._MANIFEST,
                           **(_MPS if mps else _CPU)))


class Client(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.event = threading.Event()
        self.client = rt.WeMMRuntime(root, self.event)
        self.enterContext(patch.multiple(rt, _WINDOWS=False, _NATIVE=True, _ROOT=str(root), _CACHE=root / 'runtime',
                                         _PYTHON=Path(sys.executable), sys=NS(platform='darwin')))
        self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.enterContext(patch.object(accel, '_default', 'auto'))
        self.enterContext(patch.object(accel, 'sys', NS(platform='darwin')))
        physical = accel.Device(_CARD.key, _CARD.name, 'videotoolbox', _CARD.index)
        self.inventory = self.enterContext(patch.object(accel, 'inventory', return_value=(physical,)))
        self.popen = self.enterContext(patch.object(rt.subprocess, 'Popen', side_effect=lambda *a, **kw: Mock(pid=42)))
        self.transfer = self.enterContext(patch.object(self.client, '_poll_transfer'))
        self.addCleanup(self.client.close)

    def replies(self, *values):
        self.transfer.side_effect = [json.dumps(value).encode() for value in values]

    def modes(self):
        return [c.args[0][-1] for c in self.popen.call_args_list]

    def test_native_argv_single_request_and_mps_pair(self):
        self.replies(_ready(), dict(text='ok', stats=_MPS),
                     dict(score=1.5, stats=dict(_MPS, mode='image_pair', grid=[[1, 2, 2]], input_tokens=3)))
        with self.client as client:
            launch = self.popen.call_args
            self.assertEqual(self.modes(), ['mps'])
            self.assertEqual(launch.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertNotIn('PYTORCH_ENABLE_MPS_FALLBACK', launch.kwargs['env'])
            self.assertEqual(launch.kwargs['pass_fds'], ())
            self.assertIsNone(client.ask_batch([]))
            self.assertEqual(client.ask('observe'), 'ok')
            with patch.object(worker, '_pair_image'):
                self.assertEqual(client.compare_pair(b'fixture', 'pair'), 1.5)
            self.assertEqual(client.last_stats['mps_driver_bytes'], _MEM['mps_driver_bytes'])
            self.assertNotIn('peak_reserved_mib', client.last_stats)
            self.assertIn('MPS', accel.report(self.event)['wemm'])

    def test_auto_only_typed_fallback_after_teardown(self):
        self.replies(_ready(), _ERROR, _ready(False), dict(text='cpu', stats=_CPU))
        with self.client as client:
            old = client._proc
            self.assertEqual(client.ask('question'), 'cpu')
            old.wait.assert_called_once()
            self.assertEqual(self.modes(), ['mps', 'cpu'])
            self.assertEqual(client.info['device'], 'cpu')
            self.assertIn('MPS', client.info['fallback'])
            self.assertIn('CPU', accel.report(self.event)['wemm'])
            self.assertIn('MPS', accel.report(self.event)['wemm'])
            calls = self.transfer.call_args_list
            self.assertEqual(calls[1].args[-1], calls[3].args[-1])
            self.assertEqual(calls[3].args[-2], rt._CPU_ASK_TIMEOUT)

    def test_auto_load_failure_then_cpu(self):
        self.replies(_ERROR, _ready(False))
        with self.client as client:
            self.assertEqual(self.modes(), ['mps', 'cpu'])
            self.assertIn('MPS', client.info['fallback'])

    def test_pinned_gpu_never_retries(self):
        self.event._highlight_device_key = _CARD.key
        self.replies(_ready(), _ERROR)
        with self.assertRaisesRegex(accel.DeviceError, 'MPS'):
            with self.client as client:
                client.ask('question')
        self.assertEqual(self.modes(), ['mps'])

    def test_explicit_cpu(self):
        self.event._highlight_device_key = 'cpu'
        self.replies(_ready(False))
        with self.client:
            self.assertEqual(self.modes(), ['cpu'])
            self.inventory.assert_not_called()

    def test_explicit_mps_during_load(self):
        accel.bind(self.event, _CARD.key)
        self.replies(_ERROR)
        with self.assertRaisesRegex(accel.DeviceError, 'MPS'):
            self.client.__enter__()
        self.assertEqual(self.modes(), ['mps'])

    def test_malformed_device_error_not_retried(self):
        self.replies(_ready(), dict(_ERROR, text='unexpected'))
        with self.assertRaises(RuntimeError):
            with self.client as client:
                client.ask('question')
        self.assertEqual(self.modes(), ['mps'])

    def test_same_allocation_limit_for_every_question(self):
        self.replies(_ready(), dict(text='invalid', stats=dict(_MPS, mps_limit_bytes=7_900_000_000)))
        with self.assertRaisesRegex(RuntimeError, '预算'):
            with self.client as client:
                client.ask('question')
        self.assertEqual(self.modes(), ['mps'])

    def test_security_failure_never_retries(self):
        self.replies(dict(error='MPS 模型清单校验失败'))
        with self.assertRaisesRegex(RuntimeError, '校验'):
            self.client.__enter__()
        self.assertEqual(self.modes(), ['mps'])

    def test_cancel_during_retry(self):
        self.replies(_ready(), _ERROR)
        with self.assertRaisesRegex(RuntimeError, '取消'):
            with self.client as client:
                client._proc.wait.side_effect = lambda **kw: self.event.set()
                client.ask('question')
        self.assertEqual(self.modes(), ['mps'])

    def test_wrong_card_not_a_fallback(self):
        ready = _ready()
        ready['ready']['gpu'] = 'Apple M4'
        self.replies(ready)
        with self.assertRaises(RuntimeError):
            self.client.__enter__()
        self.assertEqual(self.modes(), ['mps'])

    def test_reject_false_metrics(self):
        rt._device_stats(_MPS, 'mps')
        for k, v in [('device', 'cpu'), ('device', 'mps:1'), ('dtype', 'torch.float16'),
                     ('peak_reserved_mib', 0), ('mps_driver_bytes', True), ('mps_allocated_bytes', -1),
                     ('mps_driver_bytes', 9_000_000_000), ('mps_limit_bytes', 8_000_000_001),
                     ('mps_driver_bytes', 10), ('mps_limit_bytes', 123)]:
            with self.subTest(k=k, v=v), self.assertRaises(RuntimeError):
                rt._device_stats(dict(_MPS, **{k: v}), 'mps')
        with self.assertRaises(RuntimeError):
            rt._device_stats(dict(_CPU, **_MEM), 'cpu')


class Worker(unittest.TestCase):
    def test_mac_versions_and_seatbelt_profile(self):
        init = Mock(return_value=0)
        system = NS(machine='arm64', release='24.0')
        with patch.object(native.os, 'uname', create=True, return_value=system), \
                patch.object(native.ct, 'CDLL', return_value=NS(sandbox_init=init)):
            native._seatbelt()
            for rule in (b'(deny network*)', b'(deny process-exec)', b'(deny process-fork)'):
                self.assertIn(rule, init.call_args.args[0])
            system.machine, system.release = 'x86_64', '22.0'
            native._seatbelt()
            for system.machine, system.release in [('x86_64', '21.0'), ('arm64', '23.0'), ('other', '26.0')]:
                with self.assertRaises(RuntimeError):
                    native._seatbelt()
            system.machine, system.release = 'arm64', '25.0'
            init.return_value = 1
            with self.assertRaisesRegex(RuntimeError, '沙箱'):
                native._seatbelt()

    def setUp(self):
        self.root = Path.cwd()
        self.args = NS(argv=['worker', '42', 'mps'], flags=NS(isolated=True, dont_write_bytecode=True),
                       platform='darwin', stdin=StringIO(), stderr=StringIO())
        self.machine = self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.env = {'CUDA_VISIBLE_DEVICES': ''}
        self.shared = dict(acquire_mps=Mock(return_value=17), configure_mps=Mock(),
                           check_mps=Mock(return_value=_MEM), MpsUnavailable=type('Unavailable', (RuntimeError,), {}),
                           is_mps_error=lambda exc: isinstance(exc, NotImplementedError) and 'MPS' in str(exc))
        self.enterContext(patch.multiple(worker, sys=self.args, os=NS(environ=self.env, getpid=lambda: 44),
                                         _NATIVE=True, _ROOT=str(self.root), _shared=self.shared, _native_lease=None,
                                         _native={'_POLICIES': native._POLICIES}))

    def test_mask_lease_and_platform(self):
        self.env['CUDA_VISIBLE_DEVICES'] = 'mps'
        with self.assertRaises(RuntimeError):
            worker._launch_device()
        self.env['CUDA_VISIBLE_DEVICES'] = ''
        self.machine.return_value = 'x86_64'
        with self.assertRaises(RuntimeError):
            worker._launch_device()
        self.shared['acquire_mps'].assert_not_called()
        self.machine.return_value = 'arm64'
        self.assertEqual(worker._launch_device(), 'mps:0')
        self.shared['acquire_mps'].assert_called_once_with(self.root, 42, timeout=600)
        self.assertEqual(worker._native_lease, 17)

    def test_load_and_serve(self):
        torch = NS(__version__='test', device=str, bfloat16='torch.bfloat16',
                   backends=NS(mps=NS(get_name=lambda: _CARD.name)), inference_mode=nullcontext)
        model = NS(device='mps:0', dtype=torch.bfloat16, config=NS(_attn_implementation='sdpa'),
                   parameters=lambda: [NS(device='mps:0', dtype=torch.bfloat16)])
        model.eval = lambda: model
        output = MagicMock(device=model.device)
        output.__getitem__.return_value.cpu.return_value = [5]
        model.generate = Mock(return_value=output)
        processor = Mock()
        inputs = processor.from_pretrained.return_value.apply_chat_template.return_value
        inputs.input_ids.shape = (1, 2)
        inputs.to.return_value = {'input_ids': inputs.input_ids}
        processor.from_pretrained.return_value.tokenizer.decode.return_value = 'answer'
        self.args.stdin = StringIO(json.dumps(dict(prompt='test', video=None, max_frames=4, max_new_tokens=4)))
        auto = Mock()
        auto.from_pretrained.return_value = model
        libs = dict(torch=torch, av=NS(), transformers=NS(AutoProcessor=processor, AutoModelForImageTextToText=auto))
        sent = []
        self.shared['configure_mps'].side_effect = lambda t: self.assertEqual(worker._native_lease, 17)
        with patch.dict(sys.modules, libs), patch.object(worker, '_isolate'), \
                patch.object(worker, '_verified_snapshot', return_value=.1), patch.object(worker, '_probe_mps') as probe:
            self.assertEqual(worker._serve(sent.append), 0)
            probe.assert_called_once_with(torch)
        self.shared['configure_mps'].assert_called_once_with(torch)
        self.assertGreaterEqual(self.shared['check_mps'].call_count, 2)
        kwargs = auto.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs['device_map'], {'': 'mps:0'})
        self.assertEqual(kwargs['dtype'], 'torch.bfloat16')
        self.assertTrue(kwargs['use_safetensors'] and kwargs['local_files_only'] and kwargs['token'] is False)
        ready = sent[0]['ready']
        self.assertEqual((ready['gpu'], ready['device']), (_CARD.name, 'mps:0'))
        rt._device_stats(ready, 'mps')
        self.assertEqual(sent[1]['text'], 'answer')
        rt._device_stats(sent[1]['stats'], 'mps')
        inputs.to.assert_called_once_with(device='mps:0', dtype='torch.bfloat16')
        model.generate.assert_called_once()

    def test_shared_preload_check_has_live_device_tensor(self):
        # The shared checker rejects zero allocated bytes. The probe must live until pre-load admission.
        import weakref
        from highlight_agent.agent import native_runtime as shared

        t = Mock(bfloat16='torch.bfloat16', device=str, inference_mode=nullcontext)
        tensors = []

        class Tensor:
            device = NS(type='mps')

            def add(self, value):
                return NS(item=lambda: 1 + value)

        def ones(*a, **kw):
            tensor = Tensor()
            tensors.append(weakref.ref(tensor))
            return tensor

        t.ones = ones
        t.backends.mps.get_name.return_value = _CARD.name
        t.mps.recommended_max_memory.return_value = 18 << 30
        t.mps.current_allocated_memory.side_effect = lambda: 32 if any(ref() for ref in tensors) else 0
        t.mps.driver_allocated_memory.return_value = 4096
        ops = t.nn.functional
        for op in ('conv3d', 'conv1d', 'unfold', 'scaled_dot_product_attention'):
            setattr(ops, op, lambda *a, **kw: NS(device='mps:0', dtype=t.bfloat16))
        t.isfinite.return_value.all.return_value.item.return_value = True
        with patch.multiple(shared, sys=NS(platform='darwin'), _mps_limit=0, available_ram=lambda: 16 << 30), \
                patch.object(worker, '_shared', vars(shared)), patch.dict(shared.os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0'):
            budget = worker._MpsBudget(t)
            budget.begin()

    def test_lease_timeout_not_an_isolation_error(self):
        self.shared['acquire_mps'].side_effect = TimeoutError('busy')
        with self.assertRaises(self.shared['MpsUnavailable']):
            worker._launch_device()
        self.shared['acquire_mps'].side_effect = PermissionError('denied')
        with self.assertRaises(PermissionError):
            worker._launch_device()
        self.shared['acquire_mps'].side_effect = None
        self.shared['acquire_mps'].return_value = False
        with self.assertRaises(RuntimeError):
            worker._launch_device()

    def test_budget_preflight_and_async_errors(self):
        t = NS(backends=NS(mps=NS(get_name=lambda: _CARD.name)))
        with patch.object(worker, '_probe_mps'):
            budget = worker._MpsBudget(t)
        self.shared['check_mps'].return_value = dict(_MEM, mps_limit_bytes=5_000_000_000)
        with self.assertRaises(self.shared['MpsUnavailable']):
            budget.begin()
        self.shared['check_mps'].side_effect = NotImplementedError('MPS operator')
        with self.assertRaises(self.shared['MpsUnavailable']):
            budget.stats()
        self.shared['check_mps'].side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            budget.stats()

    def test_bf16_probe_and_invalid_output(self):
        t = Mock(bfloat16='torch.bfloat16', device=str, inference_mode=nullcontext)
        ops = t.nn.functional
        result = NS(device='mps:0', dtype='torch.bfloat16')
        for op in (ops.conv3d, ops.conv1d, ops.unfold, ops.scaled_dot_product_attention):
            op.return_value = result
        t.isfinite.return_value.all.return_value.item.return_value = True
        worker._probe_mps(t)
        t.mps.synchronize.assert_called_once()
        self.assertTrue(all(c.kwargs == dict(device='mps:0', dtype='torch.bfloat16') for c in t.ones.call_args_list))
        result.device = 'cpu'
        with self.assertRaises(self.shared['MpsUnavailable']):
            worker._MpsBudget(t)

    def test_model_operator_but_not_input_errors(self):
        for error, result in [(NotImplementedError('MPS op'), self.shared['MpsUnavailable']),
                              (ValueError('MPS invalid'), ValueError), (PermissionError('denied'), PermissionError)]:
            with self.assertRaises(result), worker._model_ops('mps:0'):
                raise error
        with self.assertRaises(NotImplementedError), worker._model_ops('cpu'):
            raise NotImplementedError('MPS op')

    def test_typed_error_only(self):
        for error, expected in [(self.shared['MpsUnavailable']('MPS 不可用'), 'mps'),
                                (RuntimeError('MPS 校验失败'), None), (PermissionError('denied'), None)]:
            sent = []
            with patch.object(worker, '_isolate'), patch.object(worker, '_load', side_effect=error), \
                    patch.object(worker.traceback, 'print_exc'):
                self.assertEqual(worker._serve(sent.append), 1)
            self.assertEqual(sent[0].get('device_error'), expected)