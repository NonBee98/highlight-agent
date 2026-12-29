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

from highlight_agent.agent import device_ui, native_runtime as shared
from highlight_agent.agent import acceleration as accel, wemm_native as native, wemm_runtime as rt, wemm_worker as worker


_CARD = accel.Device('gpu_' + '1' * 32, 'Apple M5', 'mps', 0)
_MEM = dict(mps_allocated_bytes=6_560_000_000, mps_driver_bytes=9_999_999_999, mps_limit_bytes=9_000_000_000)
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
        self.enterContext(patch.object(shared, '_mps_physical_bytes', return_value=256 << 30))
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
            self.assertEqual(accel.report(self.event)['wemm'], 'Apple M5 · mps:0 · BF16')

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

    def test_pinned_oom_is_safe_and_distinct_even_when_wrapped(self):
        accel.bind(self.event, _CARD.key)
        self.replies(_ready(), dict(device_error='mps', error='mps_memory'))
        with self.assertRaises(RuntimeError) as wrapped:
            try:
                with self.client as client:
                    client.ask('private prompt')
            except accel.DeviceError:
                raise RuntimeError('/private/media') from None
        self.assertEqual(self.modes(), ['mps'])
        error = wrapped.exception
        self.assertTrue(device_ui.device_error(error))
        self.assertIn('统一内存', device_ui.device_message(error))
        self.assertNotIn('private', device_ui.device_message(error))
        self.assertEqual(device_ui.device_message(accel.DeviceError('private')), device_ui.NOT_READY)
        self.assertIsNone(device_ui.device_message(RuntimeError('MPS backend out of memory')))

    def test_oom_after_progress_restarts_only_the_failed_question_on_the_same_gpu(self):
        accel.bind(self.event, _CARD.key)
        fresh = _ready()
        fresh['ready']['mps_limit_bytes'] = 16 << 30
        self.replies(_ready(), dict(text='first', stats=_MPS), dict(device_error='mps', error='mps_memory'),
                     fresh, dict(text='second', stats=dict(_MPS, mps_limit_bytes=16 << 30)))
        with self.client as client:
            current = client._proc
            self.assertEqual(client.ask('first'), 'first')
            self.assertEqual(client.ask('second'), 'second')
            self.assertEqual(client.info['mps_limit_bytes'], 16 << 30)
            current.wait.assert_called_once()
            self.assertIsNot(current, client._proc)
            self.assertEqual(self.modes(), ['mps', 'mps'])
            calls = self.transfer.call_args_list
            self.assertEqual(calls[2].args[-1], calls[4].args[-1])
            self.assertNotEqual(calls[1].args[-1], calls[4].args[-1])
            self.assertNotIn('fallback', client.info)

    def test_memory_recovery_is_bounded_and_keeps_device_policy(self):
        accel.bind(self.event, _CARD.key)
        oom = dict(device_error='mps', error='mps_memory')
        self.replies(_ready(), dict(text='first', stats=_MPS), oom, _ready(), oom)
        with self.assertRaises(device_ui.MpsMemoryError), self.client as client:
            client.ask('first')
            client.ask('second')
        self.assertEqual(self.modes(), ['mps', 'mps'])

    def test_recovery_never_replays_a_device_or_protocol_error(self):
        accel.bind(self.event, _CARD.key)
        self.replies(_ready(), dict(text='first', stats=_MPS), _ERROR)
        with self.assertRaises(accel.DeviceError), self.client as client:
            client.ask('first')
            client.ask('second')
        self.assertEqual(self.modes(), ['mps'])

    def test_cancel_during_memory_recovery_does_not_reload(self):
        self.replies(_ready(), dict(text='first', stats=_MPS), dict(device_error='mps', error='mps_memory'))
        with self.assertRaisesRegex(RuntimeError, '取消'), self.client as client:
            client.ask('first')
            client._proc.wait.side_effect = lambda **kw: self.event.set()
            client.ask('second')
        self.assertEqual(self.modes(), ['mps'])

    def test_auto_mode_can_still_fall_back_after_one_fresh_mps_attempt(self):
        oom = dict(device_error='mps', error='mps_memory')
        self.replies(_ready(), dict(text='first', stats=_MPS), oom, _ready(), oom,
                     _ready(False), dict(text='second', stats=_CPU))
        with self.client as client:
            client.ask('first')
            self.assertEqual(client.ask('second'), 'second')
            self.assertIn('CPU', accel.report(self.event)['wemm'])
            self.assertEqual(self.modes(), ['mps', 'mps', 'cpu'])

    def test_auto_oom_keeps_explicit_fallback_report(self):
        self.replies(dict(device_error='mps', error='mps_memory'), _ready(False))
        with self.client as client:
            self.assertEqual(self.modes(), ['mps', 'cpu'])
            self.assertIn('统一内存', client.info['fallback'])
            self.assertIn('内存', accel.report(self.event)['wemm'])

    def test_device_error_cannot_echo_worker_details(self):
        accel.bind(self.event, _CARD.key)
        self.replies(dict(device_error='mps', error='/private/media prompt'))
        with self.assertRaises(accel.DeviceError) as result:
            self.client.__enter__()
        self.assertNotIn('private', str(result.exception))
        self.assertEqual(device_ui.device_message(result.exception), device_ui.NOT_READY)

    def test_malformed_device_error_not_retried(self):
        self.replies(_ready(), dict(_ERROR, text='unexpected', error='/private/prompt'))
        with self.assertRaises(RuntimeError) as result:
            with self.client as client:
                client.ask('question')
        self.assertNotIn('private', str(result.exception))
        self.assertEqual(self.modes(), ['mps'])

    def test_same_allocation_limit_for_every_question(self):
        self.replies(_ready(), dict(text='invalid', stats=dict(_MPS, mps_limit_bytes=12 << 30)))
        with self.assertRaisesRegex(RuntimeError, '预算发生变化'):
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
        for limit in (7_000_000_000, 9_000_000_001, 12 << 30, 128 << 30):
            stats = dict(_MPS, mps_allocated_bytes=limit - 1, mps_driver_bytes=limit * 9 // 8 - 1,
                         mps_limit_bytes=limit)
            rt._device_stats(stats, 'mps')
            with self.assertRaises(RuntimeError):
                rt._device_stats(dict(stats, mps_driver_bytes=limit * 9 // 8), 'mps')
        for k, v in [('device', 'cpu'), ('device', 'mps:1'), ('dtype', 'torch.float16'),
                     ('peak_reserved_mib', 0), ('reserved_before_mib', 0), ('peak_rss_mib', 0),
                     ('mps_driver_bytes', True), ('mps_allocated_bytes', -1),
                     ('mps_driver_bytes', 1 << 64), ('mps_limit_bytes', 256 << 30),
                     ('mps_limit_bytes', 1 << 64), ('mps_limit_bytes', 12e9), ('mps_limit_bytes', True),
                     ('mps_allocated_bytes', 9_000_000_000), ('mps_limit_bytes', 6_999_999_999),
                     ('mps_driver_bytes', 10), ('mps_limit_bytes', 123)]:
            with self.subTest(k=k, v=v), self.assertRaises(RuntimeError):
                rt._device_stats(dict(_MPS, **{k: v}), 'mps')
        with self.assertRaises(RuntimeError):
            rt._device_stats(dict(_CPU, **_MEM), 'cpu')


class _Weight:
    dtype = 'torch.bfloat16'

    def __init__(self, device='cpu'):
        self.device = device
        self.moves = []

    def to(self, device):
        self.moves.append(device)
        return _Weight(device)  # Cross-device .to may replace a Parameter, breaking aliases.


class _Module:
    def __init__(self, **children):
        self.weight = _Weight()
        self._children = tuple(children.values())
        self.__dict__.update(children)
        self.pre = self.post = None

    @property
    def device(self):
        return self.weight.device

    @property
    def dtype(self):
        return self.weight.dtype

    def children(self):
        return iter(self._children)

    __iter__ = children

    def modules(self):
        yield self
        for child in self.children():
            yield from child.modules()

    def named_parameters(self, recurse=True):
        if self.weight is not None:
            yield 'weight', self.weight
        if recurse:
            for child in self.children():
                yield from child.named_parameters()

    def parameters(self):
        return (p for _, p in self.named_parameters())

    def _apply(self, fn, recurse=True):
        if recurse:
            for child in self.children():
                child._apply(fn)
        if self.weight is not None:
            self.weight = fn(self.weight)
        return self

    def to(self, device):
        return self._apply(lambda x: x.to(device))

    def register_forward_pre_hook(self, fn, *, with_kwargs=False):
        self.pre = fn if with_kwargs else lambda m, args, kwargs: fn(m, args)

    def register_forward_hook(self, fn, *, always_call=False):
        self.post = fn
        self.always_call = always_call


def _fixture():
    def layers():
        return _Module(first=_Module(inner=_Module()), second=_Module())

    audio = _Module(layers=layers(), qformer=_Module(bert=_Module(encoder=_Module(layer=layers()))))
    language = _Module(embed_tokens=_Module(), layers=layers())
    core = _Module(visual=_Module(blocks=layers()), audio=audio, language_model=language)
    model = _Module(model=core, lm_head=_Module())
    model.config = NS(_attn_implementation='sdpa')
    model.eval = Mock(return_value=model)
    model.lm_head.weight = language.embed_tokens.weight
    model.tie_weights = Mock(side_effect=lambda: setattr(model.lm_head, 'weight', language.embed_tokens.weight))
    return model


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
        self.enterContext(patch.object(shared, '_mps_physical_bytes', return_value=24 << 30))
        self.args = NS(argv=['worker', '42', 'mps'], flags=NS(isolated=True, dont_write_bytecode=True),
                       platform='darwin', stdin=StringIO(), stderr=StringIO())
        self.machine = self.enterContext(patch.object(platform, 'machine', return_value='arm64'))
        self.env = {'CUDA_VISIBLE_DEVICES': ''}
        self.shared = dict(acquire_mps=Mock(return_value=17), configure_mps=Mock(),
                           check_mps=Mock(return_value=_MEM), MpsUnavailable=shared.MpsUnavailable,
                           MpsMemoryError=shared.MpsMemoryError, is_mps_memory_error=shared.is_mps_memory_error,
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
        torch = NS(__version__='test', device=str, bfloat16='torch.bfloat16', mps=Mock(),
                   backends=NS(mps=NS(get_name=lambda: _CARD.name)), inference_mode=nullcontext)
        model = _fixture()
        vocab = model.lm_head.weight
        output = MagicMock(device='mps:0')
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
        self.shared['configure_mps'].side_effect = lambda t, **kw: self.assertEqual(worker._native_lease, 17)
        with patch.dict(sys.modules, libs), patch.object(worker, '_isolate'), \
                patch.object(worker, '_verified_snapshot', return_value=.1), patch.object(worker, '_probe_mps') as probe:
            self.assertEqual(worker._serve(sent.append), 0)
            probe.assert_called_once_with(torch)
        self.shared['configure_mps'].assert_called_once_with(torch, wemm=True)
        self.assertGreaterEqual(self.shared['check_mps'].call_count, 2)
        kwargs = auto.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs['device_map'], {'': 'cpu'})
        model.tie_weights.assert_called_once_with()
        self.assertIs(model.lm_head.weight, model.model.language_model.embed_tokens.weight)
        self.assertEqual(vocab.moves, ['mps:0'])
        self.assertEqual(kwargs['attn_implementation'], 'sdpa')
        self.assertEqual(kwargs['dtype'], 'torch.bfloat16')
        self.assertTrue(kwargs['use_safetensors'] and kwargs['local_files_only'] and kwargs['token'] is False)
        ready = sent[0]['ready']
        self.assertEqual((ready['gpu'], ready['device']), (_CARD.name, 'mps:0'))
        rt._device_stats(ready, 'mps')
        self.assertEqual(sent[1]['text'], 'answer')
        rt._device_stats(sent[1]['stats'], 'mps')
        inputs.to.assert_called_once_with(device='mps:0', dtype='torch.bfloat16')
        model.generate.assert_called_once()
        self.assertIs(model.generate.call_args.kwargs['disable_compile'], True)

    def test_mps_layer_residency_and_prefill(self):
        model = _fixture()
        core = model.model
        torch = NS(mps=Mock(), device=str, bfloat16=_MPS['dtype'])
        layers = [*core.audio.layers, *core.audio.qformer.bert.encoder.layer, *core.visual.blocks]
        original = [layer.weight for layer in layers]
        worker._stage_mps(torch, model)
        self.assertFalse(any('mps:0' in w.moves for w in original))
        parked = {p for layer in layers for p in layer.parameters()}
        for p in model.parameters():
            self.assertEqual(p.device, 'cpu' if p in parked else 'mps:0')
        for layer in layers:
            for _ in range(2):
                self.assertIsNone(layer.pre(layer, (), {}))
                for other in layers:
                    expected = 'mps:0' if other is layer else 'cpu'
                    self.assertTrue(all((p.device, p.dtype) == (expected, torch.bfloat16) for p in other.parameters()))
                self.assertIsNone(layer.post(layer, (), object()))
                self.assertTrue(all(p.device == 'cpu' for p in layer.parameters()))
            self.assertTrue(layer.always_call)
        torch.mps.reset_mock()
        core.visual.pre(core.visual, (), {})
        core.audio.pre(core.audio, (), {})
        core.audio.post(core.audio, (), object())
        self.assertEqual(torch.mps.empty_cache.call_count, 3)
        language = core.language_model
        for length, count in [(1, 3), (5, 6)]:
            x = NS(shape=(1, length, 64))
            language.pre(language, (), {'inputs_embeds': x})
            for layer in language.layers:
                layer.pre(layer, (x,), {})
                self.assertEqual(layer.device, 'mps:0')
            self.assertEqual(torch.mps.empty_cache.call_count, count)
            self.assertEqual(torch.mps.synchronize.call_count, count)

    def test_mps_reject_bad_weights_and_failed_transfers(self):
        torch = NS(mps=Mock(), device=str, bfloat16=_MPS['dtype'])
        for key, value in [('device', 'mps:1'), ('dtype', 'torch.float16')]:
            model = _fixture()
            setattr(model.model.audio.layers.first.inner.weight, key, value)
            with self.assertRaises(RuntimeError):
                worker._stage_mps(torch, model)
            model = _fixture()
            worker._stage_mps(torch, model)
            layer = model.model.visual.blocks.first

            def corrupt(device):
                moved = _Weight(device)
                setattr(moved, key, value)
                return moved

            layer.inner.weight.to = corrupt
            with self.assertRaises(RuntimeError):
                layer.pre(layer, (), {})
        model = _fixture()
        worker._stage_mps(torch, model)
        layer = model.model.audio.qformer.bert.encoder.layer.first
        layer.pre(layer, (), {})
        layer.to = Mock(return_value=layer)
        with self.assertRaises(RuntimeError):
            layer.post(layer, (), object())

    def test_mps_staging_error_is_typed_once(self):
        torch = NS(mps=Mock(), device=str, bfloat16=_MPS['dtype'])
        torch.mps.synchronize.side_effect = NotImplementedError('MPS operator private detail')
        model = _fixture()
        auto = Mock()
        auto.from_pretrained.return_value = model
        libs = dict(torch=torch, av=NS(), transformers=NS(AutoProcessor=Mock(), AutoModelForImageTextToText=auto))
        sent = []
        with patch.dict(sys.modules, libs), patch.object(worker, '_isolate'), patch.object(worker, '_MpsBudget'), \
                patch.object(worker, '_verified_snapshot', return_value=.1):
            self.assertEqual(worker._serve(sent.append), 1)
        self.assertEqual(sent[0].get('device_error'), 'mps')
        self.assertNotIn('private', str(sent) + self.args.stderr.getvalue())
        auto.from_pretrained.assert_called_once()

    def test_other_devices_load_directly_without_staging(self):
        torch = Mock(device=str, bfloat16=_MPS['dtype'])
        auto = Mock()
        libs = dict(torch=torch, av=NS(), transformers=NS(AutoProcessor=Mock(), AutoModelForImageTextToText=auto))
        for target in ('cpu', 'cuda:0'):
            model = _fixture().to(target)
            auto.from_pretrained.return_value = model
            with self.subTest(target=target), patch.dict(sys.modules, libs), \
                    patch.multiple(worker, _launch_device=lambda: target, _cuda_budget=Mock(), _stage_mps=Mock(),
                                   _verified_snapshot=Mock(return_value=.1), _native={'CpuBudget': Mock()},
                                   _shared={'available_ram': Mock()}, os=NS(cpu_count=lambda: 1)):
                self.assertIs(worker._load()[2], model)
                self.assertEqual(auto.from_pretrained.call_args.kwargs['device_map'], {'': target})
                worker._stage_mps.assert_not_called()
                model.model.language_model.embed_tokens.weight.device = 'mps:0'
                with self.assertRaisesRegex(RuntimeError, '设备或精度'):
                    worker._load()

    def test_shared_preload_check_has_live_device_tensor(self):
        # The shared checker rejects zero allocated bytes. The probe must live until pre-load admission.
        import weakref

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
        ram = NS(total=24 << 30, available=16 << 30)
        with patch.multiple(shared, sys=NS(platform='darwin'), _mps_limit=0), \
                patch.dict(sys.modules, psutil=NS(virtual_memory=lambda: ram)), \
                patch.object(worker, '_shared', vars(shared)), patch.dict(shared.os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0'):
            budget = worker._MpsBudget(t)
            self.assertEqual(budget.stats()['mps_limit_bytes'], 11_453_246_122)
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

    def test_mps_memory_receipt_is_typed_and_redacted(self):
        def fail(**kw):
            with worker._model_ops('mps:0'):
                raise error

        self.shared['is_mps_error'] = shared.is_mps_error
        for error, reason in [(RuntimeError('MPS backend out of memory: private prompt'), 'mps_memory'),
                              (shared.MpsMemoryError('/private/media'), 'mps_memory'),
                              (shared.MpsUnavailable('/private/device'), 'mps_unavailable')]:
            sent = []
            with patch.object(worker, '_isolate'), patch.object(worker, '_load', side_effect=fail):
                self.assertEqual(worker._serve(sent.append), 1)
            self.assertEqual(sent, [dict(device_error='mps', error=reason)])
            self.assertNotIn('private', self.args.stderr.getvalue())

    def test_typed_error_only(self):
        for error, expected in [(self.shared['MpsUnavailable']('MPS 不可用'), 'mps'),
                                (RuntimeError('MPS 校验失败'), None), (PermissionError('denied'), None)]:
            sent = []
            with patch.object(worker, '_isolate'), patch.object(worker, '_load', side_effect=error), \
                    patch.object(worker.traceback, 'print_exc') as trace:
                self.assertEqual(worker._serve(sent.append), 1)
                trace.assert_not_called()
            self.assertEqual(sent[0].get('device_error'), expected)
            if expected is None:
                self.assertNotIn(str(error), sent[0]['error'])