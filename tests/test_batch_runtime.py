"""Windows native batch transport. The isolated fixture has no model, GPU or network."""
from copy import deepcopy
import os
from pathlib import Path
import runpy
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch


def _fixture():
    # Reuse the real isolated worker and private test mutex. Replace only the sibling kernel.
    root = Path(os.environ['HIGHLIGHT_RUNTIME_ROOT'])
    sibling = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent/wemm_batch.py'
    original = runpy.run_path

    def generate_two(torch, processor, model, budget, rows, media, cache):
        assert media.__name__ == '_media' and model.device == 'cuda:0' and torch.__version__ == 'fixture'
        with (root / 'dispatch').open('a') as fp:
            print(os.getpid(), file=fp)
        mode = rows[0]['prompt']
        if mode == 'decline':
            return None
        if mode == 'stall':
            time.sleep(20)
        if mode == 'bad-empty':
            return []
        if mode == 'error':
            raise ValueError(rows[1]['prompt'])
        hit = bool(cache)
        cache['rows'] = ('frames', 'audio')
        model._cache = model.model.rope_deltas = model.model.past_key_values = rows[0]['prompt']
        budget.begin()
        result = []
        for idx, req in enumerate(rows):
            audio = idx == 0
            pts = [req['start'] + j * .125 for j in range(4)]
            stats = dict(mode='video_audio' if audio else 'video', audio_tokens=2 if audio else 0,
                         decoded_samples=8000 if audio else 0, has_audio=audio, pts=pts, media_reused=hit,
                         device=model.device, dtype=model.dtype, elapsed_s=.01, input_tokens=5, output_tokens=1,
                         batch_size=2, batch_index=idx, **budget.stats())
            result.append(dict(text=req['prompt'], stats=stats))
        if mode == 'bad-order':
            result.reverse()
        if mode == 'bad-audio':
            result[1]['stats']['audio_tokens'] = 4
        if mode == 'missing-silent-samples':
            del result[1]['stats']['decoded_samples']
        if mode == 'zero-output':
            result[0]['stats']['output_tokens'] = 0
        if mode == 'first-eos':
            result[0]['text'] = ''  # The first EOS still counts as one generated token.
        return result

    def load(path, *args, **kwargs):
        if Path(path).name == 'wemm_batch.py':
            assert Path(path) == sibling
            (root / f'loaded-{os.getpid()}').touch(exist_ok=False)
            return {'generate_two': generate_two}
        return original(path, *args, **kwargs)

    runpy.run_path = load
    original(str(Path(__file__).with_name('test_win_pool.py')), run_name='__main__')
    raise AssertionError('fixture should exit with worker')


if __name__ == '__main__' and sys.flags.isolated and len(sys.argv) > 2 and sys.argv[1].isdigit():
    _fixture()

if __package__:
    from . import test_win_pool as fixture
else:
    import test_win_pool as fixture
from highlight_agent.agent import acceleration as accel, wemm_runtime as rt


class CUDABudgetTests(unittest.TestCase):
    def setUp(self):
        from highlight_agent.agent import wemm_worker as worker
        self.worker = worker
        self.cuda = cuda = Mock()
        cuda.get_per_process_memory_fraction.side_effect = lambda _: cuda.set_per_process_memory_fraction.call_args.args[0]
        self.budget = worker._Budget(cuda)

    def measure(self, total, free, own):
        self.cuda.mem_get_info.return_value = (free << 20, total << 20)
        self.cuda.memory_reserved.return_value = self.cuda.max_memory_reserved.return_value = own << 20
        self.cuda.max_memory_allocated.return_value = (own - 10) << 20

    def receipt(self):
        self.budget.begin()
        stats = dict(device='cuda:0', dtype='torch.bfloat16', **self.budget.stats())
        rt._device_stats(stats, 'cuda')
        return stats

    def test_small_card_and_invalid_receipts(self):
        self.measure(8192, 7808, 0)
        self.budget.begin()
        self.measure(8192, 1152, 6656)  # own pool isn't free, but still part of the same allowance
        stats = self.receipt()
        self.assertEqual(stats['budget_mib'], 7808 - 512)
        self.assertGreater(stats['allocator_fraction'], .8)
        for key, value in [('free_before_mib', 200), ('free_after_mib', 8193), ('free_after_mib', 0),
                           ('reserved_before_mib', True), ('reserved_before_mib', 7000), ('budget_mib', 8100),
                           ('allocator_fraction', float('nan')), ('allocator_fraction', .25),
                           ('peak_reserved_mib', stats['budget_mib'] + 2), ('peak_allocated_mib', 0)]:
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                rt._device_stats(dict(stats, **{key: value}), 'cuda')

    def test_pressure_only_narrows_even_after_recovery(self):
        self.measure(49152, 35000, 6900)
        initial = self.receipt()
        self.assertGreater(initial['budget_mib'], 10 * 1024)
        self.measure(49152, 2500, 6900)
        narrow = self.receipt()
        self.assertLess(narrow['budget_mib'], initial['budget_mib'])
        self.measure(49152, 35000, 6900)
        self.assertEqual(self.receipt()['budget_mib'], narrow['budget_mib'])
        client = rt.WeMMRuntime(Path.cwd())
        client._cuda_window(initial)
        client._cuda_window(narrow)
        for bad in (initial, dict(narrow, total_mib=50000)):
            with self.assertRaises(RuntimeError):
                client._cuda_window(bad)
        self.measure(49152, 100, 6900)
        with self.assertRaises(self.worker._CudaUnavailable):
            self.budget.begin()

    def test_bad_samples_and_allocator_readback(self):
        for total, free, own in [(0, 0, 0), (24000, -1, 0), (24000, 20000, 6000), (8000, 9000, 0)]:
            self.measure(total, free, own)
            with self.assertRaises(RuntimeError):
                self.budget.begin()
        self.cuda.set_per_process_memory_fraction.assert_not_called()
        self.measure(24000, 17000, 0)
        self.cuda.get_per_process_memory_fraction.side_effect = None
        self.cuda.get_per_process_memory_fraction.return_value = .01
        with self.assertRaises(RuntimeError):
            self.budget.begin()

    def test_internvl_does_not_inherit_wemm_weight_floor(self):
        from highlight_agent.agent import internvl_runtime as intern
        self.measure(6144, 5600, 0)
        with self.assertRaises(self.worker._CudaUnavailable):
            self.budget.begin()
        budget = self.worker._Budget(self.cuda, minimum=5 << 30)
        budget.begin()
        self.measure(6144, 1000, 4600)
        stats = budget.stats()
        self.assertEqual(intern._gpu_stats(stats), stats)
        with self.assertRaises(RuntimeError):
            intern._gpu_stats(dict(stats, peak_reserved_mib=5600))

    @unittest.skipUnless(sys.platform == 'linux', 'Qwen uses the Linux llama-server runtime')
    def test_qwen_full_offload_and_guard(self):
        from highlight_agent.agent import qwen_runtime as qwen
        mask = 'GPU-12345678-0000-0000-0000-000000000001'
        with patch.object(qwen.subprocess, 'run') as run:
            def sample(gpu, total, free, identity=mask):
                run.return_value.stdout = f'{identity}, {total}, {free}'
                qwen._sample({'CUDA_VISIBLE_DEVICES': mask}, gpu)

            with self.assertRaises(qwen._GPUUnavailable):
                sample(dict(required_mib=4000), 32768, 3100)
            for total, free in ((6144, 5600), (49152, 40000)):
                gpu = dict(required_mib=4000)
                sample(gpu, total, free)
                self.assertTrue(4000 <= gpu['budget_mib'] < free)
                sample(gpu, total, free - 4000)
                self.assertEqual(gpu['peak_delta_mib'], 4000)
                with self.assertRaises(RuntimeError):
                    sample(gpu, total, free, mask[:-1] + '2')
                with self.assertRaises(RuntimeError):
                    sample(gpu, total + 1, free)
                with self.assertRaises(RuntimeError):
                    sample(gpu, total, free - gpu['budget_mib'] - 1)
            self.assertGreater(gpu['budget_mib'], 10 * 1024)

    @unittest.skipUnless(sys.platform in ('win32', 'linux'), 'CUDA selection')
    def test_only_auto_may_try_cpu_before_question(self):
        mask = 'GPU-12345678-0000-0000-0000-000000000001'
        card = accel.Device(accel._key('cuda', mask), 'Test', 'cuda', 1, mask)
        for choice in (card.key, 'auto'):
            event = threading.Event()
            client = rt.WeMMRuntime(Path.cwd(), event)
            with patch.object(accel, 'inventory', return_value=(card,)), patch.object(rt, '_WINDOWS', False), \
                    patch.object(client, '_start', side_effect=[rt._CudaUnavailable('busy'), None]) as start:
                accel.bind(event, choice)
                if choice == 'auto':
                    client._start_wemm()
                    self.assertEqual([c.args[0] for c in start.call_args_list], [mask, ''])
                else:
                    with self.assertRaises(accel.DeviceError):
                        client._start_wemm()
                    start.assert_called_once_with(mask)


@unittest.skipUnless(sys.platform == 'win32', 'Windows isolated transport fixture')
class BatchRuntimeTests(unittest.TestCase):
    wait = fixture.WindowsPoolTests.wait
    gone = fixture.WindowsPoolTests.gone
    idle = fixture.WindowsPoolTests.idle

    def setUp(self):
        fixture.WindowsPoolTests.setUp(self)
        self.enterContext(patch.object(rt, '_WORKER', Path(__file__).resolve()))
        self.video = self.root / '测试 文件.mp4'
        self.video.touch()

    def rows(self, first='one', length=192):
        return [dict(prompt=p, video=str(self.video), start=float(i), end=float(i + 1), audio=True,
                     audio_only=False, max_frames=16, max_new_tokens=length, peak_t=None)
                for i, p in enumerate((first, 'private-two'))]

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_cold_protocol_decline_and_single_afterwards(self):
        with patch.dict(os.environ, HIGHLIGHT_WIN_WARM='0'), rt.WeMMRuntime(self.root) as client:
            self.assertIsNone(client.ask_batch(self.rows('decline')))
            self.assertEqual(client.ask('independent'), 'independent')
            rows = self.rows()
            original = deepcopy(rows)
            result = client.ask_batch(rows)
            self.assertEqual(rows, original)
            self.assertEqual([r['text'] for r in result], ['one', 'private-two'])
            self.assertEqual([r['stats']['batch_index'] for r in result], [0, 1])
            self.assertTrue(all(not r['stats']['media_reused'] for r in result))
            self.assertEqual(client.last_stats, {})
            match = client.ask_batch(self.rows('match', 256))
            self.assertTrue(all(r['stats']['media_reused'] for r in match))
            self.assertEqual(client.ask('tail'), 'tail')
        self.assertEqual(len(list(self.root.glob('loaded-*'))), 1)
        self.assertNotIn('private-two', (self.root / 'test_batch_runtime.log').read_text(encoding='utf8'))

    def test_pool_hit_resets_both_slots_and_state(self):
        rt.prefetch_wemm()
        self.idle()
        with rt.warm_session(self.root / 'a') as first:
            self.assertIn('ask_batch', dir(first))
            first.ask_batch(self.rows())
            self.assertTrue(first.ask_batch(self.rows('match', 256))[1]['stats']['media_reused'])
        with rt.warm_session(self.root / 'b') as second:
            self.assertEqual(first.pid, second.pid)
            self.assertTrue(second.info['model_cache_hit'])
            with self.assertRaisesRegex(RuntimeError, '关闭'):
                first.ask_batch(self.rows('stale'))
            self.assertEqual(second.ask('test clean KV'), 'test clean KV')
            results = second.ask_batch(self.rows('new'))
            self.assertTrue(all(not r['stats']['media_reused'] for r in results))
        self.assertEqual(len(list(self.root.glob('loaded-*'))), 1)
        self.assertEqual(len((self.root / 'dispatch').read_text().splitlines()), 3)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_worker_failure_and_malformed_reply_never_replay(self):
        for mode in ('error', 'bad-empty', 'bad-audio', 'bad-order'):
            with self.subTest(mode=mode), self.assertRaises(RuntimeError) as caught:
                with rt.WeMMRuntime(self.root) as client:
                    client.ask_batch(self.rows(mode))
            self.assertNotIn('private-two', str(caught.exception))
            self.assertIsNotNone(client.returncode)
        self.assertNotIn('private-two', (self.root / 'test_batch_runtime.log').read_text(encoding='utf8'))
        self.assertEqual(len((self.root / 'dispatch').read_text().splitlines()), 4)
        self.assertFalse((self.root / 'requests').exists())

    def test_pool_cancel_and_malformed_evict(self):
        for mode, error in (('stall', '取消'), ('bad-audio', '批量')):
            event = threading.Event()
            with self.assertRaisesRegex(RuntimeError, error):
                with rt.warm_session(self.root, event) as client:
                    if mode == 'stall':
                        threading.Timer(.2, event.set).start()
                    client.ask_batch(self.rows(mode))
            self.gone()
        self.assertEqual(len((self.root / 'dispatch').read_text().splitlines()), 2)

    def test_bad_inputs_and_cpu_no_ipc(self):
        bad = [self.rows()[:1], tuple(self.rows()), [self.rows()[0]] * 2]
        for change in (dict(audio=False), dict(audio_only=True), dict(extra=1), dict(prompt='  '),
                       dict(start=float('nan')), dict(max_new_tokens=256), dict(max_frames=24),
                       dict(video=str(self.root / 'other.mp4')), dict(peak_t=.5)):
            rows = self.rows()
            rows[1].update(change)
            bad.append(rows)
        for name in ('https://invalid.example/video', r'\\invalid.example\share\video.mp4'):
            bad.append([dict(row, video=name) for row in self.rows()])
        for rows in bad:
            client = self.dummy()
            with self.assertRaises(ValueError):
                client.ask_batch(rows)
            self.assertTrue(client._closed.is_set())
        client = self.dummy()
        client._wemm_device = accel._CPU
        self.assertIsNone(client.ask_batch(self.rows()))
        self.assertFalse(client._closed.is_set())

    def test_bad_counts_close_cold_and_pool_without_delivery_or_replay(self):
        dispatch = self.root / 'dispatch'
        for pooled in (False, True):
            for mode in ('missing-silent-samples', 'zero-output'):
                with self.subTest(pooled=pooled, mode=mode):
                    before = dispatch.read_text().splitlines() if dispatch.exists() else []
                    if pooled:
                        rt.prefetch_wemm()
                        slot = self.idle()
                    with (rt.warm_session(self.root) if pooled else rt.WeMMRuntime(self.root)) as client:
                        owner = slot if pooled else client
                        self.assertEqual(client.pid, owner.pid)
                        delivered = []
                        with self.assertRaisesRegex(RuntimeError, '批量'):
                            delivered.extend(client.ask_batch(self.rows(mode)))
                        self.assertEqual(delivered, [])
                        self.assertEqual(client.last_stats, {})
                        self.assertTrue(owner._closed.is_set())
                        self.assertIsNotNone(owner.returncode)  # before __exit__ can close it
                        with self.assertRaisesRegex(RuntimeError, '关闭'):
                            client.ask_batch(self.rows())
                    self.gone()
                    self.assertEqual(dispatch.read_text().splitlines(), before + [str(client.pid)])
                    self.assertFalse((self.root / 'requests').exists())

    def test_batch_count_boundaries_and_legacy_silent_single(self):
        with rt.WeMMRuntime(self.root) as owner:
            good = owner.ask_batch(self.rows('first-eos'))
        self.assertEqual(good[0]['text'], '')
        self.assertEqual(good[0]['stats']['output_tokens'], 1)
        self.assertEqual(good[1]['stats']['decoded_samples'], 0)
        for idx, invalid in enumerate(((-1, 0, True, 1.0), (-1, 1, False, True, 0.0))):
            for key, values in (('decoded_samples', invalid), ('output_tokens', (-1, 0, True, 1.0, 193))):
                for value in ('missing', *values):
                    with self.subTest(row=idx, key=key, value=value):
                        rows = deepcopy(good)
                        if value == 'missing':
                            del rows[idx]['stats'][key]
                        else:
                            rows[idx]['stats'][key] = value
                        client = self.dummy()
                        with patch.object(client, '_exchange', return_value={'rows': rows}) as exchange:
                            with self.assertRaisesRegex(RuntimeError, '批量'):
                                client.ask_batch(self.rows())
                            exchange.assert_called_once()
                        self.assertTrue(client._closed.is_set())
                        self.assertEqual(client.last_stats, {})
        client = self.dummy()
        good[1]['stats']['output_tokens'] = 192
        with patch.object(client, '_exchange', return_value={'rows': good}):
            self.assertEqual(client.ask_batch(self.rows()), good)
        silent = deepcopy(good[1])
        for key in ('batch_size', 'batch_index', 'decoded_samples', 'output_tokens'):
            del silent['stats'][key]
        with patch.object(client, '_exchange', return_value=silent):
            self.assertEqual(client.ask('legacy', video=self.video), silent['text'])

    def dummy(self):
        client = rt.WeMMRuntime(self.root)
        client._proc = object()
        client.info = dict(device='cuda:0', dtype='torch.bfloat16')
        client._wemm_device = self.device
        client._stop_worker = lambda: None
        client._exchange = lambda *a: self.fail('unexpected IPC')
        return client

    def test_all_rows_validated_before_delivery(self):
        with rt.WeMMRuntime(self.root) as owner:
            good = owner.ask_batch(self.rows())
        replies = [{}, {'rows': None}, {'rows': good[:1]}, {'rows': [], 'error': 'bad'},
                   {'rows': [good[0], {'text': 'missing'}]}]
        for key, value in (('batch_index', True), ('batch_size', 3), ('pts', [0., .1, .2, .3]),
                           ('input_tokens', 0), ('elapsed_s', float('nan')), ('output_tokens', 193),
                           ('peak_reserved_mib', good[0]['stats']['budget_mib'] + 2), ('device', 'cpu'),
                           ('free_after_mib', good[0]['stats']['free_after_mib'] - 1), ('dtype', 'torch.float16'),
                           ('has_audio', 0), ('skip_reason', 'digital_silence')):
            rows = deepcopy(good)
            rows[1]['stats'][key] = value
            replies.append({'rows': rows})
        for reply in replies:
            client = self.dummy()
            client._exchange = lambda *args: reply
            with self.assertRaises(RuntimeError):
                client.ask_batch(self.rows())
            self.assertTrue(client._closed.is_set())
            self.assertEqual(client.last_stats, {})


if __name__ == '__main__':
    unittest.main()
