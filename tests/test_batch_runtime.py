"""Windows native batch transport. The isolated fixture has no model, GPU or network."""
from copy import deepcopy
import os
from pathlib import Path
import runpy
import sys
import threading
import time
import unittest
from unittest.mock import patch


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
                           ('peak_reserved_mib', 9000), ('device', 'cpu'), ('dtype', 'torch.float16'),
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
