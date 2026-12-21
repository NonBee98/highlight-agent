"""Batch preflight → single requests, with synthetic evidence and no inference libraries."""
from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

from highlight_agent.agent import wemm_worker as worker


class Wave(list):
    nbytes = 4

    def copy(self):
        return Wave(self)


class Inputs(dict):
    input_ids = NS(shape=(1, 2))
    media_metadata = [dict(sampled_frames=4, audio_tokens=1, grid=[2, 2, 2])]

    def to(self, **kwargs):
        return self


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'stub.bin'
        self.path.write_bytes(b'x')
        self.rows = [dict(video=str(self.path), start=t, end=t + 1, peak_t=None, max_frames=16,
                          audio=True, audio_only=False, prompt='observe', max_new_tokens=192)
                     for t in (0., 1.)]
        self.cache = {}
        self.decoded = []
        self.enterContext(patch.multiple(worker, _NATIVE=True, _native={'open_local': lambda p: p.open('rb')},
                                         _decode_media=self.decode))
        self.generate = Mock(return_value=[('A', 1), ('B', 1)])
        self.enterContext(patch.dict(worker._batch_generator().__globals__, _row=self.row, _collate=lambda *_: {},
                                     _workspace_bytes=lambda *_: 2, _generate=self.generate))
        self.torch = NS(bfloat16='torch.bfloat16', inference_mode=nullcontext)
        self.model = NS(device='cuda:0', dtype=self.torch.bfloat16, training=False, model=NS(),
                        config=NS(image_token_id=1, video_token_id=2, audio_token_id=3, vision_start_token_id=4),
                        generation_config=NS(num_beams=1, eos_token_id=5),
                        generate=Mock(return_value=MagicMock()))
        self.prompts = []
        self.processor = NS(tokenizer=NS(pad_token_id=0, decode=lambda *_a, **_k: self.prompts[-1]),
                            apply_chat_template=self.template)
        self.budget = NS(begin=Mock(), stats=lambda: {}, limit=1, total=2 << 30,
                         cuda=NS(memory_reserved=lambda _: 0, memory_allocated=lambda _: 0))

    def decode(self, fp, req, stats):
        t = req['start']
        self.decoded.append(t)
        stats.update(pts=[t + i / 4 for i in range(4)], has_audio=True)
        return dict(type='video_audio', video=bytes([int(t)]), audio=(Wave([t]), 16000))

    def row(self, processor, cfg, req, media, slot):
        stats = {}
        item = media(req, stats, cache=slot)
        item['audio'][0][0] = -1
        stats['pts'].clear()
        return {}, stats

    def template(self, messages, **kwargs):
        item, question = messages[0]['content']
        self.prompts.append(question['text'])
        self.assertEqual(item['audio'][0], [item['video'][0]])
        item['audio'][0][0] = -2
        pixel = NS(item=lambda: 0)
        return Inputs(audio_feature=NS(numel=lambda: 1), pixel_values_videos=NS(min=lambda: pixel, max=lambda: pixel))

    def pair(self, rows=None):
        req = dict(op='ask_batch', rows=rows or self.rows)
        return worker._batch_answer(self.torch, self.processor, self.model, self.budget, req, self.cache)['rows']

    def media(self, row):
        stats = {}
        worker._media(row, stats, cache=self.cache)
        return stats.get('media_reused')

    def test_fallback(self):
        for retry_batch in (False, True):
            with self.subTest(retry_batch=retry_batch):
                self.cache.clear()
                self.decoded.clear()
                self.prompts.clear()
                self.model.generate.reset_mock()
                hits = []
                for tokens in (192, 256):
                    rows = [dict(row, max_new_tokens=tokens, prompt=f'{tokens}/{i}')
                            for i, row in enumerate(self.rows)]
                    if tokens == 192 or retry_batch:
                        self.assertEqual(self.pair(rows), [])
                    for row in rows:
                        result = worker._ask(self.torch, self.processor, self.model, self.budget,
                                             row, media_cache=self.cache)
                        self.assertEqual(result['text'], row['prompt'])
                        self.assertEqual(result['stats']['pts'], [row['start'] + i / 4 for i in range(4)])
                        result['stats']['pts'].clear()
                        hits.append(result['stats']['media_reused'])
                self.generate.assert_not_called()
                self.assertEqual(self.model.generate.call_count, 4)
                self.assertEqual(self.decoded, [0., 1.])
                self.assertEqual(hits, [True] * 4)
                self.assertEqual(set(self.cache), {0, 1})
                self.assertEqual([len(slot) for slot in self.cache.values()], [1, 1])

    def test_batch_success_and_generation_error(self):
        self.budget.limit = 1 << 30
        for expected in (False, True):
            self.assertEqual([r['stats']['media_reused'] for r in self.pair()], [expected] * 2)
        self.assertEqual(self.decoded, [0., 1.])
        self.generate.side_effect = RuntimeError('out of memory')
        with self.assertRaises(RuntimeError):
            self.pair()
        self.assertEqual(self.generate.call_count, 3)
        self.model.generate.assert_not_called()

    def test_identity_miss_returns_to_one_slot(self):
        other = self.path.with_name('other.bin')
        other.write_bytes(b'x')
        for update in (dict(start=.01), dict(end=.99), dict(max_frames=8), dict(peak_t=.5), dict(video=str(other))):
            with self.subTest(update=update):
                self.pair()
                changed = dict(self.rows[0], **update)
                self.assertIs(self.media(changed), False)
                self.assertEqual(len(self.cache), 1)
                self.assertIs(self.media(changed), True)
                self.assertIs(self.media(self.rows[1]), False)

    def test_file_change(self):
        self.pair()
        self.path.write_bytes(b'xx')
        self.assertIs(self.media(self.rows[0]), False)
        self.pair()
        with patch.object(Path, 'stat', return_value=self.path.parent.stat()):
            with self.assertRaisesRegex(RuntimeError, '文件已变化'):
                self.media(self.rows[1])
        self.assertFalse(self.cache)

    def test_capacity_and_ineligible_requests(self):
        self.assertEqual(worker._MEDIA_CACHE_BYTES, 32 << 20)
        self.enterContext(patch.object(worker, '_MEDIA_CACHE_BYTES', 4))  # 1 video byte + 4 audio bytes
        self.pair()
        self.assertEqual(self.cache, {0: {}, 1: {}})
        self.assertIs(self.media(self.rows[0]), False)
        self.assertFalse(self.cache)
        worker._MEDIA_CACHE_BYTES = 5
        for update in (dict(audio=False), dict(audio_only=True)):
            self.pair()
            self.assertTrue(all(self.cache.values()))
            self.assertIsNone(self.media(dict(self.rows[0], **update)))
            self.assertFalse(self.cache)

    def test_reversed_singles_do_not_replace_slots(self):
        self.pair()
        for row in reversed(self.rows):
            self.assertIs(self.media(row), True)
        self.assertEqual(self.decoded, [0., 1.])
        self.assertEqual(set(self.cache), {0, 1})

    def test_warm_task_boundary_drops_both_slots(self):
        requests = []
        for generation in (1, 2):
            requests.extend([dict(op='begin_task', generation=generation), dict(op='ask_batch', rows=self.rows),
                             *self.rows, dict(op='end_task', generation=generation)])
        # Simulate the warm protocol, not the host filesystem's stat fields.
        stream = NS(argv=['worker', '42', 'cuda'], platform=sys.platform, stderr=StringIO(),
                    stdin=map(json.dumps, requests))
        self.torch.__version__ = 'fixture'
        self.torch.cuda = NS(get_device_name=lambda device: 'test')
        self.model.config._attn_implementation = 'sdpa'
        loaded = self.torch, self.processor, self.model, self.budget
        transformers = NS(AutoProcessor=NS(from_pretrained=Mock(return_value=self.processor)))
        sent = []
        with patch.multiple(worker, sys=stream, _win_warm=lambda: True, _win_guard=NS(active=Mock(), exclusive=lambda: True),
                            _isolate=Mock(), _load=Mock(return_value=loaded), _win_check_sources=Mock(),
                            _shared={'available_ram': lambda: 4 << 30}, _win_reset=Mock(),
                            _native=dict(worker._native, _POLICIES={sys.platform: 'test'})), \
                patch.object(worker.runpy, 'run_path', return_value={'check_visible': Mock()}), \
                patch.dict(sys.modules, transformers=transformers):
            self.assertEqual(worker._serve(sent.append), 0)
        self.assertEqual([r['stats']['cache_size'] for r in sent if r.get('text') == 'end_task'], [0, 0])
        self.assertEqual(self.decoded, [0., 1., 0., 1.])
        self.assertEqual(self.model.generate.call_count, 4)
