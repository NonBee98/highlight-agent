"""CPU-only two-row worker contract. No Torch, Transformers, media or model weights."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np


_SRC = Path(__file__).resolve().parents[1] / 'src'
with patch.object(sys, 'path', [str(_SRC), *sys.path]):
    kernel = runpy.run_path(str(_SRC / 'highlight_agent/agent/wemm_batch.py'))


class Tensor(np.ndarray):
    def new_full(self, size, fill):
        return np.full(size, fill, dtype=self.dtype).view(Tensor)

    def numel(self):
        return self.size

    def element_size(self):
        return self.itemsize


def tensor(data):
    return np.asarray(data).view(Tensor)


TORCH = NS(bfloat16='torch.bfloat16', inference_mode=nullcontext,
           cat=lambda parts, dim: np.concatenate(parts, axis=dim).view(Tensor))


class Feature(dict):
    def __init__(self, data):
        super().__init__(data)

    def to(self, *, device, dtype):
        assert (device, dtype) == ('cuda:0', TORCH.bfloat16)
        return self


class Budget:
    """Counters only, including a pool where not every unused byte is releasable."""
    def __init__(self):
        self.cuda = self
        self.limit = 7_775_000_000
        self.reserved = self.allocated = 6_600_000_000
        self.reclaim = 0
        self.calls = []

    def begin(self):
        self.calls.append('begin')

    def memory_reserved(self, device):
        assert device == 0
        return self.reserved

    def memory_allocated(self, device):
        assert device == 0
        return self.allocated

    def empty_cache(self):
        self.calls.append('release')
        self.reserved -= self.reclaim

    def stats(self):
        self.calls.append('stats')
        return dict(peak_reserved_mib=6400, budget_mib=self.limit >> 20)


class Processor:
    def __init__(self):
        self.tokenizer = NS(pad_token_id=0, decode=self.decode)
        self.prompts, self.decoded = [], []
        self.mutate = None

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        self.decoded.append(ids.tolist())
        return str(ids[0])

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, return_dict=True, return_tensors='pt',
                              add_generation_prompt=True, enable_thinking=False,
                              videos_kwargs=dict(do_rescale=True, rescale_factor=1 / 255.0))
        message, = messages
        item, question = message['content']
        assert message['role'] == 'user' and question['type'] == 'text'
        i = item['video']
        self.prompts.append((i, question['text']))
        audio = item['type'] == 'video_audio'
        grid = [i, 2, 4]
        tokens = [8, 9] + [61, 62, 62, 63] * i + [64] * (i if audio else 0) + [i]
        mask = [int(i != 1)] + [1] * (len(tokens) - 1)
        f = Feature(dict(input_ids=tensor([tokens]), attention_mask=tensor([mask]),
                         video_grid_thw=tensor([grid]), pixel_values_videos=tensor([[float(i)]] * (8*i))))
        if audio:
            assert item['audio'] == (i, 16000)
            f['audio_feature'] = tensor([[float(i)]] * i)
        f.media_metadata = [dict(sampled_frames=4, grid=grid, audio_tokens=i if audio else 0, segments=i)]
        if self.mutate:
            self.mutate(f, i)
        return f


class Model:
    def __init__(self):
        self.device, self.dtype, self.training = 'cuda:0', TORCH.bfloat16, False
        self.model = NS(rope_deltas='old')
        self.generation_config = NS(num_beams=1, pad_token_id=7, eos_token_id=[97, 98])
        self.config = NS(vision_start_token_id=61, video_token_id=62, audio_token_id=64, image_token_id=65,
                         vision_config=NS(spatial_merge_size=2, hidden_size=32),
                         audio_config=NS(max_source_positions=64, d_model=16),
                         text_config=NS(max_position_embeddings=16384, layer_types=['full_attention', 'linear_attention'],
                                        linear_num_value_heads=1, linear_key_head_dim=8, linear_value_head_dim=8,
                                        num_attention_heads=4, num_key_value_heads=1, head_dim=8,
                                        intermediate_size=128, hidden_size=32))
        self.calls = []
        self.fault = None

    def generate(self, *, max_new_tokens, do_sample, use_cache, disable_compile, logits_to_keep, **batch):
        assert not do_sample and use_cache and disable_compile and logits_to_keep == 1
        assert self.model.rope_deltas is None
        self.model.rope_deltas = 'current'
        self.calls.append((max_new_tokens, batch))
        ids = batch['input_ids']
        if self.fault == 'shape':
            return ids[:1]
        if self.fault:
            raise RuntimeError(self.fault)
        return TORCH.cat([ids, tensor([[ids[0, -1], 97, 0, 0], [ids[1, -1], 4, 5, 98]])], dim=1)


class BatchKernelTests(unittest.TestCase):
    def setUp(self):
        self.processor, self.model, self.budget = Processor(), Model(), Budget()
        self.rows = [dict(video=str(_SRC / 'local.mp4'), start=float(i), end=i + 1., prompt=f'question-{i}', audio=True,
                          audio_only=False, max_frames=16, peak_t=None, max_new_tokens=192) for i in (1, 2)]
        self.cache, self.silent, self.hits = {('old',): 0}, set(), []
        self.clock = 0.

    def media(self, req, stats, *, cache):
        self.clock += 1.
        i = int(req['start'])
        key = req['video'], req['start'], req['end']
        hit = key in cache
        self.hits.append(hit)
        if not hit:
            cache.clear()
            cache[key] = i
        stats.update(start=req['start'], end=req['end'], pts=[i + j / 8 for j in (1, 3, 5, 7)],
                     media_reused=hit, has_audio=i not in self.silent)
        if i in self.silent:
            return dict(type='video', video=cache[key])
        stats.update(audio_samples=16000, decoded_samples=15990, audio_rms=.25)
        return dict(type='video_audio', video=cache[key], audio=(i, 16000))

    def pair(self):
        return kernel['generate_two'](TORCH, self.processor, self.model, self.budget, self.rows, self.media, self.cache)

    def test_observe_match_and_task_reset(self):
        original = copy.deepcopy(self.rows)
        with patch.object(kernel['time'], 'monotonic', side_effect=lambda: self.clock):
            result = self.pair()
        self.assertEqual(self.rows, original)
        self.assertEqual([r['text'] for r in result], ['1', '2'])
        self.assertEqual(self.processor.decoded, [[1, 97], [2, 4, 5, 98]])
        self.assertNotIn('question-', json.dumps(result, allow_nan=False))
        stats = [r['stats'] for r in result]
        self.assertEqual(sum(s['elapsed_s'] for s in stats), self.clock)
        self.assertEqual([s['input_tokens'] for s in stats], [8, 13])
        self.assertEqual([s['output_tokens'] for s in stats], [2, 4])
        for j, s in enumerate(stats):
            self.assertEqual((s['batch_size'], s['batch_index'], s['device'], s['dtype']), (2, j, 'cuda:0', TORCH.bfloat16))
            self.assertEqual((s['mode'], s['has_audio'], s['decoded_samples']), ('video_audio', True, 15990))
            self.assertEqual((s['audio_tokens'], s['grid'], s['pixel_range']), (j+1, [j+1, 2, 4], [j+1, j+1]))
            self.assertEqual((s['pts'][0], s['media_s'], s['peak_reserved_mib']), (j + 1.125, 1., 6400))
        maximum, batch = self.model.calls[0]
        self.assertEqual(maximum, 192)
        self.assertEqual(batch['input_ids'][0].tolist(), [0]*5 + [8, 9, 61, 62, 62, 63, 64, 1])
        self.assertEqual(batch['attention_mask'].tolist(), [[0]*6 + [1]*7, [1]*13])
        self.assertEqual(batch['video_grid_thw'].tolist(), [[1, 2, 4], [2, 2, 4]])
        self.assertEqual(batch['pixel_values_videos'][:, 0].tolist(), [1]*8 + [2]*16)
        self.assertEqual(batch['audio_feature'][:, 0].tolist(), [1, 2, 2])
        for req in self.rows:
            req.update(max_new_tokens=256, prompt='match-' + req['prompt'])
        self.pair()
        self.assertEqual(self.processor.prompts, [(1, 'question-1'), (2, 'question-2'),
                                                   (1, 'match-question-1'), (2, 'match-question-2')])
        self.assertEqual(self.model.calls[-1][0], 256)
        self.assertEqual([list(slot.values()) for slot in self.cache.values()], [[1], [2]])
        self.rows.reverse()
        self.assertEqual([r['text'] for r in self.pair()], ['2', '1'])
        self.cache.clear()  # worker end_task
        self.pair()
        self.assertEqual(self.hits, [False, False, True, True, False, False, False, False])
        self.assertEqual(self.budget.calls, ['begin', 'stats']*4)
        self.assertIsNone(self.model.model.rope_deltas)

    def test_silent_rows_pad_fallback_and_scalar_eos(self):
        self.processor.tokenizer.pad_token_id = None
        self.model.generation_config.eos_token_id = 97
        self.silent.add(1)
        a, b = self.pair()
        self.assertEqual((a['stats']['mode'], a['stats']['decoded_samples'], a['stats']['audio_tokens']), ('video', 0, 0))
        self.assertEqual(b['stats']['output_tokens'], 4)  # no EOS in this row
        batch = self.model.calls[-1][1]
        self.assertEqual(batch['input_ids'][0, 0], 7)
        self.assertEqual(batch['audio_feature'][:, 0].tolist(), [2, 2])
        self.silent.add(2)
        self.pair()
        self.assertNotIn('audio_feature', self.model.calls[-1][1])

    def test_unsupported_pairs_never_decode_or_infer(self):
        for attr, value in [('device', 'cpu'), ('dtype', 'float16'), ('training', True)]:
            with patch.object(self.model, attr, value):
                self.assertIsNone(self.pair())
        with patch.object(self.processor.tokenizer, 'pad_token_id', 64):
            self.assertIsNone(self.pair())
        with patch.object(self.model.generation_config, 'num_beams', 2):
            self.assertIsNone(self.pair())
        for change in [dict(max_new_tokens=256), dict(audio=False), dict(audio_only=True), dict(video=None),
                       dict(video=str(_SRC / 'other.mp4')), dict(start=1., end=2.), dict(max_frames=12), dict(peak_t=2.5)]:
            with patch.dict(self.rows[1], change):
                self.assertIsNone(self.pair())
        self.assertFalse(self.hits or self.model.calls or self.budget.calls)

    def test_bad_row_cannot_borrow_from_other_row(self):
        for mutate in [lambda f, i: f.pop('audio_feature'),
                       lambda f, i: f.media_metadata[0].update(segments=99),
                       lambda f, i: f.media_metadata[0].update(sampled_frames=3),
                       lambda f, i: f.media_metadata[0].update(audio_tokens=3-i),  # same batch total
                       lambda f, i: f['video_grid_thw'].__setitem__((0, 0), 3-i),
                       lambda f, i: f['pixel_values_videos'].__setitem__((0, 0), float('nan')),
                       lambda f, i: f['input_ids'].__setitem__((0, 2), 7),
                       lambda f, i: f['input_ids'].__setitem__((0, 4), 65),
                       lambda f, i: f['attention_mask'].__setitem__((0, -1), 0),
                       lambda f, i: f['attention_mask'].__setitem__((0, 1), 2),
                       lambda f, i: f['attention_mask'].__setitem__((0, slice(0, 4)), 0),
                       lambda f, i: f.update(extra=tensor([1]))]:
            with self.subTest(line=mutate.__code__.co_firstlineno):
                self.processor.mutate = mutate
                with self.assertRaises(RuntimeError):
                    self.pair()
        self.processor.mutate = None
        with patch.object(self.model.config.text_config, 'max_position_embeddings', 201):
            with self.assertRaises(RuntimeError):
                self.pair()
        for change in [dict(start=float('nan')), dict(max_frames=0), dict(audio_only2=False),
                       dict(max_new_tokens=True), dict(video='relative.mp4'), dict(start=1)]:
            with patch.dict(self.rows[1], change), self.assertRaises(RuntimeError):
                self.pair()
        self.assertFalse(self.model.calls or self.budget.calls)
        self.assertIsNone(self.model.model.rope_deltas)

    def test_second_clip_must_supply_its_own_pts_and_audio(self):
        original = self.media

        def media(req, stats, *, cache):
            item = original(req, stats, cache=cache)
            if req is self.rows[1]:
                stats.update(change)
            return item

        for change in [dict(pts=[1.1, 1.3, 1.5, 1.7]), dict(pts=[2.1, 2.3, 2.3, 2.7]),
                       dict(decoded_samples=0), dict(has_audio=False), dict(skip_reason='no_audio_stream')]:
            with self.subTest(change=change), patch.object(self, 'media', media), self.assertRaises(RuntimeError):
                self.pair()
        self.assertFalse(self.budget.calls or self.model.calls)

    def test_preflight_before_transfer_rechecks_only_idle_pool(self):
        b = self.budget
        b.reserved = b.limit - 1
        with patch.object(Feature, 'to', side_effect=AssertionError) as transfer:
            self.assertIsNone(self.pair())  # fragmented pool, nothing released
            transfer.assert_not_called()
        self.assertFalse(self.model.calls)
        self.assertEqual(b.calls, ['begin', 'release', 'stats'])
        self.assertIsNone(self.model.model.rope_deltas)
        b.reclaim = b.reserved - b.allocated
        self.assertEqual(len(self.pair()), 2)
        self.assertEqual(b.calls[-3:], ['begin', 'release', 'stats'])
        self.assertEqual(self.hits, [False, False, True, True])
        need = kernel['_workspace_bytes'](self.model.config, self.model.calls[0][1], 192)
        self.assertGreater(need, 128 << 20)
        b.allocated = b.reserved = b.limit - need - ((64 << 20) if sys.platform == 'win32' else 0) + 1
        self.assertIsNone(self.pair())
        self.assertEqual(b.calls[-2:], ['begin', 'stats'])
        b.allocated = b.reserved = b.reserved - 1
        self.assertEqual(len(self.pair()), 2)
        b.limit = (7_775_000_000 if sys.platform == 'win32' else 8_000_000_000) + 1
        with self.assertRaises(RuntimeError):
            self.pair()
        self.assertEqual(len(self.model.calls), 2)

    def _sdpa_fixture(self):
        self.budget.reserved, self.budget.allocated = 6_599_737_344, 6_576_864_256
        cfg = self.model.config
        cfg.vision_config.hidden_size = 1024
        cfg.audio_config = NS(max_source_positions=1500, d_model=1280)
        cfg.text_config = NS(max_position_embeddings=16384,
                             layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6,
                             linear_num_value_heads=16, linear_key_head_dim=128, linear_value_head_dim=128,
                             num_attention_heads=8, num_key_value_heads=2, head_dim=256,
                             intermediate_size=6144, hidden_size=2048)
        return cfg

    def test_windows_sdpa_preflight_after_overview(self):
        cfg = self._sdpa_fixture()
        # Shape-only views: reproduce the AV transfer cost without allocating the pixel buffer.
        def view(shape, dtype):
            return tensor(np.broadcast_to(np.zeros((), dtype=dtype), shape))

        batch = dict(input_ids=view((2, 2474), np.int64), attention_mask=view((2, 2474), np.int64),
                     pixel_values_videos=view((16128, 1536), np.float32), video_grid_thw=view((2, 3), np.int64),
                     audio_feature=view((2, 128, 3000), np.float32))
        workspace = kernel['_workspace_bytes']
        # Replace only the kernel's platform binding, not process-wide sys.platform.
        with patch.dict(workspace.__globals__, sys=NS(platform='linux')):
            self.assertEqual(workspace(cfg, batch, 192), 841_381_232)
        with patch.dict(workspace.__globals__, sys=NS(platform='win32')):
            need = workspace(cfg, batch, 192)
            self.assertFalse(kernel['_fits'](self.budget, need), need)
            # Scores, softmax, one broadcast mask and expanded Q/K/V must all fit at once.
            shared = 841_381_232 - 490_733_568  # old estimate minus the linear-attention peak
            self.assertGreaterEqual(need, shared + 4 * 2 * ((2 * 8 + 1) * 2474**2 + 3 * 8 * 2474 * 256))
            # Score-sized tensors scale with query heads, not the two KV heads.
            with patch.object(cfg.text_config, 'num_attention_heads', 6):
                self.assertGreaterEqual(need - workspace(cfg, batch, 192), 2 * 2 * 2474**2 * 2 * 4)

    def test_windows_sdpa_uses_padded_width_before_transfer(self):
        self._sdpa_fixture()

        def extend(f, i):
            # Both clips carry audio, but only one prompt sets the padded width.
            tokens = f['input_ids'][0].tolist()
            tokens = [64] * (300 - i) + tokens
            if i == 2:
                tokens = [8] * (width - len(tokens)) + tokens
            f['input_ids'] = tensor([tokens])
            f['attention_mask'] = tensor([[1] * len(tokens)])
            f.media_metadata[0]['audio_tokens'] = 300

        self.processor.mutate = extend
        with patch.dict(kernel['generate_two'].__globals__, sys=NS(platform='win32')):
            width = 2500
            with patch.object(Feature, 'to', autospec=True, side_effect=lambda f, **kw: f) as transfer:
                self.assertIsNone(self.pair())
                transfer.assert_not_called()
            self.assertFalse(self.model.calls)
            self.assertEqual(self.budget.calls, ['begin', 'stats'])
            width = 1536
            self.assertEqual([r['text'] for r in self.pair()], ['1', '2'])
            self.assertEqual(len(self.model.calls), 1)
            self.assertEqual(self.model.calls[0][1]['input_ids'].shape, (2, width))

    def test_failures_are_fatal_and_sanitized(self):
        for obj, method in [(self, 'media'), (self.processor, 'apply_chat_template'), (self.budget, 'begin'),
                            (Feature, 'to'), (self.processor.tokenizer, 'decode'), (self.budget, 'stats')]:
            with self.subTest(method=method), patch.object(obj, method, side_effect=RuntimeError('private')):
                with self.assertRaises(RuntimeError) as error:
                    self.pair()
                self.assertNotIn('private', str(error.exception))
                self.assertTrue(error.exception.__suppress_context__)
                self.assertIsNone(self.model.model.rope_deltas)
        self.assertEqual(len(self.model.calls), 2)
        for fault in ['shape', 'private CUDA out of memory']:
            self.model.fault = fault
            with self.assertRaises(RuntimeError) as error:
                self.pair()
            self.assertNotIn('private', str(error.exception))
            self.assertEqual(self.budget.calls[-2:], ['begin', 'stats'])
            self.assertIsNone(self.model.model.rope_deltas)
        self.assertEqual(len(self.model.calls), 4)
        self.budget.reserved = self.budget.allocated = self.budget.limit
        with patch.object(self.budget, 'stats', side_effect=RuntimeError('private')), self.assertRaises(RuntimeError):
            self.pair()  # even an otherwise clean decline must not hide an audit failure

    def test_worker_entry_and_byte_cap_with_synthetic_allocator(self):
        worker = runpy.run_path(str(_SRC / 'highlight_agent/agent/wemm_worker.py'))
        answer = worker['_batch_answer']
        cap = 7_775_000_000 if sys.platform == 'win32' else 8_000_000_000
        total, peak = 24 << 30, cap
        fractions = []
        cuda = NS(mem_get_info=lambda _: (16 << 30, total),
                  set_per_process_memory_fraction=lambda value, device: fractions.append(value),
                  get_per_process_memory_fraction=lambda _: fractions[-1], reset_peak_memory_stats=lambda _: None,
                  memory_reserved=self.budget.memory_reserved, memory_allocated=self.budget.memory_allocated,
                  max_memory_allocated=self.budget.memory_allocated, max_memory_reserved=lambda _: peak)
        budget = worker['_Budget'](cuda)
        args = TORCH, self.processor, self.model, budget, dict(op='ask_batch', rows=self.rows), self.cache
        with patch.dict(answer.__globals__, _media=self.media):
            response = answer(*args)
            self.assertEqual(budget.limit, cap)
            self.assertEqual(fractions, [cap / total])
            self.assertEqual([r['stats']['batch_index'] for r in response['rows']], [0, 1])
            self.assertEqual(response['rows'][0]['stats']['budget_mib'], cap >> 20)
            peak += 1  # the same rounded MiB must still fail, never decline after generation
            with self.assertRaises(RuntimeError):
                answer(*args)
            peak = self.budget.reserved = self.budget.allocated = cap
            self.assertEqual(answer(*args), {'rows': []})
            self.assertEqual(len(self.model.calls), 2)
            self.assertIsNone(self.model.model.rope_deltas)


if __name__ == '__main__':
    unittest.main()
