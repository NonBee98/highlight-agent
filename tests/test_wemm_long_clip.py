"""CPU-only PyAV evidence regressions. No model, network, FFmpeg executable or accelerator."""
from contextlib import nullcontext
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zipfile

import av
import numpy as np

from highlight_agent.advanced import scene_backend, scene_highlight, scene_pairs
from highlight_agent.agent import wemm_batch
from highlight_agent.agent import wemm_inputs as inputs, wemm_worker as worker


def _clip(path, duration, audio):
    with av.open(str(path), 'w') as out:
        video = out.add_stream('ffv1', rate=4)
        codec = video.codec_context
        codec.width = codec.height = 32
        codec.pix_fmt = 'yuv420p'
        codec.thread_count = 1
        if audio:
            track = out.add_stream('pcm_s16le', rate=16000)
            track.codec_context.layout = 'mono'
            track.codec_context.thread_count = 1
        for i in range(duration * 4):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i % 256, np.uint8), format='rgb24')
            frame.pts = i
            out.mux(video.encode(frame))
            if audio is not None and (amplitude := audio(i / 4)) is not None:
                data = np.full((1, 4000), amplitude, np.int16)
                chunk = av.AudioFrame.from_ndarray(data, format='s16', layout='mono')
                chunk.sample_rate = 16000
                chunk.pts = i * 4000
                out.mux(track.encode(chunk))
        out.mux(video.encode())
        if audio:
            out.mux(track.encode())


def _req(path, start=0., end=64., only=False):
    return dict(video=str(path), start=start, end=end, max_frames=16, max_new_tokens=192,
                audio=True, audio_only=only, peak_t=None, prompt='只描述观察')


class LongClipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.full, cls.late, cls.silent, cls.video = [root / f'{name}.mkv' for name in ('全', '迟', '静', '画')]
        _clip(cls.full, 64, lambda t: 512 * (1 + int(t // 16)))
        _clip(cls.late, 64, lambda t: 2048 if 4.25 <= t < 5.75 or 24 <= t < 25 else None)
        _clip(cls.silent, 36, lambda t: 0)
        _clip(cls.video, 64, None)

    def test_very_long_plan_and_short_identity(self):
        for start, length in [(0., 1920.), (9.25, 36000.), (12., 16.01)]:
            for n in (4, 8, 12, 16, 24):
                with self.subTest(start=start, length=length, n=n):
                    spans = inputs._windows(start, start + length, n)
                    self.assertEqual((spans[0][0], spans[-1][1]), (start, start + length))
                    self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
                    self.assertTrue(any(a <= start + length / 2 < b for a, b in spans))
                    self.assertLessEqual(sum(round((b - a) * 16000) for a, b in spans), 256000)
                    points = inputs._points(spans, n, None)
                    self.assertEqual(len(points), n)
                    self.assertEqual(points, sorted(set(points)))
                    self.assertTrue(all(any(a <= t < b for a, b in spans) for t in points))
        stats = {}
        item = worker._media(_req(self.full, 1., 4.), stats)
        self.assertEqual(stats['pts'], inputs._times(1., 4., 16, None))
        self.assertEqual(item['fps'], 2.)
        self.assertEqual(stats['audio_ranges'], [[1., 4.]])
        self.assertTrue(np.all(item['audio'][0] == 512 / 32768))
        self.assertEqual(inputs.evidence_prompt('问', stats), '问')

    def test_bounded_audio_video_cache_and_source_times(self):
        req = _req(self.full, 2., 63.)
        stats, cache = {}, {}
        item = worker._media(req, stats, cache=cache)
        wave, rate = item['audio']
        self.assertEqual((rate, wave.nbytes, item['num_frames'], item['fps']), (16000, 1024000, 16, 1.))
        self.assertEqual((stats['start'], stats['end']), (2., 63.))
        self.assertEqual(stats['audio_ranges'], stats['media_windows'])
        self.assertEqual(stats['audio_samples'], stats['decoded_samples'])
        self.assertEqual(len(stats['pts']), 16)
        for i, (a, b) in enumerate(stats['media_windows']):
            self.assertTrue(all(a <= t < b for t in stats['pts'][2*i:2*i+2]))
            self.assertAlmostEqual(wave[i*32000+16000], (1 + int((a + 1) // 16)) / 64)
        with zipfile.ZipFile(io.BytesIO(item['video'])) as archive:
            self.assertEqual(len(archive.namelist()), 16)
        original = deepcopy(stats)
        wave[:] = -1
        stats['audio_ranges'][0][1] = -1
        stats['media_windows'].clear()
        stats['pts'].clear()
        again = {}
        match = worker._media(dict(req, max_new_tokens=256, prompt='再匹配'), again, cache=cache)
        self.assertTrue(np.all(match['audio'][0] > 0))
        self.assertEqual(again, dict(original, media_reused=True))
        self.assertEqual(len(cache), 1)
        audit = scene_backend._audit_stats(again)
        self.assertEqual(audit['audio_ranges'], original['audio_ranges'])
        self.assertEqual(audit['media_windows'], original['media_windows'])
        self.assertTrue(audit['sampled_windows'])
        json.dumps(audit, allow_nan=False)

    def test_partial_track_in_a_gap_is_not_dropped_or_shifted(self):
        stats = {}
        item = worker._media(_req(self.late), stats)
        self.assertEqual(item['type'], 'video_audio')
        self.assertTrue(stats['source_has_audio'] and stats['has_audio'])
        self.assertEqual(stats['audio_ranges'], [[4.25, 5.75]])
        self.assertEqual(stats['decoded_samples'], 24000)
        self.assertTrue(any(4.25 <= t < 5.75 for t in stats['pts']))
        short = {}
        wave = worker._media(_req(self.late, 3., 8.), short)['audio'][0]
        self.assertEqual(short['audio_ranges'], [[4.25, 5.75]])
        self.assertFalse(wave[:20000].any())
        self.assertTrue(wave[20000:44000].all())
        self.assertFalse(wave[44000:].any())
        for path, a, b, reason in ((self.video, 0., 16., 'no_audio_stream'),
                                   (self.late, 0., 4., 'outside_audio_stream'),
                                   (self.late, 6., 16., 'outside_audio_stream'),
                                   (self.late, 32., 48., 'outside_audio_stream')):
            with self.subTest(path=path, a=a):
                stats = {}
                self.assertEqual(worker._media(_req(path, a, b), stats)['type'], 'video')
                self.assertFalse(stats['has_audio'])
                self.assertEqual(stats['source_has_audio'], path != self.video)
                stats = {}
                self.assertIsNone(worker._media(_req(path, a, b, True), stats))
                self.assertEqual(stats['skip_reason'], reason)

    def test_unreadable_audio_does_not_downgrade_to_video(self):
        container = NS(seek=lambda *a, **kw: None, decode=lambda track: iter(()))
        stream = NS(start_time=0, time_base=.001)
        with self.assertRaisesRegex(ValueError, '无法解码'):
            inputs._wave(container, stream, 0., 0., 1801.)

    def test_batch_and_single_reach_same_processor_boundary(self):
        captures, slot = [], {}

        class Captured(Exception):
            pass

        def inspect(messages, **kwargs):
            item, question = messages[0]['content']
            captures.append((item['video'], item['audio'][0].tobytes(), item['fps'], question['text'], kwargs))
            raise Captured

        processor, req = NS(apply_chat_template=inspect), _req(self.full)
        with self.assertRaises(Captured):
            wemm_batch._row(processor, None, req, worker._media, slot)
        with self.assertRaises(Captured):
            worker._ask(NS(inference_mode=nullcontext), processor, None, None, req, media_cache=slot)
        self.assertEqual(captures[0], captures[1])
        self.assertIn('不是连续实录', captures[0][3])
        self.assertEqual(req['prompt'], '只描述观察')
        with self.assertRaises(RuntimeError):
            inputs.check_audio_budget({}, {'audio_tokens': 2049})
        with self.assertRaises(RuntimeError):
            inputs.check_audio_budget({'audio_feature': NS(numel=lambda: 1 << 24)}, {'audio_tokens': 10})

    def test_contiguous_audio_only_never_uses_video_or_sparse_samples(self):
        class Feature(dict):
            input_ids = NS(shape=(1, 2))
            media_metadata = [dict(type='audio', audio_tokens=2, duration=16, effective_audio_tokens=2,
                                   padding_audio_tokens=0)]

            def to(self, **kwargs):
                return self

        seen = []

        def template(messages, **kwargs):
            item, question = messages[0]['content']
            self.assertEqual(set(item), {'audio', 'type'})
            self.assertEqual(question['text'], '只描述观察')
            wave = item['audio'][0]
            seen.append((len(wave), float(wave[0]), float(wave[-1])))
            return Feature(input_ids=None, attention_mask=None, audio_feature=NS(numel=lambda: 2))

        torch = NS(inference_mode=nullcontext)
        processor = NS(tokenizer=NS(decode=lambda *a, **kw: str(len(seen))), apply_chat_template=template)
        model = NS(device='cpu', dtype=None, generate=lambda **kw: np.array([[0, 0, 1]]))
        budget = NS(begin=lambda: None, stats=lambda: {})
        with patch.object(inputs, '_frames', side_effect=AssertionError('不应看画面')):
            req = _req(self.full, 0., 51.25, True)
            reply = worker._ask(torch, processor, model, budget, req)
            self.assertEqual(reply['text'].splitlines(), ['1', '2', '3', '4'])
            self.assertEqual(seen, [(n, i/64, i/64) for i, n in enumerate((256000, 256000, 256000, 52000), 1)])
            self.assertEqual(reply['stats']['decoded_samples'], 820000)
            self.assertEqual(reply['stats']['max_window_samples'], 256000)
            self.assertEqual(reply['stats']['end'], 51.25)
            for path, reason in ((self.video, 'no_audio_stream'), (self.silent, 'digital_silence')):
                result = worker._ask(torch, processor, model, budget, _req(path, 0., None, True))
                self.assertEqual(result['text'], '')
                self.assertEqual(result['stats']['skip_reason'], reason)
                self.assertEqual(len(seen), 4)

    def test_many_overviews_never_build_one_unbounded_prompt(self):
        ids = list(range(1, 1500))
        visited, groups, updates = [], [], []

        def ask(prompt, *, stage, ids, max_new_tokens):
            self.assertEqual(stage, 1)
            if ids:
                self.assertLessEqual(len(ids), 12)
                self.assertEqual(max_new_tokens, 1024)
                visited.extend(ids)
            else:
                self.assertEqual(max_new_tokens, 2048)
                groups.append(prompt.count('批：'))
            return json.dumps({'概要': '观察汇总', '事件': [['通用', '花猫追逐纸箱']]})

        session = scene_highlight._Session(ask, lambda *row: updates.append(row), None)
        _, scenes = scene_highlight._survey(session, ids)
        self.assertEqual(len(scenes), 1)
        self.assertEqual(visited, ids)
        self.assertLessEqual(max(groups), 8)
        self.assertGreater(len(groups), 1)
        self.assertEqual(updates[-1][1], updates[-1][2])

    def test_over_thirty_minutes_real_sparse_media(self):
        # 连续真实音频的长 GOP 对照另用独立测量；这里用稀疏 PTS 避免 CI 编码整段。
        path = self.full.parent / '稀疏.mkv'
        with av.open(str(path), 'w') as out:
            video = out.add_stream('ffv1', rate=2)
            video.codec_context.width = video.codec_context.height = 32
            video.codec_context.pix_fmt = 'yuv420p'
            video.codec_context.thread_count = 1
            audio = out.add_stream('pcm_s16le', rate=16000)
            audio.codec_context.layout = 'mono'
            audio.codec_context.thread_count = 1
            for i, a in enumerate((0, 959, 1918), 1):
                for j in range(4):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 50*i, np.uint8), format='rgb24')
                    frame.pts = 2*a + j
                    out.mux(video.encode(frame))
                    data = np.full((1, 8000), 1024*i, np.int16)
                    chunk = av.AudioFrame.from_ndarray(data, format='s16', layout='mono')
                    chunk.sample_rate = 16000
                    chunk.pts = a * 16000 + j * 8000
                    out.mux(audio.encode(chunk))
            out.mux(video.encode())
            out.mux(audio.encode())
        stats = {}
        item = worker._media(_req(path, 0., 1920.), stats, cache={})
        self.assertEqual(stats['end'], 1920.)
        self.assertEqual(stats['audio_samples'], 256000)
        self.assertEqual(stats['audio_ranges'], [[0., 2.], [959., 961.], [1918., 1920.]])
        self.assertEqual(stats['decoded_samples'], 96000)
        self.assertLessEqual(item['num_frames'], 16)
        self.assertTrue(all(any(a <= t < b for t in stats['pts']) for a, b in stats['audio_ranges']))
        self.assertEqual(set(np.unique(item['audio'][0])), {0., 1/32, 2/32, 3/32})

    def test_audit_warns_once_and_stops_on_different_evidence(self):
        clip = dict(idx=7, start=0., end=64.)
        stats = {}
        item = worker._media(_req(self.full), stats)
        stats['mode'] = item['type']

        class Client:
            def ask(self, prompt, **req):
                self.last_stats = deepcopy(stats)
                if different and prompt.endswith('核对'):
                    self.last_stats['media_windows'][0][0] += .25
                return '正文'

        def analyze(clips, ask, **kwargs):
            for question in ('观察', '核对'):
                ask(question, ids=[7], stage=2, max_new_tokens=192)
            return dict(warnings=[])

        for different in (False, True):
            log = io.StringIO()
            args = ([clip], {7: clip}, self.full, self.full.parent, Client(), None, log, 'wemm', False,
                    {'cancel_event': None}, analyze)
            if different:
                with self.assertRaisesRegex(RuntimeError, '证据不一致'):
                    scene_backend._run_logged_scene(*args)
            else:
                result = scene_backend._run_logged_scene(*args)
                self.assertEqual(len(result['warnings']), 1)
                self.assertIn('未连续分析整段', result['warnings'][0])
                for line in log.getvalue().splitlines():
                    row = json.loads(line)
                    self.assertEqual(row['ranges'], [[0., 64.]])
                    self.assertEqual(row['source_pts'], [stats['pts']])
                    self.assertEqual(row['stats']['audio_ranges'], stats['media_windows'])
                    self.assertIn('不是连续实录', row['prompt'])

    def test_pair_cache_evicts_and_recovers_same_pixels(self):
        panels = scene_pairs.PairPanels(self.full, {1: (0, 2), 2: (2, 4), 3: (4, 64)}, lambda: None)
        with patch.object(scene_pairs, '_CACHE_PANELS', 2):
            first = panels.render([1, 2])
            panels.render([2, 3])
            self.assertEqual(list(panels._cache), [2, 3])
            self.assertEqual(panels.render([1, 2]), first)
            self.assertEqual(panels._used, sum(len(p) for _, p in panels._cache.values()))
        panels.clear()
        with patch.object(scene_pairs, '_CACHE_BYTES', 1):
            self.assertEqual(panels.render([1, 2]), first)
            self.assertFalse(panels._cache)
            self.assertEqual(panels._used, 0)
