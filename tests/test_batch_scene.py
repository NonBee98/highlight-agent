"""场景调度：CPU 生成小预览，显式客户端替身，不启动模型、服务或真实云端。"""
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import av
from PIL import Image

from highlight_agent.advanced import scene_backend as backend
from highlight_agent.advanced import scene_highlight as scene


def _video(path):
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('libx264rgb', rate=8, options={'crf': '0', 'preset': 'ultrafast'})
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'rgb24'
        for i in range(13 * 8):
            frame = av.VideoFrame.from_image(Image.new('RGB', (64, 48), (i, 100, 200)))
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def _clips(ids):
    return [dict(idx=idx, start=i, end=i + 1, physical=dict(blur='低', motion='中', shake='未知'))
            for i, idx in enumerate(ids)]


def _idx(prompt):
    match = re.match(r'这是切片(\d+)按时间', prompt)
    return int(match[1]) if match else None


def _description(i):
    return f'开头：花猫甲{i}入画；后面：跑向纸箱乙{i}'


def _media(start):
    return dict(pts=[start + t for t in (0, .25, .5, .75)], mode='video_audio',
                has_audio=True, decoded_samples=16000, audio_tokens=12, output_tokens=20,
                diagnostic='不记录的运行内容')


def _log(root, name='calls.jsonl'):
    return [json.loads(line) for line in (root / name).read_text(encoding='utf-8').splitlines()]


class _Legacy:
    info = dict(device='cuda:0', dtype='torch.bfloat16')

    def __init__(self):
        self.calls = []
        self.last_stats = {}

    def __getattr__(self, key):
        if key == 'ask_batch':
            raise AssertionError('旧代理没有显式 ask_batch，不能动态读取')
        raise AttributeError(key)

    def text(self, prompt, tokens):
        idx = _idx(prompt)
        if idx is not None:
            if tokens == 192:
                data = {'开头': f'花猫甲{idx}入画', '后面': f'跑向纸箱乙{idx}'}
            elif tokens == 256:
                data = {'事件号': 1, '类别': '通用', '画面数': 1, '描述': '不能重写首问',
                        '主体可辨度': '良好', '信息价值': '无', '画面表现': '中等'}
            elif tokens == 32:
                return '通用'
            else:
                raise AssertionError('意外的逐片问题')
        elif '按顺序看完' in prompt or '归并以下各批' in prompt:
            data = {'概要': '全局总览标记', '事件': [['通用', '花猫追逐纸箱']]}
        elif '逐片评价' in prompt:
            data = {i: ['良好', '非常好'] for i in re.findall(r'原片(\d+) ', prompt)}
        elif '本事件：' in prompt:
            data = {'入选': [int(re.search(r'可单选的原片号：(\d+)', prompt)[1])], '理由': '画面清晰'}
        else:
            raise AssertionError('意外问题')
        return json.dumps(data, ensure_ascii=False)

    def ask(self, prompt, *, video, audio, max_new_tokens, start=None, end=None, max_frames=None, peak_t=None):
        self.calls.append((max_new_tokens, _idx(prompt)))
        if video is None:
            self.last_stats = dict(mode='text')
        elif audio:
            self.last_stats = _media(start)
        else:
            self.last_stats = dict(mode='video', pts=[i / 2 for i in range(max_frames)])
        return self.text(prompt, max_new_tokens)


class _Client(_Legacy):
    def __init__(self, *, transform=None, decline=()):
        super().__init__()
        self.batches = []
        self.transform = transform
        self.decline = decline

    def ask_batch(self, rows):
        self.batches.append(rows)
        tokens = rows[0]['max_new_tokens']
        self.calls.append((tokens, tuple(_idx(r['prompt']) for r in rows)))
        if tokens in self.decline:
            return None
        # 故意不更新 last_stats；每行必须用自己的证据。
        replies = [dict(text=self.text(row['prompt'], row['max_new_tokens']),
                        stats=dict(_media(row['start']), batch_size=2, batch_index=j))
                   for j, row in enumerate(rows)]
        return replies if self.transform is None else self.transform(replies)


class _PairClient(_Client):
    def __init__(self):
        super().__init__()
        self.comparisons = []

    def compare_pair(self, png, prompt):
        self.comparisons.append((png, prompt))
        self.last_stats = dict(mode='image_pair', grid=[[1, 10, 10]])
        return 1. if len(self.comparisons) % 2 else -1.


class _Cloud(_Client):
    def _chat_vision(self, prompt, images, *, tag, max_tokens):
        if not images or not all(Path(image).is_file() for image in images):
            raise AssertionError('缺少云端多图证据')
        self.calls.append((max_tokens, _idx(prompt)))
        return self.text(prompt, max_tokens)

    def _chat_text(self, prompt, *, tag, max_tokens):
        self.calls.append((max_tokens, None))
        return self.text(prompt, max_tokens)


class SceneBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.video = Path(tmp.name) / '净片.mp4'
        _video(cls.video)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def analyze(self, client, ids=(1, 2), *, mode='wemm', **kwargs):
        tmp = tempfile.TemporaryDirectory(dir=self.video.parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        if mode == 'wemm':
            kwargs['runtime'] = client
        else:
            kwargs['cloud'] = client
        result = backend.analyze(self.video, _clips(ids), mode=mode, run_dir=self.root, **kwargs)
        self.assertEqual(json.loads((self.root / 'result.json').read_bytes()), result)
        return result

    def test_default_and_off_same_prompts_results_and_progress_with_odd_sparse_ids(self):
        ids = (2, 7, 13, 14, 22)
        serial, dual = _Client(), _Client()
        progress, paired_progress = [], []
        baseline = self.analyze(serial, ids, wemm_batch=False, progress=lambda *p: progress.append(p))
        previous = _log(self.root)
        self.assertEqual(serial.calls[1:-2], [(q, i) for i in ids for q in (192, 256)])
        self.assertFalse(serial.batches)
        started = time.monotonic()
        result = self.analyze(dual, ids, progress=lambda *p: paired_progress.append(p))
        elapsed = time.monotonic() - started
        self.assertEqual(result, baseline)
        self.assertEqual(paired_progress, progress)
        self.assertEqual([p[1] for p in progress if p[0] == 2], list(range(len(ids) + 1)))
        self.assertEqual(dual.calls, [(1024, None), (192, (2, 7)), (256, (2, 7)), (192, (13, 14)),
                                      (256, (13, 14)), (192, 22), (256, 22), (384, None), (192, None)])
        calls = _log(self.root)
        self.assertEqual(len(calls), len(previous))
        self.assertLessEqual(sum(r['elapsed_s'] for r in calls), elapsed)
        self.assertNotIn('不记录的运行内容', (self.root / 'calls.jsonl').read_text(encoding='utf-8'))
        self.assertEqual(sorted(r['prompt'] for r in calls), sorted(r['prompt'] for r in previous))
        marked = [r for r in calls if 'batch_size' in r['stats']]
        self.assertEqual(len(marked), len(dual.batches) * 2)
        for k, pair in enumerate(dual.batches):
            self.assertIs(type(pair), list)
            self.assertEqual(len(pair), 2)
            self.assertEqual(marked[2*k]['elapsed_s'], marked[2*k+1]['elapsed_s'])
            for j, req in enumerate(pair):
                pos = (k // 2) * 2 + j
                idx, tokens = ids[pos], (192, 256)[k % 2]
                row = marked[2*k+j]
                self.assertEqual((row['stage'], row['ids'], row['ranges']), (2, [idx], [[pos, pos+1]]))
                self.assertEqual((row['stats']['batch_size'], row['stats']['batch_index']), (2, j))
                self.assertEqual(row['source_pts'], [_media(pos)['pts']])
                self.assertEqual(row['stats']['decoded_samples'], 16000)
                self.assertIs(type(req['start']), float)
                self.assertIs(type(req['end']), float)
                self.assertEqual(req, dict(prompt=row['prompt'], video=str(self.video.resolve()),
                                           start=float(pos), end=float(pos+1), audio=True, audio_only=False,
                                           max_frames=backend._CLIP_FRAMES, max_new_tokens=tokens, peak_t=None))
                if tokens == 192:
                    self.assertEqual(req['prompt'], backend._prompt(scene._FACTS, [idx], 2, 'wemm'))
                else:
                    self.assertIn('全局总览标记', req['prompt'])
                    self.assertIn(_description(idx), req['prompt'])
                    self.assertNotIn(_description(ids[pos ^ 1]), req['prompt'])
        self.assertEqual([r['description'] for r in result['reviews']], list(map(_description, ids)))

    def test_explicit_on_does_not_batch_surveys_merge_or_scores(self):
        client = _Client()
        self.analyze(client, range(1, 14), wemm_batch=True)
        self.assertEqual(client.calls[:3], [(1024, None), (1024, None), (2048, None)])
        self.assertEqual(client.calls[-5:], [(192, 13), (256, 13), (384, None), (384, None), (192, None)])
        self.assertEqual(len(client.batches), 12)
        self.assertTrue(all(r['stage'] == 2 for r in _log(self.root) if 'batch_size' in r['stats']))

    def test_no_implicit_clients_cpu_other_dtype_or_truthy_non_bool(self):
        for info in (None, 'cuda:0', {}, dict(device='cpu', dtype='torch.bfloat16'),
                     dict(device='cuda:1', dtype='torch.bfloat16'), dict(device='cuda:0', dtype='torch.float16')):
            with self.subTest(info=info):
                client = _Client()
                client.info = info
                self.analyze(client)
                self.assertFalse(client.batches)
                self.assertEqual(client.calls[1:-2], [(192, 1), (256, 1), (192, 2), (256, 2)])
        legacy = _Legacy()
        self.analyze(legacy)
        client = _Client()
        self.analyze(client, wemm_batch=1)
        self.assertEqual(client.calls, legacy.calls)
        self.assertFalse(client.batches)

    def test_cloud_stays_serial_even_with_batch_method(self):
        client = _Cloud()
        self.analyze(client, mode='cloud', wemm_batch=True)
        self.assertFalse(client.batches)
        self.assertEqual(client.calls[1:-2], [(192, 1), (256, 1), (192, 2), (256, 2)])
        self.assertTrue(all(r['stats']['mode'] == 'images' for r in _log(self.root) if r['ids']))

    def test_no_audio_track_and_stale_serial_stats(self):
        def silent(replies):
            for reply in replies:
                stats = reply['stats']
                stats.update(mode='video', has_audio=False, audio_tokens=0)
                del stats['decoded_samples']
            return replies

        class Stale(_Client):
            def ask(self, *args, **kwargs):
                answer = super().ask(*args, **kwargs)
                self.last_stats.update(batch_size=2, batch_index=1)
                return answer

        client = Stale(transform=silent)
        self.analyze(client)
        for row in _log(self.root):
            if row['stage'] == 2:
                self.assertIs(row['stats']['has_audio'], False)
                self.assertEqual(row['stats']['batch_size'], 2)
            else:
                self.assertNotIn('batch_size', row['stats'])
                self.assertNotIn('batch_index', row['stats'])
        self.assertTrue(all(req['audio'] is True for pair in client.batches for req in pair))

    def test_default_no_files_same_receipt_progress_and_selection(self):
        from highlight_agent.advanced.scene_anchor import require_receipt

        self.enterContext(patch.dict(os.environ))
        os.environ.pop('HIGHLIGHT_DIAGNOSTICS', None)
        for mode, factory in [('wemm', _PairClient), ('cloud', _Cloud)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=self.video.parent) as folder:
                logged, progress, receipts = [], [], []
                baseline = self.analyze(factory(), mode=mode, progress=lambda *row: logged.append(row))
                opts = {'runtime' if mode == 'wemm' else 'cloud': factory()}
                clips = _clips((1, 2))
                result = backend.analyze(self.video, clips, mode=mode, run_dir=folder, on_verified=receipts.append,
                                         progress=lambda *row: progress.append(row), **opts)
                self.assertEqual(result, baseline)
                self.assertEqual(progress, logged)
                self.assertEqual(list(Path(folder).iterdir()), [])
                if mode == 'wemm':
                    require_receipt(receipts, result, clips, ())
                else:
                    self.assertEqual(receipts, [])

    def test_comparison_and_supplement_stay_separate(self):
        serial, dual = _PairClient(), _PairClient()
        baseline = self.analyze(serial, wemm_batch=False)
        self.assertEqual(self.analyze(dual), baseline)
        self.assertEqual(serial.comparisons, dual.comparisons)
        self.assertEqual([r['phase'] for r in _log(self.root, 'pairs.jsonl')], ['rank'] * 2 + ['supplement'] * 4)
        self.assertEqual(len(dual.batches), 2)
        self.assertEqual(baseline['edl'][0]['seg_ids'], [1])

    def test_only_bad_row_retries_using_its_own_facts_and_classification(self):
        def change(replies):
            if '开头' in replies[0]['text']:
                replies[0]['text'] = '错误片段标记'
                replies[1]['text'] = '<think>不要传递的文字</think>' + replies[1]['text'].replace('花猫甲2', '花猫丙2')
            else:
                replies[0]['text'] = replies[0]['text'].replace('通用', '非七类')
                replies[1]['text'] = ''
            return replies

        client = _Client(transform=change)
        result = self.analyze(client)
        self.assertEqual(client.calls[1:-2], [(192, (1, 2)), (192, 1), (256, (1, 2)), (32, 1), (256, 2)])
        self.assertEqual(len(result['warnings']), 3)
        actual = [_description(1), _description(2).replace('甲2', '丙2')]
        self.assertEqual([r['description'] for r in result['reviews']], actual)
        self.assertNotIn('不要传递的文字', (self.root / 'calls.jsonl').read_text(encoding='utf-8'))
        for row in _log(self.root):
            if row['stage'] != 2:
                continue
            prompt, i = row['prompt'], row['ids'][0]
            self.assertNotIn(actual[2-i], prompt)
            self.assertNotIn('错误片段标记', prompt)
            if row['max_new_tokens'] == 192:
                self.assertNotIn('全局总览标记', prompt)
                self.assertNotIn('花猫', prompt)
            else:
                self.assertIn(actual[i-1], prompt)
            if '上次格式' in prompt or row['max_new_tokens'] == 32:
                self.assertNotIn('batch_size', row['stats'])

    def test_exhausted_row_does_not_replay_pair_or_start_matching(self):
        class Invalid(_Client):
            def text(self, prompt, tokens):
                return '' if _idx(prompt) == 1 and tokens == 192 else super().text(prompt, tokens)

        client = Invalid()
        with self.assertRaises(scene.SceneResponseError) as caught:
            self.analyze(client)
        self.assertEqual(len(caught.exception.warnings), 2)
        self.assertEqual(client.calls, [(1024, None), (192, (1, 2)), (192, 1)])
        self.assertFalse((self.root / 'result.json').exists())

    def test_decline_only_replays_the_unexecuted_questions(self):
        for decline in ((192,), (256,), (192, 256)):
            with self.subTest(decline=decline):
                client = _Client(decline=decline)
                self.analyze(client)
                expected = []
                for q in (192, 256):
                    expected.append((q, (1, 2)))
                    if q in decline:
                        expected.extend([(q, 1), (q, 2)])
                self.assertEqual(client.calls[1:-2], expected)
                rows = [r for r in _log(self.root) if r['stage'] == 2]
                self.assertEqual(len(rows), 4)
                for request, row in zip(client.batches[0] + client.batches[1], rows, strict=True):
                    self.assertEqual(request['prompt'], row['prompt'])
                    self.assertEqual('batch_size' in row['stats'], row['max_new_tokens'] not in decline)

    def test_cancel_checks_before_and_after_generation_and_before_decline_fallback(self):
        for decline in (True, False):
            event = threading.Event()

            def cancel(replies):
                event.set()
                return None if decline else replies

            client = _Client(transform=cancel)
            with self.assertRaisesRegex(RuntimeError, '取消'):
                self.analyze(client, cancel_event=event)
            self.assertEqual(client.calls, [(1024, None), (192, (1, 2))])
            self.assertFalse((self.root / 'result.json').exists())
        for done in (0, 1):
            event = threading.Event()
            client = _Client()

            def progress(stage, completed, *_):
                if stage == 2 and completed == done:
                    event.set()

            with self.assertRaises(InterruptedError):
                self.analyze(client, (1, 2, 3, 4), cancel_event=event, progress=progress)
            self.assertEqual(len(client.batches), 2 * done)
            self.assertFalse((self.root / 'result.json').exists())

    def test_reject_malformed_misaligned_or_unsafe_pairs_without_replay(self):
        def fail(_):
            raise TimeoutError('禁止写入的异常正文')

        def stats(replies, **changes):
            replies[1]['stats'].update(changes)
            return replies

        invalid = {
            'empty': lambda r: [], 'short': lambda r: r[:1], 'long': lambda r: r + r,
            'tuple': tuple, 'swapped': lambda r: r[::-1], 'bad text': lambda r: [r[0], dict(r[1], text=None)],
            'bad stats': lambda r: [r[0], dict(r[1], stats=[])], 'size': lambda r: stats(r, batch_size=1),
            'duplicate': lambda r: stats(r, batch_index=0), 'bool': lambda r: stats(r, batch_index=True),
            'float': lambda r: stats(r, batch_size=2.), 'shift': lambda r: stats(r, pts=r[0]['stats']['pts']),
            'boundary': lambda r: stats(r, pts=[1, 1.2, 1.5, 2]), 'few': lambda r: stats(r, pts=[1, 1.1]),
            'unordered': lambda r: stats(r, pts=[1, 1.2, 1.1, 1.5]), 'audio': lambda r: stats(r, decoded_samples=0),
            'bool pts': lambda r: stats(r, pts=[True, 1.2, 1.5, 1.9]), 'negative': lambda r: stats(r, decoded_samples=-2),
        }
        for name, transform in {**invalid, 'worker': fail,
                                'private': lambda r: [r[0], dict(r[1], text='{"reasoning_content":"禁止写入"}')]}.items():
            with self.subTest(name=name):
                client = _Client(transform=transform)
                error = {'worker': TimeoutError, 'private': ValueError}.get(name, RuntimeError)
                with self.assertRaises(error):
                    self.analyze(client)
                self.assertFalse((self.root / 'result.json').exists())
                self.assertEqual(client.calls, [(1024, None), (192, (1, 2))])
                rows = _log(self.root)[1:]
                self.assertEqual([r['ids'] for r in rows], [[1], [2]])
                self.assertTrue(all(r['error'] == error.__name__ and not r['answer'] for r in rows))
                self.assertNotIn('禁止写入', (self.root / 'calls.jsonl').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
