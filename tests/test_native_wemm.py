"""One-shot native protocol, isolated -IBu child, tiny local fixtures, no torch or GPU."""
from contextlib import nullcontext
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


_FILES = {'test.py': b'not imported', 'shard.safetensors': b'fixture', 'config.json': b'{}'}
_SUMS = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in _FILES.items()).encode()
_MANIFEST = hashlib.sha256(_SUMS).hexdigest()


def _fixture():
    path = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent/wemm_worker.py'
    spec = importlib.util.spec_from_file_location('worker', path)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w._MANIFEST = _MANIFEST
    if not w._NATIVE:  # Exercise native disk/I/O logic on Linux, without claiming an OS sandbox.
        w._NATIVE = True
        w._native = runpy.run_path(str(path.with_name('wemm_native.py')))
        w._native['_POLICIES'][sys.platform] = 'fixture-audit'

        def isolate(root, parent):
            assert parent == os.getppid()
            sys.addaudithook(w._native['_audit'])
            return {'available_ram': lambda: 10 << 30}

        w._native['isolate'] = isolate
        w._native['CpuBudget'].stats.__globals__['_peak_rss'] = lambda: 1 << 20
    else:
        original = w._native['isolate']
        w._native['isolate'] = lambda root, pid: dict(original(root, pid), available_ram=lambda: 10 << 30)
    assert not {'PYTHONPATH', 'HTTP_PROXY', 'HIGHLIGHT_TEST_MARKER'} & set(os.environ)
    assert os.environ['USERNAME'] == 'highlight'
    for key in ('HOME', 'TMPDIR', 'TEMP', 'TMP'):
        assert Path(os.environ[key]).samefile(Path.cwd())
    assert Path(os.environ['TORCHINDUCTOR_CACHE_DIR']).parent.samefile(Path.cwd())
    assert sys.flags.utf8_mode and sys.argv[2:] == ['cpu']
    assert not {'torch', 'transformers'} & set(sys.modules)
    torch = SimpleNamespace(__version__='fixture', bfloat16='torch.bfloat16', device=str,
                            inference_mode=nullcontext, set_num_threads=lambda n: None,
                            set_num_interop_threads=lambda n: None)

    class Inputs(dict):
        def to(self, **kwargs):
            assert kwargs == dict(device='cpu', dtype='torch.bfloat16')
            return self

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda *a, **kw: '本地结果')

        def apply_chat_template(self, messages, **kw):
            content = messages[0]['content']
            req = content[-1]['text']
            if req == 'stall':
                time.sleep(10)
            x = Inputs(input_ids=SimpleNamespace(shape=(1, 3)), attention_mask=True)
            x.input_ids = x['input_ids']
            if len(content) > 1:
                media = content[0]
                assert media['type'] in ('audio', 'video_audio')
                wave, rate = media['audio']
                assert rate == 16000 and len(wave) == 8000 and wave.any()
                x['audio_feature'] = SimpleNamespace(numel=lambda: 1)
                x.media_metadata = [dict(type=media['type'], audio_tokens=2, effective_audio_tokens=1,
                                         duration=.5, padding_audio_tokens=1)]
                if media['type'] == 'video_audio':
                    assert media['video'].startswith(b'PK')
                    x.media_metadata[0].update(sampled_frames=media['num_frames'], grid=[1, 2, 2])
                    x['pixel_values_videos'] = wave
            return x

    def load(snapshot, **opts):
        assert opts['trust_remote_code'] and opts['local_files_only'] and opts['token'] is False
        assert Path(snapshot) == Path.cwd() / 'wemm_verified'
        assert {p.name: p.read_bytes() for p in Path(snapshot).iterdir()} == _FILES
        for event in ('socket.__new__', 'socket.getaddrinfo', 'os.system', 'subprocess.Popen', 'os.fork'):
            try:
                sys.audit(event)
            except PermissionError:
                continue
            raise AssertionError(event)
        if 'dtype' not in opts:
            return Processor()
        assert opts['device_map'] == {'': 'cpu'} and opts['use_safetensors']
        import numpy as np
        model = SimpleNamespace(device='cpu', dtype=opts['dtype'], parameters=lambda: (),
                                config=SimpleNamespace(_attn_implementation=opts['attn_implementation']),
                                generate=lambda **kw: np.array([[0, 0, 0, 1]]))
        model.model = SimpleNamespace(rope_deltas=None)
        model.modules = lambda: (model, model.model)
        model.eval = lambda: model
        return model

    auto = SimpleNamespace(from_pretrained=load)
    sys.modules.update(torch=torch, transformers=SimpleNamespace(AutoProcessor=auto, AutoModelForImageTextToText=auto))

    def compare(torch, processor, model, budget, req):
        import base64
        w._pair_image(base64.b64decode(req['png'], validate=True), req['prompt']).close()
        return dict(score=1.25, stats=dict(mode='image_pair', input_tokens=3, grid=[[1, 2, 2]], **budget.stats()))

    w._compare_pair = compare
    return w._main()


if __name__ == '__main__' and sys.flags.isolated and len(sys.argv) > 2 and sys.argv[1].isdigit():
    sys.exit(_fixture())

from highlight_agent.agent import acceleration as accel, wemm_native as native, wemm_pool, wemm_runtime as rt
from highlight_agent.agent import wemm_worker as worker


def _clip(path):
    import av
    import numpy as np
    with av.open(str(path), 'w') as out:
        video = out.add_stream('ffv1', rate=8)
        video.codec_context.width = video.codec_context.height = 32
        video.codec_context.pix_fmt = 'yuv420p'
        audio = out.add_stream('pcm_s16le', rate=16000)
        audio.codec_context.layout = 'mono'
        for i in range(8):
            f = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 20, np.uint8), format='rgb24')
            f.pts = i
            out.mux(video.encode(f))
            a = av.AudioFrame.from_ndarray(np.full((1, 2000), 500, np.int16), format='s16', layout='mono')
            a.sample_rate = 16000
            a.pts = i * 2000
            out.mux(audio.encode(a))
        out.mux(video.encode())
        out.mux(audio.encode())


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='原生 测试')))
        self.model = self.root / 'models/WeMM-Video-2B'
        self.model.mkdir(parents=True)
        self.cache = self.root / 'runtime'
        for name, data in _FILES.items():
            (self.model / name).write_bytes(data)
        (self.model / 'SHA256SUMS').write_bytes(_SUMS)
        (self.model / 'unknown.py').write_bytes(b'raise AssertionError')
        self.enterContext(patch.multiple(rt, _NATIVE=True, _PYTHON=Path(sys.executable), _CACHE=self.cache,
                                         _ROOT=str(self.root), _WORKER=Path(__file__).resolve(), _CPU_LOAD_TIMEOUT=12))
        if sys.platform not in native._POLICIES:
            self.enterContext(patch.dict(native._POLICIES, {sys.platform: 'fixture-audit'}))
        self.enterContext(patch.object(worker, '_MANIFEST', _MANIFEST))
        self.enterContext(patch.object(accel, '_default', 'cpu'))

    def test_fresh_process_media_pair(self):
        from PIL import Image
        path = self.root / '中文 测试.mkv'
        _clip(path)
        pool = wemm_pool._Pool()
        pool.prefetch()
        self.assertIsNone(pool.thread)
        with pool.session(self.root) as client:
            self.assertFalse(client.info['prefetched'])
            self.assertEqual(client.ask('中文问题'), '本地结果')
            for only in (True, False, False):
                self.assertEqual(client.ask('音频', video=path, audio_only=only, start=.25, end=.75), '本地结果')
                self.assertEqual(client.last_stats['mode'], 'audio' if only else 'video_audio')
                self.assertEqual(client.last_stats['audio_samples'], 8000)
            self.assertTrue(client.last_stats['media_reused'])
            self.assertTrue(all(.25 <= t < .75 for t in client.last_stats['pts']))
            buf = io.BytesIO()
            Image.new('RGB', (672, 544)).save(buf, 'PNG')
            self.assertEqual(client.compare_pair(buf.getvalue(), '比较'), 1.25)
        with pool.session(self.root) as other:
            self.assertNotEqual(client.pid, other.pid)
            self.assertEqual(other.last_stats, {})
        self.assertEqual(list(self.cache.iterdir()), [])

    @unittest.skipUnless(sys.platform in ('win32', 'darwin'), 'native worker process')
    def test_two_projects_reuse_cpu_weights_not_media(self):
        from highlight_agent.agent import wemm_windows_pool as slots
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_LOCAL_REUSE='1',
                                     HIGHLIGHT_WIN_WARM='1', HIGHLIGHT_MAC_WARM='1'))
        pool = slots._Pool()
        self.addCleanup(pool.shutdown)
        pool.prefetch()
        self.assertIsNone(pool.slot, 'Do not preload on a CPU-only machine')
        paths = [self.root / f'project-{i}.mkv' for i in (1, 2)]
        for path in paths:
            _clip(path)
        with pool.session(self.root / 'one') as first:
            pid = first.pid
            self.assertFalse(first.info['model_cache_hit'])
            self.assertEqual(first.info['task_protocol'], 'native-local-v1')
            for _ in range(2):
                first.ask('声音', video=paths[0], start=.25, end=.75)
            self.assertTrue(first.last_stats['media_reused'])
        with pool.session(self.root / 'two') as second:
            self.assertEqual(pid, second.pid)
            self.assertTrue(second.info['model_cache_hit'])
            self.assertEqual(second.info['warm_generation'], 2)
            with self.assertRaises(RuntimeError):
                first.ask('expired')
            for path in paths:
                second.ask('声音', video=path, start=.25, end=.75)
                self.assertFalse(second.last_stats.get('media_reused'))
        pool.shutdown()
        self.assertIsNone(pool.slot)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_cpu_budget_depends_on_available_memory(self):
        with patch.object(native, '_peak_rss', return_value=100 << 20):
            small = native.CpuBudget(lambda: 10 << 30)
            big = native.CpuBudget(lambda: 40 << 30)
        self.assertGreater(big.rss_limit, small.rss_limit)
        with patch.object(native, '_peak_rss', return_value=17 << 30):
            with self.assertRaisesRegex(RuntimeError, '预算'):
                small.stats()
            stats = dict(big.stats(), device='cpu', dtype='torch.bfloat16')
            rt._device_stats(stats, 'cpu')
            with self.assertRaises(RuntimeError):
                rt._device_stats(dict(stats, peak_rss_mib=stats['rss_limit_mib'] + 1), 'cpu')
        for invalid in (True, -1, 1 << 64):
            with self.assertRaises(RuntimeError):
                native.CpuBudget(lambda: invalid)

    def test_reject_changed_sources_before_load(self):
        for name in ('test.py', 'shard.safetensors', 'SHA256SUMS'):
            path = self.model / name
            data = path.read_bytes()
            path.write_bytes(data + b'!')
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, '校验失败'):
                with rt.WeMMRuntime(self.root):
                    self.fail('bad snapshot accepted')
            path.write_bytes(data)
            self.assertEqual(list(self.cache.iterdir()), [])

    def test_cancel_active_worker(self):
        cancel = threading.Event()
        client = rt.WeMMRuntime(self.root, cancel)
        with self.assertRaisesRegex(RuntimeError, '取消'):
            with client:
                threading.Timer(.2, cancel.set).start()
                client.ask('stall')
        self.assertIsNotNone(client.returncode)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_snapshot_no_source_alias(self):
        dest = self.root / 'snapshot'
        native.verified_snapshot(self.model, _MANIFEST, dest, worker._copy_shard)
        for name, data in _FILES.items():
            (self.model / name).write_bytes(b'changed')
            self.assertEqual((dest / name).read_bytes(), data)
        self.assertFalse((dest / 'unknown.py').exists())

    def test_memory_and_device(self):
        with self.assertRaisesRegex(RuntimeError, '8 GiB'):
            native.CpuBudget(lambda: 7 << 30)
        budget = native.CpuBudget(lambda: 10 << 30)
        budget.available_ram = lambda: 512 << 20
        with self.assertRaisesRegex(RuntimeError, '1 GiB'):
            budget.begin()
        with patch.object(native, '_peak_rss', return_value=budget.rss_limit + 1), self.assertRaisesRegex(RuntimeError, '预算'):
            budget.stats()
        mask = 'GPU-12345678-1234-1234-1234-123456789abc'
        flags = SimpleNamespace(isolated=True, dont_write_bytecode=True)
        args = SimpleNamespace(flags=flags, argv=['worker', '42', 'cpu'], platform='win32')
        fake = SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES': '-1'})
        calls = []
        lease = object()
        shared = {'acquire_gpu': lambda *a: calls.append(a) or lease}
        with patch.multiple(worker, _ROOT=str(self.root), _NATIVE=True, _shared=shared, _native_lease=None,
                            sys=args, os=fake):
            self.assertEqual(worker._launch_device(), 'cpu')
            self.assertFalse(calls)
            args.argv[-1] = 'cuda'
            with self.assertRaises(RuntimeError):
                worker._launch_device()
            fake.environ['CUDA_VISIBLE_DEVICES'] = mask
            self.assertEqual(worker._launch_device(), 'cuda:0')
            self.assertEqual(calls, [(self.root, 42)])
            self.assertIs(worker._native_lease, lease)

    def test_windows_pipe_on_host(self):
        env = rt._environment(str(self.root))
        for mode in ('full', 'partial', 'oversize', 'crash', 'cancel', 'success'):
            with self.subTest(mode=mode), patch.object(rt, '_WINDOWS', True):
                cancel = threading.Event()
                client = rt.WeMMRuntime(self.root, cancel)
                code = {
                    'full': 'import time;time.sleep(8)',
                    'partial': 'import time;print("{", end="");time.sleep(8)',
                    'oversize': 'print("x" * (2**20+1))',
                    'crash': 'raise SystemExit(7)',
                    'cancel': 'import time;time.sleep(8)',
                    'success': 'import json;print(json.dumps({"text":json.loads(input())["prompt"],"stats":{}}))',
                }[mode]
                request = {'prompt': '中文' * 30000} if mode in ('full', 'success') else None
                python = sys._base_executable if sys.platform == 'win32' else sys.executable
                client._proc = subprocess.Popen([python, '-IBu', '-X', 'utf8', '-c', code], cwd=self.root,
                                                env=env, stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                try:
                    if mode == 'cancel':
                        threading.Timer(.05, cancel.set).start()
                    if mode == 'success':
                        self.assertEqual(client._exchange(request, 5)['text'], request['prompt'])
                    else:
                        reason = {'cancel': '取消', 'oversize': '响应过大', 'crash': '意外退出'}.get(mode, '超时')
                        with self.assertRaisesRegex(RuntimeError, reason):
                            client._exchange(request, .2 if mode in ('full', 'partial') else 4)
                finally:
                    client.close()
                self.assertIsNotNone(client.returncode)
                self.assertIsNone(client._io_thread)


if __name__ == '__main__':
    unittest.main()
