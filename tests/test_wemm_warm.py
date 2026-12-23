"""No weights, GPU or media. Run the actual isolated server, fork, lease and pipe protocol."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _fixture():
    # This file doubles as the isolated -IBu worker. Replace only the heavy dependencies.
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent/wemm_worker.py'
    spec = importlib.util.spec_from_file_location('worker', path)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    assert w._MODEL == Path.cwd().parent.parent / 'models/WeMM-Video-2B'

    def available():
        assert os.environ['CUDA_VISIBLE_DEVICES'] and sys.argv[2] == 'cuda'
        return True

    cuda = SimpleNamespace(is_initialized=lambda: False, _is_in_bad_fork=lambda: False,
                           is_available=available, device_count=lambda: int(available()),
                           get_device_name=lambda i: 'NVIDIA Next' if os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-abcdef12-')
                           else 'NVIDIA Test')
    torch = SimpleNamespace(cuda=cuda, _C=SimpleNamespace(_cuda_getDeviceCount=cuda.device_count),
                            __version__='fixture', bfloat16='torch.bfloat16', device=str,
                            set_num_threads=lambda n: None, set_num_interop_threads=lambda n: None)
    owner = os.getpid()
    prefetch = sys.argv[2] == 'prefetch'
    w._CpuBudget._require_ram = staticmethod(lambda gib: 12 << 30)
    root = Path.cwd().parent
    if sys.argv[2] == 'prefetch' and (root / 'unsafe').exists():
        condition = (root / 'unsafe').read_text()
        if condition == 'thread':
            threading.Thread(target=time.sleep, args=(10,), daemon=True).start()
        elif condition == 'driver':
            # A harmless mmap with the driver's basename, never a real library.
            import mmap
            path = Path.cwd() / 'libcuda.so.1'
            path.write_bytes(b'test')
            with path.open('rb') as marker:
                torch.mapping = mmap.mmap(marker.fileno(), 0, access=mmap.ACCESS_READ)
        elif condition in ('torch', 'transformers'):
            sys.modules[condition] = SimpleNamespace()

        def unsafe_fork():
            (root / 'forked').touch()
            raise AssertionError('unsafe fork')

        os.fork = unsafe_fork

    def snapshot(path, stack, *, image=None, stamps=None):
        path.mkdir()
        if image is None:
            return 0.
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        if (root / 'unsafe').exists():
            (root / 'started').touch()
        marker = path.parents[1] / 'identity'
        marker.touch()
        stamps[marker] = w._stamp(marker.lstat())
        # One marker, not a model: the second generation must inherit the same sealed fd.
        import fcntl
        fd = os.memfd_create('marker', os.MFD_ALLOW_SEALING)
        stack.callback(os.close, fd)
        os.write(fd, b'checked')
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
        image.update(marker=fd, plain=b'original')
        return .1

    def budget(torch):
        assert torch.cuda.is_available() and torch._C._cuda_getDeviceCount() == 1
        stats = dict(total_mib=19000, budget_mib=7600, allocator_fraction=.4, reserved_before_mib=0,
                     free_before_mib=17000, free_after_mib=10000, peak_allocated_mib=6000, peak_reserved_mib=7000)
        return SimpleNamespace(stats=stats.copy, begin=lambda: None)

    class Auto:
        def __getattr__(self, name):
            if name not in ('AutoProcessor', 'AutoModelForImageTextToText'):
                raise AttributeError(name)
            assert sys.argv[2] in ('cuda', 'cpu')
            if prefetch:
                assert os.getpid() != owner and cuda.is_available()
                with (root / 'imports').open('a') as log:
                    print(os.getpid(), name, file=log)
            imported_pid, home = os.getpid(), Path(os.environ['HOME'])

            def load(path, **options):
                assert options['local_files_only'] and options['token'] is False
                assert home == Path.cwd() and os.getpid() == imported_pid
                if name == 'AutoProcessor':
                    if prefetch:
                        snapshot = Path(path)
                        assert (snapshot / 'marker').read_bytes() == b'checked'
                        assert (snapshot / 'plain').read_bytes() == b'original'
                        (snapshot / 'plain').write_bytes(b'changed')
                        (home / 'state').touch(exist_ok=False)
                    return []
                device = options['device_map']['']
                model = SimpleNamespace(device=device, dtype='torch.bfloat16', parameters=lambda: (),
                                        config=SimpleNamespace(_attn_implementation='sdpa'))
                model.eval = lambda: model
                return model

            return SimpleNamespace(from_pretrained=load)

    class Fixtures:
        modules = dict(av=SimpleNamespace(), torch=torch, transformers=Auto())

        def find_spec(self, name, *args):
            if name in self.modules:
                if prefetch:
                    assert os.getpid() != owner  # Never import into the forking process.
                    if name == 'torch':
                        assert sys.argv[2] == 'prefetch' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
                        # Simulate the driver mapping performed by the CUDA torch wheel at import.
                        import mmap
                        marker = Path.cwd() / 'libcuda.so.1'
                        marker.write_bytes(b'test')
                        with marker.open('rb') as fd:
                            torch.mapping = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
                    elif name == 'transformers':
                        assert sys.argv[2] == 'cuda' and cuda.is_available()
                return importlib.util.spec_from_loader(name, self)

        def create_module(self, spec):
            return self.modules[spec.name]

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Fixtures())

    def ask(torch, processor, model, budget, req, *, media_cache):
        if req['prompt'] == 'crash':
            os._exit(9)
        if req['prompt'] == 'stall':
            time.sleep(30)
        processor.append(req['prompt'])
        return dict(text=req['prompt'], stats=dict(budget.stats(), request_pid=os.getpid(), calls=len(processor)))

    w._verified_snapshot, w._cuda_budget, w._ask = snapshot, budget, ask
    return w._main()


if __name__ == '__main__' and sys.flags.isolated and len(sys.argv) > 2 and sys.argv[1].isdigit():
    sys.exit(_fixture())

from highlight_agent.agent import acceleration as accel, wemm_runtime as rt, wemm_pool as wp


class RuntimeRootTests(unittest.TestCase):
    def isolated_import(self, module, root):
        import importlib.util
        spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
        isolated = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            if root is None:
                os.environ.pop('HIGHLIGHT_RUNTIME_ROOT', None)
            else:
                os.environ['HIGHLIGHT_RUNTIME_ROOT'] = root
            spec.loader.exec_module(isolated)
        return isolated

    def test_absolute_install_root_is_frozen_and_forwarded(self):
        with tempfile.TemporaryDirectory(prefix='本机 目录') as root:
            runtime = self.isolated_import(rt, root)
            worker = self.isolated_import(wp.worker, root)
            self.assertEqual(runtime._CACHE, Path(root) / 'runtime')
            self.assertEqual(worker._MODEL, Path(root) / 'models/WeMM-Video-2B')
            with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT='other', UNRELATED='not-forwarded'):
                env = runtime._environment(root)
            self.assertEqual(env['HIGHLIGHT_RUNTIME_ROOT'], root)
            self.assertNotIn('UNRELATED', env)
            self.assertNotIn('PYTHONPATH', env)
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')

    def test_legacy_and_invalid_roots(self):
        runtime = self.isolated_import(rt, None)
        self.assertNotIn('HIGHLIGHT_RUNTIME_ROOT', runtime._environment('home'))
        self.assertEqual(runtime._CACHE, Path('/mnt/e/cache/highlight_wemm/runtime'))
        self.assertEqual(self.isolated_import(wp.worker, None)._MODEL, Path('/mnt/e/models/WeMM-Video-2B'))
        for module in (rt, wp.worker):
            for value in ('', '.', 'relative', str(Path.cwd() / '..' / 'other')):
                with self.subTest(module=module.__name__, value=value), self.assertRaisesRegex(ValueError, '绝对路径'):
                    self.isolated_import(module, value)


@unittest.skipUnless(sys.platform.startswith('linux'), 'WSL / Linux')
class WarmTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'runtime'
        self.root.mkdir()
        self.device = accel.Device('test', 'NVIDIA Test', 'cuda', 0, 'GPU-12345678-1234-1234-1234-123456789abc')
        self.pool = wp._Pool()
        # The editor and its fork worker can run different interpreters. Some
        # standalone editor builds omit fcntl seal constants required by the worker.
        python = Path(os.environ.get('HIGHLIGHT_TEST_WORKER_PYTHON', sys.executable))
        self.enterContext(patch.multiple(rt, _CACHE=self.root, _ROOT=temp.name, _WORKER=Path(__file__).resolve(),
                                         _PYTHON=python, _LOAD_TIMEOUT=5, _ASK_TIMEOUT=4))
        self.enterContext(patch.object(wp, 'pool', self.pool))
        self.candidate = self.enterContext(patch.object(wp, '_candidate', return_value=self.device))
        self.enterContext(patch.object(wp.worker._CpuBudget, '_require_ram'))
        self.enterContext(patch.object(accel, 'candidates', return_value=(self.device,)))
        self.enterContext(patch.object(accel, '_default', 'auto'))
        self.addCleanup(self.pool.shutdown)

    def wait(self, check):
        with self.pool.cv:
            self.assertTrue(self.pool.cv.wait_for(check, 7), 'pool state timeout')

    def idle(self):
        self.wait(lambda: self.pool.slot is not None and self.pool.slot.ready and not self.pool.slot.borrowed)
        return self.pool.slot

    def unlocked(self):
        import fcntl
        with (self.root / 'gpu.lock').open('a') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_async_single_slot_reuse_and_discard(self):
        started, gate = threading.Event(), threading.Event()

        def prepare():
            started.set()
            gate.wait(3)
            return self.device

        self.candidate.side_effect = prepare
        thread = threading.Thread(target=rt.prefetch_wemm)
        thread.start()
        self.assertTrue(started.wait(2))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        rt.prefetch_wemm()
        gate.set()
        slot = self.idle()
        self.unlocked()
        old = threading.Event()
        with rt.warm_session(self.root / 'first', old) as first:
            self.assertEqual(first.info['warm_generation'], 1)
            self.assertIs(first.info['cache_hit'], False)
            self.assertIs(first.info['prefetched'], True)
            self.assertEqual(first.info['snapshot_pid'], slot.pid)
            with self.assertRaises(BlockingIOError):
                self.unlocked()
            self.assertEqual(first.ask('a'), 'a')
            self.assertEqual(first.ask('again'), 'again')
            self.assertEqual(first.last_stats['calls'], 2)
        self.assertFalse(Path(f'/proc/{first.pid}').exists())
        self.unlocked()
        old.set()
        self.assertIs(slot, self.idle())
        with rt.warm_session(self.root / 'second') as second:
            rt.discard_wemm()
            self.assertEqual(second.info['warm_generation'], 2)
            self.assertIs(second.info['cache_hit'], True)
            self.assertIs(second.info['model_cache_hit'], False)
            self.assertEqual(second.info['dependencies_pid'], second.pid)
            self.assertFalse(second.info['dependencies_cache_hit'])
            self.assertEqual(second.info['manifest_sha256'], wp.worker._MANIFEST)
            for key in ('prefetch_snapshot_s', 'prefetch_import_s', 'prefetch_wait_s', 'activation_s',
                        'processor_s', 'model_setup_s', 'av_transformers_s', 'load_s'):
                self.assertGreaterEqual(second.info[key], 0)
            self.assertEqual(second.info['snapshot_pid'], slot.pid)
            self.assertNotEqual(first.pid, second.pid)
            self.assertEqual(second.last_stats, {})
            self.assertEqual(second.ask('b'), 'b')
            self.assertEqual(second.last_stats['calls'], 1)
            with self.assertRaises(RuntimeError):
                first.ask('past')
        self.wait(lambda: self.pool.slot is None)
        self.unlocked()
        self.assertEqual(self.candidate.call_count, 1)
        self.assertEqual((self.root / 'imports').read_text().splitlines(),
                         [f'{pid} {name}' for pid in (first.pid, second.pid)
                          for name in ('AutoModelForImageTextToText', 'AutoProcessor')])
        for name, client, other in [('first', first, second), ('second', second, first)]:
            text = (self.root / name / 'test_wemm_warm.log').read_text()
            self.assertIn(f'"request_pid": {client.pid}', text)
            self.assertNotIn(f'"request_pid": {other.pid}', text)

    def test_concurrent_jobs_share_only_the_snapshot(self):
        from concurrent.futures import ThreadPoolExecutor
        rt.prefetch_wemm()
        slot = self.idle()
        barrier = threading.Barrier(4)

        def job(idx):
            barrier.wait(3)
            with rt.warm_session(self.root / str(idx)) as runtime:
                self.assertEqual(runtime.info['snapshot_pid'], slot.pid)
                self.assertEqual(runtime.ask(str(idx)), str(idx))
                return runtime.info['warm_generation']

        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertEqual(sorted(executor.map(job, range(4))), [1, 2, 3, 4])
        self.unlocked()

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='0')
    def test_plain_runtime_does_not_consume_ui_slot(self):
        rt.prefetch_wemm()
        slot = self.idle()
        with rt.WeMMRuntime(self.root) as cli:
            self.assertNotIn('warm_generation', cli.info)
            self.assertEqual(cli.ask('one shot'), 'one shot')
        self.assertFalse(list(self.root.rglob('*.log')))
        self.assertIs(slot, self.idle())
        self.assertEqual(slot.generation, 1)

    def test_crash_no_replay(self):
        rt.prefetch_wemm()
        with self.assertRaisesRegex(RuntimeError, '意外退出'):
            with rt.warm_session(self.root) as runtime:
                self.assertIn('warm_generation', runtime.info)
                runtime.ask('crash')
        self.wait(lambda: self.pool.slot is None)
        self.unlocked()

    def test_cancel_running_and_queued(self):
        rt.prefetch_wemm()
        event, queued = threading.Event(), threading.Event()
        with self.assertRaisesRegex(RuntimeError, '取消'):
            with rt.warm_session(self.root, event) as runtime:
                self.assertIn('warm_generation', runtime.info)
                threading.Timer(.1, queued.set).start()
                with self.assertRaisesRegex(RuntimeError, '取消'):
                    with rt.warm_session(self.root, queued):
                        self.fail('entered in parallel')
                threading.Timer(.2, event.set).start()
                runtime.ask('stall')
        self.wait(lambda: self.pool.slot is None)
        self.assertFalse(Path(f'/proc/{runtime.pid}').exists())
        self.unlocked()

    def test_cpu_switch_no_second_snapshot(self):
        rt.prefetch_wemm()
        slot = self.idle()
        with patch.object(accel, '_default', 'cpu'), patch.object(accel, 'candidates', return_value=(accel._CPU,)):
            with rt.warm_session(self.root) as runtime:
                self.assertIsNotNone(slot.returncode)
                self.assertEqual(runtime.info['device'], 'cpu')
                self.unlocked()

    def test_cold_and_failure_fallback(self):
        with rt.warm_session(self.root) as runtime:
            self.assertNotIn('warm_generation', runtime.info)
        self.candidate.assert_not_called()
        self.candidate.side_effect = OSError('unavailable')
        rt.prefetch_wemm()
        with rt.warm_session(self.root) as runtime:
            self.assertNotIn('warm_generation', runtime.info)
            self.assertEqual(runtime.ask('cold'), 'cold')
        self.unlocked()

    def test_idle_timeout(self):
        with patch.object(wp, '_IDLE', .3):
            rt.prefetch_wemm()
            slot = self.idle()
            self.wait(lambda: self.pool.slot is None)
            self.assertIsNotNone(slot.returncode)
            self.unlocked()

    def test_discard_during_prefetch_and_restart(self):
        started, gate = threading.Event(), threading.Event()

        def prepare():
            started.set()
            gate.wait(3)
            return self.device

        self.candidate.side_effect = prepare
        rt.prefetch_wemm()
        self.assertTrue(started.wait(2))
        abandoned = self.pool.slot
        rt.discard_wemm()
        rt.prefetch_wemm()
        gate.set()
        self.assertIsNot(abandoned, self.idle())
        self.assertIsNone(abandoned.pid)
        self.pool.shutdown()
        self.assertIsNone(self.pool.slot)
        self.unlocked()

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_prefetch_while_lock_busy_then_cancel_wait(self):
        import fcntl
        with (self.root / 'gpu.lock').open('a') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rt.prefetch_wemm()
            slot = self.idle()
            event = threading.Event()
            threading.Timer(.2, event.set).start()
            with self.assertRaisesRegex(RuntimeError, '取消'):
                with rt.warm_session(self.root, event):
                    self.fail('activated without a lease')
            self.wait(lambda: self.pool.slot is None)
            self.assertIsNotNone(slot.returncode)
            self.assertFalse((self.root / 'test_wemm_warm.log').exists())
        self.unlocked()

    def test_device_change_drops_slot_and_cold_path_keeps_selection(self):
        rt.prefetch_wemm()
        slot = self.idle()
        other = accel.Device('next', 'NVIDIA Next', 'cuda', 1, 'GPU-abcdef12-1234-1234-1234-123456789abc')
        event = threading.Event()
        with patch.object(accel, '_default', 'next'), patch.object(accel, 'candidates', return_value=(other,)):
            with rt.warm_session(self.root, event) as runtime:
                self.assertIsNotNone(slot.returncode)
                self.assertNotIn('warm_generation', runtime.info)
                self.assertEqual(accel.report(event)['wemm'], other.label)
        self.unlocked()

    def test_changed_snapshot_invalidated_before_use(self):
        rt.prefetch_wemm()
        slot = self.idle()
        (self.root / 'identity').write_bytes(b'changed')
        with rt.warm_session(self.root) as runtime:
            self.assertIsNotNone(slot.returncode)
            self.assertFalse(runtime.info['prefetched'])
            self.assertFalse(runtime.info['cache_hit'])
            self.assertEqual(runtime.ask('cold'), 'cold')
        self.unlocked()

    def test_unsafe_template_never_forks_and_can_start_cold(self):
        for condition in ('thread', 'driver', 'torch', 'transformers'):
            with self.subTest(condition=condition):
                (self.root / 'unsafe').write_text(condition)
                rt.prefetch_wemm()
                self.wait(lambda: self.pool.slot is None)
                self.assertTrue((self.root / 'started').is_file())
                (self.root / 'started').unlink()
                self.assertFalse((self.root / 'imports').exists())
                self.assertFalse((self.root / 'forked').exists())
                self.unlocked()
        with rt.warm_session(self.root) as runtime:
            self.assertFalse(runtime.info['prefetched'])
            self.assertEqual(runtime.ask('fresh'), 'fresh')

    def test_inference_timeout_reaps_without_replaying(self):
        rt.prefetch_wemm()
        self.idle()
        with patch.object(rt, '_ASK_TIMEOUT', .15), self.assertRaisesRegex(RuntimeError, '推理超时'):
            with rt.warm_session(self.root) as client:
                client.ask('stall')
        self.wait(lambda: self.pool.slot is None)
        self.assertFalse(Path(f'/proc/{client.pid}').exists())
        self.unlocked()

    def test_pre_media_activation_failure_falls_back_once(self):
        rt.prefetch_wemm()
        slot = self.idle()
        with patch.object(wp.socket, 'send_fds', side_effect=OSError('broken control')) as send:
            with rt.warm_session(self.root) as runtime:
                self.assertIsNotNone(slot.returncode)
                self.assertNotIn('warm_generation', runtime.info)
                self.assertEqual(runtime.ask('fresh'), 'fresh')
            send.assert_called_once()
        self.unlocked()


if __name__ == '__main__':
    unittest.main()
