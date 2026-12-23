"""Native Windows interpreter, pipes, isolation and private test mutex; no real GPU or weights."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


_FILE = 'tiny.safetensors'
_DATA = b'fixture'
_SUMS = f'{hashlib.sha256(_DATA).hexdigest()}  {_FILE}\n'.encode()
_MANIFEST = hashlib.sha256(_SUMS).hexdigest()
_UUID = 'GPU-12345678-1234-1234-1234-123456789abc'


def _name(root):
    return 'Local\\HighlightPoolTest-' + Path(root).name


def _fixture():
    # Execute the actual -IBu worker, changing only the model/dependencies and the mutex namespace.
    path = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent/wemm_worker.py'
    spec = importlib.util.spec_from_file_location('isolated_worker', path)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    assert sys.platform == 'win32' and sys.flags.dont_write_bytecode and sys.argv[2:] == ['cuda']
    assert not {'PYTHONPATH', 'HIGHLIGHT_TEST_MARKER', 'HTTP_PROXY'} & set(os.environ)
    assert not {'torch', 'transformers'} & set(sys.modules)
    root = Path(w._ROOT)
    assert Path.cwd().parent == root / 'runtime'
    w._MANIFEST = _MANIFEST
    real_isolate = w._native['isolate']

    def isolate(folder, parent):
        shared = real_isolate(folder, parent)
        api = shared['_win_api']

        def local(name, *args):
            fn = api(name, *args)
            if name != 'CreateMutexW':
                return fn

            def create(attrs, owner, mutex):
                assert mutex == r'Local\HighlightAgent_NativeAI_GPU_v1'
                return fn(attrs, owner, _name(root))
            return create

        shared['acquire_gpu'].__globals__['_win_api'] = local
        shared['available_ram'] = lambda: 0 if (root / 'low_ram').exists() else 8 << 30
        return shared

    w._native['isolate'] = isolate
    mask = os.environ['CUDA_VISIBLE_DEVICES']
    assert w._valid_mask(mask)

    def properties(i):
        assert i == 0 and w._native_lease
        wrong = w._win_warm() and (root / 'wrong_card').exists()
        return NS(uuid='wrong' if wrong else mask)

    def memory(i):
        # Load with an empty pool, then retain 7 GiB. External usage can change between borrows.
        own = getattr(cuda, 'pool', 0)
        if (root / 'low_vram').exists():
            return 64 << 20, 24 << 30
        available = 10 if (root / 'busy_gpu').exists() else 18
        return (available << 30) - own, 24 << 30

    cuda = NS(is_available=lambda: True, device_count=lambda: 1, get_device_properties=properties,
              is_bf16_supported=lambda including_emulation: not including_emulation,
              get_device_name=lambda i: 'NVIDIA Fixture' if mask == _UUID else 'NVIDIA Other',
              mem_get_info=memory,
              set_per_process_memory_fraction=lambda n, device: setattr(cuda, 'fraction', n),
              get_per_process_memory_fraction=lambda i: cuda.fraction,
              memory_reserved=lambda i: getattr(cuda, 'pool', 0), max_memory_reserved=lambda i: 7 << 30,
              max_memory_allocated=lambda i: 6 << 30, reset_peak_memory_stats=lambda i: None,
              synchronize=lambda: setattr(cuda, 'synced', True), empty_cache=lambda: setattr(cuda, 'freed', True))
    torch = NS(__version__='fixture', bfloat16='torch.bfloat16', version=NS(cuda='fixture'), cuda=cuda, device=str)

    def load(folder, **options):
        assert w._native_lease and options['local_files_only'] and options['token'] is False
        assert (Path(folder) / _FILE).read_bytes() == _DATA
        if w._win_warm() and (root / 'block_load').exists():
            (root / 'loading').touch()
            time.sleep(20)
        if 'dtype' not in options:
            return NS(calls=0)
        assert options['device_map'] == {'': 'cuda:0'} and options['use_safetensors']
        cuda.pool = 7 << 30
        model = NS(device='cuda:0', dtype=options['dtype'], parameters=lambda: (), model=NS(rope_deltas=None),
                   config=NS(_attn_implementation=options['attn_implementation']))
        model.eval = lambda: model
        model.modules = lambda: [model, model.model]
        return model

    auto = NS(from_pretrained=load)

    class Fixtures:
        modules = dict(torch=torch, av=NS(), transformers=NS(AutoProcessor=auto, AutoModelForImageTextToText=auto))

        def find_spec(self, name, *args):
            if name in self.modules:
                assert w._native_lease  # Must precede even the first torch import.
                return importlib.util.spec_from_loader(name, self)

        def create_module(self, spec):
            return self.modules[spec.name]

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Fixtures())

    def ask(torch, processor, model, budget, req, *, media_cache):
        with (root / 'requests').open('a') as out:
            print(os.getpid(), file=out)
        if req['prompt'] == 'stall':
            time.sleep(20)
        if req['prompt'] == 'crash':
            os._exit(7)
        if not processor.calls:
            assert not media_cache and model.model.rope_deltas is None
            assert not hasattr(model, '_cache') and getattr(model.model, 'past_key_values', None) is None
        processor.calls += 1
        model.model.rope_deltas = model.model.past_key_values = model._cache = req['prompt']
        budget.begin()
        stats = dict(mode='text', calls=processor.calls, synced=getattr(cuda, 'synced', False),
                     freed=getattr(cuda, 'freed', False), **budget.stats())
        if req['video']:
            stats.update(mode='video_audio', has_audio=True, audio_tokens=2, media_reused=bool(media_cache))
            media_cache[req['video']] = ('frames', 'wave')
        return dict(text=req['prompt'], stats=stats)

    def compare(torch, processor, model, budget, req):
        assert req['op'] == 'compare_pair'
        return dict(score=1.25, stats=dict(mode='image_pair', input_tokens=5, grid=[[1, 2, 2]], **budget.stats()))

    w._ask, w._compare_pair = ask, compare
    return w._main()


if __name__ == '__main__' and sys.flags.isolated and len(sys.argv) > 2 and sys.argv[1].isdigit():
    sys.exit(_fixture())

from highlight_agent.agent import acceleration as accel, native_runtime, wemm_runtime as rt
from highlight_agent.agent import wemm_windows_pool as wp, wemm_worker as worker


@unittest.skipUnless(sys.platform == 'win32', 'native Windows only')
class WindowsPoolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='预读 测试')))
        self.cache = self.root / 'runtime'
        self.model = self.root / 'models/WeMM-Video-2B'
        self.model.mkdir(parents=True)
        (self.model / 'SHA256SUMS').write_bytes(_SUMS)
        (self.model / _FILE).write_bytes(_DATA)
        self.device = accel.Device('first', 'NVIDIA Fixture', 'cuda', 0, _UUID)
        self.pool = wp._Pool()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_WIN_WARM='1', HIGHLIGHT_TEST_MARKER='private'))
        self.enterContext(patch.multiple(rt, _ROOT=str(self.root), _CACHE=self.cache, _WORKER=Path(__file__).resolve(),
                                         _PYTHON=Path(sys.executable), _LOAD_TIMEOUT=6, _ASK_TIMEOUT=4))
        self.enterContext(patch.object(wp, 'pool', self.pool))
        self.enterContext(patch.object(worker, '_MANIFEST', _MANIFEST))
        self.enterContext(patch.object(accel, '_default', 'auto'))
        self.devices = self.enterContext(patch.object(accel, 'candidates', return_value=(self.device,)))
        self.addCleanup(self.pool.shutdown)

    def wait(self, check, timeout=7):
        with self.pool.cv:
            self.assertTrue(self.pool.cv.wait_for(check, timeout), 'slot did not reach expected state')

    def idle(self):
        self.wait(lambda: self.pool.slot is not None and self.pool.slot.ready and not self.pool.slot.borrowed)
        return self.pool.slot

    def gone(self):
        self.wait(lambda: self.pool.slot is None)
        if self.cache.exists():
            self.assertEqual(list(self.cache.iterdir()), [])

    def process_wait(self, pid):
        opened = native_runtime._win_api('OpenProcess', wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
        handle = opened(0x100000, False, pid)
        self.assertTrue(handle)
        self.addCleanup(native_runtime._win_api('CloseHandle', wt.BOOL, wt.HANDLE), handle)
        wait = native_runtime._win_api('WaitForSingleObject', wt.DWORD, wt.HANDLE, wt.DWORD)
        return lambda ms: wait(handle, ms)

    @contextmanager
    def mutex(self):
        create = native_runtime._win_api('CreateMutexW', wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
        wait = native_runtime._win_api('WaitForSingleObject', wt.DWORD, wt.HANDLE, wt.DWORD)
        close = native_runtime._win_api('CloseHandle', wt.BOOL, wt.HANDLE)
        release = native_runtime._win_api('ReleaseMutex', wt.BOOL, wt.HANDLE)
        handle = create(None, False, _name(self.root))
        if not handle:
            raise ct.WinError(ct.get_last_error())
        try:
            yield lambda ms: wait(handle, ms)
        finally:
            release(handle)
            close(handle)

    def test_disabled_cpu_or_missing_returns_none(self):
        with patch.object(rt.subprocess, 'Popen') as popen:
            for flag in ('', 'true', '0', ' 1'):
                with patch.dict(os.environ, HIGHLIGHT_WIN_WARM=flag):
                    rt.prefetch_wemm()
                    self.assertIsNone(rt.warm_session(self.root))
                    self.assertIsNone(self.pool.thread)
            with patch.object(accel, '_default', 'cpu'):
                rt.prefetch_wemm()
                self.assertIsNone(rt.warm_session(self.root))
            self.devices.assert_not_called()
            self.devices.return_value = (accel._CPU,)
            self.assertIsNone(rt.warm_session(self.root))
            self.devices.return_value = (self.device,)
            with patch.object(rt, '_PYTHON', self.root / 'missing'):
                self.assertIsNone(rt.warm_session(self.root))
            (self.model / 'SHA256SUMS').unlink()
            rt.prefetch_wemm()
            self.gone()
            self.assertIsNone(rt.warm_session(self.root))
            popen.assert_not_called()

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_async_reuse_task_and_log_isolation(self):
        from PIL import Image
        started, gate = threading.Event(), threading.Event()

        def candidates(*args, **kwargs):
            started.set()
            gate.wait(4)
            return self.device,

        self.devices.side_effect = candidates
        thread = threading.Thread(target=rt.prefetch_wemm)
        thread.start()
        self.assertTrue(started.wait(2))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        rt.prefetch_wemm()
        gate.set()
        slot = self.idle()
        self.assertEqual(self.devices.call_count, 1)
        self.assertTrue(native_runtime.matches_worker(slot._proc.pid, slot.pid))
        self.assertFalse((self.root / 'requests').exists())
        video = self.root / 'fixture.mp4'
        video.touch()
        old = threading.Event()
        with rt.warm_session(self.root / 'one', cancel_event=old) as first:
            self.assertTrue(first.info['prefetched'])
            self.assertFalse(first.info['model_cache_hit'])
            self.assertEqual(first.info['warm_generation'], 1)
            self.assertEqual(first.pid, slot.pid)
            self.assertEqual(first.ask('private-one', video=video), 'private-one')
            self.assertFalse(first.last_stats['media_reused'])
            first.ask('new question', video=video)
            self.assertTrue(first.last_stats['media_reused'])
        self.assertEqual(accel.report(old)['wemm'], self.device.label)
        old.set()
        self.assertIsNone(slot._cancel)
        self.assertEqual(slot.last_stats, {})
        with rt.warm_session(self.root / 'two') as second:
            self.assertEqual(first.pid, second.pid)
            self.assertEqual(second.info['warm_generation'], 2)
            self.assertTrue(second.info['model_cache_hit'] and second.info['dependencies_cache_hit'])
            self.assertEqual(second.last_stats, {})
            with self.assertRaisesRegex(RuntimeError, '关闭'):
                first.ask('stale')
            first.close()
            self.assertEqual(second.ask('private-two', video=video), 'private-two')
            self.assertFalse(second.last_stats['media_reused'])
            self.assertEqual(second.last_stats['calls'], 1)
            self.assertTrue(second.last_stats['synced'] and second.last_stats['freed'])
            png = io.BytesIO()
            Image.new('RGB', (672, 544)).save(png, 'PNG')
            rt.discard_wemm()  # Borrowed slot is retired, not killed under the caller.
            self.assertEqual(second.compare_pair(png.getvalue(), 'compare'), 1.25)
        self.gone()
        self.assertIsNotNone(slot.returncode)
        for generation, folder in enumerate(('one', 'two'), 1):
            log = (self.root / folder / 'test_win_pool.log').read_text(encoding='utf-8')
            self.assertNotIn('private-', log)
            self.assertNotIn(_UUID, log)
            rows = [json.loads(line) for line in log.splitlines()]
            self.assertEqual(rows[0]['warm_generation'], generation)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]['calls'], 1)

    def test_no_prefetch_then_concurrent_sessions_serialize(self):
        def job(n):
            with rt.warm_session(self.root / str(n)) as client:
                self.assertEqual(client.ask(str(n)), str(n))
                self.assertEqual(client.last_stats['calls'], 1)
                return client.pid, client.info['warm_generation'], client.info['prefetched']
        with ThreadPoolExecutor(max_workers=3) as executor:
            rows = sorted(executor.map(job, range(3)))
        self.assertEqual(len({r[0] for r in rows}), 1)
        self.assertEqual([row[1:] for row in rows], [(1, False), (2, True), (3, True)])
        self.pool.shutdown()
        self.gone()

    def test_idle_or_loading_yields_mutex_but_not_active(self):
        with self.mutex() as wait:
            self.assertEqual(wait(0), 0)
            rt.prefetch_wemm()
            self.gone()  # optional prefetch will not queue behind another job
        rt.prefetch_wemm()
        self.idle()
        with self.mutex() as wait:
            self.assertIn(wait(2500), (0, 0x80))  # No direct discard or UI signal needed.
        self.gone()
        (self.root / 'block_load').touch()
        rt.prefetch_wemm()
        self.wait_loading()
        with self.mutex() as wait:
            self.assertIn(wait(2500), (0, 0x80))
        self.gone()
        (self.root / 'block_load').unlink()
        with rt.warm_session(self.root) as client:
            with self.mutex() as wait:
                self.assertEqual(wait(250), 0x102)
                self.assertEqual(client.ask('held'), 'held')
        rt.discard_wemm()
        self.gone()

    def wait_loading(self):
        deadline = time.monotonic() + 5
        while not (self.root / 'loading').exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.02)

    def test_discard_before_start_confirmation(self):
        original = wp._Slot._exchange
        entered, release = threading.Event(), threading.Event()

        def gate(slot, request, timeout):
            if slot._win_worker is None:
                entered.set()
                release.wait(4)
            return original(slot, request, timeout)

        with patch.object(wp._Slot, '_exchange', gate):
            rt.prefetch_wemm()
            self.assertTrue(entered.wait(4))
            slot = self.pool.slot
            rt.discard_wemm()
            release.set()
            self.gone()
            self.assertIsNotNone(slot.returncode)
            self.assertIsNone(slot._io_thread)
            self.assertFalse((self.root / 'requests').exists())

    def test_discard_loading_and_restart(self):
        flag = self.root / 'block_load'
        flag.touch()
        rt.prefetch_wemm()
        self.wait_loading()
        old = self.pool.slot
        rt.discard_wemm()
        flag.unlink()
        rt.prefetch_wemm()
        self.assertIsNot(self.idle(), old)
        self.assertIsNotNone(old.returncode)
        self.assertIsNone(old._io_thread)
        rt.discard_wemm()
        self.gone()

    def test_cancel_loading_queued_inflight_and_between_calls(self):
        flag = self.root / 'block_load'
        flag.touch()
        rt.prefetch_wemm()
        self.wait_loading()
        event = threading.Event()
        threading.Timer(.1, event.set).start()
        with self.assertRaisesRegex(RuntimeError, '取消'):
            with rt.warm_session(self.root, event):
                self.fail('activated after cancel')
        self.gone()
        flag.unlink()
        for prompt in ('stall', None):
            event, queued = threading.Event(), threading.Event()
            with self.assertRaisesRegex(RuntimeError, '取消'):
                with rt.warm_session(self.root, event) as client:
                    threading.Timer(.1, queued.set).start()
                    with self.assertRaisesRegex(RuntimeError, '取消'):
                        with rt.warm_session(self.root, queued):
                            self.fail('queued job entered')
                    self.assertEqual(client.ask('still live'), 'still live')
                    threading.Timer(.1, event.set).start()
                    if prompt:
                        client.ask(prompt)
                    else:
                        self.gone()
            self.gone()

    def test_handoff_confirms_interpreter_and_launcher_before_admission(self):
        rt.prefetch_wemm()
        slot = self.idle()
        waits = [self.process_wait(pid) for pid in {slot.pid, slot._proc.pid}]
        stopping, release = threading.Event(), threading.Event()
        stop = slot._win_worker.stop

        def slow_stop():
            stopping.set()
            release.wait(5)
            stop()

        def handoff():
            with self.pool.gpu_handoff(threading.Event()):
                rt.prefetch_wemm()
                self.assertIsNone(self.pool.slot)
                return [wait(0) for wait in waits]

        with patch.object(slot._win_worker, 'stop', slow_stop), ThreadPoolExecutor(2) as executor:
            future = executor.submit(handoff)
            try:
                self.assertTrue(stopping.wait(3))
                self.assertTrue(slot._closed.is_set())
                self.assertEqual([wait(0) for wait in waits], [0x102] * len(waits))
                executor.submit(rt.prefetch_wemm).result(timeout=1)
                self.assertFalse(future.done())
            finally:
                release.set()
            self.assertEqual(future.result(timeout=4), [0] * len(waits))
        self.gone()
        rt.prefetch_wemm()
        self.assertIsNot(self.idle(), slot)

    def test_handoff_timeout_or_cancellation_never_kills_borrower(self):
        def transfer(cancel):
            with self.pool.gpu_handoff(cancel):
                return True

        with ThreadPoolExecutor(2) as executor:
            with rt.warm_session(self.root) as client:
                borrower = self.pool.slot
                event = threading.Event()
                interrupted = executor.submit(transfer, event)
                self.wait(lambda: borrower.retire)
                event.set()
                with self.assertRaises(InterruptedError):
                    interrupted.result(timeout=1)
                with patch.object(rt, '_QUEUE_TIMEOUT', .1), self.assertRaisesRegex(accel.DeviceError, '超时'):
                    transfer(threading.Event())
                self.assertFalse(borrower._closed.is_set())
                self.assertEqual(client.ask('still live'), 'still live')
                pending = executor.submit(transfer, threading.Event())
                self.wait(lambda: self.pool.handoffs == 1)
                self.assertFalse(pending.done())
            self.assertTrue(pending.result(timeout=4))
        self.assertEqual(self.pool.handoffs, 0)
        self.gone()

    def test_unconfirmed_reap_refuses_handoff_and_successor(self):
        rt.prefetch_wemm()
        slot = self.idle()
        stop, proc = slot._win_worker.stop, slot._proc

        def unconfirmed():
            stop()  # 不遗留测试进程，但模拟句柄等待没有给出成功的确认。
            proc.wait(timeout=3)
            raise RuntimeError('unconfirmed')

        with patch.object(slot._win_worker, 'stop', unconfirmed):
            with self.assertRaises(accel.DeviceError), self.pool.gpu_handoff(threading.Event()):
                self.fail('handoff admitted after failed cleanup')
            self.gone()
        with self.assertRaises(accel.DeviceError):
            with rt.warm_session(self.root):
                self.fail('successor admitted after failed cleanup')
        rt.prefetch_wemm()
        self.assertIsNone(self.pool.slot)

    def test_cancelled_paused_lease_does_not_block_or_clear_successor(self):
        def enter(stack, name, event, cold):
            rt.prefetch_wemm()
            prefetched = self.idle()
            wait = self.process_wait(prefetched.pid)
            flag = self.root / 'wrong_card'
            if cold:
                flag.touch()  # 握手时发现设备不符，必须走真实冷启回退。
            try:
                client = stack.enter_context(rt.warm_session(self.root / name, event))
            finally:
                flag.unlink(missing_ok=True)
            self.assertIs(client.info['prefetched'], not cold)
            self.assertIs(self.pool.cold is client, cold)
            self.assertEqual(wait(0), 0 if cold else 0x102)
            return client

        for old_cold, new_cold in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(old_cold=old_cold, new_cold=new_cold), ExitStack() as stack:
                event = threading.Event()
                old_context = stack.enter_context(ExitStack())
                old = enter(old_context, 'old', event, old_cold)
                self.assertEqual(old.ask('A'), 'A')
                runtime = self.pool.cold if old_cold else self.pool.slot
                wait = self.process_wait(old.pid)
                event.set()  # A 停在两次 ask 之间，故意不退栈。
                self.assertEqual(wait(5000), 0)
                if not old_cold:
                    self.gone()
                else:
                    with runtime._lock:
                        self.assertIsNotNone(runtime.returncode)
                self.assertIsNone(self.pool.active)
                if old_cold == new_cold:
                    event.clear()  # 还覆盖同一个 Event 重用，不能把 Event 当作租约身份。
                else:
                    event = threading.Event()
                with patch.object(rt, '_QUEUE_TIMEOUT', 3):
                    new = enter(stack, 'new', event, new_cold)
                active, cold = self.pool.active, self.pool.cold
                self.assertIsNotNone(active)
                self.assertEqual(new.ask('B'), 'B')
                self.assertEqual(new.last_stats['calls'], 1)
                with self.assertRaisesRegex(RuntimeError, '关闭|取消'):
                    old.ask('stale')
                old.close()
                with self.assertRaisesRegex(RuntimeError, '关闭|取消'):
                    old_context.close()
                self.assertIs(self.pool.active, active)
                self.assertIs(self.pool.cold, cold)
                queued = threading.Event()
                threading.Timer(.1, queued.set).start()
                with self.assertRaisesRegex(RuntimeError, '取消'):
                    with rt.warm_session(self.root / 'queued', queued):
                        self.fail('cancelled waiter entered')
                self.assertIs(self.pool.active, active)
                self.assertEqual(new.ask('B-again'), 'B-again')
                self.assertEqual(new.last_stats['calls'], 2)
            rt.discard_wemm()
            self.gone()

    def test_transport_close_during_or_before_cancel_releases_exposed_lease(self):
        for cold in (True, False):
            for late in (False, True):
                with self.subTest(cold=cold, late=late), ExitStack() as contexts:
                    event, stopping, finish = (threading.Event() for _ in range(3))
                    rt.prefetch_wemm()
                    self.idle()
                    wrong = self.root / 'wrong_card'
                    if cold:
                        wrong.touch()
                    paused = contexts.enter_context(ExitStack())
                    a = paused.enter_context(rt.warm_session(self.root / 'A', event))
                    wrong.unlink(missing_ok=True)
                    self.assertIs(a.info['prefetched'], not cold)
                    self.assertEqual(a.ask('first'), 'first')
                    runtime = self.pool.cold if cold else self.pool.slot
                    waits = [self.process_wait(pid) for pid in {a.pid, runtime._proc.pid}]
                    stop = runtime._win_worker.stop

                    def held_stop():
                        stopping.set()
                        finish.wait(5)
                        stop()

                    with patch.object(runtime._win_worker, 'stop', held_stop), \
                            patch.object(runtime, '_wemm_request', side_effect=RuntimeError('failed request')), \
                            ThreadPoolExecutor(1) as executor:
                        failed = executor.submit(a.ask, 'fail')
                        try:
                            self.assertTrue(stopping.wait(3))
                            if not late:
                                event.set()
                            self.assertTrue(all(wait(0) == 0x102 for wait in waits))
                            self.assertIsNotNone(self.pool.active)
                        finally:
                            finish.set()
                        with self.assertRaisesRegex(RuntimeError, 'failed request'):
                            failed.result(timeout=5)
                    self.gone()
                    self.assertTrue(all(wait(0) == 0 for wait in waits))
                    if late:
                        event.set()  # 进程已退出，不能依赖还会有一次取消监视或 A 退栈。
                    with patch.object(rt, '_QUEUE_TIMEOUT', 1):
                        with self.pool.gpu_handoff(threading.Event()):
                            self.assertIsNone(self.pool.active)
                        b = contexts.enter_context(rt.warm_session(self.root / 'B'))
                    active = self.pool.active
                    self.assertEqual(b.ask('next'), 'next')
                    with self.assertRaisesRegex(RuntimeError, '取消|关闭'):
                        paused.close()
                    a.close()
                    self.assertIs(self.pool.active, active)
                    self.assertEqual(b.ask('again'), 'again')
                rt.discard_wemm()
                self.gone()

    def test_crash_timeout_and_user_error_do_not_replay(self):
        for prompt, error in (('crash', '意外退出'), ('stall', '推理超时'), ('ok', 'outside')):
            with patch.object(rt, '_ASK_TIMEOUT', .25), self.assertRaisesRegex(RuntimeError, error):
                with rt.warm_session(self.root) as client:
                    client.ask(prompt)
                    raise RuntimeError('outside')
            self.gone()
        self.assertEqual(len((self.root / 'requests').read_text().splitlines()), 3)

    def test_idle_expiry_cpu_and_preference_change(self):
        with patch.object(wp, '_IDLE', .35):
            rt.prefetch_wemm()
            slot = self.idle()
            self.gone()
            self.assertIsNotNone(slot.returncode)
        rt.prefetch_wemm()
        self.idle()
        with patch.object(accel, '_default', 'cpu'):
            self.assertIsNone(rt.warm_session(self.root))
            self.gone()
        rt.prefetch_wemm()
        self.idle()
        with patch.object(accel, '_default', 'next'):
            self.gone()

    def test_single_shot_and_identity_mismatch_never_borrow(self):
        rt.prefetch_wemm()
        slot = self.idle()
        with rt.WeMMRuntime(self.root) as single:
            self.assertNotIn('task_protocol', single.info)
            self.assertNotEqual(single.pid, slot.pid)
            self.assertEqual(single.ask('one'), 'one')
        self.gone()
        rt.prefetch_wemm()
        slot = self.idle()
        second = accel.Device('first', 'NVIDIA Other', 'cuda', 0, 'GPU-87654321-1234-1234-1234-123456789abc')
        self.devices.return_value = (second,)
        event = threading.Event()
        with rt.warm_session(self.root, event) as fresh:
            self.assertNotEqual(fresh.pid, slot.pid)
            self.assertFalse(fresh.info['prefetched'])
            self.assertEqual(accel.report(event)['wemm'], second.label)
        self.gone()

    def test_source_replaced_and_gpu_rechecked_before_media(self):
        rt.prefetch_wemm()
        self.idle()
        (self.model / _FILE).write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError, '校验失败'):
            with rt.warm_session(self.root):
                self.fail('accepted changed source')
        self.gone()
        (self.model / _FILE).write_bytes(_DATA)
        rt.prefetch_wemm()
        slot = self.idle()
        (Path(slot._tmp.name) / 'wemm_verified' / _FILE).write_bytes(b'changed')
        with rt.warm_session(self.root) as fresh:
            self.assertNotEqual(fresh.pid, slot.pid)
            self.assertFalse(fresh.info['prefetched'])
        self.gone()
        for flag in ('wrong_card', 'low_ram'):
            rt.prefetch_wemm()
            slot = self.idle()
            (self.root / flag).touch()
            with rt.warm_session(self.root) as fresh:
                self.assertNotEqual(fresh.pid, slot.pid)
                self.assertFalse(fresh.info['prefetched'])
            self.gone()
            (self.root / flag).unlink()
        self.assertFalse((self.root / 'requests').exists())

    def test_bad_reset_evicts_without_losing_completed_result(self):
        original = wp._Slot._exchange

        def bad_reset(slot, req, timeout):
            reply = original(slot, req, timeout)
            if req and req.get('op') == 'end_task':
                reply['stats']['cache_size'] = 1
            return reply

        with patch.object(wp._Slot, '_exchange', bad_reset):
            with rt.warm_session(self.root) as client:
                result = client.ask('success')
        self.assertEqual(result, 'success')
        self.gone()

    def test_normal_and_abrupt_editor_exit_release_real_interpreter(self):
        # A venv may have two PIDs. Wait on the actual interpreter, not just Popen's launcher.
        code = '''
import os, sys
from pathlib import Path
src = Path(sys.argv[1]).parent / 'src'
sys.path[:0] = [str(src), sys.argv[1]]
import test_win_pool as t
rt, pool = t.rt, t.wp.pool
assert all(Path(m.__file__).resolve().is_relative_to(src) for m in (rt, t.wp, t.worker))
rt._WORKER, rt._PYTHON = Path(t.__file__).resolve(), Path(sys.executable)
t.worker._MANIFEST = t._MANIFEST
t.accel.candidates = lambda *a, **k: (t.accel.Device('test', 'Fake', 'cuda', 0, t._UUID),)
rt.prefetch_wemm()
with pool.cv:
    assert pool.cv.wait_for(lambda: pool.slot is not None and pool.slot.ready, 6)
    Path('pid.tmp').write_text(f'{pool.slot.pid} {pool.slot._proc.pid}')
    Path('pid.tmp').replace('pid')
if sys.stdin.buffer.read(1) == b'!':
    os._exit(17)
'''
        env = rt._environment(str(self.root))
        here = Path(__file__).resolve().parent
        env.update(HIGHLIGHT_WIN_WARM='1', HIGHLIGHT_HOME=str(self.root),
                   PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='-1')
        marker = self.root / 'pid'
        for mode, status in ((b'.', 0), (b'!', 17)):
            cmd = [sys.executable, '-IB', '-X', 'utf8', '-c', code, str(here)]
            with subprocess.Popen(cmd, env=env, cwd=self.root, stdin=subprocess.PIPE,
                                  stderr=subprocess.PIPE, stdout=subprocess.DEVNULL) as owner:
                try:
                    deadline = time.monotonic() + 10
                    while not marker.is_file() and owner.poll() is None and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertTrue(marker.is_file())
                    pid, launcher = map(int, marker.read_text().split())
                    marker.unlink()
                    self.assertTrue(native_runtime.matches_worker(launcher, pid))
                    open_process = native_runtime._win_api('OpenProcess', wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
                    handles = [open_process(0x100000, False, p) for p in {pid, launcher}]
                    try:
                        self.assertTrue(all(handles))
                        _, err = owner.communicate(mode, timeout=10)
                        self.assertEqual(owner.returncode, status, err)
                        self.assertNotIn(b'Traceback', err)
                        wait = native_runtime._win_api('WaitForSingleObject', wt.DWORD, wt.HANDLE, wt.DWORD)
                        for handle in handles:
                            self.assertEqual(wait(handle, 4000), 0)
                    finally:
                        for handle in handles:
                            if handle:
                                native_runtime._win_api('CloseHandle', wt.BOOL, wt.HANDLE)(handle)
                finally:
                    if owner.poll() is None:
                        owner.stdin.close()
                        owner.wait(timeout=10)
            if not status:
                self.gone()

    def test_idle_releases_when_other_programs_need_vram(self):
        rt.prefetch_wemm()
        slot = self.idle()
        wait = self.process_wait(slot.pid)
        (self.root / 'low_vram').touch()
        self.assertEqual(wait(4000), 0)
        self.gone()
        self.assertFalse((self.root / 'requests').exists())

    def test_allocator_and_shutdown(self):
        rt.prefetch_wemm()
        slot = self.idle()
        self.assertGreater(slot.info['budget_mib'], 10 * 1024)
        busy = self.root / 'busy_gpu'
        busy.touch()
        with rt.warm_session(self.root) as client:
            self.assertEqual(client.pid, slot.pid)
            narrowed = client.info['budget_mib']
            self.assertLess(narrowed, slot.info['budget_mib'])
            self.assertEqual(client.info['reserved_before_mib'], 7 * 1024)
            self.assertEqual(client.ask('busy'), 'busy')
        busy.unlink()
        with self.assertRaisesRegex(RuntimeError, '关闭'):
            with rt.warm_session(self.root) as client:
                self.assertEqual(client.pid, slot.pid)
                self.assertEqual(client.info['budget_mib'], narrowed)
                self.pool.shutdown()
                self.gone()
                with self.assertRaisesRegex(RuntimeError, '关闭'):
                    client.ask('closed')


if __name__ == '__main__':
    unittest.main()
