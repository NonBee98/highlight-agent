"""Offline integration of the job and settings contracts with the real writers."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import mobile_restore, model_fetch as fetch, runtime_setup, weight_manager as wm
from highlight_agent.preprocessing import shot_features
from highlight_agent.agent import viclip_runtime, wemm_runtime


class Response(io.BytesIO):
    def getheader(self, key):
        return str(len(self.getvalue())) if key == 'Content-Length' else None


class ModelFetch(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / '模型 快照'
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home),
                                     HIGHLIGHT_RUNTIME_ROOT=str(self.root), HIGHLIGHT_PORTABLE='0',
                                     HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0'))
        if os.name == 'posix':
            self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.connect = self.enterContext(patch('http.client.HTTPSConnection', side_effect=AssertionError('network')))
        self.wait = self.enterContext(patch.object(runtime_setup, 'wait', wraps=runtime_setup.wait))
        self.start = self.enterContext(patch.object(runtime_setup, 'start', side_effect=AssertionError('install')))
        env = self.home / '.venv-wemm'
        self.python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        self.site = env / ('Lib/site-packages' if os.name == 'nt' else 'lib/python3.12/site-packages')
        for runtime in (viclip_runtime, wemm_runtime):
            self.enterContext(patch.object(runtime, '_PYTHON', self.python))
        self.target = self.home / 'assets/shot_features.onnx'
        self.target.parent.mkdir()
        self.cancel = Event()
        self.events = []
        self.urls = []
        self.bodies = {}

        @contextmanager
        def response(url, cancel):
            self.urls.append(url)
            with Response(self.bodies[url]) as r:
                yield r
        self.enterContext(patch.object(wm, '_response', response))

    def tearDown(self):
        self.connect.assert_not_called()
        self.start.assert_not_called()
        self.assertEqual(fetch.active, {})

    def runtime(self, *packages):
        self.python.parent.mkdir(parents=True, exist_ok=True)
        self.python.write_bytes(b'fixture')
        self.python.chmod(0o700)
        for name in packages or ('torch', 'safetensors', 'transformers'):
            package = self.site / name
            package.mkdir(parents=True, exist_ok=True)
            (package / '__init__.py').write_bytes(b'# fixture')

    def snapshot(self, key):
        files = []
        for f in wm._files(key):
            if f != wm._MANIFEST:
                data = f.name.encode() * 16
                self.bodies[f.url] = data
                f = f._replace(size=len(data), sha=hashlib.sha256(data).hexdigest())
            files.append(f)
        self.enterContext(patch.dict(wm._FILES, {key: tuple(files)}))
        return files

    def mobile(self):
        # Replace only the archive and converter. The control path, graph check,
        # streamed hash, on-disk readback, locking and publication are real.
        raw = b'fixture archive'
        data = b'x' * 3_706_203
        spec = wm._MOBILE._replace(size=len(raw), sha=hashlib.sha256(raw).hexdigest())
        self.enterContext(patch.object(wm, '_MOBILE', spec))
        self.bodies[spec.url] = raw
        sha = hashlib.sha256(data).hexdigest()
        self.enterContext(patch.object(mobile_restore, '_MODEL_SHA', sha))
        self.convert = self.enterContext(patch.object(mobile_restore, 'restore', return_value=data))
        return data

    def manual(self, fraction, text):
        self.events.append((fraction, text, False))

    def report(self, fraction, text, milestone):
        self.events.append((fraction, text, milestone))

    def ensure(self, key, session='job'):
        return fetch.ensure(key, self.cancel, self.report, session=session)

    def assert_progress(self, name, automatic):
        fractions = [n for n, _, _ in self.events]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual((fractions[0], fractions[-1], fractions.count(1.)), (0., 1., 1))
        self.assertTrue(any(0. < n < 1. for n in fractions))
        for n, text, milestone in self.events:
            self.assertIn(name, text)
            self.assertRegex(text, r'(?:\.[a-z0-9]+|SHA256SUMS) · [\d.]+/[\d.]+ (?:字节|MB) · \d+%$')
            self.assertEqual('100%' in text, n == 1.)
            self.assertIs(type(milestone), bool)
        if automatic:
            self.assertIn('自动下载', self.events[0][1])
            self.assertEqual([n for n, _, keep in self.events if keep], [0., 1.])

    def assert_incomplete(self):
        self.assertFalse(any(f == 1. or '100%' in text for f, text, _ in self.events))

    def test_inventory_bad_keys_and_unauthorized_jobs_do_nothing(self):
        self.assertIn('CPUBone-Nano 已就位', fetch.status('mobile'))
        self.assertEqual(fetch.status('mobile'), fetch.mobile_status())
        for key in ('viclip', 'wemm'):
            self.assertIn('缺少', fetch.status(key))
        for key in ([], None, '../x', 'https://invalid'):
            self.assertIn('不支持', fetch.status(key))
            self.assertIn('不支持', fetch.install(key, self.manual, self.cancel))
            self.assertIn('不支持', self.ensure(key))
        for session in ('', None, '   ', []):
            self.assertIn('未自动下载', self.ensure('viclip', session))
        for flag in ('HIGHLIGHT_PORTABLE', 'HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE'):
            with patch.dict(os.environ, {flag: '1'}):
                self.assertIsNone(self.ensure('mobile'))
                self.assertIn('已就位', fetch.status('mobile'))
        self.assertFalse(self.root.exists())
        self.assertFalse(list(self.target.parent.iterdir()))
        self.wait.assert_not_called()
        self.assertFalse(self.urls)
        self.assert_incomplete()

    def test_wait_then_independent_runtime_file_probe(self):
        self.wait.return_value = '运行库安装失败，请重试。'
        self.assertIn('运行库安装失败', self.ensure('wemm'))
        self.wait.return_value = None
        self.runtime('safetensors', 'transformers')  # interpreter alone isn't sufficient
        for key in ('viclip', 'wemm'):
            result = self.ensure(key)
            self.assertIn('PyTorch', result)
            self.assertNotIn('缺少权重', result)
        self.runtime('torch')
        with patch.object(viclip_runtime, '_WORKER', self.home / 'absent'):
            self.assertIn('运行库', self.ensure('viclip'))
        (self.home / '.wemm-installing').touch()
        self.assertIn('运行库', self.ensure('wemm'))
        self.assertFalse(self.root.exists())
        self.assertFalse(self.urls)
        self.assert_incomplete()

    def test_viclip_auto_waits_downloads_once_then_works_offline(self):
        f, = self.snapshot('viclip')
        def wait(cancel, report):
            self.assertIs(cancel, self.cancel)
            self.assertFalse(self.urls)
            report(None, '正在准备 PyTorch')
            self.runtime()
        self.wait.side_effect = wait
        self.assertIsNone(self.ensure('viclip'))
        self.assertEqual(self.events.pop(0), (None, 'ViCLIP · 正在准备 PyTorch', False))
        self.assert_progress('ViCLIP', True)
        self.assertTrue(any('校验写入' in t and f.name in t for _, t, _ in self.events))
        self.assertEqual((wm._path('viclip') / f.name).read_bytes(), self.bodies[f.url])
        self.events.clear()
        self.wait.side_effect = None
        with patch.dict(os.environ, HF_HUB_OFFLINE='1'):
            self.assertIsNone(self.ensure('viclip'))
        self.assertEqual(self.wait.call_count, 2)
        self.assertFalse(self.events)
        self.assertEqual(self.urls, [f.url])

    def test_wemm_manual_without_runtime_and_manifest_only_repair(self):
        files = self.snapshot('wemm')
        clock = SimpleNamespace(monotonic=lambda: 0.)
        with patch.object(fetch, 'time', clock):
            self.assertIn('下载并校验完成', fetch.install('wemm', self.manual, self.cancel))
        self.assertLess(len(self.events), len(files))  # no burst of tiny-file events
        self.wait.assert_not_called()
        self.assert_progress('WeMM', False)
        self.assertEqual(self.urls, [f.url for f in files[:-1]])
        self.assertIn('无需下载', fetch.install('wemm', self.manual, self.cancel))
        self.runtime()
        manifest = wm._path('wemm') / wm._MANIFEST.name
        manifest.unlink()
        self.events.clear()
        self.assertIsNone(self.ensure('wemm'))
        self.assertIn('补齐本地清单', self.events[0][1])
        self.assertEqual(manifest.read_bytes(), wm._SUMS)
        self.assertEqual(self.urls, [f.url for f in files[:-1]])

    def test_live_progress_has_partial_file_bytes_in_both_passes(self):
        self.runtime()
        f, = self.snapshot('viclip')
        ticks = iter(range(1_000))
        clock = SimpleNamespace(monotonic=lambda: next(ticks) * .04)
        with patch.object(wm, '_BLOCK', 8), patch.object(wm, 'time', clock), patch.object(fetch, 'time', clock):
            self.assertIsNone(self.ensure('viclip'))
        self.assert_progress('ViCLIP', True)
        for stage in ('下载', '校验写入'):
            values = [int(text.split(' · ')[2].split('/')[0]) for _, text, keep in self.events
                      if not keep and f' · {stage} {f.name} · ' in text]
            self.assertEqual(values, sorted(values))
            self.assertTrue(any(0 < n < f.size for n in values))
            self.assertLess(len(values), f.size // 8)

    def test_broken_existing_file_blocks_even_partial_snapshot(self):
        self.runtime()
        f = self.snapshot('wemm')[0]
        folder = wm._path('wemm')
        folder.mkdir(parents=True)
        target = folder / f.name
        bad = b'?' * f.size
        target.write_bytes(bad)
        self.assertIn('未覆盖', self.ensure('wemm'))
        # Even a same-sized file beyond the quick-check threshold is verified
        # before the first request for a different, missing file.
        with patch.object(wm, '_BLOCK', 8):
            self.assertIn('未覆盖', self.ensure('wemm'))
        self.assertEqual(target.read_bytes(), bad)
        self.assertEqual(list(folder.iterdir()), [target])
        self.assertFalse(self.urls)
        self.assert_incomplete()

    def test_bundled_encoder_skips_download_and_conversion(self):
        with patch.object(wm, 'install', side_effect=AssertionError('legacy writer')), \
                patch.object(mobile_restore, 'restore', side_effect=AssertionError('legacy graph')):
            self.target.write_bytes(b'stale legacy cache')
            self.assertIsNone(self.ensure('mobile'))
            self.assertIn('CPUBone-Nano 已就位', fetch.install('mobile', self.manual, self.cancel))
            self.assertEqual([f for f, _, _ in self.events], [1.])
            self.assertFalse(self.urls)
            self.wait.assert_not_called()
            self.assertEqual(self.target.read_bytes(), b'stale legacy cache')

    def test_bundled_encoder_rejects_moved_corrupt_and_oversized_model(self):
        for attr, invalid, cause in [('_MODEL', self.target, '缺失'), ('_SHA', '0' * 64, '校验失败'),
                                     ('_MAX_MODEL_BYTES', 32, '校验失败')]:
            with self.subTest(field=attr), patch.object(shot_features, attr, invalid):
                self.assertIn(cause, self.ensure('mobile'))
                self.assertIn(cause, fetch.status('mobile'))
                self.assertIn(cause, fetch.install('mobile', self.manual, self.cancel))
                self.assert_incomplete()
        self.assertFalse(self.urls)
        self.assertFalse(self.target.exists())

    def legacy_install(self):
        # Only the old native Windows writer still converts MobileNet archives.
        return wm.install('mobile', self.manual, self.cancel)

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_mobile_conversion_readback_and_reuse_no_torch(self):
        data = self.mobile()
        self.assertIn('校验通过', self.legacy_install())
        self.assertTrue(any('转换' in t and wm._MOBILE.name in t for _, t, _ in self.events))
        self.assertEqual(self.target.read_bytes(), data)
        self.assertIn('已就位', wm.status('mobile'))
        self.events.clear()
        self.assertIn('校验通过', self.legacy_install())
        self.assertEqual(self.events[-1][0], 1.)
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1', HIGHLIGHT_OFFLINE='1'):
            self.assertIsNone(self.ensure('mobile'))
        self.assertEqual(self.urls, [wm._MOBILE.url])
        self.convert.assert_called_once_with(self.bodies[wm._MOBILE.url])
        self.wait.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'requires native Windows media pins')
    def test_mobile_under_live_media_pins_still_excludes_a_second_writer(self):
        from highlight_agent import media_tools
        data = self.mobile()
        entered, release = Event(), Event()
        results = []
        def hold(raw):
            entered.set()
            release.wait(5)
            return data
        self.convert.side_effect = hold
        # Bypass fetch.active for the competitor: exercise the OS-level lock,
        # while the real launcher pins assets and the installed media binaries.
        with media_tools.media_path(self.home):
            self.assertIn('缺少权重', wm.status('mobile'))
            worker = Thread(target=lambda: results.append(self.legacy_install()))
            worker.start()
            try:
                self.assertTrue(entered.wait(2), results)
                self.assertIn('正在', wm.install('mobile', self.manual, Event()))
                with self.assertRaises(OSError):
                    self.target.parent.rename(self.home / 'moved')
            finally:
                release.set()
                worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertIn('校验通过', results[0])
            self.assertIn('已就位', wm.status('mobile'))
            self.assertEqual(self.urls, [wm._MOBILE.url])
            self.assertEqual(list(self.target.parent.iterdir()), [self.target])
            self.assertEqual(self.target.read_bytes(), data)

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_mobile_rejects_bad_graph_bytes_conversion_and_links(self):
        data = self.mobile()
        with patch.object(mobile_restore, '_GRAPH_SHA', '0' * 64):
            self.assertIn('校验失败', self.legacy_install())
        self.assertFalse(self.urls)
        raw = self.bodies[wm._MOBILE.url]
        self.bodies[wm._MOBILE.url] = b'x' * len(raw)
        self.assertIn('校验失败', self.legacy_install())
        self.convert.assert_not_called()
        self.bodies[wm._MOBILE.url] = raw
        self.convert.return_value = b'!' * len(data)
        self.assertIn('校验失败', self.legacy_install())
        self.assertFalse(list(self.target.parent.iterdir()))
        external = self.home / 'external'
        external.write_bytes(data)
        os.link(external, self.target)
        self.assertIn('不安全', self.legacy_install())
        self.assertEqual(self.target.read_bytes(), data)
        self.assertEqual(len(self.urls), 2)
        self.assert_incomplete()

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_late_mobile_collision_never_clobbers(self):
        data = self.mobile()
        def compete(raw):
            self.target.write_bytes(b'other writer')
            return data
        self.convert.side_effect = compete
        self.assertIn('未覆盖', self.legacy_install())
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), b'other writer')
        self.assert_incomplete()

    def test_mobile_busy_directory_and_redirected_parent(self):
        folder = self.target.parent
        if os.name == 'nt':
            import _winapi
            from highlight_agent import weight_win
            exclusive = weight_win.directory(folder, True)
        else:
            import errno
            import stat
            lock = wm._lock
            def regular_lock(fd, write):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.ENOTSUP, 'directory flock unsupported')
                return lock(fd, write)
            self.enterContext(patch.object(wm, '_lock', regular_lock))
            exclusive = wm._locked_directory(folder, write=True)
        if os.name == 'nt':
            self.assertIn('缺少权重', wm.status('mobile'))
        self.assertFalse(list(folder.iterdir()))
        with exclusive:
            if os.name == 'nt':
                self.assertIn('正在', self.legacy_install())
                with self.assertRaises(OSError):
                    folder.rename(self.home / 'moved')
            else:
                with self.assertRaisesRegex(wm.WeightError, '正在'), wm._locked_directory(folder):
                    self.fail('second reader while exclusive')
        self.assertFalse(list(folder.iterdir()))
        if os.name == 'nt':
            foreign = folder / '.mobile-install.lock'
            foreign.write_bytes(b'not ours')
            self.assertIn('占用', wm.install('mobile', self.manual, self.cancel))
            self.assertEqual(foreign.read_bytes(), b'not ours')
            foreign.unlink()
        other = folder.rename(self.home / 'other')
        if os.name == 'nt':
            _winapi.CreateJunction(str(other), str(folder))
            self.addCleanup(folder.rmdir)
        else:
            folder.symlink_to(other, target_is_directory=True)
        if os.name == 'nt':
            self.assertIn('不安全', self.legacy_install())
        else:
            with self.assertRaisesRegex(wm.WeightError, '不安全'), wm._locked_directory(folder):
                self.fail('redirected model root')
        self.assertFalse(list(other.iterdir()))
        self.assertFalse(self.urls)
        self.assert_incomplete()

    def test_already_cancelled_never_starts_and_error_releases_slot(self):
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            self.ensure('wemm')
        self.assertIn('取消', fetch.install('mobile', self.manual, self.cancel))
        self.assertIn('取消', self.events[-1][1])
        self.wait.assert_not_called()
        self.assertFalse(fetch.active)
        self.cancel = Event()
        self.wait.side_effect = OSError('private path')
        message = self.ensure('wemm')
        self.assertIn('运行库', message)
        self.assertNotIn('private', repr(self.events))
        self.assertFalse(self.urls)
        self.assert_incomplete()

    def test_string_is_not_a_success_signal_and_exceptions_are_private(self):
        self.runtime()
        def bogus(key, progress, cancel):
            progress(1., '完成')
            return '下载完成'
        with patch.object(wm, 'install', return_value='未完成'):
            self.assertIn('安装失败', self.ensure('viclip'))
        with patch.object(wm, 'install', bogus):
            self.assertIn('安装失败', self.ensure('viclip'))
        with patch.object(wm, 'install', side_effect=RuntimeError('private/credential')):
            self.assertNotIn('private', self.ensure('viclip'))
        self.assertNotIn('private', repr(self.events))
        self.assertTrue(self.events[-1][-1])
        self.assert_incomplete()

    def test_cancel_runtime_wait_or_readback_releases_ownership(self):
        self.wait.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.ensure('viclip')
        self.assertFalse(fetch.active)
        self.assertFalse(self.urls)
        self.wait.side_effect = None
        self.runtime()
        self.snapshot('viclip')
        def stop(fraction, text, milestone):
            self.report(fraction, text, milestone)
            if '校验写入' in text:
                self.cancel.set()
        with self.assertRaises(InterruptedError):
            fetch.ensure('viclip', self.cancel, stop, session='job')
        self.assertFalse(list(wm._path('viclip').iterdir()))
        self.assertIn('取消', self.events[-1][1])
        self.assertTrue(self.events[-1][-1])
        self.assert_incomplete()
        self.cancel = Event()
        self.assertIsNone(self.ensure('viclip'))

    def test_settings_owner_dependency_lock_and_cancel_during_conversion(self):
        self.mobile()
        with patch.dict(fetch.active, settings=None):
            self.assertIn('已有', self.ensure('mobile'))
            self.assertIn('已有', fetch.install('mobile', self.manual, self.cancel))
        with patch.dict(fetch.active, settings=self.cancel):
            self.assertIn('已有', fetch.install('mobile', self.manual, Event()))
            self.assertIn('已有', fetch.ensure('mobile', Event(), self.report, session='other'))
            self.assertFalse(self.urls)
            verify = fetch._check_bundled
            def cancel_check(cancel=None):
                with fetch.guard:
                    fetch.active['settings'].set()
                return verify(cancel)
            with patch.object(fetch, '_check_bundled', cancel_check):
                self.assertIn('取消', fetch.install('mobile', self.manual, self.cancel))
            self.assertIs(fetch.active['settings'], self.cancel)
        if os.name == 'nt':
            self.cancel.clear()
            def cancel(fraction, text):
                self.manual(fraction, text)
                if '转换' in text:
                    self.cancel.set()
            self.assertIn('取消', wm.install('mobile', cancel, self.cancel))
        self.convert.assert_not_called()
        self.assertFalse(list(self.target.parent.iterdir()))
        self.assert_incomplete()

    def test_concurrent_sessions_do_not_cancel_or_repeat_transfer(self):
        self.runtime()
        spec, = self.snapshot('viclip')
        started, release = Event(), Event()
        results = []
        def pause(fraction, text, milestone):
            if '校验写入' in text:
                started.set()
                release.wait(5)
        worker = Thread(target=lambda: results.append(fetch.ensure('viclip', self.cancel, pause, session='one')))
        worker.start()
        try:
            self.assertTrue(started.wait(5))
            other = Event()
            self.assertIn('已有', fetch.ensure('mobile', other, self.report, session='two'))
            other.set()
            with fetch.guard:
                self.assertEqual(fetch.active, {'one': self.cancel})
                self.assertFalse(self.cancel.is_set())
        finally:
            release.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [None])
        self.assertIsNone(self.ensure('viclip', 'two'))
        self.assertEqual(self.urls, [spec.url])


if __name__ == '__main__':
    unittest.main()