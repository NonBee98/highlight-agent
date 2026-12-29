"""Offline user-provided models. Use the real directory guards and publishers."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from highlight_agent import mobile_restore, model_fetch as fetch, weight_manager as wm
from highlight_agent.preprocessing import shot_features


class LocalImport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root),
                                     HIGHLIGHT_RUNTIME_ROOT=str(self.root), HIGHLIGHT_PORTABLE='0',
                                     HIGHLIGHT_OFFLINE='1', HF_HUB_OFFLINE='1'))
        if os.name == 'posix':
            self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.assets = self.root / 'assets'
        self.assets.mkdir()
        self.raw = self.assets / 'mobilenet_v3_small-047dcff4.pth'
        self.model = self.assets / 'shot_features.onnx'
        self.transfer = self.enterContext(patch.object(wm, '_transfer', side_effect=AssertionError('download')))
        self.network = self.enterContext(patch('http.client.HTTPSConnection', side_effect=AssertionError('network')))
        self.convert = self.enterContext(patch.object(mobile_restore, 'restore', side_effect=AssertionError('convert')))
        self.runtime = self.enterContext(patch.object(fetch, '_wait_runtime', return_value=None))
        self.cancel, self.events = Event(), []

    def tearDown(self):
        self.network.assert_not_called()
        self.transfer.assert_not_called()
        self.assertFalse(fetch.active)
        self.assertFalse(wm._LOCAL_ONLY.get())

    def fixture(self):
        # Substitute only the two pinned byte sequences and the conversion itself.
        self.archive = b'local archive'
        self.ready = b'm' * 3_706_203
        self.raw.write_bytes(self.archive)
        f = wm._MOBILE._replace(size=len(self.archive), sha=hashlib.sha256(self.archive).hexdigest())
        self.enterContext(patch.object(wm, '_MOBILE', f))
        sha = hashlib.sha256(self.ready).hexdigest()
        self.enterContext(patch.object(mobile_restore, '_MODEL_SHA', sha))
        self.convert.side_effect = None
        self.convert.return_value = self.ready

    def report(self, fraction, text, milestone=False):
        self.events.append((fraction, text, milestone))

    def ensure(self, key='mobile'):
        return fetch.ensure(key, self.cancel, self.report, session='job')

    def manual(self, key='mobile'):
        return fetch.install(key, self.report, self.cancel)

    def import_archive(self):
        # The old archive importer is an explicit Windows-only low-level API.
        token = wm._LOCAL_ONLY.set(True)
        try:
            return wm.install('mobile', self.report, self.cancel)
        finally:
            wm._LOCAL_ONLY.reset(token)

    def test_mobile_uses_bundled_network_without_reading_local_archives(self):
        self.raw.write_bytes(b'unrelated archive')
        self.model.write_bytes(b'unrelated model')
        with patch.object(wm, '_mobile_input', side_effect=AssertionError('legacy path')):
            for flag in ('0', '1'):
                with patch.dict(os.environ, HF_HUB_OFFLINE=flag, HIGHLIGHT_OFFLINE=flag):
                    self.assertIn('CPUBone-Nano 已就位', fetch.status('mobile'))
                    self.assertIsNone(self.ensure())
                    self.assertIn('校验通过', self.manual())
        self.assertEqual(self.raw.read_bytes(), b'unrelated archive')
        self.assertEqual(self.model.read_bytes(), b'unrelated model')
        self.convert.assert_not_called()
        self.runtime.assert_not_called()

    def test_invalid_bundle_never_falls_back_to_an_archive(self):
        self.fixture()
        with patch.object(shot_features, '_SHA', '0' * 64):
            self.assertIn('校验失败', fetch.mobile_status())
            self.assertIn('校验失败', self.ensure())
            self.assertIn('校验失败', self.manual())
        self.convert.assert_not_called()
        self.assertEqual(list(self.assets.iterdir()), [self.raw])
        self.assertEqual(self.raw.read_bytes(), self.archive)
        self.assertFalse(any(n == 1. for n, _, _ in self.events))

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_read_only_status_then_explicit_conversion_and_reuse(self):
        self.fixture()
        self.assertIn('离线导入', wm.status('mobile'))
        self.assertNotIn('已就位', wm.status('mobile'))
        self.convert.assert_not_called()
        self.assertEqual(list(self.assets.iterdir()), [self.raw])
        self.assertIn('导入完成', self.import_archive())
        self.convert.assert_called_once_with(self.archive)
        self.assertEqual(self.raw.read_bytes(), self.archive)
        self.assertEqual(self.model.read_bytes(), self.ready)
        self.assertTrue(any('转换' in text and self.raw.name in text for _, text, _ in self.events))
        self.assertFalse(any('下载' in text for _, text, _ in self.events))
        self.assertEqual(self.events[-1][0], 1.)
        self.assertIn('已就位', wm.status('mobile'))
        self.assertIn('校验通过', self.import_archive())
        self.assertIsNone(self.ensure())
        self.convert.assert_called_once()
        self.runtime.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_offline_and_online_jobs_prefer_manual_archive(self):
        self.fixture()
        for flag in ('1', '0'):
            with patch.dict(os.environ, HIGHLIGHT_OFFLINE=flag, HF_HUB_OFFLINE=flag):
                self.events.clear()
                self.assertIsNone(self.ensure())
                self.assertFalse(self.events)
                self.assertFalse(self.model.exists())
                self.assertIn('导入完成', self.import_archive())
                self.assertEqual([self.events[0][0], self.events[-1][0]], [0., 1.])
                self.assertEqual(self.model.read_bytes(), self.ready)
                self.assertEqual(self.raw.read_bytes(), self.archive)
                self.model.unlink()
        self.runtime.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_original_size_and_hash_required_without_fallback(self):
        self.assertEqual(wm._MOBILE.name, self.raw.name)
        self.assertEqual(wm._MOBILE.size, 10_306_551)
        self.assertEqual(wm._MOBILE.sha, mobile_restore._SOURCE_SHA)
        with patch.dict(os.environ, HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0'):
            for size, cause in ((1, '大小'), (wm._MOBILE.size + 1, '大小'), (wm._MOBILE.size, '校验失败')):
                with self.raw.open('wb') as out:
                    out.truncate(size)
                self.assertIn(cause, wm.status('mobile'))
                self.assertIn(cause, self.import_archive())
                self.assertIsNone(self.ensure())  # unrelated legacy files cannot poison CPUBone
                self.assertEqual(self.raw.stat().st_size, size)
        self.convert.assert_not_called()
        self.assertEqual(list(self.assets.iterdir()), [self.raw])
        self.assertFalse(any(n == 1. for n, _, _ in self.events))

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_reject_hard_links_and_reparse_or_symbolic_inputs(self):
        self.fixture()
        other = self.root / 'other'
        os.link(self.raw, other)
        self.assertIn('不安全', self.import_archive())
        self.raw.unlink()
        if os.name == 'nt':
            import _winapi
            folder = self.root / 'other-folder'
            folder.mkdir()
            _winapi.CreateJunction(str(folder), str(self.raw))
            self.addCleanup(self.raw.rmdir)
        else:
            self.raw.symlink_to(other)
        self.assertNotIn('已就位', wm.status('mobile'))
        self.assertIsNone(self.ensure())
        self.assertIn('CPUBone-Nano 已就位', fetch.status('mobile'))
        self.assertNotIn('完成', self.import_archive())
        self.convert.assert_not_called()
        self.assertFalse(self.model.exists())
        self.assertEqual(other.read_bytes(), self.archive)

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_cancel_or_late_collision_keeps_the_input_and_other_writer(self):
        self.fixture()
        def cancel(f, text):
            if '转换' in text:
                self.cancel.set()
        self.assertIn('取消', wm.install('mobile', cancel, self.cancel))
        self.convert.assert_not_called()
        self.assertEqual(list(self.assets.iterdir()), [self.raw])
        self.cancel.clear()
        def compete(data):
            self.model.write_bytes(b'other')
            return self.ready
        self.convert.side_effect = compete
        self.assertIn('未覆盖', self.import_archive())
        self.assertEqual(self.model.read_bytes(), b'other')
        self.assertEqual(self.raw.read_bytes(), self.archive)
        self.assertEqual(set(self.assets.iterdir()), {self.raw, self.model})
        self.assertFalse(any(n == 1. for n, _, _ in self.events))

    @unittest.skipUnless(os.name == 'nt', 'legacy archive writer is Windows-only')
    def test_disappearing_local_source_never_switches_to_network(self):
        self.fixture()
        self.assertIn('离线导入', wm.status('mobile'))
        self.raw.rename(self.root / 'moved')
        self.assertIn('变化', self.import_archive())
        self.assertFalse(list(self.assets.iterdir()))
        self.convert.assert_not_called()
        self.assertIsNone(self.ensure())

    def snapshot(self, key):
        folder = wm._path(key)
        folder.mkdir(parents=True)
        files = []
        for f in wm._files(key):
            if f != wm._MANIFEST:
                data = f.name.encode()
                (folder / f.name).write_bytes(data)
                f = f._replace(size=len(data), sha=hashlib.sha256(data).hexdigest())
            files.append(f)
        self.enterContext(patch.dict(wm._FILES, {key: tuple(files)}))
        return folder

    def test_viclip_uses_exact_local_name(self):
        folder = self.snapshot('viclip')
        local = folder / 'viclip.safetensors'
        original = local.rename(folder / 'model.safetensors')
        self.assertIn('缺少', fetch.status('viclip'))
        self.assertIn('离线', self.ensure('viclip'))
        original.rename(local)
        self.assertIn('无需下载', self.manual('viclip'))
        self.assertIsNone(self.ensure('viclip'))

    def test_wemm_offline_reconstructs_only_manifest_after_verification(self):
        folder = self.snapshot('wemm')
        manifest = folder / 'SHA256SUMS'
        self.assertIn('缺少清单', fetch.status('wemm'))
        self.assertFalse(manifest.exists())
        self.assertIsNone(self.ensure('wemm'))
        self.assertEqual(manifest.read_bytes(), wm._SUMS)
        manifest.unlink()
        self.assertIn('离线补齐', self.manual('wemm'))
        manifest.unlink()
        (folder / 'config.json').write_bytes(b'!' * len('config.json'))
        self.assertIn('未覆盖', self.ensure('wemm'))
        self.assertFalse(manifest.exists())


if __name__ == '__main__':
    unittest.main()