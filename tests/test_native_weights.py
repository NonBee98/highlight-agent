"""Offline tiny fixtures. Exercise NT handles on Windows and the Darwin branch on POSIX."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import weight_manager as wm


class Response(io.BytesIO):
    def __init__(self, data, location=None):
        super().__init__(data)
        self.location = location
        self.status = 302 if location else 200

    def getheader(self, key):
        return self.location if key == 'Location' else None


class NativeWeights(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / '本地 模型'
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home),
                                     HIGHLIGHT_RUNTIME_ROOT=str(self.root)))
        if os.name == 'posix':
            self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.enterContext(patch.object(wm, '_vendor', side_effect=AssertionError('Linux vendor')))
        self.enterContext(patch('http.client.HTTPSConnection', side_effect=AssertionError('network')))
        self.cancel = Event()
        self.events = []
        self.urls = []
        self.payloads = {}

    def report(self, fraction, desc):
        self.events.append((fraction, desc))

    def tiny(self, key):
        # Keep every production name, URL and the real embedded manifest; substitute
        # only tiny payloads and their expected digests, not the transfer or writer.
        files = []
        for f in wm._files(key):
            if f == wm._MANIFEST:
                files.append(f)
                continue
            data = f.name.encode() + b'\x00'
            self.payloads[f.url] = data
            files.append(f._replace(sha=hashlib.sha256(data).hexdigest(), size=len(data)))
        self.enterContext(patch.dict(wm._FILES, {key: tuple(files)}))

        @contextmanager
        def response(url, cancel):
            self.urls.append(url)
            with Response(self.payloads[url]) as r:
                yield r

        self.enterContext(patch.object(wm, '_response', response))
        return files

    def test_fixed_snapshots_no_side_effect(self):
        self.assertEqual(wm._files('wemm'), wm._FILES['wemm'])
        self.assertEqual(len(wm._files('wemm')), 21)
        self.assertEqual(wm._files('wemm')[-1], wm._MANIFEST)
        self.assertEqual(wm._path('wemm'), self.root / 'models/WeMM-Video-2B')
        self.assertEqual(wm._path('viclip'), self.root / 'viclip')
        f, = wm._files('viclip')
        self.assertEqual(f, ('viclip.safetensors', wm._VICLIP + 'model.safetensors',
                             'af9cfba8b30a4d62fec6bf7a033f748514ae86d04bd53b3a47f17dd4c7af2741',
                             598_452_684))
        self.assertIn('缺少 1 个文件，需下载约 598.5 MB', wm.status('viclip'))
        self.assertIn('缺少 21 个文件，需下载约 6587.8 MB', wm.status('wemm'))
        self.assertIn('不支持', wm.status(['wemm']))
        self.assertIn('不支持', wm.install('../wemm', self.report, self.cancel))
        self.cancel.set()
        self.assertIn('取消', wm.install('wemm', self.report, self.cancel))
        self.assertFalse(self.root.exists())
        os.environ.pop('HIGHLIGHT_RUNTIME_ROOT')
        self.assertEqual(wm._path('viclip'), self.home / 'viclip')
        os.environ['HIGHLIGHT_RUNTIME_ROOT'] = 'relative'
        self.assertIn('绝对路径', wm.status('wemm'))
        self.assertIn('绝对路径', wm.install('viclip', self.report, Event()))

    def test_complete_wemm_and_manifest_only_repair(self):
        files = self.tiny('wemm')
        folder = wm._path('wemm')
        self.assertIn('下载并校验完成', wm.install('wemm', self.report, self.cancel))
        self.assertEqual(self.urls, [f.url for f in files[:-1]])
        self.assertEqual(set(folder.iterdir()), {folder / f.name for f in files})
        for f in files[:-1]:
            self.assertEqual((folder / f.name).read_bytes(), self.payloads[f.url])
        manifest = folder / wm._MANIFEST.name
        self.assertEqual(manifest.read_bytes(), wm._SUMS)
        fractions = [n for n, _ in self.events]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual((fractions[0], fractions[-1]), (0., 1.))
        self.urls.clear()
        manifest.unlink()
        self.assertIn('离线', wm.status('wemm'))
        self.assertIn('离线补齐', wm.install('wemm', self.report, self.cancel))
        self.assertEqual(manifest.read_bytes(), wm._SUMS)
        self.assertIn('无需下载', wm.install('wemm', self.report, self.cancel))
        self.assertFalse(self.urls)

    def test_viclip_only_no_code_and_no_overwrite(self):
        f, = self.tiny('viclip')
        folder = wm._path('viclip')
        dest = folder / f.name
        self.assertIn('下载并校验完成', wm.install('viclip', self.report, self.cancel))
        self.assertEqual(self.urls, [f.url])
        self.assertEqual(list(folder.iterdir()), [dest])
        self.assertIn('已就位', wm.status('viclip'))
        dest.write_bytes(b'x' * f.size)
        self.assertIn('未覆盖', wm.status('viclip'))
        with patch.object(wm, '_BLOCK', 4):
            self.assertIn('加载时完整校验', wm.status('viclip'))
            self.assertIn('未覆盖', wm.install('viclip', self.report, self.cancel))
        self.assertEqual(dest.read_bytes(), b'x' * f.size)
        self.assertEqual(self.urls, [f.url])

    def test_low_level_download_pins_source_and_destination(self):
        f, = self.tiny('viclip')
        dest = wm._path('viclip') / f.name
        for spec, path in [(wm._VISION, dest), (f, self.home / f.name),
                           (f._replace(size=1), dest), (f._replace(sha='0' * 64), dest)]:
            with self.assertRaises(wm.WeightError):
                wm.download(spec.url, path, spec.sha, spec.size, self.report, self.cancel)
        self.assertFalse(self.urls)
        wm.download(f.url, dest, f.sha, f.size, self.report, self.cancel)
        self.assertEqual(dest.read_bytes(), self.payloads[f.url])

    def test_bad_payload_length_hash_and_disk(self):
        f, = self.tiny('viclip')
        folder = wm._path('viclip')
        with patch.object(wm.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            self.assertIn('磁盘空间不足', wm.install('viclip', self.report, self.cancel))
        self.assertFalse(self.urls)
        for n in (f.size - 1, f.size, f.size + 1):
            self.payloads[f.url] = b'!' * n
            self.assertNotIn('完成', wm.install('viclip', self.report, self.cancel))
            self.assertFalse(list(folder.iterdir()))
        with patch.object(wm, '_transfer', side_effect=lambda f, dst, *_: dst.write(b'!' * f.size)):
            self.assertIn('写入校验失败', wm.install('viclip', self.report, self.cancel))
        self.assertFalse(list(folder.iterdir()))

    def test_cancel_during_staging_releases_lock_and_preserves_existing(self):
        files = self.tiny('wemm')
        folder = wm._path('wemm')
        folder.mkdir(parents=True)
        existing = folder / files[0].name
        existing.write_bytes(self.payloads[files[0].url])

        def stop(_, desc):
            if desc.startswith('下载 ' + files[2].name):
                self.assertIn('正在', wm.status('wemm'))
                self.cancel.set()

        self.assertIn('取消', wm.install('wemm', stop, self.cancel))
        self.assertEqual(self.urls, [files[1].url])
        self.assertEqual(list(folder.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), self.payloads[files[0].url])
        self.assertIn('缺少', wm.status('wemm'))
        self.assertIn('下载并校验完成', wm.install('wemm', self.report, Event()))

    def test_late_collision_rolls_back_only_our_files(self):
        files = self.tiny('wemm')
        folder = wm._path('wemm')
        conflict = folder / files[2].name

        def compete(_, desc):
            if '准备安装' in desc:
                conflict.write_bytes(b'not ours')

        self.assertIn('未覆盖', wm.install('wemm', compete, self.cancel))
        self.assertEqual(list(folder.iterdir()), [conflict])
        self.assertEqual(conflict.read_bytes(), b'not ours')

    def test_untrusted_directory_and_link_alias(self):
        f, = self.tiny('viclip')
        self.root.mkdir()
        external = self.home / 'other'
        external.mkdir()
        folder = wm._path('viclip')
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(external), str(folder))
        else:
            folder.symlink_to(external, target_is_directory=True)
        self.assertIn('不安全', wm.status('viclip'))
        self.assertIn('不安全', wm.install('viclip', self.report, self.cancel))
        self.assertFalse(list(external.iterdir()))
        if os.name == 'nt':
            folder.rmdir()
        else:
            folder.unlink()
        folder.mkdir()
        source = external / 'data'
        source.write_bytes(self.payloads[f.url])
        os.link(source, folder / f.name)
        self.assertIn('不安全', wm.status('viclip'))
        self.assertIn('不安全', wm.install('viclip', self.report, self.cancel))
        self.assertFalse(self.urls)

    def test_replacing_staged_data_is_blocked_or_rejected(self):
        self.tiny('viclip')
        folder = wm._path('viclip')
        # A Windows install also denies directory enumeration. Give the
        # competing writer the exact name so the test reaches the file itself.
        self.enterContext(patch.object(wm.secrets, 'token_hex', return_value='probe'))
        replacement = self.home / 'other'
        replacement.write_bytes(b'not ours')

        def swap(_, desc):
            if '准备安装' in desc:
                tmp = folder / '.weights-probe.part'
                if os.name == 'nt':
                    with self.assertRaises(OSError):
                        replacement.replace(tmp)
                    self.cancel.set()
                else:
                    replacement.replace(tmp)

        result = wm.install('viclip', swap, self.cancel)
        if os.name == 'nt':
            self.assertIn('取消', result)
            self.assertFalse(list(folder.iterdir()))
            self.assertEqual(replacement.read_bytes(), b'not ours')
        else:
            self.assertIn('变更', result)
            other, = folder.iterdir()
            self.assertEqual(other.suffix, '.part')
            self.assertEqual(other.read_bytes(), b'not ours')

    def test_replacing_existing_data_during_install(self):
        files = self.tiny('wemm')
        folder = wm._path('wemm')
        folder.mkdir(parents=True)
        source = folder / files[0].name
        source.write_bytes(self.payloads[files[0].url])
        replacement = self.home / 'changed'
        replacement.write_bytes(b'!' * files[0].size)

        def swap(_, desc):
            if '准备安装' in desc:
                if os.name == 'nt':
                    with self.assertRaises(OSError):
                        replacement.replace(source)
                    self.cancel.set()
                else:
                    replacement.replace(source)

        result = wm.install('wemm', swap, self.cancel)
        self.assertEqual(list(folder.iterdir()), [source])
        if os.name == 'nt':
            self.assertIn('取消', result)
            self.assertEqual(source.read_bytes(), self.payloads[files[0].url])
        else:
            self.assertIn('变更', result)
            self.assertEqual(source.read_bytes(), b'!' * files[0].size)

    def test_native_redirect_whitelist(self):
        f, = wm._files('viclip')
        with patch.dict(sys.modules, certifi=SimpleNamespace(where=lambda: 'test CA')), \
                patch('ssl.SSLContext'), patch('http.client.HTTPSConnection') as conn:
            with self.assertRaises(wm.WeightError), wm._response(wm._VISION.url, self.cancel):
                self.fail('downloaded vendor code')
            conn.assert_not_called()
            conn.return_value.getresponse.side_effect = [
                Response(b'', 'https://cas-bridge.xethub.hf.co/path?token=redirect'),
                Response(b'test'), Response(b'', 'https://not-huggingface.co/path')]
            with wm._response(f.url, self.cancel) as response:
                self.assertEqual(response.read(), b'test')
            with self.assertRaises(wm.WeightError), wm._response(f.url, self.cancel):
                self.fail('followed external redirect')
            self.assertEqual([c.args[0] for c in conn.call_args_list],
                             ['huggingface.co', 'cas-bridge.xethub.hf.co', 'huggingface.co'])


@unittest.skipUnless(sys.platform == 'linux', 'Linux snapshot compatibility')
class LinuxWeights(unittest.TestCase):
    def test_linux_offline_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(wm._ROOTS, wemm=Path(tmp)), \
                patch.dict(wm._FILES, wemm=(wm._MANIFEST,)), \
                patch('http.client.HTTPSConnection', side_effect=AssertionError('network')):
            self.assertIn('离线补齐', wm.install('wemm', lambda *_: None, Event()))
            self.assertEqual((Path(tmp) / 'SHA256SUMS').read_bytes(), wm._SUMS)
            self.assertIn('无需下载', wm.install('wemm', lambda *_: None, Event()))

    def test_linux_still_requires_vendor(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(wm._ROOTS, viclip=Path(tmp)), \
                patch('http.client.HTTPSConnection', side_effect=AssertionError('network')):
            self.assertIn(wm._VISION, wm._files('viclip'))
            self.assertIn('vendor', wm.status('viclip'))
            self.assertIn('vendor', wm.install('viclip', lambda *_: None, Event()))
            self.assertFalse(list(Path(tmp).iterdir()))


if __name__ == '__main__':
    unittest.main()
