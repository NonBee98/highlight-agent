"""Offline storage checks. Run the handle and junction cases on native Windows."""
import base64
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from highlight_agent import project_folder as picker, weight_manager as weights
from highlight_agent.agent import project_store as store


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp).resolve()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.home)))
        self.enterContext(patch('http.client.HTTPSConnection', side_effect=AssertionError('network access')))
        self.dest = self.home / '项目 文件'
        self.dest.mkdir()
        self.root = str(self.dest)
        self.source = self.home / '片段.mp4'
        # Storage checks the container signature, not decoding.
        self.source.write_bytes(b'\0\0\0\x18ftypisom' + bytes(range(128)))

    def test_roundtrip_version_alias_and_tamper(self):
        alt = self.source.with_suffix('.mov')
        alt.write_bytes(self.source.read_bytes())
        doc = {'notes': ['剪辑', 2, True]}
        media = {'a': str(self.source), 'b': str(alt)}
        first = store.save_project(self.root, '样片', doc, media)
        before = (self.dest / first).read_bytes()
        saved, paths = store.load_project(self.root, first)
        self.assertEqual(doc, saved)
        self.assertTrue(os.path.samefile(paths['a'], paths['b']))
        self.assertEqual(Path(paths['a']).read_bytes(), self.source.read_bytes())
        self.assertEqual(store.save_project(self.root, first, doc, paths), '样片 (2).hproj')
        self.assertEqual(set(store.list_projects(self.root)), {first, '样片 (2).hproj'})
        self.assertEqual((self.dest / first).read_bytes(), before)
        Path(paths['a']).write_bytes(self.source.read_bytes()[:-1] + b'?')
        with self.assertRaises(ValueError):
            store.load_project(self.root, first)

    def test_rollback_and_exports(self):
        with self.assertRaises(ValueError):
            store.save_project(self.root, '失败', {}, {'ok': str(self.source), 'bad': str(self.home / 'bad.mp4')})
        self.assertFalse(any(p.is_file() for p in self.dest.rglob('*')))
        for suffix, data in [('.json', b'{}'), ('.mp4', str(self.source))]:
            self.assertEqual(store.write_export(self.root, '导出', suffix, data), '导出' + suffix)
            self.assertEqual(store.write_export(self.root, '导出', suffix, data), '导出 (2)' + suffix)
        self.assertEqual((self.dest / '导出.mp4').read_bytes(), self.source.read_bytes())
        self.assertFalse(list(self.dest.glob('.highlight-*')))
        for name in ('../out', 'C:out', r'a\b', 'com1', 'LPT².txt', 'x:y', 'a. '):
            with self.subTest(name=name), self.assertRaises(ValueError):
                store.write_export(self.root, name, '.json', b'{}')

    def test_ticket_rechecked_at_use(self):
        selected = dict(token='ticket', root=self.root, identity=picker._identity(self.root))
        with self.assertRaises(ValueError):
            picker.resolve(selected, 'wrong', '')
        with patch.object(sys, 'platform', 'win32'):
            granted = picker.resolve(selected, 'ticket', '')
        self.dest.rename(self.home / 'old')
        self.dest.mkdir()
        with self.assertRaises(ValueError):
            store.save_project(granted, 'test', {}, {})
        with self.assertRaises(ValueError):
            picker.resolve(selected, 'ticket', '')
        self.assertFalse(list(self.dest.iterdir()))

    def test_no_reparse_or_symlink_ancestor(self):
        link = self.home / 'link'
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(self.root, str(link))
            self.addCleanup(link.rmdir)
        else:
            link.symlink_to(self.dest, target_is_directory=True)
        sub = self.dest / 'child'
        sub.mkdir()
        with self.assertRaises(ValueError):
            store.write_export(str(link / 'child'), 'test', '.json', b'{}')
        self.assertFalse(list(sub.iterdir()))

    def test_native_picker_protocol_and_path_validation(self):
        pick = r'E:\中文 空格\$a; test'
        with patch.object(sys, 'platform', 'win32'), patch.dict(os.environ, SystemRoot=r'C:\Windows'), \
                patch.object(picker.subprocess, 'run') as run:
            run.return_value.stdout = base64.b64encode(pick.encode()) + b'\r\n'
            self.assertEqual(picker._local(picker._select(pick)), pick)
            command = run.call_args.args[0]
            self.assertEqual(command[0], r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe')
            self.assertEqual(base64.b64decode(command[-1]).decode('utf-16le'), picker._SCRIPT)
            self.assertEqual(base64.b64decode(run.call_args.kwargs['input']).decode(), pick)
            run.return_value.stdout = b'CANCEL\r\n'
            self.assertIsNone(picker.choose(pick))
            for bad in (r'\\server\share', r'\\?\C:\here', r'C:relative', r'C:\..\bad', r'C:\a:stream', 'C:\\bad.'):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    picker._local(bad)

    def test_no_linux_weight_access_on_windows(self):
        cancelled = Event()
        cancelled.set()
        with patch.object(sys, 'platform', 'win32'), \
                patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(self.home)), \
                patch.object(weights, '_directory', side_effect=AssertionError('POSIX directory')):
            for name, folder in [('viclip', 'viclip'), ('wemm', 'models/WeMM-Video-2B')]:
                self.assertEqual(weights._path(name), self.home / folder)
                if os.name == 'nt':
                    self.assertIn('缺少', weights.status(name))
                self.assertIn('取消', weights.install(name, None, cancelled))
                spec = weights._files(name)[0]
                with self.assertRaises(weights.WeightError):
                    weights.download(spec.url, self.home / spec.name, spec.sha, spec.size, None, Event())
                self.assertFalse((self.home / folder).exists())
            mobile = weights._MOBILE
            with self.assertRaisesRegex(weights.WeightError, 'MobileNet'):
                weights.download(mobile.url, self.home / 'weights.pth', mobile.sha, mobile.size, None, Event())
        self.assertFalse((self.home / 'assets').exists())

    @unittest.skipUnless(os.name == 'nt', 'requires Win32 file handles')
    def test_weight_publication_is_create_only_after_draft_overwrite_support(self):
        from highlight_agent import weight_win
        folder = self.home / '模型 空间'
        folder.mkdir()
        target = folder / '片段权重.bin'
        with weight_win.directory(folder, True):
            with weight_win.staging(folder / 'first', target) as stream:
                stream.write(b'first')
            with self.assertRaises(FileExistsError), weight_win.staging(folder / 'second', target) as stream:
                stream.write(b'second')
        self.assertEqual(list(folder.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b'first')

    @unittest.skipUnless(os.name == 'nt', 'requires Win32 file handles')
    def test_mobile_status_and_private_staging(self):
        from highlight_agent import weight_win
        assets = self.home / 'assets'
        assets.mkdir()
        self.assertIn('缺少权重', weights.status('mobile'))
        cancelled = Event()
        cancelled.set()
        self.assertIn('取消', weights.install('mobile', None, cancelled))
        self.assertFalse(list(assets.iterdir()))
        target = assets / 'shot_features.onnx'
        target.write_bytes(b'bad')
        self.assertIn('未覆盖', weights.install('mobile', None, Event()))
        self.assertEqual(target.read_bytes(), b'bad')
        with weight_win.directory(assets, True):
            with self.assertRaises(FileExistsError), weight_win.staging(assets / 'stage', target) as dst:
                dst.write(b'test')
        self.assertEqual(list(assets.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b'bad')


if __name__ == '__main__':
    unittest.main()
