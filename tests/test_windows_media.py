"""Windows pip launcher: platform-independent checks plus native NTFS tests."""
from contextlib import ExitStack
import os
from pathlib import Path, PureWindowsPath
import platform
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import entrypoints, media_tools, paths, win_media


class WindowsPolicy(unittest.TestCase):
    @unittest.skipUnless(media_tools.editor_payload(), 'requires portable-ffmpeg dependency')
    def test_manifest(self):
        from portable_ffmpeg import Architectures, OperatingSystems, core
        config = core.DOWNLOAD_URLS[OperatingSystems.WINDOWS][Architectures.AMD64]
        self.assertEqual(media_tools._PAYLOADS['windows'],
                         (config.cache_id, config.sha256, config.binary_sha256))

    def test_interpreter_gate_is_only_for_locked_installs(self):
        with patch.object(sys, 'platform', 'win32'), patch.object(os, 'name', 'nt'), \
                patch.object(platform, 'machine', return_value='AMD64') as machine, \
                patch.object(sysconfig, 'get_platform', return_value='win-amd64') as tag, \
                patch.object(sys, 'version_info', (3, 12, 0)):
            self.assertEqual(media_tools.media_platform(), 'windows')
            for minor in (13, 14, 15, 99):
                with patch.object(sys, 'version_info', (3, minor, 0)):
                    self.assertEqual(media_tools.media_platform(), 'windows')
            with patch.object(sys, 'version_info', (3, 11, 0)):
                self.assertEqual(media_tools.editor_payload(), 'windows')
                with self.assertRaises(media_tools.StartupError):
                    media_tools.media_platform()
            tag.return_value = 'win32'
            self.assertIsNone(media_tools.editor_payload())
            with self.assertRaises(media_tools.StartupError):
                media_tools.media_platform()
            tag.return_value = 'win-arm64'
            machine.return_value = 'ARM64'
            self.assertIsNone(media_tools.editor_payload())
            with self.assertRaises(media_tools.StartupError):
                media_tools.media_platform()

    def test_local_data(self):
        local = PureWindowsPath(r'C:\用户 空间\AppData\Local')
        with patch.object(sys, 'platform', 'win32'), patch.object(paths, 'Path', PureWindowsPath), \
                patch.object(paths.os, 'environ', {'LOCALAPPDATA': str(local)}):
            self.assertEqual(paths.data_root(), local / 'highlight-agent')
            os.environ['HIGHLIGHT_HOME'] = r'E:\数据'
            self.assertEqual(paths.data_root(), PureWindowsPath(r'E:\数据'))
        win_media._local_path(local)
        win_media._local_path(local / 'CONference' / '片段 1.mp4')
        for bad in ('C:/', 'C:relative', '/relative', '//host/share/data', '//?/C:/data',
                    'C:/aux/cache', 'C:/COM1.mp4', 'C:/LPT¹/clip', 'C:/conout$',
                    'C:/dir;bin', 'C:/data:ads', 'C:/NUL.txt', 'C:/data./more', 'C:/foo/../bar'):
            with self.subTest(bad=bad), self.assertRaises(media_tools.StartupError):
                win_media._local_path(PureWindowsPath(bad))

    def test_cached_popen_and_changed_path(self):
        # Use the current interpreter as a benign test executable; no system FFmpeg.
        python = Path(sys.executable).resolve()
        cached, original, previous = subprocess.Popen, subprocess.Popen.__init__, os.environ.get('PATH')
        with python.open('rb') as stream, win_media._process_guard({'ffmpeg': (python, stream)}):
            os.environ['PATH'] = 'changed-by-cv2'
            with cached(['ffmpeg', '-I', '-S', '-B', '-c', 'print(42)'], stdout=subprocess.PIPE) as child:
                self.assertEqual(child.communicate(timeout=20)[0].strip(), b'42')
                self.assertEqual(child.args[0], str(python))
            for args, kwargs in [(['ffmpeg'], {'shell': True}), (['ffmpeg'], {'executable': 'other'}),
                                 (['other'], {'executable': 'ffmpeg.exe'}), ('ffmpeg -version', {}),
                                 ([r'C:\untrusted\ffmpeg.exe'], {})]:
                with self.subTest(args=args), self.assertRaises(OSError):
                    cached(args, **kwargs)
        self.assertIs(subprocess.Popen.__init__, original)
        self.assertEqual(os.environ.get('PATH'), previous)

    def test_file_identity_and_environment(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            path = Path(tmp) / 'ffprobe.exe'
            path.write_bytes(b'first')
            stream = stack.enter_context(path.open('rb'))
            options = {'text': True, 'env': {'PATH': 'wrong', 'FFREPORT': 'bad', 'CUDA_VISIBLE_DEVICES': '0'}}
            args = ['FFPROBE.EXE', '-version']
            result = win_media._command(args, (), options, {'ffprobe': (path, stream)})
            self.assertEqual(result, [str(path), '-version'])
            self.assertEqual(options['executable'], str(path))
            self.assertEqual(options['env'], {'PATH': tmp, 'CUDA_VISIBLE_DEVICES': '0'})
            self.assertEqual(options['encoding'], 'utf-8')
            other = path.with_suffix('.other')
            other.write_bytes(b'second')
            with other.open('rb') as swapped, self.assertRaises(OSError):
                win_media._command(args, (), {}, {'ffprobe': (path, swapped)})


@unittest.skipUnless(sys.platform == 'win32', 'requires Windows and NTFS')
class NativeWindows(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / '本地 数据'
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root)))

    def test_junction_in_data_path(self):
        import _winapi
        outside = self.home / 'outside'
        outside.mkdir()
        _winapi.CreateJunction(str(outside), str(self.root))
        with self.assertRaises(media_tools.StartupError):
            entrypoints._prepare_data()
        self.assertEqual(list(outside.iterdir()), [])

    def test_external_path_rejects_junction_before_probe(self):
        import _winapi
        outside = self.home / 'outside'
        outside.mkdir()
        link = self.home / 'tools'
        _winapi.CreateJunction(str(outside), str(link))
        root = entrypoints._prepare_data()
        with patch.dict(os.environ, HIGHLIGHT_FFMPEG_DIR=str(link)), \
                patch.object(sysconfig, 'get_platform', return_value='win-arm64'), \
                patch.object(subprocess, 'run', side_effect=AssertionError('probe before pinning')), \
                self.assertRaisesRegex(media_tools.StartupError, 'HIGHLIGHT_FFMPEG_DIR'), media_tools.media_path(root):
            self.fail('accepted junction')

    @unittest.skipUnless(media_tools.editor_payload() == 'windows', 'requires win_amd64 wheel')
    def test_offline_lock_and_tamper(self):
        root = entrypoints._prepare_data()
        os.environ['HIGHLIGHT_FFMPEG_DIR'] = str(self.home)
        with patch('urllib.request.urlopen', side_effect=AssertionError('unexpected download')), \
                media_tools.media_path(root):
            folder = Path(os.get_exec_path()[0])
            self.assertEqual(folder.parent, root / 'media-tools')
            with self.assertRaises(OSError):
                folder.rename(folder.with_name('moved'))
            os.environ['PATH'] = str(self.home)
            for tool in ('ffmpeg', 'ffprobe'):
                binary = folder / (tool + '.exe')
                (self.home / binary.name).write_bytes(b'invalid substitute')
                with self.assertRaises(OSError):
                    binary.rename(binary.with_suffix('.held'))
                with self.assertRaises(OSError), binary.open('r+b'):
                    self.fail('pinned tool allowed writing')
                output = subprocess.check_output([tool, '-version'], cwd=self.home, timeout=30)
                self.assertTrue(output.startswith((tool + ' version').encode()))
        binary.write_bytes(b'tampered')
        with self.assertRaisesRegex(media_tools.StartupError, '缓存'), media_tools.media_path(root):
            self.fail('accepted corrupt ffprobe')
        self.assertEqual(binary.read_bytes(), b'tampered')


if __name__ == '__main__':
    unittest.main()
