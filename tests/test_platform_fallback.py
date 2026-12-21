"""Offline editor fallback: run real host tools, never trust PATH or the project folder."""
from contextlib import chdir, nullcontext
import io
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import entrypoints, media_tools, runtime_setup


class ExternalMedia(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / 'data'
        self.bin = self.home / 'tools'
        self.bin.mkdir()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root), PATH=str(self.bin)))
        os.environ.pop('HIGHLIGHT_FFMPEG_DIR', None)
        self.enterContext(patch.object(media_tools, '_SYSTEM_DIRS', ()))
        self.enterContext(patch.object(socket.socket, 'connect', side_effect=AssertionError('network')))
        self.assertEqual(entrypoints._prepare_data(), self.root)
        self.external = patch.object(media_tools, 'editor_payload', return_value=None)

    def test_settings_cannot_redirect_ffmpeg(self):
        from highlight_agent.agent import config

        settings = self.home / 'settings-fixture'
        settings.write_text('HIGHLIGHT_FFMPEG_DIR=/untrusted\nhighlight_ffmpeg_dir=/untrusted\n', encoding='utf-8')
        with patch.dict(os.environ):
            config.load_env(str(settings))
            self.assertNotIn('HIGHLIGHT_FFMPEG_DIR', os.environ)
            self.assertNotIn('highlight_ffmpeg_dir', os.environ)

    def test_never_search_path_or_current_directory(self):
        for name in ('ffmpeg', 'ffprobe'):
            path = self.bin / (name + ('.exe' if os.name == 'nt' else ''))
            path.write_bytes(b'#!/bin/sh\nexit 0\n')
            path.chmod(0o700)
        with self.external, chdir(self.bin), patch.object(subprocess, 'run') as run:
            for bad in (None, '', '.', 'tools', str(self.bin), str(self.bin / '..' / 'tools'),
                        str(self.bin) + os.pathsep + str(self.home)):
                with self.subTest(bad=bad), patch.dict(os.environ):
                    if bad is not None:
                        os.environ['HIGHLIGHT_FFMPEG_DIR'] = bad
                    with self.assertRaisesRegex(media_tools.StartupError, 'HIGHLIGHT_FFMPEG_DIR'), \
                            media_tools.media_path(self.root):
                        self.fail('untrusted media accepted')
            run.assert_not_called()

    def test_probe_requires_real_encoder_and_both_streams(self):
        tools = {name: (self.bin / name, None) for name in ('ffmpeg', 'ffprobe')}
        sample = subprocess.CompletedProcess([], 0, b'not empty')
        for results in ([subprocess.TimeoutExpired('ffmpeg', 1)], [OSError()],
                        [subprocess.CompletedProcess([], 0, b'')],
                        [sample, subprocess.CalledProcessError(1, 'ffprobe')],
                        [sample, subprocess.CompletedProcess([], 0, b'ffprobe version 9')],
                        [sample, subprocess.CompletedProcess([], 0, b'{"streams":[{"codec_name":"h264"}]}')]):
            with self.subTest(results=results), patch.object(subprocess, 'run', side_effect=results) as run:
                with self.assertRaisesRegex(media_tools.StartupError, 'libx264'):
                    media_tools._probe_tools(tools)
                for call in run.call_args_list:
                    self.assertEqual(Path(call.args[0][0]).parent, self.bin)
                    self.assertFalse(call.kwargs['shell'])
                    self.assertTrue(call.kwargs['check'])
                    self.assertGreater(call.kwargs['timeout'], 0)

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
    def test_system_pair_must_be_owned_by_root_and_not_overridden_by_path(self):
        for name in ('ffmpeg', 'ffprobe'):
            path = self.bin / name
            path.write_bytes(b'never executed')
            path.chmod(0o700)
        lstat, fstat = Path.lstat, os.fstat

        def info(s, uid=0):
            return os.stat_result((s.st_mode & ~0o022, *s[1:4], uid, *s[5:]))

        with self.external, patch.object(media_tools, '_SYSTEM_DIRS', (str(self.bin),)), \
                patch.object(Path, 'lstat', lambda p: info(lstat(p))), \
                patch.object(media_tools, '_probe_tools') as probe, patch.dict(os.environ, PATH=str(self.home)):
            with patch.object(os, 'fstat', lambda fd: info(fstat(fd), 999)), \
                    self.assertRaises(media_tools.StartupError), media_tools.media_path(self.root):
                self.fail('non-system owner')
            probe.assert_not_called()
            with patch.object(os, 'fstat', lambda fd: info(fstat(fd))), media_tools.media_path(self.root):
                self.assertEqual(Path(os.get_exec_path()[0]), self.bin)
                probe.assert_called_once()

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
    def test_no_untrusted_links_or_writable_programs(self):
        file = self.bin / 'ffmpeg'
        file.write_bytes(b'unsafe')
        file.chmod(0o777)
        probe = self.bin / 'ffprobe'
        probe.write_bytes(b'unsafe')
        probe.chmod(0o700)
        os.environ['HIGHLIGHT_FFMPEG_DIR'] = str(self.bin)
        with self.external, patch.object(subprocess, 'run') as run:
            for kind in ('writable', 'symlink', 'missing'):
                if kind == 'symlink':
                    file.unlink()
                    file.symlink_to(probe)
                elif kind == 'missing':
                    file.unlink()
                with self.subTest(kind=kind), self.assertRaises(media_tools.StartupError), \
                        media_tools.media_path(self.root):
                    self.fail('unsafe executable')
            run.assert_not_called()

    @unittest.skipUnless(media_tools.editor_payload(), 'requires a host wheel as the probe fixture')
    def test_native_pair_round_trip_and_path_guard(self):
        # Use only the pinned host binaries. Never execute a pre-existing system tool.
        with media_tools.media_path(self.root):
            directory = Path(os.get_exec_path()[0])
        os.environ['HIGHLIGHT_FFMPEG_DIR'] = str(directory)
        previous = subprocess.Popen.__init__
        if os.name == 'posix' and stat.S_IMODE(directory.stat().st_mode) == 0o777:
            # DrvFS synthesizes 0777; emulate native private modes, not file identity or execution.
            lstat, fstat = Path.lstat, os.fstat

            def private(info):
                return os.stat_result((info.st_mode & ~0o022, *info[1:]))

            self.enterContext(patch.object(Path, 'lstat', lambda p: private(lstat(p))))
            self.enterContext(patch.object(os, 'fstat', lambda fd: private(fstat(fd))))
        with self.external, media_tools.media_path(self.root):
            self.assertEqual(Path(os.get_exec_path()[0]), directory)
            os.environ['PATH'] = str(self.bin)
            for tool in ('ffmpeg', 'ffprobe'):
                output = subprocess.check_output([tool, '-version'], cwd=self.bin, timeout=10)
                self.assertTrue(output.startswith((tool + ' version').encode()))
            binary = directory / ('ffprobe.exe' if os.name == 'nt' else 'ffprobe')
            if os.name == 'nt':
                with self.assertRaises(OSError):
                    binary.rename(binary.with_suffix('.held'))
            else:
                binary.rename(binary.with_suffix('.held'))
                with self.assertRaises(OSError):
                    subprocess.run(['ffprobe', '-version'], timeout=10)
        self.assertIs(subprocess.Popen.__init__, previous)
        self.assertEqual(os.environ['PATH'], str(self.bin))

    def test_optional_ai_error_does_not_skip_gui_or_bypass_media_security(self):
        with patch.object(sys, 'argv', ['highlight-agent']), patch.object(sys, 'stderr', io.StringIO()) as err, \
                patch.object(entrypoints, '_prepare_data', return_value=self.root), \
                patch.object(entrypoints, 'media_path', return_value=nullcontext()) as media, \
                patch.object(runtime_setup, 'start', side_effect=ImportError('private path')) as check, \
                patch.object(entrypoints.runpy, 'run_module') as app:
            self.assertEqual(entrypoints.gui(), 0)
            self.assertIn('本地 AI', err.getvalue())
            self.assertNotIn('private path', err.getvalue())
            media.side_effect = media_tools.StartupError('blocked')
            self.assertEqual(entrypoints.gui(), 2)
            check.assert_called_once()
            app.assert_called_once()
