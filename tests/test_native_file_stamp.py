"""Path/descriptor identity checks without a model, decoder or platform-specific runtime."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


_AGENT = Path(__file__).resolve().parents[1] / 'src/highlight_agent/agent'
_FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns')


def _load(name):
    folder = _AGENT.parent / 'advanced' if name == 'scene_pairs' else _AGENT
    spec = importlib.util.spec_from_file_location(name, folder / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stat(**changes):
    fields = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_birthtime_ns=5, st_ctime_ns=6)
    return SimpleNamespace(**(fields | changes))


class FileStampTests(unittest.TestCase):
    def test_host_path_matches_open_file(self):
        path = Path(__file__)
        with path.open('rb') as fp:
            for module in (_load('wemm_worker'), _load('scene_pairs')):
                self.assertEqual(module._stamp(path.stat()), module._stamp(os.fstat(fp.fileno())))

    def test_posix_still_checks_ctime_even_when_birthtime_exists(self):
        for module in (_load('wemm_worker'), _load('scene_pairs')):
            for platform in ('linux', 'darwin'):
                module.sys = SimpleNamespace(platform=platform)
                for field in (*_FIELDS, 'st_ctime_ns'):
                    with self.subTest(module=module.__name__, platform=platform, field=field):
                        changed = _stat(**{field: getattr(_stat(), field) + 1})
                        self.assertNotEqual(module._stamp(_stat()), module._stamp(changed))


class WindowsStampTests(unittest.TestCase):
    def setUp(self):
        self.worker = _load('wemm_worker')
        self.pairs = _load('scene_pairs')
        self.path = MagicMock()
        self.path.stat.return_value = _stat(st_ctime_ns=5)  # Path.stat and fd ctime can disagree.
        self.fstat = Mock(return_value=_stat())
        for module in (self.worker, self.pairs):
            module.sys = SimpleNamespace(platform='win32')
            module.os = SimpleNamespace(fstat=self.fstat)
        self.worker.Path = Mock(return_value=self.path)
        self.worker._NATIVE = True
        self.worker._native = {'open_local': lambda path: path.open('rb')}
        self.worker._decode_media = Mock(side_effect=self.decode)
        self.cache = {}

    @staticmethod
    def decode(fp, req, stats):
        stats['pts'] = [0.0]
        return {'video': b'frames'}

    def media(self):
        req = dict(video='video', audio=True, start=0, end=1, max_frames=6, peak_t=None)
        stats = {}
        self.worker._media(req, stats, cache=self.cache)
        return stats['media_reused']

    def test_path_ctime_differs_but_fd_ctime_still_invalidates_cache(self):
        self.assertFalse(self.media())
        self.assertTrue(self.media())
        self.fstat.return_value = _stat(st_ctime_ns=7)
        self.assertFalse(self.media())
        self.assertEqual(self.worker._decode_media.call_count, 2)

    def test_fd_ctime_change_during_cache_hit_evicts_entry(self):
        self.media()
        self.fstat.side_effect = [_stat(), _stat(st_ctime_ns=7)]
        with self.assertRaisesRegex(RuntimeError, '文件已变化'):
            self.media()
        self.assertFalse(self.cache)

    def test_changed_path_or_fd_rejected_by_both_readers(self):
        panels = self.pairs.PairPanels(self.path, {}, lambda: None)
        av = MagicMock()
        with patch.dict(sys.modules, {'av': av}):
            # A different ctime alone must allow the descriptor through to the decoder.
            av.open.side_effect = EOFError
            with self.assertRaises(EOFError):
                panels._decode(0, 1)
            for field in (*_FIELDS, 'st_birthtime_ns'):
                change = {field: getattr(_stat(), field) + 1}
                with self.subTest(field=field, source='path'):
                    self.path.stat.return_value = _stat(st_ctime_ns=5, **change)
                    with self.assertRaisesRegex(RuntimeError, '文件已变化'):
                        panels.check()
                    with self.assertRaisesRegex(RuntimeError, '文件已变化'):
                        self.media()
                    self.assertFalse(self.cache)
                with self.subTest(field=field, source='fd'):
                    self.path.stat.return_value = _stat(st_ctime_ns=5)
                    self.fstat.side_effect = [_stat(**change), _stat(), _stat(**change)]
                    with self.assertRaisesRegex(RuntimeError, '文件已变化'):
                        panels._decode(0, 1)
                    with self.assertRaisesRegex(RuntimeError, '文件已变化'):
                        self.media()
                    self.assertFalse(self.cache)
                    self.fstat.side_effect = None
            av.open.assert_called_once()
