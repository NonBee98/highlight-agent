"""pip may list caches from every installed subpackage in RECORD, even when run with -B."""
import csv
from pathlib import Path
import tempfile
import unittest

from highlight_agent import update_install as install


class CachePaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / install.PACKAGE
        self.folder.mkdir()
        self.info = install.info_name('1.6.5')
        (self.root / self.info).mkdir()
        self.record = self.root / self.info / 'RECORD'

    def test_pip_records_caches_across_subpackages(self):
        rows = []
        for code in ('app', 'agent/wemm_worker', 'frontend/editor_layout', 'advanced/scene_ui',
                     'preprocessing/preprocess'):
            source = self.folder / (code + '.py')
            source.parent.mkdir(exist_ok=True)
            source.write_bytes(b'# verified')
            rows.append([source.relative_to(self.root).as_posix(), install._record_hash(source.read_bytes()), '10'])
            cache = source.parent / '__pycache__' / (source.stem + '.cpython-312.opt-1.pyc')
            cache.parent.mkdir(exist_ok=True)
            cache.write_bytes(b'cache fixture; never executed')
            rows.append([cache.relative_to(self.root).as_posix(), '', ''])
        with self.record.open('w', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerows(rows + [[self.info + '/RECORD', '', '']])
        live = install._live(self.root, self.info)
        self.assertFalse(any('__pycache__' in k for k in live))
        self.assertEqual(install._verify_record(self.root, self.info, live), [])
        source.write_bytes(b'changed')
        with self.assertRaises(install.Failure):
            install._verify_record(self.root, self.info, install._live(self.root, self.info))

    def test_unrecognized_directory_or_module_cannot_hide_behind_cache_suffix(self):
        for location in ('extra/__pycache__/app.cpython-312.pyc', 'frontend/__pycache__/other.cpython-312.pyc',
                         'advanced/sub/__pycache__/scene_ui.cpython-312.pyc'):
            with self.subTest(location=location):
                file = self.folder / location
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b'test')
                with self.assertRaises(install.Failure):
                    install.seal(self.folder, caches=True)
                file.unlink()

    def test_cache_skip_is_disabled_for_staged_payload(self):
        file = self.folder / 'advanced/__pycache__/scene_ui.cpython-312.pyc'
        file.parent.mkdir(parents=True)
        file.write_bytes(b'test')
        self.assertIn(file.relative_to(self.folder).as_posix(), install.seal(self.folder))


if __name__ == '__main__':
    unittest.main()
