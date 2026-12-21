"""Validate the offline editor lock per target, without downloading packages."""
from pathlib import Path
import unittest
from unittest.mock import patch

from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename

from highlight_agent import bootstrap, editor_wheels


class EditorWheelTests(unittest.TestCase):
    @patch('platform.machine', new=lambda: 'x86_64')
    def test_platform_and_abi(self):
        for minor in (12, 13, 14, 15):
            for system, records in [('darwin', bootstrap._MAC), ('linux', bootstrap._LINUX)]:
                with self.subTest(system=system, minor=minor):
                    if system == 'darwin':
                        platforms = list(mac_platforms((13, 0), 'x86_64'))
                    else:
                        glibc = 39 if minor == 15 else 28
                        platforms = [f'manylinux_2_{i}_x86_64' for i in range(5, glibc + 1)]
                    target = set(cpython_tags((3, minor), [f'cp3{minor}'], platforms))
                    target.update(compatible_tags((3, minor), platforms=platforms))
                    selected = editor_wheels.select(records, minor)
                    original = {parse_wheel_filename(Path(line).name)[0]
                                for line in records.splitlines() if line}
                    found = {}
                    for row in selected.splitlines():
                        if not row:
                            continue
                        digest, path = row.split()
                        self.assertRegex(digest, '^[0-9a-f]{64}$')
                        self.assertRegex(path, r'^[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/[\w.\-]+\.whl$')
                        name, version, _, tags = parse_wheel_filename(Path(path).name)
                        self.assertTrue(tags & target, path)
                        self.assertNotIn(name, found)
                        found[name] = str(version)
                    self.assertEqual(set(found), original | ({'audioop-lts'} if minor >= 13 else set()))
                    if minor == 12:
                        self.assertEqual(selected, records)
                    if system == 'darwin' and minor >= 14:
                        self.assertEqual(found['numpy'], '2.5.5')
                        self.assertEqual(found['opencv-python-headless'], '4.11.0.86')

    def test_no_unverified_fallback(self):
        with self.assertRaises(ValueError):
            editor_wheels.select(bootstrap._LINUX, 99)
        with self.assertRaises(ValueError):
            editor_wheels.select(bootstrap._LINUX.replace('/numpy-', '/unknown-'), 13)
