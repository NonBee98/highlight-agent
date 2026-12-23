"""Stable channel and installed payload regressions; no service or network."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from highlight_agent import update_install as install, update_source as source


ROOT = Path(__file__).resolve().parents[1]


class StableUpdates(unittest.TestCase):
    def test_distribution_inventory_includes_the_updater(self):
        src = ROOT / 'src'
        files = {p.relative_to(src).as_posix() for p in (src / 'highlight_agent').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.svg', '.bin', '.onnx')}
        files.add('highlight_agent/requirements-wemm.txt')
        self.assertEqual(install._inventory(), files)
        for module in ('install', 'restart', 'service', 'source'):
            self.assertIn(f'highlight_agent/update_{module}.py', files)
        self.assertIn('highlight_agent/frontend/update_ui.py', files)
        for package in ('frontend', 'preprocessing', 'advanced'):
            self.assertIn(f'highlight_agent/{package}/__init__.py', files)

    def test_stable_settings_version_to_future_main(self):
        from highlight_agent.update_service import Updates

        current = Updates(None, 'v1.6.2', 49163).current
        self.assertEqual(current, '1.6.2')
        commit, tree = 'c' * 40, 'd' * 40
        ref = json.dumps({'sha': commit, 'commit': {'tree': {'sha': tree}},
                          'url': 'https://api.github.com/repos/NonBee98/highlight-agent/commits/' + commit}).encode()
        template = (ROOT / 'pyproject.toml').read_bytes()
        version = source.tomllib.loads(template.decode())['project']['version'].encode()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0',
                                     TRANSFORMERS_OFFLINE='0'))
        for available in ('1.6.1', '1.6.2', '1.6.3', '1.6.10', '1.10.0', '2.0.0', '1.7.0rc1', '1.7.0+local'):
            spec = template.replace(b'version = "' + version + b'"', b'version = "' + available.encode() + b'"', 1)
            with self.subTest(available=available), patch.object(source, '_read', side_effect=[ref, spec]):
                if available in ('1.7.0rc1', '1.7.0+local'):
                    with self.assertRaises(source.Failure):
                        source.discover(current)
                elif available in ('1.6.1', '1.6.2'):
                    self.assertIsNone(source.discover(current))
                else:
                    release = source.discover(current)
                    self.assertEqual(release, source.Release(available, commit, tree, spec))
                    self.assertEqual(source.check_project(release)['version'], available)
                    self.assertEqual(install.info_name(available), f'highlight_agent-{available}.dist-info')
                    self.assertEqual(release.url, 'https://codeload.github.com/NonBee98/highlight-agent/zip/' + commit)
