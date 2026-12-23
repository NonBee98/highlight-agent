"""设置标题栏：只显示这份代码的版本，不读其他环境、联网或探测设备。"""
import asyncio
from importlib import metadata, util
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class SettingsVersion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_OFFLINE='1', HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_SCENE_LAB='1',
                         GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1',
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio'))))
        from highlight_agent.agent import config
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('no secret lookup')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        spec = util.spec_from_file_location('highlight_agent._version_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)

    def test_stage_actions_share_the_same_primary_button_style(self):
        ui = self.ui
        for control in (ui.p_run, ui.start_btn):
            self.assertEqual(control.variant, 'primary')
            self.assertIn('btn-run', control.elem_classes)
        self.assertEqual(ui.p_run.icon, ui.start_btn.icon)
        self.assertIn('.side-box button.btn-run:not(.nle-running):not(:disabled)', ui.NLE_CSS)
        for row in ('prep_row', 'route_row'):
            self.assertNotIn(f'.side-box:has(#{row}) button.btn-run', ui.NLE_CSS)

    def test_version_in_each_fixed_header(self):
        root = Path(self.ui.__file__).resolve().parents[1]
        if root.name == 'src':
            with (root.parent / 'pyproject.toml').open('rb') as stream:
                expected = tomllib.load(stream)['project']['version']
        else:
            dist, = metadata.distributions(name='highlight-agent', path=[str(root)])
            expected = dist.version
        titles = [c for c in self.ui.app.blocks.values() if 'panel-title' in (getattr(c, 'elem_classes', None) or [])]
        self.assertEqual(len(titles), 3)
        for page in ('general', 'prep', 'route'):
            title, = [c for c in titles if f'id="settings_version_{page}"' in c.value]
            self.assertIn('modal-head', title.parent.elem_classes)
            self.assertIn('<h2>设置</h2>', title.value)
            self.assertIn(f'>v{expected.lstrip("vV")}</span>', title.value)
            self.assertIn('class="settings-version"', title.value)
            self.assertTrue(any('pop-close' in (c.elem_classes or []) for c in title.parent.children))
        self.assertRegex(self.ui.NLE_CSS, r'\.settings-version\s*\{[^}]*user-select: all;')

    @staticmethod
    def distribution(root, version, name='highlight-agent'):
        info = root / f'highlight_agent-{version}.dist-info'
        info.mkdir(parents=True)
        (info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n', encoding='utf-8')

    def version_at(self, root):
        module = root / 'highlight_agent' / 'app.py'
        module.parent.mkdir(parents=True, exist_ok=True)
        module.touch()
        with patch.object(self.ui, '__file__', str(module)):
            return self.ui._running_version()

    def test_checkout_beats_stale_metadata(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.distribution(root / 'src', '9.9.9')
        project = root / 'pyproject.toml'
        project.write_text('[project]\nname="highlight-agent"\nversion="2.0rc3+dev.1"', encoding='utf-8')
        self.assertEqual(self.version_at(root / 'src'), 'v2.0rc3+dev.1')
        for invalid in ('[project', '[project]\nname="other"\nversion="1.0"',
                        '[project]\nname="highlight-agent"\nversion="1<script>"'):
            with self.subTest(invalid=invalid):
                project.write_text(invalid, encoding='utf-8')
                self.assertEqual(self.version_at(root / 'src'), '版本未知')

    def test_installed_ignores_shadowing_distribution_and_unrelated_project(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.distribution(root / 'other', '7.0')
        self.distribution(root / 'site-packages', '3.1.4')
        (root / 'pyproject.toml').write_text('[project]\nname="highlight-agent"\nversion="8.0"', encoding='utf-8')
        with patch.object(sys, 'path', [str(root / 'other'), *sys.path]):
            self.assertEqual(metadata.version('highlight-agent'), '7.0')
            self.assertEqual(self.version_at(root / 'site-packages'), 'v3.1.4')
            self.assertEqual(self.version_at(root / 'missing'), '版本未知')

    def test_wrong_or_ambiguous_install_metadata(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.distribution(root / 'wrong', '1.2', name='other')
        self.assertEqual(self.version_at(root / 'wrong'), '版本未知')
        self.distribution(root / 'duplicate', '1.2')
        self.distribution(root / 'duplicate', '1.3')
        self.assertEqual(self.version_at(root / 'duplicate'), '版本未知')
