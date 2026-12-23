"""模型下载代理：只运行本地 Gradio 事件，不启动服务或读取系统代理。"""
import asyncio
from importlib import util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


KEY = 'model_system_proxy'


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class ProxyPreference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_OFFLINE='1', HF_HUB_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(root, 'gradio'))))
        from highlight_agent.agent import config, acceleration
        from highlight_agent import model_fetch, runtime_setup, weight_manager
        cls.fetch = model_fetch
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(config, 'PORTABLE', False))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        cls.phase = enter(patch.object(runtime_setup, 'snapshot', return_value=('idle', '')))
        cls.apply = enter(patch.object(weight_manager, 'set_system_proxy'))
        cls.override = enter(patch.object(weight_manager, 'has_proxy_override', return_value=False))
        spec = util.spec_from_file_location('highlight_agent._proxy_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: cls.ui}):
            spec.loader.exec_module(cls.ui)

    def setUp(self):
        enter = self.enterContext
        self.path = Path(enter(tempfile.TemporaryDirectory()), '.ui_settings.json')
        enter(patch.object(self.ui, '_SETTINGS_FILE', self.path))
        enter(patch.object(self.ui, '_NATIVE_DESKTOP', True))
        enter(patch.dict(self.fetch.active, clear=True))
        self.warn = enter(patch.object(self.ui.gr, 'Warning'))
        self.override.return_value = False
        self.phase.return_value = ('idle', '')
        self.apply.reset_mock()
        self.local = self.request()

    def request(self, host='127.0.0.1', origin='http://localhost:7860'):
        return self.ui.gr.Request(session_hash='page', client=SimpleNamespace(host=host),
                                  headers={'host': 'localhost:7860', 'origin': origin})

    def mount(self):
        with self.ui.gr.Blocks(analytics_enabled=False) as self.panel:
            self.ui._model_proxy_panel(self.panel)
        self.box, = [c for c in self.panel.blocks.values() if getattr(c, 'elem_id', '') == KEY]
        events = {f.name: f for f in self.panel.fns.values()}
        self.save = events['save_model_proxy']
        self.load = events['restore_model_proxy']
        self.apply.assert_called_once_with(self.box.value)
        self.apply.reset_mock()

    def test_scope_and_binding(self):
        mounted = [c for c in self.ui.app.blocks.values() if getattr(c, 'elem_id', '') == KEY]
        self.assertEqual(len(mounted), int(sys.platform in ('darwin', 'win32')))
        for native, portable in ((False, False), (True, True)):
            with patch.object(self.ui, '_NATIVE_DESKTOP', native), patch.object(self.ui.config, 'PORTABLE', portable):
                with self.ui.gr.Blocks(analytics_enabled=False) as panel:
                    self.ui._model_proxy_panel(panel)
                self.assertFalse(panel.fns)
        self.apply.assert_not_called()
        self.mount()
        self.assertIsInstance(self.box, self.ui.gr.Checkbox)
        self.assertEqual(self.box.label, '模型下载使用系统代理')
        self.assertIs(self.box.value, False)
        self.assertTrue(self.box.interactive)
        self.assertFalse(any(isinstance(c, self.ui.gr.Textbox) for c in self.panel.blocks.values()))
        self.assertEqual([target for f in self.panel.fns.values() for target in f.targets
                          if target[0] == self.box._id], [(self.box._id, 'input')])
        self.assertEqual(self.load.targets[0][1], 'load')
        for f in (self.load, self.save):
            self.assertEqual(f.outputs, [self.box])
            self.assertEqual(f.api_visibility, 'private')

    def test_persistence_and_page_load(self):
        self.path.write_text(json.dumps({KEY: 1, 'undo_limit': 22}))
        self.mount()
        self.assertIs(self.box.value, False)
        result = asyncio.run(self.panel.process_api(self.save, [True], request=self.local))
        self.assertIs(result['data'][0]['value'], True)
        self.assertEqual(json.loads(self.path.read_text()), {KEY: True, 'undo_limit': 22})
        self.apply.assert_called_once_with(True)
        self.apply.reset_mock()
        with patch.object(self.ui, '_save_settings') as write:
            self.assertIs(self.load.fn()['value'], True)
            write.assert_not_called()
            self.apply.assert_not_called()
        self.mount()
        self.assertIs(self.box.value, True)
        self.assertIs(self.save.fn(False, self.local)['value'], False)
        self.apply.assert_called_once_with(False)
        self.assertIs(json.loads(self.path.read_text())[KEY], False)

    def test_invalid_or_unauthorized(self):
        self.mount()
        for value in (None, 1, 'true', [], {}):
            self.assertIs(self.save.fn(value, self.local)['value'], False)
        for req in (None, self.request(host='192.0.2.1'), self.request(origin='http://localhost:7861')):
            self.assertIs(self.save.fn(True, req)['value'], False)
        self.assertFalse(self.path.exists())
        self.apply.assert_not_called()

    def test_override_disables_and_rechecks(self):
        self.override.return_value = True
        with patch.dict(os.environ, HIGHLIGHT_MODEL_PROXY_PORT='private-marker'):
            self.mount()
            self.assertFalse(self.box.interactive)
            self.assertIn('已指定本机代理', self.box.info)
            self.assertNotIn('private-marker', str(self.panel.config))
            self.assertFalse(self.load.fn()['interactive'])
            self.assertIs(self.save.fn(True, self.local)['value'], False)
            self.assertNotIn('private-marker', str(self.warn.call_args))
        self.apply.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_busy_restores_and_warns(self):
        self.mount()
        for token in (object(), None):
            with patch.dict(self.fetch.active, {'other': token}):
                self.assertIs(self.save.fn(True, self.local)['value'], False)
                self.warn.assert_called_once()
                self.warn.reset_mock()
        self.phase.return_value = ('running', '')
        self.assertIs(self.save.fn(True, self.local)['value'], False)
        self.warn.assert_called_once()
        self.apply.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_failed_save_keeps_effective_value(self):
        self.path.write_text(json.dumps({KEY: True}))
        self.mount()
        with patch.object(os, 'replace', side_effect=PermissionError):
            self.assertIs(self.save.fn(False, self.local)['value'], True)
        self.warn.assert_called_once()
        self.apply.assert_not_called()
        self.assertIs(self.load.fn()['value'], True)
        self.assertIs(json.loads(self.path.read_text())[KEY], True)
