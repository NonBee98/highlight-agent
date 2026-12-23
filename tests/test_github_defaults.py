"""用户入口的默认路线。隔离服务、权重、设备、编解码和推理，不改底层 API。"""
from contextlib import nullcontext
from importlib import util
import inspect
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent import bootstrap, entrypoints, highlight_cli as cli, model_fetch, runtime_setup
from highlight_agent.agent import acceleration as accel, config, model_devices
from highlight_agent.preprocessing import preprocess as prep
from highlight_agent.preprocessing import shot_features
from highlight_agent.agent import track_video, viclip_runtime


class Isolated(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root), HIGHLIGHT_RUNTIME_ROOT=str(self.root),
                         HIGHLIGHT_PORTABLE='0', HF_HUB_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False',
                         GRADIO_TEMP_DIR=str(self.root / 'gradio')))
        enter(patch.object(config, 'ROOT_DIR', str(self.root)))
        (self.root / 'runs').mkdir()
        enter(patch.object(config, 'RUNS_DIR', str(self.root / 'runs')))
        enter(patch.object(accel, 'inventory', return_value=()))
        enter(patch.object(accel, '_default', 'cpu'))
        enter(patch.object(entrypoints, '_prepare_data', return_value=self.root))
        enter(patch.object(entrypoints, 'media_path', return_value=nullcontext()))
        self.start = enter(patch.object(runtime_setup, 'start'))
        self.ensure = enter(patch.object(model_fetch, 'ensure', return_value=None))
        self.install = enter(patch.object(model_fetch, 'install', side_effect=AssertionError))
        self.secret = enter(patch.object(config, 'get_api_key', side_effect=AssertionError))
        self.video = self.root / 'source.mp4'
        self.video.touch()


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class EditorDefaults(Isolated):
    def setUp(self):
        super().setUp()
        enter = self.enterContext
        os.environ.pop('HIGHLIGHT_SCENE_LAB', None)
        os.environ.pop('HIGHLIGHT_WIN_WARM', None)
        enter(patch.object(sys, 'argv', ['highlight-agent']))
        enter(patch.object(runtime_setup, 'use_console'))
        enter(patch.object(bootstrap, 'transnet_python', return_value=Path(sys.executable)))
        self.backend = enter(patch.object(prep, 'preprocess_video', side_effect=InterruptedError))
        enter(patch('highlight_agent.agent.wemm_runtime.discard_wemm'))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        self.server = enter(patch('uvicorn.run'))
        self.settings = self.root / '.ui_settings.json'

    def launch(self, platform):
        # 用启动器实际传入的 run_name 构建 Blocks，普通 import 不能代表 Linux 首启。
        with patch.object(sys, 'platform', platform), patch.object(entrypoints, 'runpy') as launcher:
            self.assertEqual(entrypoints.gui(), 0)
            launcher.run_module.assert_called_once()
            call = launcher.run_module.call_args
            self.assertEqual(call.kwargs['run_name'], '__main__')
            self.server.reset_mock()
            ui = SimpleNamespace(**runpy.run_module(*call.args, **call.kwargs))
            self.server.assert_called_once()
            self.assertEqual(ui._NATIVE_DESKTOP, platform == 'win32')
            self.ensure.assert_not_called()
            self.install.assert_not_called()
            self.secret.assert_not_called()
            return ui

    def test_first_launch_and_all_four_preprocess_callbacks(self):
        for platform in ('linux', 'win32'):
            with self.subTest(platform=platform):
                ui = self.launch(platform)
                self.assertTrue(ui.SCENE_LAB)
                self.assertEqual(ui.accel_device.value, 'auto')
                self.assertFalse(hasattr(ui, 'auto'))
                view = ui._restore_route()
                for control, value in [(ui.merge_encoder, 'viclip'), (ui.route, '本地小模型'),
                                       (ui.local_model, ui.WEMM), (ui.assess_mode, 'local'),
                                       (ui.assess_local, ui.WEMM)]:
                    self.assertEqual(control.value, value)
                    self.assertEqual(view[control]['value'], value)
                self.assertFalse(view[ui.cloud_shown])
                self.assertFalse(self.settings.exists())
                event, = [f for f in ui.app.fns.values() if f.name == 'run_preprocess']
                task = dict(id='task', video_path=str(self.video), active_track='source', tracks=[ui._source_track()])
                state = dict(active_task='task', tasks=[task])
                for method in ('smart_cut', 'scene_cut', 'keyframe_cut', 'motion_cut'):
                    values = {ui.p_strategy: method, ui.video: str(self.video), ui.tl_state: state}
                    args = [values.get(c, c.value) for c in event.inputs]
                    with self.subTest(method=method):
                        self.backend.reset_mock()
                        list(event.fn(*args, Mock()))
                        self.backend.assert_called_once()
                        options = self.backend.call_args.kwargs
                        self.assertEqual((options['strategy'], options['merge_encoder']), (method, 'viclip'))
                        self.assertEqual(accel.selected(options['cancel_event']), 'auto')
                self.ensure.assert_not_called()

    def test_saved_and_invalid_values_do_not_rewrite_preferences(self):
        saved = dict(merge_encoder='mobilenet', accel_device='cpu', route='E', auto=True,
                     p_strategy='keyframe_cut', assess_mode='cloud', assess_provider='kimi')
        raw = json.dumps(saved)
        self.settings.write_text(raw, encoding='utf-8')
        ui = self.launch('linux')
        view = ui._restore_route()
        self.assertEqual(view[ui.route_mode], ('LLM Agent', False))
        self.assertTrue(view[ui.d_box]['visible'])
        for control, value in [(ui.merge_encoder, 'mobilenet'), (ui.route, 'LLM Agent'),
                               (ui.p_strategy, 'keyframe_cut'),
                               (ui.assess_mode, 'cloud'), (ui.assess_provider, 'kimi')]:
            self.assertEqual(control.value, value)
            self.assertEqual(view[control]['value'], value)
        self.assertTrue(view[ui.cloud_shown])
        self.assertEqual(ui.accel_device.value, 'cpu')
        self.assertEqual(accel.preference(), 'cpu')
        for bad in ('unknown', None, [], 0):
            self.assertEqual(ui._saved_merge_encoder({'merge_encoder': bad}), 'viclip')
            with self.assertRaises(ValueError):
                ui._validate_merge_encoder(bad)
            self.assertIsNone(ui._saved_route({'route': bad})['label'])
            self.assertIsNone(ui._saved_local_model({'local_model': bad})['value'])
            self.assertIsNone(ui._saved_assessment({'assess_mode': bad})['mode'])
        self.assertEqual(self.settings.read_text(encoding='utf-8'), raw)
        self.secret.assert_not_called()

    def test_legacy_linux_and_portable(self):
        os.environ['HIGHLIGHT_SCENE_LAB'] = '0'
        ui = self.launch('linux')
        self.assertFalse(ui.SCENE_LAB)
        self.assertEqual(ui.route.value, '本地小模型')
        self.assertTrue(ui.auto.visible and ui.auto.value)
        events = {f.name: f for f in ui.app.fns.values()}
        self.assertIn(ui.auto, events['run_agent'].inputs)
        self.assertEqual(events['_select_route'].inputs, [ui.route, ui.auto, ui.route_mode])
        changed = events['_select_route'].fn(ui.route.value, False, ui.route_mode.value)
        self.assertTrue(changed[ui.d_box]['visible'])
        self.assertFalse(ui._restore_route()[ui.auto]['value'])
        os.environ['HIGHLIGHT_PORTABLE'] = '1'
        portable = self.launch('win32')
        self.assertEqual(portable.merge_encoder.value, 'mobilenet')
        self.assertEqual(portable._restore_route()[portable.merge_encoder]['value'], 'mobilenet')


class CommandDefaults(Isolated):
    def setUp(self):
        super().setUp()
        enter = self.enterContext
        # 仅开放被 mock 的补权重回调；保留真实预处理的候选判断和调用顺序。
        os.environ.update(HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0')
        self.issue = enter(patch.object(model_devices, 'native_ai_issue', return_value=None))
        self.probe = enter(patch.object(cli, '_probe', return_value=dict(duration=4)))
        self.select = enter(patch.object(cli, '_select', return_value=([dict(start=0, end=2)], 1)))
        enter(patch.object(cli, '_publish'))
        enter(patch.object(track_video, 'render_track'))
        enter(patch.object(prep.T, 'probe_video', return_value=dict(duration=4, has_audio=False, fps=25)))
        enter(patch.object(prep, '_scan_quality', return_value=([], [], [])))
        enter(patch.object(prep, 'extract_scene_frames', return_value=([], [2.])))
        enter(patch.object(shot_features, 'extract', return_value=[np.ones((1, 2))] * 2))
        enter(patch.object(viclip_runtime, 'extract_centers', return_value=np.eye(2, 512, dtype=np.float32)))

        def render(_, cleaned, good, audio, raw=None):
            Path(cleaned).touch()
            if raw:
                Path(raw).write_bytes(bytes(16 * prep._RAW_FRAME_BYTES))

        enter(patch.object(prep, '_render_cleaned', side_effect=render))
        self.original = prep.preprocess_video
        self.preprocess = enter(patch.object(prep, 'preprocess_video', wraps=self.original))

    def command(self, op, *extra, success=True):
        argv = ['highlight', op, str(self.video), '-o', str(self.root / 'out.mp4'), *extra]
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', io.StringIO()) as out, \
                patch.object(sys, 'stderr', io.StringIO()) as err:
            code = entrypoints.cli()
        self.assertEqual(code, 0 if success else 2, err.getvalue())
        result = json.loads((out if success else err).getvalue())
        self.assertIs(result['ok'], success)
        return result

    def test_default_commands_authorize_only_the_models_needed(self):
        for platform in ('linux', 'win32'):
            for op in ('preprocess', 'auto'):
                with self.subTest(platform=platform, op=op), patch.object(sys, 'platform', platform):
                    self.ensure.reset_mock()
                    self.start.reset_mock()
                    result = self.command(op)
                    options = self.preprocess.call_args.kwargs
                    self.assertEqual(options['merge_encoder'], 'viclip')
                    self.assertEqual(result['merge_encoder'], 'viclip')
                    cancel = options['cancel_event']
                    self.assertEqual(accel.selected(cancel), 'auto')
                    self.assertEqual(accel.preference(), 'cpu')
                    calls = self.ensure.call_args_list
                    expected = ['mobile', 'viclip'] + (['wemm'] if op == 'auto' else [])
                    self.assertEqual([c.args[0] for c in calls], expected)
                    self.assertTrue(all(c.args[1] is cancel for c in calls))
                    session, = {c.kwargs['session'] for c in calls}
                    self.assertTrue(session.startswith('cli-'))
                    self.start.assert_called_once_with()
                    if op == 'auto':
                        self.assertEqual(result['mode'], 'wemm')
                        self.assertEqual(self.select.call_args.args[1], 'wemm')
                        self.assertIs(self.select.call_args.args[3], cancel)
                        self.assertIsNone(self.select.call_args.args[4])
        self.secret.assert_not_called()

    def test_no_eligible_merge_and_compatible_api(self):
        self.assertEqual(prep.DEFAULTS['merge_encoder'], 'mobilenet')
        for fn in (self.original, prep._render_and_merge):
            self.assertEqual(inspect.signature(fn).parameters['merge_encoder'].default, 'mobilenet')
        self.command('preprocess', '--target-clips', '2')
        self.assertEqual(self.preprocess.call_args.kwargs['merge_encoder'], 'viclip')
        self.ensure.assert_not_called()
        self.start.assert_not_called()
        self.command('auto', '--target-clips', '2')
        self.assertEqual([c.args[0] for c in self.ensure.call_args_list], ['wemm'])

    def test_explicit_mobile_and_local_device(self):
        result = self.command('auto', '--wemm', '--device', 'cpu', '--merge-encoder', 'mobilenet')
        self.assertEqual((result['mode'], result['merge_encoder']), ('wemm', 'mobilenet'))
        options = self.preprocess.call_args.kwargs
        self.assertEqual(options['merge_encoder'], 'mobilenet')
        self.assertEqual(accel.selected(options['cancel_event']), 'cpu')
        self.assertEqual([c.args[0] for c in self.ensure.call_args_list], ['mobile', 'wemm'])

    def test_failed_default_wemm_never_selects_cloud(self):
        self.ensure.side_effect = lambda key, *a, **kw: 'WeMM 下载失败' if key == 'wemm' else None
        error = self.command('auto', success=False)['error']
        self.assertIn('WeMM 下载失败', error)
        self.assertIn('不会自动转云', error)
        self.select.assert_not_called()
        self.secret.assert_not_called()

    def test_cloud_options_are_not_consent(self):
        with patch.object(sys, 'stdin') as stdin, patch.object(config, 'set_provider') as switch:
            for flags in (['--provider', 'kimi'], ['--key-stdin'], ['--provider', 'bad', '--key-stdin']):
                self.assertIn('--allow-cloud', self.command('auto', *flags, success=False)['error'])
                self.assertIn('--wemm', self.command('auto', '--wemm', *flags, success=False)['error'])
            self.assertIn('未知云服务商', self.command('auto', '--allow-cloud', '--provider', 'bad',
                                                 '--key-stdin', success=False)['error'])
            for flags in (['--wemm', '--allow-cloud'], ['--merge-encoder', 'bad'], ['--allow-cl']):
                self.command('auto', *flags, success=False)
            stdin.readline.assert_not_called()
            switch.assert_not_called()
        self.probe.assert_not_called()
        self.secret.assert_not_called()
        self.select.assert_not_called()
        self.ensure.assert_not_called()
        self.start.assert_not_called()

    def test_explicit_cloud_has_no_download_session(self):
        self.secret.side_effect = None
        self.secret.return_value = 'test-only'
        with patch.object(sys, 'stdin', io.StringIO('test-only\n')), patch.dict(os.environ, VLM_BASE_URL=''):
            result = self.command('auto', '--allow-cloud', '--provider', 'kimi', '--key-stdin')
        self.assertEqual((result['mode'], result['merge_encoder']), ('cloud', 'viclip'))
        self.assertEqual(self.select.call_args.args[1], 'cloud')
        self.assertFalse(hasattr(self.select.call_args.args[3], 'ensure_model'))
        self.ensure.assert_not_called()
        self.start.assert_not_called()

    def test_no_download_or_cloud_on_invalid_offline_or_portable_input(self):
        with patch.object(self, 'video', self.root / 'absent.mp4'):
            self.command('auto', success=False)
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1'):
            self.assertEqual(self.command('preprocess')['merge_encoder'], 'mobilenet')
            self.assertIn('便携', self.command('auto', success=False)['error'])
            self.assertIn('便携', self.command('preprocess', '--merge-encoder', 'viclip', success=False)['error'])
        with patch.object(sys, 'platform', 'win32'), patch.dict(os.environ, HIGHLIGHT_OFFLINE='1'):
            self.issue.return_value = '缺少 WeMM 运行库'
            self.assertIn('运行库', self.command('auto', success=False)['error'])
        self.ensure.assert_not_called()
        self.start.assert_not_called()
        self.secret.assert_not_called()
        self.select.assert_not_called()
