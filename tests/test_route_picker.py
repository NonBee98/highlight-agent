"""高级处理：真实 Gradio 绑定、回填及页面脚本，不启动服务或模型。"""
import asyncio
from importlib import util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class RoutePicker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_OFFLINE='1',
                         HF_HUB_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False',
                         GRADIO_TEMP_DIR=str(Path(root, 'gradio'))))
        from highlight_agent.agent import acceleration, config
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('禁止读取密钥')))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        cls.ui = cls.editor()
        cls.events = {f.name: f for f in cls.ui.app.fns.values()}

    @staticmethod
    def editor():
        spec = util.spec_from_file_location('highlight_agent._picker_test', util.find_spec('highlight_agent.app').origin)
        ui = util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: ui}):
            spec.loader.exec_module(ui)
        return ui

    def setUp(self):
        ui = self.ui
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(ui.config, 'ROOT_DIR', root))
        self.enterContext(patch.object(ui, '_SETTINGS_FILE', Path(root, '.ui_settings.json')))
        for obj, name in ((ui, 'fetch_models'), (ui, '_write_env'), (ui.config, 'set_provider')):
            self.enterContext(patch.object(obj, name, side_effect=AssertionError(name)))

    def test_picker_defaults_and_bindings(self):
        ui = self.ui
        radio, select = ui.advanced_mode, self.events['_select_route']
        self.assertIsInstance(radio, ui.gr.Radio)
        self.assertEqual((radio.elem_id, radio.label, radio.elem_classes),
                         ('advanced_mode', '处理方式', ui.assess_mode.elem_classes))
        self.assertEqual(radio.choices, [('本地小模型', '本地小模型'), ('云端', 'LLM Agent')])
        self.assertEqual(radio.choices, ui.route.choices)
        self.assertEqual((radio.value, ui.route.value, ui.local_model.value), ('本地小模型', '本地小模型', ui.WEMM))
        self.assertLess(radio._id, ui.provider._id)
        self.assertLess(ui.model_refresh._id, ui.advanced_overwrite_track._id)
        self.assertEqual(select.inputs, [ui.route, ui.route_mode])
        self.assertEqual(set(select.targets), {(c._id, 'input') for c in (ui.route, radio)})
        self.assertEqual(self.events['run_agent'].inputs,
                         [ui.video, ui.route, ui.interval, ui.target_clips, ui.target_duration,
                          ui.prep_state, ui.tl_state, ui.local_model, ui.auto_clips, ui.auto_duration,
                          ui.provider, ui.model_sel, ui.advanced_overwrite_track, ui.wemm_batch, ui.wemm_selection])
        self.assertTrue({ui.route, radio}.isdisjoint(select.outputs))
        listeners = [f for f in ui.app.fns.values() if (radio._id, 'input') in f.targets]
        self.assertTrue(all(f.api_visibility == 'private' or f is select for f in listeners))
        self.assertFalse(any(ui.api_key_in in f.inputs or ui.provider in f.inputs for f in listeners))
        warm, = [f for f in listeners if ui.tl_state in f.inputs]
        self.assertEqual(warm.concurrency_id, self.events['_warm_route'].concurrency_id)
        with patch.object(ui, '_warm_route') as prefetch:
            warm.fn(radio.value, ui.WEMM, None)
            prefetch.assert_called_once_with(radio.value, ui.WEMM, None)
        self.assertFalse(ui._load_settings())

    def test_legacy_cloud_aliases_share_one_choice_without_rewriting_settings(self):
        ui = self.ui
        for old in ('d', 'D', 'LLM Agent', '云端 · LLM Agent', '云端 · 智能选片',
                    'e', 'E', '运动增强 Agent', '云端 · 运动增强 Agent', '云端 · 运动增强', '云端'):
            with self.subTest(old=old):
                saved = dict(route=old, auto=False, local_model=ui.WEMM, wemm_batch=False,
                             target_clips=1, target_duration=17, auto_clips=False, auto_duration=True)
                self.assertTrue(ui._save_settings(saved))
                view = ui._restore_route()
                for picker in ui.route, ui.advanced_mode:
                    self.assertEqual(view[picker]['value'], 'LLM Agent')
                self.assertTrue(view[ui.cloud_shown])
                self.assertEqual(view[ui.route_mode], ('LLM Agent', False))
                self.assertEqual(ui._load_settings(), saved)
                self.assertTrue(ui._cloud_route(old))
        for invalid in ('B', 'C', 'unknown', None, []):
            self.assertIsNone(ui._saved_route({'route': invalid})['label'])

    def test_roundtrip_visibility_and_restart(self):
        from gradio.state_holder import SessionState
        ui = self.ui
        load, select = self.events['_restore_route'], self.events['_select_route']
        ui._save_settings(dict(route='E', auto=True, overwrite_track=True, wemm_batch=False))

        async def exercise():
            state = SessionState(ui.app)
            async def call(event, args):
                result = await ui.app.process_api(event, args, state=state)
                return dict(zip(event.outputs, result['data'], strict=True))
            restored = await call(load, [])
            for c in (ui.advanced_mode, ui.route):
                self.assertEqual(restored[c]['value'], 'LLM Agent')
                self.assertTrue(restored[c]['interactive'])
            self.assertEqual(state[ui.route_mode._id], ('LLM Agent', False))
            self.assertEqual(ui._load_settings()['route'], 'E')  # 只读迁移，不覆盖旧版路线。
            self.assertTrue(restored[ui.d_box]['visible'])
            for label, cloud in [('本地小模型', False), ('LLM Agent', True), ('LLM Agent', True)]:
                view = await call(select, [label, None])
                self.assertEqual(state[ui.route_mode._id], (label, False))
                self.assertTrue(view[ui.d_box]['visible'])
                for c in (ui.provider, ui.model_row, ui.api_key_in):
                    self.assertIs(view[c]['visible'], cloud)
                for c in (ui.local_model, ui.wemm_batch):
                    self.assertIs(view[c]['visible'], not cloud)
                for c in (ui.provider, ui.wemm_batch):
                    self.assertNotIn('value', view[c])
                if not cloud:
                    self.assertEqual(view[ui.api_key_in]['value'], '')
                self.assertEqual(view[ui.route_summary]['value'], ui._route_state(label)['summary'])
        asyncio.run(exercise())
        self.assertEqual(ui._load_settings(), dict(route='LLM Agent', auto=True, overwrite_track=True, wemm_batch=False))
        new = self.editor()
        self.assertEqual((new.advanced_mode.value, new.route.value), ('LLM Agent', 'LLM Agent'))
        self.assertTrue(new.provider.visible)
        self.assertFalse(hasattr(new, 'auto'))
        self.assertEqual(new.route_mode.value, ('LLM Agent', False))

    def test_independent_goals_after_page_load_and_restart(self):
        from gradio.state_holder import SessionState
        ui = self.ui
        ui._save_settings(dict(route='E', target_clips=7, target_duration=19, auto_clips=False))

        async def exercise():
            state = SessionState(ui.app)
            async def call(event, *args):
                result = await ui.app.process_api(event, list(args), state=state)
                return dict(zip(event.outputs, result['data'], strict=True))
            async def edit(control, value):
                event, = [f for f in ui.app.fns.values() if (control._id, 'input') in f.targets]
                return await call(event, value)
            view = await call(self.events['_restore_route'])
            self.assertTrue(view[ui.target_clips]['interactive'])
            self.assertFalse(view[ui.target_duration]['interactive'])
            await edit(ui.target_clips, 1)
            self.assertFalse((await edit(ui.auto_clips, True))[ui.target_clips]['interactive'])
            self.assertTrue((await edit(ui.auto_duration, False))[ui.target_duration]['interactive'])
            await edit(ui.target_duration, 23)
            await call(self.events['_select_route'], '本地小模型', None)
            await call(self.events['_select_route'], 'LLM Agent', None)
            view = await call(self.events['_restore_route'])
            self.assertNotIn('auto', ui._load_settings())
            self.assertTrue(view[ui.auto_clips]['value'])
            self.assertFalse(view[ui.auto_duration]['value'])
            self.assertEqual((view[ui.target_clips]['value'], view[ui.target_duration]['value']), (1, 23))

        asyncio.run(exercise())
        new = self.editor()
        self.assertEqual((new.target_clips.value, new.target_duration.value), (1, 23))
        self.assertFalse(new.target_clips.interactive)
        self.assertTrue(new.target_duration.interactive)

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_fast_switch_then_start_before_reply(self):
        from gradio.helpers import special_args
        ui, click = self.ui, self.events['run_agent']
        self.assertEqual(click.targets, [(ui.start_btn._id, 'click')])
        self.assertIs(click.inputs[1], ui.route)
        def mirror(control, peer):
            event, = [f for f in ui.app.fns.values() if f.inputs == [control] and peer in f.outputs]
            self.assertIsNone(event.fn)
            self.assertEqual(event.outputs, [peer, ui.api_key_in])
            return event.js
        release, = [f.js for f in ui.app.fns.values() if f.js and '__nleRouteMode?.release' in f.js]
        payload = [mirror(ui.advanced_mode, ui.route), mirror(ui.route, ui.advanced_mode),
                   self.events['_select_route'].js, release, click.js]
        script = r'''
        const [radio, left, save, release, start] = JSON.parse(require('fs').readFileSync(0, 'utf8'))
            .map(code => eval('(' + code + ')'));
        (async () => {
            const [local, cloud] = ['本地小模型', 'LLM Agent'];
            const initial = start(null, local);
            const first = left(cloud);
            const sent = await save(cloud, null, 'extra-output');
            const pending = save(cloud, null, 'extra-output');
            left(local); radio(cloud);
            const last = radio(local);
            const next = save(cloud, null, 'extra-output');
            const snapshot = start(null, cloud, 0, 4, 30, null, null, 'model', false, false, null, null, true, false);
            release(); const second = await pending;
            release(); const third = await next;
            release(); radio(cloud);
            process.stdout.write(JSON.stringify([initial, first, sent, last, second, third, snapshot, start(null, local)]));
        })();
        '''
        run = subprocess.run(['node', '-e', script], input=json.dumps(payload), capture_output=True,
                             timeout=10, encoding='utf-8', check=True)
        initial, first, sent, last, second, third, snapshot, cloud = json.loads(run.stdout)
        self.assertEqual(initial, [None, '本地小模型'])
        self.assertEqual(first, ['LLM Agent', ui.gr.skip()])
        self.assertEqual(sent, ['LLM Agent', None])
        self.assertEqual(last, ['本地小模型', ''])
        self.assertEqual(second, ['本地小模型', None])
        self.assertEqual(third, second)
        self.assertEqual(cloud[1], 'LLM Agent')
        args, *_ = special_args(click.fn, snapshot)
        with patch.object(ui, '_run_agent_impl', return_value=iter(())) as run_job:
            list(click.fn(*args))
        self.assertEqual(run_job.call_args.args[1:6], ('本地小模型', 0, 4, 30, False))
        self.assertTrue(run_job.call_args.kwargs['overwrite_track'])
        self.assertFalse(run_job.call_args.kwargs['wemm_batch'])
