"""真实 Gradio 事件、页面回填和磁盘往返；不启动服务、访问供应商或检测设备。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from importlib import util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class Preferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HF_HUB_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(root, 'gradio'))))
        from highlight_agent.agent import config, acceleration
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        cls.ui = cls.editor()

    @staticmethod
    def editor():
        spec = util.spec_from_file_location('highlight_agent._preferences_test', util.find_spec('highlight_agent.app').origin)
        ui = util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: ui}):
            spec.loader.exec_module(ui)
        return ui

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / '.ui_settings.json'
        self.enterContext(patch.object(self.ui, '_SETTINGS_FILE', self.path))
        self.enterContext(patch.object(self.ui.config, 'ROOT_DIR', str(self.root)))
        self.events = {f.name: f for f in self.ui.app.fns.values()}
        self.load = self.events['_restore_route']
        self.values = dict(scene_th=.25, smart_th=.75, min_clip_d=3.5, max_clip_d=35,
                           use_black=False, black_th=.23, use_freeze=False, freeze_d=4.,
                           use_blur=False, blur_th=.27, use_motion=True, motion_sensitivity=0,
                           repeat_strength=.6, merge_threshold=0, merge_encoder='viclip',
                           p_strategy='motion_cut', prep_target_clips=12)

    def listener(self, control, action='input'):
        event, = [f for f in self.ui.app.fns.values() if (control._id, action) in f.targets]
        return event

    def test_edit_end_only_raw_integers_and_confirmed_history(self):
        ui = self.ui
        self.assertFalse(hasattr(ui, 'undo_limit_apply'))
        self.assertNotIn('undo_limit_apply', [getattr(c, 'elem_id', '') for c in ui.app.blocks.values()])
        self.assertEqual((ui.undo_limit.elem_id, ui.undo_limit_value.elem_id), ('undo_limit', 'undo_limit_value'))
        event = self.listener(ui.undo_limit, 'blur')
        self.assertIs(event, self.listener(ui.undo_limit, 'submit'))
        self.assertEqual({a for f in ui.app.fns.values() for c, a in f.targets if c == ui.undo_limit._id},
                         {'blur', 'submit'})
        self.assertFalse(event.preprocess)
        self.assertTrue(event.queue)
        self.assertEqual(event.trigger_mode, 'always_last')
        self.assertEqual(event.outputs, [ui.undo_limit_value])
        view = self.load.fn()
        current = view[ui.undo_preference]
        self.assertEqual(view[ui.undo_limit_value], '20')
        with patch.object(ui.gr, 'Warning') as warn:
            self.assertEqual(event.fn(20, current), ui.gr.skip())
            self.assertFalse(self.path.exists())
            for n in (100, 1, 42.):
                self.assertEqual(event.fn(n, current), str(int(n)))
                self.assertEqual(ui._load_settings(), {'undo_limit': int(n)})
                self.assertIs(type(ui._load_settings()['undo_limit']), int)
                self.assertEqual(event.fn(n, current), ui.gr.skip())
            warn.assert_not_called()
            for n in (True, False, '', '15', None, 1.5, .999, 0, -1, 101, float('nan'), float('inf')):
                warn.reset_mock()
                self.assertEqual(event.fn(n, current), ui.gr.skip())
                warn.assert_called_once()
                self.assertEqual(current, {'confirmed': 42})
                self.assertEqual(self.load.fn()[ui.undo_limit_value], '42')
            # 别的标签页刚保存了 77，本页只聚焦再移开，不应该写回旧值 42。
            self.assertTrue(ui._save_settings({'undo_limit': 77}))
            self.assertEqual(event.fn(42, current), ui.gr.skip())
            self.assertEqual(ui._load_settings()['undo_limit'], 77)

    def test_write_failure_or_bad_json_never_acknowledges_or_overwrites(self):
        ui = self.ui
        event = self.listener(ui.undo_limit, 'submit')
        self.assertTrue(ui._save_settings({'undo_limit': 33, 'z': '保留其他字段'}))
        previous = self.path.read_bytes()
        current = self.load.fn()[ui.undo_preference]
        with patch.object(os, 'replace', side_effect=PermissionError('private-path')), patch.object(ui.gr, 'Warning') as warning:
            self.assertEqual(event.fn(3, current), ui.gr.skip())
            self.assertEqual(current, {'confirmed': 33})
            warning.assert_called_once()
            self.assertNotIn('private-path', str(warning.call_args))
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertFalse(list(self.root.glob('*.tmp')))
        self.assertEqual(event.fn(3, current), '3')
        self.assertEqual(ui._load_settings()['z'], '保留其他字段')
        for raw in (b'[]', b'{"a":', b'\xff', b'{"x":NaN}'):
            with self.subTest(raw=raw), patch.object(ui.gr, 'Warning') as warning:
                self.path.write_bytes(raw)
                self.assertEqual(event.fn(5, current), ui.gr.skip())
                self.assertEqual(current, {'confirmed': 3})
                self.assertEqual(self.path.read_bytes(), raw)
                self.assertFalse(list(self.root.glob('*.tmp')))
                warning.assert_called_once()

    def assert_restored(self, ui, expected):
        updates = ui._restore_route()
        for key, value in expected.items():
            control = getattr(ui, key)
            self.assertEqual(updates[control]['value'], value, key)
            if isinstance(value, bool):
                self.assertIs(updates[control]['value'], value)
        strategy = expected['p_strategy']
        self.assertEqual(updates[ui.prep_scene_group]['visible'], strategy == 'scene_cut')
        self.assertEqual(updates[ui.prep_smart_group]['visible'], strategy == 'smart_cut')
        self.assertTrue(updates[ui.prep_len_group]['visible'])
        self.assertEqual(updates[ui.prep_desc]['value'], ui._prep_initial_state(strategy)['description'])
        self.assertEqual(updates[ui.merge_threshold]['interactive'], expected['prep_target_clips'] == 0)

    def test_every_prep_setting_roundtrips_across_load_and_new_editor(self):
        ui = self.ui
        for key, value in self.values.items():
            control = getattr(ui, key)
            self.assertEqual(control.elem_id, 'target_clips' if key == 'prep_target_clips' else key)
            event = self.listener(control)
            self.assertTrue(event.queue)
            self.assertEqual(event.concurrency_limit, 1)
            self.assertEqual(event.trigger_mode, 'always_last')
            self.assertFalse(any((control._id, 'change') in fn.targets for fn in ui.app.fns.values()))
            if key == 'merge_threshold':
                self.assertEqual(event.inputs, [ui.merge_encoder, ui.merge_threshold])
                event.fn(self.values['merge_encoder'], value)
            else:
                event.fn(value)
        self.assertEqual(ui._load_settings(), dict(self.values, merge_thresholds={'viclip': 0, 'mobilenet': .991}))
        self.assert_restored(ui, self.values)
        # 重建整个 Blocks，不能只在当前已创建的组件上看起来正确。
        reopened = self.editor()
        self.assert_restored(reopened, self.values)
        self.assertEqual(reopened.max_clip_d.value, 0)  # 滑杆复位基准不是上次保存值。
        for strategy in ('scene_cut', 'smart_cut', 'keyframe_cut', 'motion_cut'):
            self.listener(ui.p_strategy).fn(strategy)
            self.listener(ui.prep_target_clips).fn(0)
            self.assert_restored(ui, dict(self.values, p_strategy=strategy, prep_target_clips=0))
        self.assertIsNone(ui._UI_SETTINGS.get('p_strategy'))

    def test_merge_switch_legacy_reload_and_new_editor(self):
        from gradio.state_holder import SessionState
        ui = self.ui
        saved = dict(self.values, merge_encoder='none')
        self.path.write_text(json.dumps(saved), encoding='utf-8')  # Actual legacy record, no per-mode keys.
        old = self.editor()
        self.assertFalse(old.merge_enabled.value)
        self.assertFalse(old.merge_options.visible)
        self.assertFalse(old.min_clip_d.interactive)
        self.assertEqual(old.merge_encoder.value, old._MERGE_ENCODER_DEFAULT)
        self.assertEqual(ui._load_settings(), saved)
        switch = self.listener(ui.merge_enabled)
        encoder = self.listener(ui.merge_encoder)
        self.assertEqual(switch.trigger_mode, 'always_last')
        self.assertEqual(switch.concurrency_limit, 1)
        self.assertTrue(switch.queue)

        async def roundtrip():
            state = SessionState(ui.app)
            async def invoke(event, *values):
                result = await ui.app.process_api(event, list(values), state=state)
                return dict(zip(event.outputs, result['data'], strict=True))
            initial = await invoke(self.load)
            self.assertIs(initial[ui.merge_enabled]['value'], False)
            self.assertEqual(initial[ui.merge_encoder]['value'], ui._MERGE_ENCODER_DEFAULT)
            await invoke(switch, True, ui._MERGE_ENCODER_DEFAULT)
            self.assertEqual((await invoke(encoder, 'mobilenet'))[ui.merge_threshold]['value'], .991)
            self.assertEqual((await invoke(encoder, 'viclip'))[ui.merge_threshold]['value'], 0)
            await invoke(encoder, 'mobilenet')
            await invoke(self.listener(ui.merge_threshold), 'mobilenet', 0)
            for enabled in (False, True, False):
                changed = await invoke(switch, enabled, 'mobilenet')
                self.assertIs(changed[ui.merge_options]['visible'], enabled)
                self.assertIs(changed[ui.merge_minimum]['visible'], enabled)
                self.assertIs(changed[ui.min_clip_d]['interactive'], enabled)
                self.assertNotIn('value', changed[ui.min_clip_d])
                restored = await invoke(self.load)
                self.assertIs(restored[ui.merge_enabled]['value'], enabled)
                self.assertEqual(restored[ui.merge_encoder]['value'], 'mobilenet')
                self.assertEqual(restored[ui.merge_threshold]['value'], 0)
                self.assertIs(restored[ui.merge_threshold]['interactive'], False)
                self.assertEqual(restored[ui.prep_target_clips]['value'], 12)
                self.assertEqual(restored[ui.min_clip_d]['value'], 3.5)
        asyncio.run(roundtrip())
        reopened = self.editor()
        self.assertFalse(reopened.merge_enabled.value)
        self.assertFalse(reopened.merge_options.visible)
        self.assertEqual(reopened.merge_encoder.value, 'mobilenet')
        self.assert_restored(reopened, dict(self.values, merge_enabled=False, merge_encoder='mobilenet'))
        for enabled, choice in [(1, 'viclip'), ('false', 'viclip'), (True, 'none'), (True, [])]:
            switch.fn(enabled, choice)
        self.assertEqual(ui._load_settings(), dict(self.values, merge_enabled=False, merge_encoder='mobilenet',
                                                    merge_thresholds={'viclip': 0, 'mobilenet': 0}))

    def test_slider_reset_and_fast_edits_leave_last_value(self):
        ui = self.ui
        controls = [c for c in ui.prep_inputs if isinstance(c, ui.gr.Slider)] + [ui.target_clips, ui.target_duration]
        for slider in controls:
            event = self.listener(slider)
            self.assertIs(event, self.listener(slider, 'release'))
            event.fn(slider.maximum)
            self.listener(slider, 'release').fn(slider.value)
            self.assertEqual(self.load.fn()[slider]['value'], slider.value, slider.elem_id)
        def fast(key):
            event = self.listener(getattr(ui, key))
            for value in ([True, False] * 5 if key.startswith('use_') else [5, 10, 20, 0]):
                event.fn(value)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fast, ('use_freeze', 'use_motion', 'max_clip_d')))
        saved = ui._load_settings()
        self.assertIs(saved['use_freeze'], False)
        self.assertIs(saved['use_motion'], False)
        self.assertEqual(saved['max_clip_d'], 0)
        self.assertFalse(list(self.root.glob('*.tmp')))

    def test_invalid_inputs_do_not_save_a_default_in_place_of_a_valid_choice(self):
        ui = self.ui
        ui._save_settings(self.values)
        for key, invalid in [('scene_th', 0.), ('smart_th', 2), ('min_clip_d', -.5), ('max_clip_d', 61),
                             ('use_motion', 'false'), ('use_blur', 1), ('use_freeze', None), ('use_black', []),
                             ('merge_threshold', -1), ('repeat_strength', float('nan')), ('motion_sensitivity', False),
                             ('merge_encoder', 'bad'), ('prep_target_clips', 4.2), ('p_strategy', 'bad')]:
            fn = self.listener(getattr(ui, key)).fn
            if key == 'merge_threshold':
                fn('viclip', invalid)
            else:
                fn(invalid)
        self.assertEqual(ui._load_settings(), dict(self.values, merge_thresholds={'viclip': 0, 'mobilenet': .991}))
        raw = json.dumps(dict(scene_th='bad', use_motion='yes', max_clip_d=999, undo_limit=True))
        self.path.write_text(raw, encoding='utf-8')
        output = self.load.fn()
        self.assertEqual(output[ui.scene_th]['value'], .7)
        self.assertIs(output[ui.use_motion]['value'], False)
        self.assertEqual(output[ui.max_clip_d]['value'], 0)
        self.assertEqual(output[ui.undo_limit_value], '20')
        self.assertEqual(self.path.read_text('utf-8'), raw)

    def test_one_snapshot_including_assessment_without_writes_or_cloud_side_effects(self):
        ui = self.ui
        saved = dict(self.values, auto=True, route='f', wemm_batch=False, overwrite_track=True,
                     undo_limit=48, assess_mode='cloud', assess_provider='kimi', assess_model_kimi='test-model')
        with patch.object(ui, '_load_settings', return_value=saved) as read, patch.object(ui, '_save_settings') as write, \
                patch.object(ui.config, 'set_provider') as switch, patch.object(ui, 'fetch_models') as fetch, \
                patch.object(ui.config, 'get_api_key') as secret, patch.object(ui, '_write_env') as store:
            updates = self.load.fn()
            read.assert_called_once_with()
            for mock in (write, switch, fetch, secret, store):
                mock.assert_not_called()
        self.assertEqual(set(updates), set(self.load.outputs))
        self.assertEqual(len(updates), len(self.load.outputs))
        self.assertEqual(updates[ui.route_mode], ('本地小模型', False))
        self.assertIs(updates[ui.wemm_batch]['value'], False)
        self.assertTrue(all(updates[c]['value'] is True for c in ui.overwrite_controls))
        self.assertEqual(updates[ui.undo_limit_value], '48')
        self.assertEqual(updates[ui.assess_mode]['value'], 'cloud')
        self.assertEqual(updates[ui.assess_model]['value'], 'test-model')
        self.assertEqual(updates[ui.assess_model_owner], 'kimi')
        self.assertFalse(updates[ui.api_key_in].get('value'))
        self.assertEqual(self.listener(ui.api_key_in, 'submit').targets, [(ui.api_key_in._id, 'submit')])

    def test_nonsecret_choices_and_mirrored_overwrite_keep_their_own_values(self):
        ui = self.ui
        with patch.object(ui.config, 'set_provider') as switch, patch.object(ui, 'fetch_models') as fetch, \
                patch.object(ui, '_write_env') as store:
            self.events['_select_route'].fn('f', ('本地小模型', False))
            self.listener(ui.wemm_batch).fn(False)
            self.events['_select_local_model'].fn(ui.WEMM)
            self.listener(ui.auto_clips).fn(True)
            self.listener(ui.auto_duration).fn(False)
            self.listener(ui.assess_mode).fn('cloud')
            self.listener(ui.assess_provider).fn('kimi')
            self.listener(ui.assess_model).fn('selected', 'kimi', 'kimi')
            self.listener(ui.assess_model).fn('stale', 'kimi', 'openrouter')
            mirror = self.events['_save_overwrite_track'].fn
            seq = mirror('[4, true]', 0)
            self.assertEqual(mirror('[3, false]', seq), 4)
            view = self.load.fn()
            for action in (switch, fetch, store):
                action.assert_not_called()
        self.assertEqual(view[ui.assess_model]['value'], 'selected')
        self.assertNotIn('auto', ui._load_settings())
        self.assertIs(view[ui.auto_clips]['value'], True)
        self.assertIs(view[ui.auto_duration]['value'], False)
        self.assertIs(view[ui.wemm_batch]['value'], False)
        self.assertTrue(all(view[c]['value'] is True for c in ui.overwrite_controls))
        self.assertEqual(set(ui._load_settings()), {'wemm_batch', 'auto_clips', 'auto_duration',
                                                   'local_model', 'assess_provider', 'assess_mode',
                                                   'assess_model_kimi', 'overwrite_track'})

    def test_gradio_postprocess_and_confirmed_mailbox(self):
        from gradio.state_holder import SessionState
        ui = self.ui
        ui._save_settings(dict(self.values, undo_limit=52))
        async def roundtrip():
            state = SessionState(ui.app)
            out = await ui.app.process_api(self.load, [], state=state)
            data = dict(zip(self.load.outputs, out['data'], strict=True))
            self.assertEqual(data[ui.undo_limit_value], '52')
            self.assertIs(data[ui.use_freeze]['value'], False)
            self.assertEqual(data[ui.min_clip_d]['value'], 3.5)
            self.assertEqual(data[ui.p_strategy]['value'], 'motion_cut')
            self.assertEqual(data[ui.motion_sensitivity]['value'], 0)
            save = self.listener(ui.undo_limit, 'blur')
            out = await ui.app.process_api(save, [80, None], state=state)
            self.assertEqual(out['data'], ['80'])
            self.assertEqual(state[ui.undo_preference._id]['confirmed'], 80)
            with patch.object(ui.gr, 'Warning') as warn:
                out = await ui.app.process_api(save, [1.2, None], state=state)
                self.assertEqual(out['data'], [ui.gr.skip()])
                warn.assert_called_once()
            self.assertEqual(ui._load_settings()['undo_limit'], 80)
        asyncio.run(roundtrip())


if __name__ == '__main__':
    unittest.main()