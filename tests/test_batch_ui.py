"""真实 Gradio 绑定和点击快照；不启动服务、读取素材或调用模型。"""
import asyncio
from contextlib import nullcontext
from importlib import util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class BatchUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HF_HUB_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(home, 'gradio'))))
        from highlight_agent.agent import acceleration, config
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测硬件')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        cls.ui = cls.editor()
        cls.events = {event.name: event for event in cls.ui.app.fns.values()}

    @staticmethod
    def editor():
        spec = util.spec_from_file_location('highlight_agent._batch_test_app', util.find_spec('highlight_agent.app').origin)
        ui = util.module_from_spec(spec)
        sys.modules[spec.name] = ui
        try:
            spec.loader.exec_module(ui)
        finally:
            sys.modules.pop(spec.name)
        return ui

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(self.ui, 'RUNS_DIR', str(self.root)))
        self.enterContext(patch.object(self.ui, '_SETTINGS_FILE', self.root / '.ui_settings.json'))

    def test_one_advanced_control_only(self):
        ui, box = self.ui, self.ui.wemm_batch
        self.assertEqual([c for c in ui.app.blocks.values() if getattr(c, 'elem_id', '') == 'wemm_batch'], [box])
        self.assertEqual(box.label, '批量生成')
        self.assertIsNone(box.info)
        self.assertEqual(ui.route_details.label, '性能')
        self.assertFalse(ui.route_details.open)
        self.assertEqual(ui.local_model.choices, [(ui.WEMM, ui.WEMM)])
        self.assertIs(box.value, True)
        parent = box.parent
        while parent and getattr(parent, 'elem_id', '') != 'route_pop_wrap':
            parent = parent.parent
        self.assertIsNotNone(parent)
        self.assertEqual(self.events['_save_wemm_batch'].targets, [(box._id, 'input')])
        self.assertEqual(self.events['run_agent'].inputs[-3:], [ui.advanced_overwrite_track, box, ui.wemm_selection])
        for name in ('_select_route', '_restore_route'):
            self.assertEqual(self.events[name].outputs.count(box), 1)
        for name in ('run_preprocess', 'on_clip_assess', '_warm_route'):
            self.assertNotIn(box, self.events[name].inputs)
        with patch.dict(os.environ, HIGHLIGHT_SCENE_LAB='0'):
            self.assertFalse(hasattr(self.editor(), 'wemm_batch'))

    def test_local_performance_without_runtime_tutorial_at_start_and_restore(self):
        from highlight_agent.preprocessing import motion
        self.enterContext(patch.object(motion, '_UI_THREADS_CONFIGURED', False))
        for platform, flag, warm in (('win32', '1', True), ('win32', '0', False),
                                     ('linux', '0', True), ('darwin', '1', False)):
            with self.subTest(platform=platform, flag=flag), patch('cv2.setNumThreads'), \
                    patch.object(sys, 'platform', platform), patch.dict(os.environ, HIGHLIGHT_WIN_WARM=flag):
                ui = self.editor()
                self.assertIs(ui._warm_enabled(), warm)
                self.assertEqual(ui._route_state('f')['summary'], '')
                self.assertFalse(ui.route_summary.visible)
                self.assertFalse(ui.route_summary.value)
                self.assertFalse(hasattr(ui, 'route_desc'))
                restored = ui._restore_route()
                self.assertFalse(restored[ui.route_summary]['visible'])
                self.assertEqual(restored[ui.route_summary]['value'], '')
                for control in (ui.route_details, ui.wemm_batch):
                    self.assertTrue(control.visible)
                    self.assertTrue(restored[control]['visible'])

    def test_default_restore_switch_and_reopen(self):
        from highlight_agent.agent import config
        ui, box = self.ui, self.ui.wemm_batch
        load = self.events['_restore_route'].fn
        save = self.events['_save_wemm_batch'].fn
        self.assertIs(load()[box]['value'], True)
        for bad in (None, 0, 1, 'false', [], {}):
            self.assertTrue(ui._save_settings({'wemm_batch': bad}))
            self.assertIs(load()[box]['value'], True)
        save(False)
        save(None)
        self.assertEqual(ui._load_settings(), {'wemm_batch': False})
        self.assertIs(load()[box]['value'], False)
        self.assertTrue(load()[box]['interactive'])
        previous = load()[ui.route_mode]
        for route in ('d', 'e', 'f'):
            updates = self.events['_select_route'].fn(route, previous)
            self.assertIs(updates[box]['visible'], route == 'f')
            self.assertIs(updates[ui.route_details]['visible'], route == 'f')
            self.assertNotIn('value', updates[box])
            previous = updates[ui.route_mode]
            self.assertIs(load()[box]['value'], False)
        with patch.object(config, 'ROOT_DIR', str(self.root)):
            reopened = self.editor()
            self.assertIs(reopened.wemm_batch.value, False)
            self.assertIs(reopened._restore_route()[reopened.wemm_batch]['value'], False)
        save(True)
        self.assertIs(ui._load_settings()['wemm_batch'], True)

    def test_selection_only_saved_on_explicit_local_choice(self):
        ui, control = self.ui, self.ui.wemm_selection
        self.assertEqual(control.choices, [('原版', 'original'), ('扩展版', 'extended')])
        self.assertEqual(control.value, 'original')
        save = self.events['_save_wemm_selection']
        self.assertEqual(save.targets, [(control._id, 'input')])
        self.assertEqual(save.api_visibility, 'private')
        for name in ('run_preprocess', 'on_clip_assess', '_warm_route'):
            self.assertNotIn(control, self.events[name].inputs)
        for bad in (None, True, 1, '扩展版', 'EXTENDED', [], {}):
            ui._save_settings({'wemm_selection': bad})
            self.assertEqual(ui._restore_route()[control]['value'], 'original')
        save.fn('extended')
        save.fn(True)
        self.assertEqual(ui._load_settings(), {'wemm_selection': 'extended'})
        previous = ui._restore_route()[ui.route_mode]
        for route in ('d', 'e', 'f'):
            updates = self.events['_select_route'].fn(route, previous)
            self.assertIs(updates[control]['visible'], route == 'f')
            self.assertNotIn('value', updates[control])
            previous = updates[ui.route_mode]
            self.assertEqual(ui._restore_route()[control]['value'], 'extended')
        with patch.object(ui, '_run_agent_impl', return_value=iter(())) as job:
            list(ui.run_agent(None, 'f', 0, 4, 30, False, None))
            self.assertEqual(job.call_args.kwargs['wemm_selection'], 'original')
            job.reset_mock()
            self.assertIn('版本', next(ui.run_agent(None, 'f', 0, 4, 30, False, None, wemm_selection='x'))['log'])
            job.assert_not_called()
        save.fn('original')
        self.assertEqual(ui._restore_route()[control]['value'], 'original')

    def test_old_gradio_payload_ignores_saved_extended_preference(self):
        from gradio.state_holder import SessionState
        ui, click = self.ui, self.events['run_agent']
        self.events['_save_wemm_selection'].fn('extended')
        inputs = [None if c.stateful else c.value for c in click.inputs[:-1]]

        async def legacy_call():
            session = SessionState(ui.app)
            frame = await ui.app.process_api(click, inputs, state=session)
            while frame['is_generating']:
                frame = await ui.app.process_api(click, inputs, state=session, iterator=frame['iterator'])

        with patch.object(ui, '_run_agent_impl', return_value=iter(())) as job:
            asyncio.run(legacy_call())
            job.assert_called_once()
            self.assertEqual(job.call_args.kwargs['wemm_selection'], 'original')

    def test_click_freezes_batch_for_cold_and_warm_but_not_cloud(self):
        from gradio.helpers import special_args
        from highlight_agent.advanced import scene_backend
        from highlight_agent.agent import wemm_runtime
        ui, click = self.ui, self.events['run_agent']
        marker = self.root / 'identity'
        marker.touch()
        video = str(marker)
        clip = dict(idx=1, start=0, end=2, physical=dict(blur='低', motion='中', shake='低'))
        prep = dict(video=video, stamp=ui.scene_ui._stamp(video), task_id='task1', track_id='t2', seams=(), clips=[clip])
        track = dict(id='t2', kind='edit', clips=ui.scene_ui.prep_edl(prep))
        task = dict(id='task1', video_path=video, duration=2, active_track='t2', tracks=[track], _scene_prep=prep)
        state = dict(active_task='task1', tasks=[task], _source={'video': video})
        client = Mock(spec=['ask', 'compare_pair'])
        with patch.object(ui.accel, '_default', 'auto'), patch.object(ui, 'native_ai_issue', return_value=None), \
                patch.object(ui.scene_ui, 'checked_edl', return_value=[]), \
                patch.object(wemm_runtime, 'warm_session') as session, \
                patch.object(scene_backend, 'analyze', return_value={'edl': [], 'warnings': []}) as analyze:
            for route, warm in (('f', False), ('f', True), ('d', True), ('e', True)):
                for value in (False, True):
                    session.reset_mock()
                    session.return_value = nullcontext(client)
                    analyze.reset_mock()
                    inputs = {ui.video: video, ui.tl_state: state, ui.local_model: ui.WEMM, ui.route: route,
                              ui.advanced_overwrite_track: not value, ui.wemm_batch: value,
                              ui.wemm_selection: 'extended' if value else 'original'}
                    args, *_ = special_args(click.fn, [inputs.get(c, c.value) for c in click.inputs])
                    with patch.object(ui, '_WIN_WARM', warm), patch.object(ui, '_NATIVE_DESKTOP', True):
                        stream = click.fn(*args)
                        next(stream)
                        self.events['_save_wemm_batch'].fn(not value)
                        self.events['_save_wemm_selection'].fn('original' if value else 'extended')
                        list(stream)
                    analyze.assert_called_once()
                    options = analyze.call_args.kwargs
                    if route == 'f':
                        self.assertIs(options['wemm_batch'], value)
                        self.assertEqual(options['wemm_selection'], inputs[ui.wemm_selection])
                        self.assertIs(options.get('runtime'), client if warm else None)
                    else:
                        self.assertNotIn('wemm_batch', options)
                        self.assertNotIn('wemm_selection', options)
                        self.assertEqual(options['mode'], 'cloud')
                        session.assert_not_called()


if __name__ == '__main__':
    unittest.main()
