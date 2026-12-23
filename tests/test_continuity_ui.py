"""真实设置回调与任务快照；隔离配置，不启动服务、设备或模型。"""
import asyncio
from importlib import util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class ContinuityUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HF_HUB_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(root, 'gradio'))))
        from highlight_agent.agent import acceleration, config
        enter(patch.object(config, 'ROOT_DIR', root))
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('不检测硬件')))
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
        spec = util.spec_from_file_location('highlight_agent._continuity_test', util.find_spec('highlight_agent.app').origin)
        ui = util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: ui}):
            spec.loader.exec_module(ui)
        return ui

    def setUp(self):
        ui = self.ui
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ui.config, 'ROOT_DIR', str(self.root)))
        self.enterContext(patch.object(ui, '_SETTINGS_FILE', self.root / '.ui_settings.json'))
        self.enterContext(patch.object(ui, 'RUNS_DIR', str(self.root)))
        self.box = ui.merge_continuity
        self.save, = [f for f in ui.app.fns.values() if (self.box._id, 'input') in f.targets]

    def test_single_opt_in_and_roundtrip(self):
        ui, box = self.ui, self.box
        self.assertEqual([c for c in ui.app.blocks.values() if getattr(c, 'elem_id', '') == 'merge_continuity'], [box])
        self.assertEqual(box.label, '复核运动剪点')
        self.assertIsNone(box.info)
        self.assertIs(box.value, False)
        self.assertTrue(box.interactive)
        parent = box.parent
        while parent and parent is not ui.merge_options:
            parent = parent.parent
        self.assertIs(parent, ui.merge_options)
        self.assertNotIn(box, self.events['run_agent'].inputs)
        self.assertEqual(self.events['_restore_route'].outputs.count(box), 1)
        self.assertIs(ui._restore_route()[box]['value'], False)
        self.assertEqual(ui._load_settings(), {})
        self.assertFalse(self.save.preprocess)
        for bad in (1, 0, None, 'true', [], {}):
            self.assertTrue(ui._save_settings({'merge_continuity': bad}))
            self.assertIs(ui._restore_route()[box]['value'], False)
        self.save.fn(True)
        self.save.fn('false')
        self.assertIs(ui._load_settings()['merge_continuity'], True)
        self.events['_select_prep_target'].fn(4)
        reopened = self.editor()
        self.assertIs(reopened.merge_continuity.value, True)
        self.assertFalse(reopened.merge_continuity.interactive)
        self.save.fn(False)
        self.assertIs(ui._load_settings()['merge_continuity'], False)
        self.assertIs(ui._restore_route()[box]['value'], False)

    def test_target_and_merge_switches_keep_choice(self):
        ui = self.ui
        self.save.fn(True)
        target = self.events['_select_prep_target']
        update, = [f for f in ui.app.fns.values() if f.outputs == [self.box]]
        self.assertEqual(update.trigger_after, target._id)
        for count in (5, 0, 9999, 0):
            target.fn(count)
            changed = update.fn(count)
            self.assertNotIn('value', changed)
            self.assertIs(changed['interactive'], count == 0)
            for enabled in (False, True):
                self.events['_select_merge_enabled'].fn(enabled, ui.merge_encoder.value)
                view = ui._restore_route()
                self.assertIs(view[ui.merge_options]['visible'], enabled)
                self.assertIs(view[self.box]['interactive'], count == 0)
                self.assertIs(view[self.box]['value'], True)

    def _preprocess_options(self, encoder, enabled=True, count=0, threshold=.93, *, change_after_start=None):
        ui, click = self.ui, self.events['run_preprocess']
        video = str(self.root / 'input.mp4')
        task = dict(id='task', active_track=1, video_path=video, tracks=[dict(id=1, kind='source', clips=[])])
        state = dict(active_task='task', tasks=[task])
        values = {ui.video: video, ui.tl_state: state, ui.p_strategy: 'scene_cut', ui.merge_threshold: threshold,
                  ui.merge_enabled: enabled, ui.merge_encoder: encoder, ui.prep_target_clips: count}
        with patch.object(ui.accel, 'bind'), patch.object(ui.device_ui, 'check_device'), \
                patch.object(ui, 'preprocess_video', side_effect=InterruptedError) as prep:
            stream = click.fn(*(values.get(c, c.value) for c in click.inputs), Mock())
            next(stream)
            if change_after_start is not None:
                self.save.fn(change_after_start)
            list(stream)
            prep.assert_called_once()
        options = prep.call_args.kwargs
        self.assertEqual(options['merge_encoder'], encoder if enabled else 'none')
        self.assertEqual(options['target_clips'], count)
        self.assertEqual(options['merge_threshold'], threshold)
        return options

    def test_threshold_endpoints_keep_original_call(self):
        self.save.fn(True)
        for encoder in ('mobilenet', 'viclip'):
            for threshold in (0, .93, 1):
                with self.subTest(encoder=encoder, threshold=threshold):
                    options = self._preprocess_options(encoder, threshold=threshold)
                    if threshold == .93:
                        self.assertIs(options['merge_continuity'], True)
                    else:
                        self.assertNotIn('merge_continuity', options)

    def test_only_saved_true_in_threshold_mode_is_frozen_before_first_yield(self):
        for saved, enabled, encoder, count, active in (
                (None, True, 'mobilenet', 0, False), (False, True, 'viclip', 0, False),
                ('true', True, 'viclip', 0, False), (1, True, 'mobilenet', 0, False),
                (True, False, 'viclip', 0, False), (True, True, 'none', 0, False),
                (True, True, 'viclip', 2, False), (True, True, 'mobilenet', 0, True),
                (True, True, 'viclip', 0, True)):
            with self.subTest(saved=saved, enabled=enabled, encoder=encoder, count=count):
                if type(saved) is bool:
                    self.save.fn(saved)
                elif saved is not None:
                    self.assertTrue(self.ui._save_settings({'merge_continuity': saved}))
                options = self._preprocess_options(encoder, enabled, count, change_after_start=not active)
                if active:
                    self.assertIs(options['merge_continuity'], True)
                else:
                    self.assertNotIn('merge_continuity', options)
