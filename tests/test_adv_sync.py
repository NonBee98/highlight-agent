"""离线重放场景选片，走真实按钮、作业队列、EDL 校验和目标筛选。"""
from importlib import util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class AdvancedSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_OFFLINE='1',
                         GRADIO_TEMP_DIR=str(Path(root, 'gradio')), GRADIO_ANALYTICS_ENABLED='False'))
        from highlight_agent.agent import acceleration, config
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('禁止读取密钥')))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        spec = util.spec_from_file_location('highlight_agent._adv_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.click = next(f for f in cls.ui.app.fns.values() if f.name == 'run_agent')

    def setUp(self):
        from highlight_agent.agent import scene_backend, scene_anchor
        ui, enter = self.ui, self.enterContext
        root = Path(enter(tempfile.TemporaryDirectory()))
        path = root / 'source.mp4'
        path.touch()
        self.video = str(path)
        enter(patch.object(ui, 'RUNS_DIR', str(root)))
        enter(patch.object(ui, '_SETTINGS_FILE', root / '.ui_settings.json'))
        enter(patch.object(ui, '_warm_enabled', return_value=False))
        enter(patch.object(ui, '_wemm_issue', return_value=None))
        enter(patch.object(ui, '_page_api_key', return_value=None))
        enter(patch.object(ui.accel, 'bind'))
        enter(patch.object(ui.device_ui, 'check_device'))
        enter(patch.object(ui.device_ui, 'usage', return_value=''))
        enter(patch.object(ui.scene_ui, 'measure_manual', side_effect=AssertionError('禁止解码')))
        physical = dict(blur='低', motion='高', shake='中')
        ids = (1, 2)
        clips = [dict(idx=i, start=a, end=b, physical=physical)
                 for i, a, b in ((1, 0, 12), (2, 12, 25))]
        prepared = dict(video=self.video, stamp=ui.scene_ui._stamp(path), task_id='task1',
                        track_id='t2', seams=(), clips=clips)
        track = dict(id='t2', kind='edit', clips=ui.scene_ui.prep_edl(prepared))
        task = dict(id='task1', video_path=self.video, duration=25, active_track='t2',
                    tracks=[track], _scene_prep=prepared)
        self.state = dict(tasks=[task], active_task='task1', _source={'video': self.video})
        anchors, _ = scene_anchor.compare_groups(Mock(), Mock(), [(i, [i]) for i in ids], Mock(), remaining=2)
        edl = [dict(start=c['start'], end=c['end'], seg_ids=[c['idx']], scene_id=c['idx'], source='scene',
                    grades={'完整性': '良好', '综合': grade}, tags={'scene_type': '运动'},
                    views=1, physical=dict(physical), description='起跳')
               for c, grade in zip(clips, ('良好', '非常好'), strict=True)]
        self.result = dict(scenes=[dict(scene_id=i) for i in ids], summary='测试', edl=edl,
                           reviews=[dict(idx=i, scene_id=i, decision='保留') for i in ids],
                           anchors=anchors, warnings=[])
        self.analyze = enter(patch.object(scene_backend, 'analyze', return_value=self.result))
        self.write = enter(patch.object(ui, '_tl_update', return_value={'tl_state': self.state}))
        self.render = enter(patch.object(ui, '_render_track', side_effect=lambda v, rows, dst, ev: Path(dst).write_bytes(b'x')))

    def start(self, route, count, duration, render):
        from gradio.helpers import special_args
        ui = self.ui
        inputs = {ui.route: route, ui.auto: render, ui.video: self.video, ui.tl_state: self.state,
                  ui.auto_clips: count is None, ui.auto_duration: duration is None,
                  ui.target_clips: 1 if count is None else count,
                  ui.target_duration: 10 if duration is None else duration, ui.advanced_overwrite_track: True}
        args, *_ = special_args(self.click.fn, [inputs.get(c, c.value) for c in self.click.inputs])
        stream = self.click.fn(*args)
        self.addCleanup(stream.close)
        self.assertIn(ui.start_btn, next(stream))
        ui._save_settings(dict(auto=not render, auto_clips=count is not None, auto_duration=duration is not None))
        updates = list(stream)
        self.assertFalse(ui._TASK_JOBS)
        return '\n'.join(str(u.get(ui.log_all, '')) for u in updates)

    def test_independent_limits_after_validation_before_render_and_write(self):
        for route in ('本地小模型', 'LLM Agent', 'E'):
            for count, duration, expected in [(None, None, [(0, 12), (12, 25)]), (1, None, [(12, 25)]),
                                              (None, 12, [(0, 12)]), (1, 13, [(12, 25)])]:
                for render in (False, True):
                    with self.subTest(route=route, count=count, duration=duration, render=render):
                        self.render.reset_mock()
                        self.write.reset_mock()
                        log = self.start(route, count, duration, render)
                        self.assertEqual(self.write.call_count, 1, log)
                        rows = self.write.call_args.args[0]
                        self.assertEqual([(c['start'], c['end']) for c in rows], expected)
                        self.assertTrue(all(c['physical']['motion'] == '高' and c['auto_lines'] for c in rows))
                        self.assertIs(self.write.call_args.kwargs['overwrite_track'], True)
                        self.assertEqual(self.render.call_count, int(render))
                        if render:
                            self.assertEqual(self.render.call_args.args[1], rows)
                        self.assertIn(self.ui._selection_summary(rows), log)
                        mode = self.analyze.call_args.kwargs['mode']
                        self.assertEqual(mode, 'wemm' if route == '本地小模型' else 'cloud')
                        if mode == 'cloud':
                            self.assertIn('选片 · 云端', log)
                            self.assertNotIn('运动增强', log)
                        self.assertEqual(len(self.analyze.call_args.args[1]), 2)

    def test_no_whole_clip_fits_does_not_render_or_overwrite(self):
        log = self.start('LLM Agent', None, 10, True)
        self.assertIn('时长', log)
        self.assertIn('已保留原轨道', log)
        self.render.assert_not_called()
        self.write.assert_not_called()

    def test_bad_unselected_clip_cannot_bypass_physical_or_anchor_validation(self):
        for field, bad, message in [(self.result['edl'][0], {'physical': {}}, '与原切片不符'),
                                    (self.result['anchors'][0], {'members': []}, '校验不符')]:
            with self.subTest(bad=bad), patch.dict(field, bad), patch.object(self.ui.scene_ui, 'limit_selection') as limit:
                log = self.start('f', 1, None, True)
                self.assertIn(message, log)
                limit.assert_not_called()
                self.render.assert_not_called()
                self.write.assert_not_called()

    def test_manual_invalid_fails_before_job_and_auto_ignores_hidden_values(self):
        ui = self.ui
        with patch.object(ui, '_run_agent_impl', return_value=()) as run:
            for n, seconds in ((0, 30), (9, 30), (True, 30), (1.5, 30), (1, 9), (1, 61), (1, None)):
                updates = list(ui.run_agent(None, 'f', 0, n, seconds, False, None,
                                            auto_clips=False, auto_duration=False))
                self.assertIn('上限', str(updates))
            run.assert_not_called()
            list(ui.run_agent(None, 'f', 0, 0, 'bad', True, None, auto_clips=True, auto_duration=True))
            self.assertEqual(run.call_args.args[3:6], (None, None, True))
            list(ui.run_agent(None, 'f', 0, 8., 60., True, None, auto_clips=False, auto_duration=False))
            self.assertEqual(run.call_args.args[3:6], (8, 60, True))
