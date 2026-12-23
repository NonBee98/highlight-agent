"""离线重放场景选片，走真实按钮、作业队列、EDL 校验和目标筛选。"""
from importlib import util
import json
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
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        spec = util.spec_from_file_location('highlight_agent._adv_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.click = next(f for f in cls.ui.app.fns.values() if f.name == 'run_agent')

    def setUp(self):
        from highlight_agent.advanced import scene_backend, scene_anchor
        ui, enter = self.ui, self.enterContext
        root = Path(enter(tempfile.TemporaryDirectory()))
        path = root / 'source.mp4'
        self.video = str(path)
        # 只供工程存储校验容器头；不探测或解码媒体。
        path.write_bytes(b'\x00\x00\x00\x10ftypisom0000')
        enter(patch.object(ui, 'RUNS_DIR', str(root)))
        enter(patch.object(ui.config, 'ROOT_DIR', str(root)))
        enter(patch.object(ui, '_SETTINGS_FILE', root / '.ui_settings.json'))
        enter(patch.object(ui, '_warm_enabled', return_value=False))
        enter(patch.object(ui, '_wemm_issue', return_value=None))
        enter(patch.object(ui, '_page_api_key', return_value=None))
        enter(patch.object(ui.accel, 'bind'))
        self.check_device = enter(patch.object(ui.device_ui, 'check_device'))
        enter(patch.object(ui.device_ui, 'usage', return_value=''))
        enter(patch.object(ui.scene_ui, 'measure_manual', side_effect=AssertionError('禁止解码')))
        physical = dict(blur='低', motion='高', shake='中')
        ids = (1, 2)
        clips = [dict(idx=i, start=a, end=b, physical=physical)
                 for i, a, b in ((1, 0, 12), (2, 12, 25))]
        prepared = dict(video=self.video, stamp=ui.scene_ui._stamp(path), task_id='task1',
                        track_id='t2', seams=(), clips=clips)
        track = ui.Track('t2', '剪辑1', 'edit', ui.scene_ui.prep_edl(prepared)).to_dict()
        task = ui.Task('task1', '项目1', self.video, tracks=[ui._source_track(), track],
                       duration=25, active_track='t2').to_dict()
        task['_scene_prep'] = prepared
        self.state = dict(tasks=[task], active_task='task1', _source={'video': self.video})
        anchors, _ = scene_anchor.compare_groups(Mock(), Mock(), [(i, [i]) for i in ids], Mock(), remaining=2,
                                                 targets={i: '事件' for i in ids}, facts={i: '动作' for i in ids})
        edl = [dict(start=c['start'], end=c['end'], seg_ids=[c['idx']], scene_id=c['idx'], source='scene',
                    grades={'完整性': '良好', '综合': grade}, tags={'scene_type': '运动'},
                    views=1, physical=dict(physical), description='起跳')
               for c, grade in zip(clips, ('良好', '非常好'), strict=True)]
        self.result = dict(scenes=[dict(scene_id=i, description='事件') for i in ids], scene_count=len(ids),
                           summary='测试', edl=edl,
                           reviews=[dict(idx=i, scene_id=i, decision='保留', description='动作',
                                         grades=dict(row['grades']), physical=dict(physical))
                                    for i, row in zip(ids, edl, strict=True)], anchors=anchors, warnings=[])
        self.analyze = enter(patch.object(scene_backend, 'analyze', side_effect=self.verified_result))
        self.write = enter(patch.object(ui, '_tl_update', wraps=ui._tl_update))
        self.render = enter(patch.object(ui, '_render_track'))

    def verified_result(self, video, clips, **options):
        from highlight_agent.advanced.scene_anchor import receipt_for
        if options.get('on_verified'):
            options['on_verified'](receipt_for(self.result, clips, options['seams']))
        return self.result

    def test_missing_receipt_does_not_touch_track(self):
        self.analyze.side_effect = None
        self.analyze.return_value = self.result
        self.assertIn('校验不符', self.start('f', None, None))
        self.write.assert_not_called()

    def start(self, route, count, duration, legacy_auto=True, overwrite=True):
        from gradio.helpers import special_args
        ui = self.ui
        self.assertTrue(ui._save_settings(dict(auto=legacy_auto, auto_clips=count is not None,
                                               auto_duration=duration is not None)))
        self.assertFalse(ui._restore_route()[ui.route_mode][1])
        inputs = {ui.route: route, ui.video: self.video, ui.tl_state: self.state,
                  ui.auto_clips: count is None, ui.auto_duration: duration is None,
                  ui.target_clips: 1 if count is None else count,
                  ui.target_duration: 10 if duration is None else duration, ui.advanced_overwrite_track: overwrite}
        args, *_ = special_args(self.click.fn, [inputs.get(c, c.value) for c in self.click.inputs])
        stream = self.click.fn(*args)
        self.addCleanup(stream.close)
        self.assertIn(ui.start_btn, next(stream))
        ui._save_settings(dict(auto=not legacy_auto, auto_clips=count is not None, auto_duration=duration is not None))
        updates = list(stream)
        self.assertFalse(ui._TASK_JOBS)
        self.updates = updates
        self.assertFalse(any(ui.monitor in u for u in updates))
        self.assertNotIn('正在生成成片', str([u.get(ui.agent_prog) for u in updates]))
        return '\n'.join(str(u.get(ui.log_all, '')) for u in updates)

    def test_memory_failure_reaches_the_scene_ui_without_raw_exception(self):
        self.analyze.side_effect = self.ui.device_ui.MpsMemoryError('private-input-not-for-display')
        log = self.start('f', None, None)
        self.assertIn('统一内存不足', log)
        self.assertNotIn('private-input-not-for-display', log)
        self.assertNotIn(self.ui.device_ui.NOT_READY, log)
        self.write.assert_not_called()
        self.render.assert_not_called()

    def test_preview_uses_only_this_tasks_unchanged_source(self):
        ui = self.ui
        original = Path(self.video).with_name('original.mp4')
        original.write_bytes(b'original')
        task = self.state['tasks'][0]
        task.update(_preview_original=True, _scene_input=str(original), _scene_timing={'seams': []})
        task['_scene_prep']['original'] = str(original), ui.scene_ui._stamp(original)
        self.assertEqual(ui._monitor_path(task), str(original))
        self.assertEqual(ui._monitor_path(dict(task, _preview_original=False)), self.video)
        self.assertEqual(ui._monitor_path(dict(task, id='other')), self.video)
        # Windows 可合并两次等长写入的时间戳。显式改变时间，单独覆盖 mtime 失配。
        stamp = original.stat()
        original.write_bytes(b'replaced')
        os.utime(original, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        self.assertEqual(original.stat().st_size, stamp.st_size)
        self.assertNotEqual(original.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assertEqual(ui._monitor_path(task), self.video)
        original.unlink()
        self.assertEqual(ui._monitor_path(task), self.video)

    def test_independent_limits_after_validation_without_render(self):
        for route in ('本地小模型', 'LLM Agent', 'E'):
            for count, duration, expected in [(None, None, [(0, 12), (12, 25)]), (1, None, [(12, 25)]),
                                              (None, 12, [(0, 12)]), (1, 13, [(12, 25)])]:
                for legacy_auto in (False, True):
                    with self.subTest(route=route, count=count, duration=duration, legacy_auto=legacy_auto):
                        self.check_device.reset_mock()
                        self.write.reset_mock()
                        log = self.start(route, count, duration, legacy_auto)
                        self.assertEqual(self.write.call_count, 1, log)
                        rows = self.write.call_args.args[0]
                        self.assertEqual([(c['start'], c['end']) for c in rows], expected)
                        self.assertTrue(all(c['physical']['motion'] == '高' and c['auto_lines'] for c in rows))
                        self.assertIs(self.write.call_args.kwargs['overwrite_track'], True)
                        self.render.assert_not_called()
                        self.assertNotIn('compilation', self.write.call_args.kwargs)
                        self.assertIn('等待检查', log)
                        self.assertNotIn('成片', log)
                        self.assertIs(self.updates[-1][self.ui.render_btn]['interactive'], True)
                        self.assertIs(self.updates[-1][self.ui.export_btn]['interactive'], True)
                        self.assertIn(self.ui._selection_summary(rows), log)
                        mode = self.analyze.call_args.kwargs['mode']
                        self.assertEqual(mode, 'wemm' if route == '本地小模型' else 'cloud')
                        if mode == 'cloud':
                            self.check_device.assert_not_called()
                            self.assertIn('选片 · 云端', log)
                            self.assertNotIn('运动增强', log)
                        else:
                            self.check_device.assert_called_once()
                            self.assertTrue(self.check_device.call_args.kwargs['model'])
                        self.assertEqual(len(self.analyze.call_args.args[1]), 2)

    def test_legacy_auto_true_call_only_writes_track_and_reports_full_progress(self):
        ui = self.ui
        def analyze(video, clips, **options):
            options['progress'](3, 1, 1, '')
            return self.verified_result(video, clips, **options)
        self.analyze.side_effect = analyze
        for route in ('f', 'd', 'e'):
            progress = Mock()
            updates = list(ui.run_agent(self.video, route, 0, 4, 30, True, None, self.state, progress=progress))
            self.assertTrue(any('tl_state' in update for update in updates), updates)
            self.assertIn((1., '等待检查'), [c.args for c in progress.call_args_list])
            self.assertTrue(any(c.args[0] == 1. and c.args[1].startswith('3/3') for c in progress.call_args_list))
            self.render.assert_not_called()

    def test_result_can_be_saved_and_exported_before_manual_render(self):
        from highlight_agent.agent import project_store
        ui = self.ui
        log = self.start('f', 1, None, overwrite=False)
        self.assertIn('等待检查', log)
        state, = [u[ui.tl_state] for u in self.updates if ui.tl_state in u]
        task, = state['tasks']
        track = ui._active(task)
        self.assertEqual(len(task['tracks']), 3)
        original = self.state['tasks'][0]['tracks'][1]
        from highlight_agent.clip_notes import _line_id
        observed = [dict(c, description='动作', reason='', auto_lines=[_line_id('动作')]) for c in original['clips']]
        self.assertEqual(task['tracks'][1], dict(original, clips=observed))
        self.assertEqual([c['description'] for c in original['clips']], ['', ''])
        self.assertIsNone(task['compilation'])
        self.assertEqual(task['video_path'], self.video)
        self.assertEqual([(c['start'], c['end']) for c in track['clips']], [(12, 25)])
        events = {f.name: f for f in ui.app.fns.values()}
        request = ui.gr.Request(client={'host': '127.0.0.1'}, headers={'host': 'localhost', 'origin': 'http://localhost'})
        target = dict(task_id=task['id'], track_id=track['id'])
        view = dict(**target, sel=0, selSet=[0], kfSel=-1, t=12, zoom=1, scroll=0, rate=1, loop=False, mem={})
        cmd = dict(**target, n=1, action='save', name='剪辑项目', edl=track['clips'], view=view)
        reply = json.loads(events['project_action'].fn(json.dumps(cmd), state, {}, request)[ui.project_reply])
        self.assertIn('saved', reply)
        saved, _ = project_store.load_project(ui.config.ROOT_DIR, reply['saved'])
        self.assertEqual(ui._active(saved['tasks'][0])['clips'], track['clips'])
        output, = events['on_export_edl'].fn(state)
        self.assertEqual(json.loads(output[ui.edl_out])['clips'][0]['start'], 12)
        self.render.assert_not_called()
        with patch.object(ui.T, 'export_edl'), patch.object(ui.T, 'probe_video', return_value={'duration': 13, 'fps': 25}), \
                patch.object(ui, '_ensure_thumb_strip', return_value=[]):
            frames = list(events['render_edited'].fn(state))
        self.render.assert_called_once()
        self.assertEqual(self.render.call_args.args[:2], (self.video, track['clips']))
        self.assertEqual(ui._cur_task(frames[-2][ui.tl_state])['name'], '成片')

        # 下载剪辑轨走独立的项目命令；只替换编码，核对传入的剪点和文件发布。
        self.render.reset_mock()
        self.render.side_effect = lambda src, clips, dst, ev: Path(dst).write_bytes(b'\0\0\0\x10ftypisom0001')
        cmd = dict(**target, n=2, action='video', name='导出片段', bounds=[[12, 25]])
        reply = json.loads(events['project_action'].fn(json.dumps(cmd), state, {}, request)[ui.project_reply])
        self.assertIn('saved', reply)
        self.render.assert_called_once()
        self.assertEqual(self.render.call_args.args[:2], (self.video, [dict(start=12, end=25)]))
        self.assertEqual(Path(ui.config.ROOT_DIR, reply['saved']).read_bytes(), b'\0\0\0\x10ftypisom0001')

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
            self.assertEqual(run.call_args.args[3:6], (None, None, False))
            list(ui.run_agent(None, 'f', 0, 8., 60., True, None, auto_clips=False, auto_duration=False))
            self.assertEqual(run.call_args.args[3:6], (8, 60, False))
