"""真实编辑器控件、提示和回调；不开服务，不探测硬件，不下载或运行模型。"""
import asyncio
from importlib import util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class PlainLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HF_HUB_OFFLINE='1',
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio')), GRADIO_ANALYTICS_ENABLED='False'))
        from highlight_agent.agent import acceleration, config, device_ui
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(acceleration, '_default', 'auto'))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测硬件')))
        enter(patch.object(device_ui, 'device_options', return_value=([('自动', 'auto'), ('CPU', 'cpu')], {})))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        enter(patch('highlight_agent.weight_ui.panel'))
        spec = util.spec_from_file_location('highlight_agent._labels_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.events = {e.name: e for e in cls.ui.app.fns.values()}

    def test_main_buttons_and_export_payload(self):
        ui = self.ui
        self.assertEqual((ui.p_run.value, ui.start_btn.value), ('开始预处理', '开始运行'))
        for button, name, action in [(ui.render_btn, '生成成片', 'render_edited'),
                                     (ui.export_btn, '导出剪辑表', 'on_export_edl')]:
            self.assertEqual(button.value, name)
            self.assertEqual(self.events[action].targets, [(button._id, 'click')])
        self.assertEqual((ui.render_btn.elem_id, ui.export_btn.elem_id), ('render_btn', 'export_btn'))
        self.assertIn("button.id === 'render_btn'", ui.NLE_JS)  # 启动锁不能依赖旧文字
        self.assertNotIn('btn-run', ui.export_btn.elem_classes)
        track = dict(id='t2', kind='edit', name='测试轨', clips=[dict(start=0., end=1., description='第一个切片')])
        task = dict(id='task1', name='项目1', active_track='t2', tracks=[track], video_path='sample.mp4')
        state = dict(active_task='task1', tasks=[task])
        for before, enabled in [(None, False), (state, True)]:
            for key, button in [('render_btn', ui.render_btn), ('export_btn', ui.export_btn)]:
                update = ui._btns_upd(before)[key]
                self.assertEqual((update['value'], update['interactive']), (button.value, enabled))
        out = ui.on_export_edl(state)
        self.assertIn('不是视频', json.loads(out['file_notice'])['message'])
        edl = json.loads(out['edl_out'])
        self.assertEqual(edl['track'], '测试轨')
        self.assertEqual(edl['clips'][0]['description'], '第一个切片')
        with patch.object(ui, '_render_track'), patch.object(ui.T, 'export_edl'), \
                patch.object(ui.T, 'probe_video', return_value={'duration': 1., 'fps': 25.}), \
                patch.object(ui, '_ensure_thumb_strip', return_value=[]), \
                patch.object(ui, '_render_task', return_value=('', None)):
            frames = list(ui.render_edited(state))
        self.assertTrue(frames[0]['render_btn']['value'].startswith('⏳'))
        self.assertEqual(frames[-1]['render_btn']['value'], '生成成片')
        self.assertEqual(ui._cur_task(frames[-2]['tl_state'])['name'], '成片')
        self.assertEqual(task['video_path'], 'sample.mp4')

    def test_setting_effects_local_download_and_cloud_disclosure(self):
        ui = self.ui
        self.assertIn('自动下载', ui.merge_encoder.info)
        self.assertIn('提前下载', ui.merge_help.value)
        self.assertIn('不会上传视频', ui.merge_encoder.info)
        for model in ('MobileNet', 'ViCLIP'):
            self.assertIn(model, ui.merge_help.value)
        self.assertNotIn('余弦', ui.merge_threshold.label)
        self.assertIn('更多', ui.scene_th.info)
        self.assertIn('更少', ui.smart_th.info)
        for control in (ui.max_clip_d, ui.prep_target_clips, ui.merge_threshold, ui.repeat_strength, ui.motion_sensitivity):
            self.assertIn('0', control.info)
        self.assertIn('生成成片', ui.auto.info)
        self.assertIn('替换', ui.advanced_overwrite_track.info)
        self.assertIn('自动', ui.accel_device.info)
        self.assertIn('处理器', ui.device_ui._status('cpu', {}, False))
        self.assertIn('不上传', ui.assess_mode.info)
        self.assertIn('云端', ui.assess_mode.info)
        for old, key in [('LLM Agent', 'd'), ('运动增强 Agent', 'e'), ('本地小模型', 'f')]:
            title, = [title for title, value in ui.route.choices if value == old]
            self.assertEqual(ui.ROUTE_KEY[title], key)
            view = ui._saved_route({'route': old})
            self.assertEqual(view['label'], old)
            self.assertEqual(view['cloud'], key != 'f')
            desc = view['summary']
            self.assertEqual(ui._route_visibility(view)[ui.route_summary]['value'], desc)
            self.assertIn('当前剪辑轨', desc)
            self.assertIn('不改原片', desc)
            self.assertNotIn('请先', desc)
            if key == 'f':
                self.assertIn('自动下载', desc)
                self.assertIn('不上传', desc)
            else:
                self.assertIn('联网发送', desc)
                self.assertIn('收费', desc)

    def test_technical_options_collapsed_but_privacy_and_overwrite_visible(self):
        ui = self.ui

        def fold(control):
            parent = control.parent
            while parent is not None and not isinstance(parent, ui.gr.Accordion):
                parent = parent.parent
            return parent

        for accordion, controls in [(ui.merge_options, [ui.merge_help, ui.prep_target_clips, ui.merge_threshold]),
                                    (ui.route_details, [ui.route_desc, ui.wemm_batch])]:
            self.assertIs(accordion.open, False)
            self.assertTrue(all(fold(c) is accordion for c in controls))
        if ui._NATIVE_DESKTOP:
            self.assertIs(ui.device_help.open, False)
        for control in (ui.prep_desc, ui.merge_encoder, ui.route_summary, ui.advanced_overwrite_track,
                        ui.auto, ui.assess_mode, ui.accel_device, ui.accel_status):
            self.assertIsNone(fold(control))
        self.assertIn('替换', ui.prep_desc.value)
        self.assertIn('BF16', ui.wemm_batch.info)
        for action in ('_select_route', '_restore_route'):
            self.assertIn(ui.route_summary, self.events[action].outputs)
        for key in ('f', 'd', 'e'):
            notice = ui._route_state(key)['summary']
            self.assertNotRegex(notice, 'BF16|双向比选|预读')
            self.assertLessEqual(len(notice), 45)

    def test_failed_download_has_one_manual_path_not_a_runtime_or_cancel_hint(self):
        from highlight_agent import model_fetch
        ui = self.ui
        folder = '设置 → 通用 → 本地模型'
        for key in ('mobile', 'viclip', 'wemm'):
            for result, manual in [('网络连接失败。', True), ('模型下载失败。', True),
                                   (f'下载失败，可在「{folder}」查看手动下载方法。', True),
                                   ('独立运行库下载失败。', False), ('已有任务正在安装。', False)]:
                with self.subTest(key=key, message=result):
                    cancel = threading.Event()
                    ui._bind_models(cancel, 'test-page', lambda: True)
                    def fail(key, event, report, *, session):
                        if manual:
                            report(0., f'{key} · 开始自动下载', True)
                        report(None, result, True)
                        return result
                    with patch.object(model_fetch, 'ensure', side_effect=fail), self.assertRaises(ui.ModelPreparationError) as error:
                        cancel.ensure_model(key)
                    self.assertEqual(str(error.exception).count(folder), int(manual))
                    self.assertEqual(str(error.exception).count('手动下载'), int(manual))
            with patch.object(model_fetch, 'ensure', side_effect=InterruptedError), self.assertRaises(InterruptedError):
                cancel.ensure_model(key)

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_export_dialog_and_actual_tooltips(self):
        from highlight_agent.project_ui import PROJECT_JS
        ui = self.ui
        self.assertIn("data-act='add' title='在当前播放位置", ui._tl_toolbar())
        self.assertIn('不改原片', ui._tl_toolbar())
        self.assertIn('不是视频', PROJECT_JS)
        self.assertIn('导出剪辑表', PROJECT_JS)
        # 直接执行项目提示轮询，不启动页面或改写任何项目。
        script = r'''
        const {code, ids} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        const buttons = Object.fromEntries(ids.map(id=>[id,{}]));
        const document = {addEventListener(){}, getElementById:id=>buttons[id]};
        const run = new Function('window', 'document', 'q', 'qa', code + '\nprojectTick();');
        run({NLE:{}}, document, ()=>null, ()=>[]);
        process.stdout.write(JSON.stringify(buttons));
        '''
        controls = [ui.render_btn, ui.export_btn, ui.p_run, ui.start_btn, ui.route_cfg_btn,
                    ui.prep_cfg_btn, ui.assess_cfg_btn, ui.model_refresh, ui.add_track_btn]
        payload = json.dumps(dict(code=PROJECT_JS, ids=[c.elem_id for c in controls]))
        proc = subprocess.run(['node', '-e', script], input=payload, capture_output=True, timeout=10,
                              text=True, encoding='utf-8', check=True)
        buttons = json.loads(proc.stdout)
        self.assertTrue(all(b.get('title') for b in buttons.values()))
        self.assertIn('新标签', buttons['render_btn']['title'])
        self.assertIn('不是视频', buttons['export_btn']['title'])
        self.assertIn('下载视频', buttons['export_btn']['title'])


if __name__ == '__main__':
    unittest.main()
