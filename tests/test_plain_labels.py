"""真实编辑器控件、提示和回调；不开服务，不探测硬件，不下载或运行模型。"""
import asyncio
from importlib import util
import json
import os
from pathlib import Path
import re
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
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        spec = util.spec_from_file_location('highlight_agent._labels_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.events = {e.name: e for e in cls.ui.app.fns.values()}

    def test_main_buttons_and_export_payload(self):
        ui = self.ui
        self.assertEqual((ui.p_run.value, ui.start_btn.value), ('开始预处理', '开始高级处理'))
        for button, name, action in [(ui.render_btn, '生成成片', 'render_edited'),
                                     (ui.export_btn, '导出剪辑表', 'on_export_edl')]:
            self.assertEqual(button.value, name)
            self.assertEqual(self.events[action].targets, [(button._id, 'click')])
        self.assertEqual((ui.render_btn.elem_id, ui.export_btn.elem_id), ('render_btn', 'export_btn'))
        self.assertIn("button.id === 'render_btn'", ui.NLE_JS)  # 启动锁不能依赖旧文字
        self.assertNotIn('btn-run', ui.export_btn.elem_classes)
        track = dict(id='t2', kind='edit', name='测试轨', clips=[dict(start=0., end=1., description='第一个切片')])
        sample = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'sample.mp4'
        task = dict(id='task1', name='项目1', active_track='t2', tracks=[track], video_path=str(sample))
        state = dict(active_task='task1', tasks=[task])
        for before, enabled in [(None, False), (state, True)]:
            for key, button in [('render_btn', ui.render_btn), ('export_btn', ui.export_btn)]:
                update = ui._btns_upd(before)[key]
                self.assertEqual((update['value'], update['interactive']), (button.value, enabled))
        out = ui.on_export_edl(state)
        self.assertEqual(json.loads(out['file_notice'])['message'], '剪辑表已生成：sample.json（不含视频）')
        edl = json.loads(out['edl_out'])
        self.assertEqual(edl['track'], '测试轨')
        self.assertEqual(edl['clips'][0]['description'], '第一个切片')
        with patch.object(ui, '_render_track') as render:
            self.assertIn('素材不可用', str(list(ui.render_edited(state))))
            render.assert_not_called()
            self.assertFalse(ui._TASK_JOBS)
        sample.write_bytes(b'input')

        def stage_output(video, edl, output, cancel):
            self.assertEqual(video, str(sample))
            Path(output).write_bytes(b'output')

        with patch.object(ui, '_render_track', side_effect=stage_output), patch.object(ui.T, 'export_edl'), \
                patch.object(ui.T, 'probe_video', return_value={'duration': 1., 'fps': 25.}), \
                patch.object(ui, '_ensure_thumb_strip', return_value=[]), \
                patch.object(ui, '_render_task', return_value=('', None)):
            frames = list(ui.render_edited(state))
        self.assertTrue(frames[0]['render_btn']['value'].startswith('⏳'))
        self.assertEqual(frames[-1]['render_btn']['value'], '生成成片')
        self.assertEqual(ui._cur_task(frames[-2]['tl_state'])['name'], '成片')
        self.assertEqual(frames[-2]['clip_info']['value'], ui.clip_info.value)
        self.assertEqual(task['video_path'], str(sample))

    def test_setting_effects_and_contextual_cloud_disclosure(self):
        ui = self.ui
        self.assertEqual(ui.merge_encoder.choices, [('极速 · CPUBone-Nano', 'mobilenet'),
                                                    ('精细 · CPUBone-Nano + ViCLIP', 'viclip')])
        self.assertIsInstance(ui.merge_enabled, type(ui.use_black))
        self.assertEqual((ui.merge_enabled.elem_id, ui.merge_enabled.label), ('merge_enabled', '合并相邻切片'))
        self.assertEqual(ui.merge_encoder.label, '合并模型')
        self.assertEqual(ui.merge_threshold.label, '合并相似度')
        self.assertEqual((ui.scene_th.label, ui.smart_th.label), ('画面变化敏感度', '镜头切分要求'))
        for control in (ui.scene_th, ui.smart_th, ui.min_clip_d, ui.merge_encoder, ui.black_th, ui.freeze_d,
                        ui.blur_th, ui.accel_device, ui.assess_mode, ui.wemm_batch):
            self.assertIsNone(control.info, control.elem_id)
        for control in (ui.min_clip_d, ui.max_clip_d, ui.freeze_d, ui.interval, ui.target_duration):
            self.assertIn('（秒）', control.label)
        self.assertEqual(ui.max_clip_d.label, '每段最长（秒）· 0 不限')
        self.assertIsNone(ui.max_clip_d.info)
        for control, rule in [(ui.prep_target_clips, '0 按相似度合并'),
                              (ui.merge_threshold, '0 最宽松'), (ui.repeat_strength, '0 关闭'),
                              (ui.motion_sensitivity, '0 仍筛选'), (ui.interval, '0 自动')]:
            self.assertEqual(control.info, rule)
        for control in ui.app.blocks.values():
            self.assertNotEqual(getattr(control, 'label', None), '选片后自动生成成片')
            self.assertNotEqual(getattr(control, 'elem_id', None), 'advanced_auto')
        for box in (ui.general_overwrite_track, ui.advanced_overwrite_track):
            self.assertEqual(box.label, '高级处理替换当前轨全部切片')
            self.assertIsNone(box.info)
        self.assertEqual(ui.undo_limit.info, '调低会清除较早记录。')
        self.assertEqual(ui.assess_model.info, '向云端发送部分画面，可能收费。')
        self.assertFalse(ui.assess_model.visible)
        for mode in ('cloud', 'local'):
            self.assertIs(ui._assess_visibility(mode)[ui.assess_model]['visible'], mode == 'cloud')
        for old, key in [('LLM Agent', 'd'), ('运动增强 Agent', 'd'), ('本地小模型', 'f')]:
            canonical = 'LLM Agent' if key == 'd' else old
            title, = [title for title, value in ui.route.choices if value == canonical]
            self.assertEqual(title, '云端' if key == 'd' else old)
            self.assertEqual(ui.ROUTE_KEY[title], key)
            view = ui._saved_route({'route': old})
            self.assertEqual(view['label'], canonical)
            self.assertEqual(view['cloud'], key != 'f')
            desc = view['summary']
            update = ui._route_visibility(view)
            self.assertEqual(update[ui.route_summary]['value'], desc)
            self.assertIs(update[ui.route_summary]['visible'], key != 'f')
            self.assertIs(update[ui.route_details]['visible'], key == 'f')
            self.assertEqual(desc, '' if key == 'f' else '向云端发送部分画面和文字，可能收费。')

    def test_technical_options_collapsed_but_privacy_and_overwrite_visible(self):
        ui = self.ui

        def fold(control):
            parent = control.parent
            while parent is not None and not isinstance(parent, ui.gr.Accordion):
                parent = parent.parent
            return parent

        # 合并开关直接展开整组参数，不再要求二次打开折叠栏。
        self.assertIsNone(fold(ui.merge_enabled))
        self.assertIsInstance(ui.merge_options, ui.gr.Column)
        for control in (ui.merge_encoder, ui.prep_target_clips, ui.merge_threshold):
            self.assertIsNone(fold(control))
            parent = control.parent
            while parent is not None and parent is not ui.merge_options:
                parent = parent.parent
            self.assertIs(parent, ui.merge_options)
        for accordion, controls in [(ui.route_details, [ui.wemm_batch])]:
            self.assertIs(accordion.open, False)
            self.assertTrue(all(fold(c) is accordion for c in controls))
        self.assertFalse(hasattr(ui, 'device_help'))
        self.assertFalse(hasattr(ui, 'merge_help'))
        self.assertEqual([c.label for c in ui.app.blocks.values() if isinstance(c, ui.gr.Accordion)
                          and 'quality-filters' in c.elem_classes], ['质量筛选', '性能'])
        for control in (ui.prep_desc, ui.merge_encoder, ui.route_summary, ui.advanced_overwrite_track,
                        ui.auto_clips, ui.auto_duration, ui.assess_mode, ui.assess_model, ui.accel_device, ui.accel_status):
            self.assertIsNone(fold(control))
        self.assertIn('替换', ui.prep_desc.value)
        self.assertIsNone(ui.wemm_batch.info)
        for action in ('_select_route', '_restore_route'):
            self.assertIn(ui.route_summary, self.events[action].outputs)
        for key in ('f', 'd', 'e'):
            notice = ui._route_state(key)['summary']
            self.assertNotRegex(notice, 'BF16|双向比选|预读')
            self.assertLessEqual(len(notice), 22)

    def test_device_status_reports_exceptions_not_instructions(self):
        status = self.ui.device_ui._status
        for portable in (False, True):
            self.assertEqual(status('cpu', {}, portable), '')
            self.assertEqual(status('auto', {'card': 'cuda'}, portable), '')
            self.assertIn('使用 CPU', status('auto', {}, portable))
            self.assertIn('重新检测', status('removed', {}, portable))
            self.assertIn('不自动换卡', status('card', {'card': 'cuda'}, portable))
        self.assertIn('本地 AI 使用 CPU', status('auto', {'card': 'qsv'}, False))
        self.assertIn('仅加速视频', status('card', {'card': 'qsv'}, False))

    def test_empty_state_and_icon_names(self):
        ui = self.ui
        self.assertEqual(ui.log_all.placeholder, '暂无记录')
        self.assertEqual(ui.clip_info.value, ui._clip_info_reset()['value'])
        with patch.object(ui, '_discard_wemm'):
            reset, = ui.on_video_change(None, None, None, 'f', ui.WEMM)
        self.assertEqual(reset[ui.clip_info]['value'], ui.clip_info.value)
        self.assertLessEqual(set(reset), set(ui.tab_outputs))
        with patch.dict(ui._TASK_JOBS, {'another': threading.Event()}), patch.object(ui, '_discard_wemm'):
            blank = ui.add_project('new', None)
            self.assertTrue({'p_run', 'start_btn', 'assess_cfg_btn'}.isdisjoint(blank))
        for button in (ui.p_run, ui.start_btn, ui.render_btn, ui.export_btn, ui.assess_cfg_btn):
            self.assertEqual(reset[button]['value'], button.value)
        self.assertEqual(re.sub('<[^>]+>', '', ui.clip_info.value), '片段信息未选中切片')
        self.assertIn('0 段', ui.GALLERY_HTML)
        self.assertNotRegex(ui.NLE_CSS, '当前轨道暂无切片|上传视频后可预览')
        self.assertEqual(ui.scene_ui.PREP_REQUIRED, '请选择有切片的剪辑轨。')
        self.assertIn('未保存的修改会丢失', ui.NLE_JS)
        self.assertIn('仅覆盖区间内的部分', ui.NLE_JS)
        self.assertNotIn('点击切换', ui.NLE_JS)
        self.assertNotIn('拖动或用方向键调整', ui.NLE_JS)
        controls = re.findall(r'<button [^>]+>', ui._tl_toolbar() + ui.TRANSPORT_HTML)
        self.assertEqual(len(controls), 16)
        for control in controls:
            self.assertRegex(control, r"aria-label='[^']+'")
            self.assertRegex(control, r"title='[^'。；，]{1,16}'")
        close_buttons = [c for c in ui.app.blocks.values() if 'pop-close' in (getattr(c, 'elem_classes', None) or [])]
        self.assertEqual(len(close_buttons), 5)
        for button in close_buttons:
            self.assertEqual(button.value, '关闭')
            self.assertTrue(button.icon)

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_speed_hint_matches_restored_rate_and_accessible_name(self):
        js = self.ui.NLE_JS
        self.assertIn('setSpeedLabel(b, next)', js)
        self.assertIn('setSpeedLabel(sb, window.NLE.rate)', js)
        render = js[js.index('function setSpeedLabel('):js.index('function injectTc(')]
        script = render + '''
        const button = {setAttribute(key, text) {this[key] = text;}};
        const labels = [2,3,1].map(rate => {
            setSpeedLabel(button, rate);
            return [button.textContent, button.title, button['aria-label']];
        });
        process.stdout.write(JSON.stringify(labels));
        '''
        proc = subprocess.run(['node', '-'], input=script, capture_output=True, timeout=10,
                              text=True, encoding='utf-8', check=True)
        self.assertEqual(json.loads(proc.stdout), [[f'{n}×', f'播放速度 {n}×', f'播放速度 {n}×'] for n in (2, 3, 1)])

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
        from highlight_agent.frontend.project_ui import PROJECT_JS
        ui = self.ui
        self.assertIn("data-act='add' title='在播放头添加切片'", ui._tl_toolbar())
        self.assertIn("data-act='del' title='删除所选切片'", ui._tl_toolbar())
        self.assertIn('JSON，不含视频', PROJECT_JS)
        self.assertIn('段 · 合成 MP4', PROJECT_JS)
        self.assertIn('不合并切片', PROJECT_JS)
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
        self.assertEqual(buttons['export_btn']['title'], '导出剪辑表（JSON）')
        self.assertEqual(buttons['prep_start']['title'], '重跑会替换当前剪辑轨的切片')
        self.assertEqual(buttons['advanced_start']['title'], '从当前剪辑轨选片')
        for button in buttons.values():
            self.assertLessEqual(len(button['title']), 14)
            self.assertNotRegex(button['title'], '。|，|；|请|点击')


if __name__ == '__main__':
    unittest.main()
