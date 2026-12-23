"""离线设置回归：真实挂载、页面加载和提交，不启动服务器、设备或模型。"""
import asyncio
import contextlib
from importlib import util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class SettingsLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_OFFLINE='1', HIGHLIGHT_WIN_WARM='0',
                         GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1',
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio')), VLM_PROVIDER='kimi'))
        from highlight_agent.agent import config
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('no secret lookup')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        spec = util.spec_from_file_location('highlight_agent._layout_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.events = {f.name: f for f in cls.ui.app.fns.values()}

    def setUp(self):
        enter, ui = self.enterContext, self.ui
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.object(ui, '_SETTINGS_FILE', self.root / 'prefs.json'))
        enter(patch.dict(os.environ, KIMI_API_KEY='', OPENROUTER_API_KEY=''))
        self.network = enter(patch('urllib.request.urlopen', side_effect=AssertionError('offline')))
        self.save_env = enter(patch.object(ui, '_write_env'))
        self.switch = enter(patch.object(ui.config, 'set_provider', wraps=ui.config.set_provider))

    def tearDown(self):
        self.network.assert_not_called()

    def test_three_panels_default_task_and_private_inputs(self):
        ui = self.ui
        def panel(c):
            while c is not None and 'settings-panel' not in (getattr(c, 'elem_classes', None) or []):
                c = c.parent
            return c.elem_id
        controls = list(ui.app.blocks.values())
        navs = [c for c in controls if 'settings-nav-wrap' in (getattr(c, 'elem_classes', None) or [])]
        tabs = [('general', '通用'), ('prep', '预处理'), ('route', '高级处理')]
        self.assertCountEqual([panel(c) for c in navs], [key + '_pop_wrap' for key, _ in tabs])
        for nav in navs:
            self.assertEqual(re.findall(r'data-settings="(\w+)"[^>]*>([^<]+)</button>', nav.value), tabs)
            self.assertEqual(nav.value.count('aria-pressed="true"'), 1)
        self.assertNotIn('assess_pop_wrap', ui.NLE_JS + ui.NLE_CSS)
        heading, = [c for c in controls if getattr(c, 'elem_id', '') == 'assess_heading']
        self.assertEqual(heading.value, '**右键切片评估**')
        self.assertEqual(ui.assess_mode.label, '右键切片评估')
        self.assertFalse(ui.assess_mode.show_label)
        self.assertIn("data-m='assess'>AI 评估</div>", ui.NLE_JS)
        for c in [heading, ui.assess_mode, *ui.assess_fields, ui.assess_api_key]:
            self.assertEqual(panel(c), 'general_pop_wrap')
        self.assertEqual(panel(ui.api_key_in), 'route_pop_wrap')
        self.assertEqual(panel(ui.merge_encoder), 'prep_pop_wrap')
        self.assertEqual((ui.assess_mode.value, ui.assess_local.value), ('local', ui.WEMM))
        self.assertEqual((ui.route.value, ui.advanced_mode.value), ('本地小模型', '本地小模型'))
        self.assertFalse(hasattr(ui, 'auto'))
        self.assertEqual(ui.merge_encoder.value, ui._MERGE_ENCODER_DEFAULT)
        self.assertEqual(self.events['on_clip_assess'].inputs,
                         [ui.clip_assess, ui.tl_state, ui.assess_mode, ui.assess_local, ui.assess_provider,
                          ui.assess_model, ui.assess_model_owner, ui.assess_cursor])
        for box, name in [(ui.api_key_in, 'advanced_api_key'), (ui.assess_api_key, 'assess_api_key')]:
            self.assertEqual((box.elem_id, box.value, box.type, box.visible, box.interactive),
                             (name, '', 'password', False, True))
            self.assertIn('回车确认，仅本页有效', box.label)
            event, = [f for f in ui.app.fns.values() if box in f.inputs]
            self.assertEqual(event.targets, [(box._id, 'submit')])
            self.assertEqual(event.outputs, [box])
            self.assertEqual(event.api_visibility, 'private')
            self.assertFalse(event.queue)

    def test_notices_follow_context_on_input_and_page_restore(self):
        ui = self.ui
        previous = ui._restore_route()[ui.route_mode]
        for label in ('LLM Agent', '本地小模型', '运动增强 Agent', '本地小模型'):
            cloud = label != '本地小模型'
            changed = self.events['_select_route'].fn(label, previous)
            previous = changed[ui.route_mode]
            for updates in (changed, self.events['_restore_route'].fn()):
                self.assertIs(updates[ui.route_details]['visible'], not cloud)
                self.assertIs(updates[ui.wemm_batch]['visible'], not cloud)
                self.assertIs(updates[ui.route_summary]['visible'], cloud)
                self.assertEqual(updates[ui.route_summary]['value'], '向云端发送部分画面和文字，可能收费。' if cloud else '')
        for mode in ('cloud', 'local'):
            for updates in (self.events['_select_assess_mode'].fn(mode), self.events['_restore_route'].fn()):
                for field in (ui.assess_provider, ui.assess_api_key, ui.assess_model):
                    self.assertIs(updates[field]['visible'], mode == 'cloud')
                self.assertEqual(updates[ui.assess_model].get('info', ui.assess_model.info),
                                 '向云端发送部分画面，可能收费。')
        with patch.object(ui, '_SMART_CUT_HINT', '缺少依赖。'):
            for key in ('smart_cut', 'scene_cut', 'keyframe_cut', 'motion_cut'):
                changed = self.events['_select_prep_strategy'].fn(key)
                for updates in (changed, self.events['_restore_route'].fn()):
                    prefix = '缺少依赖。\n\n' if key == 'smart_cut' else ''
                    self.assertEqual(updates[ui.prep_desc]['value'], prefix + '重跑会替换当前剪辑轨的全部切片。')
        self.assertEqual(ui._route_state('unknown')['summary'], '请重新选择处理方式。')
        self.switch.assert_not_called()
        self.save_env.assert_not_called()

    def test_mounted_config_load_and_password_submit(self):
        import httpx
        ui = self.ui
        icons = {Path(ui._icon(name)) for name in ('settings', 'clapperboard', 'play', 'download', 'plus', 'x', 'reset')}
        self.assertEqual(set(map(Path, ui.app.allowed_paths)), {Path(ui.RUNS_DIR), *icons})
        self.assertTrue(all(path.is_file() and path.is_absolute() for path in icons))
        # 较早的编辑器依赖在 mount 时不置此标记；强制执行 6.34 的路径检查。
        self.enterContext(patch.object(ui.app, 'has_launched', True))
        # 页面恢复时仍为本地高级处理；评估不要求用户先切换高级处理。
        ui._save_settings(dict(assess_mode='cloud', assess_provider='openrouter'))
        marker = 'layout-test-only-credential'
        output = io.StringIO()

        async def exercise():
            origin = 'http://127.0.0.1:7860'
            def page(name):
                return ui.gr.Request(client={'host': '127.0.0.1'}, session_hash=name,
                                     headers={'host': '127.0.0.1:7860', 'origin': origin})
            active, other = page('layout'), page('another')
            self.addCleanup(ui._discard_page_keys, active)
            transport = httpx.ASGITransport(app=ui._fast, client=('127.0.0.1', 1234))
            async with httpx.AsyncClient(transport=transport, base_url=origin) as client:
                async def post(name, data, source=origin):
                    fn = self.events[name]
                    response = await client.post('/gradio_api/run/' + fn.api_name, headers={'origin': source},
                                                 json={'fn_index': fn._id, 'session_hash': 'layout', 'data': data})
                    self.assertEqual(response.status_code, 200, name)
                    self.assertNotIn(marker, response.text)
                    return dict(zip(fn.outputs, response.json()['data'], strict=True))
                self.assertEqual((await client.get('/')).status_code, 200)
                config = await client.get('/config')
                self.assertEqual(config.status_code, 200)
                for c in config.json()['components']:
                    if c['props'].get('elem_id') in ('advanced_api_key', 'assess_api_key'):
                        self.assertEqual(c['props']['type'], 'password')
                        self.assertFalse(c['props']['value'])
                view = await post('_restore_route', [])
                for button, title in [(ui.prep_cfg_btn, '预处理设置'), (ui.route_cfg_btn, '高级处理设置'),
                                      (ui.assess_cfg_btn, '设置')]:
                    self.assertEqual(view[button]['value'], title)
                    self.assertTrue(view[button]['interactive'])
                self.assertTrue(view[ui.assess_api_key]['visible'])
                self.assertFalse(view[ui.api_key_in]['visible'])
                args = [marker, 'openrouter', 'cloud', 'openrouter']
                for bad in ([marker, 'openrouter', 'local', 'openrouter'], [marker, 'openrouter', 'cloud', 'kimi']):
                    await post('_submit_assess_key', bad)
                    self.assertFalse(ui._page_api_key('openrouter', active))
                self.assertFalse(os.environ.get('OPENROUTER_API_KEY'))
                ack = await post('_submit_assess_key', args)
                self.assertEqual(ack[ui.assess_api_key]['value'], '')
                self.assertEqual(ack[ui.assess_api_key]['placeholder'], '已设置 · 30 分钟 · 未验证')
                self.assertIn('回车确认，仅本页有效', ui.assess_api_key.label)
                self.assertEqual(os.environ['OPENROUTER_API_KEY'], '')
                self.assertEqual(ui._page_api_key('openrouter', active), marker)
                self.assertFalse(ui._page_api_key('openrouter', other))
                self.assertEqual(ui.config.current_provider(), 'kimi')
                advanced = [marker + '-advanced', ui.PROVIDER_LABELS['kimi'], 'LLM Agent', None]
                await post('update_api_key', advanced)  # 尚未切到云端，State 不允许提交。
                self.assertFalse(os.environ.get('KIMI_API_KEY'))
                self.assertFalse(ui._page_api_key('kimi', active))
                ui._save_settings({'route': 'LLM Agent'})
                view = await post('_restore_route', [])
                self.assertTrue(view[ui.api_key_in]['visible'])
                self.assertEqual(view[ui.assess_api_key]['value'], '')
                await post('update_api_key', advanced, 'http://localhost:7777')
                self.assertFalse(os.environ.get('KIMI_API_KEY'))
                self.assertFalse(ui._page_api_key('kimi', active))
                ack = await post('update_api_key', advanced)
                self.assertEqual(ack[ui.api_key_in]['value'], '')
                self.assertEqual(ack[ui.api_key_in]['placeholder'], '已设置 · 30 分钟 · 未验证')
                self.assertIn('回车确认，仅本页有效', ui.api_key_in.label)
                self.assertEqual(os.environ['KIMI_API_KEY'], '')
                await post('_restore_route', [])
                self.assertEqual(ui._page_api_key('kimi', active), advanced[0])
                self.assertEqual(ui._page_api_key('openrouter', active), marker)
                self.assertFalse(ui._page_api_key('kimi', other))
                self.assertNotIn(marker, (await client.get('/config')).text)
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            asyncio.run(exercise())
        self.assertNotIn(marker, output.getvalue())
        self.assertNotIn(marker, ui._SETTINGS_FILE.read_text(encoding='utf-8'))
        self.save_env.assert_not_called()
        self.switch.assert_not_called()

    def test_provider_changes_offline_and_independent(self):
        ui = self.ui
        local = ui.gr.Request(client={'host': '127.0.0.1'}, headers={'origin': 'http://localhost', 'host': 'localhost'})
        remote = ui.gr.Request(client={'host': '192.0.2.1'}, headers={'origin': 'http://localhost', 'host': 'localhost'})
        for mode in ('cloud', 'local'):
            update = ui._select_assess_mode(mode)[ui.assess_api_key]
            self.assertEqual((update['visible'], update['value']), (mode == 'cloud', ''))
        for key in ['openrouter', 'kimi']:
            model, owner, blank = ui._select_assess_provider(key)
            self.assertEqual((owner, blank['value']), (key, ''))
            self.assertEqual(model['value'], ui.config.PROVIDERS[key]['model'])
        self.save_env.assert_not_called()
        self.switch.assert_not_called()
        label = ui.PROVIDER_LABELS['openrouter']
        ui.update_api_key('not-a-real-key', label, 'LLM Agent', True, remote)
        ui._submit_assess_key('not-a-real-key', 'openrouter', 'cloud', 'openrouter', remote)
        ui.update_api_key('not-a-real-key', 'invalid', 'LLM Agent', True, local)
        self.assertFalse(os.environ.get('OPENROUTER_API_KEY') or os.environ.get('KIMI_API_KEY'))
        blank, model, _ = ui.switch_provider(label, 'LLM Agent', True, local)
        self.assertEqual(blank['value'], '')
        self.assertEqual(model['value'], ui.config.PROVIDERS['openrouter']['model'])
        self.assertEqual(ui._restore_route()[ui.assess_provider]['value'], 'kimi')
        self.save_env.assert_called_once_with('VLM_PROVIDER', 'openrouter')
        self.assertEqual(self.events['fetch_models'].targets, [(ui.model_refresh._id, 'click')])

    def test_no_session_or_remote_cannot_submit_or_read_page_keys(self):
        ui = self.ui
        def page(session, host='127.0.0.1', origin='http://localhost'):
            return ui.gr.Request(session_hash=session, client={'host': host},
                                 headers={'host': 'localhost', 'origin': origin})
        local = page('valid')
        self.addCleanup(ui._discard_page_keys, local)
        ui.update_api_key('original', ui.PROVIDER_LABELS['kimi'], 'd', True, local)
        for req in (None, page(None), page(''), page('  '), page('valid', '192.0.2.1'),
                    page('valid', origin='http://localhost:9999')):
            self.assertFalse(ui._page_api_key('kimi', req))
            for ack in (ui.update_api_key('replacement', ui.PROVIDER_LABELS['kimi'], 'd', True, req),
                        ui._submit_assess_key('replacement', 'kimi', 'cloud', 'kimi', req)):
                self.assertEqual(ack['value'], '')
                self.assertNotIn('已设置', ack['placeholder'])
                self.assertNotIn('replacement', str(ack))
            self.assertEqual(ui._page_api_key('kimi', local), 'original')
            self.assertEqual(os.environ['KIMI_API_KEY'], '')
        ui._discard_page_keys(local)
        self.assertFalse(ui._page_api_key('kimi', local))

    def test_page_keys_bounded_and_expire_without_more_requests(self):
        ui = self.ui
        self.enterContext(patch.dict(ui._PAGE_KEYS, clear=True))
        self.enterContext(patch.object(ui, '_PAGE_KEY_LIMIT', 2))
        self.enterContext(patch.object(ui, '_page_key_timer', None))
        timer = self.enterContext(patch.object(ui.threading, 'Timer'))
        clock = self.enterContext(patch.object(ui, 'time'))
        clock.monotonic.return_value = 100
        for name in ('a', 'b', 'c'):
            page = ui.gr.Request(session_hash=name, client={'host': '127.0.0.1'},
                                 headers={'host': 'localhost', 'origin': 'http://localhost'})
            ui._submit_assess_key('marker-' + name, 'kimi', 'cloud', 'kimi', page)
        self.assertEqual(set(ui._PAGE_KEYS), {('b', 'kimi'), ('c', 'kimi')})
        timer.assert_called_once()
        timer.return_value.start.assert_called_once()
        delay, cleanup = timer.call_args.args
        self.assertEqual(delay, ui._PAGE_KEY_TTL)
        clock.monotonic.return_value += delay
        cleanup()
        self.assertFalse(ui._PAGE_KEYS)
        self.assertIsNone(ui._page_key_timer)

    def test_merge_switch_precedes_collapsible_parameters_but_maximum_stays_available(self):
        ui = self.ui
        params = (ui.min_clip_d, ui.merge_encoder, ui.prep_target_clips, ui.merge_threshold)

        # 按实际布局树遍历：父容器收起时，其子控件也不可见。
        def visible(root, updates):
            if updates.get(root, {}).get('visible', root.visible):
                yield root
                for child in getattr(root, 'children', ()):
                    yield from visible(child, updates)

        panel, = [c for c in ui.app.blocks.values() if getattr(c, 'elem_id', None) == 'prep_pop_wrap']
        switch = self.events['_select_merge_enabled']
        ui._save_settings(dict(min_clip_d=3., max_clip_d=20.))
        for enabled in (False, True, False):
            changed = dict(zip(switch.outputs, switch.fn(enabled, ui.merge_encoder.value), strict=True))
            restored = self.events['_restore_route'].fn()
            self.assertEqual(restored[ui.max_clip_d]['value'], 20.)
            for updates in (changed, restored):
                shown = list(visible(panel, updates))
                self.assertLess(shown.index(ui.max_clip_d), shown.index(ui.merge_enabled))
                self.assertIsNot(updates.get(ui.max_clip_d, {}).get('interactive', ui.max_clip_d.interactive), False)
                for control in params:
                    self.assertEqual(control in shown, enabled, control.label)
                    if enabled:
                        self.assertLess(shown.index(ui.merge_enabled), shown.index(control), control.label)
                        self.assertIn(control, visible(ui.merge_options, updates), control.label)

    def test_no_merge_preserves_values_and_ignores_target_at_click(self):
        ui = self.ui
        self.assertNotIn(('不合并', 'none'), ui.merge_encoder.choices)
        saved = dict(min_clip_d=3., merge_threshold=.82, prep_target_clips=11)
        thresholds = {'mobilenet': .991, 'viclip': .82}
        ui._save_settings(dict(saved, merge_encoder='none'))
        change = self.events['_select_merge_enabled']
        self.assertEqual(change.targets, [(ui.merge_enabled._id, 'input')])
        self.assertEqual(change.inputs, [ui.merge_enabled, ui.merge_encoder])
        self.assertEqual(change.outputs, [ui.merge_options, ui.merge_minimum, ui.min_clip_d])
        for enabled, encoder in [(True, 'viclip'), (False, 'viclip'), (True, 'viclip'),
                                 (True, 'mobilenet'), (False, 'mobilenet')]:
            options, column, minimum = change.fn(enabled, encoder)
            self.assertEqual((options['visible'], column['visible'], minimum['interactive']), (enabled,) * 3)
            self.assertNotIn('value', minimum)
            self.assertNotIn('info', minimum)
            view = ui._restore_route()
            self.assertIs(view[ui.merge_enabled]['value'], enabled)
            self.assertEqual(view[ui.merge_encoder]['value'], encoder)
            self.assertIs(view[ui.merge_options]['visible'], enabled)
            self.assertIs(view[ui.merge_minimum]['visible'], enabled)
            self.assertIs(view[ui.min_clip_d]['interactive'], enabled)
            self.assertNotIn('info', view[ui.min_clip_d])
            self.assertEqual(view[ui.merge_threshold]['value'], thresholds[encoder])
            self.assertEqual(ui._load_settings(), dict(saved, merge_enabled=enabled, merge_encoder=encoder,
                                                      merge_thresholds=thresholds, merge_threshold=thresholds[encoder]))
        enter = self.enterContext
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui.accel, 'bind'))
        device = enter(patch.object(ui.device_ui, 'check_device'))
        enter(patch.object(ui.device_ui, 'usage', return_value=''))
        enter(patch.object(ui.scene_ui, 'measure_final', return_value={}))
        video = str(self.root / 'unused.mp4')
        task = dict(id='task', active_track=1, video_path=video, tracks=[dict(id=1, kind='source', clips=[])])
        state = dict(active_task='task', tasks=[task])
        enter(patch.object(ui, 'send_to_editing', return_value={ui.tl_state: state}))
        stats = dict(merge=dict(disabled=True, encoder=None, before=6, after=6, elapsed_ms=0),
                     n_segments=6, strategy_label='scene_cut', proxy=str(self.root),
                     removed_sec=dict(black=0, freeze=0, blur=0), removed_total=0,
                     orig_duration=12, clean_duration=12, avg_clip_len=2,
                     mapping_path=None, segments_path=None, clips_path=None)
        backend = enter(patch.object(ui, 'preprocess_video', return_value=stats))
        click = self.events['run_preprocess']
        for encoder, count in [('none', 11), ('viclip', 11), ('mobilenet', None), ('viclip', -1)]:
            values = {ui.video: video, ui.tl_state: state, ui.p_strategy: 'scene_cut', ui.min_clip_d: 3.,
                      ui.merge_enabled: encoder == 'none', ui.merge_encoder: encoder, ui.prep_target_clips: count}
            backend.reset_mock()
            progress = Mock()
            updates = list(click.fn(*(values.get(c, c.value) for c in click.inputs), progress))
            for button in (ui.start_btn, ui.render_btn, ui.export_btn):
                self.assertFalse(updates[0][button]['interactive'])
                self.assertEqual(updates[0][button]['value'], button.value)
                self.assertEqual(updates[-1][button]['value'], button.value)
            backend.assert_called_once()
            self.assertIs(device.call_args.kwargs['model'], False)
            self.assertEqual(backend.call_args.kwargs['min_clip_d'], 0.)
            self.assertEqual(backend.call_args.kwargs['merge_encoder'], 'none')
            self.assertEqual(backend.call_args.kwargs['target_clips'], 0)
            logs = str([u.get(ui.log_all) for u in updates]) + str(progress.call_args_list)
            self.assertIn('不合并', logs)
            self.assertIn('画面去重：关闭', logs)
            self.assertNotIn('切片可在时间轴上编辑', logs)
            self.assertNotRegex(logs, '目标|未调用|降级|视觉合并')

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_client_switch_wipes_unconfirmed_input_and_masks_hidden_target(self):
        ui = self.ui
        click = self.events['run_preprocess']
        sample = {ui.merge_enabled: True, ui.merge_encoder: 'none', ui.prep_target_clips: 12}
        values = [sample.get(c) for c in click.inputs]
        payload = [ui.NLE_JS, self.events['switch_provider'].js, self.events['_select_assess_provider'].js,
                   self.events['_select_assess_mode'].js, click.js, values]
        script = r'''
        const assert = require('node:assert/strict'), vm = require('node:vm');
        const [src, adv, assess, mode, prep, values] = JSON.parse(require('fs').readFileSync(0,'utf8'));
        let resets = [];
        const window={addEventListener(){}};
        const document={documentElement:{dataset:{}},getElementById:()=>null,addEventListener(){},querySelectorAll:()=>[],
          querySelector(s){if(!s.endsWith('input[type="password"]'))return null;
            return {set value(x){assert.equal(x,'');},get value(){throw Error('read password');},
              dispatchEvent(e){assert.equal(e.type,'input');resets.push(s.split(' ')[0]);}};}};
        vm.runInNewContext(src,{window,document,Event,setInterval(){},clearInterval(){},setTimeout(){},clearTimeout(){}});
        globalThis.NLE=window.NLE;
        const popup = src.match(/function showPopup\s*\([^)]*\)\s*\{[\s\S]*?\n\s*function /)?.[0] || '';
        for(const id of ['advanced_api_key','assess_api_key'])
          assert.ok(popup.includes('clearKey') && popup.includes(id));
        const js=s=>eval('('+s+')');
        assert.deepEqual(js(adv)('x','y',null,'extra'),['x','y',null]);
        assert.deepEqual(js(assess)('kimi','extra'),['kimi']);
        assert.deepEqual(js(mode)('local','extra'),['local']);
        assert.deepEqual(resets,['#advanced_api_key','#assess_api_key','#assess_api_key']);
        assert.equal(js(prep)(...values).at(-2),0);
        assert.equal(values.at(-2),12);
        values[values.length-3]='viclip'; assert.deepEqual(js(prep)(...values),values);
        values[values.length-1]=false;
        for (const count of [12, -1, null]) {
          values[values.length-2]=count;
          assert.deepEqual(js(prep)(...values).slice(-3), ['viclip', 0, false]);
          assert.equal(values.at(-2),count);
        }
        '''
        subprocess.run(['node', '-e', script], input=json.dumps(payload), encoding='utf-8', check=True, timeout=10)
