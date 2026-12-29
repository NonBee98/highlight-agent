"""离线走完 Gradio 点击、场景后端和 HTTP 请求构造；不打开模型、视频或套接字。"""
import asyncio
from functools import partial
from importlib import import_module, util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class CloudBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(home, 'gradio')),
                         VLM_PROVIDER='kimi', VLM_MODEL='wrong-global', KIMI_MODEL='page-default'))
        from highlight_agent.agent import config
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        spec = util.spec_from_file_location('highlight_agent._binding_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        cls.addClassCleanup(sys.modules.pop, spec.name, None)
        sys.modules[spec.name] = cls.ui
        spec.loader.exec_module(cls.ui)
        cls.click = next(f for f in cls.ui.app.fns.values() if f.name == 'run_agent')

    def setUp(self):
        import httpx
        from highlight_agent.advanced import scene_backend, scene_highlight
        ui, enter = self.ui, self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.request = ui.gr.Request(client={'host': '127.0.0.1'}, session_hash='page',
                                     headers={'host': 'localhost', 'origin': 'http://localhost'})
        self.other = ui.gr.Request(client={'host': '127.0.0.1'}, session_hash='page-B',
                                   headers={'host': 'localhost', 'origin': 'http://localhost'})
        for page in (self.request, self.other):
            self.addCleanup(ui._discard_page_keys, page)
        self.a, self.b = ui.PROVIDER_LABELS['kimi'], ui.PROVIDER_LABELS['openrouter']
        enter(patch.dict(os.environ, KIMI_API_KEY='', OPENROUTER_API_KEY='dummy-B',
                         VLM_BASE_URL='https://override.invalid/v1', VLM_API_KEY='dummy-global',
                         DEEPSEEK_API_KEY='dummy-cheap', OPENAI_CUSTOM_HEADERS='X-Unwanted: extra',
                         HTTPS_PROXY='https://proxy.invalid'))
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui, '_write_env'))
        enter(patch('socket.socket.connect', side_effect=AssertionError('offline')))
        enter(patch('urllib.request.urlopen', side_effect=AssertionError('offline')))
        enter(patch.object(ui.accel, 'bind'))
        enter(patch.object(ui.scene_ui, 'checked_edl', return_value=[]))
        enter(patch.object(scene_backend, '_SceneCloud', side_effect=AssertionError('global client')))
        enter(patch.object(scene_backend, '_cloud_images', side_effect=lambda req, *_: [req['video']]))
        self.engine = enter(patch.object(scene_highlight, 'run_scene', side_effect=self.scene))
        self.requests = []
        self.reply = lambda _: httpx.Response(200, json={'choices': [{'message': {'content': '正常'}}]})

        def send(request):
            self.requests.append(request)
            return self.reply(request)

        offline = partial(httpx.Client, transport=httpx.MockTransport(send))
        self.clients = enter(patch('httpx.Client', side_effect=offline))

    def scene(self, clips, ask, **options):
        ask('看图', ids=[1], stage=2, max_new_tokens=192)
        os.environ.update(VLM_PROVIDER='zhipu', VLM_MODEL='changed', DEEPSEEK_API_KEY='changed')
        ask('文本', ids=[], stage=3, max_new_tokens=256)
        return dict(edl=[], warnings=[], summary='', scenes=[], scene_count=0,
                    reviews=[dict(idx=c['idx'], description='画面', physical=dict(c['physical']),
                                  scene_id=0, decision='待复核') for c in clips])

    def start(self, label, model, route='d', tid='task1', request=None, *, blocked=False):
        from gradio.helpers import special_args
        ui = self.ui
        path = self.root / tid
        path.write_bytes(tid.encode())
        video = str(path)
        clip = dict(idx=1, start=0, end=2, physical=dict(blur='低', motion='中', shake='低'))
        prep = dict(video=video, stamp=ui.scene_ui._stamp(video), task_id=tid, track_id='t2', seams=(), clips=[clip])
        track = ui.Track('t2', '剪辑1', 'edit', ui.scene_ui.prep_edl(prep))
        task = ui.Task(tid, '项目', video, duration=2, active_track='t2',
                       tracks=[ui._source_track(), track], track_seq=2).to_dict()
        task['_scene_prep'] = prep
        state = dict(active_task=tid, tasks=[task], _source={'video': video})
        values = {ui.video: video, ui.tl_state: state, ui.route: route,
                  ui.provider: label, ui.model_sel: model}
        args, *_ = special_args(self.click.fn, [values.get(c, c.value) for c in self.click.inputs],
                               request=self.request if request is None else request)
        stream = self.click.fn(*args)
        self.addCleanup(stream.close)
        if blocked:
            count = len(self.requests)
            updates = str(list(stream))
            self.assertIn('已有项目正在处理', updates)
            self.assertNotIn('dummy-', updates)
            self.assertEqual(len(self.requests), count)
            self.assertNotIn(tid, ui._TASK_JOBS)
            return
        self.assertIn(ui.start_btn, next(stream))
        return stream

    def complete(self, stream):
        updates = str(list(stream))
        self.assertIn('未选出精彩片段', updates)
        self.assertNotIn('dummy-', updates)
        self.assertFalse(self.ui._TASK_JOBS)

    def check_calls(self, owner, model, marker, offset=0):
        url = self.ui.config.PROVIDERS[owner]['base_url'] + '/chat/completions'
        pair = self.requests[offset:offset+2]
        self.assertEqual(len(pair), 2)
        for req, tokens in zip(pair, [192, 256]):
            self.assertEqual((req.method, str(req.url)), ('POST', url))
            self.assertEqual(req.headers['Authorization'], 'Bearer ' + marker)
            self.assertNotIn('X-Unwanted', req.headers)
            body = json.loads(req.content)
            self.assertEqual((body['model'], body['max_tokens']), (model, tokens))
            self.assertIsInstance(body['messages'][0]['content'], list if tokens == 192 else str)
        for call in self.clients.call_args_list:
            self.assertIs(call.kwargs['trust_env'], False)
            self.assertIs(call.kwargs['follow_redirects'], False)

    def test_interleaved_pages_keep_click_account_model_and_route(self):
        ui = self.ui
        self.assertEqual(self.click.inputs[-5:], [ui.provider, ui.model_sel, ui.advanced_overwrite_track,
                                                  ui.wemm_batch, ui.wemm_selection])
        self.assertNotIn(ui.api_key_in, self.click.inputs)
        self.assertEqual(ui.model_sel.value, 'page-default')
        self.assertEqual(ui._model_choices('kimi')['value'], 'page-default')
        ui.update_api_key('dummy-A', self.a, 'd', True, self.request)
        ui.switch_provider(self.b, 'e', True, self.request)
        a = self.start(self.a, 'custom-A', route='云端')  # 甲仍显示 A，进程偏好已经是 B。
        ui.update_api_key('dummy-new', self.a, 'd', True, self.request)
        ui.select_model('new-A', self.a)
        self.start(self.b, 'org/custom-B', 'e', 'task2', blocked=True)
        self.complete(a)
        b = self.start(self.b, 'org/custom-B', 'e', 'task2')
        ui.switch_provider(self.a, 'd', True, self.request)
        self.complete(b)
        self.assertEqual(len(self.requests), 4)
        self.check_calls('kimi', 'custom-A', 'dummy-A')
        self.check_calls('openrouter', 'org/custom-B', 'dummy-B', 2)
        self.assertFalse(ui._TASK_JOBS)

    def test_unified_cloud_and_aliases_keep_local_only_guard(self):
        ui = self.ui
        remote = ui.gr.Request(client={'host': '192.0.2.1'}, session_hash='remote',
                               headers={'host': 'localhost', 'origin': 'http://localhost'})
        with patch.object(ui, '_page_api_key', side_effect=AssertionError('no lookup')):
            for route in ('云端', 'LLM Agent', '运动增强 Agent', 'D', 'E'):
                updates = list(ui.run_agent(None, route, 0, 1, 10, False, None, request=remote))
                self.assertIn('本机编辑器', str(updates))
        self.clients.assert_not_called()
        self.engine.assert_not_called()

    def test_same_provider_pages_share_only_with_own_panel_and_refresh(self):
        ui = self.ui
        os.environ['KIMI_API_KEY'] = 'dummy-preset'
        with patch('os.putenv', side_effect=AssertionError('no process environment writes')) as putenv:
            ui.update_api_key('dummy-page-A', self.a, 'd', True, self.request)
            self.assertEqual(ui._page_api_key('kimi', self.other), 'dummy-preset')
            ui._submit_assess_key('dummy-page-B', 'kimi', 'cloud', 'kimi', self.other)
            putenv.assert_not_called()
        for page, marker in [(self.request, 'dummy-page-A'), (self.other, 'dummy-page-B')]:
            self.assertEqual(ui._page_api_key('kimi', page), marker)
            self.assertEqual(ui._page_api_key('openrouter', page), 'dummy-B')
            self.assertNotIn('dummy-', str(ui.fetch_models(self.a, 'd', True, page)))
            self.assertEqual(self.requests[-1].method, 'GET')
            self.assertEqual(self.requests[-1].headers['Authorization'], 'Bearer ' + marker)
        self.assertEqual(len(self.requests), 2)
        a = self.start(self.a, 'model-a')
        self.start(self.a, 'model-b', 'e', 'task2', self.other, blocked=True)
        ui._submit_assess_key('dummy-next', 'kimi', 'cloud', 'kimi', self.request)
        self.complete(a)
        b = self.start(self.a, 'model-b', 'e', 'task2', self.other)
        ui._discard_page_keys(self.other)
        self.assertEqual(ui._page_api_key('kimi', self.request), 'dummy-next')
        self.assertEqual(ui._page_api_key('kimi', self.other), 'dummy-preset')
        self.assertEqual(os.environ['KIMI_API_KEY'], 'dummy-preset')
        self.complete(b)
        self.check_calls('kimi', 'model-a', 'dummy-page-A', 2)
        self.check_calls('kimi', 'model-b', 'dummy-page-B', 4)
        self.assertEqual(len(self.requests), 6)
        ui._write_env.assert_not_called()

    def assess(self, page):
        from gradio.helpers import special_args
        ui = self.ui
        fn = next(f for f in ui.app.fns.values() if f.name == 'on_clip_assess')
        path = self.root / 'clip'
        path.write_bytes(b'clip')
        clip = dict(start=0, end=2)
        track = dict(id='edit', kind='edit', clips=[clip])
        task = dict(id='target', video_path=str(path), duration=2, active_track='edit', tracks=[track])
        state = dict(active_task='target', tasks=[task])
        text = json.dumps(dict(task_id='target', track_id='edit', idx=0, n=1, **clip))
        args, *_ = special_args(fn.fn, [text, state, 'cloud', ui.WEMM, 'kimi', 'vision', 'kimi', {}], request=page)
        stream = fn.fn(*args)
        self.addCleanup(stream.close)
        first = next(stream)
        self.assertIn(ui.assess_cfg_btn, first)
        self.assertNotIn('dummy-', str(first))
        return stream

    def test_assessment_freezes_page_preset_and_absence_before_first_yield(self):
        ca = import_module('highlight_agent.advanced.clip_assessment')
        ui = self.ui
        media = self.enterContext(patch.object(ca, '_media', return_value=(b'image', 'prompt')))
        cloud = self.enterContext(patch.object(ca, '_cloud', side_effect=ca.AssessmentError('offline-stop')))
        ui.update_api_key('dummy-other', self.a, 'd', True, self.other)
        missing = self.assess(self.request)
        ui.update_api_key('dummy-late', self.a, 'd', True, self.request)
        os.environ['KIMI_API_KEY'] = 'dummy-preset'
        self.assertIn('API Key', str(list(missing)))
        media.assert_not_called()
        cloud.assert_not_called()
        for page, expected in [(self.other, 'dummy-other'), (self.request, 'dummy-late'),
                               (self.request, 'dummy-preset')]:
            stream = self.assess(page)
            ui._submit_assess_key('dummy-replaced', 'kimi', 'cloud', 'kimi', page)
            if expected == 'dummy-preset':
                os.environ['KIMI_API_KEY'] = 'dummy-new-env'
            updates = str(list(stream))
            self.assertIn('offline-stop', updates)
            self.assertNotIn('dummy-', updates)
            cloud.assert_called_once()
            self.assertEqual(cloud.call_args.args[:2], ((ui.config.PROVIDERS['kimi']['base_url'], expected), 'vision'))
            cloud.reset_mock()
            ui._discard_page_keys(page)
        self.assertFalse(ui._TASK_JOBS)

    def test_base_url_only_cannot_redirect_submitted_key(self):
        for name in ('VLM_API_KEY', 'VLM_MODEL', 'DEEPSEEK_API_KEY'):
            os.environ.pop(name, None)
        self.ui.update_api_key('dummy-A', self.a, 'd', True, self.request)
        list(self.start(self.a, 'page-default'))
        self.check_calls('kimi', 'page-default', 'dummy-A')

    def test_missing_or_invalid_selection_never_falls_back(self):
        clip_assessment = import_module('highlight_agent.advanced.clip_assessment')
        with self.assertRaisesRegex(clip_assessment.AssessmentError, '通用 → 右键切片评估'):
            clip_assessment._cloud_settings('kimi', 'model')
        self.ui._submit_assess_key('dummy-other', 'kimi', 'cloud', 'kimi', self.other)
        self.ui.fetch_models(self.a, 'd', True, self.request)
        for label, model in [(self.a, 'model'), ('unknown', 'model'), (self.b, ''), (self.b, 'bad\nmodel')]:
            stream = self.start(label, model)
            self.ui.update_api_key('dummy-after-click', self.a, 'd', True, self.request)
            os.environ['KIMI_API_KEY'] = 'dummy-late'
            self.assertIn('API Key', str(list(stream)))
        self.engine.assert_not_called()
        self.clients.assert_not_called()

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_no_redirect_or_key_echo_in_results_cache_and_audit(self):
        import httpx
        ui = self.ui
        for status in (307, 200):
            self.reply = lambda _: httpx.Response(status, headers={'Location': 'https://other.invalid'}, json={
                'choices': [{'message': {'content': r'dummy-\u0042'}}], 'data': [{'id': 'dummy-B'}]})
            updates = list(self.start(self.b, 'model'))
            self.assertIn('场景分析失败', str(updates))
            self.assertNotIn('dummy-', str(updates))
            ui.fetch_models(self.b, 'd', True, self.request)
            self.assertNotIn('dummy-', str(ui._MODEL_CACHE))
        base = ui.config.PROVIDERS['openrouter']['base_url']
        self.assertEqual([str(r.url) for r in self.requests], [base + '/chat/completions', base + '/models'] * 2)
        audits = list(self.root.glob('scene-*/calls.jsonl'))
        self.assertEqual(len(audits), 2)
        for audit in audits:
            self.assertNotIn('dummy-', audit.read_text(encoding='utf-8'))
        self.assertFalse(list(self.root.glob('scene-*/result.json')))

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_transport_failure_does_not_expose_exception_or_retry(self):
        def fail(_):
            raise RuntimeError('dummy-B')

        self.reply = fail
        updates = str(list(self.start(self.b, 'model')))
        self.assertIn('场景分析失败', updates)
        self.assertNotIn('dummy-', updates)
        self.assertEqual(len(self.requests), 1)
        audit, = self.root.glob('scene-*/calls.jsonl')
        self.assertNotIn('dummy-', audit.read_text(encoding='utf-8'))
