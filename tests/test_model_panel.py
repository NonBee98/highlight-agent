"""Offline, in-process tests for the model settings controls and log bridge."""
import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec('gradio'), 'requires editor GUI')
class ModelPanel(unittest.TestCase):
    def setUp(self):
        import gradio as gr
        from highlight_agent.frontend import weight_ui as ui
        self.ui, self.gr = ui, gr
        enter = self.enterContext
        enter(patch.dict(os.environ, HIGHLIGHT_PORTABLE='0', HIGHLIGHT_OFFLINE='0'))
        enter(patch.dict(ui._active, {}, clear=True))
        self.can_install = enter(patch.object(ui.bootstrap, 'can_install_ai', return_value=True))
        self.bootstrap = enter(patch.object(ui.bootstrap, 'install_ai', return_value='cpu'))
        self.phase = enter(patch.object(ui.runtime_setup, 'snapshot', return_value=('idle', '')))
        self.start = enter(patch.object(ui.runtime_setup, 'start'))
        self.mobile = enter(patch.object(ui.model_fetch, 'mobile_status', return_value='MobileNet 已就位'))
        self.status = enter(patch.object(ui.model_fetch, 'status', return_value='缺少权重 <img>'))
        self.real_install = ui.model_fetch.install
        self.install = enter(patch.object(ui.model_fetch, 'install'))
        self.local = gr.Request(session_hash='mine', local=True)
        self.other = gr.Request(session_hash='other', local=True)
        self.remote = gr.Request(session_hash='mine', local=False)

    def panel(self):
        with self.gr.Blocks(analytics_enabled=False) as self.app:
            self.ui.panel(lambda req: req.local)
        self.events = {f.name: f for f in self.app.fns.values()}
        self.components = {c.elem_id: c for c in self.app.blocks.values() if getattr(c, 'elem_id', None)}
        self.sessions = {}
        return {k: f.fn for k, f in self.events.items()}

    async def call(self, name, *inputs, request=None):
        from gradio.state_holder import SessionState
        req = request or self.local
        if req.session_hash not in self.sessions:
            self.sessions[req.session_hash] = SessionState(self.app)
        result = await self.app.process_api(self.events[name], list(inputs), request=req,
                                            state=self.sessions[req.session_hash], session_hash=req.session_hash)
        return result['data']

    def test_open_checks_only_and_rejects_untrusted_requests(self):
        fn = self.panel()
        self.assertIs(self.ui._active, self.ui.model_fetch.active)
        self.assertIs(self.ui._guard, self.ui.model_fetch.guard)
        for suffix in ('progress', 'note', 'status', 'install', 'refresh', 'model', 'cancel', 'notice', 'location'):
            self.assertIn('weight_' + suffix, self.components)
        self.assertEqual(self.events['fetch'].trigger_after, self.events['begin_fetch']._id)
        self.assertIs(self.events['weight_tick'].outputs[0], self.components['weight_progress'])
        self.assertIs(self.events['weight_tick'].outputs[1], self.components['weight_notice'])
        self.assertFalse(self.events['weight_tick'].queue)
        self.assertFalse(self.events['stop'].queue)
        self.assertFalse(self.events['install_runtime'].inputs)
        self.assertTrue(all(f.api_visibility == 'private' for f in self.events.values()))
        summary, picker = fn['refresh'](self.local)
        self.assertIn('&lt;img&gt;', summary)
        self.assertEqual(picker['value'], 'viclip')
        fn['refresh_runtime'](self.local)
        for req in (self.remote, self.gr.Request(session_hash='', local=True), None):
            self.assertIn('本机', fn['fetch']('mobile', req)[1])
            self.assertIn('本机', fn['install_runtime'](req)[1])
            self.assertEqual(fn['weight_tick']({'meter': 'private'}, req)[0], self.gr.skip())
        for key in (None, [], '../mobile', 'https://invalid.example'):
            self.assertIn('本机', fn['fetch'](key, self.local)[1])
        self.install.assert_not_called()
        self.bootstrap.assert_not_called()
        self.start.assert_not_called()

    def test_download_notice_follows_mode_without_a_help_section(self):
        fn = self.panel()
        self.phase.return_value = ('ready', 'AI 组件已就绪')
        for offline, text in [(False, '缺少模型时自动下载，不上传素材。'), (True, '离线模式，不自动下载。')]:
            with patch.object(self.ui.bootstrap, 'offline_requested', return_value=offline):
                for key in ('mobile', 'viclip', 'wemm'):
                    markup = fn['show_location'](key, {}, self.local)
                    self.assertIn(f'<div id="weight_info">{text}</div>', markup)
                    self.assertIn('请勿覆盖同名文件', markup)
                    self.assertNotRegex(markup, '使用说明|AI 组件已就绪|预留|请勿退出')
        self.phase.return_value = ('idle', '')
        for key in ('viclip', 'wemm'):
            markup = fn['show_location'](key, {}, self.local)
            self.assertIn('需安装 AI 组件', markup)
            self.assertIn('GB', markup)
            self.assertIn('请勿退出', markup)
        self.assertNotIn('AI 组件', fn['show_location']('mobile', {}, self.local))
        self.install.assert_not_called()
        self.bootstrap.assert_not_called()

    def test_only_current_model_status_visible_and_failure_follows_selection(self):
        self.mobile.return_value = 'MobileNet 缺少权重，需下载约 10.3 MB'
        self.status.side_effect = lambda k: ('ViCLIP 文件已就位，加载时完整校验' if k == 'viclip' else
                                             'WeMM-Video-2B 缺少 10 个文件，需下载约 4500 MB')
        fn = self.panel()
        self.assertFalse(self.components['weight_note'].value)
        box = {}
        status, picker = fn['refresh'](self.local, box)
        self.assertEqual((status, picker['value']), ('待下载 · 约 10.3 MB', 'mobile'))
        self.assertEqual(fn['choose_weight']('wemm', box, self.local), ('待下载 · 约 4500 MB', ''))
        status, picker = fn['refresh'](self.local, box)
        self.assertEqual((status, picker), ('待下载 · 约 4500 MB', self.gr.skip()))
        guide = fn['show_location']('wemm', box, self.local)
        self.assertIn('data-model="wemm"', guide)
        self.assertIn('待下载 · 约 10.3 MB', guide.split('id="weight_others"')[1])
        self.assertNotIn(status, guide)
        self.install.assert_not_called()
        self.install.side_effect = TimeoutError('private')
        _, error = fn['fetch']('wemm', self.local, box=box)
        self.assertIn('超时', error)
        self.assertIn('重试下载', error)
        self.assertEqual(error.count('<a '), 1)
        self.assertEqual(fn['clear_receipt'](box, self.local), (self.gr.skip(), self.gr.skip()))
        self.assertEqual(fn['choose_weight']('viclip', box, self.local), ('文件已齐全', ''))
        self.assertEqual(fn['choose_weight']('wemm', box, self.local)[1], error)
        self.assertEqual(fn['choose_weight']('wemm', box, self.remote), ('', ''))

    def test_location_only_on_authorized_events_not_in_config_or_log(self):
        import httpx
        marker = 'private-location-42'
        root = Path(tempfile.gettempdir()).resolve() / marker
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(root), HIGHLIGHT_RUNTIME_ROOT=str(root)))
        # Linux freezes its two weight roots at import; exercise the same marker there as on Windows.
        self.enterContext(patch.dict(self.ui.model_guide.wm._ROOTS, viclip=root / 'viclip',
                                     wemm=root / 'models/WeMM-Video-2B'))
        renderer = self.enterContext(patch.object(self.ui.model_guide, 'location', wraps=self.ui.model_guide.location))
        fn = self.panel()
        location = self.components['weight_location']
        self.assertFalse(location.value)
        self.assertEqual(self.components['weight_install'].value, '下载或检查')
        self.assertEqual(self.components['weight_refresh'].value, '检查状态')
        self.assertEqual(self.components['weight_cancel'].value, '取消下载')
        self.assertFalse(any(location in f.inputs for f in self.app.fns.values()))
        guides = [f for f in self.app.fns.values() if location in f.outputs]
        self.assertEqual({f.trigger_after for f in guides},
                         {None, self.events['refresh']._id, self.events['fetch']._id})
        for request in (self.remote, self.gr.Request(session_hash='', local=True), None):
            self.assertEqual(fn['show_location']('mobile', {}, request), '')
        for key in ('../assets', 'https://invalid.example', None, []):
            self.assertEqual(fn['show_location'](key, {}, self.local), '')
        renderer.assert_not_called()

        async def check_config(client):
            response = await client.get('/config')
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(marker, response.text)

        async def run():
            # Exercise the real ASGI /config route without launching a server.
            transport = httpx.ASGITransport(app=self.app.app)
            async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
                await check_config(client)
                await self.call('refresh', None, None)
                page, = await self.call('show_location', 'mobile', None)
                self.assertIn(str(Path(self.ui.model_guide.__file__).parent / 'agent'), page)
                self.assertIn('内置模型，无需下载', page)
                self.assertNotIn('id="weight_manual" open', page)
                self.assertNotIn('https://download.pytorch.org/', page)
                self.install.assert_not_called()
                # Only the external models offer a manual download. Use the actual bound location here.
                await self.call('choose_weight', 'viclip', None)
                page, = await self.call('show_location', 'viclip', None)
                self.assertIn(str(root / 'viclip'), page)
                self.install.side_effect = TimeoutError(str(root))
                await self.call('begin_fetch', 'viclip', None)
                status, error = await self.call('fetch', None, None)
                self.assertIn('超时', error)
                self.assertIn('手动下载', error)
                official = self.ui.model_guide._PAGES['viclip']
                self.assertTrue(official.startswith('https://huggingface.co/'))
                self.assertIn(official, error)
                page, = await self.call('show_location', 'viclip', None)
                self.assertNotRegex(page, r'<details[^>]*\bopen\b')
                self.assertIn('重试下载', error)
                self.assertNotIn(official, page)
                tick = await self.call('weight_tick', None, 'viclip')
                self.assertNotIn(marker, status + error + str(tick))
                self.assertNotIn('https://', tick[1])
                for model in ('mobile', 'viclip'):
                    self.assertEqual(await self.call('show_location', model, None, request=self.remote), [''])
                await check_config(client)

        asyncio.run(run())

    def test_job_in_settings_waits_for_release_after_cancel_and_refreshes_once(self):
        self.panel()
        job = self.ui._active['mine'] = Event()
        watchers = [f for f in self.app.fns.values() if f.name == 'watch_auto']
        self.assertEqual({f.trigger_after for f in watchers},
                         {None, self.events['refresh']._id, self.events['stop']._id})
        timer = watchers[0].outputs[3]
        self.assertFalse(timer.active)
        self.assertTrue(any((timer._id, 'tick') in f.targets for f in watchers))
        self.assertTrue(all(not f.queue and self.components['weight_notice'] not in f.outputs for f in watchers))

        async def run():
            # The picker is WeMM; the job's actual model is not known to the panel.
            status, picked = await self.call('refresh', None, 'wemm')
            self.assertEqual(picked['value'], 'wemm')
            self.assertIn('任务', status)
            self.assertNotIn('检查', status)
            self.assertNotIn('WeMM', status)
            text, meter, note, clock, button = await self.call('watch_auto', None, 'wemm')
            self.assertEqual((text, meter, note), (status, '', ''))
            self.assertTrue(clock['active'])
            self.assertFalse(button['interactive'])
            await self.call('stop', None)
            self.assertTrue(job.is_set())
            text, _, _, clock, _ = await self.call('watch_auto', None, 'wemm')
            self.assertIn('正在取消', text)
            self.assertTrue(clock['active'])
            self.assertIs(self.ui._active.pop('mine'), job)
            self.status.assert_not_called()
            self.mobile.assert_not_called()
            self.status.return_value = 'WeMM-Video-2B 缺少 1 个文件，需下载约 8 MB'
            text, meter, note, clock, button = await self.call('watch_auto', None, 'wemm')
            self.assertEqual((text, meter, note), ('待下载 · 约 8 MB', '', ''))
            self.assertFalse(clock['active'])
            self.assertTrue(button['interactive'])
            await self.call('watch_auto', None, 'wemm')
            self.mobile.assert_called_once_with()
            self.assertEqual(self.status.call_count, 2)

        asyncio.run(run())
        self.install.assert_not_called()
        self.start.assert_not_called()
        self.bootstrap.assert_not_called()

    def test_normal_job_release_is_not_inferred_success_or_cross_session(self):
        fn = self.panel()
        job = self.ui._active['mine'] = Event()
        box, other = {}, {}
        self.assertNotIn('任务', fn['refresh'](self.other, other, 'mobile')[0])
        self.assertNotIn('auto', other)
        self.assertFalse(fn['watch_auto'](other, 'mobile', self.other)[3]['active'])
        fn['stop'](self.other, other)
        fn['stop'](self.remote, box)
        self.assertFalse(job.is_set())
        fn['refresh'](self.local, box)
        self.assertTrue(fn['watch_auto'](box, 'mobile', self.local)[3]['active'])
        self.assertFalse(fn['watch_auto'](box, 'mobile', self.remote)[3]['active'])
        self.assertFalse(fn['watch_auto'](box, 'mobile', self.other)[3]['active'])
        self.assertFalse(job.is_set())
        del self.ui._active['mine']

        def checked():
            self.assertFalse(self.ui._guard.locked())
            return 'MobileNet 已就位，校验通过'

        self.mobile.side_effect = checked
        text, meter, note, clock, _ = fn['watch_auto'](box, 'mobile', self.local)
        self.assertEqual((text, meter, note), ('文件已齐全', '', ''))
        self.assertFalse(clock['active'])
        self.assertNotIn('messages', box)
        self.install.assert_not_called()

    def test_early_release_and_next_automatic_claim_do_not_leave_a_stale_status(self):
        fn = self.panel()
        box = {}
        self.ui._active['mine'] = Event()
        fn['refresh'](self.local, box, 'mobile')
        del self.ui._active['mine']  # Ends before the first browser poll.
        next_job = Event()

        def start_next():
            with self.ui._guard:
                self.ui._active['mine'] = next_job
            return 'MobileNet 已就位'

        self.mobile.side_effect = start_next
        state = fn['watch_auto'](box, 'mobile', self.local)
        self.assertTrue(state[3]['active'])
        self.assertIn('任务', state[0])
        self.mobile.side_effect = None
        self.assertIs(self.ui._active.pop('mine'), next_job)
        self.assertFalse(fn['watch_auto'](box, 'mobile', self.local)[3]['active'])
        self.assertNotIn('auto', box)

    def test_auto_watch_preserves_manual_receipts_and_ignores_dependency_or_manual_install(self):
        fn = self.panel()
        box = {}
        self.install.side_effect = TimeoutError
        _, failed = fn['fetch']('viclip', self.local, box=box)
        messages = list(box['messages'])
        with patch.dict(self.ui._active, {'mine': Event()}):
            fn['refresh'](self.local, box, 'wemm')
            self.assertTrue(fn['watch_auto'](box, 'viclip', self.local)[3]['active'])
        _, _, note, clock, button = fn['watch_auto'](box, 'viclip', self.local)
        self.assertFalse(clock['active'])
        self.assertEqual((box['selected'], box['messages'], note, button['value']),
                         ('viclip', messages, failed, '重试下载'))
        for owner, pending in ((None, False), (Event(), True)):
            box = {'pending': pending, 'meter': 'manual'}
            with patch.dict(self.ui._active, {'mine': owner}):
                self.assertEqual(fn['refresh'](self.local, box), (self.gr.skip(), self.gr.skip()))
                updates = fn['watch_auto'](box, 'mobile', self.local)
                self.assertEqual(updates[:3], (self.gr.skip(),) * 3)
                self.assertFalse(updates[3]['active'])
                self.assertEqual(box, {'pending': pending, 'meter': 'manual'})

    def test_real_event_inputs_live_tick_cancel_and_fast_retry(self):
        self.panel()
        entered, release = Event(), Event()

        def blocked(key, progress, cancel):
            progress(.15, 'ViCLIP · 下载模型 · 15%')
            progress(.425, 'ViCLIP · 下载 <clip> · 42%')
            entered.set()
            release.wait(8)
            if cancel.is_set():
                raise InterruptedError
            return '未取消'

        async def run():
            self.install.side_effect = blocked
            _, clock, button, _, _ = await self.call('begin_fetch', 'viclip', None)
            self.assertTrue(clock['active'])
            self.assertFalse(button['interactive'])
            task = asyncio.create_task(self.call('fetch', None, None))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                self.assertEqual(self.install.call_args.args[0], 'viclip')
                event = self.install.call_args.args[2]
                self.assertIs(self.ui._active['mine'], event)
                meter, messages, *_ = await self.call('weight_tick', None, 'viclip')
                self.assertIn('<progress', meter)
                self.assertIn('value="42"', meter)
                self.assertIn('下载 &lt;clip&gt;', meter)
                self.assertEqual(meter.count('42%'), 1)
                self.assertEqual(meter.count('ViCLIP · '), 1)
                self.assertEqual(len(json.loads(messages)), 2)
                await self.call('refresh', None, None)  # Close and reopen the same settings overlay.
                for update in await self.call('clear_receipt', None):
                    self.assertEqual(update['__type__'], 'update')
                    self.assertNotIn('value', update)
                self.assertEqual((await self.call('weight_tick', None, 'viclip'))[:2], [meter, messages])
                self.assertEqual((await self.call('weight_tick', None, 'mobile', request=self.other))[:2], ['', '[]'])
                for req in (self.other, self.remote):
                    await self.call('stop', None, request=req)
                    self.assertFalse(event.is_set())
                self.assertIn('正在取消', (await self.call('stop', None))[0])
                self.assertTrue(event.is_set())
            finally:
                release.set()
                _, note = await task
            self.assertIn('取消', note)
            meter, messages, clock, button = await self.call('weight_tick', None, 'viclip')
            self.assertEqual(meter, '')  # Cancellation is already shown in the note.
            self.assertNotIn('100%', meter)
            self.assertIn('取消', json.loads(messages)[-1][1])
            self.assertFalse(clock['active'])
            self.assertTrue(button['interactive'])
            self.assertFalse(self.ui._active)

            def local_check(key, progress, cancel):
                progress(.99, '校验通过，准备安装')
                progress(1., '本地校验通过')
                return '本地文件校验通过，无需下载'

            self.install.side_effect = local_check
            self.status.return_value = '文件已就位'
            await self.call('begin_fetch', 'viclip', None)
            _, note = await self.call('fetch', None, None)
            meter, messages, *_ = await self.call('weight_tick', None, 'viclip')
            self.assertIn('100%', meter)
            self.assertIn('无需下载', meter)
            self.assertEqual(note, '')
            self.assertNotIn('下载完成', meter + note)
            rows = json.loads(messages)
            self.assertEqual([n for n, _ in rows], [1, 2, 3, 4, 5])
            self.assertIn('无需下载', rows[-1][1])
            self.assertFalse(self.ui._active)
            self.assertEqual(await self.call('clear_receipt', None), ['', ''])
            self.assertEqual((await self.call('weight_tick', None, 'viclip'))[0], '')

        asyncio.run(run())

    def test_explicit_browser_choice_precedes_missing_without_any_download(self):
        fn = self.panel()
        self.assertIn('modelChoice?.()', self.events['refresh'].js)
        self.assertIn('modelChoice?.(key)', self.events['choose_weight'].js)
        self.assertEqual(self.events['choose_weight'].targets, [(self.components['weight_model']._id, 'input')])
        self.assertEqual(fn['refresh'](self.local, {}, '../other')[1]['value'], 'viclip')

        async def run():
            _, restored = await self.call('refresh', None, 'wemm')
            self.assertEqual(restored['value'], 'wemm')
            status, note = await self.call('choose_weight', 'mobile', None)
            self.assertEqual((status, note), ('文件已齐全', ''))
            status, kept = await self.call('refresh', None, 'wemm')
            self.assertEqual((status, kept), ('文件已齐全', self.gr.skip()))
            _, fresh = await self.call('refresh', None, 'mobile', request=self.other)
            self.assertEqual(fresh['value'], 'mobile')

        asyncio.run(run())
        self.install.assert_not_called()
        self.start.assert_not_called()
        self.bootstrap.assert_not_called()

    def test_stall_retry_recovery_and_later_timeout(self):
        fn = self.panel()
        box, frames = {}, []

        def stall(key, report, cancel):
            def emit(fraction, stage):
                report(fraction, 'WeMM-Video-2B · ' + stage)
                frames.append(fn['weight_tick'](box, self.local, key))

            emit(.42, '下载 model.bin · 42%')
            for seconds in range(5, 46, 5):
                emit(.42, f'等待网络 {seconds} 秒 model.bin · 42%')
            fn['refresh'](self.local, box)
            emit(None, '正在重试 1/2：连接中断，尝试断点续传')
            emit(.42, '正在重试 1/2：尝试断点续传')
            emit(.48, '已恢复下载 断点续传 model.bin · 48%')
            emit(.52, '下载 model.bin · 52%')
            emit(.52, '等待网络 5 秒 model.bin · 52%')
            emit(.52, '等待网络 85 秒 model.bin · 52%')
            return 'WeMM-Video-2B 安装失败：下载失败，等待网络超时。请检查网络后重试'

        self.install.side_effect = stall
        key = fn['begin_fetch']('wemm', box, self.local)[0]
        _, note = fn['fetch'](key, self.local, box=box)
        for meter, _, clock, button in frames:
            self.assertIn('<progress', meter)
            self.assertEqual(clock, self.gr.skip())
            self.assertEqual(button, self.gr.skip())
            self.assertEqual(meter.count('%'), 1)
        self.assertIn('等待网络 45 秒', frames[9][0])
        self.assertNotIn('model.bin', frames[9][0])
        self.assertEqual(frames[1][1], frames[9][1])  # no heartbeat spam
        self.assertIn('正在重试', frames[10][0])
        self.assertIn('value="42"', frames[10][0])
        self.assertIn('已恢复下载', frames[12][0])
        self.assertIn('value="48"', frames[12][0])
        self.assertIn('已恢复下载', frames[13][0])
        self.assertIn('52%', frames[13][0])
        self.assertIn('等待网络 85 秒', frames[-1][0])
        self.assertIn('52%', frames[-1][0])
        meter, messages, clock, button = fn['weight_tick'](box, self.local, key)
        lines = [line.split('：', 1)[-1] for _, line in json.loads(messages)]
        self.assertEqual([line.split(' ')[0] for line in lines[2:-1]], ['等待网络', '正在重试', '已恢复下载', '等待网络'])
        self.assertIn('超时', lines[-1])
        self.assertIn('超时', note)
        self.assertNotIn('取消', meter + messages + note)
        self.assertFalse(clock['active'])
        self.assertTrue(button['interactive'])
        self.assertIn('重试', button['value'])
        self.assertEqual(fn['stop'](self.local, box), self.gr.skip())
        self.assertEqual(fn['refresh'](self.local, box)[1], self.gr.skip())
        self.assertNotIn('重试', fn['weight_tick'](box, self.local, 'viclip')[3]['value'])
        self.assertFalse(self.ui._active)

        def retry(key, report, cancel):
            report(1., '文件校验及安装完成')
            return '下载并校验完成'

        self.install.side_effect = retry
        self.status.return_value = '文件已就位'
        key = fn['begin_fetch'](key, box, self.local)[0]
        fn['fetch'](key, self.local, box=box)
        meter, messages, _, button = fn['weight_tick'](box, self.local, key)
        self.assertIn('100%', meter)
        self.assertIn('校验完成', json.loads(messages)[-1][1])
        self.assertNotIn('重试', button['value'])
        self.assertEqual([call.args[0] for call in self.install.call_args_list], ['wemm', 'wemm'])

    def test_transport_errors_are_not_user_cancellation(self):
        fn = self.panel()
        for exception, cause in [(TimeoutError, '超时'), (ConnectionResetError, '中断'), (InterruptedError, '中断')]:
            with self.subTest(exception=exception):
                self.install.side_effect = exception('private-url')
                box = {}
                _, note = fn['fetch']('mobile', self.local, box=box)
                meter, messages, _, button = fn['weight_tick'](box, self.local, 'mobile')
                self.assertIn(cause, note)
                self.assertIn(cause, messages)
                self.assertNotIn('取消', meter + note + messages)
                self.assertNotIn('private-url', meter + note + messages)
                self.assertIn('重试', button['value'])

    def test_cancel_before_fetch_and_manual_dependency_lock(self):
        fn = self.panel()
        box = {}
        key = fn['begin_fetch']('mobile', box, self.local)[0]
        fn['stop'](self.local, box)
        self.assertIn('取消', fn['fetch'](key, self.local, box=box)[1])
        self.assertFalse(box['pending'])
        with patch.dict(self.ui._active, {'other': None}):
            self.assertIn('等候', fn['install_runtime'](self.local)[1])
            self.assertIn('不能取消', fn['stop'](self.local))
            self.assertIn('运行库', fn['fetch']('mobile', self.local)[1])
        self.install.assert_not_called()
        self.bootstrap.assert_not_called()
        self.bootstrap.side_effect = RuntimeError('private/path')
        error = fn['install_runtime'](self.local)[1]
        self.assertIn('失败', error)
        self.assertNotIn('private/path', error)
        self.assertFalse(self.ui._active)

    def test_failure_never_rounds_up_and_never_echoes_exception(self):
        fn = self.panel()
        box, live = {}, []

        def fail(key, progress, cancel):
            for fraction in (None, .9999):
                progress(fraction, '校验写入文件')
                live.append(fn['weight_tick'](box, self.local)[0])
            return '文件校验失败 <img src=x>'

        self.install.side_effect = fail
        _, note = fn['fetch']('wemm', self.local, progress=Mock(), box=box)
        self.assertNotIn('value=', live[0])
        self.assertIn('99%', live[1])
        self.assertIn('校验失败', note)
        self.assertNotIn('<img', note)
        meter, messages, *_ = fn['weight_tick'](box, self.local)
        self.assertNotIn('100%', meter + messages)
        self.assertIn('校验失败', messages)
        self.install.side_effect = OSError('private/path')
        _, error = fn['fetch']('mobile', self.local, box=box)
        self.assertIn('失败', error)
        self.assertNotIn('private/path', error + str(box))
        self.assertFalse(self.ui._active)

    def test_service_rechecks_inventory_before_panel_shows_success(self):
        from highlight_agent import weight_manager as wm
        fn = self.panel()
        box = {}
        self.install.side_effect = self.real_install

        def writer(key, report, cancel):
            report(.4, '下载 model.bin · 4/10 字节 · 40%')
            report(1., '文件校验及安装完成')
            return 'ViCLIP 下载并校验完成'

        with patch.object(wm, 'install', side_effect=writer), \
                patch.object(wm, '_missing', side_effect=[['missing'], []]):
            _, failed = fn['fetch']('viclip', self.local, box=box)
            self.assertIn('失败', failed)
            self.assertNotIn('100%', fn['weight_tick'](box, self.local)[0])
            self.status.return_value = 'ViCLIP 文件已就位'
            _, ok = fn['fetch']('viclip', self.local, box=box)
            meter, messages, *_ = fn['weight_tick'](box, self.local)
            self.assertEqual(ok, '')
            self.assertIn('下载完成', meter)
            self.assertIn('100%', meter)
            self.assertEqual(messages.count('下载并校验完成'), 1)
            self.assertFalse(self.ui._active)

    def test_running_at_build_then_failure_explicit_retry_and_completion(self):
        self.phase.return_value = ('running', '准备运行库 <step>')
        self.can_install.return_value = False  # A background install has created its staging directory.
        fn = self.panel()
        for key in ('refresh_runtime', 'install_runtime'):
            button, note, clock = fn[key](self.local)
            self.assertFalse(button['visible'])
            self.assertIn('准备运行库 &lt;step&gt;', note)
            self.assertIn('<progress', note)
            self.assertTrue(clock['active'])
        self.can_install.return_value = True
        self.phase.return_value = ('failed', '安装失败')
        button, note, clock = fn['refresh_runtime'](self.local)
        self.assertIn('重试', button['value'])
        self.assertIn('失败', note)
        self.assertFalse(clock['active'])
        self.start.assert_not_called()
        self.start.side_effect = lambda **kw: setattr(self.phase, 'return_value', ('running', '重新安装'))
        self.assertTrue(fn['install_runtime'](self.local)[2]['active'])
        fn['install_runtime'](self.local)
        self.start.assert_called_once_with(retry=True)
        self.phase.return_value = ('ready', '依赖已就位')
        button, note, clock = fn['refresh_runtime'](self.local)
        self.assertFalse(button['visible'])
        self.assertIn('已就位', note)
        self.assertFalse(clock['active'])
        click = self.gr.EventData(self.components['weight_refresh'], {})
        self.assertFalse(fn['refresh_runtime'](self.local, click)[1]['visible'])
        self.bootstrap.assert_not_called()
        self.install.assert_not_called()
        self.assertFalse(self.ui._active)

    def test_offline_and_portable(self):
        self.phase.return_value = ('skipped', '离线模式')
        with patch.dict(os.environ, HIGHLIGHT_OFFLINE='1'):
            fn = self.panel()
            self.assertIn('离线', fn['refresh_runtime'](self.local)[1])
            self.bootstrap.assert_not_called()
            fn['install_runtime'](self.local)
            self.bootstrap.assert_called_once_with()
        self.phase.reset_mock()
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1'):
            fn = self.panel()
            self.assertNotIn('install_runtime', fn)
            self.assertNotIn('ai_runtime_install', self.components)
            fn['refresh'](self.local)
            fn['fetch']('viclip', self.local)
            self.install.assert_not_called()
            self.status.assert_not_called()
            self.phase.assert_not_called()
            self.start.assert_not_called()


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class ModelLog(unittest.TestCase):
    def run_node(self, script):
        from highlight_agent.frontend.nle_assets import NLE_JS
        run = subprocess.run(['node', '-e', script], input=json.dumps(NLE_JS),
                             text=True, capture_output=True, timeout=15)
        self.assertEqual(run.returncode, 0, '\n'.join(run.stderr.splitlines()[:7]))

    def test_edit_list_save_receipts_and_video_progress_labels(self):
        self.run_node(r'''
const assert = require('node:assert/strict');
const src = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const start = src.indexOf('var edlTarget ='), end = src.indexOf('document.addEventListener(', start);
const messages = [], window = {}, anchor = {click(){}};
const {chooseEdlTarget, saveEdl} = require('node:vm').runInNewContext(
  src.slice(start,end) + '\n({chooseEdlTarget,saveEdl})', {window, nleSrcBase:()=>'sample',
    noteFile:m=>messages.push(m), document:{createElement:()=>anchor}, Blob, URL:{createObjectURL:()=>''}, setTimeout(){}});
(async () => {
  const save = () => saveEdl(chooseEdlTarget(), '{"video":"sample.mp4"}');
  await save(); assert.equal(anchor.download,'sample.json');
  let options;
  window.showSaveFilePicker = async o => { options=o; return {createWritable:async()=>({write(){},close(){}})}; };
  await save(); assert.equal(options.types[0].description,'剪辑表 JSON');
  assert.equal(options.suggestedName,'sample_clip.json');
  for (const name of ['AbortError','NotAllowedError']) {
    window.showSaveFilePicker = async () => {throw {name};}; await save();
  }
  window.showSaveFilePicker = async () => ({createWritable(){throw Error();}}); await save();
  assert.deepEqual(messages,['剪辑表已交给浏览器下载。','剪辑表已保存。','已取消保存剪辑表。',
                             '剪辑表保存失败，请重试。','剪辑表保存失败，请重试。']);
  assert.match(src,/transfer\.rendering\) message = .*'正在保存视频…' : '正在把切片合成视频…'/);
  assert.match(src,/projectOp\.rendering\).*message = '正在把切片合成视频…'/);
})().catch(err=>{console.error(err);process.exitCode=1;});
''')

    def test_append_order_late_delivery_and_job_log_replacement(self):
        self.run_node(r'''
const assert = require('node:assert/strict');
const source = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const log = {value:'history'}, box = {value:''}, window = {addEventListener(){}};
let mounted = false, tick;
const document = {documentElement:{dataset:{}}, getElementById:()=>null, addEventListener(){}, querySelectorAll:()=>[],
  querySelector(sel){
    if (sel.startsWith('#weight_notice ')) return box;
    return mounted && sel === '#trace_log textarea' ? log : null;
  }};
require('node:vm').runInNewContext(source, {window, document, setTimeout(){}, clearTimeout(){}, clearInterval(){},
  setInterval(fn){ if (fn.toString().includes('receiveWeightNotices(')) tick = fn; }});
assert.equal(typeof tick, 'function');
box.value = '[[1,"start"],[2,"stop"]]'; tick(); mounted = true; tick(); tick();
box.value = '[[1,"start"]]'; tick(); box.value = '[invalid'; tick();
assert.equal(log.value, 'history\nstart\nstop');
window.NLE.logBusy = true;
box.value = '[[2,"stop"],[3,"start"],[4,"done"]]'; tick();
assert.equal(log.value, 'history\nstart\nstop\nstart\ndone');
log.value = 'history\nstart\nstop\nframe'; tick(); tick();
window.NLE.logBusy = false; log.value = 'history\nstart\nstop\nfinal'; tick(); tick();
assert.equal(log.value, 'history\nstart\nstop\nfinal\nstart\ndone');
''')

    def test_settings_switch_close_and_escape_blur_before_hiding_and_reset_scroll(self):
        from highlight_agent.frontend.nle_assets import NLE_CSS
        self.assertNotIn('#undo_limit_apply', NLE_CSS)
        self.assertIn('overflow-anchor: none', NLE_CSS)
        self.run_node(r'''
const assert = require('node:assert/strict');
const source = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const panels={}, frames=[], saved=[];
let click, keydown, tick, blurs=0, checked=0, focused=0, scrolled=0, choice='wemm';
const window={addEventListener(){}, location:{hostname:'localhost'}, requestAnimationFrame(fn){frames.push(fn);},
  localStorage:{getItem(){return choice;}, setItem(key,value){saved.push([key,value]); choice=value;}}};
window.top=window;
const oldError={closest(){return {scrollIntoView(){scrolled++;}};}};
const document={documentElement:{dataset:{}}, getElementById:()=>null, activeElement:null,
  addEventListener(type,fn){
    if(type==='click' && fn.toString().includes('button[data-settings]')) click=fn;
    if(type==='keydown' && fn.toString().includes('popSet(popup.id')) keydown=fn;
  },
  querySelectorAll(s){
    const popup=panels[s.split(':')[0].slice(1)];
    if(!popup) return [];
    if(s.endsWith('.modal-body')) return popup.hidden ? [] : [popup.body];
    return s==='#'+popup.id ? [popup] : [];
  },
  querySelector(s){
    if(s==='.pop-wrap:not(.pop-hidden)') return Object.values(panels).find(p=>!p.hidden);
    if(s==='#weight_refresh') return {click(){checked++;}};
    if(s==='#weight_note .weight-error') return oldError;
    if(s.includes('#weight_note .weight-error') && panels.general_pop_wrap && !panels.general_pop_wrap.hidden) return oldError;
    if(s.includes('aria-pressed')) return {focus(){focused++;}};
    return null;
  }};
require('node:vm').runInNewContext(source, {window, document, CSS:{escape:s=>s}, setTimeout(){}, clearTimeout(){},
  clearInterval(){}, setInterval(fn){ if(fn.toString().includes('receiveWeightNotices(')) tick=fn; }});
for (const name of ['general','prep','route','assess']) {
  const panel={id:name+'_pop_wrap', hidden:true, body:{scrollTop:240}, querySelector:()=>null};
  panel.classList={contains(){return panel.hidden;}, toggle(_,hidden){panel.hidden=hidden;}};
  panels[panel.id]=panel;
}
function numeric(panel){
  document.activeElement={matches(sel){return sel.includes('#undo_limit input');}, closest:()=>panel,
    blur(){assert.equal(panel.hidden,false);document.activeElement=null;blurs++;}};
}
function press(selector,button){click({detail:1,target:{closest(s){return s===selector?button:null;}}});}
function verifyTop(panel){
  assert.equal(panel.hidden,false);assert.equal(panel.body.scrollTop,0);
  panel.body.scrollTop=7; while(frames.length)frames.shift()(); assert.equal(panel.body.scrollTop,0);
}
const gear={id:'assess_cfg_btn',focus(o){assert.equal(o.preventScroll,true);focused++;}};
press('#assess_cfg_btn',gear); let panel=panels.general_pop_wrap; verifyTop(panel); tick();
for (const name of ['prep','route','assess','general']) {
  panel.body.scrollTop=190; numeric(panel);
  press('button[data-settings]',{closest(s){return s==='.pop-wrap'?panel:{};},dataset:{settings:name}});
  assert.equal(panel.hidden,true); panel=panels[name+'_pop_wrap']; verifyTop(panel);
}
assert.equal(blurs,4);assert.equal(focused,0);assert.equal(scrolled,0);
panel.body.scrollTop=235; numeric(panel);press('.pop-close',{closest:()=>panel});
assert.equal(blurs,5);assert.equal(panel.hidden,true);
press('#assess_cfg_btn',gear);verifyTop(panel);tick();assert.equal(scrolled,0);assert.equal(checked,3);
numeric(panel);keydown({key:'Escape', target:document.activeElement, preventDefault(){},stopImmediatePropagation(){}});
assert.equal(blurs,6);assert.equal(panel.hidden,true);assert.equal(focused,1);
const pick=window.NLE.modelChoice;
assert.equal(saved.length,0);assert.equal(pick(),'wemm');assert.equal(saved.length,0);
pick('viclip');pick('https://invalid.example');assert.equal(pick(),'viclip');assert.equal(saved.length,1);
choice='private-path';assert.equal(pick(),null);
window.top={};pick('mobile');assert.equal(saved.length,1);
window.top=window;window.location.hostname='invalid.example';pick('mobile');assert.equal(saved.length,1);
window.location.hostname='localhost';window.localStorage=null;assert.equal(pick(),null);pick('mobile');
''')

    def test_render_id_locks_before_first_reply_and_failure_reveals_help_once(self):
        self.run_node(r'''
const assert = require('node:assert/strict');
const source = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const window = {addEventListener(){}};
let begin, tick, failure=null, reveals=0;
const document = {documentElement:{dataset:{}}, getElementById:()=>null, querySelectorAll:()=>[],
  addEventListener(type, fn){ if(type==='click' && fn.toString().includes('beginProcessing(currentTaskId())')) begin=fn; },
  querySelector(sel){ return sel.includes('#weight_note .weight-error') ? failure : null; }};
require('node:vm').runInNewContext(source, {window, document, setTimeout(){}, clearTimeout(){}, clearInterval(){},
  setInterval(fn){ if (fn.toString().includes('receiveWeightNotices(')) tick=fn; }});
function click(id, textContent) {
  const button={id, textContent}, target={closest(sel){
    return sel==='button' || sel==='button.btn-gray-ghost' ? button : null;
  }};
  const event={target, isTrusted:true, preventDefault(){this.prevented=true;},
    stopImmediatePropagation(){this.stopped=true;}};
  begin(event); return !!(event.prevented && event.stopped);
}
assert.equal(click('export_btn','渲染'), false); assert.ok(!window.NLE.logBusy);
assert.equal(click('render_btn','生成成片'), false); assert.ok(window.NLE.logBusy);
assert.equal(click('render_btn','生成成片'), true);
assert.equal(click('export_btn','渲染'), false);
failure={closest(sel){ assert.equal(sel,'#weight_note'); return {scrollIntoView(o){
  assert.equal(o.block,'nearest'); reveals++;
}}; }};
tick(); tick(); assert.equal(reveals,1);
''')

    def test_assessment_prefers_live_model_progress_and_forgets_prior_task(self):
        self.run_node(r'''
const assert = require('node:assert/strict');
const source = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const window = {addEventListener(){}}, status = {}, fill = {style:{}}, flags = {};
const bar = {classList:{toggle(name, on){flags[name] = on;}}, querySelector:()=>fill};
const log = {value:'⏳ AI 评估：旧任务'}, button = {id:'assess_cfg_btn', textContent:'⏳ 评估中…'};
const timeline = {dataset:{taskId:'p',trackId:'t'}, closest:()=>null, querySelectorAll:()=>[],
  querySelector(sel){return sel === '.tl-progress-text' ? status : null;}};
let stage = {textContent:'旧任务完成', dataset:{percent:'100'}}, tick, begin, assessing = false;
const document = {documentElement:{dataset:{}}, getElementById:()=>null,
  addEventListener(type, fn){ if(type === 'click' && fn.toString().includes('beginProcessing(currentTaskId())')) begin=fn; },
  querySelectorAll(sel){ return assessing && sel.includes('button.btn-run') ? [button] : []; },
  querySelector(sel){
    if(sel === '.tl-wrap') return timeline;
    if(sel === '#tl_container .tl-panel') return {querySelector:()=>bar};
    if(sel === '#trace_log textarea') return log;
    if(sel === '#agent_prog .ag-prog-txt') return stage;
    if(sel === '#assess_cfg_btn.nle-running' && assessing) return button;
    return null;
  }};
require('node:vm').runInNewContext(source, {window, document, setTimeout(){}, clearTimeout(){}, clearInterval(){},
  setInterval(fn){ if (fn.toString().includes('receiveWeightNotices(')) tick=fn; }});
Object.assign(window.NLE, {mounted:timeline,curTrack:'p|t'});
begin({isTrusted:true,target:{closest(sel){return sel==='button.btn-run' ? {} : null;}}});
assessing=true; tick();
assert.equal(status.textContent, '正在评估切片…');
stage={...stage}; log.value='⏳ 正在评估切片 #2…'; tick();
assert.equal(status.textContent, '正在评估切片 #2…');
assert.equal(flags.indet, true);
for(const phase of ['下载', '等待网络 45 秒', '正在重试', '已恢复下载']) {
  stage = {textContent:'WeMM · ' + phase, dataset:{percent:'37'}}; tick();
  assert.equal(status.textContent, 'WeMM · ' + phase + ' · 37%');
  assert.equal(fill.style.width, '37%'); assert.equal(flags.indet, false);
}
stage.dataset.percent = '53'; tick(); assert.equal(fill.style.width, '53%');
stage=null; log.value='⏳ AI 评估：识别画面\n本地模型 · 其他消息'; tick();
assert.equal(status.textContent, 'AI 评估：识别画面');
assert.equal(flags.indet, true); assert.equal(fill.style.width, '0%');
assessing=false; tick(); assert.equal(status.textContent, ''); assert.equal(flags.on, false);
''')
