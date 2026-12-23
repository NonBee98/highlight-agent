"""编辑器按钮、真实处理线程与写轨边界。替代媒体、模型及外部传输，不启动服务。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from importlib import import_module, util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class JobCancellation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HIGHLIGHT_MAC_WARM='0',
                         HIGHLIGHT_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False',
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio'))))
        from highlight_agent.agent import acceleration, config
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('不可查找凭据')))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止探测设备')))
        enter(patch.object(acceleration, '_default', 'cpu'))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        spec = util.spec_from_file_location('highlight_agent._cancel_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        sys.modules[spec.name] = cls.ui
        cls.addClassCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(cls.ui)
        cls.events = {e.name: e for e in cls.ui.app.fns.values()}

    def setUp(self):
        from highlight_agent import model_fetch
        ui, enter = self.ui, self.enterContext
        self.prep = import_module('highlight_agent.preprocessing.preprocess')
        scene_backend = import_module('highlight_agent.advanced.scene_backend')
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui, '_warm_enabled', return_value=False))
        enter(patch.object(ui, '_page_api_key', return_value=None))
        enter(patch.object(ui.device_ui, 'check_device'))
        enter(patch.object(ui, '_wemm_issue', return_value=None))
        enter(patch.object(ui.T, 'probe_video', return_value=dict(duration=4., fps=25., has_audio=False)))
        enter(patch.object(ui, '_ensure_thumb_strip', return_value=[]))
        enter(patch.object(ui, '_selected_info', return_value=''))
        self.ensure = enter(patch.object(model_fetch, 'ensure', side_effect=AssertionError('禁止下载')))
        self.analyze = enter(patch.object(scene_backend, 'analyze', side_effect=AssertionError('禁止推理')))
        self.manual = enter(patch.object(ui.scene_ui, 'measure_manual', side_effect=lambda p, **kw: p))
        self.final = enter(patch.object(ui.scene_ui, 'measure_final', side_effect=self.measure_final))
        self.render = enter(patch.object(ui, '_render_task', return_value=('timeline', None)))
        self.write = enter(patch.object(ui, 'send_to_editing', wraps=ui.send_to_editing))
        self.headers = dict(client={'host': '127.0.0.1'}, headers={'host': 'localhost', 'origin': 'http://localhost'})
        self.page = ui.gr.Request(session_hash='first-page', **self.headers)
        self.other = ui.gr.Request(session_hash='other-page', **self.headers)
        self.cancel = self.events['on_job_cancel'].fn
        self.one, self.two = [self.task(i) for i in (1, 2)]
        self.state = dict(active_task='task1', tasks=[self.one, self.two],
                          _source=dict(workspace=True, video=self.two['video_path']))
        self.before = copy.deepcopy(self.one)
        self.pool = enter(ThreadPoolExecutor(max_workers=2))

    def task(self, n):
        ui = self.ui
        video = self.root / f'{n}.mp4'
        video.write_bytes(b'local-only')
        edit = ui.Track('t1', '剪辑1', 'edit', [dict(start=0., end=2., source='manual',
                                                      title='保留', description='手写')], sel=0).to_dict()
        return ui.Task('task' + str(n), '项目' + str(n), str(video), duration=4.,
                       tracks=[ui._source_track(), edit], active_track='t1', input_path=str(video)).to_dict()

    def click(self, name='run_preprocess', *, state=None, request=None, **values):
        from gradio.helpers import special_args
        ui, event = self.ui, self.events[name]
        state = self.state if state is None else state
        items = dict(video=ui._cur_task(state)['input_path'], tl_state=state, p_strategy='scene_cut',
                     merge_enabled=False, use_motion=False, repeat_strength=0., route='f', local_model=ui.WEMM)
        items.update(values)
        override = {getattr(ui, k): v for k, v in items.items()}
        args, *_ = special_args(event.fn, [override.get(c, c.value) for c in event.inputs],
                                request=request or self.page)
        stream = event.fn(*args)
        self.addCleanup(stream.close)
        return stream

    def started(self, name='run_preprocess', **kw):
        ui = self.ui
        stream = self.click(name, **kw)
        first = next(stream)
        prep = name == 'run_preprocess'
        button, other = (ui.p_run, ui.start_btn) if prep else (ui.start_btn, ui.p_run)
        self.assertEqual(first[button]['value'], '取消预处理' if prep else '取消高级处理')
        self.assertTrue(first[button]['interactive'])
        self.assertFalse(first[other]['interactive'])
        ticket = first[ui.job_ticket]
        self.assertEqual(json.loads(ticket)[:2], ['prep' if prep else 'advanced', 'task1'])
        return stream, ticket, ui._TASK_JOBS['task1']

    def assert_reset(self, updates):
        ui = self.ui
        self.assertFalse(ui._TASK_JOBS)
        self.assertEqual(updates[-1][ui.job_ticket], '')
        for b in (ui.p_run, ui.start_btn):
            self.assertEqual(updates[-1][b]['value'], b.value)
            self.assertTrue(updates[-1][b]['interactive'])

    def test_gradio_session_keeps_private_cancel_out_of_the_generator(self):
        from gradio.state_holder import SessionState
        ui = self.ui

        async def submit():
            state = SessionState(ui.app)
            state[ui.tl_state._id] = self.state
            click = self.events['run_preprocess']
            options = {ui.video: None, ui.p_strategy: 'scene_cut', ui.merge_enabled: False}
            inputs = [None if c.stateful else options.get(c, c.value) for c in click.inputs]
            opts = dict(state=state, request=self.page, session_hash=self.page.session_hash)
            frame = await ui.app.process_api(click, inputs, **opts)
            self.assertTrue(frame['is_generating'])
            ticket = frame['data'][click.outputs.index(ui.job_ticket)]
            owner = ui._TASK_JOBS['task1']
            try:
                self.assertFalse(owner.is_set())
                result = await ui.app.process_api(self.events['on_job_cancel'], [ticket, None], **opts)
                self.assertFalse(result['is_generating'])
                self.assertTrue(owner.is_set())
            finally:
                while frame['is_generating']:
                    frame = await ui.app.process_api(click, inputs, iterator=frame['iterator'], **opts)
            self.assertFalse(ui._TASK_JOBS)
            self.assertEqual(state[ui.tl_state._id]['tasks'][0], self.before)

        asyncio.run(submit())
        pages = ui.app.workspace_pages
        pages.pages[self.page.session_hash].closing = True
        pages.collect()
        self.assertFalse(pages.pages)

    def test_binding_session_source_generation_and_replay(self):
        ui = self.ui
        stop = self.events['on_job_cancel']
        self.assertEqual(stop.targets, [(ui.job_cancel_request._id, 'change')])
        self.assertEqual(stop.inputs, [ui.job_cancel_request, ui.tl_state])
        self.assertEqual(stop.outputs, [])
        self.assertEqual(stop.api_visibility, 'private')
        self.assertFalse(stop.queue)
        self.assertEqual(stop.trigger_mode, 'multiple')
        prior = None
        for name in ('run_preprocess', 'run_preprocess', 'run_agent', 'run_agent'):
            event = self.events[name]
            self.assertIn(ui.job_ticket, event.outputs)
            self.assertIsNone(event.concurrency_limit)
            stream, ticket, ev = self.started(name)
            self.assertNotEqual(ticket, prior)
            self.cancel(prior, self.state, self.page)
            self.cancel(ticket, self.state, self.other)
            self.cancel(ticket, copy.deepcopy(self.state), self.page)
            self.cancel(ticket, dict(self.state, active_task='task2'), self.page)
            self.cancel(ticket, self.state, ui.gr.Request(session_hash='first-page'))
            self.cancel('task1', self.state, self.page)
            self.assertFalse(ev.is_set())
            self.cancel(ticket, self.state, self.page)
            self.assertTrue(ev.is_set())
            self.assertIsNone(ui._job_register('task2', {}))
            updates = list(stream)
            self.assertIn('已取消', str(updates))
            self.assert_reset(updates)
            self.assertEqual(self.before, self.one)
            prior = ticket
        self.ensure.assert_not_called()
        self.analyze.assert_not_called()
        self.manual.assert_not_called()

    def test_worker_drains_before_unlock_even_when_project_or_stream_closes(self):
        ui = self.ui
        for how in ('cancel', 'close', 'retire', 'delete'):
            with self.subTest(how=how):
                self.state = dict(active_task='task1', tasks=[self.one, self.two], _source={'workspace': True})
                in_scan, cleaning, release = (threading.Event() for _ in range(3))
                seen = []

                def scan(video, *args, cancel_event, **kwargs):
                    seen.append((video, cancel_event))
                    in_scan.set()
                    try:
                        cancel_event.wait(8)
                        raise InterruptedError
                    finally:
                        cleaning.set()
                        release.wait(8)

                with patch.object(self.prep, '_scan_quality', side_effect=scan), \
                        patch.object(self.prep, '_source_clips', side_effect=AssertionError('切分已取消')) as cut:
                    stream, ticket, ev = self.started(video=None)
                    self.addCleanup(release.set)
                    try:
                        next(stream)
                        next(stream)
                        self.assertTrue(in_scan.wait(3))
                        self.assertEqual(seen, [(self.one['video_path'], ev)])
                        self.assertTrue(self.prep._ACTIVE_RUNS)
                        folder = Path(ev.scratch[0])
                        self.assertTrue(folder.is_dir())
                        if how == 'retire':
                            ui._retire_source(self.state)
                        elif how == 'delete':
                            ui.on_del_task('task1', self.state)
                        elif how == 'cancel':
                            self.cancel(ticket, self.state, self.page)
                        if how == 'close':
                            draining = self.pool.submit(stream.close)
                        else:
                            draining = self.pool.submit(list, stream)
                        self.assertTrue(cleaning.wait(3))
                        ui._job_finish('task1')
                        self.assertIs(ui._TASK_JOBS.get('task1'), ev)
                        self.assertTrue(ev.is_set())
                        self.assertFalse(draining.done())
                        self.assertTrue(folder.is_dir())
                        self.assertIsNone(ui._job_register('task2', {}))
                        self.assertIsNone(ui._job_register('task1', {}))
                        busy = list(self.click('run_agent', request=self.other,
                                               state=dict(active_task='task2', tasks=[self.two], _source={})))
                        self.assertIn('正在处理', str(busy))
                        self.assertFalse(any(ui.job_ticket in u for u in busy))
                        self.manual.assert_not_called()
                    finally:
                        release.set()
                    updates = draining.result(5)
                    if updates:
                        self.assertFalse(any(ui.tl_state in u or ui.undo_push in u for u in updates))
                        if how != 'retire':
                            self.assert_reset(updates)
                    self.assertFalse(ui._TASK_JOBS)
                    self.assertFalse(self.prep._ACTIVE_RUNS)
                    self.assertFalse(folder.exists())
                    self.assertTrue(all(not t.is_alive() for t in ev.workers))
                    self.assertEqual(self.one, self.before)
                    self.assertTrue(Path(self.one['input_path']).exists())
                    self.write.assert_not_called()
                    cut.assert_not_called()

    def test_advanced_ignores_late_result_and_keeps_resource_through_cleanup(self):
        ui = self.ui
        for route in ('f', 'd'):
            entered, cleaning, release = (threading.Event() for _ in range(3))

            def analyze(video, clips, *, cancel_event, **options):
                entered.set()
                cancel_event.wait(8)
                cleaning.set()
                release.wait(8)
                return {'edl': [], 'warnings': []}

            self.analyze.side_effect = analyze
            stream, ticket, ev = self.started('run_agent', route=route)
            with patch.object(ui, '_tl_update') as write:
                pending = self.pool.submit(list, stream)
                try:
                    self.assertTrue(entered.wait(3))
                    self.cancel(ticket, self.state, self.page)
                    self.assertTrue(cleaning.wait(3))
                    self.assertFalse(pending.done())
                    self.assertIsNone(ui._job_register('task2', {}))
                    self.assertIs(self.analyze.call_args.kwargs['cancel_event'], ev)
                    self.assertEqual(self.analyze.call_args.args[0], self.one['video_path'])
                finally:
                    release.set()
                updates = pending.result(5)
                self.assertIn('已取消', str(updates))
                self.assert_reset(updates)
                self.assertEqual(self.one, self.before)
                self.assertFalse(Path(ev.scratch[0]).exists())
                write.assert_not_called()

    def prep_result(self, video, *, run_dir, **kw):
        self.prep_video = video
        target = Path(run_dir, 'proxy.mp4')
        target.write_bytes(b'proxy-test')
        return dict(proxy=str(target), strategy_label='场景切', orig_duration=4., clean_duration=4.,
                    n_segments=1, good_intervals=[[0, 4.]], avg_clip_len=4., removed_total=0.,
                    removed_sec=dict(black=0., freeze=0., blur=0.), mapping_path=None,
                    segments_path=None, clips_path=None)

    def measure_final(self, stats, cancel):
        path = stats['proxy']
        clip = dict(idx=1, start=0., end=4., physical=dict(blur='低', motion='低', shake='低'))
        return dict(video=path, stamp=self.ui.scene_ui._stamp(path), seams=(), clips=[clip])

    def test_cancel_at_last_render_discards_candidate_and_preserves_original_history(self):
        ui = self.ui
        with patch.object(ui, 'preprocess_video', side_effect=self.prep_result):
            stream, ticket, ev = self.started(video=self.two['video_path'])

            def cancel_before_delivery(*args):
                self.cancel(ticket, self.state, self.page)
                return 'late', None

            self.render.side_effect = cancel_before_delivery
            updates = list(stream)
        self.render.assert_called_once()
        self.assertEqual(self.prep_video, self.one['input_path'])
        self.assertFalse(any(ui.tl_state in u or ui.undo_push in u for u in updates))
        self.assertEqual(self.state['tasks'][0], self.before)
        self.assertIs(self.state['tasks'][0], self.one)
        self.assertFalse(Path(ev.scratch[0]).exists())
        self.assert_reset(updates)

    def test_background_success_only_merges_origin_and_late_cancel_is_ignored(self):
        ui = self.ui
        with patch.object(ui, 'preprocess_video', side_effect=self.prep_result):
            stream, ticket, ev = self.started()
            ui.on_task_switch('task2', self.state)
            ui._active(self.two)['clips'][0]['description'] = '另一个项目继续编辑'
            before = copy.deepcopy(self.two)
            update = next(u for u in stream if ui.tl_state in u)
            self.assertIs(update[ui.tl_state], self.state)
            self.assertIn(ui.undo_push, update)
            self.assertTrue(set(update).isdisjoint({ui.video, ui.monitor, ui.tl_html, ui.clip_info,
                                                   ui.track_sel, ui.prep_state, ui.p_state}))
            self.assertEqual(self.state['active_task'], 'task2')
            self.assertEqual(self.state['tasks'][1], before)
            self.assertEqual(ui._active(self.state['tasks'][0])['clips'][0]['end'], 4.)
            self.assertTrue(ev.committed)
            ui.on_task_switch('task1', self.state)
            self.cancel(ticket, self.state, self.page)
            self.assertFalse(ev.is_set())
            self.assert_reset(list(stream))
            self.assertTrue(Path(ev.scratch[0]).is_dir())
            self.assertEqual(self.prep_video, self.one['input_path'])

    def test_render_and_assessment_contend_for_the_same_slot(self):
        ui = self.ui
        second = dict(active_task='task2', tasks=[self.two], _source={'workspace': True})
        stream, ticket, ev = self.started()
        with patch.object(ui, '_render_track') as encode:
            blocked = list(ui.render_edited(second))
            self.assertIn('正在处理', str(blocked))
            encode.assert_not_called()
        payload = json.dumps(dict(task_id='task2', track_id='t1', idx=0, start=0, end=2, n=1))
        self.assertIsNone(ui._assessment_request(payload, second, {}))
        self.assertFalse(ev.is_set())
        self.cancel(ticket, self.state, self.page)
        self.assert_reset(list(stream))
        render = ui.render_edited(second)
        self.addCleanup(render.close)
        next(render)
        self.assertIn('正在处理', str(list(self.click())))
        self.cancel(ticket, self.state, self.page)
        self.assertFalse(ui._TASK_JOBS['task2'].is_set())
        render.close()
        self.assertFalse(ui._TASK_JOBS)

    def test_advanced_commit_race_does_not_replace_original(self):
        ui = self.ui
        # 先用真正的预处理提交产生可再次处理的切片和本轮凭据。
        with patch.object(ui, 'preprocess_video', side_effect=self.prep_result):
            self.assert_reset(list(self.click()))
        prior = copy.deepcopy(self.state['tasks'])
        clip = dict(start=0., end=4., source='scene', seg_ids=[1], description='选片',
                    physical=dict(blur='低', motion='低', shake='低'))
        def answer(video, clips, *, on_verified, seams, **options):
            from unittest.mock import Mock
            from highlight_agent.advanced import scene_anchor as anchor
            anchors, _ = anchor.compare_groups(Mock(), Mock(), [(1, [1])], Mock(), 0,
                                                targets={1: '目标'}, facts={1: '观察'})
            grades = {'完整性': '良好', '综合': '良好'}
            row = dict(clip, scene_id=1, views=1, tags={'scene_type': '运动'}, grades=grades)
            review = dict(idx=1, scene_id=1, decision='保留', description='观察',
                          grades=grades, physical=clip['physical'])
            result = dict(edl=[row], reviews=[review], anchors=anchors, scene_count=1,
                          scenes=[dict(scene_id=1, description='目标')], summary='仅一片', warnings=[])
            on_verified(anchor.receipt_for(result, clips, seams))
            return result

        self.analyze.side_effect = answer
        stream, ticket, ev = self.started('run_agent', advanced_overwrite_track=True)
        builder = ui._tl_update

        def cancel_after_candidate(*args, **kwargs):
            result = builder(*args, **kwargs)
            self.cancel(ticket, self.state, self.page)
            return result

        with patch.object(ui, '_tl_update', side_effect=cancel_after_candidate) as candidate:
            updates = list(stream)
            candidate.assert_called_once()
        self.assertEqual(self.state['tasks'], prior)
        self.assertFalse(any(ui.tl_state in u or ui.undo_push in u for u in updates))
        self.assertIn('已取消', str(updates))
        self.assertFalse(Path(ev.scratch[0]).exists())
        self.assert_reset(updates)

    def test_assessment_keeps_lock_after_delete_until_its_thread_exits(self):
        ui = self.ui
        started, exiting, finish = (threading.Event() for _ in range(3))
        payload = json.dumps(dict(task_id='task1', track_id='t1', idx=0, start=0, end=2, n=1))

        def assess(messages, video, before, options, ev):
            started.set()
            ev.wait(6)
            exiting.set()
            finish.wait(6)
            messages.put(('error', 'not displayed'))

        with patch.object(ui, '_assess_worker', side_effect=assess):
            stream = ui.on_clip_assess(payload, self.state, 'local', ui.WEMM, None, '', None, {}, self.page)
            self.addCleanup(stream.close)
            pending = self.pool.submit(list, stream)
            try:
                self.assertTrue(started.wait(3))
                ui.on_del_task('task1', self.state)
                self.assertTrue(exiting.wait(3))
                self.assertFalse(pending.done())
                self.assertIn('正在处理', str(list(self.click())))
            finally:
                finish.set()
            updates = pending.result(5)
        self.assertNotIn('not displayed', str(updates))
        self.assertFalse(ui._TASK_JOBS)
        self.assertTrue(any(u.get(ui.assess_cfg_btn, {}).get('interactive') is True for u in updates))

    def test_two_editor_instances_and_stale_finally_cannot_steal_lease(self):
        from highlight_agent import job_cancellation as jobs
        ui = self.ui
        second = SimpleNamespace(_TASK_JOBS={}, _job_lock=threading.RLock())
        first = ui._job_register('task1', {})
        self.addCleanup(ui._job_finish, 'task1', first)
        self.assertIsNotNone(first)
        self.assertIsNone(jobs._job_register(second, 'task1', {}))
        ui._job_finish('task1', first)
        next_job = ui._job_register('task1', {})
        self.addCleanup(ui._job_finish, 'task1', next_job)
        ui._job_finish('task1', first)
        self.assertIs(ui._TASK_JOBS['task1'], next_job)
        self.assertIsNone(ui._job_register('task2', {}))
        ui._job_finish('task1', next_job)
        self.assertIsNone(ui._job_register('task1', {'expired': True}))
        self.assertFalse(ui._TASK_JOBS)

    def test_macos_smart_handoff_and_viclip_are_device_and_strategy_scoped(self):
        from highlight_agent.preprocessing import prep_actions
        from highlight_agent.agent.wemm_windows_pool import pool
        order = []

        @contextmanager
        def handoff(cancel):
            order.append('drain')
            try:
                yield
            finally:
                order.append('release')

        with patch.object(pool, 'gpu_handoff', handoff), patch.dict(os.environ, HIGHLIGHT_MAC_WARM='1'):
            for platform, strategy, device, merge, eager, lazy in [
                    ('darwin', 'smart_cut', 'auto', 'none', True, False),
                    ('darwin', 'smart_cut', 'auto', 'viclip', True, True),
                    ('darwin', 'scene_cut', 'auto', 'viclip', False, True),
                    ('darwin', 'smart_cut', 'cpu', 'viclip', False, False),
                    ('darwin', 'scene_cut', 'auto', 'none', False, False),
                    ('win32', 'smart_cut', 'auto', 'viclip', False, True),
                    ('linux', 'smart_cut', 'auto', 'viclip', False, False)]:
                order.clear()
                ev = threading.Event()
                with patch.object(sys, 'platform', platform), patch.object(self.ui, '_WIN_WARM', platform == 'win32'), \
                        patch.object(self.ui.accel, 'selected', return_value=device):
                    with prep_actions._prep_handoff(self.ui, strategy, merge, ev):
                        order.append('prep')
                self.assertEqual(order, ['drain', 'prep', 'release'] if eager else ['prep'])
                self.assertIs(getattr(ev, 'before_viclip', None), handoff if lazy else None)
