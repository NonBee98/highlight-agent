"""Windows 预读的 UI 边界。不开服务、不查设备，模型、硬编和显卡互斥量均用替身。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from importlib import util
import os
from pathlib import Path
import runpy
import sys
import tempfile
from threading import Barrier, Event
import unittest
from unittest.mock import MagicMock, Mock, call, patch


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class WindowsWarmUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio')), GRADIO_ANALYTICS_ENABLED='False',
                         HF_HUB_OFFLINE='1', HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='1'))
        import gradio as gr
        import uvicorn
        from highlight_agent.agent import acceleration, config, device_ui, wemm_runtime, wemm_windows_pool
        from highlight_agent.preprocessing import motion
        cls.rt = wemm_runtime
        cls.wp = wemm_windows_pool
        cls.motion = motion
        enter(patch.object(motion, '_UI_THREADS_CONFIGURED', False))
        enter(patch.object(config, 'RUNS_DIR', home))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch.object(device_ui, 'panel', return_value=(None,) * 3))
        enter(patch.object(gr, 'mount_gradio_app'))
        # 不创建 ProactorEventLoop；Windows 的 asyncio 自唤醒管道会绑定本地端口。
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        cls.server = enter(patch.object(uvicorn, 'run'))
        with patch('cv2.setNumThreads') as threads:
            cls.ui = cls.editor('win32', '1')
            threads.assert_called_once_with(1)
        cls.events = {f.name: f for f in cls.ui.app.fns.values()}

    @staticmethod
    def editor(platform, flag):
        spec = util.spec_from_file_location('highlight_agent._warm_test_app', util.find_spec('highlight_agent.app').origin)
        module = util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            with patch.object(sys, 'platform', platform), patch.dict(os.environ, HIGHLIGHT_WIN_WARM=flag):
                spec.loader.exec_module(module)
        finally:
            sys.modules.pop(spec.name)
        return module

    def setUp(self):
        from highlight_agent.advanced import scene_backend
        enter, ui = self.enterContext, self.ui
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.video = str(self.root / 'upload.mp4')
        Path(self.video).touch()
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui.accel, '_default', 'auto'))
        self.save = enter(patch.object(ui, '_save_settings', return_value=True))
        self.issue = enter(patch.object(ui, 'native_ai_issue', return_value=None))
        self.probe = enter(patch.object(ui.T, 'probe_video', return_value=dict(duration=2, fps=12, has_audio=False)))
        self.prefetch = enter(patch.object(self.rt, 'prefetch_wemm'))
        self.discard = enter(patch.object(self.rt, 'discard_wemm'))
        self.session = enter(patch.object(self.rt, 'warm_session', return_value=None))
        self.cold = enter(patch.object(self.rt, 'WeMMRuntime'))
        self.analyze = enter(patch.object(scene_backend, 'analyze', wraps=scene_backend.analyze))
        from itertools import cycle
        from highlight_agent.advanced import scene_highlight
        # 只替换媒体问答；由真实选片器产生、密封并复核零入选回执。
        replies = cycle(['{"概要":"湖面","事件":[["风景","白鹭起飞"]]}',
                         '{"开头":"湖面","后面":"水波"}',
                         '{"类别":"风景","事件号":0,"画面数":1,"主体可辨度":"良好","信息价值":"无","画面表现":"良好"}',
                         '{"1":["中等","良好"]}'])
        enter(patch.object(scene_backend, '_invoke', side_effect=replies))
        self.engine = enter(patch.object(scene_highlight, 'run_scene', wraps=scene_highlight.run_scene))
        self.threads = enter(patch('cv2.setNumThreads'))
        uuid = 'GPU-12345678-0000-0000-0000-000000000001'
        self.gpu = ui.accel.Device(ui.accel._key('cuda', uuid), 'GPU', 'cuda', 0, uuid)
        self.qsv = ui.accel.Device(ui.accel._key('qsv', 'intel'), 'Intel', 'qsv', 1)

    def workspace(self):
        ui = self.ui
        clip = dict(idx=1, start=0, end=2, physical=dict(blur='低', motion='中', shake='低'))
        prepared = dict(video=self.video, stamp=ui.scene_ui._stamp(self.video),
                        task_id='task1', track_id='t2', seams=(), clips=[clip])
        track = ui.Track('t2', '剪辑', 'edit', ui.scene_ui.prep_edl(prepared)).to_dict()
        task = ui.Task('task1', '项目1', self.video, tracks=[ui._source_track(), track],
                       duration=2, fps=25, active_track='t2').to_dict()
        task['_scene_prep'] = prepared
        return dict(active_task='task1', tasks=[task], _source={'video': self.video})

    def click(self, state, label='f'):
        return self.ui.run_agent(self.video, label, 1, 3, 6, False, None, state, self.ui.WEMM, progress=None)

    def test_warm_motion_does_not_reconfigure_opencv_across_tasks(self):
        ready = Barrier(2)

        def run(_):
            ready.wait(timeout=5)
            with self.assertRaises(InterruptedError):
                self.motion.analyze('unused')

        # 启动阶段的 setNumThreads(1) 已在 setUpClass 核对；截停解码，不依赖素材。
        self.motion.configure_ui_threads()  # 重入启动钩子也不能再改进程线程数。
        with patch('av.open', side_effect=InterruptedError), patch('os.cpu_count', return_value=8), \
                patch('cv2.getNumThreads', return_value=8), ThreadPoolExecutor(2) as pool:
            list(pool.map(run, range(2)))
        self.threads.assert_not_called()

    def test_standalone_and_cold_motion_keep_the_original_thread_policy(self):
        # 独立 CLI 即使继承预热环境变量或当前恰好是单线程，也没有 UI 的进程设置。
        for platform, flag in (('win32', '1'), ('win32', '0'), ('darwin', '1'), ('linux', '1')):
            standalone = platform == 'win32' and flag == '1'
            with self.subTest(platform=platform, flag=flag), patch.object(self.motion, '_UI_THREADS_CONFIGURED', False), \
                    patch.object(sys, 'platform', platform), patch.dict(os.environ, HIGHLIGHT_WIN_WARM=flag), \
                    patch('av.open', side_effect=InterruptedError), patch('cv2.getNumThreads', return_value=1):
                self.threads.reset_mock()
                if not standalone:
                    self.editor(platform, flag)
                self.threads.assert_not_called()
                with patch('os.cpu_count', return_value=8), self.assertRaises(InterruptedError):
                    self.motion.analyze('unused')
                self.threads.assert_called_once_with(4)

    def test_opt_in_only_and_other_platforms_unchanged(self):
        for platform, flag in (('win32', '0'), ('win32', 'true'), ('darwin', '1')):
            ui = self.editor(platform, flag)
            self.assertFalse(ui._warm_enabled())
            ui._warm_route('f', ui.WEMM, self.workspace())
            ui._discard_wemm()
        self.prefetch.assert_not_called()
        self.discard.assert_not_called()
        linux = self.editor('linux', '1')
        linux._warm_route('f', linux.WEMM, self.workspace())
        self.prefetch.assert_called_once_with()
        self.threads.assert_not_called()

    def test_upload_route_device_delete_clear_and_unload(self):
        ui = self.ui
        upload, switch = self.events['on_video_change'], self.events['_warm_route']
        self.assertEqual(switch.targets, [(ui.route._id, 'input'), (ui.local_model._id, 'input')])
        self.assertEqual(upload.concurrency_id, switch.concurrency_id)
        self.assertEqual(upload.inputs[-2:], [ui.route, ui.local_model])
        for state in (None, {'tasks': []}, dict(self.workspace(), _source={'expired': True})):
            switch.fn('f', ui.WEMM, state)
        ui._prefetch_wemm('f', ui.WEMM, str(self.root / 'missing'))
        list(upload.fn(self.video, {'proxy': self.video}, None, 'f', ui.WEMM))
        self.issue.return_value = '未就绪'
        switch.fn('f', ui.WEMM, self.workspace())
        self.issue.return_value = None
        self.prefetch.assert_not_called()
        order = Mock()
        order.attach_mock(self.prefetch, 'prefetch')
        order.attach_mock(self.probe, 'probe')
        update, = upload.fn({'path': self.video}, None, None, '本地小模型', ui.WEMM)
        self.assertEqual(order.mock_calls, [call.prefetch(), call.probe(self.video)])
        state = update[ui.tl_state]
        switch.fn('d', ui.WEMM, state)
        switch.fn('f', None, state)
        switch.fn('F', ui.WEMM, state)
        self.assertEqual(self.prefetch.call_count, 2)
        ui.accel.select('cpu')
        ui._save_device('cpu')
        self.save.assert_called_once_with({ui.device_ui.SETTING: 'cpu'})
        switch.fn('f', ui.WEMM, state)
        self.assertEqual(self.prefetch.call_count, 2)
        self.assertEqual(self.discard.call_count, 3)
        second = ui._new_task_id(state)
        state['tasks'].append(dict(state['tasks'][0], id=second))
        state = ui.on_del_task(second, state)['tl_state']
        self.assertEqual(self.discard.call_count, 3)
        state = ui.on_del_task(state['active_task'], state)['tl_state']
        self.assertFalse(state['tasks'])
        self.assertEqual(self.discard.call_count, 4)
        self.discard.side_effect = OSError
        reset, = upload.fn(None, None, state, 'f', ui.WEMM)
        self.assertIsNone(reset[ui.tl_state])
        self.events['_discard_wemm'].fn()
        self.assertEqual(self.discard.call_count, 6)
        self.analyze.assert_not_called()
        self.threads.assert_not_called()

    def test_main_finally_discards_even_on_shutdown_error(self):
        with patch.object(sys, 'platform', 'win32'), patch.object(self.motion, '_UI_THREADS_CONFIGURED', False), \
                patch.object(self.server, 'side_effect', RuntimeError('stop')):
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                runpy.run_module('highlight_agent.app', run_name='__main__', alter_sys=True)
        self.discard.assert_called_once_with()
        self.prefetch.assert_not_called()
        self.threads.assert_called_once_with(1)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_two_clicks_reuse_runtime_with_separate_jobs_then_cpu_starts_cold(self):
        ui, state = self.ui, self.workspace()
        client = Mock(spec=['ask', 'compare_pair'])
        lease = self.session.return_value = MagicMock()
        lease.__enter__.return_value = client
        jobs = []
        for i in range(2):
            stream = self.click(state)
            next(stream)
            if i:  # 第二次点击已经冻结设备，切 CPU 只影响下一次点击。
                ui.accel.select('cpu')
                ui._save_device('cpu')
            self.assertIn('保留原轨道', str(list(stream)))
            opts = self.analyze.call_args.kwargs
            jobs.append((opts['run_dir'], opts['cancel_event']))
            self.assertIs(opts['runtime'], client)
            self.assertIs(self.engine.call_args.kwargs['compare'].client, client)
            self.assertEqual(ui.accel.selected(opts['cancel_event']), 'auto')
            self.assertTrue(opts['cancel_event'].is_set())
            self.assertTrue((Path(opts['run_dir']) / 'result.json').is_file())
        self.assertEqual(self.session.call_args_list, [call(folder, cancel_event=ev) for folder, ev in jobs])
        self.assertNotEqual(jobs[0][0], jobs[1][0])
        self.assertIsNot(jobs[0][1], jobs[1][1])
        self.assertEqual(lease.__exit__.call_count, 2)
        self.cold.assert_not_called()
        self.session.return_value = None
        self.cold.return_value.__enter__.return_value = Mock(spec=['ask', 'compare_pair'])
        self.assertIn('保留原轨道', str(list(self.click(state))))
        self.cold.assert_called_once()
        self.assertEqual(ui.accel.selected(self.cold.call_args.kwargs['cancel_event']), 'cpu')
        self.assertNotIn('runtime', self.analyze.call_args.kwargs)
        self.threads.assert_not_called()

    def test_no_slot_uses_normal_analyze_cloud_never_borrows(self):
        self.prefetch.side_effect = RuntimeError
        update, = self.ui.on_video_change(self.video, None, None, 'f', self.ui.WEMM)
        self.assertEqual(update[self.ui.monitor], self.video)
        self.cold.return_value.__enter__.return_value = Mock(spec=['ask', 'compare_pair'])
        for session in (None, nullcontext(None)):
            self.session.return_value = session
            self.assertIn('保留原轨道', str(list(self.click(self.workspace()))))
            self.assertNotIn('runtime', self.analyze.call_args.kwargs)
        self.assertEqual(self.cold.call_count, 2)
        self.session.reset_mock()
        self.analyze.return_value = dict(edl=[], warnings=[])
        for label in ('d', 'e'):
            list(self.click(self.workspace(), label))
            self.assertEqual(self.analyze.call_args.kwargs['mode'], 'cloud')
            self.assertNotIn('runtime', self.analyze.call_args.kwargs)
        self.session.assert_not_called()

    def test_stale_or_failed_session_is_released_without_replaying_analysis(self):
        state = self.workspace()
        lease = self.session.return_value = MagicMock()
        lease.__enter__.side_effect = lambda: state['tasks'][0].update(active_track='t3')
        self.assertIn('原轨道已变化', str(list(self.click(state))))
        self.analyze.assert_not_called()
        lease.__enter__.side_effect = None
        lease.__enter__.return_value = Mock(spec=['compare_pair'])
        self.analyze.side_effect = RuntimeError('no replay')
        self.assertIn('分析失败', str(list(self.click(self.workspace()))))
        self.analyze.assert_called_once()
        self.assertEqual(lease.__exit__.call_count, 2)
        self.assertIs(lease.__exit__.call_args.args[0], RuntimeError)
        self.cold.assert_not_called()

    def _encoder_fixture(self, order, size=(160, 96)):
        # 只替换输入元数据、进程和输出校验，保留真正的选卡、分辨率预算、尝试与回退。
        from highlight_agent.agent import hardware_video as hw, native_runtime, track_video

        def probe(*args, **kwargs):
            order.probe()
            return (Fraction(0), Fraction(2), Fraction(1, 12), None), size

        def popen(cmd, **kwargs):
            codec = cmd[cmd.index('-c:v') + 1]
            if codec in ('h264_qsv', 'h264_amf'):
                order.dxgi(cmd[cmd.index('-init_hw_device') + 1])
            order.start(codec, self.wp.pool.handoffs)

            def reap(*_):
                order.reap(codec)

            proc = MagicMock(returncode=0)
            proc.__enter__.return_value = proc
            proc.poll.return_value = 0
            proc.communicate.return_value = (None, None)
            proc.__exit__.side_effect = reap
            Path(cmd[-1]).touch()
            return proc

        enter = self.enterContext
        enter(patch.object(sys, 'platform', 'win32'))
        enter(patch.object(native_runtime, '_win_api', side_effect=lambda name, *_: getattr(order, name)))
        enter(patch.object(track_video, '_probe', probe))
        enter(patch.object(track_video, '_verify', side_effect=lambda *a, **k: order.verify(self.wp.pool.handoffs)))
        enter(patch.object(hw.subprocess, 'Popen', popen))
        return enter(patch.object(self.ui.accel, 'inventory', return_value=(self.gpu,)))

    def _export(self, event, name='out.mp4'):
        return self.ui._render_track(self.video, [dict(start=0, end=1)], str(self.root / name), event)

    def test_encoder_waits_for_worker_exit_before_opening_even_a_free_mutex(self):
        pool, order = self.wp._Pool(), Mock()
        self._encoder_fixture(order)
        stopping, allow_exit = Event(), Event()

        def stop():
            stopping.set()
            if not allow_exit.wait(5):
                raise RuntimeError('blocked worker')

        def prepare(slot):
            slot._proc = Mock()
            slot._proc.poll.return_value = None
            slot._win_worker = Mock(stop=stop)
            return True

        self.discard.side_effect = pool.discard
        order.CreateMutexW.return_value = 17
        order.WaitForSingleObject.return_value = 0  # 互斥量早于进程句柄可用。
        with patch.object(self.rt, '_WINDOWS', True), patch.object(self.wp, 'pool', pool), \
                patch.object(self.wp._Slot, 'prepare', prepare), ThreadPoolExecutor(2) as executor:
            try:
                pool.prefetch()
                with pool.cv:
                    self.assertTrue(pool.cv.wait_for(lambda: pool.slot and pool.slot.ready, 3))
                job = executor.submit(self._export, self.ui._job_register(None))
                self.assertTrue(stopping.wait(3))
                order.probe.assert_called_once_with()
                executor.submit(self.ui._discard_wemm).result(timeout=1)  # 网页回调不能等进程。
                with self.assertRaises(TimeoutError):
                    job.result(timeout=.1)
                order.CreateMutexW.assert_not_called()
                order.start.assert_not_called()
                executor.submit(pool.prefetch).result(timeout=1)
                allow_exit.set()
                job.result(timeout=3)
                order.start.assert_called_once_with('h264_nvenc', 1)
                order.reap.assert_called_once_with('h264_nvenc')
                order.verify.assert_called_once_with(0)
                self.assertIsNone(pool.slot)
            finally:
                allow_exit.set()
                pool.shutdown()

    def test_automatic_encoder_waits_for_worker_and_unlocks_on_failure(self):
        self.enterContext(patch.object(self.wp.pool, 'discard', self.discard))
        ui, order = self.ui, Mock()
        self._encoder_fixture(order)
        order.attach_mock(self.discard, 'discard')
        order.CreateMutexW.return_value = 17
        order.WaitForSingleObject.side_effect = [0x102, 0x80]
        order.start.side_effect = RuntimeError('stop')
        event = ui._job_register(None)
        ui.accel.select('cpu')
        with self.assertRaises(RuntimeError):
            self._export(event)
        self.assertFalse(hasattr(event, 'before_encode'))
        self.assertEqual(order.mock_calls, [call.probe(), call.discard(),
                                            call.CreateMutexW(None, False, r'Local\HighlightAgent_NativeAI_GPU_v1'),
                                            call.WaitForSingleObject(17, 100), call.WaitForSingleObject(17, 100),
                                            call.start('h264_nvenc', 1), call.ReleaseMutex(17), call.CloseHandle(17)])
        order.reset_mock()
        order.start.side_effect = None
        self._export(ui._job_register(None), 'cpu.mp4')
        self.assertEqual(order.mock_calls, [call.probe(), call.start('libx264', 0), call.reap('libx264'), call.verify(0)])
        order.reset_mock()
        order.WaitForSingleObject.side_effect = lambda *_: event.set() or 0x102
        with self.assertRaises(InterruptedError):
            self._export(event)
        order.start.assert_not_called()
        order.ReleaseMutex.assert_not_called()
        order.CloseHandle.assert_called_once_with(17)

    def test_cpu_only_exports_never_evict_or_lock(self):
        self.enterContext(patch.object(self.wp.pool, 'discard', self.discard))
        for size, devices in (((4100, 64), (self.gpu,)), ((160, 96), ())):
            with self.subTest(size=size):
                order = Mock()
                order.WaitForSingleObject.return_value = 0
                inventory = self._encoder_fixture(order, size)
                inventory.return_value = devices
                self._export(self.ui._job_register(None), f'cpu{size[0]}.mp4')
                self.assertEqual(order.mock_calls, [call.probe(), call.start('libx264', 0), call.reap('libx264'), call.verify(0)])
                inventory.assert_called_once()
        self.discard.assert_not_called()

    def test_encoder_auto_releases_gpu_after_reap_and_before_retry(self):
        from highlight_agent.agent import hardware_video as hw
        order = Mock()
        self._encoder_fixture(order)
        order.CreateMutexW.return_value = 17
        order.WaitForSingleObject.return_value = 0
        order.reap.side_effect = [hw._Unavailable('device unavailable'), None]
        self._export(self.ui._job_register(None))
        self.assertEqual(order.mock_calls, [call.probe(), call.CreateMutexW(None, False, r'Local\HighlightAgent_NativeAI_GPU_v1'),
                                            call.WaitForSingleObject(17, 100), call.start('h264_nvenc', 1), call.reap('h264_nvenc'),
                                            call.ReleaseMutex(17), call.CloseHandle(17), call.start('libx264', 0),
                                            call.reap('libx264'), call.verify(0)])

    def test_dxgi_identity_is_rechecked_under_the_encoder_lock(self):
        accel, order = self.ui.accel, Mock()
        inventory = self._encoder_fixture(order)
        order.CreateMutexW.return_value = 17

        def cards(refresh=False):
            if locked:
                order.refresh_locked(refresh)
                if scenario == 'cancel_refresh':
                    event.set()
            return current

        def wait(handle, ms):
            nonlocal locked, current
            if order.WaitForSingleObject.call_count == 1:
                # 模拟交卡等锁期间热拔插。B 与 A 同型号、同序号，不在初始候选中。
                current = changed
                return 0x102
            locked = True
            if scenario == 'cancel_lock':
                event.set()
            return 0

        def release(handle):
            nonlocal locked
            locked = False

        inventory.side_effect = cards
        order.WaitForSingleObject.side_effect = wait
        order.ReleaseMutex.side_effect = release
        for kind in ('qsv', 'amf'):
            card = accel.Device(accel._key(kind, 'A'), 'same', kind, 2)
            replaced = accel.Device(accel._key(kind, 'B'), card.name, kind, card.index)
            moved = accel.Device(card.key, card.name, kind, 4)
            wrong_kind = accel.Device(card.key, card.name, 'amf' if kind == 'qsv' else 'qsv', card.index)
            second = accel.Device(accel._key(kind, 'C'), 'other', kind, 5)
            for scenario, changed in [('stable', (card,)), ('replaced', (replaced,)), ('gone', ()),
                                      ('moved', (replaced, moved)), ('kind', (wrong_kind,)),
                                      ('auto_stable', (card,)), ('auto_replaced', (replaced,)),
                                      ('auto_next', (replaced, second)), ('cancel_lock', (card,)),
                                      ('cancel_refresh', (card,))]:
                with self.subTest(kind=kind, scenario=scenario):
                    locked, event = False, Event()
                    current = (card, second) if scenario == 'auto_next' else (card,)
                    order.reset_mock()
                    auto = scenario.startswith('auto_')
                    accel.bind(event, 'auto' if auto else card.key)
                    name = f'{kind}-{scenario}.mp4'
                    error = (InterruptedError if scenario.startswith('cancel_') else
                             accel.DeviceError if not auto and scenario != 'stable' else None)
                    with self.assertRaises(error) if error else nullcontext():
                        self._export(event, name)
                    self.assertFalse(locked or self.wp.pool.handoffs or hasattr(event, 'before_encode'))
                    takes = 2 if scenario == 'auto_next' else 1
                    self.assertEqual(order.ReleaseMutex.call_count, takes)
                    self.assertEqual(order.CloseHandle.call_count, takes)
                    self.assertEqual(order.refresh_locked.call_args_list,
                                     [] if scenario == 'cancel_lock' else [call(True)] * takes)
                    self.assertEqual((self.root / name).exists(), not error)
                    if error:
                        order.start.assert_not_called()
                        self.assertNotIn('encode', accel.report(event))
                        continue
                    if scenario == 'auto_replaced':
                        order.dxgi.assert_not_called()
                        order.start.assert_called_once_with('libx264', 0)
                        self.assertLess(order.mock_calls.index(call.ReleaseMutex(17)),
                                        order.mock_calls.index(call.start('libx264', 0)))
                        self.assertIn('libx264', accel.report(event)['encode'])
                    else:
                        selected = second if scenario == 'auto_next' else card
                        n = selected.index
                        order.dxgi.assert_called_once_with(f'qsv=hw:hw,child_device={n},child_device_type=d3d11va'
                                                           if kind == 'qsv' else f'd3d11va=enc:{n}')
                        order.start.assert_called_once_with(f'h264_{kind}', 1)
                        self.assertIn(selected.label, accel.report(event)['encode'])

    def test_viclip_cuda_attempts_release_before_retry_or_cpu(self):
        from highlight_agent.agent import viclip_runtime as vi
        ui, pool, order = self.ui, self.wp.pool, []
        other = ui.accel.Device('second', 'second', 'cuda', 1, 'GPU-12345678-0000-0000-0000-000000000002')
        clips = [dict(idx=1, start=0, end=1)]

        def run(*args, mask, **kwargs):
            order.append((mask, pool.handoffs))
            if mask:
                raise vi._GPUUnavailable('fixture')
            return object(), {}

        with patch.object(sys, 'platform', 'win32'), patch.object(ui.accel, 'inventory', return_value=(self.gpu, other)), \
                patch.object(vi, '_run', side_effect=run), patch.object(pool, 'discard', self.discard):
            cancel = Event()
            cancel.before_viclip = pool.gpu_handoff
            vi.extract_centers(self.video, clips, cancel_event=cancel)
            self.assertEqual(order, [(self.gpu.uuid, 1), (other.uuid, 1), ('', 0)])
            self.assertEqual(self.discard.call_count, 2)
            self.assertEqual(ui.accel.report(cancel), {'viclip': 'CPU'})
            order.clear()
            pinned = Event()
            ui.accel.bind(pinned, self.gpu.key)
            pinned.before_viclip = pool.gpu_handoff
            with self.assertRaises(ui.accel.DeviceError):
                vi.extract_centers(self.video, clips, cancel_event=pinned)
            self.assertEqual(order, [(self.gpu.uuid, 1)])
            self.assertFalse(ui.accel.report(pinned))
            self.assertEqual(pool.handoffs, 0)

    def test_viclip_handoff_error_or_cancellation_is_not_a_device_retry(self):
        from highlight_agent.agent import viclip_runtime as vi

        @contextmanager
        def cancelled(cancel):
            cancel.set()
            yield

        @contextmanager
        def failed_release(cancel):
            yield
            raise vi._GPUUnavailable('handoff failed')

        with patch.object(sys, 'platform', 'win32'), patch.object(self.ui.accel, 'inventory', return_value=(self.gpu,)), \
                patch.object(vi, '_run', return_value=(object(), {})) as run:
            for factory, error, calls in ((cancelled, InterruptedError, 0), (failed_release, self.ui.accel.DeviceError, 1)):
                event = Event()
                event.before_viclip = factory
                run.reset_mock()
                with self.assertRaises(error):
                    vi.extract_centers(self.video, [dict(idx=1, start=0, end=1)], cancel_event=event)
                self.assertEqual(run.call_count, calls)
                self.assertFalse(self.ui.accel.report(event))

    def test_viclip_handoff_failure_has_priority_over_deadline(self):
        import numpy as np
        from highlight_agent.agent import acceleration as accel, viclip_runtime as vi
        from highlight_agent.preprocessing import preprocess as prep, shot_features

        other = accel.Device('second', 'second', 'cuda', 1, 'GPU-12345678-0000-0000-0000-000000000002')
        clips = [dict(idx=i + 1, start=i, end=i + 1) for i in range(2)]
        clock = Mock()  # 只替换 ViCLIP 模块的时钟，不影响真实交卡等待和 Gradio。
        pool = self.wp._Pool()

        @contextmanager
        def handoff(event):
            with pool.gpu_handoff(event):
                if attempts and fault in ('enter', 'interrupt', 'cancel'):
                    clock.monotonic.return_value += 2
                    if fault == 'interrupt':
                        raise InterruptedError('handoff interrupted')
                    if fault == 'cancel':
                        event.set()  # 与交接异常同时发生，取消优先。
                    raise accel.DeviceError('handoff refused')
                yield
                if len(attempts) == 2 and fault == 'exit':
                    clock.monotonic.return_value += 2
                    raise vi._GPUUnavailable('release failed')  # 交接本身失败，不能再试 CPU。

        def run(path, spans, lease, check, indices, *, mask):
            attempts.append((mask, pool.handoffs))
            if mask == self.gpu.uuid:
                clock.monotonic.return_value += vi._TIMEOUT - 1
                raise vi._GPUUnavailable('first device unavailable')
            if fault == 'compute':
                clock.monotonic.return_value += 2
                check()
            return np.eye(2, 512, dtype=np.float32), {'device': 'cuda' if mask else 'cpu'}

        def fake_render(*args):
            Path(args[-1]).write_bytes(bytes(prep._RAW_FRAME_BYTES))

        with patch.object(sys, 'platform', 'win32'), patch.object(vi, 'time', clock), \
                patch.object(accel, 'inventory', return_value=(self.gpu, other)), patch.object(vi, '_run', run), \
                patch.object(prep, '_render_cleaned', fake_render), patch.object(prep, 'native_ai_issue', return_value=None), \
                patch.object(shot_features, 'extract', return_value=[np.ones((1, 2))] * 2):
            for fault, error in [('enter', accel.DeviceError), ('exit', accel.DeviceError),
                                 ('interrupt', InterruptedError), ('cancel', InterruptedError), ('compute', TimeoutError)]:
                for merge in (False, True):
                    with self.subTest(fault=fault, merge=merge):
                        attempts = []
                        clock.monotonic.return_value = 0
                        event = Event()
                        event.before_viclip = handoff
                        fallback = merge and fault == 'compute'
                        with nullcontext() if fallback else self.assertRaises(error):
                            if merge:
                                _, _, stats, _ = prep._render_and_merge(
                                    'unused', self.video, [], False, clips, [], .5, 0, report=Mock(),
                                    merge_encoder='viclip', target_clips=1, cancel_event=event)
                                self.assertIn('TimeoutError', stats['fallback'])
                            else:
                                vi.extract_centers(self.video, clips, cancel_event=event)
                        expected = [(self.gpu.uuid, 1)]
                        if fault in ('exit', 'compute'):
                            expected.append((other.uuid, 1))
                        self.assertEqual(attempts, expected)
                        self.assertEqual(pool.handoffs, 0)
                        self.assertFalse(vi.last_stats())
                        self.assertNotIn('viclip', accel.report(event))
                        self.assertEqual(event.is_set(), fault == 'cancel')
            # 不沿用前一个任务的截止时刻、取消状态或设备统计。
            fault, attempts = 'success', []
            fresh = Event()
            fresh.before_viclip = handoff
            vi.extract_centers(self.video, clips, cancel_event=fresh)
            self.assertEqual(attempts, [(self.gpu.uuid, 1), (other.uuid, 1)])
            self.assertEqual(vi.last_stats(), {'device': 'cuda'})
            self.assertEqual(accel.report(fresh), {'viclip': other.label})

    def test_viclip_only_yields_gpu_at_actual_use_and_measures_final_clips(self):
        import av
        import numpy as np
        from highlight_agent.preprocessing import preprocess as prep, shot_features
        from highlight_agent.agent import viclip_runtime
        ui, order = self.ui, []
        self.enterContext(patch.object(self.wp.pool, 'discard', self.discard))
        self.discard.side_effect = lambda: order.append('discard')

        def encode(source, cleaned, good, audio, raw=None):
            order.append('encode')
            if raw:
                Path(raw).write_bytes(bytes(prep._RAW_FRAME_BYTES))
            with av.open(cleaned, 'w', format='matroska') as out:
                stream = out.add_stream('ffv1', rate=12)
                stream.width = stream.height = 64
                stream.pix_fmt = 'yuv420p'
                for i in range(24):
                    image = np.full((64, 64, 3), i * 8, np.uint8)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')))
                out.mux(stream.encode())

        def centers(*args, mask, **kwargs):
            order.append(('viclip', bool(mask), self.wp.pool.handoffs))
            return np.eye(2, 512, dtype=np.float32), {}

        with patch.object(sys, 'platform', 'win32'), patch.object(prep, 'extract_scene_frames', return_value=([], [1.])), \
                patch.object(prep, '_render_cleaned', side_effect=encode), \
                patch.object(shot_features, 'extract', return_value=[np.ones((1, 2))] * 2), \
                patch.object(ui.accel, 'inventory', return_value=(self.gpu,)) as inventory, \
                patch.object(viclip_runtime, '_run', side_effect=centers), \
                patch.object(ui, '_ensure_thumb_strip', return_value=[]), patch.object(ui.frame_tools, 'clip_bounds', return_value=None):
            cpu = ['encode', ('viclip', False, 0)]
            for device, target, devices, expected in [('auto', 2, (self.gpu,), ['encode']), ('cpu', 1, (self.gpu,), cpu),
                                                      ('auto', 1, (), cpu), ('auto', 1, (self.qsv,), cpu),
                                                      ('auto', 1, (self.gpu,), ['encode', 'discard', ('viclip', True, 1)])]:
                order.clear()
                inventory.return_value = devices
                ui.accel.select(device)
                upload, = ui.on_video_change(self.video, None, None, 'f', ui.WEMM)
                stream = ui.run_preprocess(self.video, 'scene_cut', .5, .5, .5, 0, False, .1, False, 1.5,
                                           False, .15, False, .5, upload[ui.tl_state], merge_encoder='viclip',
                                           target_clips=target, progress=Mock())
                updates = list(stream)
                self.assertEqual(order, expected)
                committed, = [u[ui.tl_state] for u in updates if ui.tl_state in u]
                track = ui._active(ui._cur_task(committed))
                self.assertEqual(len(track['clips']), target)
                self.assertTrue(all(set(c['physical']) == {'motion', 'shake', 'blur'} for c in track['clips']))
            order.clear()
            with patch.object(self.wp.pool, 'gpu_handoff', side_effect=RuntimeError('handoff failed')):
                stream = ui.run_preprocess(self.video, 'scene_cut', .5, .5, .5, 0, False, .1, False, 1.5,
                                           False, .15, False, .5, upload[ui.tl_state], merge_encoder='viclip',
                                           target_clips=1, progress=Mock())
                updates = list(stream)
                self.assertEqual(order, ['encode'])
                self.assertIn(ui.device_ui.NOT_READY, str(updates))
                self.assertFalse(any(ui.tl_state in u for u in updates))
        self.assertEqual(self.wp.pool.handoffs, 0)
        self.threads.assert_not_called()


if __name__ == '__main__':
    unittest.main()
