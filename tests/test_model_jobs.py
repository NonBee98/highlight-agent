"""真实 Gradio 入口、切片分支和 CLI；隔离下载、设备、媒体编解码和推理。"""
import asyncio
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from importlib import util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent import bootstrap, highlight_cli as cli, model_fetch, runtime_setup
from highlight_agent.agent import acceleration as accel, config, model_devices
from highlight_agent.preprocessing import preprocess as prep
from highlight_agent.preprocessing import shot_features
from highlight_agent.agent import track_video, viclip_runtime
from highlight_agent.model_fetch import ensure as real_ensure


def render(_, cleaned, good, audio, raw=None):
    Path(cleaned).touch()
    if raw:
        Path(raw).write_bytes(bytes(16 * prep._RAW_FRAME_BYTES))


def download(key, cancel, report, *, session):
    report(None, key + ' 检查依赖', False)
    report(0., key + ' 开始自动下载', True)
    report(.37, key + ' 下载中', False)
    report(1., key + ' 下载校验完成', True)


class Media(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.video = str(self.root / 'source.mp4')
        Path(self.video).touch()
        enter(patch.object(config, 'RUNS_DIR', str(self.root)))
        enter(patch.object(accel, '_default', 'cpu'))
        enter(patch.object(accel, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch.object(prep.T, 'probe_video', return_value=dict(duration=4, has_audio=False, fps=25)))
        enter(patch.object(prep, '_scan_quality', return_value=([], [], [])))
        self.cuts = enter(patch.object(prep, 'extract_scene_frames', return_value=([], [2.])))
        self.render = enter(patch.object(prep, '_render_cleaned', side_effect=render))
        self.mobile = enter(patch.object(shot_features, 'extract', return_value=[np.ones((1, 2))] * 2))
        self.centers = enter(patch.object(viclip_runtime, 'extract_centers', return_value=np.eye(2, 512, dtype=np.float32)))
        self.ensure = enter(patch.object(model_fetch, 'ensure', side_effect=download))
        self.start = enter(patch.object(runtime_setup, 'start'))
        self.install = enter(patch.object(model_fetch, 'install', side_effect=AssertionError('禁止真实下载')))

    def keys(self):
        return [c.args[0] for c in self.ensure.call_args_list]


class MergeJobs(Media):
    def merge(self, callback, *, target=0, maximum=0, seams=()):
        cancel = threading.Event()
        if callback is not None:
            cancel.ensure_model = callback
        clips = [dict(idx=1, start=0., end=2.), dict(idx=2, start=2., end=4.)]
        return prep._render_and_merge(self.video, str(self.root / 'out.mp4'), [], False, clips, seams,
                                      1., maximum, report=Mock(), merge_encoder='viclip',
                                      target_clips=target, cancel_event=cancel)

    def test_eligibility_and_real_center_gate(self):
        calls = []
        for opts in (dict(target=2), dict(target=1, seams=(2.,)), dict(maximum=3.), dict(seams=(2.,))):
            self.merge(calls.append, **opts)
        self.mobile.assert_not_called()
        self.assertFalse(calls)
        self.mobile.return_value = [np.array([[1., 0.]]), np.array([[0., 1.]])]
        self.merge(calls.append)
        self.assertEqual(calls, ['mobile'])
        self.centers.assert_not_called()
        self.merge(calls.append, target=1)
        self.assertEqual(calls, ['mobile', 'mobile', 'viclip'])
        self.centers.assert_called_once()
        self.merge(None, target=1)
        self.ensure.assert_not_called()

    def test_no_viclip_blame_for_missing_first_stage_or_bad_sidecar(self):
        self.mobile.side_effect = FileNotFoundError('private-path')
        with patch.object(prep, 'native_ai_issue') as issue:
            for target in (0, 1):
                _, clips, merge, note = self.merge(None, target=target)
                self.assertEqual((len(clips), merge['fallback_stage']), (2, 'mobile'))
                self.assertIn('CPUBone-Nano', note)
                self.assertIn('仅校正片长', note)
                self.assertNotIn('ViCLIP', note)
                self.assertNotIn('private-path', note)
            self.render.side_effect = lambda *args: Path(args[-1]).touch() if len(args) > 4 else None
            callback = Mock()
            _, _, merge, note = self.merge(callback, target=1)
            self.assertEqual(merge['fallback_stage'], 'sidecar')
            self.assertNotIn('ViCLIP', note)
            self.assertNotIn('MobileNet', note)
            callback.assert_not_called()
            self.centers.assert_not_called()
            issue.assert_not_called()

    def test_preparation_failure_does_not_replace_error_or_continue_inference(self):
        with patch.object(prep, 'native_ai_issue', return_value='错误归因') as issue:
            callback = Mock(side_effect=[None, prep.ModelPreparationError('运行库校验失败')])
            _, _, stats, note = self.merge(callback, target=1)
        self.assertEqual(stats['fallback_stage'], 'viclip')
        self.assertIn('运行库校验失败', note)
        self.assertIn('仅校正片长', note)
        issue.assert_not_called()
        self.centers.assert_not_called()
        for failure in (InterruptedError, accel.DeviceError):
            for stage in ('mobile', 'viclip'):
                with self.subTest(stage=stage, failure=failure), self.assertRaises(failure):
                    self.merge(Mock(side_effect=[failure] if stage == 'mobile' else [None, failure]), target=1)
        self.assertFalse(list(self.root.glob('.shots-*')))


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class EditorJobs(Media):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=root, HIGHLIGHT_RUNTIME_ROOT=root,
                         HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0', HF_HUB_OFFLINE='1',
                         GRADIO_ANALYTICS_ENABLED='False', GRADIO_TEMP_DIR=str(Path(root, 'gradio'))))
        enter(patch.object(config, 'RUNS_DIR', root))
        enter(patch.object(accel, 'inventory', side_effect=AssertionError('禁止检测设备')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        spec = util.spec_from_file_location('highlight_agent._model_jobs', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        with patch.object(model_fetch, 'ensure') as ensure, patch.object(runtime_setup, 'start') as start:
            spec.loader.exec_module(cls.ui)
            ensure.assert_not_called()
            start.assert_not_called()
        cls.events = {e.name: e for e in cls.ui.app.fns.values()}

    def setUp(self):
        super().setUp()
        from highlight_agent.advanced import clip_assessment, scene_backend
        ui, enter = self.ui, self.enterContext
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui, '_warm_enabled', return_value=False))
        self.issue = enter(patch.object(ui, 'native_ai_issue', return_value=None))
        self.request = ui.gr.Request(session_hash='page', client={'host': '127.0.0.1'},
                                     headers={'origin': 'http://localhost:7860', 'host': 'localhost:7860'})
        physical = dict(blur='低', motion='低', shake='低')
        pre = dict(video=self.video, stamp=ui.scene_ui._stamp(self.video), task_id='task1', track_id='t2',
                   seams=(), clips=[dict(idx=1, start=0., end=2., physical=physical)])
        self.track = dict(id='t2', kind='edit', name='剪辑', clips=ui.scene_ui.prep_edl(pre))
        self.task = dict(id='task1', video_path=self.video, duration=4., active_track='t2',
                         tracks=[self.track], _scene_prep=pre)
        self.state = dict(active_task='task1', tasks=[self.task], _source={'video': self.video})
        source = dict(id='task2', video_path=self.video, duration=4., active_track='source',
                      tracks=[ui._source_track()])
        self.raw = dict(active_task='task2', tasks=[source], _source={'video': self.video})
        self.measure = enter(patch.object(ui.scene_ui, 'measure_final', return_value={}))
        self.commit = enter(patch.object(ui, 'send_to_editing', return_value={ui.tl_state: self.raw}))
        self.analyze_real = scene_backend.analyze
        self.analyze = enter(patch.object(scene_backend, 'analyze', return_value=dict(
            edl=[dict(description='事件')], warnings=[], scenes=[{}], summary='场景')))
        self.checked_real = ui.scene_ui.checked_edl
        self.checked = enter(patch.object(ui.scene_ui, 'checked_edl', return_value=[dict(start=0., end=2., seg_ids=[1])]))
        self.update = enter(patch.object(ui, '_tl_update', return_value={'tl_state': self.state}))
        self.assess = enter(patch.object(clip_assessment, 'assess_clip', return_value={}))
        enter(patch.object(ui, '_assessed_clip', side_effect=lambda clip, _: clip))

    def click(self, name, request, **values):
        from gradio.helpers import special_args
        ui, event = self.ui, self.events[name]
        items = dict(video=self.video, tl_state=self.state, local_model=ui.WEMM, route='f',
                     wemm_batch=False, advanced_overwrite_track=True, assess_mode='local', assess_cursor={},
                     assess_local=ui.WEMM, p_strategy='scene_cut', min_clip_d=1., max_clip_d=0.,
                     merge_encoder='viclip', prep_target_clips=1, repeat_strength=0., use_motion=False,
                     clip_assess=json.dumps(dict(task_id='task1', track_id='t2', idx=0, start=0, end=2, n=1)))
        items.update(values)
        replace = {getattr(ui, k): v for k, v in items.items()}
        args, *_ = special_args(event.fn, [replace.get(c, c.value) for c in event.inputs], request=request)
        self.assertIs(args[-1], request)
        self.assertIn(ui.agent_prog, event.outputs)
        return event.fn(*args)

    def logs(self, updates):
        return [u[self.ui.log_all] for u in updates if isinstance(u.get(self.ui.log_all), str)]

    def assert_download(self, updates, key):
        ui = self.ui
        latest = self.logs(updates)[-1]
        self.assertEqual(latest.count(key + ' 开始自动下载'), 1)
        self.assertEqual(latest.count(key + ' 下载校验完成'), 1)
        self.assertNotIn('下载中', latest)
        self.assertTrue(any("data-percent='37'" in u.get(ui.agent_prog, '') and key in u[ui.agent_prog]
                            and ui.log_all not in u for u in updates))
        self.assertTrue(all(c.kwargs['session'] == 'page' for c in self.ensure.call_args_list))
        self.assertFalse(ui._TASK_JOBS)

    def test_prefetch_requires_completed_runtime_without_waiting_or_installing(self):
        from highlight_agent.agent import wemm_runtime
        ui, enter = self.ui, self.enterContext
        enter(patch.object(ui, '_warm_enabled', return_value=True))
        enter(patch.object(accel, 'preference', return_value='auto'))
        prefetch = enter(patch.object(wemm_runtime, 'prefetch_wemm'))
        snapshot = enter(patch.object(runtime_setup, 'snapshot'))
        status = enter(patch.object(bootstrap, 'ai_state'))
        wait = enter(patch.object(runtime_setup, 'wait'))
        install = enter(patch.object(bootstrap, 'install_ai'))
        for windows in (True, False):
            with patch.object(ui, '_WIN_WARM', windows):
                for phase, state, allowed in [('running', 'ready', False), ('failed', 'existing', False),
                                              ('idle', 'busy', False), ('skipped', 'incomplete', False),
                                              ('skipped', 'missing', False), ('ready', 'busy', False),
                                              ('ready', 'incomplete', False), ('ready', 'ready', True),
                                              ('skipped', 'existing', True), ('skipped', 'external', True)]:
                    with self.subTest(windows=windows, phase=phase, state=state):
                        snapshot.return_value = (phase, '')
                        status.return_value = state
                        status.reset_mock()
                        prefetch.reset_mock()
                        ui._warm_route('f', ui.WEMM, self.state)
                        self.assertEqual(prefetch.called, allowed)
                        if phase in ('running', 'failed'):
                            status.assert_not_called()
        prefetch.reset_mock()
        snapshot.side_effect = [('skipped', ''), ('running', '')]
        ui._warm_route('f', ui.WEMM, self.state)  # 核对文件期间另一请求开始安装。
        snapshot.side_effect = None
        with patch.dict(model_fetch.active, {'install': None}):
            ui._warm_route('f', ui.WEMM, self.state)
        with model_fetch.guard:
            ui._warm_route('f', ui.WEMM, self.state)  # 忙时不等待设置窗口的锁。
        prefetch.assert_not_called()
        self.start.assert_not_called()
        wait.assert_not_called()
        install.assert_not_called()
        self.ensure.assert_not_called()

    def test_prefetch_observes_install_lock_and_uncommitted_files(self):
        from highlight_agent import native_bundle
        from highlight_agent.agent import wemm_runtime
        ui, enter = self.ui, self.enterContext
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root), HIGHLIGHT_PORTABLE='0'))
        os.environ.pop('HIGHLIGHT_WEMM_PYTHON', None)
        enter(patch.object(ui, '_warm_enabled', return_value=True))
        enter(patch.object(accel, 'preference', return_value='auto'))
        enter(patch.object(runtime_setup, 'snapshot', return_value=('skipped', '')))
        prefetch = enter(patch.object(wemm_runtime, 'prefetch_wemm'))
        folder = self.root / '.venv-wemm'
        folder.mkdir()
        marker = folder / '.installing'
        marker.touch()
        ui._prefetch_wemm('f', ui.WEMM, self.video)
        marker.unlink()
        with native_bundle._install_lock(self.root):
            self.assertTrue(bootstrap.ai_busy())
            ui._prefetch_wemm('f', ui.WEMM, self.video)
        (folder / '.highlight-verified').touch()  # 校验标记在，但环境文件不完整。
        ui._prefetch_wemm('f', ui.WEMM, self.video)
        prefetch.assert_not_called()
        self.ensure.assert_not_called()
        self.start.assert_not_called()

    def test_network_transitions_survive_all_job_summaries(self):
        ui = self.ui

        def transfer(key, progress, cancel):
            label = model_fetch._NAMES[key]
            progress(.37, f'{label} · 等待网络 30 秒 · 37%')
            progress(.37, f'{label} · 等待网络 45 秒 · 37%')
            progress(.37, f'{label} · 正在重试 1/3 · 37%')
            progress(.37, f'{label} · 已恢复下载 · 37%')
            progress(.56, f'{label} · 下载中 · 56%')
            if success:
                progress(1., f'{label} · 下载校验完成')
                return '下载校验完成'
            return f'{label} · 网络重试耗尽，下载失败。'

        # 由真实 ensure 判定网络阶段转换；隔离清单、运行库及传输，不用套接字或模型。
        self.ensure.side_effect = real_ensure
        self.install.side_effect = transfer
        self.enterContext(patch.object(model_fetch, '_inventory', return_value=([SimpleNamespace(name='w', size=100)], False)))
        self.enterContext(patch.object(model_fetch, '_wait_runtime', return_value=None))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0', HIGHLIGHT_PORTABLE='0'))
        for name in ('run_preprocess', 'run_agent', 'on_clip_assess'):
            opts = dict(tl_state=self.raw, merge_encoder='mobilenet') if name == 'run_preprocess' else {}
            for success in (True, False):
                with self.subTest(name=name, success=success):
                    updates = list(self.click(name, self.request, **opts))
                    last = self.logs(updates)[-1]
                    expected = ['开始自动下载', '等待网络', '正在重试', '已恢复下载',
                                '下载校验完成' if success else '网络重试耗尽，下载失败']
                    self.assertEqual([last.count(t) for t in expected], [1] * len(expected), last)
                    self.assertEqual(sorted(expected, key=last.index), expected)
                    self.assertNotIn('45 秒', last)
                    self.assertNotIn('取消', last)
                    self.assertTrue(any("data-percent='37'" in u.get(ui.agent_prog, '')
                                        and '等待网络 45 秒' in u[ui.agent_prog] and ui.log_all not in u
                                        for u in updates))
                    if not success:
                        self.assertNotIn('下载校验完成', last)
                        self.assertIn('仅校正片长' if name == 'run_preprocess' else '保留原轨道', last)
        self.analyze.assert_called_once()
        self.assess.assert_called_once()

    def test_slow_cancel_ack_is_not_lost_on_the_next_heartbeat(self):
        ui = self.ui
        def paused(key, cancel, report, *, session):
            report(.37, '等待网络 30 秒', True)
            cancel.set()
            if resume.wait(4):
                report(None, '已取消下载。', True)
            raise InterruptedError

        self.ensure.side_effect = paused
        for name in ('run_preprocess', 'run_agent', 'on_clip_assess'):
            with self.subTest(name=name):
                resume = threading.Event()
                opts = dict(tl_state=self.raw) if name == 'run_preprocess' else {}
                stream = self.click(name, self.request, **opts)
                try:
                    next(u for u in stream if '等待网络' in str(u.get(ui.log_all)))
                    self.assertEqual(next(stream)[ui.log_all], ui.gr.skip())
                    resume.set()
                    last = self.logs(list(stream))[-1]
                    self.assertEqual(last.count('已取消下载。'), 1)
                    self.assertIn('等待网络 30 秒', last)
                    self.assertNotIn('失败', last)
                    self.assertNotIn('降级', last)
                finally:
                    resume.set()
                    stream.close()
        self.commit.assert_not_called()
        self.analyze.assert_not_called()
        self.assess.assert_not_called()

    def test_real_preprocess_job_progress_and_commit(self):
        updates = list(self.click('run_preprocess', self.request, tl_state=self.raw))
        self.assertEqual(self.keys(), ['mobile', 'viclip'])
        for key in self.keys():
            self.assert_download(updates, key)
        cancel = self.ensure.call_args_list[0].args[1]
        self.assertIs(self.centers.call_args.kwargs['cancel_event'], cancel)
        self.assertIs(self.measure.call_args.args[1], cancel)
        self.commit.assert_called_once()
        self.assertIn('预处理完成', self.logs(updates)[-1])
        self.assertFalse(hasattr(cancel, 'ensure_model'))
        self.start.assert_not_called()

    def test_failure_is_durable_and_correctly_attributed(self):
        def fail(key, cancel, report, *, session):
            report(0., 'MobileNet 开始下载', True)
            report(None, 'MobileNet 下载失败', True)
            return 'MobileNet 下载失败'
        self.ensure.side_effect = fail
        updates = list(self.click('run_preprocess', self.request, tl_state=self.raw))
        self.assertEqual(self.keys(), ['mobile'])
        last = self.logs(updates)[-1]
        for text in ('MobileNet 开始下载', 'MobileNet 下载失败', '仅校正片长'):
            self.assertIn(text, last)
        self.assertNotIn('ViCLIP', last)
        self.mobile.assert_not_called()
        self.centers.assert_not_called()
        self.commit.assert_called_once()

    def test_real_model_registration_and_panel_cancellation_are_session_scoped(self):
        # 走真实 ensure / guard / 设置面板 stop；替换清单及文件传输，不接触安装目录。
        ui = self.ui
        self.ensure.side_effect = real_ensure
        started, finished = threading.Event(), threading.Event()
        def transfer(key, progress, cancel):
            started.set()
            progress(.37, 'MobileNet · 下载 · 37%')
            cancel.wait(5)
            finished.set()
            raise InterruptedError
        self.install.side_effect = transfer
        with patch.object(model_fetch, '_inventory', return_value=([model_fetch.wm._MOBILE], False)), \
                patch.dict(os.environ, HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0', HIGHLIGHT_PORTABLE='0'):
            stream = self.click('run_preprocess', self.request, tl_state=self.raw)
            try:
                live = next(u[ui.agent_prog] for u in stream if "data-percent='37'" in u.get(ui.agent_prog, ''))
                self.assertNotIn('37%', live)
                self.assertTrue(started.is_set())
                with model_fetch.guard:
                    owner = model_fetch.active['page']
                self.assertIs(owner, ui._TASK_JOBS['task2'])
                stop = self.events['stop'].fn
                stop(ui.gr.Request(session_hash='other', **self.request.kwargs))
                self.assertFalse(owner.is_set())
                stop(self.request)
                self.assertTrue(owner.is_set())
                self.assertTrue(finished.wait(2))
                last = self.logs(list(stream))[-1]
            finally:
                stream.close()
        self.assertIn('开始自动下载', last)
        self.assertIn('已取消下载', last)
        self.assertNotIn('项目被关闭', last)
        self.assertFalse(model_fetch.active)
        self.assertFalse(ui._TASK_JOBS)
        self.commit.assert_not_called()

    def test_real_runtime_failure_prevents_weight_transfer_and_inference(self):
        self.ensure.side_effect = real_ensure
        with patch.object(runtime_setup, 'wait', return_value='独立 PyTorch 运行库安装失败'):
            last = self.logs(list(self.click('run_agent', self.request)))[-1]
        self.assertEqual(last.count('独立 PyTorch 运行库安装失败'), 1)
        self.assertNotIn('缺少权重', last)
        self.assertIn('保留原轨道', last)
        self.assertFalse(model_fetch.active)
        self.install.assert_not_called()
        self.issue.assert_not_called()
        self.analyze.assert_not_called()

    def test_preparation_precedes_native_check_and_same_job_resumes(self):
        # A successful track update requires an authenticated scene receipt. Only replace model answers.
        from test_batch_scene import _PairClient, _video
        _video(Path(self.video))
        pre = self.task['_scene_prep']
        pre['stamp'] = self.ui.scene_ui._stamp(self.video)
        self.track = self.ui.Track('t2', '剪辑', 'edit', self.ui.scene_ui.prep_edl(pre)).to_dict()
        self.task = self.ui.Task('task1', '项目1', self.video, duration=4., active_track='t2',
                                 tracks=[self.ui._source_track(), self.track]).to_dict()
        self.task['_scene_prep'] = pre
        self.state['tasks'] = [self.task]
        self.analyze.side_effect = lambda *a, **kw: self.analyze_real(*a, runtime=_PairClient(), **kw)
        self.checked.side_effect = self.checked_real
        order = []
        self.ensure.side_effect = lambda *a, **kw: (order.append(a[0]), download(*a, **kw))[1]
        self.issue.side_effect = lambda key: order.append('check ' + key)
        for name, target in [('run_agent', self.analyze), ('on_clip_assess', self.assess)]:
            with self.subTest(name=name):
                order.clear()
                updates = list(self.click(name, self.request))
                self.assertEqual(order, ['wemm', 'check wemm'])
                self.assert_download(updates, 'wemm')
                target.assert_called_once()
                self.assertIs(self.ensure.call_args.args[1], target.call_args.kwargs['cancel_event'])
        self.assertFalse(self.analyze.call_args.kwargs['wemm_batch'])
        self.checked.assert_called_once()
        self.update.assert_called_once()
        self.assertTrue(self.update.call_args.kwargs['overwrite_track'])
        self.assertEqual(self.assess.call_args.args, (self.video, 0., 2.))

    def test_no_authority_on_unverified_clicks_cloud_or_invalid_tracks(self):
        ui = self.ui
        for req in (None, ui.gr.Request(session_hash='remote'),
                    ui.gr.Request(session_hash='', **self.request.kwargs),
                    ui.gr.Request(session_hash='foreign', client={'host': '127.0.0.1'},
                                  headers={'origin': 'http://localhost:8000', 'host': 'localhost:7860'})):
            list(self.click('run_agent', req))
            list(self.click('run_preprocess', req, tl_state=self.raw))
            list(self.click('on_clip_assess', req))
        list(self.click('run_agent', self.request, route='d'))
        list(self.click('on_clip_assess', self.request, assess_mode='cloud', assess_provider='kimi',
                        assess_model='test', assess_model_owner='kimi'))
        self.assertEqual(self.analyze.call_args.kwargs['mode'], 'cloud')
        self.assertEqual(self.assess.call_args.kwargs['mode'], 'cloud')
        self.analyze.reset_mock()
        self.assess.reset_mock()
        ui._warm_route('f', ui.WEMM, self.state)
        list(self.click('run_agent', self.request, tl_state=self.raw))
        list(self.click('run_agent', self.request, video='unrelated'))
        list(self.click('run_preprocess', self.request, tl_state=self.raw, prep_target_clips=-1))
        with patch.dict(self.track, clips=[]):
            list(self.click('run_agent', self.request))
            list(self.click('on_clip_assess', self.request))
        Path(self.video).unlink()
        list(self.click('run_agent', self.request))
        list(self.click('run_preprocess', self.request, tl_state=self.raw))
        list(self.click('on_clip_assess', self.request))
        self.analyze.assert_not_called()
        self.assess.assert_not_called()
        self.ensure.assert_not_called()

    def test_wemm_failure_and_device_error_preserve_track(self):
        original = self.track['clips']
        for failure, expected in [(lambda *a, **k: 'WeMM 下载失败', '不会自动转云'),
                                  (OSError('private-path'), 'WeMM 准备失败'),
                                  (accel.DeviceError('private-path'), self.ui.device_ui.NOT_READY),
                                  (InterruptedError('private-path'), '取消')]:
            self.ensure.side_effect = failure
            for name in ('run_agent', 'on_clip_assess'):
                log = self.logs(list(self.click(name, self.request)))[-1]
                self.assertIn(expected, log)
                self.assertNotIn('private-path', log)
        self.assertIs(self.track['clips'], original)
        self.analyze.assert_not_called()
        self.assess.assert_not_called()
        self.update.assert_not_called()
        self.issue.assert_not_called()

    def test_legacy_local_click_and_empty_track(self):
        with patch.object(self.ui, 'SCENE_LAB', False), patch('highlight_agent.advanced.pipeline_wemm.WeMMAgent') as agent:
            with patch.dict(self.track, clips=[]):
                list(self.click('run_agent', self.request))
            self.ensure.assert_not_called()
            agent.return_value.run.return_value = iter([dict(type='error', message='测试结束')])
            updates = list(self.click('run_agent', self.request))
            self.assert_download(updates, 'wemm')
            agent.assert_called_once()
            self.assertIs(agent.call_args.kwargs['cancel_event'], self.ensure.call_args.args[1])

    def test_cancel_or_close_releases_owner_without_fallback(self):
        ui = self.ui
        for close in (False, True):
            finished = threading.Event()
            def waiting(key, cancel, report, *, session):
                report(0., 'MobileNet 开始下载', True)
                if close:
                    if not cancel.wait(5):
                        raise AssertionError('未传递关闭通知')
                else:
                    cancel.set()
                raise InterruptedError
            def run(*a, **kw):
                try:
                    return prep.preprocess_video(*a, **kw)
                finally:
                    finished.set()
            self.ensure.side_effect = waiting
            with patch.object(ui, 'preprocess_video', side_effect=run):
                stream = self.click('run_preprocess', self.request, tl_state=self.raw)
                if close:
                    next(u for u in stream if 'MobileNet 开始下载' in str(u.get(ui.log_all)))
                    stream.close()
                else:
                    log = self.logs(list(stream))[-1]
                    self.assertIn('已取消', log)
                    self.assertNotIn('项目被关闭', log)
                    self.assertNotIn('降级', log)
                self.assertTrue(finished.wait(5))
                self.assertTrue(self.ensure.call_args.args[1].is_set())
                self.assertFalse(ui._TASK_JOBS)
                self.assertFalse(prep._ACTIVE_RUNS)
        self.commit.assert_not_called()
        self.measure.assert_not_called()
        self.mobile.assert_not_called()

    def test_stale_workspace_after_first_yield(self):
        for name, state in [('run_preprocess', self.raw), ('run_agent', self.state), ('on_clip_assess', self.state)]:
            stream = self.click(name, self.request, tl_state=state)
            next(stream)
            self.ui._retire_source(state)
            list(stream)
            self.assertFalse(self.ui._TASK_JOBS)
            state['_source'] = {'video': self.video}
        self.ensure.assert_not_called()

    def test_closing_local_stream_releases_job_during_download(self):
        for name in ('run_agent', 'on_clip_assess'):
            stopped = threading.Event()

            def wait_for_close(key, cancel, report, *, session):
                report(0., 'WeMM 开始下载', True)
                if cancel.wait(5):
                    stopped.set()
                raise InterruptedError

            self.ensure.side_effect = wait_for_close
            stream = self.click(name, self.request)
            next(u for u in stream if 'WeMM 开始下载' in str(u.get(self.ui.log_all)))
            stream.close()
            self.assertTrue(stopped.wait(2))
            self.assertFalse(self.ui._TASK_JOBS)
        self.assess.assert_not_called()
        self.analyze.assert_not_called()


class LocalCLI(Media):
    def setUp(self):
        super().setUp()
        enter = self.enterContext
        enter(patch.dict(os.environ, HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0', HIGHLIGHT_PORTABLE='0',
                         HIGHLIGHT_RUNTIME_ROOT=str(self.root)))
        self.probe = enter(patch.object(cli, '_probe', return_value=dict(duration=4)))
        self.issue = enter(patch.object(model_devices, 'native_ai_issue', return_value=None))
        self.select = enter(patch.object(cli, '_select', return_value=([dict(start=0., end=2.)], 1)))
        enter(patch.object(track_video, 'render_track', side_effect=lambda v, c, path, e: Path(path).touch()))
        self.start.side_effect = lambda: print('安装器杂音')
        self.output = self.root / 'out.mp4'

    def command(self, *extra, success=True, op='auto'):
        args = [op, self.video, '-o', str(self.output), '--device', 'cpu', *extra]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(args)
        good, empty = (out, err) if success else (err, out)
        self.assertEqual(code, 0 if success else 2, err.getvalue())
        self.assertFalse(empty.getvalue())
        self.assertEqual(len(good.getvalue().splitlines()), 1)
        result = json.loads(good.getvalue())
        self.assertIs(result['ok'], success)
        self.assertEqual(self.output.exists(), success)
        self.output.unlink(missing_ok=True)
        return result

    def test_first_need_unique_sessions_and_single_json(self):
        self.command('--merge-encoder', 'mobilenet', op='preprocess')
        self.assertEqual(self.keys(), ['mobile'])
        first = self.ensure.call_args.kwargs['session']
        self.start.assert_not_called()
        self.ensure.reset_mock()
        result = self.command('--wemm', '--merge-encoder', 'viclip', '--target-clips', '1')
        self.assertEqual(result['mode'], 'wemm')
        self.assertEqual(self.keys(), ['mobile', 'viclip', 'wemm'])
        sessions = {c.kwargs['session'] for c in self.ensure.call_args_list}
        self.assertEqual(len(sessions), 1)
        self.assertNotIn(first, sessions)
        self.start.assert_called_once_with()
        self.issue.assert_called_once_with('wemm')
        self.assertTrue(all(c.args[1] is self.select.call_args.args[3] for c in self.ensure.call_args_list))

    def test_no_network_for_offline_nonlocal_or_validation_only(self):
        if sys.platform == 'linux':
            from importlib import import_module
            # Gradio import isolation can leave a stale object on the parent package.
            wemm_runtime = import_module('highlight_agent.agent.wemm_runtime')
            # _select is mocked; an offline CLI still checks that the interpreter exists.
            self.enterContext(patch.object(wemm_runtime, '_PYTHON', Path(sys.executable)))
            with patch.object(wemm_runtime, '_PYTHON', self.root / 'missing'), \
                    patch.dict(os.environ, HIGHLIGHT_OFFLINE='1'):
                self.assertIn('独立运行环境', self.command('--wemm', success=False)['error'])
        for key in ('HF_HUB_OFFLINE', 'HIGHLIGHT_OFFLINE'):
            with patch.dict(os.environ, {key: '1'}):
                self.command('--wemm')
                self.command(op='preprocess')
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1'):
            self.command(op='preprocess')
        with patch.object(cli, '_route', return_value=nullcontext(('cloud', None))):
            self.command('--allow-cloud', '--merge-encoder', 'viclip')
        with patch.object(sys, 'platform', 'win32'):
            self.issue.return_value = 'WeMM 缺少独立运行库，不会自动转云。'
            args = cli._parser().parse_args(['auto', self.video, '-o', str(self.output), '--wemm'])
            with self.assertRaisesRegex(cli.CLIError, '运行库'), cli._route(args):
                self.fail('裸预检不应授权安装')
            with patch.object(self, 'video', 'definitely-absent.mp4'):
                self.assertIn('运行库', self.command('--wemm', success=False)['error'])
        self.assertIn('--allow-cloud', self.command('--provider', 'kimi', success=False)['error'])
        with patch.object(self, 'output', self.root / 'missing' / 'out.mp4'):
            self.command('--wemm', success=False)
        self.probe.side_effect = cli.CLIError('无可用视频流')
        self.command('--wemm', success=False)
        self.command(op='preprocess', success=False)
        self.ensure.assert_not_called()
        self.start.assert_not_called()

    def test_failed_wemm_blocks_analysis_and_cancel_is_not_downgraded(self):
        self.ensure.side_effect = [None, None, 'WeMM 下载失败']
        self.assertIn('不会自动转云', self.command('--wemm', success=False)['error'])
        self.assertEqual(self.keys(), ['mobile', 'viclip', 'wemm'])
        self.select.assert_not_called()
        self.ensure.side_effect = InterruptedError
        self.assertIn('取消', self.command(op='preprocess', success=False)['error'])
        self.ensure.side_effect = OSError('private-path')
        result = self.command('--merge-encoder', 'viclip', op='preprocess')
        self.assertIn('CPUBone-Nano', result['merge_note'])
        self.assertNotIn('ViCLIP', result['merge_note'])
        self.assertNotIn('private-path', str(result))


if __name__ == '__main__':
    unittest.main()
