"""Offline route tests. No server, device query, model, installer or media subprocess."""
import ctypes
from importlib import util
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from highlight_agent import bootstrap, highlight_cli as cli, weight_manager as weights
from highlight_agent.agent import acceleration as accel, model_devices as devices
from highlight_agent.preprocessing import preprocess as prep


UUID1 = 'GPU-12345678-0000-0000-0000-000000000001'
UUID2 = 'GPU-12345678-0000-0000-0000-000000000002'
GPU = accel.Device(accel._key('cuda', UUID1), 'NVIDIA', 'cuda', 1, UUID1)
OTHER = accel.Device(accel._key('cuda', UUID2), 'NVIDIA', 'cuda', 0, UUID2)
QSV = accel.Device(accel._key('qsv', 'intel'), 'Intel', 'qsv', 2)


def job(key):
    event = Event()
    accel.bind(event, key)
    return event


class NativeDevices(unittest.TestCase):
    def test_windows_cuda_is_not_video_only_and_explicit_never_switches(self):
        with patch.object(sys, 'platform', 'win32'), patch.object(accel, 'inventory', return_value=(OTHER, QSV, GPU)) as inv:
            self.assertEqual(devices.model_devices(job('cpu')), ((accel._CPU, ''),))
            inv.assert_not_called()
            self.assertEqual(devices.model_devices(job('auto')), ((OTHER, UUID2), (GPU, UUID1), (accel._CPU, '')))
            selected = job(GPU.key)
            self.assertEqual(devices.model_devices(selected), ((GPU, UUID1),))
            self.assertEqual(accel.candidates(job(QSV.key)), (QSV,))
            with self.assertRaises(accel.DeviceError):
                devices.model_devices(job(QSV.key))
            inv.return_value = (QSV, OTHER)
            with self.assertRaises(accel.DeviceError):
                devices.model_devices(selected)
            inv.return_value = (QSV,)
            self.assertEqual(devices.model_devices(job('auto')), ((accel._CPU, ''),))

    def test_mac_encoding_is_separate_and_transnet_stays_cpu(self):
        media = accel.Device(accel._key('videotoolbox', 'mac'), 'Intel', 'videotoolbox', 0)
        with patch.object(sys, 'platform', 'darwin'), patch.object(accel, 'inventory', return_value=(media,)):
            event = job('auto')
            self.assertEqual(devices.model_devices(event), ((accel._CPU, ''),))
            self.assertEqual(accel.candidates(event), (media, accel._CPU))
        with patch.object(sys, 'platform', 'win32'), patch.object(accel, 'inventory', return_value=(GPU,)), \
                patch.object(prep, '_transnet_attempt', return_value=[]) as attempt:
            event = job('auto')
            self.assertEqual(prep.extract_transnet_cuts('input', cancel_event=event), [])
            attempt.assert_called_once_with('input', .5, '', event)
            self.assertEqual(accel.report(event)['transnet'], 'CPU')
            with self.assertRaises(accel.DeviceError):
                prep.extract_transnet_cuts('input', cancel_event=job(GPU.key))
            attempt.assert_called_once()

    def test_viclip_keeps_selected_device_and_reports_missing_runtime(self):
        import numpy as np
        from highlight_agent.preprocessing import shot_features
        from highlight_agent.agent import viclip_runtime as viclip

        def encode(_source, cleaned, _good, _audio, raw):
            Path(cleaned).touch()
            Path(raw).write_bytes(bytes(prep._RAW_FRAME_BYTES))

        clips = [dict(idx=1, start=0, end=2), dict(idx=2, start=2, end=4)]
        features = [np.ones((1, 2), dtype=np.float32) for _ in clips]
        centers = np.eye(2, 512, dtype=np.float32)
        with tempfile.TemporaryDirectory() as home, patch.object(sys, 'platform', 'win32'), \
                patch.object(accel, 'inventory', return_value=(OTHER, GPU)), \
                patch.object(prep, '_render_cleaned', side_effect=encode), \
                patch.object(shot_features, 'extract', return_value=features), \
                patch.object(viclip, '_lease', side_effect=AssertionError), \
                patch.object(viclip, '_run', return_value=(centers, {})) as worker:
            event = job(GPU.key)

            def merge():
                return prep._render_and_merge('source', str(Path(home) / 'cleaned'), [], False, clips, [], 1., 0.,
                                              merge_encoder='viclip', target_clips=1, report=Mock(), cancel_event=event)

            _, final, stats, _ = merge()
            self.assertEqual(len(final), 1)
            self.assertEqual(stats['encoder'], 'viclip')
            self.assertEqual(worker.call_args.kwargs['mask'], UUID1)
            self.assertEqual(accel.report(event)['viclip'], GPU.label)
            worker.reset_mock()
            worker.side_effect = viclip._GPUUnavailable('unavailable')
            with self.assertRaises(accel.DeviceError):
                merge()
            worker.assert_called_once()
            worker.side_effect = RuntimeError('private path')
            with patch.object(viclip, '_PYTHON', Path(home) / 'absent'):
                _, _, stats, note = merge()
            self.assertIsNone(stats['encoder'])
            self.assertIn('缺少独立 AI 运行库', note)
            self.assertNotIn('private path', note)

    def test_windows_driver_uuid_without_torch_property(self):
        cuda = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda i: object())
        driver = Mock()
        driver.cuDeviceGet.return_value = 0

        def get_uuid(out, _handle):
            ctypes.memmove(out, UUID(UUID1[4:]).bytes, 16)
            return 0

        driver.cuDeviceGetUuid.side_effect = get_uuid
        with patch.object(sys, 'platform', 'win32'), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=UUID1), \
                patch.object(ctypes, 'WinDLL', create=True, return_value=driver) as load:
            self.assertEqual(devices.check_visible(cuda), UUID1)
            load.assert_called_once_with('nvcuda.dll', winmode=0x800)
            os.environ['CUDA_VISIBLE_DEVICES'] = UUID2
            with self.assertRaisesRegex(RuntimeError, '不符'):
                devices.check_visible(cuda)


class NativeCLI(unittest.TestCase):
    def test_offline_status_and_explicit_install(self):
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='0'), patch.object(weights, 'status', return_value='缺少权重') as status, \
                patch.object(weights, 'install') as install:
            parser = cli._parser()
            self.assertEqual(cli._run(parser.parse_args(['weights', 'viclip']))['status'], '缺少权重')
            install.assert_not_called()
            status.return_value = '文件已就位'
            args = parser.parse_args(['weights', 'viclip', '--install'])
            install.return_value = '文件校验失败'
            with self.assertRaisesRegex(cli.CLIError, '校验失败'):
                cli._run(args)
            install.side_effect = lambda key, progress, cancel: progress(1., '完成')
            self.assertEqual(cli._run(args)['model'], 'viclip')
            self.assertEqual(install.call_args.args[0], 'viclip')
            status.assert_called_with('viclip')

    def test_auto_requires_consent_and_shares_snapshot_with_viclip(self):
        from highlight_agent.agent import track_video, wemm_runtime
        with tempfile.TemporaryDirectory() as home, patch.object(sys, 'platform', 'win32'), \
                patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=home, HIGHLIGHT_PORTABLE='0'), \
                patch.object(accel, 'inventory', return_value=(GPU,)), patch.object(weights, 'status', return_value='文件已就位'), \
                patch.object(wemm_runtime, '_PYTHON', Path(sys.executable)), patch.object(cli, '_publish'), \
                patch.object(cli, '_probe', return_value={}), patch.object(track_video, 'render_track') as render, \
                patch.object(prep, 'preprocess_video') as preprocess, patch.object(cli, '_select', return_value=([{}], 1)) as select:
            base = ['auto', 'input', '-o', 'out.mp4', '--merge-encoder', 'viclip', '--device', GPU.key]
            parser = cli._parser()
            with self.assertRaisesRegex(cli.CLIError, '--allow-cloud'):
                cli._run(parser.parse_args(base + ['--provider', 'kimi']))
            with self.assertRaises(cli.CLIError):
                parser.parse_args(base + ['--allow-cloud', '--wemm'])
            args = parser.parse_args(base + ['--wemm'])
            preprocess.return_value = dict(proxy='cleaned', strategy='scene_cut', removed_total=0, n_segments=2,
                                           merge=dict(encoder='viclip'))
            with cli._route(args) as (mode, settings):
                result = cli._process(args, Path('input'), {}, Path('out.mp4'), None, mode, Path(home), settings)
            self.assertEqual((result['mode'], result['merge_encoder']), ('wemm', 'viclip'))
            self.assertEqual(preprocess.call_args.kwargs['merge_encoder'], 'viclip')
            cancel = preprocess.call_args.kwargs['cancel_event']
            self.assertEqual(accel.selected(cancel), GPU.key)
            self.assertEqual(select.call_args.args[1], 'wemm')
            self.assertIsNone(select.call_args.args[-1])
            self.assertIs(select.call_args.args[3], cancel)
            self.assertIs(render.call_args.args[-1], cancel)


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class NativeUI(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.root), HIGHLIGHT_RUNTIME_ROOT=str(self.root),
                         HIGHLIGHT_PORTABLE='0', HF_HUB_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False',
                         GRADIO_TEMP_DIR=str(self.root / 'gradio')))
        import gradio as gr
        import uvicorn  # Resolve host signal support before simulating win32.
        from highlight_agent.agent import config, wemm_runtime
        self.worker = wemm_runtime
        enter(patch.object(config, 'RUNS_DIR', str(self.root)))
        enter(patch.object(gr, 'mount_gradio_app'))
        enter(patch.object(accel, 'inventory', return_value=()))
        enter(patch.object(accel, '_default', 'auto'))
        enter(patch.object(bootstrap, 'can_install_ai', return_value=True))
        enter(patch.object(bootstrap, 'transnet_python', return_value=None))
        self.install = enter(patch.object(bootstrap, 'install_ai', return_value='cpu'))
        self.status = enter(patch.object(weights, 'status', return_value='文件已就位'))
        self.fetch = enter(patch.object(weights, 'install', return_value='校验完成'))

    def editor(self, platform, scene):
        self.enterContext(patch.object(sys, 'platform', platform))
        os.environ['HIGHLIGHT_SCENE_LAB'] = '1' if scene else '0'
        spec = util.spec_from_file_location('highlight_agent._native_test_app', util.find_spec('highlight_agent.app').origin)
        ui = util.module_from_spec(spec)
        sys.modules[spec.name] = ui
        self.addCleanup(sys.modules.pop, spec.name)
        torch = sys.modules.get('torch')
        spec.loader.exec_module(ui)
        self.assertIs(sys.modules.get('torch'), torch)
        self.assertEqual(ui.route.value, '本地小模型')
        self.assertFalse(ui._saved_route({})['cloud'])
        self.assertIs(ui._saved_route({'route': 'F'})['supports_auto'], not scene)
        self.assertTrue(ui._saved_route({'route': 'F', 'auto': False})['targets'])
        self.assertFalse(ui._saved_route({'route': 'unknown'})['cloud'])
        self.assertEqual(ui.assess_mode.value, 'local')
        for picker in (ui.assess_local, ui.local_model):
            self.assertEqual(picker.choices, [(ui.WEMM, ui.WEMM)])
        self.assertIsNone(ui._saved_local_model({'local_model': 'other'})['value'])
        self.assertIsNone(ui._saved_assessment({'assess_local': 'other'})['local'])
        self.assertIn(('精细 · ViCLIP', 'viclip'), ui.merge_encoder.choices)
        self.assertEqual(ui._saved_merge_encoder({'merge_encoder': 'viclip'}), 'viclip')
        self.assertNotIn('独立 AI 运行库', ui._smart_cut_hint())
        self.install.assert_not_called()
        self.fetch.assert_not_called()
        return ui

    def test_mac_legacy_and_local_only_install(self):
        ui = self.editor('darwin', False)
        self.assertNotIn('Qwen', ui._route_state('f')['description'])
        # 旧版仍有独立 MotionAgent；不能把历史 E 设置永久重写为 D。
        self.assertEqual(ui._saved_route({'route': 'E'})['label'], '运动增强 Agent')
        self.assertEqual(ui.ROUTE_KEY['运动增强 Agent'], 'e')
        self.assertIn(('云端 · 运动增强', '运动增强 Agent'), ui.route.choices)
        with patch('highlight_agent.advanced.pipeline_motion.MotionAgent') as motion:
            motion.return_value.run.return_value = iter(())
            list(ui._agent_events('input', 'E', 2, 4, 30, False, None, tl_state={}, progress=None,
                                  start_task_id='task', start_track_id='track', cancel_ev=job('cpu'), segments=[]))
            motion.assert_called_once()
            self.assertEqual(motion.return_value.run.call_args.kwargs['target_clips'], 4)
        callbacks = {f.name: f.fn for f in ui.app.fns.values()}
        request = SimpleNamespace(session_hash='session', client=SimpleNamespace(host='127.0.0.1'),
                                  headers={'origin': 'http://localhost', 'host': 'localhost'})
        with patch.object(ui.weight_ui, 'mobile_status', return_value='已就位'):
            callbacks['install_runtime'](SimpleNamespace(session_hash='remote'))
            self.install.assert_not_called()
            callbacks['install_runtime'](request, progress=Mock())
            self.install.assert_called_once_with()
            for key in ('viclip', 'wemm'):
                callbacks['fetch'](key, request, progress=Mock())
                self.assertEqual(self.fetch.call_args.args[0], key)
        cancel = job('cpu')
        with patch.object(self.worker, '_PYTHON', Path(sys.executable)), \
                patch('highlight_agent.advanced.pipeline_wemm.WeMMAgent') as agent:
            agent.return_value.run.return_value = iter([])
            list(ui._agent_events('input', 'F', 3, 5, 7, True, None, ui.WEMM, tl_state={}, progress=None,
                                  start_task_id='task', start_track_id='track', cancel_ev=cancel, segments=[]))
            agent.assert_called_once_with(auto=True, cancel_event=cancel)
            options = agent.return_value.run.call_args.kwargs
            self.assertIsNone(options['target_clips'])
            self.assertIsNone(options['target_duration'])

    def test_windows_scene_and_assessment_do_not_touch_pool_or_cloud(self):
        from highlight_agent.advanced import clip_assessment, scene_highlight, scene_pairs
        # Simulate Windows routing, not the file metadata of the host OS.
        # Linux stat_result has no Windows birth-time field.
        from types import SimpleNamespace
        self.enterContext(patch.object(scene_pairs, 'sys', SimpleNamespace(platform=sys.platform)))
        ui = self.editor('win32', True)
        video = str(self.root / 'local.mp4')
        Path(video).touch()
        clip = dict(idx=1, start=0, end=2, physical={})
        prepared = dict(video=video, stamp=ui.scene_ui._stamp(video), task_id='task1', track_id='t2', seams=(), clips=[clip])
        track = dict(id='t2', kind='edit', clips=[dict(clip, source='preprocess', seg_ids=[1])])
        task = dict(id='task1', video_path=video, duration=2, active_track='t2', tracks=[track], _scene_prep=prepared)
        state = dict(active_task='task1', tasks=[task], _source=dict(video=video))
        with patch.object(self.worker, '_PYTHON', Path(sys.executable)), \
                patch.object(self.worker, 'prefetch_wemm') as prefetch, patch.object(self.worker, 'discard_wemm') as discard, \
                patch.object(self.worker, 'warm_session') as warm, patch.object(self.worker, 'WeMMRuntime') as runtime, \
                patch.object(scene_highlight, 'run_scene', return_value=dict(edl=[], warnings=[])) as scene, \
                patch.object(ui.scene_ui, 'checked_edl', return_value=[]), \
                patch.object(clip_assessment, 'assess_clip', side_effect=clip_assessment.AssessmentError('stop')) as assess:
            runtime.return_value.__enter__.return_value = Mock(spec=['ask', 'compare_pair'])
            ui._warm_route('f', ui.WEMM, state)
            ui._discard_wemm()
            list(ui.run_agent(video, 'f', 1, 3, 6, True, None, state, ui.WEMM, progress=None))
            runtime.assert_called_once()
            runtime.return_value.__exit__.assert_called_once()
            scene.assert_called_once()
            self.assertIs(scene.call_args.kwargs['compare'].client, runtime.return_value.__enter__.return_value)
            request = json.dumps(dict(task_id='task1', track_id='t2', idx=0, start=0, end=2, n=1))
            list(ui.on_clip_assess(request, state, 'local', ui.WEMM, None, None, None, {}))
            self.assertEqual(assess.call_args.args, (video, 0, 2))
            self.assertEqual(assess.call_args.kwargs['mode'], 'local')
            self.status.return_value = '缺少权重'
            updates = list(ui.on_clip_assess(request, state, 'local', ui.WEMM, None, None, None, {}))
            self.assertIn('不会自动转云', str(updates))
            assess.assert_called_once()
            prefetch.assert_not_called()
            discard.assert_not_called()
            warm.assert_not_called()


if __name__ == '__main__':
    unittest.main()
