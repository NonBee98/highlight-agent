"""真实高级处理按钮/队列/设备校验/日志组件。设备握手、媒体和选片结果均为离线夹具。"""
from importlib import util
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from highlight_agent.agent import acceleration as accel, native_runtime
from highlight_agent.advanced import scene_backend, scene_highlight
from highlight_agent.agent import wemm_runtime as rt, wemm_windows_pool as wp


CPU = accel.Device('cpu', 'CPU', 'cpu', 0)
QSV = accel.Device('intel', 'Intel UHD 770', 'qsv', 1)
GPU = accel.Device('card-a', 'NVIDIA Test A', 'cuda', 3, 'GPU-12345678-1234-1234-1234-123456789abc')
GPU_B = accel.Device('card-b', 'NVIDIA Test B', 'cuda', 2, 'GPU-12345678-1234-1234-1234-123456789def')
MPS = accel.Device('apple', 'Apple M5', 'mps', 0)
LIVE = '实际设备 · WeMM 推理：'


def receipt(device):
    # 设备与预算数据夹具：单卡掩码后的逻辑 0 不等于界面物理编号。
    row = dict(dtype='torch.bfloat16', gpu='' if device == CPU else device.name,
               pid=42, attention='sdpa', offline='seccomp:socket,execve,execveat')
    if device == CPU:
        row.update(device='cpu', total_mib=0, budget_mib=0, free_before_mib=0, free_after_mib=0,
                   peak_allocated_mib=0, peak_reserved_mib=0, allocator_fraction=0., peak_rss_mib=6800)
    elif device == MPS:
        row.update(device='mps:0', mps_allocated_bytes=6_560_000_000, mps_driver_bytes=9_999_999_999,
                   mps_limit_bytes=9_000_000_000)
    else:
        row.update(device='cuda:0', total_mib=16384, budget_mib=8192, free_before_mib=14000,
                   free_after_mib=7000, reserved_before_mib=0, peak_allocated_mib=7000,
                   peak_reserved_mib=7100, allocator_fraction=.5)
    return row


@unittest.skipUnless(util.find_spec('gradio'), 'requires editor GUI')
class DeviceLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        home = enter(tempfile.TemporaryDirectory())
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=home, HIGHLIGHT_RUNTIME_ROOT=home,
                         GRADIO_TEMP_DIR=str(Path(home, 'gradio')), GRADIO_ANALYTICS_ENABLED='False',
                         HIGHLIGHT_OFFLINE='1', HIGHLIGHT_SCENE_LAB='1', CUDA_VISIBLE_DEVICES='-1'))
        enter(patch.object(accel, 'inventory', side_effect=AssertionError('禁止硬件探测')))
        enter(patch('highlight_agent.agent.config.get_api_key', side_effect=AssertionError('禁止读取密钥')))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        enter(patch('gradio.mount_gradio_app'))
        spec = util.spec_from_file_location('highlight_agent._device_log_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        enter(patch.dict(sys.modules, {spec.name: cls.ui}))
        spec.loader.exec_module(cls.ui)
        cls.click = next(f for f in cls.ui.app.fns.values() if f.name == 'run_agent')

    def setUp(self):
        enter, ui = self.enterContext, self.ui
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui, '_page_api_key', return_value=None))
        self.warm = enter(patch.object(ui, '_warm_enabled', return_value=False))
        enter(patch.object(ui, '_wemm_issue', side_effect=self.model_ready))
        enter(patch.object(ui.scene_ui, 'measure_manual', side_effect=AssertionError('禁止解码')))
        enter(patch.object(accel, '_default', 'auto'))
        enter(patch.object(accel, 'sys', NS(platform='win32')))
        self.inventory = enter(patch.object(accel, 'inventory', return_value=(QSV,)))
        enter(patch.multiple(rt, _NATIVE=False, _WINDOWS=False, _PYTHON=Path(sys.executable)))
        enter(patch.object(native_runtime, '_mps_physical_bytes', return_value=256 << 30))
        enter(patch.object(rt.WeMMRuntime, '_start', lambda client, mask: self.fixture_start(client, mask)))
        self.engine = enter(patch.object(scene_highlight, 'run_scene', side_effect=self.fixture_scene))
        self.evidence = []
        self.requests = []
        self.starts = []
        self.reject = None
        self.during = None

    def model_ready(self, event):
        self.requests.append(event)
        event.model_events.put(('model', (None, '模型检查已完成', True)))

    def fixture_start(self, runtime, mask):
        self.starts.append(runtime._wemm_device)
        if self.reject:
            failure, self.reject = self.reject, None
            raise failure
        runtime.pid = 42
        runtime._accept_ready(receipt(runtime._wemm_device), mask)
        self.runtime = runtime

    def fixture_scene(self, clips, ask, *, progress, cancel_event, **kwargs):
        # 先阻塞真实后端，测试线程须在处理未完成、未产生阶段日志时收到设备行。
        if self.during:
            self.during(cancel_event)
        self.arrived.set()
        if not self.released.wait(3):
            self.timed_out = True
        for stage in (1, 2, 3):
            progress(stage, 1, 2, '')
            progress(stage, 2, 2, '')
        clip, = clips
        edl = [dict(start=0, end=2, seg_ids=[1], scene_id=1, source='scene', description='起跳', views=1,
                    physical=clip['physical'], tags={'scene_type': '运动'}, grades={'完整性': '良好', '综合': '良好'})]
        result = dict(summary='夹具概述', edl=edl, scene_count=1, warnings=[],
                      scenes=[dict(scene_id=1, description='运动')],
                      reviews=[dict(idx=1, scene_id=1, description='起跳', decision='保留',
                                    physical=clip['physical'], grades=edl[0]['grades'])])
        if kwargs.get('compare') is not None:
            from highlight_agent.advanced.scene_anchor import compare_groups
            from highlight_agent.advanced.scene_highlight import _Session
            cb = kwargs['compare']
            result['anchors'], _ = compare_groups(_Session(ask, None, cancel_event), cb,
                [(1, [1])], lambda *_: False, 0, targets={1: '运动'}, facts={1: '起跳'})
            cb.trace.audits.append((1, 1, (1,)))
            cb.trace.seal(result)
        return result

    def stream(self, session, route='f'):
        from gradio.helpers import special_args
        ui = self.ui
        path = self.root / (session + '.mp4')
        path.touch()
        clip = dict(idx=1, start=0, end=2, physical=dict(blur='低', motion='中', shake='低'))
        prepared = dict(video=str(path), stamp=ui.scene_ui._stamp(path), task_id='task1',
                        track_id='t2', seams=(), clips=[clip])
        track = ui.Track('t2', '剪辑1', 'edit', ui.scene_ui.prep_edl(prepared)).to_dict()
        task = ui.Task('task1', '项目1', str(path), tracks=[ui._source_track(), track], duration=2,
                       active_track='t2').to_dict()
        task['_scene_prep'] = prepared
        state = dict(tasks=[task], active_task='task1', _source={'video': str(path)})
        inputs = {ui.video: str(path), ui.route: route, ui.tl_state: state, ui.local_model: ui.WEMM,
                  ui.auto_clips: True, ui.auto_duration: True}
        request = NS(session_hash=session, client=NS(host='127.0.0.1'),
                     headers={'origin': 'http://localhost', 'host': 'localhost'})
        args, *_ = special_args(self.click.fn, [inputs.get(c, c.value) for c in self.click.inputs], request=request)
        return self.click.fn(*args)

    def collect(self, session, expected, *, route='f', concurrent=False, success=True):
        ui = self.ui
        self.assertIn(ui.log_all, self.click.outputs)
        self.assertEqual(ui.log_all.elem_id, 'trace_log')
        self.arrived = threading.Event()
        self.released = threading.Event()
        self.timed_out = False
        logs, progress = [], []
        stream = self.stream(session, route)
        live = False
        try:
            for update in stream:
                progress.append(str(update.get(ui.agent_prog, '')))
                log = update.get(ui.log_all)
                if not isinstance(log, str):
                    continue
                logs.append(ui.log_all.postprocess(log))
                if expected and all(line in log for line in expected) and not live and '识别场景已完成' not in log:
                    self.assertTrue(self.arrived.wait(2))
                    self.assertEqual(ui._TASK_JOBS['task1'].page, session)
                    self.assertNotIn(ui.tl_state, update)
                    if concurrent:
                        other = list(self.stream('unrelated'))
                        self.assertNotIn(LIVE, str(other))
                        self.assertIn('已有项目正在处理', str(other))
                    live = True
                    self.assertFalse(self.timed_out)
                    self.evidence.append(dict(session=session, before_release=log, second_session_blocked=concurrent))
                    self.released.set()
        finally:
            self.released.set()
            stream.close()
        self.assertFalse(ui._TASK_JOBS)
        final = logs[-1]
        self.assertEqual([line for line in final.splitlines() if line.startswith(LIVE)], expected, final)
        self.assertEqual(final.count('WeMM：'), 0, final)
        if expected:
            self.assertTrue(live, logs)
            self.assertFalse(self.timed_out)
            self.evidence[-1].update(final=final)
            self.assertIn('模型检查已完成', final)
            if os.environ.get('HIGHLIGHT_DIAGNOSTICS') == '1':
                self.assertIn('运行记录：', final)
            else:
                self.assertNotIn('运行记录：', final)
        if success:
            self.assertIn('等待检查', final)
            self.assertIn('分析切片已完成', final)
            self.assertIn('2/3 分析切片 · 1/2', str(progress))
        return final

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_masked_cuda_and_gpu1_qsv_are_not_inference(self):
        self.assertEqual(accel._nvidia(os.environ['CUDA_VISIBLE_DEVICES'], ''), ())
        self.assertEqual(accel.candidates(model=True), (CPU,))
        log = self.collect('cpu', [LIVE + 'CPU · BF16'], concurrent=True)
        self.assertEqual(self.starts, [CPU])
        self.assertNotRegex(log, 'GPU|Intel|QSV|cuda|显存|回退')

    def test_auto_rejection_and_surviving_device(self):
        self.inventory.return_value = (GPU, GPU_B, QSV)
        self.reject = rt._CudaUnavailable('可用显存不足：整卡剩余 128 MiB，请释放显存后再试')
        log = self.collect('fallback', [LIVE + 'GPU 2 · NVIDIA Test B · cuda:0 · BF16（可用显存不足，已切换）'])
        self.assertEqual(self.starts, [GPU, GPU_B])
        self.assertNotRegex(log, 'Test A|GPU 3|GPU-|128 MiB')
        self.inventory.return_value = (GPU, QSV)
        self.reject = rt._CudaUnavailable('sk-private')
        log = self.collect('cpu-fallback', [LIVE + 'CPU · BF16（CUDA 不可用，已切换）'])
        self.assertNotRegex(log, '显存|private|GPU-')

    def test_mps_switch_reaches_log_before_completion(self):
        # 从真实运行时的已确认 MPS 任务触发类型化失败；不接触硬件。
        def transition(event):
            client = self.runtime
            client._mps_cpu = CPU
            with patch.object(client, '_exchange', side_effect=[rt._MpsMemoryError('private'),
                                                               dict(text='ok', stats=receipt(CPU))]):
                client._wemm_request({'prompt': 'fixture'})
            accel.note(event, 'encode', QSV)
        self.during = transition
        with patch.object(rt, 'sys', NS(platform='darwin')), patch.object(rt.platform, 'machine', return_value='arm64'), \
                patch.object(rt, '_NATIVE', True), patch.object(wp.pool, 'discard'), \
                patch.object(accel, 'candidates', return_value=(MPS, CPU)):
            from highlight_agent.agent import wemm_native, wemm_worker
            def start(client, mask):
                self.runtime = client
                client.pid = 42
                ready = dict(receipt(client._wemm_device), dependencies_pid=42, prefetched=False,
                             offline=wemm_native._POLICIES['darwin'], manifest_sha256=wemm_worker._MANIFEST)
                client._accept_ready(ready, mask)
            with patch.object(rt.WeMMRuntime, '_start', start):
                log = self.collect('apple', [LIVE + 'Apple M5 · mps:0 · BF16',
                                             LIVE + 'CPU · BF16（MPS 统一内存不足，已回退）'])
            self.assertIn('视频编码：GPU 1 · Intel UHD 770 · QSV', log)
            self.assertNotIn('private', log)

    def test_prefetched_slot_only_logs_after_valid_task_boundary_each_session(self):
        self.inventory.return_value = (GPU, QSV)
        self.warm.return_value = True
        pool = wp._Pool()
        slot = pool.slot = wp._Slot(pool)
        slot._wemm_device = GPU
        slot.ready, slot.expires, slot.pid = True, float('inf'), 42
        slot.installation = wp._installation()
        slot._accept_ready(receipt(GPU), GPU.uuid)
        self.assertFalse(accel.report(slot.probe))
        calls = []
        def boundary(row, timeout):
            calls.append(row['op'])
            return dict(text=row['op'], stats=dict(receipt(GPU), generation=row['generation'], cache_size=0))
        with patch.object(rt, '_ui_pool', return_value=pool), patch.object(wp, '_enabled', return_value=True), \
                patch.object(wp, '_candidate', return_value=GPU), patch.object(slot, '_exchange', boundary):
            for session in ('one', 'two'):
                log = self.collect(session, [LIVE + 'GPU 3 · NVIDIA Test A · cuda:0 · BF16'])
                self.assertNotIn(GPU.uuid, log)
                self.assertIsNone(slot._cancel)
        self.assertEqual(calls, ['begin_task', 'end_task'] * 2)
        self.assertIsNot(self.requests[0], self.requests[1])
        self.assertFalse(self.starts)

    def test_multiple_validated_bindings_in_one_job(self):
        # 夹具重放同任务的重复握手、换卡、再切回；不赋予运行时新的重试能力。
        self.inventory.return_value = (GPU,)
        def replay(event):
            for device in (GPU, GPU_B, GPU_B, GPU):
                self.inventory.return_value = (device,)
                self.runtime._start_wemm()
        self.during = replay
        a = LIVE + 'GPU 3 · NVIDIA Test A · cuda:0 · BF16'
        b = LIVE + 'GPU 2 · NVIDIA Test B · cuda:0 · BF16'
        self.collect('switch', [a, b, a])

    def test_omit_unverified_index_and_private_hardware_text(self):
        self.inventory.return_value = (GPU,)
        for i, name in enumerate(('NVIDIA Worker Model', GPU.uuid, 'sk-private', 'api_key abc')):
            def start(client, mask):
                client.pid = 42
                client._accept_ready(dict(receipt(GPU), gpu=name), mask)
            with patch.object(rt.WeMMRuntime, '_start', start):
                log = self.collect('redact' + str(i), [LIVE + 'cuda:0 · BF16'])
                self.assertNotIn(name, log)
                self.assertNotRegex(log, 'GPU-|GPU 3|api_key|private')

    def test_unverified_or_cloud_never_claims_gpu(self):
        self.inventory.return_value = (GPU,)
        self.reject = RuntimeError('sk-secret')
        log = self.collect('rejected', [], success=False)
        self.assertNotRegex(log, 'GPU|sk-secret|cuda:0')
        with patch.object(scene_backend.BoundSceneCloud, 'connect'):
            self.during = lambda event: self.released.set()
            log = self.collect('cloud', [], route='d')
        self.assertIn('选片 · 云端', log)
        self.assertNotIn('实际设备', log)
        self.assertEqual(self.starts, [GPU])

    def test_first_cloud_question_already_has_route_without_local_device(self):
        # 真实总览请求走到云端接口才阻塞；不联网、不解码。
        self.arrived = threading.Event()
        self.released = threading.Event()
        self.timed_out = False

        def first_question(*args, **kwargs):
            self.arrived.set()
            if not self.released.wait(3):
                self.timed_out = True
            return '{"概要":"离线夹具","事件":[{"类别":"通用","描述":"方块移动"}]}'

        def survey(clips, ask, *, progress, cancel_event, **kwargs):
            session = scene_highlight._Session(ask, progress, cancel_event)
            scene_highlight._survey(session, [1])
            return self.fixture_scene(clips, ask, progress=progress, cancel_event=cancel_event)

        self.engine.side_effect = survey
        enter = self.enterContext
        enter(patch.object(scene_backend.BoundSceneCloud, 'connect'))
        enter(patch.object(scene_backend, 'make_overview', return_value=[[0., .5]]))
        enter(patch.object(scene_backend, '_cloud_images', return_value=[]))
        chat = enter(patch.object(scene_backend.BoundSceneCloud, '_chat_vision', side_effect=first_question))
        stream = self.stream('cloud-first', route='云端')
        logs = []
        try:
            for update in stream:
                log = update.get(self.ui.log_all)
                if isinstance(log, str):
                    logs.append(self.ui.log_all.postprocess(log))
                if not self.released.is_set() and self.ui.agent_prog in update:
                    self.assertTrue(self.arrived.wait(2))
                    self.assertEqual(logs, ['选片 · 云端'])
                    self.assertFalse(self.timed_out)
                    self.assertIn('task1', self.ui._TASK_JOBS)
                    self.released.set()
        finally:
            self.released.set()
            stream.close()
        chat.assert_called_once()
        self.assertFalse(self.starts)
        self.assertIn('等待检查', logs[-1])
        for log in logs:
            self.assertEqual(log.count('选片 · 云端'), 1)
            self.assertNotRegex(log, '设备选择|实际设备|GPU|CPU|cuda:|mps:')

    def test_choice_uses_registration_snapshot_not_later_preference(self):
        pinned = accel.Device(accel._key('cuda', GPU.uuid), GPU.name, GPU.kind, GPU.index, GPU.uuid)
        self.inventory.return_value = (pinned, QSV)
        original_stream = self.stream

        def after_registration(session, route):
            stream = original_stream(session, route)
            yield next(stream)
            accel.select('auto' if session == 'cpu' else 'cpu')
            yield from stream

        with patch.object(self, 'stream', after_registration):
            for session, key, mode in [('auto', 'auto', '自动'), ('cpu', 'cpu', 'CPU'),
                                       ('pinned', pinned.key, '指定显卡')]:
                accel.select(key)
                actual = 'CPU' if key == 'cpu' else 'GPU 3 · NVIDIA Test A · cuda:0'
                self.collect(session, [LIVE + actual + ' · BF16'])
                self.assertNotEqual(accel.preference(), key)
                for log in (self.evidence[-1]['before_release'], self.evidence[-1]['final']):
                    self.assertEqual(log.count('本轮设备选择：'), 1)
                    self.assertIn('本轮设备选择：' + mode, log.splitlines())
                    self.assertNotIn(pinned.key, log)
                    self.assertNotIn(pinned.uuid, log)

    def test_missing_snapshot_never_uses_global_default(self):
        with patch.object(accel, 'bind', return_value='auto'):
            log = self.collect('no-snapshot', [LIVE + 'CPU · BF16'])
        self.assertNotIn('设备选择', log)
        self.assertNotIn('自动', log)
