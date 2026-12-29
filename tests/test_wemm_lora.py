"""Local adapter file and worker protocols. No model, network or CUDA needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from highlight_agent import highlight_cli as cli, job_cancellation as jobs, project_folder
from highlight_agent.agent import wemm_lora as lora, wemm_runtime as rt, device_ui
from highlight_agent.agent import wemm_windows_pool as pool
from highlight_agent.agent.wemm_devices import diagnostic_fields
from highlight_agent.frontend import lora_ui as panel


NAME = 'model.language_model.layers.0.linear_attn.in_proj_a'
PREFIX = 'base_model.model.' + NAME + '.lora_'
CONFIG = dict(base_model_name_or_path='tencent/WeMM-Video-2B', peft_type='LORA',
              target_modules=['in_proj_a'], r=4, lora_alpha=8)


def sample(*, dtype='F32', patch_header=None, value=1):
    width = 4 if dtype == 'F32' else 2
    size = width * 4 * 2048
    end = size + width * 16 * 4
    header = {PREFIX + 'A.weight': dict(dtype=dtype, shape=[4, 2048], data_offsets=[0, size]),
              PREFIX + 'B.weight': dict(dtype=dtype, shape=[16, 4], data_offsets=[size, end])}
    if patch_header:
        patch_header(header)
    data = json.dumps(header).encode()
    data += b' ' * (-len(data) % 8)
    return struct.pack('<Q', len(data)) + data + bytes(end - width) + value.to_bytes(width, 'little')


def config(**parts):
    return json.dumps(dict(CONFIG, **parts)).encode()


def request(**headers):
    return NS(session_hash='a', client=NS(host='127.0.0.1'),
              headers=dict(dict(origin='http://localhost:7680', host='localhost:7680'), **headers))


class AdapterFormat(unittest.TestCase):
    def test_valid_linear_types_and_scaling(self):
        for dtype in ('F32', 'BF16', 'F16'):
            with self.subTest(dtype=dtype):
                plan, = lora.validate(config(), sample(dtype=dtype))
                self.assertEqual(plan, (NAME, PREFIX + 'A.weight', PREFIX + 'B.weight', 2))
        self.assertEqual(lora.validate(config(use_rslora=True), sample())[0][-1], 4)
        self.assertEqual(lora.validate(config(alpha_pattern={'in_proj_a': 4}), sample())[0][-1], 1)

    def test_wrong_base_unsupported_or_ambiguous(self):
        for changes in ({'base_model_name_or_path': 'different'}, {'peft_type': 'IA3'}, {'use_dora': True},
                        {'modules_to_save': ['lm_head']}, {'bias': 'all'}, {'fan_in_fan_out': True},
                        {'lora_alpha': float('nan')}, {'lora_alpha': -1}, {'lora_bias': True}, {'r': True},
                        {'layer_replication': [1]}, {'use_qalora': True}, {'target_modules': ['q_proj']},
                        {'rank_pattern': {'in_proj_a': 2}}, {'alpha_pattern': {'bad.*': 4}},
                        {'target_modules': '(a+)+$'}, {'r': 2}, {'init_lora_weights': 'pissa'}):
            with self.subTest(changes=changes), self.assertRaises(lora.LoRAError):
                lora.validate(config(**changes), sample())

    def test_nonfinite_invalid_size_and_corrupt_metadata(self):
        for dtype, mask in [('F16', 0x7c00), ('BF16', 0xff80), ('F32', 0x7fc00001)]:
            with self.subTest(dtype=dtype), self.assertRaises(lora.LoRAError):
                lora.validate(config(), sample(dtype=dtype, value=mask))
        for raw in (sample()[:-1], sample() + b'\0', b'PK\x03\x04', b'\x80\x05', b'\xff' * 256,
                    sample(dtype='I16'), sample(patch_header=lambda h: h.pop(PREFIX + 'B.weight')),
                    sample(patch_header=lambda h: h[PREFIX + 'A.weight'].update(shape=[2048, 4])),
                    sample(patch_header=lambda h: h[PREFIX + 'B.weight'].update(data_offsets=[0, 256])),
                    sample(patch_header=lambda h: h.update(__metadata__={'format': 1}))):
            with self.assertRaises(lora.LoRAError):
                lora.validate(config(), raw)
        with self.assertRaises(lora.LoRAError):
            lora.validate(b'{"r":4,' + config()[1:], sample())

    def test_reject_uri_unc_relative_and_pickle_before_io(self):
        for path in ['https://host/test.safetensors', r'\\host\share\data.safetensors',
                     'a.safetensors', str(Path.cwd() / 'name.bin'), str(Path.cwd() / '..' / 'a.safetensors')]:
            with patch('highlight_agent.agent.project_store._directory') as opener, self.assertRaises(lora.LoRAError):
                try:
                    lora.select(path)
                finally:
                    opener.assert_not_called()

    def test_invalid_session_and_forwarded_requests(self):
        self.assertTrue(panel._allowed(request()))
        for obj in [None, request(origin='http://localhost:7681'), request(origin='null'),
                    request(**{'X-Forwarded-For': '127.0.0.1'}), request(forwarded='host=localhost')]:
            self.assertFalse(panel._allowed(obj))
        req = request()
        req.client.host = '192.0.2.1'
        self.assertFalse(panel._allowed(req))
        req = request()
        req.session_hash = ''
        self.assertFalse(panel._allowed(req))

    def test_cli_cloud_rejected_before_credentials(self):
        args = cli._parser().parse_args(['auto', 'input.mp4', '--allow-cloud', '--lora', 'x.safetensors', '-o', 'o.mp4'])
        with self.assertRaisesRegex(cli.CLIError, '仅适用于本地'), cli._route(args):
            self.fail('cloud accepted an adapter')

    def test_cli_and_non_wemm_have_no_implicit_selection(self):
        args = cli._parser().parse_args(['auto', 'input.mp4', '-o', 'o.mp4'])
        self.assertIsNone(args.lora)
        class Other(rt.WeMMRuntime):
            _name = 'Other'
        ev = threading.Event()
        ev._highlight_lora = object()
        self.assertIsNone(Other('.', ev)._lora)
        with self.assertRaises(lora.LoRAError):
            rt.WeMMRuntime('.', ev)

    def test_invalid_restored_setting_does_not_silently_select_stock(self):
        ui = NS(_UI_SETTINGS={'wemm_lora': {'path': '/tmp/file.safetensors'}})
        panel._init(ui)
        with self.assertRaises(lora.LoRAError):
            lora.selected(NS(_highlight_lora=ui._wemm_lora))
        self.assertIn('LoRA', device_ui.device_message(lora.LoRAError('secret')))
        self.assertNotIn('secret', device_ui.device_message(lora.LoRAError('secret')))

    def test_windows_and_mac_pickers_have_fixed_scripts(self):
        import base64
        path = r'E:\模型 $x\选择.safetensors'
        for system, output, expected in [('win32', base64.b64encode(path.encode()), path),
                                         ('darwin', b'OK:/Users/model.safetensors\n', '/Users/model.safetensors')]:
            with patch.object(sys, 'platform', system), patch.dict(os.environ, SystemRoot=r'C:\Windows'), \
                    patch.object(project_folder.subprocess, 'run') as run:
                run.return_value.stdout = output
                self.assertEqual(project_folder.choose_lora(), expected)
                self.assertNotIn(expected, str(run.call_args.args))
                if system == 'win32':
                    self.assertEqual(run.call_args.kwargs['input'], b'\n')
                    self.assertIn('OpenFileDialog', base64.b64decode(run.call_args.args[0][-1]).decode('utf-16le'))
                else:
                    self.assertIn('choose file', run.call_args.args[0][-1])
                run.return_value.stdout = b'CANCEL\n'
                self.assertIsNone(project_folder.choose_lora())


class Switching(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = [self.root / folder / '同名 文件.safetensors' for folder in ('甲', '乙')]
        for i, item in enumerate((self.a, self.b), 1):
            item.parent.mkdir()
            item.write_bytes(sample(value=i))
            item.with_name('adapter_config.json').write_bytes(config())
        self.picked = self.enterContext(patch.object(project_folder, 'choose_lora', return_value=str(self.a)))
        self.ui = NS(_UI_SETTINGS={}, _job_lock=threading.RLock(), _TASK_JOBS={},
                     _discard_wemm=Mock(), _save_settings=Mock(return_value=True))
        panel._init(self.ui)

    def act(self, remove=False):
        return panel._change(self.ui, self.ui._lora_generation, remove)

    def test_select_replace_unload_restart_no_user_writes(self):
        first, second = lora.select(self.a), lora.select(self.b)
        self.assertNotEqual(first.sha256, second.sha256)
        self.assertIn(first.sha256[:8], self.act()[0])
        self.assertEqual(first, self.ui._wemm_lora)
        self.assertEqual(first, lora.restore(self.ui._save_settings.call_args.args[0]['wemm_lora']))
        self.picked.return_value = str(self.b)
        self.assertIn('替换', self.act()[1]['value'])
        self.assertEqual(second, self.ui._wemm_lora)
        self.assertFalse(self.act(True)[2]['interactive'])
        self.assertIsNone(self.ui._wemm_lora)
        self.ui._save_settings.assert_called_with({'wemm_lora': None})
        self.assertEqual(self.ui._discard_wemm.call_count, 3)
        self.assertEqual((first, second), (lora.select(self.a), lora.select(self.b)))

    def test_invalid_selection_cancel_and_write_failure_preserve_previous(self):
        self.act()
        old = self.ui._wemm_lora
        for path in [None, '/disallowed.bin', str(self.b.with_name('missing.safetensors'))]:
            self.picked.return_value = path
            self.act()
            self.assertEqual(self.ui._wemm_lora, old)
        self.ui._save_settings.return_value = False
        self.picked.return_value = str(self.b)
        self.assertIn('原选择不变', self.act()[0])
        self.assertIn('原选择不变', self.act(True)[0])
        self.assertEqual(self.ui._wemm_lora, old)
        self.ui._discard_wemm.assert_called_once()

    def test_stale_tab_cannot_unload_new_selection(self):
        stale = self.ui._lora_generation
        self.act()
        msg = panel._change(self.ui, stale, True)[0]
        self.assertIn('其他页面', msg)
        self.assertEqual(self.ui._wemm_lora, lora.select(self.a))

    def test_busy_before_and_during_native_picker(self):
        self.ui._TASK_JOBS['editor'] = object()
        self.assertIn('任务结束', self.act()[0])
        self.picked.assert_not_called()
        self.ui._TASK_JOBS.clear()
        def delayed():
            self.ui._TASK_JOBS['editor'] = object()
            return str(self.b)
        self.picked.side_effect = delayed
        self.assertIn('任务结束', self.act()[0])
        self.ui._save_settings.assert_not_called()

    def test_frozen_at_job_registration(self):
        self.act()
        ev = jobs._job_register(self.ui, 'task')
        self.assertIsNotNone(ev)
        self.addCleanup(jobs._job_finish, self.ui, 'task', ev)
        self.assertIn('任务结束', self.act(True)[0])
        self.ui._wemm_lora = other = lora.select(self.b)
        self.assertEqual(rt.WeMMRuntime(self.root, ev)._lora, lora.select(self.a))
        with self.assertRaises(lora.LoRAError):
            rt.WeMMRuntime(self.root, ev, lora=other)

    def test_replaced_weights_config_or_deleted_file_fail_closed(self):
        grant = lora.select(self.a)
        env = {}
        lora.stage(grant, self.root, env)
        self.assertEqual(env, {lora._ENV: grant.sha256})
        self.assertFalse((self.root / 'adapter_config.json').exists())
        self.assertEqual(lora._private_bytes(self.root / lora._FILES[1], lora._LIMIT), self.a.read_bytes())
        self.a.write_bytes(sample(value=3))
        with self.assertRaises(lora.LoRAError):
            lora.verified(grant)
        self.a.write_bytes(sample())
        self.a.with_name('adapter_config.json').write_bytes(config(lora_alpha=4))
        with self.assertRaises(lora.LoRAError):
            lora.verified(grant)
        self.a.unlink()
        with self.assertRaises(lora.LoRAError):
            lora.verified(grant)

    def test_tampered_staging_rejected_before_merge(self):
        grant = lora.select(self.a)
        lora.stage(grant, self.root, {})
        (self.root / lora._FILES[1]).write_bytes(self.b.read_bytes())
        with patch.object(Path, 'cwd', return_value=self.root), patch.object(lora, 'merge') as call:
            with self.assertRaises(lora.LoRAError):
                lora.merge_staged(None, None, grant.sha256)
            call.assert_not_called()

    def test_hard_link_is_rejected(self):
        link = self.a.with_name('alias.safetensors')
        os.link(self.a, link)
        with self.assertRaises(lora.LoRAError):
            lora.select(link)

    def test_missing_unexpected_or_stale_receipt_rejected(self):
        grant = lora.select(self.a)
        ready = dict(lora_sha256=grant.sha256, lora_layers=1, lora_merge_s=.4)
        lora.confirm(grant, ready)
        for selected, receipt in [(None, ready), (grant, {}), (lora.select(self.b), ready),
                                  (grant, dict(ready, lora_layers=True)), (grant, dict(ready, lora_merge_s=-1))]:
            with self.assertRaises(lora.LoRAError):
                lora.confirm(selected, receipt)
        self.assertEqual(diagnostic_fields(ready), {'lora_layers': 1, 'lora_merge_s': .4})

    def test_warm_pool_never_borrows_another_adapter(self):
        owner = pool._Pool()
        ev = threading.Event()
        ev._highlight_lora = lora.select(self.b)
        slot = NS(_lora=lora.select(self.a), _closed=threading.Event(), choice='auto',
                  ready=True, borrowed=False, retire=False)
        owner.slot = slot
        with patch.object(pool, '_enabled', return_value=True), patch.object(pool.accel, 'selected', return_value='auto'):
            self.assertIsNone(owner._take(ev, None, time.monotonic() + 2))
        self.assertTrue(slot.retire)
        self.assertFalse(slot.borrowed)

    def test_warm_pool_must_recheck_changed_bytes(self):
        owner = pool._Pool()
        ev = threading.Event()
        ev._highlight_lora = lora.select(self.b)
        self.b.write_bytes(sample(value=3))
        with self.assertRaises(lora.LoRAError):
            owner._take(ev, None, time.monotonic() + 2)


if __name__ == '__main__':
    unittest.main()
