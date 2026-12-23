"""Desktop platform boundaries. No service, actual devices, network or model files."""
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent import highlight_cli as cli, project_folder as picker, weight_manager as weights
from highlight_agent.agent import acceleration as accel, hardware_video as hw
from highlight_agent.preprocessing import preprocess as prep
from highlight_agent.agent import project_store as store, viclip_runtime as viclip


class DesktopEditorTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_fixed_picker_and_cancel(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(subprocess, 'run') as run:
            run.return_value.stdout = b'CANCEL\n'
            self.assertIsNone(picker.choose('not an argument'))
            argv, = run.call_args.args
            self.assertEqual(argv, ['/usr/bin/osascript', '-e', picker._MAC_SCRIPT])
            self.assertIn('choose folder', argv[-1])
            self.assertEqual(run.call_args.kwargs['stdin'], subprocess.DEVNULL)
            self.assertFalse(run.call_args.kwargs.get('shell'))
            for bad in (b'OK:relative', b'OK://remote/share', b'OK:/a/../b', b'OK:/x\n/y', b'/bad'):
                run.return_value.stdout = bad + b'\n'
                with self.assertRaises(ValueError):
                    picker.choose('/unused')

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory descriptors')
    def test_grant_replacement_and_decomposed_media_name(self):
        dest = self.root / '项目 目录'
        dest.mkdir()
        source = self.root / 'café.mp4'
        source.write_bytes(b'\0\0\0\x0cftypisom')  # Only the store's container header is tested.
        with patch.object(sys, 'platform', 'darwin'), patch.object(subprocess, 'run') as run:
            run.return_value.stdout = f'OK:{dest}/\n'.encode()
            grant = picker.choose('/unused')
            with self.assertRaises(ValueError):
                picker.resolve(grant, str(dest), '')
            root = picker.resolve(grant, grant['token'], '')
            self.assertEqual(root, str(dest))
            doc = {'cuts': [0, 1]}
            name = store.save_project(root, '工程', doc, {'source': str(source)})
            self.assertIn(name, store.list_projects(root))
            video, = dest.glob('project_media/*/*.mp4')
            if video.name == source.name:
                video.rename(video.with_name('cafe\u0301.mp4'))
            restored, media = store.load_project(root, name)
            self.assertEqual(doc, restored)
            self.assertEqual(source.read_bytes(), Path(media['source']).read_bytes())
            dest.rename(self.root / 'old')
            dest.mkdir()
            with self.assertRaises(ValueError):
                store.write_export(root, 'edl', '.json', b'[]')
            self.assertFalse(list(dest.iterdir()))

    def test_native_routes_require_components_not_cloud(self):
        args = cli._parser().parse_args(['auto', 'src.mp4', '--wemm', '-o', 'out.mp4'])
        runtime = SimpleNamespace(_PYTHON=self.root / 'python', _WORKER=Path(__file__))
        for platform in ('darwin', 'win32'):
            with self.subTest(platform=platform), patch.object(sys, 'platform', platform), \
                    patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(self.root), HIGHLIGHT_PORTABLE='0'), \
                    patch.dict(sys.modules, {'highlight_agent.agent.wemm_runtime': runtime}), \
                    patch.object(weights, 'status', return_value='缺少权重') as status, \
                    patch.object(weights, 'install', side_effect=AssertionError), \
                    patch.object(accel, 'inventory', return_value=()), \
                    patch.object(subprocess, 'Popen', side_effect=AssertionError):
                with self.assertRaisesRegex(cli.CLIError, '运行库.*不会自动转云'):
                    cli._run(args)
                status.assert_not_called()
                runtime._PYTHON.touch()
                with self.assertRaisesRegex(cli.CLIError, '权重.*不会自动转云'):
                    cli._run(args)
                status.return_value = 'WeMM 文件已就位，加载时完整校验'
                with cli._route(args) as choice:
                    self.assertEqual(choice, ('wemm', None))
                runtime._PYTHON.unlink()
                with patch.object(prep, 'prepare_preprocess_dir', side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        prep.preprocess_video('unused', str(self.root), merge_encoder='viclip')
                self.assertEqual(viclip.extract_centers('unused', []).shape, (0, 512))
                with hw._lease(threading.Event()) as lock:
                    self.assertIsNone(lock)
                event = threading.Event()
                accel.bind(event, 'auto')
                self.assertEqual(accel.candidates(event, model=True), (accel._CPU,))

    def test_video_encoder_dispatch_and_cpu_fallback(self):
        for platform, kind, codec in [('darwin', 'videotoolbox', 'h264_videotoolbox'),
                                      ('win32', 'qsv', 'h264_qsv'), ('win32', 'amf', 'h264_amf'),
                                      ('win32', 'cuda', 'h264_nvenc')]:
            device = accel.Device(accel._key(kind, 'test'), 'Test', kind, 0,
                                  'GPU-12345678-0000-0000-0000-000000000001')
            with self.subTest(kind=kind), patch.object(sys, 'platform', platform), \
                    patch.object(accel, 'inventory', return_value=(device,)) as inventory:
                calls = []

                def attempt(encoder):
                    calls.append(encoder.codec)
                    if encoder.codec == codec:
                        raise hw._Unavailable('device unavailable')

                event = threading.Event()
                accel.bind(event, 'cpu')
                hw.render(event, (320, 180), attempt)
                inventory.assert_not_called()
                self.assertEqual(calls, ['libx264'])
                for mode in ('auto', device.key):
                    calls.clear()
                    event = threading.Event()
                    accel.bind(event, mode)
                    if mode == 'auto':
                        hw.render(event, (320, 180), attempt)
                        self.assertEqual(calls, [codec, 'libx264'])
                    else:
                        with self.assertRaises(accel.DeviceError):
                            hw.render(event, (320, 180), attempt)
                        self.assertEqual(calls, [codec])

    def test_intel_videotoolbox_system_pool(self):
        report = {'SPDisplaysDataType': [{'sppci_model': 'Intel UHD Graphics 630'},
                                         {'_name': 'AMD Radeon Pro 5500M'}]}
        with patch.object(sys, 'platform', 'darwin'), patch('platform.machine', return_value='x86_64'), \
                patch.object(accel, '_query', return_value=json.dumps(report)):
            pool, = accel._detect(None, None)
            self.assertEqual(pool.kind, 'videotoolbox')
            self.assertIn('Intel', pool.label)
            encoder = hw._encoder(pool, (1920, 1080))
            self.assertEqual(encoder.options[encoder.options.index('-allow_sw') + 1], '0')
            diagnostic = io.BytesIO(b'[h264_videotoolbox @ 0x1] Error: cannot create compression session: -12908')
            self.assertTrue(hw._capability_error(encoder, diagnostic))

    @unittest.skipUnless(sys.platform == 'linux', 'Linux runtime relocation')
    def test_custom_runtime_root(self):
        root = self.root / 'new install'
        args = cli._parser().parse_args(['auto', 'src.mp4', '--wemm', '-o', 'out.mp4'])
        stub = SimpleNamespace(_PYTHON=Path(sys.executable), _WORKER=Path(__file__))
        with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(root), HIGHLIGHT_PORTABLE='0'), \
                patch.dict(sys.modules, {'highlight_agent.agent.wemm_runtime': stub}):
            with cli._route(args) as choice:
                self.assertEqual(choice, ('wemm', None))
            worker = runpy.run_path(str(viclip._WORKER))
            self.assertEqual(worker['_MODEL'], root / 'viclip')
            self.assertEqual(worker['_LOCK'], root / 'runtime/gpu.lock')
            with patch.object(viclip, '_ROOT', str(root)):
                self.assertEqual(viclip._environment(str(self.root), '')['HIGHLIGHT_RUNTIME_ROOT'], str(root))
            self.assertFalse(root.exists())
        with patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT='relative'):
            with self.assertRaisesRegex(cli.CLIError, '绝对路径'):
                cli._run(args)
            with self.assertRaisesRegex(ValueError, '绝对路径'):
                runpy.run_path(str(viclip._WORKER))


if __name__ == '__main__':
    unittest.main()
