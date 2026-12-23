"""预处理与 CLI 的目标模式协议。隔离媒体、模型和聚类实现，实际校验片长与输出文件。"""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent import highlight_cli as cli
from highlight_agent.agent import acceleration as accel, config
from highlight_agent.preprocessing import motion, preprocess as prep
from highlight_agent.preprocessing import shot_features
from highlight_agent.agent import track_video, viclip_runtime


def _clips(*edges):
    return [dict(idx=i, start=a, end=b) for i, (a, b) in enumerate(zip(edges, edges[1:]), 1)]


def _render(video, cleaned, good, audio, raw=None):
    Path(cleaned).touch()
    if raw:
        Path(raw).write_bytes(bytes(prep._RAW_FRAME_BYTES))


class TargetPreprocessTest(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        enter(patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1'))
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.video = self.root / 'source.mp4'
        self.video.touch()
        self.cancel = threading.Event()
        accel.bind(self.cancel, 'cpu')
        self.probe = enter(patch.object(prep.T, 'probe_video', return_value=dict(duration=6, has_audio=False)))
        self.quality = enter(patch.object(prep, '_scan_quality', return_value=([], [], [])))
        self.scene = enter(patch.object(prep, 'extract_scene_frames', return_value=([], [2, 4])))
        self.keys = enter(patch.object(prep, 'extract_iframes', return_value=([], [2, 4])))
        self.render = enter(patch.object(prep, '_render_cleaned', side_effect=_render))
        self.rows = [np.array([[1., 0.]], dtype=np.float32) for _ in range(3)]
        self.mobile = enter(patch.object(shot_features, 'extract', return_value=self.rows))
        self.centers = np.eye(3, 512, dtype=np.float32)
        self.viclip = enter(patch.object(viclip_runtime, 'extract_centers', return_value=self.centers))
        module = ModuleType('highlight_agent.preprocessing.target_merge')
        self.merge = module.merge_to_target = Mock(return_value=_clips(0, 4, 6))
        enter(patch.dict(sys.modules, {module.__name__: module}))

    def process(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            stats = prep.preprocess_video(str(self.video), str(self.root), cancel_event=self.cancel, **kwargs)
        self.assertEqual(json.loads(Path(stats['stats_path']).read_text(encoding='utf-8')), stats)
        self.assertEqual(stats['n_segments'], stats['merge']['after'])
        self.assertEqual(stats['params']['target_clips'], kwargs.get('target_clips', 0))
        self.assertEqual(stats['merge']['target_clips'], stats['params']['target_clips'])
        self.assertIn(stats['merge']['target_note'], stats['note'])
        self.assertFalse(list(self.root.rglob('.shots-*')))
        return stats

    def test_strict_validation_before_io(self):
        param = inspect.signature(prep.preprocess_video).parameters['target_clips']
        self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(param.default, 0)
        self.assertEqual(prep.DEFAULTS['target_clips'], 0)
        for value in (-1, 10000, False, True, None, '', '1', 1., .5, float('nan'), float('inf'), []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'target_clips'):
                self.process(target_clips=value)
        self.probe.assert_not_called()
        self.assertFalse((self.root / 'preprocess').exists())

    def test_zero_retains_threshold_mode_and_viclip_subset(self):
        self.rows[-1] = np.array([[0., 1.]], dtype=np.float32)
        self.assertEqual(self.process(merge_threshold=0)['n_segments'], 1)
        self.viclip.return_value = np.repeat(self.centers[:1], 2, axis=0)
        stats = self.process(target_clips=0, merge_encoder='viclip', merge_threshold=1.)
        self.viclip.assert_called_once_with(stats['proxy'], stats['pre_merge_clips'],
                                            cancel_event=self.cancel, indices=[0, 1])
        self.assertEqual(stats['n_segments'], 2)
        self.assertEqual(stats['merge']['target_note'], '')
        self.merge.assert_not_called()

    def test_all_initial_strategies_share_target_stage(self):
        with patch.object(prep, 'extract_transnet_cuts', return_value=[2, 4]), \
             patch.object(motion, 'analyze', return_value={'samples': []}), \
             patch.object(motion, 'motion_cuts', return_value=[2, 4]):
            for strategy in prep.STRATEGIES:
                with self.subTest(strategy=strategy):
                    self.mobile.reset_mock()
                    self.merge.reset_mock()
                    stats = self.process(target_clips=2, strategy=strategy, merge_threshold=0., max_clip_d=5.)
                    self.mobile.assert_called_once()
                    self.merge.assert_called_once_with(_clips(0, 2, 4, 6), self.rows, 1., 5.,
                                                        seams=[], target_clips=2, centers=None)
                    self.assertIs(self.merge.call_args.args[1], self.rows)
                    self.assertEqual(stats['merge']['encoder'], 'mobilenet')
                    self.assertEqual(stats['merge']['target_note'], '')
                    self.assertEqual(json.loads(Path(stats['clips_path']).read_text()), _clips(0, 4, 6))
        self.viclip.assert_not_called()
        self.assertEqual(accel.report(self.cancel)['mobile'], 'CPU')

    def test_viclip_once_on_all_windows_with_seam_and_device_snapshot(self):
        self.quality.return_value = ([(2, 3)], [], [])
        self.merge.return_value = _clips(0, 2, 5)
        stats = self.process(target_clips=2, merge_encoder='viclip', merge_threshold=1.)
        initial = _clips(0, 2, 3, 5)
        self.mobile.assert_called_once()
        self.viclip.assert_called_once_with(stats['proxy'], initial, cancel_event=self.cancel)
        self.merge.assert_called_once_with(initial, self.rows, 1., 0., seams=[2.],
                                            target_clips=2, centers=self.centers)
        self.assertEqual(stats['merge']['encoder'], 'viclip')
        self.assertTrue(stats['merge']['visual'])
        self.assertEqual(accel.selected(self.cancel), 'cpu')

    def test_no_compression_skips_models_and_does_not_apply_threshold(self):
        for strategy, target in [('scene_cut', 3), ('scene_cut', 9999), ('keyframe_cut', 4)]:
            with self.subTest(strategy=strategy, target=target):
                stats = self.process(strategy=strategy, target_clips=target, merge_threshold=0., merge_encoder='viclip')
                self.assertEqual(stats['n_segments'], 3)
                self.assertFalse(stats['merge']['visual'])
                self.assertNotIn('fallback', stats['merge'])
                if target > 3:
                    self.assertIn(f'目标 {target} 段，实际 3 段', stats['merge']['target_note'])
                    self.assertIn('初切', stats['merge']['target_note'])
                if strategy == 'scene_cut':
                    self.assertEqual(len(self.render.call_args.args), 4)  # 编码前已知，无旁路。
        self.mobile.assert_not_called()
        self.viclip.assert_not_called()
        self.merge.assert_not_called()

    def test_no_eligible_pair_or_isolated_short_seam(self):
        limited = self.process(target_clips=1, max_clip_d=3, merge_encoder='viclip')
        self.assertIn('片长', limited['merge']['target_note'])
        self.scene.return_value = ([], [])
        self.quality.return_value = ([(.5, 1)], [], [])
        stats = self.process(target_clips=1, merge_encoder='viclip')
        self.assertEqual(json.loads(Path(stats['clips_path']).read_text()), _clips(0, .5, 5.5))
        self.assertIn('接缝', stats['merge']['target_note'])
        self.assertIn('最短片段', stats['note'])
        self.mobile.assert_not_called()
        self.viclip.assert_not_called()
        self.merge.assert_not_called()

    def test_no_compression_still_repairs_lengths(self):
        with patch.object(prep, '_initial_pieces', return_value=[(0, .5), (.5, 2), (2, 6)]):
            stats = self.process(target_clips=3)
        self.assertEqual(json.loads(Path(stats['clips_path']).read_text()), _clips(0, 2, 6))
        self.assertIn('最短片长', stats['merge']['target_note'])
        self.mobile.assert_not_called()

    def test_missing_weights_or_unusable_evidence_never_force_temporal_merge(self):
        for value in (FileNotFoundError('missing'), [self.rows[0], None, self.rows[2]]):
            with self.subTest(value=value):
                self.mobile.side_effect = [value]
                stats = self.process(target_clips=1, merge_encoder='viclip')
                self.assertEqual(stats['n_segments'], 3)
                self.assertFalse(stats['merge']['visual'])
                self.assertIn('fallback', stats['merge'])
                self.assertIn('目标 1 段，实际 3 段', stats['merge']['target_note'])
        self.viclip.assert_not_called()
        self.merge.assert_not_called()

    def test_viclip_failure_never_switches_encoder(self):
        self.viclip.side_effect = RuntimeError('model failed')
        stats = self.process(target_clips=2, merge_encoder='viclip')
        self.assertIn('ViCLIP', stats['merge']['fallback'])
        self.assertIn('ViCLIP', stats['merge']['target_note'])
        self.assertIn('仅校正片长', stats['merge']['target_note'])
        self.assertIsNone(stats['merge']['encoder'])
        self.assertEqual(stats['n_segments'], 3)
        self.mobile.assert_called_once()
        self.viclip.assert_called_once()
        self.merge.assert_not_called()

    def test_sidecar_failure_only_warns_when_features_needed(self):
        def fail_sidecar(*args):
            if len(args) > 4:
                raise OSError('sidecar error')
            _render(*args)

        self.render.side_effect = fail_sidecar
        for target in (2, 3):
            stats = self.process(target_clips=target, strategy='keyframe_cut')
            self.assertEqual(stats['n_segments'], 3)
            self.assertEqual('fallback' in stats['merge'], target == 2)
            self.assertEqual('旁路抽帧失败' in stats['merge']['target_note'], target == 2)
        self.mobile.assert_not_called()
        self.merge.assert_not_called()

    def test_progress_failure_propagates_before_viclip(self):
        def progress(frac, text):
            if 'ViCLIP' in text:
                raise RuntimeError('progress error')

        with self.assertRaisesRegex(RuntimeError, 'progress error'):
            self.process(target_clips=2, merge_encoder='viclip', progress=progress)
        self.viclip.assert_not_called()
        self.merge.assert_not_called()

    def test_reject_corrupt_or_cross_seam_partition(self):
        self.quality.return_value = ([(2, 3)], [], [])
        for result in (_clips(0, 3, 5), _clips(0, 2, 4), _clips(0, 2, 2, 5), []):
            with self.subTest(result=result):
                self.merge.return_value = result
                stats = self.process(target_clips=2)
                self.assertIn('fallback', stats['merge'])
                self.assertFalse(stats['merge']['visual'])
                self.assertEqual(json.loads(Path(stats['clips_path']).read_text()), _clips(0, 2, 3, 5))

    def test_cancel_and_device_errors_are_not_fallbacks(self):
        for error in (InterruptedError, accel.DeviceError):
            for stage in (self.mobile, self.viclip, self.merge):
                with self.subTest(error=error, stage=stage):
                    stage.side_effect = error('stop')
                    with self.assertRaises(error):
                        self.process(target_clips=2, merge_encoder='viclip')
                    stage.side_effect = None
        self.merge.reset_mock()
        self.viclip.side_effect = lambda *a, **k: self.cancel.set()
        with self.assertRaises(InterruptedError):
            self.process(target_clips=2, merge_encoder='viclip')
        self.merge.assert_not_called()
        self.assertFalse((self.root / 'preprocess' / 'stats.json').exists())
        self.assertFalse(list(self.root.rglob('.shots-*')))

    def test_cli_validation_and_scope(self):
        parser = cli._parser()
        for cmd in ('preprocess', 'auto'):
            argv = [cmd, 'a.mp4', '-o', 'b.mp4']
            self.assertEqual(parser.parse_args(argv).target_clips, 0)
            self.assertEqual(parser.parse_args(argv + ['--target-clips', '9999']).target_clips, 9999)
            for bad in ('-1', '1.0', '10000', '1_0', 'nan', ' 2', '1e2', ''):
                with self.subTest(cmd=cmd, bad=bad), self.assertRaises(cli.CLIError):
                    parser.parse_args(argv + ['--target-clips', bad])
        for argv in (['probe', 'a.mp4'], ['render', 'a.mp4', '-o', 'b.mp4', '--range', '0:1']):
            with self.assertRaises(cli.CLIError):
                parser.parse_args(argv + ['--target-clips', '2'])

    def test_cli_output_preprocess_and_auto(self):
        enter = self.enterContext
        enter(patch.object(config, 'RUNS_DIR', str(self.root)))
        enter(patch.object(cli, '_probe', return_value={'duration': 6}))
        enter(patch.object(cli, '_route', side_effect=lambda args: nullcontext(('wemm', None))))
        select = enter(patch.object(cli, '_select', return_value=(_clips(0, 4), 1)))
        enter(patch.object(track_video, 'render_track', side_effect=lambda v, c, path, e: Path(path).touch()))
        for command, target in [('preprocess', 0), ('preprocess', 2), ('auto', 2), ('preprocess', 1)]:
            with self.subTest(command=command, target=target):
                argv = [command, str(self.video), '--device', 'cpu', '-o', str(self.root / f'{command}{target}.mp4')]
                if target:
                    argv.extend(['--target-clips', str(target)])
                if target == 1:
                    self.mobile.side_effect = FileNotFoundError('private-path')
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0, err.getvalue())
                result = json.loads(out.getvalue())
                self.assertNotIn('private-path', out.getvalue())
                if not target:
                    self.assertNotIn('target_clips', result)
                    self.assertNotIn('target_note', result)
                else:
                    self.assertEqual(result['target_clips'], target)
                    self.assertEqual(result['segments'], 2 if target == 2 else 3)
                    self.assertEqual(result['merge_fallback'], target == 1)
                    self.assertEqual(bool(result['target_note']), target == 1)
                if command == 'auto':
                    self.assertEqual(result['clips'], 1)
                    self.assertEqual(select.call_args.args[0]['params']['target_clips'], 2)


if __name__ == '__main__':
    unittest.main()
