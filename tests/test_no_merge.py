"""关闭相邻合并：真实切点、净片时间映射、统计和 CLI，隔离媒体进程、硬件与模型。"""
import builtins
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from itertools import pairwise
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from highlight_agent import highlight_cli as cli
from highlight_agent.agent import acceleration as accel, config, device_ui
from highlight_agent.preprocessing import motion, preprocess as prep
from highlight_agent.agent import project_state, track_video


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class NoMerge(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.video = str(self.root / 'input.mp4')
        Path(self.video).touch()
        self.event = threading.Event()
        accel.bind(self.event, 'cpu')
        self.event.ensure_model = Mock(side_effect=AssertionError('不应请求模型'))
        self.addCleanup(self.event.ensure_model.assert_not_called)
        self.inventory = enter(patch.object(accel, 'inventory', side_effect=AssertionError('不应探测显卡')))
        self.probe = enter(patch.object(prep.T, 'probe_video', return_value=dict(duration=4., fps=25, has_audio=False)))
        self.quality = enter(patch.object(prep, '_quality_pass', return_value=([], [], [])))
        self.scene = enter(patch.object(prep, 'extract_scene_frames', return_value=([], [.2, .4, 3.9])))
        self.run = enter(patch.object(prep.T, '_run', side_effect=self.media))
        self.smart = enter(patch.object(prep, '_transnet_attempt', return_value=[5, 10, 99]))
        self.forbidden_imports = []
        original = builtins.__import__
        forbidden = {'shot_merge', 'target_merge', 'shot_features', 'viclip_runtime', 'model_fetch'}

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if forbidden.intersection([name.split('.')[-1], *(fromlist or ())]):
                self.forbidden_imports.append((name, fromlist))
                raise AssertionError('关闭合并不应导入特征或聚类模块')
            return original(name, globals, locals, fromlist, level)

        enter(patch('builtins.__import__', guarded))
        self.addCleanup(self.assertEqual, self.forbidden_imports, [])

    def media(self, cmd, cancel_event=None):
        if accel.apple_silicon():
            # CLI 作业有自己的取消事件，不是 setUp 中的 self.event。
            self.assertIsNotNone(cancel_event)
            self.assertIs(cancel_event, prep._DEVICE_EVENT.get())
        if cmd[0] == 'ffprobe':
            self.assertTrue(Path(cmd[-1]).is_file())
            self.assertEqual(Path(cmd[-1]).name, 'cleaned.mp4')
            frames = [dict(key_frame=1, pts_time=t) for t in (5, 5.08, 5.3, 7.96)]
            frames.append(dict(key_frame=0, pts_time=6))
            return SimpleNamespace(returncode=0, stdout=json.dumps({'format': {'start_time': 5}, 'frames': frames}))
        self.assertEqual(cmd[0], 'ffmpeg')
        self.assertNotIn('rawvideo', cmd)
        self.assertEqual(cmd[cmd.index('-i') + 1], self.video)
        self.assertIn(Path(cmd[-1]).name, ('cleaned.mp4', 'audio.wav'))
        Path(cmd[-1]).touch()
        return SimpleNamespace(returncode=0)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def process(self, strategy, edges, **params):
        log, updates = io.StringIO(), []
        with redirect_stdout(log), patch.object(prep, '_needs_visual_merge', side_effect=AssertionError), \
                patch.object(prep, '_merge_fragments', side_effect=AssertionError):
            stats = prep.preprocess_video(self.video, str(self.root), strategy=strategy,
                                          merge_encoder='none', target_clips=1, merge_threshold=0,
                                          min_clip_d=5, cancel_event=self.event,
                                          progress=lambda _, text: updates.append(text), **params)
        for output in (log.getvalue(), '\n'.join(updates)):
            self.assertIn('不合并', output)
            self.assertNotRegex(output, '目标|片长校验|最短|视觉合并|MobileNet|CPUBone|ViCLIP|旁路')
        clips = [dict(idx=i, start=a, end=b) for i, (a, b) in enumerate(pairwise(edges), 1)]
        self.assertEqual(read(stats['stats_path']), stats)
        self.assertEqual(read(stats['clips_path']), clips)
        self.assertEqual(stats['pre_merge_clips'], clips)
        self.assertEqual(stats['n_segments'], len(clips))
        self.assertEqual(stats['note'], '')
        self.assertEqual(stats['params']['merge_encoder'], 'none')
        self.assertEqual(stats['params']['target_clips'], 0)
        self.assertEqual(stats['params']['min_clip_d'], 0)
        merge = stats['merge']
        self.assertIs(merge['disabled'], True)
        self.assertIs(merge['visual'], False)
        self.assertIsNone(merge['encoder'])
        self.assertEqual((merge['before'], merge['after']), (len(clips), len(clips)))
        self.assertEqual((merge['target_clips'], merge['target_note']), (0, ''))
        self.assertNotIn('fallback', merge)
        self.assertNotIn('fallback_stage', merge)
        self.assertFalse({'viclip', 'mobile'} & accel.report(self.event).keys())
        self.assertFalse(any('rawvideo' in c.args[0] for c in self.run.call_args_list))
        self.inventory.assert_not_called()
        return stats

    def test_scene_keeps_only_clean_media_with_measurable_final_cuts(self):
        from highlight_agent.advanced import scene_ui
        from highlight_agent.advanced import scene_physics

        self.enterContext(patch.dict(os.environ))
        os.environ.pop('HIGHLIGHT_DIAGNOSTICS', None)
        self.probe.return_value['has_audio'] = True
        self.quality.return_value = ([(.25, 1.25)], [], [])
        stats = prep.preprocess_video(self.video, str(self.root), strategy='keyframe_cut',
                                      merge_encoder='none', max_clip_d=2, cancel_event=self.event, scene_only=True)
        self.assertEqual(list((self.root / 'preprocess').iterdir()), [Path(stats['proxy'])])
        self.assertTrue(stats['has_audio'])
        self.assertFalse(stats['audio_exported'])
        for key in ('clips_path', 'segments_path', 'audio', 'motion_path', 'mapping_path', 'stats_path'):
            self.assertIsNone(stats[key])
        render, probe = [c.args[0] for c in self.run.call_args_list]
        self.assertIn('concat=n=2:v=1:a=1', render[render.index('-filter_complex') + 1])
        self.assertEqual(probe[-1], stats['proxy'])
        measured = [dict(c, physical=dict(blur='低', motion='中', shake='低')) for c in stats['clips']]
        with patch.object(scene_physics, 'measure', return_value=measured) as measure:
            prepared = scene_ui.measure_final(stats, self.event)
        self.assertEqual(prepared['clips'], measured)
        self.assertEqual(prepared['seams'], (.25,))
        measure.assert_called_once_with(stats['proxy'], stats['clips'], seams=(.25,), cancel_event=self.event)

    def test_scene_short_cuts_survive_subdivision_and_conflicting_minimum(self):
        self.process('scene_cut', [0, .2, .4, 2.15, 3.9, 4], max_clip_d=2)
        self.assertFalse(self.scene.call_args.kwargs['extract_jpg'])
        self.run.assert_called_once()

    def test_clean_keyframes_seam_audio_and_track_timing(self):
        self.probe.return_value['has_audio'] = True
        self.quality.return_value = ([(.25, 1.25)], [], [])
        stats = self.process('keyframe_cut', [0, .08, .25, .3, 1.63, 2.96, 3], max_clip_d=2)
        self.scene.assert_not_called()
        render, probe, audio = [c.args[0] for c in self.run.call_args_list]
        self.assertEqual(probe[-1], stats['proxy'])
        self.assertIn('nokey', probe)
        graph = render[render.index('-filter_complex') + 1]
        self.assertIn('atrim=start=1.25:end=4.0', graph)
        self.assertIn('concat=n=2:v=1:a=1', graph)
        self.assertNotIn('[small]', graph)
        self.assertTrue(stats['audio_exported'])
        self.assertEqual(audio[-1], stats['audio'])
        self.assertEqual(stats['seams'], [.25])
        self.assertEqual(stats['good_intervals'], [[0, .25], [1.25, 4]])
        timing = {k: stats[k] for k in ('orig_duration', 'clean_duration', 'good_intervals', 'seams')}
        self.assertEqual(project_state.scene_timing(dict(timing, end=3.), 3.)['seams'], [.25])
        self.assertEqual(read(stats['mapping_path'])[-1], dict(proxy_time=3, orig_time=3))

    def test_smart_cut_still_uses_selected_device(self):
        self.process('smart_cut', [0, .2, .4, 3.96, 4], smart_threshold=.7)
        self.smart.assert_called_once_with(self.video, .7, '', self.event)
        self.assertEqual(accel.report(self.event), {'transnet': 'CPU'})

    def test_motion_preserves_short_runs_including_edges_and_filters_independently(self):
        samples = [motion.Motion(a, b, (a+b)/2, b-a, vx, 0, 0, 0, 10, 10)
                   for (a, b), vx in zip(pairwise([0, .2, 1, 1.2, 2, 3, 3.8, 4]), [0, 2, 0, 2, 2, 2, 0])]
        result = dict(samples=samples, duration=4., repeat_intervals=[(2, 3)])
        with patch.object(motion, 'analyze', return_value=result) as analyze:
            stats = self.process('motion_cut', [0, .2, 1, 1.2, 2, 2.8, 3], repeat_strength=.6)
        self.assertEqual(analyze.call_args.kwargs['repeat_strength'], .6)
        self.assertIs(analyze.call_args.kwargs['cancel'], self.event)
        self.assertEqual(stats['removed_sec']['repeat'], 1)
        self.assertEqual(stats['seams'], [2])
        self.assertEqual([m['t0'] for m in read(stats['motion_path'])], [0, .2, 1, 1.2, 2, 2.8])

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_cancel_during_transcode_does_not_probe_or_publish(self):
        def cancel(cmd, cancel_event=None):
            if accel.apple_silicon():
                self.assertIs(cancel_event, self.event)
            self.event.set()
            return self.media(cmd, cancel_event=cancel_event)

        self.run.side_effect = cancel
        with self.assertRaises(InterruptedError):
            prep.preprocess_video(self.video, str(self.root), strategy='keyframe_cut',
                                  merge_encoder='none', cancel_event=self.event)
        self.run.assert_called_once()
        self.assertFalse((self.root / 'preprocess' / 'stats.json').exists())

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_failed_keyframe_probe_is_not_a_merge_fallback(self):
        with patch.object(prep, 'extract_iframes', side_effect=RuntimeError('关键帧探测失败')), \
                self.assertRaisesRegex(RuntimeError, '关键帧探测失败'):
            prep.preprocess_video(self.video, str(self.root), strategy='keyframe_cut',
                                  merge_encoder='none', cancel_event=self.event)
        self.run.assert_called_once()
        self.assertFalse((self.root / 'preprocess' / 'clips.json').exists())

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_enabled_default_still_joins_short_cuts(self):
        with redirect_stdout(io.StringIO()):
            stats = prep.preprocess_video(self.video, str(self.root), cancel_event=self.event)
        self.assertEqual(stats['params']['merge_encoder'], 'mobilenet')
        self.assertFalse(stats['merge'].get('disabled'))
        self.assertEqual(read(stats['clips_path']), [dict(idx=1, start=0, end=4)])
        with self.assertRaisesRegex(ValueError, 'min_clip_d'):
            prep.preprocess_video(self.video, str(self.root), min_clip_d=5, max_clip_d=2)

    def command(self, name, *extra):
        output = self.root / (name + '.mp4')
        out, err = io.StringIO(), io.StringIO()
        with patch.object(config, 'RUNS_DIR', str(self.root)), patch.object(cli, '_probe', return_value={'duration': 4}), \
                redirect_stdout(out), redirect_stderr(err):
            rc = cli.main([name, self.video, '-o', str(output), '--merge-encoder', 'none', '--target-clips', '1', *extra])
        self.assertEqual(rc, 0, err.getvalue())
        self.assertTrue(output.is_file())
        result = json.loads(out.getvalue())
        self.assertIs(result['merge_disabled'], True)
        self.assertIsNone(result['merge_encoder'])
        self.assertFalse(result['merge_fallback'])
        self.assertFalse({'merge_note', 'target_clips', 'target_note'} & result.keys())
        self.assertEqual(result['segments'], 4)
        return result

    def test_cli_edl_video_only_device_no_model_probe_or_session(self):
        gpu = accel.Device('gpu_' + '1' * 32, 'Test', 'qsv', 0)
        self.inventory.side_effect = None
        self.inventory.return_value = (gpu,)
        path = self.root / 'cuts.json'
        with patch.object(cli, '_bind_cli_models', side_effect=AssertionError), \
                patch.object(device_ui, 'check_device', wraps=device_ui.check_device) as check:
            result = self.command('preprocess', '--edl', str(path), '--device', gpu.key)
        self.assertFalse(check.call_args.kwargs['model'])
        self.assertEqual(accel.selected(check.call_args.args[0]), gpu.key)
        self.assertNotIn('devices', result)
        cuts = [dict(start=a, end=b) for a, b in pairwise([0, .2, .4, 3.9, 4])]
        self.assertEqual(read(path), dict(timebase='cleaned', clips=cuts))

    def test_cli_still_rejects_missing_explicit_device(self):
        self.inventory.side_effect = None
        self.inventory.return_value = ()
        args = cli._parser().parse_args(['preprocess', self.video, '-o', str(self.root / 'out.mp4'),
                                         '--merge-encoder', 'none', '--device', 'gpu_' + '2' * 32])
        with self.assertRaises(cli.CLIError) as error:
            cli._run(args)
        self.assertEqual(str(error.exception), device_ui.CLI_NOT_READY)
        self.probe.assert_not_called()
        self.run.assert_not_called()

    def test_cli_auto_retains_independent_local_analysis(self):
        with patch.dict(os.environ, HF_HUB_OFFLINE='1'), patch.object(cli, '_route', return_value=nullcontext(('wemm', None))), \
                patch.object(cli, '_select', return_value=([dict(start=0, end=.2)], 1)) as select, \
                patch.object(track_video, 'render_track', side_effect=lambda v, c, p, e: Path(p).touch()), \
                patch.object(device_ui, 'check_device', wraps=device_ui.check_device) as check:
            result = self.command('auto', '--device', 'cpu')
        self.assertTrue(check.call_args.kwargs['model'])
        self.assertEqual(select.call_args.args[0]['params']['target_clips'], 0)
        self.assertEqual(result['mode'], 'wemm')
        self.inventory.assert_not_called()
