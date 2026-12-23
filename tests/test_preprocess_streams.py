"""Bounded CPU media paths and native handoff. No model, network or GPU."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent.agent import acceleration
from highlight_agent.preprocessing import motion, preprocess_media as media
from highlight_agent.advanced import scene_physics as physics
from highlight_agent.preprocessing import shot_features
from highlight_agent.agent import tools, viclip_runtime as vi


class StreamingTests(unittest.TestCase):
    def test_unordered_key_frames_offset_and_missing_pts(self):
        lines = iter(['frame|key_frame=1|pts_time=5.5', 'frame|key_frame=0|pts_time=5.2',
                      'frame|key_frame=1|pts_time=N/A|best_effort_timestamp_time=5.125',
                      'frame|key_frame=1|pts_time=5.5', 'frame|key_frame=1|pts_time=4.99',
                      'frame|key_frame=1|pts_time=nan', 'format|start_time=5'])
        self.assertEqual(media._keyframe_times(lines), [.125, .5])

    def test_blur_single_pass_with_invalid_samples_and_tail(self):
        def records():
            for i, value in enumerate((.1, 'nan', .5, .2, .25)):
                yield f'frame:{i} pts:{i} pts_time:{i / 4}'
                yield f'lavfi.blur={value}'
        self.assertEqual(media._blur_intervals(records(), .3, .5, 1.5), [(0, .5), (.75, 1.5)])
        with self.assertRaises(ValueError):
            media._blur_intervals(iter(['frame:1 pts:1 pts_time:1']), .3, .5, 1.5)

    def test_motion_replay_after_disk_rollover(self):
        with tempfile.SpooledTemporaryFile(max_size=100, mode='w+t', encoding='utf-8') as stream:
            rows = motion._SampleLog(stream)
            values = [motion.Motion(i, i + 1, i + .5, 1, i % 2 * 3, 0, 0, 0, 30, 28) for i in range(20)]
            for sample in values:
                rows.append(sample)
            self.assertEqual(values, list(rows))
            self.assertEqual(values, list(rows))
            self.assertEqual(motion.motion_cuts(dict(samples=rows, duration=20), 0), list(range(1, 20)))
            self.assertEqual(motion.motion_cuts(dict(samples=rows, duration=20), 1.5), [])

    def test_repeat_trajectory_long_run_matches_array_reduction(self):
        rng = np.random.default_rng(3917)
        for rate, noise in [(0., .02), (.003, .02), (.003, 5.), (1., 0.)]:
            track = motion._RepeatRuns(.8)
            with self.subTest(rate=rate, noise=noise), track.poses:
                track.count = 0
                values = rng.normal(size=(4831, 9)) * noise + np.arange(4831)[:, None] * rate
                for row in values:
                    track._record(row)
                n = len(values) // 3
                net = np.abs(values[-1] - values[0])
                path = np.abs(np.diff(values, axis=0)).sum(axis=0)
                drift = np.abs(values[-n:].mean(axis=0) - values[:n].mean(axis=0))
                expected = (np.any((net > .4) & (net > .7 * path)) or
                            np.any((drift > .5) & (drift > 1.6 * values.std(axis=0))))
                self.assertEqual(track._drifting(), expected)

    def test_weighted_quantiles_are_exact_across_multiple_spill_passes(self):
        for size in (1, 7, 8, 113, 2031):
            with self.subTest(size=size), ExitStack() as files, patch.object(physics, '_BLOCK', 7):
                data = [((i % 10 + 1) / 30, i % 23 / 11, i % 17 / 8) for i in range(size)]
                rows = physics._Rows(files, 3, None)
                for row in data:
                    rows.append(row)
                for column, q in ((1, .5), (2, .65)):
                    expected = physics._quantile([(row[column], row[0]) for row in data], q)
                    self.assertEqual(rows.quantile(column, q), expected)
                self.assertEqual(list(rows), data)

    def test_sidecar_seeks_keep_first_middle_last_inside_each_clip(self):
        count = 3_000_000
        indices = shot_features._indices(0, count / 4, count)
        self.assertEqual(len(indices), 3)
        self.assertLess(indices[-1], count)
        self.assertEqual(shot_features._indices(4, 4.25, count), [16])
        self.assertEqual(shot_features._indices(4.05, 4.25, count), [])

    def test_logged_subprocess_cancel_reaps_and_closes_both_streams(self):
        cancel = threading.Event()
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = lambda **kwargs: cancel.set()
        proc = Mock()
        proc.__enter__ = Mock(return_value=process)
        proc.__exit__ = Mock(return_value=False)
        with patch.object(tools.subprocess, 'Popen', return_value=proc) as start:
            with self.assertRaises(InterruptedError), tools._media_logs(['ffmpeg'], tools._run, cancel):
                self.fail('cancelled media process returned')
            process.kill.assert_called_once_with()
            self.assertEqual(process.wait.call_count, 2)
            for name in ('stdout', 'stderr'):
                self.assertTrue(start.call_args.kwargs[name].closed)
            self.assertIsNone(tools._LOG_TARGET.get())


class ViClipTests(unittest.TestCase):
    def test_backpressure_and_shutdown(self):
        third, fourth, stopped = threading.Event(), threading.Event(), threading.Event()

        def samples(*args):
            try:
                for i in range(20):
                    if i == 2:
                        third.set()
                    if i == 3:
                        fourth.set()
                    yield i, None
            finally:
                stopped.set()

        with patch.object(vi, '_samples', samples), vi._prefetch(None, [], lambda: None) as batch:
            self.assertTrue(third.wait(2))
            self.assertFalse(fourth.wait(.15))
            self.assertEqual(next(batch), (0, None))
            self.assertTrue(fourth.wait(2))
        self.assertTrue(stopped.is_set())

    def test_native_mps_releases_handoff_before_cpu_retry(self):
        cancel = threading.Event()
        acceleration.bind(cancel, 'auto')
        events = []
        mps = acceleration.Device(acceleration._key('videotoolbox', 'arm'), 'arm', 'mps', 0)

        @contextmanager
        def handoff(token):
            self.assertIs(token, cancel)
            events.append('enter')
            try:
                yield
            finally:
                events.append('exit')

        def run(*args, **kwargs):
            if kwargs.get('mps'):
                events.append('mps')
                raise vi._MPSUnavailable('MPS unavailable')
            events.append('cpu')
            return object(), {'device': 'cpu'}

        cancel.before_viclip = handoff
        with patch.multiple(vi, sys=SimpleNamespace(platform='darwin'), _run=run,
                            model_devices=lambda _: ((mps, ''), (acceleration._CPU, ''))):
            vi.extract_centers(Path(__file__), [dict(start=0, end=1)], cancel_event=cancel)
            self.assertEqual(events, ['enter', 'mps', 'exit', 'cpu'])
            cancel.before_viclip = Mock(side_effect=RuntimeError('handoff failed'))
            with self.assertRaisesRegex(acceleration.DeviceError, '交接失败'):
                vi.extract_centers(Path(__file__), [dict(start=0, end=1)], cancel_event=cancel)
            self.assertEqual(events, ['enter', 'mps', 'exit', 'cpu'])


if __name__ == '__main__':
    unittest.main()
