"""Synthetic sidecar descriptors only: no decoder, encoder, weights or media."""

from contextlib import redirect_stdout
from functools import partial
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from highlight_agent import highlight_cli as cli
from highlight_agent.preprocessing import preprocess as prep, shot_merge
from highlight_agent.preprocessing.preprocess_merge import VisualMerge
from highlight_agent.preprocessing.shot_merge import partition


review = partial(partition, merge_continuity=True)


def clips(*times):
    return [dict(idx=i, start=a, end=b) for i, (a, b) in enumerate(zip(times, times[1:]), 1)]


def samples(*degrees, width=576):
    angles = np.deg2rad(degrees)
    rows = np.zeros((len(angles), width), np.float32)
    rows[:, :2] = np.column_stack((np.cos(angles), np.sin(angles)))
    return rows


def centers(*degrees):
    return samples(*degrees, width=512)


def noisy_pair(noise, offset=0.):
    # All distinct pairs in a clip have distance noise, all cross pairs
    # have distance noise + offset. No frame is repeated across the edge.
    rows = np.zeros((6, 576), np.float32)
    rows[:, 0] = np.sqrt(1. - noise - offset)
    rows[:3, 1] = rows[3:, 2] = np.sqrt(offset)
    rows[:, 3:9] = np.eye(6) * np.sqrt(noise)
    return [rows[:3], rows[3:]]


class MergeContinuityTest(unittest.TestCase):
    def setUp(self):
        self.source = clips(0, 2, 4)
        self.same = clips(0, 4)
        self.flicker = [samples(0, 0, 30), samples(0, 0, 0)]

    def test_default_and_explicit_off_keep_strict_endpoints(self):
        load = Mock(return_value=centers(0, 0))
        with patch.object(shot_merge, '_supports_continuity') as check:
            for options in ({}, {'merge_continuity': False}):
                self.assertEqual(partition(self.source, self.flicker, 0, 0, **options), self.source)
                self.assertEqual(partition(self.source, self.flicker, 0, 0, candidate_centers=load,
                                           **options), self.source)
                strong = [samples(0, 0), samples(10, 10)]
                self.assertEqual(partition(self.source, strong, 0, 0, **options), self.same)
            check.assert_not_called()
            load.assert_not_called()

    def test_cli_review_only_for_opted_in_threshold_merge(self):
        parser = cli._parser()
        enter = self.enterContext
        root = Path(enter(tempfile.TemporaryDirectory()))
        enter(redirect_stdout(io.StringIO()))
        enter(patch.object(prep.T, 'probe_video', return_value=dict(duration=4, has_audio=False)))
        enter(patch.object(prep, '_scan_quality', return_value=([], [], [])))
        enter(patch.object(prep, 'extract_scene_frames', return_value=([], [2])))
        enter(patch.object(prep, '_render_samples', return_value='samples'))
        enter(patch.object(prep, '_render_cleaned'))
        enter(patch.object(VisualMerge, 'features', return_value=self.flicker))
        # Stop after deciding the actual cuts, before export or high-level selection.
        save = enter(patch.object(prep, 'save_outputs', side_effect=InterruptedError))
        run = enter(patch.object(prep, 'preprocess_video', wraps=prep.preprocess_video))
        for command in ('preprocess', 'auto'):
            for encoder, target, flag in [('mobilenet', 0, False), ('mobilenet', 0, True),
                                          ('mobilenet', 1, True), ('none', 0, True)]:
                for threshold in (None, .93):
                    argv = [command, 'input.mp4', '-o', 'out.mp4', '--device', 'cpu',
                            '--merge-encoder', encoder, '--target-clips', str(target)]
                    if threshold is not None:
                        argv.extend(['--merge-threshold', str(threshold)])
                    if flag:
                        argv.append('--merge-continuity')
                    with self.subTest(argv=argv):
                        args = parser.parse_args(argv)
                        self.assertIs(args.merge_continuity, flag)
                        with self.assertRaises(InterruptedError):
                            cli._process(args, args.video, {}, args.output, None, None, root, None)
                        active = flag and encoder != 'none' and not target
                        output = save.call_args.kwargs
                        for params in (run.call_args.kwargs, output['params']):
                            if active:
                                self.assertIs(params['merge_continuity'], True)
                            else:
                                self.assertNotIn('merge_continuity', params)
                        expected = threshold if threshold is not None else (.93 if encoder == 'none' else .991)
                        self.assertEqual(output['params']['merge_threshold'], expected)
                        recover = active and expected == .93
                        self.assertEqual(output['clips'], self.same if recover or target else self.source)
                        self.assertNotIn('fallback', output['merge'])
        for argv in (['probe', 'input.mp4'], ['render', 'input.mp4', '-o', 'out.mp4', '--range', '0:1']):
            with self.assertRaises(cli.CLIError):
                parser.parse_args(argv + ['--merge-continuity'])

    def test_weak_endpoint_recovered_in_both_directions(self):
        for pair in (self.flicker, noisy_pair(.12), [samples(0, 26), samples(0, 26)]):
            self.assertLess(pair[0][-1] @ pair[1][0], .93)
            for seq in (pair, [rows[::-1] for rows in reversed(pair)]):
                self.assertEqual(review(self.source, seq, 0, 0), self.same)
                self.assertEqual(review(self.source, seq, 0, 0, centers=centers(0, 10)), self.same)
                self.assertEqual(review(self.source, seq, 0, 0, threshold=.99), self.source)

    def test_abrupt_change_or_one_matching_frame_cannot_request_viclip(self):
        for a, b in [((0, 0, 0), (24, 24, 24)),     # stable but different
                     ((0, 0, 12), (-12, 0, 0)),     # unlike either local step
                     ((0, 0, 0), (30, 0, 30)),      # only one frame on right
                     ((30, 0, 30), (0, 0, 0)),      # only one frame on left
                     ((0, 0, 40), (15, 60, 60)),    # overlap but sustained shift
                     ((0, 0, 50), (0, 0, 0))]:      # beyond the edge cap
            pair = [samples(*a), samples(*b)]
            with self.subTest(a=a, b=b):
                self.assertEqual(review(self.source, pair, 0, 0), self.source)
                load = Mock(return_value=centers(0, 0))
                self.assertEqual(review(self.source, pair, 0, 0, candidate_centers=load), self.source)
                load.assert_not_called()

    def test_precise_adjudication_does_not_average_away_center_veto(self):
        pair = noisy_pair(.108, .031)
        self.assertEqual(review(self.source, pair, 0, 0), self.source)
        for expected, angle in [(self.same, 15), (self.source, 24)]:
            matrix = centers(0, angle)
            for opts in [dict(centers=matrix), dict(centers=lambda: matrix),
                         dict(candidate_centers=lambda indices: matrix[indices])]:
                self.assertEqual(review(self.source, pair, 0, 0, **opts), expected)

    def test_sparse_callback_checks_nonadjacent_pairs_too(self):
        pair = self.flicker
        rows = [None, pair[0], pair[0], pair[1], None, *pair]
        source = clips(*range(8))
        matrix = centers(0, 0, 16, 32, 0, 0, 0)
        load = Mock(side_effect=lambda indices: matrix[indices])
        expected = clips(0, 1, 3, 4, 5, 7)
        self.assertEqual(review(source, rows, 0, 0, candidate_centers=load), expected)
        load.assert_called_once_with([1, 2, 3, 5, 6])
        self.assertEqual(review(source, rows, 0, 0, centers=matrix), expected)

    def test_missing_or_single_sample_cannot_supply_continuity(self):
        invalid = self.flicker[0].copy()
        invalid[1] = 0
        for left in (None, samples(30), samples(), invalid, invalid * np.nan):
            pair = [left, self.flicker[1]]
            load = Mock(return_value=centers(0, 0))
            self.assertEqual(review(self.source, pair, 0, 0), self.source)
            self.assertEqual(review(self.source, pair, 0, 0, candidate_centers=load), self.source)
            load.assert_not_called()
        self.assertEqual(review(self.source, [samples(0), samples(10)], 0, 0), self.same)

    def test_seam_maximum_and_visual_cap_precede_callback(self):
        for source, maximum, seams in [(self.source, 0, [2]), (self.source, 0, [2.5]),
                                       (self.source, 3, []), (clips(0, 5, 12.01), 0, [])]:
            load = Mock(return_value=centers(0, 0))
            result = review(source, self.flicker, 0, maximum, seams=seams, candidate_centers=load)
            self.assertEqual(result, source)
            load.assert_not_called()
        self.assertEqual(review(clips(0, 6, 12), self.flicker, 0, 0), clips(0, 12))

    def test_exact_threshold_endpoints_and_short_repair(self):
        for opts in ({}, dict(centers=centers(0, 0))):
            self.assertEqual(review(self.source, self.flicker, 0, 0, threshold=1, **opts), self.source)
            self.assertEqual(review(self.source, self.flicker, 0, 0, threshold=0, **opts), self.same)
            opposite = [samples(0, 0, 180), samples(0, 0, 0)]
            self.assertEqual(review(self.source, opposite, 0, 0, threshold=0, **opts), self.source)
        # More similar to the right even though all visual joins are vetoed.
        rows = [samples(90), samples(30), samples(0)]
        self.assertEqual(review(clips(0, 2, 2.25, 4), rows, 1, 0), clips(0, 2, 4))

    def test_callback_contract_still_validated(self):
        for bad in (centers(0), centers(0, 0).astype(float), centers(0, 0) * 2, centers(0, 0) * np.nan):
            with self.assertRaisesRegex(ValueError, 'ViCLIP'):
                review(self.source, self.flicker, 0, 0, candidate_centers=lambda indices: bad)

    def test_named_routes_fallback_and_cancellation(self):
        def job(name):
            return VisualMerge(None, (), 0, 0, merge_threshold=.93, merge_encoder=name,
                               target_clips=0, report=Mock(), cancel_event=None, merge_continuity=True)
        with patch.object(VisualMerge, '_centers', return_value=centers(0, 0)) as load:
            mobile = job('mobilenet')
            self.assertEqual(mobile.apply(self.source, self.flicker, None), self.same)
            load.assert_not_called()
            precise = job('viclip')
            self.assertEqual(precise.apply(self.source, self.flicker, None), self.same)
            load.assert_called_once_with(self.source, [0, 1])
            load.return_value = centers(0, 30)
            self.assertEqual(job('viclip').apply(self.source, self.flicker, None), self.source)
            load.return_value = centers(0)
            failed = job('viclip')
            self.assertEqual(failed.apply(self.source, self.flicker, None), self.source)
            self.assertTrue(failed.fallback)
            load.side_effect = InterruptedError
            with self.assertRaises(InterruptedError):
                job('viclip').apply(self.source, self.flicker, None)


if __name__ == '__main__':
    unittest.main()