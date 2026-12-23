"""CPU-only checks for final-stage target clustering (no video/model I/O)."""

from heapq import heappush
from itertools import accumulate
import random
import unittest
from unittest.mock import patch

import numpy as np

from highlight_agent.preprocessing import shot_merge, target_merge
from highlight_agent.preprocessing.target_merge import merge_to_target


def clips(*times):
    return [dict(idx=i, start=a, end=b) for i, (a, b) in enumerate(zip(times, times[1:]), 1)]


def row(*angles):
    radians = np.deg2rad(angles)
    return np.column_stack((np.cos(radians), np.sin(radians))).astype(np.float32)


def external(*labels):
    vectors = np.zeros((len(labels), 512), np.float32)
    vectors[np.arange(len(labels)), labels] = 1
    return vectors


class TargetMergeTest(unittest.TestCase):
    def test_goal_is_not_a_threshold_or_split_request(self):
        source = clips(*range(9))
        features = [row(30)] * 8
        self.assertEqual(shot_merge.partition(source, features, 0, 0), clips(0, 8))
        for k in range(1, 10):
            out = merge_to_target(source, features, 0, 0, target_clips=k)
            self.assertEqual(len(out), min(k, 8))
        self.assertEqual(merge_to_target(source, features, 0, 0, target_clips=2), clips(0, 4, 8))

    def test_preserve_exact_pts_order_and_all_frames(self):
        times = [i / 29.97 for i in (3, 13, 18, 40, 43, 51)]
        source = [dict(c, idx=99, extra=True) for c in clips(*times)]
        original = [dict(c) for c in source]
        pts = np.arange(60) / 29.97
        def frames(seq):
            return [p for c in seq for p in pts if c['start'] <= p < c['end']]
        out = merge_to_target(source, [row(0)] * 5, 0, 0, target_clips=2, seams=[times[2]])
        self.assertEqual(out, clips(times[0], times[2], times[-1]))
        self.assertEqual(frames(source), frames(out))
        self.assertEqual(source, original)

    def test_cosine_not_magnitude_or_non_neighbor(self):
        source = clips(0, 1, 2, 3, 4)
        features = [row(0), row(90) * 1000, row(0) * .01, row(3)]
        self.assertEqual(merge_to_target(source, features, 0, 0, target_clips=3), clips(0, 1, 2, 4))
        self.assertEqual(merge_to_target(source, [row(0), row(180)] * 2, 0, 0,
                                         target_clips=1), clips(0, 4))

    def test_centroid_reconsidered_after_each_join(self):
        # The 35° edge is stronger than the 37° edge, but after joining the
        # first pair its group center is 40° away. Single linkage would chain.
        features = [row(d) for d in (0, 10, 45, 82)]
        out = merge_to_target(clips(0, 1, 2, 3, 4), features, 0, 0, target_clips=2)
        self.assertEqual(out, clips(0, 2, 4))

    def test_viclip_replaces_only_group_evidence(self):
        source = clips(0, 1, 2, 3)
        out = merge_to_target(source, [row(0)] * 3, 0, 0, target_clips=2, centers=external(1, 2, 2))
        self.assertEqual(out, clips(0, 1, 3))
        # Tied centers; only the last-to-first edge distinguishes the pairs.
        out = merge_to_target(source, [row(0, 90), row(0, 35), row(35, 90)], 0, 0,
                              target_clips=2, centers=external(1, 1, 1))
        self.assertEqual(out, clips(0, 1, 3))

    def test_duration_first_and_unmatched_soft_limit(self):
        source = clips(0, 2, 2.25, 5, 17.25)
        features = [row(0), row(90), row(90), row(0)]
        expected = shot_merge.partition(source, features, 1, 5, threshold=2.)
        self.assertEqual(expected, clips(0, 2, 5, 9.083, 13.167, 17.25))
        self.assertEqual(merge_to_target(source, features, 1, 5, target_clips=50), expected)
        self.assertEqual(merge_to_target(source, features, 1, 5, target_clips=1),
                         clips(0, 5, 9.083, 13.167, 17.25))
        self.assertEqual(merge_to_target(source, features, 1, 0, target_clips=1), clips(0, 17.25))
        self.assertEqual(merge_to_target(clips(0, 3), None, 2, 2, target_clips=12), clips(0, 3))

    def test_short_seams_are_mandatory_even_during_repair(self):
        source = clips(0, .1, .3, 4, 5, 6)
        out = merge_to_target(source, [row(0)] * 5, 2, 0, seams=[4, .1, .1], target_clips=1)
        self.assertEqual(out, clips(0, .1, 4, 6))
        self.assertEqual(merge_to_target(clips(0, 5), None, 0, 0, seams=[1, 3], target_clips=1),
                         clips(0, 1, 3, 5))
        gap = [dict(start=0, end=1), dict(start=2, end=3)]
        self.assertEqual(merge_to_target(gap, [row(0)] * 2, 2, 0, target_clips=1),
                         [dict(idx=1, start=0, end=1), dict(idx=2, start=2, end=3)])

    def test_no_fabricated_matches(self):
        source = clips(0, 1, 2, 3, 4, 5)
        for missing in [None, np.zeros((1, 2)), np.full((1, 2), np.nan)]:
            features = [row(0), row(0), missing, row(0), row(0)]
            out = merge_to_target(source, features, 0, 3, target_clips=1,
                                  centers=external(0, 0, 0, 0, 0))
            self.assertEqual(out, clips(0, 2, 3, 5))
        self.assertEqual(merge_to_target(source, None, 0, 0, target_clips=1), source)
        self.assertEqual(merge_to_target(source, None, 2, 0, target_clips=1),
                         shot_merge.partition(source, None, 2, 0))

    def test_back_out_strongest_merge_if_it_blocks_target(self):
        source = clips(0, 3, 5, 7, 10)
        features = [row(90), row(0), row(0), row(90)]
        self.assertEqual(merge_to_target(source, features, 0, 5, target_clips=3), clips(0, 3, 7, 10))
        for k in (1, 2):
            self.assertEqual(merge_to_target(source, features, 0, 5, target_clips=k), clips(0, 5, 10))
        # Two greedy traps; only one has to be repaired. No cross-seam fix.
        source = clips(0, 3, 5, 7, 10, 13, 15, 17, 20)
        for k in (3, 4, 5, 6):
            out = merge_to_target(source, features * 2, 0, 5, seams=(10,), target_clips=k)
            self.assertEqual(len(out), max(k, 4))
            self.assertIn(10, [c['end'] for c in out])
            self.assertTrue(all(c['end'] - c['start'] <= 5 for c in out))

    def test_against_small_exact_partition_oracle(self):
        rng = random.Random(42)
        for _ in range(150):
            n = rng.randint(2, 20)
            maximum = rng.randint(2, 8)
            times = [0, *accumulate(rng.randint(1, maximum) for _ in range(n))]
            features = [row(rng.randrange(180)) if rng.random() > .08 else None for _ in range(n)]
            seams = {t for t in times if rng.random() < .1}
            goal = rng.randint(1, n)
            dp = [0]
            left = 0
            for i in range(n):
                if times[i] in seams or features[i] is None or features[i - 1] is None:
                    left = i
                dp.append(1 + min(dp[j] for j in range(left, i + 1) if times[i + 1] - times[j] <= maximum))
            out = merge_to_target(clips(*times), features, 0, maximum, seams=seams, target_clips=goal)
            self.assertEqual(len(out), max(goal, dp[-1]))
            self.assertTrue(all(0 < c['end'] - c['start'] <= maximum for c in out))
            self.assertEqual(out, clips(0, *(c['end'] for c in out)))
            self.assertEqual(out[-1]['end'], times[-1])
            self.assertTrue(seams <= {0, *(c['end'] for c in out)})

    def test_empty_invalid_and_ambiguous_inputs(self):
        self.assertEqual(merge_to_target([], None, 0, 0, target_clips=1), [])
        source = clips(0, 1, 2)
        for bad in (None, True, -1, 0, 1.5, '2'):
            with self.assertRaisesRegex(ValueError, '目标切片数'):
                merge_to_target(source, None, 0, 0, target_clips=bad)
        for bad in [external(0), external(0, 0).astype(float), external(0, 1) * 2]:
            with self.assertRaisesRegex(ValueError, 'ViCLIP'):
                merge_to_target(source, [row(0)] * 2, 0, 0, target_clips=1, centers=bad)
        for bad in [[row(0)], [row(0), np.ones((1, 3))]]:
            with self.assertRaisesRegex(ValueError, '特征'):
                merge_to_target(source, bad, 0, 0, target_clips=1)
        with self.assertRaisesRegex(ValueError, '重叠'):
            merge_to_target([dict(start=0, end=2), dict(start=1, end=3)], None, 0, 0, target_clips=1)

    def test_long_sequence_only_updates_neighbor_pairs(self):
        # Count work instead of tying CI to a machine-specific time limit.
        n = 10000
        pushes = 0
        def push(heap, value):
            nonlocal pushes
            pushes += 1
            heappush(heap, value)
        with patch.object(target_merge, 'heappush', push):
            out = merge_to_target(clips(*range(n + 1)), [row(0)] * n, 0, 5, target_clips=1)
        self.assertEqual(out, clips(*range(0, n + 1, 5)))
        self.assertLessEqual(pushes, 3 * n)


if __name__ == '__main__':
    unittest.main()
