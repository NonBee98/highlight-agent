"""场景选片目标：只用已审核的整段和原始时码，不运行模型或渲染。"""
import copy
import unittest

from highlight_agent.advanced.scene_ui import checked_edl, limit_selection


def _clip(idx, start, end, overall='良好', complete='良好', **optional):
    return dict(start=start, end=end, source='scene', title='运动', seg_ids=[idx],
                tags={'scene_type': '运动'}, description=f'记录 {idx}', views=1,
                grades={'综合': overall, '完整性': complete, **optional},
                physical=dict(blur='低', motion='高', shake='未知'))


class SceneLimitsTest(unittest.TestCase):
    def test_auto_keeps_model_selection_without_hidden_limits(self):
        edl = [_clip(i + 1, i * 10, i * 10 + 9, '中等') for i in range(12)]
        result = limit_selection(edl)
        self.assertIsNot(result, edl)
        self.assertEqual(result, edl)
        self.assertEqual(limit_selection([], target_clips=1), [])

    def test_count_only_prioritizes_replay_then_completeness(self):
        edl = [_clip(1, 0, 1, '良好', '非常好', 画面表现='非常好'),
               _clip(2, 2, 80, '非常好', '良好'),
               _clip(3, 81, 84, '非常好', '非常好', 画面表现='差')]
        # 可选档位不参与均分；缺少它们不扣分，自动时长不受 60 秒约束。
        self.assertEqual(limit_selection(edl, target_clips=1), [edl[2]])
        self.assertEqual(limit_selection(edl, target_clips=2.0), edl[1:])

    def test_duration_only_can_keep_more_than_eight_and_ignores_gaps(self):
        edl = [_clip(i + 1, i * 10, i * 10 + 1) for i in range(12)]
        self.assertEqual(limit_selection(edl, target_duration=10), edl[:10])
        self.assertEqual(limit_selection(edl, target_clips=8, target_duration=60), edl[:8])

    def test_both_limits_skip_overlong_and_restore_input_order(self):
        edl = [_clip(1, 0, 4), _clip(2, 4, 18, '非常好', '非常好'),
               _clip(3, 20, 26, '非常好'), _clip(4, 27, 32, '非常好')]
        before = copy.deepcopy(edl)
        selected = limit_selection(edl, target_clips=2, target_duration=10)
        self.assertEqual(selected, [before[0], before[3]])
        self.assertEqual(edl, before)

    def test_no_padding_with_weak_or_incomplete_clips(self):
        weak = [_clip(1, 0, 2, '差'), _clip(2, 2, 3, '比较差'),
                _clip(3, 3, 4, '非常好', '中等')]
        for limits in ({'target_clips': 8}, {'target_duration': 60}):
            with self.subTest(limits=limits):
                self.assertEqual(limit_selection(weak, **limits), [])
                best = _clip(4, 5, 10, '非常好')
                self.assertEqual(limit_selection(weak + [best], **limits), [best])

    def test_quality_beats_filling_time_or_maximizing_count(self):
        edl = [_clip(1, 0, 5), _clip(2, 5, 10), _clip(3, 10, 18, '非常好')]
        self.assertEqual(limit_selection(edl, target_duration=10), [edl[2]])

    def test_same_grade_favors_more_whole_events_then_stable_ties(self):
        edl = [_clip(1, 0, 9), _clip(2, 10, 15), _clip(3, 15, 20), _clip(4, 20, 25)]
        for _ in range(3):
            self.assertEqual(limit_selection(edl, target_duration=10), edl[1:3])

    def test_no_submillisecond_overrun_or_rounding_of_boundaries(self):
        edl = [_clip(1, .1, 4.2), _clip(2, 10.1, 16.5)]
        self.assertEqual(limit_selection(edl, target_duration=10.5), edl)
        edl[1]['end'] = 16.5000001
        self.assertEqual(limit_selection(edl, target_duration=10.5), edl[:1])
        self.assertEqual(limit_selection([_clip(1, 0, 10.000001)], target_duration=10), [])

    def test_checked_group_is_indivisible_and_seam_is_not_joined(self):
        group, single = _clip(1, 0, 11, '非常好'), _clip(3, 11, 14)
        group['seg_ids'] = [1, 2]
        atoms = [dict(idx=i, start=a, end=b, physical=group['physical'])
                 for i, (a, b) in enumerate([(0, 5), (5, 11), (11, 14)], 1)]
        result = dict(edl=[group, single], scenes=[{}, {}], summary='', warnings=[],
                      reviews=[dict(idx=i) for i in range(1, 4)])
        edl = checked_edl(result, dict(clips=atoms, seams=(11,)))
        edl[0]['auto_lines'] = ['note']
        before = copy.deepcopy(edl)
        self.assertEqual(limit_selection(edl, target_duration=10), [before[1]])
        self.assertEqual(limit_selection(edl, target_clips=1), [before[0]])
        self.assertEqual(limit_selection(edl, target_duration=14), before)
        self.assertEqual(edl, before)

    def test_invalid_targets_rejected_even_with_empty_edl(self):
        invalid = [True, False, '3', float('nan'), float('inf'), -float('inf')]
        for key, values in [('target_clips', [0, 1.2, 9]), ('target_duration', [9.99, 60.01, '30'])]:
            for value in invalid + values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    limit_selection([], **{key: value})

    def test_large_selection_considers_late_best_event(self):
        edl = [_clip(i + 1, i, i + 1) for i in range(5000)]
        edl[-1]['grades']['综合'] = '非常好'
        self.assertEqual(limit_selection(edl, target_duration=10, target_clips=8),
                         edl[:7] + edl[-1:])
