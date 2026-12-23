"""The ordinary rank prompt follows the media, not the position or grade."""
from unittest import TestCase
from unittest.mock import Mock

from highlight_agent.advanced import scene_anchor as rank


class RankContext(TestCase):
    def test_event_and_observations_follow_both_directions(self):
        calls = []
        targets = {1: '球门前', 2: '观众席'}
        observations = {1: '球进网', 2: '举手', 3: '击掌', 4: '门将跑动'}

        def ask(a, b, prompt, phase):
            calls.append((a, b, phase))
            self.assertEqual(phase, 'rank')
            self.assertEqual(prompt.splitlines()[2:5], [
                '目标事件：' + targets[1 if a in (1, 4) else 2],
                'A片观察：' + observations[a], 'B片观察：' + observations[b]])
            self.assertNotIn('原片号', prompt)
            self.assertNotIn('综合良好', prompt)
            return 1.0 if a < b else -1.0

        groups = [(1, [1, 4]), (2, [2, 3])]
        anchors, _ = rank.compare_groups(Mock(), ask, groups, lambda *_: False, 0,
                                         targets=targets, facts=observations)
        self.assertEqual(calls, [(1, 4, 'rank'), (4, 1, 'rank'), (2, 3, 'rank'), (3, 2, 'rank')])
        self.assertEqual([a['main'] for a in anchors], [1, 2])
        for a in anchors:
            rank.validate_ranking(a)

    def test_reject_missing_observation_before_comparing(self):
        compare = Mock()
        with self.assertRaises(KeyError):
            rank.compare_groups(Mock(), compare, [(1, [1, 2])], lambda *_: False, 0,
                                targets={1: '事件'}, facts={1: '画面'})
        compare.assert_not_called()
