"""Sparse scene ranking: exact decisions, real evidence and bounded model calls."""
from itertools import combinations, product
from threading import Event
import unittest
from unittest.mock import patch

from highlight_agent.advanced import scene_anchor as anchor
from highlight_agent.advanced.scene_highlight import _Session


def full_result(ids, table):
    net = dict.fromkeys(ids, 0)
    wins = set()
    for (x, y), vote in table.items():
        net[x] += vote
        net[y] -= vote
        if vote:
            wins.add((x, y) if vote > 0 else (y, x))
    best = max(net.values(), default=0)
    tied = [x for x in ids if net[x] == best]
    main = None
    if best > 0 or len(ids) == 1:
        main = next((x for x in tied if all((x, y) in wins for y in tied if y != x)), None)
    return main, tied, len(ids) > 1 and best == len(ids) - 1


class SparseAnchorTest(unittest.TestCase):
    def setUp(self):
        self.progress, self.calls = [], []
        self.cancel = Event()
        self.session = _Session(None, lambda *row: self.progress.append(row), self.cancel)

    def compare(self, groups, vote, contiguous=False):
        def ask(x, y, prompt, phase):
            self.calls.append((x, y, phase))
            return float(vote(x, y))

        return anchor.compare_groups(
            self.session, ask, enumerate(groups, 1), lambda x, y: contiguous, 7,
            targets={sid: '目标' for sid, group in enumerate(groups, 1)},
            facts={i: f'观察{i}' for group in groups for i in group})

    def test_exhaustive_small_groups_including_cycles_draws_and_ties(self):
        for n in range(5):
            ids = [2, 4, 7, 9][:n]
            edges = list(combinations(ids, 2))
            for votes in product((-1, 0, 1), repeat=len(edges)):
                table = dict(zip(edges, votes))
                got = anchor._rank(ids, lambda x, y: (table[x, y], 0))
                self.assertEqual((got['main'], got['tied'], got['dominant']), full_result(ids, table))
                if len(got['tied']) > 1:
                    # 首轮不是决选回执。原穷举断言仍在上面逐项检验首轮。
                    with self.assertRaises(ValueError):
                        anchor.validate_ranking(dict(members=ids, **got))
                    def directed(x, y):
                        return table[x, y] if x < y else -table[y, x]
                    self.session.ask = lambda *a, **kw: 'B'
                    [final], _ = self.compare([ids], directed)
                    for key in ('duels', 'pairs', 'counts', 'tied', 'possible_pairs', 'dominant'):
                        self.assertEqual(got[key], final[key])
                    self.assertEqual(len(final['runoff']), len(got['tied']) - 1)
                    self.assertIsNone(anchor.validate_ranking(final))
                else:
                    self.assertIsNone(anchor.validate_ranking(dict(members=ids, **got)))

    def test_late_winner_and_no_synthetic_losses(self):
        ids = list(range(1, 101))
        [row], _ = self.compare([ids], lambda x, y: x - y)
        self.assertEqual((row['main'], row['pairs'], row['possible_pairs']), (100, 197, 4950))
        self.assertEqual(row['counts']['100'], [99, 0, 0])
        self.assertEqual(row['counts']['1'], [0, 2, 0])
        self.assertEqual(len(set(self.calls)), len(self.calls))
        self.assertEqual(self.calls, [(a, b, 'rank') for x, y, _ in row['duels'] for a, b in ((x, y), (y, x))])
        self.assertIsNone(anchor.validate_ranking(row))

    def test_draw_can_skip_unrelated_pairs_but_not_possible_tie(self):
        ids = [1, 2, 3, 4, 5]
        def vote(x, y):
            return 0 if {x, y} == {1, 2} else y - x
        row = anchor._rank(ids, lambda x, y: (vote(x, y), vote(y, x)))
        self.assertEqual((row['main'], row['tied'], row['pairs']), (None, [1, 2], 7))
        self.assertEqual(row['counts']['3'], [0, 2, 0])
        for letter, winner in [('A', 1), ('B', 2)]:
            self.session.ask = lambda *a, **kw: letter
            [final], _ = self.compare([ids], vote)
            self.assertEqual(final['main'], winner)
            self.assertEqual(final['duels'], row['duels'])
            self.assertEqual(final['counts'], row['counts'])
            self.assertEqual(final['runoff'], [dict(ids=[1, 2], margin=0.0, choice=letter)])
            self.assertIsNone(anchor.validate_ranking(final))
            for broken in ([], [dict(ids=[2, 1], margin=0.0, choice=letter)],
                           [dict(ids=[1, 2], margin=1.0, choice='B')]):
                with self.assertRaises(ValueError):
                    anchor.validate_ranking(dict(final, runoff=broken))

    def test_freeze_before_supplements_progress_and_handoff(self):
        rows, done = self.compare([[], [1], list(range(2, 22)), [23, 24]], lambda x, y: y - x, True)
        self.assertEqual([r['main'] for r in rows], [None, 1, 2, 23])
        self.assertEqual([phase for _, _, phase in self.calls], ['rank'] * 40 + ['supplement'] * 8)
        fractions = [d / t for stage, d, t, _ in self.progress]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(self.progress[-1][:3], (3, done, done + 7))

    def test_budget_reserves_later_groups_and_never_truncates(self):
        groups = [[1, 2, 3, 4], [5, 6]]
        with patch.object(anchor, '_MAX_PAIRS', 3), self.assertRaises(ValueError):
            self.compare(groups, lambda x, y: y - x)
        self.assertEqual(self.calls, [])
        with patch.object(anchor, '_MAX_PAIRS', 4), self.assertRaises(ValueError):
            self.compare(groups, lambda x, y: 0, True)
        self.assertEqual(len(self.calls), 6)
        self.calls.clear()
        with patch.object(anchor, '_MAX_PAIRS', 4), self.assertRaises(ValueError):
            self.compare(groups, lambda x, y: x - y)
        self.assertEqual(len(self.calls), 4)  # 第二次换人后，补比和后续组已确定超限。
        with patch.object(anchor, '_MAX_PAIRS', 4):
            rows, _ = self.compare(groups, lambda x, y: y - x)
        self.assertEqual([r['pairs'] for r in rows], [3, 1])

    def test_cancel_between_directions(self):
        with self.assertRaises(InterruptedError):
            self.compare([[1, 2]], lambda x, y: self.cancel.set() or 1)
        self.assertEqual(self.calls, [(1, 2, 'rank')])

    def test_replay_rejects_missing_reordered_unneeded_or_forged_evidence(self):
        [row], _ = self.compare([[1, 2, 3, 4, 5]], lambda x, y: x - y)
        duels = row['duels']
        for key in ('pairs', 'possible_pairs', 'duels', 'counts', 'main', 'tied', 'dominant'):
            with self.assertRaises(ValueError):
                anchor.validate_ranking({k: v for k, v in row.items() if k != key})
        for changes in (dict(main=1), dict(tied=[1]), dict(dominant=1), dict(pairs=7.0),
                        dict(possible_pairs=9), dict(counts={**row['counts'], '1': [0, 4, 0]}),
                        dict(duels=duels[::-1]), dict(duels=[[True, 2, -1], *duels[1:]]),
                        dict(duels=[[1, 2, -1.0], *duels[1:]]),
                        dict(duels=duels[:-1], pairs=6), dict(duels=duels + [[1, 3, -1]], pairs=8),
                        dict(duels=[*duels[:-1], duels[0]])):
            with self.assertRaises(ValueError):
                anchor.validate_ranking({**row, **changes})


if __name__ == '__main__':
    unittest.main()
