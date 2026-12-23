"""Count-constrained visual clustering on a cleaned timeline. No model I/O."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush, nsmallest
from numbers import Integral

import numpy as np

from .shot_merge import (_VISUAL_SPAN_MS, _anchors, _describe, _ms, _parts,
                         _validate_centers)


@dataclass
class _Piece:
    start: float
    end: float
    edge: float | None  # cosine across the cut immediately BEFORE this piece
    center: np.ndarray | None


def _repair(times, descriptions, centers, lower, maximum):
    """Run the original duration optimizer inside ONE uninterrupted interval."""
    cuts = list(map(_ms, times))
    total = cuts[-1] - cuts[0]
    if total < lower:
        yield _Piece(times[0], times[-1], None, None)
        return
    upper = max(maximum or total, _parts(total, total // lower))
    edges = [None]
    affinity = [-1.] * len(cuts)
    needs_repair = any(not lower <= b - a <= upper for a, b in zip(cuts, cuts[1:]))
    for i, (a, b) in enumerate(zip(descriptions, descriptions[1:]), 1):
        if a is None or b is None:
            edges.append(None)
            continue
        edge = float(a[1] @ b[0])
        edges.append(edge)
        # Even with ViCLIP, the mandatory short-fragment tie-break is MobileNet.
        if needs_repair and a[2] is not None and b[2] is not None:
            affinity[i] = (edge + float(a[2] @ b[2])) / 2
    anchors = _anchors(cuts, lower, upper, set(), affinity)
    for i, j in zip(anchors, anchors[1:]):
        span = cuts[j] - cuts[i]
        count = _parts(span, upper)
        if j == i + 1 and count == 1:
            yield _Piece(times[i], times[j], edges[i], centers[i])
            continue
        # A maximum-length split can cut through a source clip. Carry its
        # center in proportion to overlap; never invent an edge at a new cut.
        start, left, source = times[i], cuts[i], i
        for k in range(1, count + 1):
            right = cuts[i] + (span * k + count // 2) // count
            end = times[j] if k == count else right / 1000
            weighted = None
            missing = False
            while source < j and cuts[source] < right:
                overlap = min(right, cuts[source + 1]) - max(left, cuts[source])
                if centers[source] is None:
                    missing = True
                elif not missing:
                    term = centers[source] * overlap
                    weighted = term if weighted is None else weighted + term
                if cuts[source + 1] > right:
                    break
                source += 1
            mean = None if missing else weighted / (right - left)
            yield _Piece(start, end, edges[i] if k == 1 else None, mean)
            start, left = end, right


def _pieces(clips, features, centers, lower, maximum, seams):
    # A cut removed by _anchors is not a candidate for clustering. Conversely,
    # a removal seam is mandatory even if its entire interval is too short.
    joins = sorted(set(seams))
    pos = 0
    times, descriptions, vectors = [], [], []
    width = None
    for i, clip in enumerate(clips):
        start, end = clip['start'], clip['end']
        if not 0 <= start < end or (times and start < times[-1]):
            raise ValueError('初切时间范围无效或重叠')
        if times and times[-1] != start:
            yield from _repair(times, descriptions, vectors, lower, maximum)
            times, descriptions, vectors = [], [], []
        while pos < len(joins) and joins[pos] <= start:
            pos += 1
        desc = _describe(features[i], require_center=centers is None) if features is not None else None
        if desc is not None:
            if width is not None and desc[0].size != width:
                raise ValueError('初切边缘特征维度不一致')
            width = desc[0].size
        # An input that itself straddles a seam has no trustworthy per-side
        # evidence. Keep both parts, but do not score either as the whole shot.
        if pos < len(joins) and joins[pos] < end:
            desc = None
        while True:
            if not times:
                times.append(start)
            boundary = pos < len(joins) and joins[pos] <= end
            times.append(joins[pos] if boundary else end)
            descriptions.append(desc)
            vectors.append(None if desc is None else (centers[i] if centers is not None else desc[2]))
            if not boundary:
                break
            yield from _repair(times, descriptions, vectors, lower, maximum)
            times, descriptions, vectors = [], [], []
            start = joins[pos]
            pos += 1
            if start == end:
                break
    if times:
        yield from _repair(times, descriptions, vectors, lower, maximum)


def _recover(starts, ends, scores, kept, upper, goal):
    """Unwind greedy traps, e.g. merging the middle two of [3, 2, 2, 3].

    A path to cut j can use any predecessor in the current duration window.
    Keep a monotone deque of ranked paths: fewest groups, then fewest changes
    to the clustering, then weakest retained links. A newer, better path also
    expires later. Hard barriers restart the window. O(n), no count-by-n DP.
    """
    n = len(starts)
    parent = [0] * (n + 1)
    window = deque()
    rank = (0, 0, 0.)
    for i in range(n):
        if scores[i] is None:
            window.clear()
        while window and window[-1][0] >= rank:
            window.pop()
        window.append((rank, i))
        while len(window) > 1 and ends[i] - starts[window[0][1]] > upper:
            window.popleft()
        (count, changes, cost), parent[i + 1] = window[0]
        if i + 1 < n:
            rank = (count + 1, changes + (i + 1 not in kept), cost + (scores[i + 1] or 0.))
    path = set()
    j = n
    while j:
        j = parent[j]
        path.add(j)
    # Every extra original cut is feasible: each atom already meets minimum.
    if len(path) < goal:
        path.update(nsmallest(goal - len(path), kept - path, key=lambda i: (scores[i], i)))
    return sorted(path)


def _cluster(pieces, upper, goal):
    n = len(pieces)
    if goal >= n:
        return range(n)
    starts = [_ms(p.start) for p in pieces]
    ends = [_ms(p.end) for p in pieces]
    average = max(1., sum(b - a for a, b in zip(starts, ends)) / goal)
    soft = max(_VISUAL_SPAN_MS, average)
    prev = list(range(-1, n))
    following = list(range(1, n + 1))
    means = [p.center for p in pieces]
    norms = [float(np.linalg.norm(v)) if v is not None else 0. for v in means]
    scores = [None] * n
    heap = []

    def offer(i, j):
        if i < 0 or j == n or pieces[j].edge is None or means[i] is None or means[j] is None:
            return
        k = following[j]
        span = ends[k - 1] - starts[i]
        if upper and span > upper:
            return
        # Dot of the duration-weighted means equals average cross-group
        # cosine. Blend with centroid cosine to suppress drift through a chain
        # of good edges. At exact cancellation only average linkage exists.
        dot = float(means[i] @ means[j])
        scale = norms[i] * norms[j]
        center = (dot + dot / scale) / 2 if scale > 1e-12 else dot
        edge = pieces[j].edge
        visual = .4 * edge + .6 * center - .12 * abs(edge - center)
        penalty = .025 * span / average + .15 * max(0., span / soft - 1) ** 2
        score = visual - penalty
        scores[j] = score
        heappush(heap, (-score, i, j, k))

    for i in range(n - 1):
        offer(i, i + 1)
    count = n
    while heap and count > goal:
        _, i, j, k = heappop(heap)
        # Both half-open ranges must still exist; no rescoring stale pairs.
        if following[i] != j or following[j] != k:
            continue
        a = ends[j - 1] - starts[i]
        b = ends[k - 1] - starts[j]
        means[i] = (means[i] * a + means[j] * b) / (a + b)
        norms[i] = float(np.linalg.norm(means[i]))
        following[i], following[j], prev[k] = k, -1, i
        count -= 1
        offer(prev[i], i)
        offer(i, k)
    kept = [i for i, j in enumerate(following) if j != -1]
    if count > goal and upper:
        return _recover(starts, ends, scores, set(kept), upper, goal)
    return kept


def merge_to_target(clips, features, minimum, maximum, *, seams=(), target_clips,
                    centers=None) -> list[dict]:
    """Repair duration first; remove adjacent cuts down to the attainable goal.

    Features and optional precomputed ViCLIP rows refer to the original clips.
    Missing evidence blocks visual merges, not mandatory duration correction.
    Only a duration constraint or an internal seam may introduce a new cut.
    """
    if isinstance(target_clips, bool) or not isinstance(target_clips, Integral) or target_clips < 1:
        raise ValueError('目标切片数必须为正整数')
    if features is not None and len(features) != len(clips):
        raise ValueError('视觉特征数量与初切片数不一致')
    if centers is not None:
        centers = _validate_centers(centers, len(clips))
    lower = max(1, _ms(minimum))
    upper = max(1, _ms(maximum)) if maximum > 0 else 0
    pieces = list(_pieces(clips, features, centers, lower, upper, seams))
    kept = _cluster(pieces, upper, int(target_clips))
    return [{'idx': idx, 'start': pieces[i].start, 'end': pieces[j - 1].end}
            for idx, (i, j) in enumerate(zip(kept, [*kept[1:], len(pieces)]), 1)]
