"""Group adjacent clips on the cleaned timeline. No media or model I/O."""

from collections import deque
from heapq import heappop, heappush

import numpy as np


_VISUAL_SPAN_MS = 12_000


def _ms(seconds):
    return round(float(seconds) * 1000)


def _unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if np.isfinite(norm) and norm > 0 else None


def _describe(rows, *, require_center=True):
    if rows is None:
        return None
    rows = np.asarray(rows)
    if rows.ndim != 2 or not rows.size:
        return None
    first, last = _unit(rows[0]), _unit(rows[-1])
    center = _unit(rows.mean(axis=0, dtype=np.float64))
    if first is None or last is None or (require_center and center is None):
        return None
    return first, last, center


def _validate_centers(centers, count):
    matrix = np.asarray(centers)
    if matrix.shape != (count, 512) or matrix.dtype != np.float32:
        raise ValueError(f"ViCLIP 中心特征应为 ({count}, 512) float32")
    if not np.isfinite(matrix).all():
        raise ValueError("ViCLIP 中心特征包含非有限值")
    # Accumulate in double precision. Reject bad embeddings rather than
    # converting them into apparently valid evidence by normalizing blindly.
    matrix = matrix.astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.allclose(norms, 1., atol=1e-4, rtol=0):
        raise ValueError("ViCLIP 中心特征不是单位向量")
    return matrix / norms


def _sample_distances(rows):
    samples = np.asarray(rows, dtype=np.float64)
    lengths = np.linalg.norm(samples, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or not (lengths > 0).all():
        return None
    samples = samples / lengths
    distances = 1. - samples @ samples.T
    np.fill_diagonal(distances, np.inf)  # Never count a frame as its own neighbor.
    return samples, distances


def _supports_continuity(left, right, edge, threshold):
    """Recheck a weak endpoint pair using only the existing sidecar samples."""
    if not 0 < threshold < 1 or edge < 0:
        return False
    # At most three frames per side. Averaging n independent noisy samples
    # can reduce squared distance by n; don't extrapolate beyond that range.
    budget = 1. - threshold
    if not (2 <= len(left) <= 3 and 2 <= len(right) <= 3):
        return False
    if 1. - edge > min(len(left), len(right)) * budget:
        return False
    a, b = _sample_distances(left), _sample_distances(right)
    if a is None or b is None:
        return False
    x, within_x = a
    y, within_y = b
    # Only the two steps touching the boundary can explain its jump. Allow
    # half a budget for sampling jitter, never the entire threshold again.
    if 1. - edge > max(within_x[-2, -1], within_y[0, 1]) + budget / 2:
        return False
    across = 1. - x @ y.T
    # Subtract the two clips' own scatter before testing for a sustained
    # shift. Each within-clip distance includes noise from two samples.
    scatter_x = within_x[np.isfinite(within_x)].mean()
    scatter_y = within_y[np.isfinite(within_y)].mean()
    if across.mean() > (scatter_x + scatter_y) / 2 + budget:
        return False
    # Require a majority in BOTH directions. A single shared frame on
    # either side must not bridge a cut. Each frame gets at most one extra
    # budget, and only for variation supported by its own nearest neighbor.
    limit_x = budget + np.minimum(budget, within_x.min(axis=1))
    limit_y = budget + np.minimum(budget, within_y.min(axis=1))
    matches = across <= np.minimum(limit_x[:, None], limit_y[None, :])
    return (np.count_nonzero(matches.any(axis=1)) >= 2 and
            np.count_nonzero(matches.any(axis=0)) >= 2)


def _links(cuts, features, seams, cap, threshold, centers, candidate_centers=None, *,
           merge_continuity=False):
    """For each end j, find the earliest start of a mergeable suffix [i, j).

    Adjacent edges must be supported AND every pair of clip centers must match.
    A failing pair excludes the older member and all earlier starts. Keep only
    the local window of centers, not a video-wide pairwise similarity matrix.
    """
    affinity = [-1.0] * len(cuts)
    earliest = list(range(len(cuts)))
    if features is None or len(features) != len(cuts) - 1:
        return affinity, earliest

    window = deque()
    external = centers is not None or candidate_centers is not None
    pairs = []
    previous = previous_rows = None
    remaining = iter(sorted(seams))
    seam = next(remaining, None)
    for i, rows in enumerate(features):
        start, end = cuts[i], cuts[i + 1]
        while seam is not None and seam <= start:
            seam = next(remaining, None)
        current = _describe(rows, require_center=not external)
        edge = None
        if previous and current and previous[1].shape == current[0].shape:
            edge = float(previous[1] @ current[0])
            # Keep the original MobileNet tie-break for mandatory short-clip
            # repair. This average is never used to admit a visual merge.
            if previous[2] is not None and current[2] is not None:
                affinity[i] = (edge + float(previous[2] @ current[2])) / 2
        if edge is None or start in seams:
            window.clear()
        elif window and edge < threshold:
            if (merge_continuity is not True or not 0 < threshold < 1 or
                    previous[2] is None or current[2] is None or
                    not _supports_continuity(previous_rows, rows, edge, threshold)):
                window.clear()
        previous, previous_rows = current, rows
        if current is None or end - start > cap or (seam is not None and seam < end):
            window.clear()
            continue
        while window and end - cuts[window[0][0]] > cap:
            window.popleft()
        if external:
            # Save the suffix allowed by edges/seams/length alone. A nonempty
            # suffix here always includes i-1. Centers can only shorten it.
            if window:
                pairs.append(i)
        else:
            for old, center in reversed(window):
                if not (center @ current[2] >= threshold):
                    while window and window[0][0] <= old:
                        window.popleft()
                    break
        window.append((i, current[2]))
        earliest[i + 1] = window[0][0]
    if not pairs:
        return affinity, earliest

    if candidate_centers is not None:
        indices = sorted(set(pairs).union(i - 1 for i in pairs))
        values = _validate_centers(candidate_centers(indices), len(indices))
        centers = values if len(indices) == len(features) else dict(zip(indices, values))
    elif callable(centers):
        centers = _validate_centers(centers(), len(features))

    # A center mismatch excludes the older row from this and every longer
    # suffix. Carry this bound forward, still checking every pair in the group.
    left = 0
    for i in pairs:
        left = max(left, earliest[i + 1])
        for old in range(i - 1, left - 1, -1):
            # Identical unit rows can dot to just below 1; never use epsilon.
            matches = (np.array_equal(centers[old], centers[i]) if threshold == 1
                       else centers[old] @ centers[i] >= threshold)
            if not matches:
                left = old + 1
                break
        earliest[i + 1] = left
    return affinity, earliest


def _parts(span, upper):
    return (span + upper - 1) // upper


def _anchors(cuts, lower, upper, seams, affinity):
    """Find a feasible subsequence of original cuts, allowing local splits.

    A span d can be filled iff k = ceil(d / upper) pieces fit the minimum.
    Rank paths by retained seams, retained cuts, fewest inserted cuts, then
    lowest affinity at retained cuts (absorb shorts on their more similar side).
    Break ties by keeping boundaries away from the short fragments intact.

    Each reachable start has one heap entry. Its k-piece offer is eligible at
    start + k*lower and expires past start + k*upper. More pieces only worsen
    its rank, so refresh expired offers lazily at the top. No all-pairs graph.
    """
    if all(lower <= b - a <= upper for a, b in zip(cuts, cuts[1:])):
        return range(len(cuts))

    parent = [None] * len(cuts)
    waiting = [(cuts[0] + lower, ((0, 0, 0, 0.0, 0), 0, 1))]
    ready = []
    for j in range(1, len(cuts)):
        end = cuts[j]
        if any(_parts(d, upper) * lower > d for d in (end - cuts[0], cuts[-1] - end)):
            continue  # No legal partition can retain this cut.
        while True:
            while waiting and waiting[0][0] <= end:
                _, offer = heappop(waiting)
                heappush(ready, offer)
            if not ready:
                break
            (s, c, added, match, near), i, count = ready[0]
            needed = _parts(end - cuts[i], upper)
            if needed == count:
                parent[j] = i
                if j == len(cuts) - 1:
                    break
                short = min(end - cuts[j - 1], cuts[j + 1] - end) < lower
                rank = (s - (end in seams), c - 1, added, match + affinity[j], near + short)
                heappush(waiting, (end + lower, (rank, j, 1)))
                break
            heappop(ready)
            rank = (s, c, added + needed - count, match, near)
            heappush(waiting, (cuts[i] + needed * lower, (rank, i, needed)))

    path = [len(cuts) - 1]
    while path[-1]:
        path.append(parent[path[-1]])
    return path[::-1]


def partition(clips, features, minimum, maximum, *, seams=(), threshold=0.93,
              centers=None, candidate_centers=None, merge_continuity=False) -> list[dict]:
    """Return contiguous cleaned-time clips, with 0 meaning no duration limit.

    Repair lengths first, then remove only visually supported cuts. The visual
    span cap never forces a split. Reuse original timestamps at retained cuts.
    Optional centers are a float32 (N, 512) matrix or its zero-argument loader.
    Alternatively candidate_centers(indices) returns just the requested rows
    in order. Both replace group evidence only, never first/last rows.
    With merge_continuity, existing samples can support a weak endpoint pair;
    the group center threshold still applies to every pair.
    """
    if candidate_centers is not None and centers is not None:
        raise ValueError('不能同时指定两组中心特征')
    if centers is not None and not callable(centers):
        centers = _validate_centers(centers, len(clips))
    if not clips:
        return []
    times = [clips[0]['start'], *(clip['end'] for clip in clips)]
    cuts = [_ms(t) for t in times]
    total = cuts[-1] - cuts[0]
    lower = max(1, _ms(minimum))
    if total < lower:
        return [{'idx': 1, 'start': times[0], 'end': times[-1]}]
    # In a conflict the largest legal count minimizes the required peak length.
    upper = _ms(maximum) if maximum > 0 else total
    upper = max(upper, _parts(total, total // lower))
    joins = {_ms(t) for t in seams}
    review = {"merge_continuity": True} if merge_continuity is True else {}
    affinity, earliest = _links(cuts, features, joins, min(upper, _VISUAL_SPAN_MS), threshold,
                                centers, candidate_centers, **review)
    anchors = _anchors(cuts, lower, upper, joins, affinity)

    merged = [0]
    for j in anchors[1:]:
        if len(merged) > 1 and merged[-2] >= earliest[j]:
            merged.pop()
        merged.append(j)

    # Only spans that cannot fit the explicit maximum need new boundaries.
    result = []
    start = times[0]
    for i, j in zip(merged, merged[1:]):
        span = cuts[j] - cuts[i]
        count = _parts(span, upper)
        for k in range(1, count + 1):
            end = times[j] if k == count else (cuts[i] + (span * k + count // 2) // count) / 1000
            result.append({'idx': len(result) + 1, 'start': start, 'end': end})
            start = end
    return result
