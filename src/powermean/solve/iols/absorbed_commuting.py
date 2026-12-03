"""Exact commuting three-block projections in minimum-mass coordinates."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from powermean.solve.iols.absorbed_cells import occupied_pairs


def _components(left, right, nl, nr):
    graph = sparse.csr_matrix(
        (np.ones(len(left), dtype=np.int8), (left, nl + right)),
        shape=(nl + nr, nl + nr),
    )
    _, labels = csgraph.connected_components(graph, directed=False)
    return labels[:nl], labels[nl:]


def _independent(joint, total, left, right):
    limit = np.iinfo(np.int64).max
    if (
        int(joint.max()) * int(total.max()) <= limit
        and int(left.max()) * int(right.max()) <= limit
    ):
        return np.array_equal(joint * total, left * right)
    divisor = np.gcd(total, left)
    u, v = total // divisor, left // divisor
    return bool(
        np.all((right % u == 0) & (joint % v == 0) & (right // u == joint // v))
    )


class CommutingProjection:
    """Allocate every shared projected component equally between its blocks."""

    def __init__(self, counts, joins):
        self.counts = counts
        self.joins = joins

    @classmethod
    def prepare(cls, groups, weight):
        """Prove commutation by integer independence counts within each component."""
        if len(groups) != 3 or not np.all(weight == weight[0]):
            return None
        counts = tuple(np.bincount(g).astype(np.int64, copy=False) for g in groups)
        joins = {}
        for i, j in combinations(range(3), 2):
            nl, nr = len(counts[i]), len(counts[j])
            left, right, joint = occupied_pairs(groups[i], groups[j], nl, nr)
            a, b = _components(left, right, nl, nr)
            totals = np.zeros(a.max() + 1, dtype=np.int64)
            np.add.at(totals, a, counts[i])
            if not _independent(
                joint, totals[a[left]], counts[i][left], counts[j][right]
            ):
                return None
            joins[i, j] = ((a, b), totals)
        (a, b), ab = joins[0, 1]
        (c, d), cd = joins[0, 2]
        ac, bc = _components(a, c, len(ab), len(cd))
        maps = (ac[a], ac[b], bc[d])
        totals = np.zeros(maps[0].max() + 1, dtype=np.int64)
        np.add.at(totals, maps[0], counts[0])
        joins[0, 1, 2] = (maps, totals)
        return cls(counts, joins)

    def coordinates(self, groups, values):
        """Inclusion-exclusion, sharing intersections in the original LSMR gauge.

        Row and level sums use only counts: a common positive weight cancels.
        Accumulate means before multiplying by level counts when sums are extreme.
        """
        amplitude = np.max(np.abs(values), initial=0.0)
        # A power-of-two rescale is exact, and protects all intermediate sums.
        scale = np.ldexp(1.0, np.frexp(amplitude)[1] - 1) if amplitude > 1e280 else 1.0
        v = values if scale == 1 else values / scale
        sums = [np.bincount(g, v) for g in groups]
        parts = [s / c for s, c in zip(sums, self.counts, strict=True)]
        for indices, (maps, totals) in self.joins.items():
            avg = np.bincount(maps[0], sums[indices[0]]) / totals
            fraction = (-0.5 if len(indices) == 2 else 1 / 3) * avg
            for i, mapping in zip(indices, maps, strict=True):
                parts[i] += fraction[mapping]
        return np.concatenate(parts) * scale
