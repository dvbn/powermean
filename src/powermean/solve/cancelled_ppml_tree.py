"""Grounded retained-curvature bound for the current mixed PPML equation."""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

from powermean.fe.cancel import CancelStructure, segment_sum
from powermean.fe.geometry_sparse import _gamma_high
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray


def _tree_bound(
    edges: csr_matrix, kept: IndexArray, anchor: int, sum_high: float
) -> float:
    """Lower-bound the retained Schur complement by a grounded tree.

    Deleting edges lowers the Laplacian in positive-semidefinite order.
    The retained block of the grounded tree inverse therefore bounds
    the inverse of the Schur complement. Its entries are nonnegative and
    sum along common root paths, so its largest row sum bounds its norm.
    The tree search can use rounded distances. Only its actual edges and
    the outward resistance sums enter the bound.
    """
    groups, levels = edges.shape
    cells = edges.tocoo()
    conductance = np.nextafter(cells.data / sum_high, 0.0)
    if (conductance <= 0.0).any() or not np.isfinite(conductance).all():
        return 0.0
    resistance = np.nextafter(1.0 / conductance, np.inf)
    vertices = groups + levels
    first, second = cells.col, cells.row + levels
    graph = coo_matrix(
        (np.tile(resistance, 2), (np.r_[first, second], np.r_[second, first])),
        shape=(vertices, vertices),
    ).tocsr()
    distance, parent = dijkstra(graph, indices=anchor, return_predecessors=True)
    order = np.argsort(distance, kind="stable")
    children = order[1:]
    parents = parent[children]
    if (
        order[0] != anchor
        or not np.isfinite(distance).all()
        or (parents < 0).any()
        or (distance[parents] >= distance[children]).any()
    ):
        return 0.0
    tree_resistance = np.asarray(graph[parents, children]).ravel()
    if (tree_resistance <= 0.0).any():
        return 0.0
    descendants = np.zeros(vertices, dtype=np.intp)
    descendants[kept] = 1
    for child, prev in zip(children[::-1], parents[::-1], strict=True):
        descendants[prev] += descendants[child]
    row_sum = np.zeros(vertices)
    for child, prev, edge in zip(children, parents, tree_resistance, strict=True):
        term = math.nextafter(int(descendants[child]) * float(edge), math.inf)
        row_sum[child] = math.nextafter(float(row_sum[prev]) + term, math.inf)
    upper = float(row_sum[kept].max(initial=0.0))
    if upper <= 0.0 or not math.isfinite(upper):
        return 0.0
    return math.nextafter(1.0 / upper, 0.0)


def _share_error(
    layout: CancelStructure,
    curvature: FloatArray,
    shares: FloatArray,
    sum_low: float,
    sum_high: float,
) -> float:
    """Enclose the norm of the actual retained action minus the weighted one."""
    mass = segment_sum(layout, curvature)
    mass_lo = np.nextafter(mass / sum_high, 0.0)
    if (mass_lo <= 0.0).any():
        return math.inf
    mass_hi = np.nextafter(mass / sum_low, np.inf)
    group = layout.sorted_codes
    ratio_lo = np.nextafter(curvature / mass_hi[group], 0.0)
    ratio_hi = np.minimum(1.0, np.nextafter(curvature / mass_lo[group], np.inf))
    difference = np.nextafter(
        np.maximum(np.abs(shares - ratio_lo), np.abs(shares - ratio_hi)), np.inf
    )
    # Each group contributes a rank-one discrepancy. Its spectral norm is
    # bounded by the product of the two 1-norms. Ordinary group centering
    # is an orthogonal projection, so the squared norm of the centered
    # indicators is at most the largest retained level size.
    share_sum = np.nextafter(segment_sum(layout, difference) / sum_low, np.inf)
    row_norm = float(np.nextafter(share_sum * mass_hi, np.inf).max())
    largest_level = int(np.bincount(layout.retained_sorted_codes[0]).max())
    return math.nextafter(row_norm * largest_level, math.inf)


def retained_lower(
    layout: CancelStructure,
    curvature: FloatArray,
    shares: FloatArray,
    kept: IndexArray,
    anchor: int,
) -> float:
    """Offer a lower bound for positive current PPML curvature on one block."""
    # Cell and group sums only add nonnegative values from a single group.
    # Disabling subnormal curvature also keeps every positive cell and mass
    # reduction in the normal range used by the relative error bound.
    if (
        layout.n_rows > 2**53
        or not np.isfinite(curvature).all()
        or (curvature < np.finfo(float).tiny).any()
        or not np.isfinite(shares).all()
    ):
        return 0.0
    gamma = _gamma_high(int(layout.counts.max()))
    if not math.isfinite(gamma):
        return 0.0
    sum_low = math.nextafter(1.0 - gamma, 0.0)
    sum_high = math.nextafter(1.0 + gamma, math.inf)
    edges = coo_matrix(
        (curvature, (layout.sorted_codes, layout.retained_sorted_codes[0])),
        shape=(layout.n_groups, layout.block_sizes[0]),
    ).tocsr()
    lower = _tree_bound(edges, kept, anchor, sum_high)
    if lower <= 0.0:
        return 0.0
    error = _share_error(layout, curvature, shares, sum_low, sum_high)
    return math.nextafter(lower - error, -math.inf)
