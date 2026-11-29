"""A lower spectral bound from the original one-block incidence graph.

This private primitive concerns the exact real ``F' M_C F`` on the supplied
quotient's kept columns, in their original units. It does not certify a rounded
Gram, apply the geometry rank cutoff, or admit a fit. Those require separate
assembly, slope, full-spectrum and original-operator bounds.

The bipartite graph has one vertex per cancelled group and retained level, and
integer edge conductance equal to the cell count. Eliminating group vertices
gives ``F' M_C F``. Ground the existing quotient reference in every component.
A spanning tree has a smaller Laplacian; its Schur complement is also smaller.
The level block of the grounded tree inverse therefore bounds the inverse of
the kept Gram in positive-semidefinite order. Its nonnegative entries are the
resistance of the common part of the two root paths. Its row sum at level v is
``sum_e s_e / count_e`` along that root path, where s_e counts only kept level
descendants. The reciprocal of the maximum level-row sum is a spectral lower
bound. Positive divisions and path sums are rounded outwards.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np

from powermean.fe._cancel_storage import IndexArray
from powermean.fe.admission_incidence import QuotientRank
from powermean.fe.cancel import CancelStructure

_sparse: Any = importlib.import_module("scipy.sparse")


class OneBlockTreeBound(NamedTuple):
    """Outward bound and actual graph sizes, with no dense Gram or factor."""

    retained_min_low: float
    inverse_level_row_high: float
    n_components: int
    n_incidence_edges: int
    n_tree_edges: int


class OneBlockGramRounding(NamedTuple):
    """Spectral error bounds for the two existing retained-Gram assemblies."""

    canonical_norm_high: float
    assembled_norm_high: float
    max_group_rows: int
    max_level_rows: int
    assembled_row_terms_high: int


class OneBlockCrossRounding(NamedTuple):
    """Frobenius error bounds for both original slope/retained Gram blocks."""

    canonical_norm_high: float
    assembled_norm_high: float


class _Counts(NamedTuple):
    """The two CSR traversals of the integer group/level incidence."""

    group_ptr: IndexArray
    group_level: IndexArray
    group_count: IndexArray
    level_ptr: IndexArray
    level_group: IndexArray
    level_count: IndexArray


class _Tree(NamedTuple):
    """A rooted forest on levels first, then cancelled-group vertices."""

    order: list[int]
    parent: IndexArray
    conductance: IndexArray


def _cell_counts(structure: CancelStructure) -> _Counts:
    """Aggregate counts without a within-group clique or dense level block."""
    levels = structure.block_sizes[0]
    graph = _sparse.csr_array(
        (
            np.ones(structure.n_rows, dtype=np.int64),
            (structure.sorted_codes, structure.retained_sorted_codes[0]),
        ),
        shape=(structure.n_groups, levels),
        dtype=np.int64,
    )
    reverse = graph.T.tocsr()
    return _Counts(
        graph.indptr,
        graph.indices,
        graph.data,
        reverse.indptr,
        reverse.indices,
        reverse.data,
    )


def _neighbors(vertex: int, levels: int, counts: _Counts) -> Iterator[tuple[int, int]]:
    """Adjacent vertex and positive exact conductance, in stored CSR order."""
    if vertex < levels:
        ptr, index, data = counts.level_ptr, counts.level_group, counts.level_count
        offset = levels
    else:
        ptr, index, data = counts.group_ptr, counts.group_level, counts.group_count
        vertex -= levels
        offset = 0
    for edge in range(int(ptr[vertex]), int(ptr[vertex + 1])):
        yield int(index[edge]) + offset, int(data[edge])


def _rooted_tree(
    structure: CancelStructure, roots: IndexArray, counts: _Counts
) -> _Tree | None:
    """Check one supplied ground per component while constructing a forest."""
    levels = structure.block_sizes[0]
    vertices = levels + structure.n_groups
    parent = np.full(vertices, -2, dtype=np.intp)
    component = np.full(vertices, -1, dtype=np.intp)
    conductance = np.zeros(vertices, dtype=np.intp)
    parent[roots] = -1
    component[roots] = roots
    order = roots.tolist()
    # Appends are consumed by the same list iterator, in breadth-first order.
    for vertex in order:
        for other, count in _neighbors(vertex, levels, counts):
            if count <= 0:
                return None
            if parent[other] == -2:
                parent[other] = vertex
                component[other] = component[vertex]
                conductance[other] = count
                order.append(other)
            elif component[other] != component[vertex]:
                # Two omitted columns in the same component are not this chart.
                return None
    if len(order) != vertices:
        # A component without a ground leaves an unvisited vertex.
        return None
    return _Tree(order, parent, conductance)


def _inverse_level_row_high(tree: _Tree, levels: int, kept: IndexArray) -> float:
    """Bound the maximum level row sum of the grounded tree inverse."""
    descendants = np.zeros(tree.parent.size, dtype=np.intp)
    descendants[kept] = 1
    for vertex in reversed(tree.order):
        parent = int(tree.parent[vertex])
        if parent >= 0:
            descendants[parent] += descendants[vertex]
    path = np.zeros(tree.parent.size, dtype=np.float64)
    for vertex in tree.order:
        parent = int(tree.parent[vertex])
        size = int(descendants[vertex])
        if parent >= 0 and size:
            # The caller bounds row count by 2**53, so both integers convert
            # exactly. One upward rounding encloses the exact positive quotient.
            edge = math.nextafter(size / int(tree.conductance[vertex]), math.inf)
            path[vertex] = math.nextafter(float(path[parent]) + edge, math.inf)
        elif parent >= 0:
            path[vertex] = path[parent]
    return float(path[:levels].max(initial=0.0))


def one_block_tree_bound(
    structure: CancelStructure, quotient: QuotientRank
) -> OneBlockTreeBound | None:
    """Prove a lower bound on the exact kept one-block Gram, or decline.

    The original quotient coordinates are retained. An unsupported structure,
    empty retained span, invalid reference chart or nonfinite bound returns None;
    it is not a rank or existence decision. Grouping counts concern ordinary
    centering, independently of observation weights used in later equations.
    CSR aggregation and both adjacency arrays use storage linear in rows and
    vertices. Traversal and bound evaluation are linear in their actual edges.
    """
    if len(structure.block_sizes) != 1 or structure.n_rows > 2**53:
        return None
    levels = structure.block_sizes[0]
    kept = np.asarray(quotient.kept, dtype=np.intp)
    if (
        not kept.size
        or quotient.rank != kept.size
        or np.any(kept < 0)
        or np.any(kept >= levels)
        or np.unique(kept).size != kept.size
    ):
        return None
    is_ground = np.ones(levels, dtype=bool)
    is_ground[kept] = False
    roots = np.flatnonzero(is_ground)
    if not roots.size:
        return None
    counts = _cell_counts(structure)
    tree = _rooted_tree(structure, roots, counts)
    if tree is None:
        return None
    upper = _inverse_level_row_high(tree, levels, kept)
    if not (math.isfinite(upper) and upper > 0.0):
        return None
    lower = math.nextafter(1.0 / upper, 0.0)
    if not (math.isfinite(lower) and lower > 0.0):
        return None
    return OneBlockTreeBound(
        lower,
        upper,
        int(roots.size),
        int(counts.group_count.size),
        len(tree.order) - int(roots.size),
    )


def _sum_high(left: float, right: float) -> float:
    """Enclose a sum of nonnegative scalar upper bounds."""
    if left == 0.0 and right == 0.0:
        return 0.0
    return math.nextafter(left + right, math.inf)


def _product_high(left: float, right: float) -> float:
    """Enclose a product of nonnegative scalar upper bounds."""
    if left == 0.0 or right == 0.0:
        return 0.0
    return math.nextafter(left * right, math.inf)


def _gamma_high(terms: int) -> float:
    """Upper endpoint of gamma_terms, or infinity outside the reduction model."""
    if terms < 1 or terms >= 2**50:
        return math.inf
    numerator = math.nextafter(terms * 2.0**-53, math.inf)
    denominator = math.nextafter(1.0 - numerator, 0.0)
    return math.nextafter(numerator / denominator, math.inf)


def _symmetrized_error(error: float, level_rows: int, gamma_two: float) -> float:
    """Include the existing paired-entry average, using a symmetric majorant."""
    original_row_high = 2.0 * level_rows
    return _sum_high(
        error, _product_high(gamma_two, _sum_high(original_row_high, error))
    )


def one_block_gram_rounding(
    structure: CancelStructure,
) -> OneBlockGramRounding | None:
    """Bound both existing floating retained Grams against exact ``F' M_C F``.

    The result encloses the spectral norm of the error of ``geometry_gram`` and
    of an eligible ``assembled_gram``. It does not cover slope blocks or decide
    any rank cutoff. The histogram, group sizes and scalar bounds need linear
    storage and work; no retained-by-retained entries are formed.

    Write P=C N^-1 C', A=F+PF, and u=2^-53. Integer indicator sums are exact.
    The first centering gives U=M F+E1, with |E1|<=gamma_2 A. For the second
    centering, summation, division and subtraction give an error bounded by
    gamma_(c+1) (|U|+P|U|) in a group of size c. Consequently the two centerings
    differ from MF by at most a (F+3PF), where
    a=gamma_2+(1+gamma_2) gamma_(max_group_rows+1).
    The final level reduction has relative bound b=gamma_max_level_rows.
    Its symmetric entrywise majorant has row sums at most
    (1+b) 4 max_level_rows a + 2 b max_level_rows.

    Pair assembly sums terms [i=j]-1/c. Their individual error is at most
    gamma_2 ([i=j]+1/c); at most max_level_rows*max_group_rows terms contribute
    to any entry. The resulting symmetric majorant has row sums at most
    2 max_level_rows (gamma_2+b_pair+gamma_2*b_pair).
    Symmetrization is enclosed separately in both cases. A symmetric majorant
    bounds both induced 1 and infinity norms, hence the spectral norm. The
    gamma guard keeps integer conversions exact and these indicator-only
    operations away from subnormal arithmetic. An inconclusive guard declines.
    """
    if len(structure.block_sizes) != 1 or not structure.n_rows:
        return None
    level_rows = np.bincount(
        structure.retained_sorted_codes[0], minlength=structure.block_sizes[0]
    )
    max_level = int(level_rows.max(initial=0))
    max_group = int(structure.counts.max(initial=0))
    pair_terms = max_level * max_group
    gamma_two = _gamma_high(2)
    group_gamma = _gamma_high(max_group + 1)
    level_gamma = _gamma_high(max_level)
    pair_gamma = _gamma_high(pair_terms)
    if not all(math.isfinite(g) for g in (group_gamma, level_gamma, pair_gamma)):
        return None
    centering = _sum_high(
        gamma_two, _product_high(_sum_high(1.0, gamma_two), group_gamma)
    )
    canonical = _sum_high(
        _product_high(
            _sum_high(1.0, level_gamma), _product_high(4.0 * max_level, centering)
        ),
        _product_high(2.0 * max_level, level_gamma),
    )
    pair_relative = _sum_high(
        gamma_two, _sum_high(pair_gamma, _product_high(gamma_two, pair_gamma))
    )
    assembled = _product_high(2.0 * max_level, pair_relative)
    canonical = _symmetrized_error(canonical, max_level, gamma_two)
    assembled = _symmetrized_error(assembled, max_level, gamma_two)
    if not (math.isfinite(canonical) and math.isfinite(assembled)):
        return None
    return OneBlockGramRounding(canonical, assembled, max_group, max_level, pair_terms)


def one_block_cross_rounding(
    rounding: OneBlockGramRounding,
    slope_norm_high: float,
    cancelled_mean_norm_high: float,
    *,
    n_slopes: int,
    n_levels: int,
) -> OneBlockCrossRounding | None:
    """Bound original slope/retained errors against exact ``X' M_C F``.

    X denotes the design's STORED slope columns. The supplied nonnegative finite
    endpoints bound ||X||_F and ||P_C X||_F, respectively; the latter must not be
    assumed zero merely because the stored columns were centered in floating
    arithmetic. This function neither computes nor authenticates those bounds.

    Put S=F' (I+P_C) |X|, so ||S||_F <= 2 sqrt(max_level_rows) ||X||_F.
    The canonical forward-slope direction F' fl(M_C X) has error <= c1 S,
    c1=gamma_level+(1+gamma_level) gamma_(group+1). Its retained-column
    direction fl(X' fl(M_C F))' has error <= c2 S, where
    c2=gamma_2+(1+gamma_2) gamma_(support+1). Only rows of groups that touch a
    level can contribute nonzero products; support <= level_rows*group_rows.
    Their paired average adds its own rounding allowance.

    The pair-assembled cross block is fl(F' X), not F' M_C X. Its error is
    therefore bounded by sqrt(max_level_rows) times
    (gamma_level ||X||_F + ||P_C X||_F). Its transposed copy has the same entries;
    averaging two identical finite values preserves those values exactly.

    Canonical divisions and dot products can underflow even when the supplied
    Frobenius norm is normal. An additive floor covers each entry's group-mean
    division, contributing level reduction and retained-column dot products,
    then the paired average. Using eta rather than eta/2 rounds that floor
    upwards without representing the unrepresentable half-subnormal unit.
    """
    if not all(
        math.isfinite(value) and value >= 0.0
        for value in (slope_norm_high, cancelled_mean_norm_high)
    ):
        return None
    if not (
        0 < n_slopes < 2**50
        and 0 < n_levels < 2**50
        and rounding.max_group_rows >= 1
        and rounding.max_level_rows >= 1
    ):
        return None
    group = _gamma_high(rounding.max_group_rows + 1)
    level = _gamma_high(rounding.max_level_rows)
    support = _gamma_high(rounding.assembled_row_terms_high + 1)
    two = _gamma_high(2)
    if not all(math.isfinite(value) for value in (group, level, support)):
        return None
    first = _sum_high(level, _product_high(_sum_high(1.0, level), group))
    second = _sum_high(two, _product_high(_sum_high(1.0, two), support))
    average = _product_high(0.5, _sum_high(first, second))
    average = _sum_high(average, _product_high(two, _sum_high(1.0, average)))
    root_level = math.nextafter(math.sqrt(rounding.max_level_rows), math.inf)
    size = _product_high(_product_high(2.0, root_level), slope_norm_high)
    canonical = _product_high(average, size)
    if slope_norm_high > 0.0:
        entries_root = _product_high(
            math.nextafter(math.sqrt(n_slopes), math.inf),
            math.nextafter(math.sqrt(n_levels), math.inf),
        )
        per_entry = _sum_high(
            _product_high(float(rounding.max_level_rows), _sum_high(1.0, level)),
            _product_high(
                float(rounding.assembled_row_terms_high), _sum_high(1.0, support)
            ),
        )
        floor = _product_high(
            _product_high(entries_root, _sum_high(per_entry, 2.0)), 2.0**-1074
        )
        canonical = _sum_high(canonical, floor)
    assembled = _product_high(
        root_level,
        _sum_high(_product_high(level, slope_norm_high), cancelled_mean_norm_high),
    )
    if not (math.isfinite(canonical) and math.isfinite(assembled)):
        return None
    return OneBlockCrossRounding(canonical, assembled)
