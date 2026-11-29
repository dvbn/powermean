"""Full-coordinate implicit cancelled derivative actions (design03 5.1-5.2)."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple, Protocol, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean.fe._cancel_storage import IndexArray, finite_product, finite_vector
from powermean.fe.cancel import CancelStructure, segment_sum, to_original, to_sorted
from powermean.fe.retained import CenteredDesign
from powermean.inference.correction._inputs import checked_array
from powermean.inference.correction._row_derivatives import (
    BiasRowPrimitives,
    CellRowPrimitives,
)
from powermean.inference.correction.budget import (
    OperatorWorkspacePlan,
)
from powermean.systems.cancelled import CancelledState

# Row pairs handled at once by the within-group forms: a batch buffer only; it
# selects no tolerance, rank, sample or estimator.
PAIR_CHUNK = 1 << 18

# Largest magnitude of an input for which neither the within-group forms nor
# the column loops they replace can overflow: every quantity of either is a sum
# of fewer than 1e90 products of at most seven inputs.
SAFE_SCALE = 1e30

# The regrouped short-group contractions (group sums formed before the pair
# products they replace) are kept on a group only when an a-posteriori bound
# proves each of their per-group values within this relative distance of the
# exact value of the same contraction; any other group is formed per pair, as
# the original kernels form it (_guard_groups).  A guard, not a tolerance of the
# estimator: it decides which arithmetic forms a group, never a result.
REGROUPED_TOLERANCE = 2.0**-30

_UNIT = 2.0**-53
_TINY = float(np.finfo(np.float64).tiny)

IndexInts = NDArray[np.int32] | NDArray[np.int64]


class _CsrBlock(Protocol):
    """Typed view of a deduplicated group-by-level CSR block."""

    data: NDArray[np.float64]
    indptr: IndexInts

    @property
    def T(self) -> _CsrBlock: ...  # noqa: N802

    def sum_duplicates(self) -> None: ...

    def prune(self) -> None: ...

    def copy(self) -> _CsrBlock: ...

    def tocsr(self) -> _CsrBlock: ...

    def toarray(self) -> NDArray[np.float64]: ...

    @overload
    def __matmul__(self, other: _CsrBlock, /) -> _CsrBlock: ...

    @overload
    def __matmul__(self, other: NDArray[np.float64], /) -> NDArray[np.float64]: ...


class _SparseMod(Protocol):
    """Typed view of ``scipy.sparse.csr_array``."""

    def csr_array(
        self,
        arg1: tuple[NDArray[np.float64], IndexInts, IndexInts],
        /,
        *,
        shape: tuple[int, int],
    ) -> _CsrBlock: ...


_sparse = cast("_SparseMod", importlib.import_module("scipy.sparse"))


class _Pairs(NamedTuple):
    """The ordered pairs ``(i, j)`` of sorted rows of some whole groups.

    ``left`` and ``right`` are the rows of each pair, ``left`` nondecreasing.
    By row of the chunk: ``offsets`` is its first pair, ``diagonal`` its pair
    with itself, ``sizes`` the size of its group and ``groups`` that group's
    index in the chunk. ``first`` is the chunk's first sorted row.
    """

    first: int
    left: IndexArray
    right: IndexArray
    offsets: IndexArray
    diagonal: IndexArray
    sizes: IndexArray
    groups: IndexArray


def _chunk_ranges(structure: CancelStructure) -> Iterator[tuple[int, int]]:
    """The whole-group ranges ``[group, stop)`` of :func:`_pair_chunks`, in order."""
    counts = structure.counts
    cumulative = np.cumsum(counts * counts)
    group = 0
    while group < counts.size:
        done = int(cumulative[group - 1]) if group else 0
        stop = int(np.searchsorted(cumulative, done + PAIR_CHUNK, side="right"))
        stop = max(stop, group + 1)
        yield group, stop
        group = stop


def _chunk_pairs(structure: CancelStructure, group: int, stop: int) -> _Pairs:
    """Every ordered pair of rows of the groups ``[group, stop)``."""
    segments, counts = structure.segments, structure.counts
    first, last = int(segments[group]), int(segments[stop])
    codes = structure.sorted_codes[first:last]
    sizes = counts[codes]
    offsets = np.cumsum(sizes) - sizes
    heads = segments[codes]
    rows = np.arange(first, last)
    left = np.repeat(rows, sizes)
    right = np.repeat(heads - offsets, sizes) + np.arange(left.size)
    diagonal = offsets + rows - heads
    return _Pairs(first, left, right, offsets, diagonal, sizes, codes - group)


def _pair_chunks(structure: CancelStructure) -> Iterator[_Pairs]:
    """Every ordered pair of rows of one group, whole groups at a time."""
    for group, stop in _chunk_ranges(structure):
        yield _chunk_pairs(structure, group, stop)


def _centered(
    values: NDArray[np.float64], pairs: _Pairs, *, over_left: bool, over_right: bool
) -> NDArray[np.float64]:
    """Subtract within-group means of pair values over ``i``, over ``j`` or both."""
    rows = pairs.sizes.size
    result = values.copy()
    if over_right:
        local = pairs.left - pairs.first
        row_sums = np.add.reduceat(values, pairs.offsets)
        result -= (row_sums / pairs.sizes)[local]
    if not over_left:
        return result
    other = pairs.right - pairs.first
    sums = np.bincount(other, weights=values, minlength=rows)
    result -= (sums / pairs.sizes)[other]
    if over_right:
        totals = np.bincount(pairs.groups, weights=row_sums)[pairs.groups]
        result += (totals / (pairs.sizes * pairs.sizes))[local]
    return result


def _underflow_observable() -> bool:
    """Whether the caller's NumPy error state makes underflow visible.

    The regrouped contractions form other products than the original per-pair
    kernels, so their underflows (which they detect themselves) would be warnings,
    calls or errors the original does not raise.  With underflow observable
    (anything but NumPy's default ``ignore``) the original kernels run, and the
    caller sees exactly the conditions the original raises.  (The regrouped
    congruence runs only on inputs within :data:`SAFE_SCALE`, where its products
    cannot overflow; the regrouped forms have no such gate, as on the PR head.)
    """
    return bool(np.geterr()["under"] != "ignore")


def _gamma(depth: NDArray[np.float64]) -> NDArray[np.float64]:
    """``gamma_n = n u / (1 - n u)``, the relative error of ``n`` roundings."""
    found: NDArray[np.float64] = depth * _UNIT / (1.0 - depth * _UNIT)
    return found


def _underflows(product: NDArray[np.float64], *factors: ArrayLike) -> NDArray[np.bool_]:
    """Where a product of nonzero factors fell below the normal range (or to 0)."""
    found = np.abs(product) < _TINY
    for factor in factors:
        found &= np.asarray(factor) != 0
    return found


def _any_by_group(
    structure: CancelStructure, flags: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Per cancelled group: whether any of its sorted rows (any column) is flagged."""
    rows = flags if flags.ndim == 1 else flags.any(axis=1)
    found: NDArray[np.bool_] = np.logical_or.reduceat(rows, structure.starts)
    return found


def _bounded(
    value: NDArray[np.float64],
    absolute: NDArray[np.float64],
    depth: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Where a value is proved within :data:`REGROUPED_TOLERANCE` of its exact value.

    ``absolute`` is the computed value of the same expression with every input
    replaced by its magnitude and every subtraction by an addition, ``depth`` the
    most roundings on any path of the expression.  Without underflow the error is
    at most ``gamma_depth`` times the exact absolute expression, which is at most
    twice the computed one; zero when that is zero.
    """
    bound = 2.0 * _gamma(depth) * absolute
    with np.errstate(invalid="ignore"):
        proved = (absolute == 0.0) | (bound <= REGROUPED_TOLERANCE * np.abs(value))
    found: NDArray[np.bool_] = proved & np.isfinite(value) & np.isfinite(bound)
    return found


def _group_rows(structure: CancelStructure, groups: IndexArray) -> IndexArray:
    """The sorted rows of ``groups`` (increasing), in sorted order."""
    starts, counts = structure.starts[groups], structure.counts[groups]
    offsets = np.cumsum(counts) - counts
    found: IndexArray = np.repeat(starts - offsets, counts) + np.arange(counts.sum())
    return found


@dataclass(frozen=True)
class _SubStructure:
    """The fields of a structure that the per-pair kernels read, for some groups."""

    segments: IndexArray
    counts: IndexArray
    sorted_codes: IndexArray
    retained_sorted_codes: tuple[IndexArray, ...]
    block_sizes: tuple[int, ...]

    @property
    def starts(self) -> IndexArray:
        return self.segments[:-1]

    @property
    def n_rows(self) -> int:
        return int(self.segments[-1])


@dataclass(frozen=True)
class _SubDesign:
    """The fields of a centered design that the per-pair kernels read."""

    structure: _SubStructure
    centered_slopes: NDArray[np.float64]
    block_starts: tuple[int, ...]
    n_slopes: int
    n_columns: int


def _sub_design(
    design: CenteredDesign, groups: IndexArray
) -> tuple[CenteredDesign, IndexArray]:
    """The design restricted to whole ``groups`` and their sorted rows.

    Every quantity of the per-pair kernels is formed within one group, so on the
    restriction they form each group's values with the same operations.
    """
    structure = design.structure
    rows = _group_rows(structure, groups)
    counts = structure.counts[groups]
    segments = np.concatenate(([0], np.cumsum(counts))).astype(np.intp)
    sub = _SubStructure(
        segments=segments,
        counts=counts,
        sorted_codes=np.repeat(np.arange(groups.size, dtype=np.intp), counts),
        retained_sorted_codes=tuple(c[rows] for c in structure.retained_sorted_codes),
        block_sizes=structure.block_sizes,
    )
    restricted = _SubDesign(
        structure=sub,
        centered_slopes=design.centered_slopes[rows],
        block_starts=design.block_starts,
        n_slopes=design.n_slopes,
        n_columns=design.n_columns,
    )
    return cast("CenteredDesign", restricted), rows


def _center_rows(
    structure: CancelStructure, values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Subtract unweighted within-group means from sorted 1D or 2D row arrays."""
    counts = structure.counts if values.ndim == 1 else structure.counts[:, None]
    means = np.add.reduceat(values, structure.starts, axis=0) / counts
    return values - means[structure.sorted_codes]


def _form_columns(
    design: CenteredDesign,
    index: IndexArray | None,
) -> tuple[list[IndexArray], IndexArray]:
    """Map retained block codes and slope rows through an optional gather index."""
    structure, k = design.structure, design.n_slopes
    columns = [
        start + codes
        for codes, start in zip(
            structure.retained_sorted_codes, design.block_starts, strict=True
        )
    ]
    slope_rows = np.arange(k, dtype=np.intp)
    if index is not None:
        columns = [index[a] for a in columns]
        slope_rows = index[:k]
    return columns, slope_rows


def _slope_cross_rows(
    structure: CancelStructure,
    matrix: NDArray[np.float64],
    columns: list[IndexArray],
    slope_rows: IndexArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``M_XX`` and within-group centered ``(u_row, l_row)``."""
    n, k = structure.n_rows, int(slope_rows.size)
    slope_square = matrix[np.ix_(slope_rows, slope_rows)]
    if not columns:
        zeros = np.zeros((n, k), dtype=np.float64)
        return slope_square, zeros, zeros
    upper_t = np.ascontiguousarray(matrix[slope_rows].T)
    left_k = np.ascontiguousarray(matrix[:, slope_rows])
    u_row = np.zeros((n, k), dtype=np.float64)
    l_row = np.zeros((n, k), dtype=np.float64)
    for col_idx in columns:
        u_row += upper_t[col_idx]
        l_row += left_k[col_idx]
    return (
        slope_square,
        _center_rows(structure, u_row),
        _center_rows(structure, l_row),
    )


def _level_pair_forms(
    structure: CancelStructure,
    matrix: NDArray[np.float64],
    columns: list[IndexArray],
) -> Iterator[tuple[_Pairs, NDArray[np.float64]]]:
    """Yield chunks of centered retained-level forms ``b_{R,i}' M_{RR} b_{R,j}``."""
    flat = np.ascontiguousarray(matrix).ravel()
    stride = matrix.shape[1]
    row_offsets = [col_idx * stride for col_idx in columns]
    for pairs in _pair_chunks(structure):
        i, j = pairs.left, pairs.right
        levels = np.zeros(i.size, dtype=np.float64)
        for a_off in row_offsets:
            ai = a_off[i]
            for b_col in columns:
                levels += flat[ai + b_col[j]]
        yield pairs, _centered(levels, pairs, over_left=True, over_right=True)


def _pair_forms(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    index: IndexArray | None = None,
) -> Iterator[tuple[_Pairs, NDArray[np.float64]]]:
    """Yield chunks of ``b_i' M b_j`` for rows ``b`` of the centered design.

    The original per-pair kernel (72c77f3), kept for the groups that the
    regrouped contraction cannot prove (:func:`group_forms`).  A row of ``B`` is
    its centered slopes and its retained indicators minus their group means. The
    form is gathered from ``M`` at the levels of the two rows and centered within
    the group over ``j`` in its slope-by-level part, over ``i`` in its
    level-by-slope part and over both in its level-by-level part; no
    row-by-column array is formed. With ``index``, the entry of ``M`` at full
    columns ``(a, b)`` is ``matrix[index[a], index[b]]``.
    """
    structure, k = design.structure, design.n_slopes
    columns = [
        start + codes
        for codes, start in zip(
            structure.retained_sorted_codes, design.block_starts, strict=True
        )
    ]
    slope_rows = np.arange(k)
    if index is not None:
        columns = [index[a] for a in columns]
        slope_rows = index[:k]
    slopes = design.centered_slopes
    upper, left = matrix[slope_rows], matrix[:, slope_rows]
    slope_square = upper[:, slope_rows]

    def chunk_forms(pairs: _Pairs) -> NDArray[np.float64]:
        i, j = pairs.left, pairs.right
        levels = np.zeros(i.size)
        for a in columns:
            for b in columns:
                levels += matrix[a[i], b[j]]
        forms = _centered(levels, pairs, over_left=True, over_right=True)
        if k:
            si, sj = slopes[i], slopes[j]
            forms += np.einsum("ik,kl,il->i", si, slope_square, sj)
            by_level, by_slope = np.zeros(i.size), np.zeros(i.size)
            for a in columns:
                by_level += np.einsum("ik,ki->i", si, upper[:, a[j]])
                by_slope += np.einsum("ik,ik->i", left[a[i]], sj)
            forms += _centered(by_level, pairs, over_left=False, over_right=True)
            forms += _centered(by_slope, pairs, over_left=True, over_right=False)
        return forms

    for pairs in _pair_chunks(structure):
        yield pairs, chunk_forms(pairs)


def _pair_group_forms(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    index: IndexArray | None,
    *,
    full: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The original per-pair ``group_forms`` (72c77f3); ``left`` only if ``full``."""
    n = design.structure.n_rows
    diagonal, right, left = np.empty(n), np.empty(n), np.empty(n)
    for pairs, forms in _pair_forms(design, matrix, index):
        rows = pairs.sizes.size
        chunk = slice(pairs.first, pairs.first + rows)
        diagonal[chunk] = forms[pairs.diagonal]
        right[chunk] = np.add.reduceat(forms * weights[pairs.right], pairs.offsets)
        if full:
            left[chunk] = np.bincount(
                pairs.right - pairs.first,
                weights=forms * weights[pairs.left],
                minlength=rows,
            )
    return diagonal, right, left


def _slope_cross_bounds(
    structure: CancelStructure,
    matrix: NDArray[np.float64],
    columns: list[IndexArray],
    slope_rows: IndexArray,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]
]:
    """The absolute expressions of :func:`_slope_cross_rows`, and subnormal means.

    ``|M_XX|`` and, for ``u_row - mean_g(u_row)``, ``|u|_row + mean_g(|u|_row)``
    (with ``|u|_row`` the sum of the magnitudes it adds), and the same for
    ``l_row``; the flag marks groups whose signed or absolute mean is subnormal.
    """
    n, k = structure.n_rows, int(slope_rows.size)
    slope_square = np.abs(matrix[np.ix_(slope_rows, slope_rows)])
    flags = np.zeros(structure.n_groups, dtype=bool)
    if not columns:
        zeros = np.zeros((n, k), dtype=np.float64)
        return slope_square, zeros, zeros, flags
    upper_t = np.ascontiguousarray(matrix[slope_rows].T)
    left_k = np.ascontiguousarray(matrix[:, slope_rows])
    found: list[NDArray[np.float64]] = []
    counts = structure.counts[:, None]
    for source in (upper_t, left_k):
        signed = np.zeros((n, k), dtype=np.float64)
        absolute = np.zeros((n, k), dtype=np.float64)
        for col_idx in columns:
            signed += source[col_idx]
            absolute += np.abs(source[col_idx])
        for values in (signed, absolute):
            means = np.abs(np.add.reduceat(values, structure.starts, axis=0) / counts)
            flags |= ((means > 0.0) & (means < _TINY)).any(axis=1)
        mean_abs = np.add.reduceat(absolute, structure.starts, axis=0) / counts
        found.append(absolute + mean_abs[structure.sorted_codes])
    return slope_square, found[0], found[1], flags


Triple = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def _slope_forms(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    columns: list[IndexArray],
    slope_rows: IndexArray,
    *,
    full: bool,
) -> tuple[Triple, Triple, NDArray[np.bool_]]:
    """The regrouped slope parts of the forms, their absolute expressions, flags.

    The values are those of PR #45: ``sum_j w_j x_j`` and the weighted centered
    cross rows summed per group before the products with row ``i``.  The flags
    mark groups where a product or mean falls below the normal range.
    """
    structure = design.structure
    codes, starts = structure.sorted_codes, structure.starts
    slopes = design.centered_slopes
    m_xx, tilde_u, tilde_l = _slope_cross_rows(structure, matrix, columns, slope_rows)
    a_xx, abs_u, abs_l, unproved = _slope_cross_bounds(
        structure, matrix, columns, slope_rows
    )
    a_s, a_w = np.abs(slopes), np.abs(weights)[:, None]
    sums: list[NDArray[np.float64]] = []
    sums_abs: list[NDArray[np.float64]] = []
    signed_factors = (slopes, tilde_u, tilde_l) if full else (slopes, tilde_u)
    for factor, factor_abs in zip(signed_factors, (a_s, abs_u, abs_l), strict=False):
        product, product_abs = factor * weights[:, None], factor_abs * a_w
        low = _underflows(product, factor, weights[:, None])
        low |= _underflows(product_abs, factor_abs, a_w)
        unproved |= _any_by_group(structure, low)
        sums.append(np.add.reduceat(product, starts, axis=0))
        sums_abs.append(np.add.reduceat(product_abs, starts, axis=0))
        del product, product_abs, low
    sw, sw_a = sums[0], sums_abs[0]
    unproved |= _matmul_underflows(sw, m_xx) | _matmul_underflows(sw_a, a_xx)
    sw_rows, sw_a_rows = sw[codes], sw_a[codes]

    def contracted(
        first: NDArray[np.float64],
        y: NDArray[np.float64],
        second: NDArray[np.float64],
        rows: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``sum_c first * y + second * rows``, its products range-checked."""
        nonlocal unproved
        one, two = first * y, second * rows
        low = _underflows(one, first, y) | _underflows(two, second, rows)
        unproved |= _any_by_group(structure, low)
        found: NDArray[np.float64] = np.sum(one + two, axis=1)
        return found

    right = contracted(slopes, (sw @ m_xx.T + sums[1])[codes], tilde_l, sw_rows)
    right_abs = contracted(a_s, (sw_a @ a_xx.T + sums_abs[1])[codes], abs_l, sw_a_rows)
    zeros = np.zeros(structure.n_rows, dtype=np.float64)
    if not full:
        return (zeros, right, zeros), (zeros, right_abs, zeros), unproved
    left = contracted(slopes, (sw @ m_xx + sums[2])[codes], tilde_u, sw_rows)
    left_abs = contracted(a_s, (sw_a @ a_xx + sums_abs[2])[codes], abs_u, sw_a_rows)
    unproved |= _any_by_group(structure, _matmul_underflows(a_s, a_xx))
    none = np.zeros_like(slopes)
    diagonal = contracted(slopes, slopes @ m_xx.T + tilde_u + tilde_l, none, none)
    diagonal_abs = contracted(a_s, a_s @ a_xx.T + abs_u + abs_l, none, none)
    return (diagonal, right, left), (diagonal_abs, right_abs, left_abs), unproved


def _level_forms(
    structure: CancelStructure,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    columns: list[IndexArray],
    values: Triple,
    *,
    full: bool,
) -> tuple[Triple, NDArray[np.bool_]]:
    """Add the per-pair level part to ``values``; its absolute sums and flags.

    The flags mark rows whose weighted level products fall below the normal range.
    """
    diagonal, right, left = values
    n = structure.n_rows
    level_abs = (np.zeros(n), np.zeros(n), np.zeros(n))
    flagged = np.zeros(n, dtype=bool)
    for pairs, forms in _level_pair_forms(structure, matrix, columns):
        rows = pairs.sizes.size
        chunk = slice(pairs.first, pairs.first + rows)
        diagonal[chunk] += forms[pairs.diagonal]
        level_abs[0][chunk] = np.abs(forms[pairs.diagonal])
        w_right = weights[pairs.right]
        product = forms * w_right
        right[chunk] += np.add.reduceat(product, pairs.offsets)
        level_abs[1][chunk] = np.add.reduceat(np.abs(product), pairs.offsets)
        low = _underflows(product, forms, w_right)
        flagged[chunk] |= np.logical_or.reduceat(low, pairs.offsets)
        if full:
            w_left = weights[pairs.left]
            product = forms * w_left
            local = pairs.right - pairs.first
            left[chunk] += np.bincount(local, weights=product, minlength=rows)
            level_abs[2][chunk] = np.bincount(
                local, weights=np.abs(product), minlength=rows
            )
            low = _underflows(product, forms, w_left)
            flagged[chunk] |= np.bincount(local, weights=low, minlength=rows) > 0
    return level_abs, flagged


def _regrouped_forms(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    index: IndexArray | None,
    *,
    full: bool,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]
]:
    """The regrouped forms (PR #45) and the groups they do not prove.

    The values are the regrouped contraction: slope sums ``sum_j w_j x_j`` and
    centered cross rows formed per group, the level part per pair.  Beside each
    row's value, the absolute expression of the same computation (the slope part
    and the weighted level-part sum) bounds its error (:func:`_bounded`); a row
    whose slope part is exactly zero adds zero to the per-pair level forms, the
    operations of the original kernel.  A group is unproved when a row's bound
    exceeds :data:`REGROUPED_TOLERANCE` of its value, or when a product or mean of
    the contraction falls below the normal range (lost lower-range terms).
    Without slopes nothing is regrouped and every group is the original's.
    """
    structure = design.structure
    n = structure.n_rows
    columns, slope_rows = _form_columns(design, index)
    k = int(slope_rows.size)
    unproved = np.zeros(structure.n_groups, dtype=bool)
    zeros = np.zeros(n, dtype=np.float64)
    if k:
        values, slope_abs, unproved = _slope_forms(
            design, matrix, weights, columns, slope_rows, full=full
        )
    else:
        values = (zeros.copy(), zeros.copy(), zeros.copy())
        slope_abs = (zeros, zeros, zeros)
    level_abs: Triple = (zeros, zeros, zeros)
    if columns:
        level_abs, flagged = _level_forms(
            structure, matrix, weights, columns, values, full=full
        )
        if k:
            unproved |= _any_by_group(structure, flagged)
    if k:
        depth = np.asarray(
            len(columns)
            + 2.0 * structure.counts[structure.sorted_codes]
            + 3.0 * k
            + 8.0,
            dtype=np.float64,
        )
        for which in (0, 1, 2) if full else (1,):
            proved = (slope_abs[which] == 0.0) | _bounded(
                values[which], slope_abs[which] + level_abs[which], depth
            )
            unproved |= _any_by_group(structure, ~proved)
    return values[0], values[1], values[2], unproved


def _matmul_underflows(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Per row of ``left``: whether some product with ``right`` can be subnormal.

    Every product in ``left @ right`` of nonzero factors is at least the smallest
    nonzero magnitude of the row times that of ``right``.
    """
    with np.errstate(invalid="ignore"):
        row_min = np.where(left != 0.0, np.abs(left), np.inf).min(
            axis=1, initial=np.inf
        )
        nonzero = np.abs(right[right != 0.0])
        right_min = float(nonzero.min()) if nonzero.size else np.inf
        found: NDArray[np.bool_] = row_min * right_min < 2.0 * _TINY
    return found


def group_forms(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    index: IndexArray | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Within-group forms of a full-coordinate matrix ``M``, by sorted row ``i``.

    Returns ``b_i' M b_i``, ``sum_j (b_i' M b_j) w_j`` and
    ``sum_j w_j (b_j' M b_i)``, the sums over the rows ``j`` of the group of
    ``i`` and ``b`` the rows of the centered design. These are the row sums that
    a loop over the columns of ``M`` accumulates from design products, formed
    here from the entries of ``M`` that each group touches. With ``index``,
    ``M[a, b]`` is ``matrix[index[a], index[b]]``
    (:meth:`~powermean.fe.geometry_design.NumericalGeometry.gathered`).

    A group's values are the regrouped contraction when it is proved within
    :data:`REGROUPED_TOLERANCE` of its exact value, and otherwise the original
    per-pair contraction (:func:`_regrouped_forms`).  When the caller can observe
    underflow (:func:`_underflow_observable`), every group takes the original.
    """
    if _underflow_observable():
        return _pair_group_forms(design, matrix, weights, index, full=True)
    diagonal, right, left, unproved = _regrouped_forms(
        design, matrix, weights, index, full=True
    )
    if unproved.any():
        sub, rows = _sub_design(design, np.flatnonzero(unproved))
        exact = _pair_group_forms(sub, matrix, weights[rows], index, full=True)
        diagonal[rows], right[rows], left[rows] = exact
    return diagonal, right, left


def group_right_form(
    design: CenteredDesign,
    matrix: NDArray[np.float64],
    weights: NDArray[np.float64],
    index: IndexArray | None = None,
) -> NDArray[np.float64]:
    """Compute only the right-weighted part of ``group_forms``."""
    if _underflow_observable():
        return _pair_group_forms(design, matrix, weights, index, full=False)[1]
    _, right, _, unproved = _regrouped_forms(design, matrix, weights, index, full=False)
    if unproved.any():
        sub, rows = _sub_design(design, np.flatnonzero(unproved))
        right[rows] = _pair_group_forms(sub, matrix, weights[rows], index, full=False)[
            1
        ]
    return right


def _scatter(
    design: CenteredDesign,
    values: NDArray[np.float64],
    pairs: _Pairs,
    out: NDArray[np.float64],
) -> None:
    """Add ``sum_pairs values_ij b_i b_j'`` to ``out``, the transpose of gathering."""
    structure, k = design.structure, design.n_slopes
    i, j = pairs.left, pairs.right
    blocks = list(
        zip(
            design.block_starts,
            structure.block_sizes,
            structure.retained_sorted_codes,
            strict=True,
        )
    )
    both = _centered(values, pairs, over_left=True, over_right=True)
    for a_start, a_size, a_codes in blocks:
        for b_start, b_size, b_codes in blocks:
            cells = a_codes[i] * b_size + b_codes[j]
            block = np.bincount(cells, weights=both, minlength=a_size * b_size)
            out[a_start : a_start + a_size, b_start : b_start + b_size] += (
                block.reshape(a_size, b_size)
            )
    if not k:
        return
    slopes = design.centered_slopes
    si, sj = slopes[i], slopes[j]
    out[:k, :k] += (si * values[:, None]).T @ sj
    over_j = _centered(values, pairs, over_left=False, over_right=True)
    over_i = _centered(values, pairs, over_left=True, over_right=False)
    for start, size, codes in blocks:
        span = slice(start, start + size)
        for column in range(k):
            out[column, span] += np.bincount(
                codes[j], weights=si[:, column] * over_j, minlength=size
            )
            out[span, column] += np.bincount(
                codes[i], weights=sj[:, column] * over_i, minlength=size
            )


def _csr_group_blocks(
    structure: CancelStructure, centered: NDArray[np.float64]
) -> list[_CsrBlock]:
    """Build deduplicated ``(G, L_b)`` CSR group-by-level sum matrices."""
    use_i32 = max(structure.n_rows, *structure.block_sizes) < (1 << 31) - 1
    base_indptr: IndexInts = (
        structure.segments.astype(np.int32, copy=False)
        if use_i32
        else structure.segments.astype(np.int64, copy=False)
    )
    blocks: list[_CsrBlock] = []
    for size, codes in zip(
        structure.block_sizes, structure.retained_sorted_codes, strict=True
    ):
        idx: IndexInts = (
            codes.astype(np.int32, copy=True)
            if use_i32
            else codes.astype(np.int64, copy=True)
        )
        mat = _sparse.csr_array(
            (centered.copy(), idx, base_indptr.copy()),
            shape=(structure.n_groups, size),
        )
        mat.sum_duplicates()
        blocks.append(mat)
    return blocks


@dataclass(frozen=True)
class _GroupScores:
    """One side ``u`` of ``sum_g u_g v_g'``: ``B_g' u_g`` by group, and its proof.

    ``slopes`` is ``sum_i u_i x_i`` by group; ``levels`` the CSR blocks of
    ``sum_{i at a} (u_i - mean_g u)``; ``unproved`` the groups whose scores are not
    proved within :data:`REGROUPED_TOLERANCE` (or lost lower-range terms);
    ``smallest`` the smallest nonzero score magnitude of each group.
    """

    slopes: NDArray[np.float64]
    levels: list[_CsrBlock]
    unproved: NDArray[np.bool_]
    smallest: NDArray[np.float64]


def _group_scores(design: CenteredDesign, values: NDArray[np.float64]) -> _GroupScores:
    """The regrouped scores of one side, with their absolute expressions checked.

    A level holding every row of its group has the exact score zero (the
    centered values of a group sum to zero) and is set to it.  Every other score
    is proved by :func:`_bounded` with ``n_g + 1`` roundings for a slope sum and
    ``2 n_g + 2`` for a centered level sum.
    """
    structure, k = design.structure, design.n_slopes
    starts, codes, counts = structure.starts, structure.sorted_codes, structure.counts
    magnitude = np.abs(values)
    slopes = design.centered_slopes
    products = values[:, None] * slopes
    low = _underflows(products, values[:, None], slopes)
    unproved = _any_by_group(structure, low)
    del low
    psi = (
        np.add.reduceat(products, starts, axis=0)
        if k
        else np.zeros((structure.n_groups, 0), dtype=np.float64)
    )
    del products
    psi_abs = (
        np.add.reduceat(magnitude[:, None] * np.abs(slopes), starts, axis=0)
        if k
        else psi
    )
    slope_depth = np.asarray(counts + 1.0, dtype=np.float64)[:, None]
    unproved |= ~_bounded(psi, psi_abs, slope_depth).all(axis=1)
    smallest = np.where(psi != 0.0, np.abs(psi), np.inf).min(axis=1, initial=np.inf)
    levels: list[_CsrBlock] = []
    if structure.block_sizes:
        means = np.add.reduceat(values, starts) / counts
        means_abs = np.add.reduceat(magnitude, starts) / counts
        for mean in (np.abs(means), means_abs):
            unproved |= (mean > 0.0) & (mean < _TINY)
        centered = values - means[codes]
        centered_abs = magnitude + means_abs[codes]
        signed = _csr_group_blocks(structure, centered)
        absolute = _csr_group_blocks(structure, centered_abs)
        held = _csr_group_blocks(structure, np.ones(structure.n_rows))
        level_depth = np.asarray(2.0 * counts + 2.0, dtype=np.float64)
        for scores, scores_abs, count in zip(signed, absolute, held, strict=True):
            group = np.repeat(
                np.arange(structure.n_groups),
                np.diff(scores.indptr),
            )
            whole = count.data == counts[group]
            scores.data[whole] = 0.0
            scores_abs.data[whole] = 0.0
            data = scores.data
            proved = _bounded(data, scores_abs.data, level_depth[group])
            unproved[group[~proved]] = True
            nonzero = data != 0.0
            np.minimum.at(smallest, group[nonzero], np.abs(data[nonzero]))
            scores.prune()
            levels.append(scores)
    return _GroupScores(psi, levels, unproved, smallest)


def _without(scores: _GroupScores, groups: NDArray[np.bool_]) -> _GroupScores:
    """``scores`` with the given groups' scores replaced by exact zeros."""
    slopes = scores.slopes.copy()
    slopes[groups] = 0.0
    levels: list[_CsrBlock] = []
    for block in scores.levels:
        kept = block.copy()
        rows = np.repeat(np.arange(groups.size), np.diff(kept.indptr))
        kept.data[groups[rows]] = 0.0
        kept.prune()
        levels.append(kept)
    return _GroupScores(slopes, levels, scores.unproved, scores.smallest)


def _fast_group_congruence(
    design: CenteredDesign,
    left: NDArray[np.float64],
    right: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """``B' (sum_g u_g v_g') B`` over the proved groups, and the unproved groups.

    Each proved group adds ``s_u s_v'`` from its regrouped scores, each within
    :data:`REGROUPED_TOLERANCE` of exact, so each of its entries within
    ``3 * REGROUPED_TOLERANCE`` relative of the exact ``(B_g'u_g)(B_g'v_g)'``
    entry, before the sums over groups that the original kernel forms too.
    """
    structure, k, p = design.structure, design.n_slopes, design.n_columns
    same = left is right
    side_u = _group_scores(design, left)
    side_v = side_u if same else _group_scores(design, right)
    with np.errstate(over="ignore", invalid="ignore"):
        tiny = side_u.smallest * side_v.smallest < 2.0 * _TINY
    unproved = side_u.unproved | side_v.unproved | tiny
    if unproved.any():
        side_u = _without(side_u, unproved)
        side_v = side_u if same else _without(side_v, unproved)
    out = np.zeros((p, p), dtype=np.float64)
    psi_u, psi_v = side_u.slopes, side_v.slopes
    if k:
        out[:k, :k] = psi_u.T @ psi_v
    meta = list(zip(design.block_starts, structure.block_sizes, strict=True))
    for (start, size), u_block, v_block in zip(
        meta, side_u.levels, side_v.levels, strict=True
    ):
        if k:
            span = slice(start, start + size)
            out[span, :k] = u_block.T @ psi_v
            out[:k, span] = (v_block.T @ psi_u).T
    for a_idx, (a_start, a_size) in enumerate(meta):
        u_t = side_u.levels[a_idx].T.tocsr()
        first_b = a_idx if same else 0
        for b_idx in range(first_b, len(meta)):
            b_start, b_size = meta[b_idx]
            prod = (u_t @ side_v.levels[b_idx]).toarray()
            out[a_start : a_start + a_size, b_start : b_start + b_size] = prod
            if same and a_idx != b_idx:
                out[b_start : b_start + b_size, a_start : a_start + a_size] = prod.T
            del prod
    return out, unproved


def _add_cells(
    acc: NDArray[np.float64],
    wanted: NDArray[np.intp],
    cells: NDArray[np.intp],
    weights: NDArray[np.float64],
) -> None:
    """Add to ``acc`` (aligned with the sorted ``wanted``) the chunk's cell sums.

    Each sum adds its cell's weights in input order from zero, as ``np.bincount``
    over the whole chunk does for that cell: the base's sum, restricted to cells.
    """
    keep = np.isin(cells, wanted)
    if not keep.any():
        return
    found, inverse = np.unique(cells[keep], return_inverse=True)
    sums = np.bincount(inverse, weights=weights[keep], minlength=found.size)
    acc[np.searchsorted(wanted, found)] += sums


def _restricted_fits(design: CenteredDesign, unproved: NDArray[np.bool_]) -> bool:
    """Whether :func:`_base_entries` needs no more memory than the original kernel.

    It holds 16 bytes per entry reached by an unproved group (the entry and its
    accumulator); the original kernel holds a dense level-by-level block of 8
    bytes per cell for its largest pair of retained blocks in every chunk.  Beside
    these, both hold one chunk of pairs at a time.
    """
    structure, k = design.structure, design.n_slopes
    rows = _group_rows(structure, np.flatnonzero(unproved))
    reached = [np.unique(codes[rows]).size for codes in structure.retained_sorted_codes]
    entries = sum(a * b for a in reached for b in reached) + 2 * k * sum(reached)
    sizes = structure.block_sizes
    block = max((a * b for a in sizes for b in sizes), default=0)
    return 16 * entries <= 8 * block


def _base_entries(
    design: CenteredDesign,
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    unproved: NDArray[np.bool_],
    out: NDArray[np.float64],
) -> None:
    """Overwrite every entry an unproved group feeds with the base kernel's value.

    The original per-pair kernel (72c77f3) sums each entry chunk by chunk over the
    pairs of every group: in each chunk the cell sum of its pairs in pair order
    (``np.bincount``), the slope square by one product of the chunk's arrays, and
    these chunk sums added to a zero entry in chunk order.  Here the same chunks,
    terms and orders are formed, restricted to the entries that some pair of an
    unproved group reaches, so that on those entries ``out`` is the base's value bit
    for bit; every other entry keeps the regrouped value.  Level entries need the
    chunks holding a group with a row at one of their levels; the slope square,
    reached by every group with slopes, needs every chunk.  The work is that of the
    base on those chunks and its memory one chunk of pairs at a time: no row-by-
    column or level-by-level array is formed.
    """
    structure, k, p = design.structure, design.n_slopes, out.shape[1]
    blocks = list(
        zip(design.block_starts, structure.retained_sorted_codes, strict=True)
    )
    slopes = design.centered_slopes
    rows = _group_rows(structure, np.flatnonzero(unproved))
    wanted_parts: list[NDArray[np.intp]] = []
    reached: list[NDArray[np.bool_]] = []
    for start, codes in blocks:
        levels = np.unique(codes[rows])
        reached.append(np.isin(codes, levels))
        for other, other_codes in blocks:
            other_levels = np.unique(other_codes[rows])
            wanted_parts.append(
                (
                    (start + levels)[:, None] * p + (other + other_levels)[None, :]
                ).ravel()
            )
        if k:
            grid = np.arange(k)
            wanted_parts.append((grid[:, None] * p + (start + levels)[None, :]).ravel())
            wanted_parts.append(((start + levels)[:, None] * p + grid[None, :]).ravel())
    # A superset of the reached cells (every level pair of the unproved groups):
    # an extra cell is formed as the base forms it, so it equals the base's too.
    wanted = (
        np.unique(np.concatenate(wanted_parts))
        if wanted_parts
        else np.empty(0, np.intp)
    )
    acc = np.zeros(wanted.size, dtype=np.float64)
    square = np.zeros((k, k), dtype=np.float64)
    touched = np.logical_or.reduce(reached) if reached else np.zeros(0, dtype=bool)
    relevant = (
        np.logical_or.reduceat(touched, structure.starts) if touched.size else touched
    )
    for group, stop in _chunk_ranges(structure):
        if not k and not relevant[group:stop].any():
            continue
        pairs = _chunk_pairs(structure, group, stop)
        values = left[pairs.left] * right[pairs.right]
        i, j = pairs.left, pairs.right
        # The whole chunk's terms, as the base forms them (its centering, its
        # products and their floating-point conditions); only then are the pairs
        # reaching a wanted cell selected, in pair order, before any cell id.
        both = _centered(values, pairs, over_left=True, over_right=True)
        for (a_start, a_codes), a_in in zip(blocks, reached, strict=True):
            left_in = a_in[i]
            for (b_start, b_codes), b_in in zip(blocks, reached, strict=True):
                keep = np.flatnonzero(left_in & b_in[j])
                cells = (a_start + a_codes[i[keep]]) * p + (b_start + b_codes[j[keep]])
                _add_cells(acc, wanted, cells, both[keep])
        if not k:
            continue
        si, sj = slopes[i], slopes[j]
        square += (si * values[:, None]).T @ sj
        over_j = _centered(values, pairs, over_left=False, over_right=True)
        over_i = _centered(values, pairs, over_left=True, over_right=False)
        for (start, codes), in_block in zip(blocks, reached, strict=True):
            by_j = np.flatnonzero(in_block[j])
            by_i = np.flatnonzero(in_block[i])
            for column in range(k):
                terms_j = si[:, column] * over_j
                terms_i = sj[:, column] * over_i
                _add_cells(
                    acc, wanted, column * p + start + codes[j[by_j]], terms_j[by_j]
                )
                _add_cells(
                    acc, wanted, (start + codes[i[by_i]]) * p + column, terms_i[by_i]
                )
    flat = out.reshape(-1)
    flat[wanted] = acc
    if k:
        out[:k, :k] = square


def group_congruence(
    design: CenteredDesign,
    diagonal: NDArray[np.float64] | None,
    left: NDArray[np.float64],
    right: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``B' (diag(a) + sum_g u_g v_g') B`` as a full p by p matrix.

    ``a`` is ``diagonal`` (absent for zero), ``u`` and ``v`` are ``left`` and
    ``right`` in sorted rows, and ``u_g v_g'`` couples the rows of one group.
    The matrix is what a loop over unit columns assembles from design products
    and group sums; here each group adds its entries at the levels it touches.
    Without ``a``, an entry fed only by groups proved by
    :func:`_fast_group_congruence` is their regrouped sum (within the proof's bound);
    an entry that any unproved group feeds is the original kernel's value, bit for
    bit: those entries alone (:func:`_base_entries`) when that needs no more memory
    than the original kernel (:func:`_restricted_fits`), else the whole matrix by the
    original kernel.
    """
    structure = design.structure
    if (
        diagonal is None
        and structure.n_rows > 0
        and not _underflow_observable()
        and all(
            arr.size == 0 or float(np.abs(arr).max()) <= SAFE_SCALE
            for arr in (left, right, design.centered_slopes)
        )
    ):
        out, unproved = _fast_group_congruence(design, left, right)
        if not unproved.any():
            return out
        if _restricted_fits(design, unproved):
            _base_entries(design, left, right, unproved, out)
            return out
        # Too many entries are fed by unproved groups (a balanced design, say):
        # the original kernel forms the whole matrix, in its own time and memory.
        out.fill(0.0)
        for pairs in _pair_chunks(structure):
            _scatter(design, left[pairs.left] * right[pairs.right], pairs, out)
        return out
    p = design.n_columns
    out = np.zeros((p, p))
    for pairs in _pair_chunks(structure):
        values = left[pairs.left] * right[pairs.right]
        if diagonal is not None:
            rows = slice(pairs.first, pairs.first + pairs.sizes.size)
            values[pairs.diagonal] += diagonal[rows]
        _scatter(design, values, pairs, out)
    return out


def _second_zeta_sorted(
    state: CancelledState,
    primitives: BiasRowPrimitives,
    du_sorted: NDArray[np.float64],
    dv_sorted: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute uncentered sorted row curvature terms ``zeta_i(du, dv)``."""
    structure = state.design.structure
    du_sorted = checked_array(du_sorted, (structure.n_rows,), "du_sorted")
    dv_sorted = checked_array(dv_sorted, (structure.n_rows,), "dv_sorted")
    codes = structure.sorted_codes
    k_vec = state.k
    with np.errstate(over="raise", invalid="raise"):
        s_ku = segment_sum(structure, finite_product(k_vec * du_sorted))
        s_kv = segment_sum(structure, finite_product(k_vec * dv_sorted))
        coupled = finite_product(dv_sorted * s_ku[codes] + du_sorted * s_kv[codes])
        direct = finite_product(-primitives.k_dot * du_sorted * dv_sorted)
        return finite_product(direct + primitives.eta_weights * coupled)


@dataclass(frozen=True, slots=True)
class CancelledBiasState:
    """Fresh-point second-derivative and cell operator in cancelled coordinates."""

    state: CancelledState
    primitives: BiasRowPrimitives
    _cell: CellRowPrimitives | None
    workspace_plan: OperatorWorkspacePlan

    @property
    def cell_primitives(self) -> CellRowPrimitives:
        """Cell data exist only after an explicit cell-capable evaluation."""
        if self._cell is None:
            raise ValueError(
                "cell primitives were not requested; evaluate with cell=True"
            )
        return self._cell

    @property
    def design(self) -> CenteredDesign:
        """Underlying group-centered design ``B = M_C[X, F_R]``."""
        return self.state.design

    @property
    def group_cancel_scale(self) -> NDArray[np.float64]:
        """Unweighted cancellation scale ``A_hat_g = n_g^-1 sum_{i in g} Z_i/m_i``."""
        return self.cell_primitives.group_cancel_scale

    @property
    def fitted_mean_original(self) -> NDArray[np.float64]:
        """After-cancellation fitted mean ``M_hat_i = A_hat_{g(i)} m_hat_i``."""
        return to_original(self.design.structure, self.cell_primitives.fitted_mean)

    @property
    def cell_residual_original(self) -> NDArray[np.float64]:
        """After-cancellation cell residual ``e_hat_i = Z_i - M_hat_i``."""
        return to_original(self.design.structure, self.cell_primitives.cell_residual)

    def pi_centered_sorted(self, values: ArrayLike) -> NDArray[np.float64]:
        """Compute ``u_i' v = (B_i - Bbar_g)' v`` in sorted group order."""
        structure = self.design.structure
        image = self.design.matvec_sorted(values)
        with np.errstate(over="raise", invalid="raise"):
            means = segment_sum(structure, finite_product(self.state.pi * image))
            return finite_product(image - means[structure.sorted_codes])

    def group_adjoint_linear_weights(self, adjoint: ArrayLike) -> NDArray[np.float64]:
        """Compute sorted linear adjoint weights ``gamma_g(w)_i = -k_i * w_hat_i``."""
        w_hat = self.pi_centered_sorted(adjoint)
        with np.errstate(over="raise", invalid="raise"):
            return finite_product(-self.state.k * w_hat)

    def second_derivative_sorted(
        self, du_sorted: NDArray[np.float64], dv_sorted: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate ``D^2 rho[du, dv]`` in sorted group order."""
        structure = self.design.structure
        zeta = _second_zeta_sorted(self.state, self.primitives, du_sorted, dv_sorted)
        with np.errstate(over="raise", invalid="raise"):
            zeta_sums = segment_sum(structure, zeta)
            return finite_product(
                zeta - self.state.pi * zeta_sums[structure.sorted_codes]
            )

    def second_derivative_vec(
        self, left: ArrayLike, right: ArrayLike
    ) -> NDArray[np.float64]:
        """Evaluate ``D^2 S(theta)[left, right]`` in full column coordinates."""
        du = self.design.matvec_sorted(left)
        dv = self.design.matvec_sorted(right)
        return self.design.rmatvec_sorted(self.second_derivative_sorted(du, dv))

    def group_second_derivative_form(
        self, adjoint: ArrayLike, left: ArrayLike, right: ArrayLike
    ) -> NDArray[np.float64]:
        """Evaluate ``w' D^2 psi_g(theta)[u, v]`` for each cancelled group ``g``."""
        w_hat = self.pi_centered_sorted(adjoint)
        du = self.design.matvec_sorted(left)
        dv = self.design.matvec_sorted(right)
        zeta = _second_zeta_sorted(self.state, self.primitives, du, dv)
        with np.errstate(over="raise", invalid="raise"):
            return segment_sum(self.design.structure, finite_product(w_hat * zeta))

    def cell_score_dot(self, values: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``f_i(theta)' v = lambda_i u_i' v`` in original row order."""
        u_dot_v = self.pi_centered_sorted(values)
        with np.errstate(over="raise", invalid="raise"):
            scores_sorted = finite_product(
                self.cell_primitives.lambda_weights * u_dot_v
            )
        return to_original(self.design.structure, scores_sorted)

    def cell_score_rmatvec(self, row_weights: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``sum_i row_weights_i f_i(theta)`` without an ``n x p`` matrix."""
        s = self.design.structure
        alpha = to_sorted(s, finite_vector(row_weights, s.n_rows, "row_weights"))
        with np.errstate(over="raise", invalid="raise"):
            mu = finite_product(self.cell_primitives.lambda_weights * alpha)
            mu_sums = segment_sum(s, mu)
            centered = finite_product(mu - self.state.pi * mu_sums[s.sorted_codes])
        return self.design.rmatvec_sorted(centered)

    def cell_derivative_vec(
        self, row_weights: ArrayLike, values: ArrayLike
    ) -> NDArray[np.float64]:
        """Evaluate ``sum_i row_weights_i (nabla f_i(theta) v)`` in ``O(n)`` work."""
        s = self.design.structure
        p = self.cell_primitives
        alpha = to_sorted(s, finite_vector(row_weights, s.n_rows, "row_weights"))
        bv = self.design.matvec_sorted(values)
        with np.errstate(over="raise", invalid="raise"):
            mu = finite_product(p.lambda_weights * alpha)
            mu_group = segment_sum(s, mu)
            term1 = finite_product(p.u_lambda_weights * alpha)
            term2 = finite_product(
                mu_group[s.sorted_codes] * self.primitives.eta_weights
            )
            xi = finite_product((term1 + term2) * bv)
            xi_sums = segment_sum(s, xi)
            centered = finite_product(xi - self.state.pi * xi_sums[s.sorted_codes])
            return finite_product(-self.design.rmatvec_sorted(centered))

    def cell_derivative_form(
        self, left: ArrayLike, right: ArrayLike
    ) -> NDArray[np.float64]:
        """Evaluate ``left' nabla f_i(theta) right`` at each original row ``i``."""
        s = self.design.structure
        p = self.cell_primitives
        w_hat = self.pi_centered_sorted(left)
        bv = self.design.matvec_sorted(right)
        with np.errstate(over="raise", invalid="raise"):
            direct = finite_product(-p.u_lambda_weights * w_hat * bv)
            coupling = segment_sum(
                s, finite_product(self.primitives.eta_weights * w_hat * bv)
            )
            indirect = finite_product(-p.lambda_weights * coupling[s.sorted_codes])
            return to_original(s, finite_product(direct + indirect))


def gathers_apply(
    bias: CancelledBiasState, n_identified: int, *matrices: NDArray[np.float64]
) -> bool:
    """Whether the within-group forms stand in for the column loops here.

    They do when they gather fewer entries than the row-by-column products of
    the loops hold, and when every input, ``matrices`` included, is at most
    ``SAFE_SCALE`` in magnitude, so that the loops would raise nothing either.
    Otherwise the loops run: they decide, raise and report as before.
    """
    design, state, primitives = bias.design, bias.state, bias.primitives
    structure = design.structure
    counts = structure.counts
    width = design.n_slopes + len(structure.block_sizes)
    gathered = int(np.sum(counts * counts)) * width * width
    if gathered > structure.n_rows * n_identified:
        return False
    inputs = (
        state.k,
        state.rho,
        primitives.k_dot,
        primitives.eta_weights,
        design.centered_slopes,
        *matrices,
    )
    return all(
        values.size == 0 or float(np.abs(values).max()) <= SAFE_SCALE
        for values in inputs
    )
