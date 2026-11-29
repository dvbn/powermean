"""Propose rational loadings after a Gamma support LP stops at its limit.

Float arithmetic and modular elimination select a sparse correction. The
caller verifies the final candidate on the original rows with exact arithmetic.
"""

from __future__ import annotations

from fractions import Fraction
from math import lcm
from sys import getsizeof
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr, splu

from powermean.solve.support_gamma_lp import NONZERO_LIMIT, within_limit
from powermean.solve.support_gamma_native import SelectionContext
from powermean.solve.support_gamma_overlap import (
    _DENOMINATOR_BITS,
    _I64_MAX,
    _INT_BYTES,
    _WORK_BYTES,
    GammaOverlap,
    Integers,
    _dot,
    _dyadic,
    _magnitude,
    _storage,
    _sums,
    _take,
    _wide_item_bytes,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from powermean.model.order import IndexArray
    from powermean.model.variance import FloatArray
    from powermean.solve.support_gamma_lp import LPData
    from powermean.solve.support_gamma_problem import GammaProblem


_PRIME = (1 << 31) - 1
_GRID_BITS = 30
_MAX_ELIMINATION_WORK = 4 * NONZERO_LIMIT
_MAX_CHART_ENTRIES = 1 << 18
_MAX_FACTOR_DIMENSION = 1 << 12
_MAX_REPAIR_DENOMINATOR = 1 << 20
_PROPOSAL_ITERATIONS = 44
_MAX_EXACT_WORK = _MAX_CHART_ENTRIES
# Charge two Python integers, their Fraction and its sparse entry.
_EXACT_ENTRY_BYTES = 2 * _wide_item_bytes(_DENOMINATOR_BITS) + 128
_MAX_EXACT_ENTRIES = _WORK_BYTES // (2 * _EXACT_ENTRY_BYTES)
# Slack for dictionary allocation and resizing on the supported Python builds.
_EXACT_TABLE_ITEM_BYTES = 256

Row = dict[int, int]
Selected = list[tuple[int, Row]]
Tails = dict[int, tuple[tuple[int, int], ...]]
ExactRow = dict[int, Fraction]


def _loading(
    problem: GammaProblem, scaled: FloatArray, pos: IndexArray, iterations: int
) -> FloatArray:
    """One equilibrated least-squares proposal on the positive rows."""
    weights = problem.weights.values
    maximum = float(weights.max())
    normalized = weights / maximum
    if not (normalized > 0).all():
        raise FloatingPointError("a positive weight underflowed in the Gamma proposal")
    root = np.sqrt(normalized[pos])
    positive_design = scaled[pos]
    row, col = np.nonzero(positive_design)
    blocks = () if problem.grouping is None else problem.grouping.blocks
    offsets = np.cumsum([problem.n_slopes, *(b.n_levels for b in blocks)])
    positive_rows = np.arange(pos.size, dtype=np.intp)
    rows = np.concatenate([row, *(positive_rows for _ in blocks)])
    columns = np.concatenate([
        col, *(b.codes[pos] + i for b, i in zip(blocks, offsets[:-1], strict=True)),
    ])
    values = np.concatenate([
        positive_design[row, col] * root[row], *(root for _ in blocks),
    ])
    design = sparse.csr_matrix(
        (values, (rows, columns)), shape=(pos.size, problem.n_parameters)
    )
    zero = problem.z == 0
    omitted = normalized[zero]
    target = np.concatenate([
        scaled[zero].T @ omitted,
        *(np.bincount(b.codes[zero], omitted, minlength=b.n_levels) for b in blocks),
    ])
    norms = np.sqrt(np.asarray(design.power(2).sum(axis=0)).ravel())
    norms[norms == 0] = 1
    system = design.multiply(1 / norms).T.tocsr()
    correction = lsmr(
        system, target / norms, atol=1e-13, btol=1e-13, maxiter=iterations
    )[0]
    return (normalized[pos] + root * correction) * maximum


def _balances(
    slopes: tuple[Integers, ...], groups: tuple[IndexArray, ...],
    counts: tuple[int, ...], weights: Integers,
) -> list[int]:
    result = [_dot(weights, slope) for slope in slopes]
    for codes, count in zip(groups, counts, strict=True):
        result.extend(map(int, _sums(weights, codes, count)))
    return result


def _tail_row(
    row: int, anchor: int, groups: tuple[IndexArray, ...],
    offsets: tuple[int, ...], slopes: tuple[Integers, ...], slope_start: int,
) -> Row:
    """A positive row minus its anchor within the chosen block."""
    values: Row = {}
    for codes, offset in zip(groups, offsets, strict=True):
        level = offset + int(codes[row])
        if anchor < 0:
            values[level] = 1
        else:
            base = offset + int(codes[anchor])
            if level != base:
                values[level], values[base] = 1, -1
    for column, slope in enumerate(slopes, slope_start):
        value = int(slope[row]) - (int(slope[anchor]) if anchor >= 0 else 0)
        if value:
            values[column] = value
    return values


def _select(row: Row, tails: Tails) -> tuple[int | None, int]:
    """A modular pivot identifies an independent minor in the integer design."""
    reduced = {column: v % _PRIME for column, v in row.items() if v % _PRIME}
    work = len(row)
    while reduced:
        pivot = min(reduced)
        lead = reduced.pop(pivot)
        tail = tails.get(pivot)
        work += len(reduced) + 1
        if tail is None:
            inverse = 1 if lead == 1 else pow(lead, -1, _PRIME)
            tails[pivot] = tuple((j, v * inverse % _PRIME) for j, v in reduced.items())
            return pivot, work + len(reduced)
        work += len(tail)
        for column, value in tail:
            new = (reduced.get(column, 0) - lead * value) % _PRIME
            if new:
                reduced[column] = new
            else:
                reduced.pop(column, None)
    return None, work


def _fits_tail(
    selected: Selected, wanted: list[int], coefficients: list[int], denominator: int
) -> bool:
    pending = [value * denominator for value in wanted]
    for (_, row), coefficient in zip(selected, coefficients, strict=True):
        if coefficient:
            for column, value in row.items():
                pending[column] -= coefficient * value
    return not any(pending)


def _solve_chart(
    selected: Selected, pivots: tuple[int, ...], wanted: list[int],
    exact_order: list[int] | None = None,
) -> tuple[list[int], int] | None:
    """Reconstruct on a sparse minor and suggest a low-fill exact equation order."""
    equations = {pivot: j for j, pivot in enumerate(pivots)}
    dimension = len(selected)
    scales = [1] * dimension
    for _, row in selected:
        for column, value in row.items():
            equation = equations.get(column)
            if equation is not None:
                scales[equation] = max(scales[equation], abs(value))
    values, indices, pointers = [], [], [0]
    for _, row in selected:
        for column, value in row.items():
            equation = equations.get(column)
            if equation is not None:
                values.append(value / scales[equation])
                indices.append(equation)
        pointers.append(len(indices))
    system = sparse.csc_matrix(
        (values, indices, pointers), shape=(dimension, dimension)
    )
    try:
        if exact_order is None:
            rhs = np.array(
                [wanted[pivot] / s for pivot, s in zip(pivots, scales, strict=True)]
            )
            approximation = splu(system).solve(rhs)
        else:
            # Columns of the transposed minor are the columns eliminated in
            # the exact solve. The order is a hint only, verified by replay.
            factor = splu(system.T.tocsc(), permc_spec="MMD_ATA")
            exact_order[:] = [pivots[i] for i in np.argsort(factor.perm_c)]
            return None
    except (RuntimeError, ValueError):
        return None
    if not (np.isfinite(approximation) & (np.abs(approximation) < 2.0**63)).all():
        return None
    integers = [int(value) for value in np.rint(approximation)]
    if _fits_tail(selected, wanted, integers, 1):
        return integers, 1
    rationals = [
        Fraction(float(value)).limit_denominator(4096) for value in approximation
    ]
    denominator = 1
    for value in rationals:
        denominator = lcm(denominator, value.denominator)
        if denominator > _MAX_REPAIR_DENOMINATOR:
            return None
    integers = [int(value * denominator) for value in rationals]
    return (
        (integers, denominator)
        if _fits_tail(selected, wanted, integers, denominator)
        else None
    )


def _bounded(value: Fraction) -> bool:
    return max(value.numerator.bit_length(), value.denominator.bit_length()) <= (
        _DENOMINATOR_BITS
    )


def _entry_credit(value: Fraction) -> int:
    """Release the unused part of a worst-width entry after it is finalized."""
    actual = (
        128 + _wide_item_bytes(value.numerator.bit_length())
        + _wide_item_bytes(value.denominator.bit_length())
    )
    return _EXACT_ENTRY_BYTES - actual


def _compact_fraction(value: Fraction) -> Fraction:
    """Copy using the exact magnitude, independent of cancellation scratch."""
    n, d = value.numerator, value.denominator
    numerator = int.from_bytes(
        n.to_bytes((n.bit_length() + 8) // 8, "little", signed=True),
        "little", signed=True,
    )
    denominator = int.from_bytes(
        d.to_bytes((d.bit_length() + 7) // 8, "little"), "little",
    )
    return Fraction(numerator, denominator)


def _solve_exact_chart(
    selected: Selected, pivots: tuple[int, ...], wanted: list[int], budget: int,
) -> tuple[list[int], int] | None:
    """Solve on the chosen modular minor in pivot order and replay the full chart."""
    # The full replay can accumulate a product of three bounded integers per
    # selected row. Reserve its wider pending vector and transient arithmetic.
    replay_width = 3 * _DENOMINATOR_BITS + len(selected).bit_length() + 1
    replay_bytes = (len(wanted) + 8) * _wide_item_bytes(replay_width) + 128
    budget -= replay_bytes

    def fits(entries: int, table_bytes: int = 0) -> bool:
        return (
            entries <= _MAX_EXACT_ENTRIES
            and entries * _EXACT_ENTRY_BYTES + table_bytes <= budget
        )

    entries = 16 + 6 * len(selected)
    budget -= _EXACT_TABLE_ITEM_BYTES * len(pivots) + 512
    if not selected or len(pivots) != len(selected) or not fits(entries) or any(
        value.bit_length() > _DENOMINATOR_BITS for value in wanted
    ):
        return None
    order = {column: j for j, column in enumerate(pivots)}
    if len(order) != len(selected):
        return None
    reduced: dict[int, tuple[int, ExactRow]] = {}
    operations: list[list[tuple[int, Fraction]]] = []
    work = 0
    for index, (_, row) in enumerate(selected):
        table_bound = (_EXACT_TABLE_ITEM_BYTES * len(row)) + 512
        if not fits(entries + len(row), table_bound) or any(
            value.bit_length() > _DENOMINATOR_BITS for value in row.values()
        ):
            return None
        values = {c: Fraction(value) for c, value in row.items() if c in order}
        used: list[tuple[int, Fraction]] = []
        while values:
            work += len(values)
            table_bytes = getsizeof(values)
            if work > _MAX_EXACT_WORK or not fits(entries + len(values), table_bytes):
                return None
            pivot = min(values, key=order.__getitem__)
            earlier = reduced.get(pivot)
            if earlier is None:
                # A cancelled large integer can retain its original allocation.
                # The fixed replay reserve covers one compacting copy at a time.
                for column, value in values.items():
                    values[column] = _compact_fraction(value)
                for j, (source, value) in enumerate(used):
                    used[j] = source, _compact_fraction(value)
                reduced[pivot] = index, values
                operations.append(used)
                entries += len(values)
                # A sparse row may keep a large table after cancellations.
                budget -= table_bytes
                budget += sum(map(_entry_credit, values.values()))
                budget += sum(_entry_credit(value) for _, value in used)
                break
            source, donor = earlier
            work += len(donor)
            entries += 1
            possible_entries = len(values) + len(donor)
            # Both dictionary allocations can be live during a resize.
            table_bound = table_bytes + _EXACT_TABLE_ITEM_BYTES * possible_entries + 512
            if work > _MAX_EXACT_WORK or not fits(entries + possible_entries, table_bound):
                return None
            multiplier = values[pivot] / donor[pivot]
            if not _bounded(multiplier):
                return None
            used.append((source, multiplier))
            for column, coefficient in donor.items():
                adjusted = values.get(column, 0) - multiplier * coefficient
                if not _bounded(adjusted):
                    return None
                if adjusted:
                    values[column] = adjusted
                else:
                    values.pop(column, None)
        else:
            return None

    # First solve the transpose of the reduced system in pivot order.
    if len(reduced) != len(pivots):
        return None
    pending = {c: Fraction(wanted[c]) for c in pivots}
    solution = [Fraction(0)] * len(selected)
    for pivot in pivots:
        index, row = reduced[pivot]
        value = pending[pivot] / row[pivot]
        if not _bounded(value):
            return None
        solution[index] = value
        for column, coefficient in row.items():
            pending[column] -= value * coefficient
            if not _bounded(pending[column]):
                return None
    if any(pending.values()):
        return None

    # Apply the transpose of the recorded row operations in reverse order.
    for index in reversed(range(len(solution))):
        for source, multiplier in operations[index]:
            solution[source] -= solution[index] * multiplier
            if not _bounded(solution[source]):
                return None
    denominator = 1
    for value in solution:
        denominator = lcm(denominator, value.denominator)
        if denominator.bit_length() > _DENOMINATOR_BITS:
            return None
    numerators = [
        value.numerator * (denominator // value.denominator) for value in solution
    ]
    return (
        (numerators, denominator)
        if _fits_tail(selected, wanted, numerators, denominator)
        else None
    )


def _repair(
    slopes: tuple[Integers, ...], groups: tuple[IndexArray, ...],
    counts: tuple[int, ...], residual: list[int], size: int,
    budget: int = _WORK_BYTES,
) -> tuple[Row, int] | None:
    slope_count = len(slopes)
    starts = np.cumsum([slope_count, *counts])
    by_row: IndexArray | None = None
    if groups:
        head = max(range(len(counts)), key=counts.__getitem__)
        others = tuple(i for i in range(len(groups)) if i != head)
        anchors = np.full(counts[head], size, dtype=np.intp)
        np.minimum.at(anchors, groups[head], np.arange(size, dtype=np.intp))
        if (anchors == size).any():
            return None
        base = tuple(residual[starts[head]:starts[head + 1]])
        by_row = anchors[groups[head]]
    else:
        others = ()
        anchors = np.empty(0, dtype=np.intp)
        base = ()
    tail_groups = tuple(groups[i] for i in others)
    tail_counts = tuple(counts[i] for i in others)
    tail_offsets = tuple(map(int, np.cumsum([0, *tail_counts])))
    offsets, slope_start = tail_offsets[:-1], tail_offsets[-1]
    wanted = [v for i in others for v in residual[starts[i]:starts[i + 1]]]
    wanted.extend(residual[:slope_count])
    if any(base):
        effect = _balances(
            tuple(_take(v, anchors) for v in slopes),
            tuple(g[anchors] for g in tail_groups), tail_counts, base,
        )
        ordered = effect[slope_count:] + effect[:slope_count]
        wanted = [v - a for v, a in zip(wanted, ordered, strict=True)]
        del effect, ordered
    changes = {int(i): v for i, v in zip(anchors, base, strict=True) if v}
    if not any(wanted):
        return changes, 1

    tails: Tails = {}
    selected: Selected = []
    selection = SelectionContext(
        len(wanted),
        _MAX_CHART_ENTRIES,
        _selection_budget(
            budget, (starts, anchors, by_row), (base, wanted, residual), changes
        ),
        _select,
    )
    work = entries = previous_rank = 0
    # Visit disjoint strides so the first trial samples the whole support.
    stride = 1 << max(0, (size // max(256, 4 * len(wanted))).bit_length() - 1)
    start, step = 0, stride
    while True:
        for row in range(start, size, step):
            anchor = -1 if by_row is None else int(by_row[row])
            work += 1
            if row != anchor:
                values = _tail_row(
                    row, anchor, tail_groups, offsets, slopes, slope_start
                )
                pivot, cost = selection.select(values, tails)
                work += cost + 2 * len(tail_groups) + len(slopes)
                if pivot is not None:
                    selected.append((row, values))
                    entries += len(values) + len(tails[pivot])
                del values
            if len(selected) > _MAX_FACTOR_DIMENSION or entries > _MAX_CHART_ENTRIES:
                selection.release()
                return None
            if work > _MAX_ELIMINATION_WORK:
                break
        if work > _MAX_ELIMINATION_WORK:
            solved = None
            break
        solved = None
        if len(selected) > previous_rank:
            previous_rank = len(selected)
            selection.release()
            solved = _solve_chart(selected, tuple(tails), wanted)
        if solved is not None or stride == 1:
            break
        step, stride = stride, stride // 2
        start = stride
    selection.release()
    if solved is None:
        pivots = tuple(tails)
        tails.clear()
        chart_bytes = getsizeof(selected) + sum(
            getsizeof(pair) + getsizeof(pair[0]) + _row_bytes(pair[1])
            for pair in selected
        )
        retained_bytes = (
            chart_bytes + _row_bytes(changes) + starts.nbytes + anchors.nbytes
            + (0 if by_row is None else by_row.nbytes)
            + sum(
                getsizeof(vector) + sum(map(getsizeof, vector))
                for vector in (pivots, base, wanted, residual)
            )
        )
        remaining = budget - retained_bytes
        exact_order: list[int] = []
        if work > _MAX_ELIMINATION_WORK and pivots:
            # No integer reconstruction can precede the remaining-budget check.
            # Keep both CSC orientations and the Python input tables within
            # the remaining workspace. Fixed storage covers the object headers.
            hint_entries = len(pivots) + sum(len(row) for _, row in selected)
            if hint_entries * _EXACT_TABLE_ITEM_BYTES + 16_384 <= remaining:
                _solve_chart(selected, pivots, wanted, exact_order)
        pivots = tuple(exact_order or sorted(pivots))
        del exact_order
        solved = _solve_exact_chart(selected, pivots, wanted, remaining)
    if solved is None:
        return None
    coefficients, denominator = solved
    changes = {i: value * denominator for i, value in changes.items()}
    for (row, _), value in zip(selected, coefficients, strict=True):
        changes[row] = changes.get(row, 0) + value
        if by_row is not None:
            anchor = int(by_row[row])
            changes[anchor] = changes.get(anchor, 0) - value
    return changes, denominator


def _row_bytes(row: Row) -> int:
    return getsizeof(row) + sum(getsizeof(c) + getsizeof(value) for c, value in row.items())


def _selection_budget(
    budget: int, arrays: tuple[IndexArray | None, ...],
    vectors: tuple[Sequence[int], ...], changes: Row,
) -> int:
    """Reserve the repair's already-held arrays and integer containers first."""
    owned = _row_bytes(changes) + 2048
    owned += sum(array.nbytes for array in arrays if array is not None)
    owned += sum(getsizeof(vector) + sum(map(getsizeof, vector)) for vector in vectors)
    return budget - owned


def propose_overlap(
    problem: GammaProblem, data: LPData, iterations: int
) -> GammaOverlap | None:
    """Try a bounded repair before replaying the original rows in the certificate."""
    if not within_limit(problem.n_rows * (problem.n_slopes + problem.n_blocks)):
        return None
    pos = problem.positive
    if not pos.size:
        return None
    blocks = () if problem.grouping is None else problem.grouping.blocks
    groups = tuple(block.codes for block in blocks)
    counts = tuple(block.n_levels for block in blocks)
    try:
        weights, unit = _dyadic(problem.weights.values)
        available = (
            _WORK_BYTES - _storage(weights) - pos.size * _INT_BYTES * len(groups)
        )
        slopes, positive_slopes = _slope_columns(
            problem.design, pos, available
        )
        positive_groups = tuple(code[pos] for code in groups)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            loading = _loading(
                problem, data.scaled, pos, min(iterations, _PROPOSAL_ITERATIONS)
            )
            rounded = np.rint(np.ldexp(loading, unit.bit_length() - 1 + _GRID_BITS))
        if not (np.isfinite(rounded) & (np.abs(rounded) < 2.0**63)).all():
            return None
        grid = rounded.astype(np.int64)
        target = _balances(slopes, groups, counts, weights)
        provisional = _balances(positive_slopes, positive_groups, counts, grid)
        residual = [
            (a << _GRID_BITS) - b for a, b in zip(target, provisional, strict=True)
        ]
        del weights, slopes, loading, rounded, target, provisional
        used = (
            _storage(grid) + pos.nbytes + sum(code.nbytes for code in positive_groups)
            + sum(_storage(column) + 128 for column in positive_slopes)
            + 128 * (len(positive_groups) + 4)
        )
        repair = _repair(
            positive_slopes, positive_groups, counts, residual, int(pos.size),
            _WORK_BYTES - used,
        )
        del positive_slopes, positive_groups, residual
        if repair is None:
            return None
        changes, denominator = repair
        bound = _magnitude(grid) * denominator + max(
            map(abs, changes.values()), default=0
        )
        scale = (unit << _GRID_BITS) * denominator
        if scale.bit_length() > _DENOMINATOR_BITS:
            return None
        if bound <= _I64_MAX:
            numerators = grid * denominator
            for i, change in changes.items():
                numerators[i] = int(numerators[i]) + change
            return GammaOverlap(numerators, scale) if (numerators > 0).all() else None

        width = bound.bit_length()
        item = _wide_item_bytes(width)
        if width > _DENOMINATOR_BITS or (
            used + pos.size * item + len(changes) * (item + 128) > _WORK_BYTES
        ):
            return None
        wide = tuple(
            int(value) * denominator + changes.get(i, 0) for i, value in enumerate(grid)
        )
        return GammaOverlap(wide, scale) if min(wide) > 0 else None
    except (FloatingPointError, MemoryError, OverflowError):
        return None


def _slope_columns(
    design: FloatArray, pos: IndexArray, available: int
) -> tuple[tuple[Integers, ...], tuple[Integers, ...]]:
    """Charge each retained column and its support slice before allocating them."""
    full: list[Integers] = []
    supported: list[Integers] = []
    slice_bytes = pos.size * _INT_BYTES
    for column in design.T:
        available -= slice_bytes
        values, _ = _dyadic(column, budget=available)
        available -= _storage(values)
        full.append(values)
        supported.append(_take(values, pos))
    if available < 0:
        raise OverflowError("exact Gamma repair exceeds its integer workspace")
    return tuple(full), tuple(supported)
