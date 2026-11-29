"""A sufficient exact rank witness for mixed Gamma curvature with zero rows."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cached_property
from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from powermean.fe.admission_records import WorkLog
from powermean.fe.geometry_design import NumericalGeometry
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.cancelled_operator import AttemptBounds
from powermean.solve.support_gamma_native import Tail, select, selector

_NARROW_BYTES = 128


def _residues(values: FloatArray, prime: int) -> NDArray[np.int64]:
    """Reduce exact float64 dyadics modulo 2**31 - 1 without rounding their values."""
    mantissa, exponent = np.frexp(values)
    numerator = np.ldexp(mantissa, 53).astype(np.int64) % prime
    return (numerator * np.left_shift(np.int64(1), (exponent - 53) % 31)) % prime


def _differences(
    rows: IndexArray,
    groups: IndexArray,
    anchors: IndexArray,
    codes: tuple[IndexArray, ...],
    slopes: tuple[NDArray[np.int64], ...],
    *,
    width: int,
) -> Iterator[dict[int, int]]:
    """Visit disjoint strides across the support, with FE columns before slopes."""
    stride = 1 << max(0, (rows.size // max(1, 4 * width)).bit_length() - 1)
    first, step = 0, stride
    while stride:
        for row in rows[first::step]:
            head = anchors[groups[row]]
            values = {
                slot: int(column[row]) - int(column[head])
                for slot, column in enumerate(slopes, width - len(slopes))
                if column[row] != column[head]
            }
            for block in codes:
                here, there = int(block[row]), int(block[head])
                if here != there:
                    if here >= 0:
                        values[here] = 1
                    if there >= 0:
                        values[there] = -1
            yield values
        step, stride = stride, stride // 2
        first = stride


class GammaSupport:
    """One proof for the immutable sample and admitted chart of a cancelled fit.

    Differences of positive rows in the same cancelled group cancel the group
    mean. Full rank of those differences modulo an odd prime exhibits a
    nonzero minor over the dyadics and hence full real rank of the positive
    rows of the centred design. An inconclusive proof leaves the factor route.
    """

    def __init__(
        self,
        geometry: NumericalGeometry,
        outcome: FloatArray,
        bounds: AttemptBounds,
        work: WorkLog,
    ) -> None:
        self._geometry = geometry
        self._positive = (outcome > 0.0)[geometry.design.structure.order]
        self._bounds = bounds
        self._work = work

    @cached_property
    def proven(self) -> bool:
        """Whether the positive rows have a full-rank witness."""
        if self._positive.all():
            return True
        try:
            return self._work.run("gamma_positive_support", self._prove)
        except (ArithmeticError, ImportError, MemoryError, RuntimeError, ValueError):
            return False

    def matches(self, diagonal: FloatArray) -> bool:
        """The current metric still has exactly the support proved on this sample."""
        return np.array_equal(diagonal > 0.0, self._positive) and self.proven

    def _prove(self) -> bool:
        geometry = self._geometry
        design = geometry.design
        layout = design.structure
        disk_columns = geometry.selected_columns
        if disk_columns is None:
            return False
        width = disk_columns.size
        active = np.flatnonzero(self._positive)
        anchors = np.full(layout.n_groups, layout.n_rows, dtype=np.intp)
        np.minimum.at(anchors, layout.sorted_codes[active], active)
        base = anchors[layout.sorted_codes[active]]
        rows = active[active != base]
        if rows.size < width:
            return False

        # Put the sparse indicator columns ahead of the few dense slopes.
        k = geometry.n_slopes_identified
        positions = np.full(design.n_columns, -1, dtype=np.intp)
        positions[disk_columns[k:]] = np.arange(width - k)
        codes = tuple(
            positions[start + block]
            for start, block in zip(
                design.block_starts, layout.retained_sorted_codes, strict=True
            )
        )
        arithmetic = import_module("powermean.solve.support_gamma_repair")
        prime = arithmetic._PRIME
        centered = design.centered_slopes
        slopes = tuple(
            _residues(centered[:, column], prime)
            for column in geometry.kept_slope_indices
        )
        memory = sum(array.nbytes for array in (*codes, rows, anchors, *slopes))
        budget = self._bounds.max_bytes - memory
        row_width = 2 * len(codes) + k
        # Bound optional fill in original sparse row units and by the caller's
        # workspace. The portable selector observes the same entry allowance.
        maximum = min(rows.size * row_width, max(0, budget // _NARROW_BYTES))
        if maximum < width:
            return False
        native = selector(width, maximum, budget)
        tails: dict[int, Tail] = {}
        entries = rank = spent = 0
        limit = min(self._bounds.max_work, rows.size * width)

        for values in _differences(
            rows, layout.sorted_codes, anchors, codes, slopes, width=width
        ):
            if native is None:
                pivot, work = arithmetic._select(values, tails)
                entries += 0 if pivot is None else len(tails[pivot])
                if entries + len(tails) > maximum:
                    return False
            else:
                found = select(native, values)
                if found is None:
                    return False
                pivot, work, _ = found
            spent += work + row_width
            if spent > limit:
                return False
            if pivot is not None:
                rank += 1
                if rank == width:
                    return True
        return False
