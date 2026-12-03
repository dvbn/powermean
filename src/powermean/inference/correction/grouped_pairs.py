"""Apply a fit-owned cell dependence mask in fitted-row order."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import cast

import numpy as np

from powermean.fe._cancel_storage import IndexArray, finite_product
from powermean.inference.correction.budget import BiasBounds, enforce
from powermean.interface.sample_encoding import _integer_key_codes
from powermean.model.variance import FloatArray


@cache
def _native_union() -> Callable[..., FloatArray] | None:
    try:
        from powermean._native.iols._kernel_cpp import _cell_union_sums  # type: ignore[import-not-found]
    except ImportError:
        return None
    return cast("Callable[..., FloatArray]", _cell_union_sums)


def _squares(counts: IndexArray, n: int) -> int:
    if n * n <= np.iinfo(np.intp).max:
        return int(counts @ counts)
    return sum(int(count) ** 2 for count in counts)


def _offsets(counts: IndexArray) -> IndexArray:
    stops = np.empty(counts.size + 1, dtype=np.intp)
    stops[0] = 0
    np.cumsum(counts, out=stops[1:])
    return stops


@dataclass(frozen=True, slots=True)
class _Union:
    intersection: IndexArray
    a_order: IndexArray
    a_stops: IndexArray
    a_groups: IndexArray
    b_order: IndexArray
    b_stops: IndexArray
    b_groups: IndexArray

    def apply(self, values: FloatArray) -> FloatArray:
        kernel = _native_union()
        if kernel is not None:
            found = kernel(
                np.ascontiguousarray(values),
                self.a_order,
                self.a_stops,
                self.a_groups,
                self.b_order,
                self.b_stops,
                self.b_groups,
            )
        else:
            found = np.empty(self.a_groups.size)
            for group, (a, b) in enumerate(
                zip(self.a_groups, self.b_groups, strict=True)
            ):
                a_rows = self.a_order[self.a_stops[a] : self.a_stops[a + 1]]
                b_rows = self.b_order[self.b_stops[b] : self.b_stops[b + 1]]
                partners = np.union1d(a_rows, b_rows)
                prefix = np.add.accumulate(values[partners])
                found[group] = prefix[-1] + 0.0
        return finite_product(found[self.intersection])


@dataclass(frozen=True, slots=True)
class GroupedCellPairs:
    """Private mask derived from zero, one or two final-sample partitions."""

    n_obs: int
    n_pairs: int
    visits: int
    reserved_bytes: int
    work_per_column: int
    one_way: IndexArray | None = None
    union: _Union | None = None

    def apply(self, values: FloatArray) -> FloatArray:
        """Add the partners of each row once in its fitted-row order."""
        if self.union is not None:
            return self.union.apply(values)
        if self.one_way is not None:
            return np.bincount(self.one_way, weights=values)[self.one_way]
        return values


def grouped_cell_pairs(
    codes: tuple[IndexArray, ...],
    n: int,
    *,
    bounds: BiasBounds,
) -> GroupedCellPairs:
    """Bind a scientific partition once, keeping the supplied row order."""
    if not codes:
        return GroupedCellPairs(n, n, n, 0, n)
    # Includes composite-key encoding, both ordered memberships and a column
    # result, including union1d's sort/deduplication and gather when uncompiled.
    reserved = 256 * n if len(codes) == 2 else 32 * n
    enforce(reserved, 128 * n * (n.bit_length() + 1), bounds)
    a = codes[0]
    a_counts = np.bincount(a)
    if len(codes) == 1:
        return GroupedCellPairs(
            n, _squares(a_counts, n), 2 * n, reserved, 2 * n, one_way=a
        )
    b = codes[1]
    b_counts = np.bincount(b)
    intersection, first = _integer_key_codes((a, b))
    # A refinement contributes no additional pairs to the coarser partition.
    if first.size == b_counts.size:
        return GroupedCellPairs(
            n, _squares(a_counts, n), 2 * n, reserved, 2 * n, one_way=a
        )
    if first.size == a_counts.size:
        return GroupedCellPairs(
            n, _squares(b_counts, n), 2 * n, reserved, 2 * n, one_way=b
        )
    a_groups, b_groups = a[first], b[first]
    visits = n + int(a_counts[a_groups].sum()) + int(b_counts[b_groups].sum())
    per_column = (
        visits if _native_union() is not None else visits * (n.bit_length() + 1)
    )
    enforce(reserved, 128 * per_column, bounds)
    pairs = (
        _squares(a_counts, n)
        + _squares(b_counts, n)
        - _squares(np.bincount(intersection), n)
    )
    union = _Union(
        intersection,
        np.argsort(a, kind="stable"),
        _offsets(a_counts),
        a_groups,
        np.argsort(b, kind="stable"),
        _offsets(b_counts),
        b_groups,
    )
    return GroupedCellPairs(n, pairs, visits, reserved, per_column, union=union)
