"""Exact positive-weight witnesses for the Gamma overlap condition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from powermean.solve.support_gamma_lp import NONZERO_LIMIT

if TYPE_CHECKING:
    from powermean.model.order import IndexArray
    from powermean.model.variance import FloatArray
    from powermean.solve.support_gamma_problem import GammaProblem


Integers = NDArray[np.int64] | tuple[int, ...]
_I64_MAX = (1 << 63) - 1
_DENOMINATOR_BITS = 1074 + 64
_INT_BYTES = np.dtype(np.int64).itemsize
_WORK_BYTES = NONZERO_LIMIT * _INT_BYTES


def _magnitude(values: Integers) -> int:
    if isinstance(values, np.ndarray):
        return max(abs(int(values.min())), abs(int(values.max())))
    return max(map(abs, values))


def _storage(values: Integers) -> int:
    """Upper bound on the retained integer vector's payload and Python integers."""
    if isinstance(values, np.ndarray):
        return values.nbytes
    return len(values) * _wide_item_bytes(_magnitude(values).bit_length())


def _wide_item_bytes(width: int) -> int:
    """Budget a tuple pointer plus the integer header and its limbs."""
    # CPython uses four-byte digits of 30 bits on the supported 64-bit builds.
    # Allow one machine word per digit as well as slack for the object header.
    return 64 + 8 * ((width + 29) // 30)


def _dyadic(
    values: FloatArray, *, budget: int = _WORK_BYTES
) -> tuple[Integers, int]:
    """Represent a binary64 vector exactly in common units of 2 to an integer power."""
    if values.size * _INT_BYTES > budget:
        raise OverflowError("exact Gamma balance exceeds its integer workspace")
    if np.max(np.abs(values)) < 2.0**63 and np.equal(values, np.trunc(values)).all():
        return values.astype(np.int64), 1
    mantissa, exponent = np.frexp(values)
    significands = np.ldexp(mantissa, 53).astype(np.int64)
    _, trailing = np.frexp(significands & -significands)
    trailing = np.maximum(0, trailing - 1)
    exponent += trailing - 53
    nonzero = values != 0
    minimum = min(0, int(exponent[nonzero].min()))
    width = int(np.frexp(np.max(np.abs(values)))[1]) - minimum
    if width <= 63:
        return np.ldexp(values, -minimum).astype(np.int64), 1 << -minimum
    # Bound the wide integer representation using the existing sparse entry budget.
    if values.size * _wide_item_bytes(width) > budget:
        raise OverflowError("exact Gamma balance exceeds its integer workspace")
    significands >>= trailing
    return tuple(
        int(m) << (int(e) - minimum) if m else 0
        for m, e in zip(significands, exponent, strict=True)
    ), 1 << -minimum


def _take(values: Integers, rows: IndexArray) -> Integers:
    if isinstance(values, np.ndarray):
        return values[rows]
    return tuple(values[int(i)] for i in rows)


def _dot(left: Integers, right: Integers) -> int:
    """Sum without wrapping the products or partial sums."""
    if (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and len(left) * _magnitude(left) * _magnitude(right) <= _I64_MAX
    ):
        return int(left @ right)
    return sum(int(a) * int(b) for a, b in zip(left, right, strict=True))


def _sums(values: Integers, codes: IndexArray, count: int) -> Integers:
    if isinstance(values, np.ndarray) and len(values) * _magnitude(values) <= _I64_MAX:
        totals = np.zeros(count, dtype=np.int64)
        np.add.at(totals, codes, values)
        return totals
    wide = [0] * count
    for code, value in zip(codes, values, strict=True):
        wide[int(code)] += int(value)
    return tuple(wide)


@dataclass(frozen=True, init=False, slots=True, eq=False)
class GammaOverlap:
    """Proposed loadings on the positive rows, with one common denominator.

    Narrow numerators are owned as immutable bytes. A bounded tuple of Python
    integers holds wider exact loadings.
    """

    _numerators: bytes | tuple[int, ...]
    denominator: int

    def __init__(self, numerators: Integers, denominator: int) -> None:
        """Own the exact representation without narrowing it."""
        if (
            type(denominator) is not int
            or not 0 < denominator
            or denominator.bit_length() > _DENOMINATOR_BITS
            or not _positive_loadings(numerators)
        ):
            raise ValueError("Gamma overlap needs positive rational loadings")
        owned = numerators if isinstance(numerators, tuple) else numerators.tobytes()
        object.__setattr__(self, "_numerators", owned)
        object.__setattr__(self, "denominator", denominator)

    @property
    def numerators(self) -> Integers:
        """The immutable positive-support numerators."""
        if isinstance(self._numerators, tuple):
            return self._numerators
        return np.frombuffer(self._numerators, dtype=np.int64)

    def verifies(self, problem: GammaProblem) -> bool:
        """Check exact balance on every original slope and fixed-effect column."""
        pos = problem.positive
        candidate = self.numerators
        denominator = self.denominator
        if (
            len(candidate) != pos.size
            or not pos.size
            or not _positive_loadings(candidate)
            or type(denominator) is not int
            or not 0 < denominator
            or denominator.bit_length() > _DENOMINATOR_BITS
        ):
            return False
        try:
            weights, unit = _dyadic(problem.weights.values)
            for raw in problem.design.T:
                column, _ = _dyadic(raw)
                supported = _take(column, pos)
                observed = _dot(candidate, supported) * unit
                target = _dot(weights, column) * denominator
                if observed != target:
                    return False
            blocks = () if problem.grouping is None else problem.grouping.blocks
            for block in blocks:
                full = _sums(weights, block.codes, block.n_levels)
                loaded = _sums(candidate, block.codes[pos], block.n_levels)
                if any(
                    int(a) * denominator != int(b) * unit
                    for a, b in zip(full, loaded, strict=True)
                ):
                    return False
        except (MemoryError, OverflowError):
            return False
        return True


def _positive_loadings(numerators: Integers) -> bool:
    if type(numerators) is np.ndarray:
        return (
            numerators.dtype == np.dtype(np.int64)
            and numerators.ndim == 1
            and bool(numerators.size)
            and bool((numerators > 0).all())
        )
    if type(numerators) is not tuple or not numerators:
        return False
    if len(numerators) * _wide_item_bytes(1) > _WORK_BYTES or not all(
        type(x) is int and x > 0 and x.bit_length() <= _DENOMINATOR_BITS
        for x in numerators
    ):
        return False
    return _storage(numerators) <= _WORK_BYTES
