"""Exact affine fits of stored log outcomes, certified on every retained row."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numpy as np

from powermean.model.variance import FloatArray


@dataclass(frozen=True, slots=True)
class ExactLogOrigin:
    """One rational affine offset plus rational loadings on common log levels."""

    levels: tuple[float, ...]
    coefficients: tuple[tuple[Fraction, ...], ...]

    reported: tuple[Fraction, ...] = field(init=False, compare=False)
    radius: tuple[Fraction, ...] = field(init=False, compare=False)
    terms: tuple[Fraction, ...] = field(init=False, compare=False, repr=False)
    term_radius: tuple[Fraction, ...] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Materialize numeric coefficients only after preserving their common logs."""
        with localcontext(Context(prec=680)):
            logs = tuple(Decimal.from_float(y).ln() for y in self.levels)
            terms = (Fraction(1), *map(Fraction, logs))
            errors = (Fraction(0), *(Fraction(v.next_plus()) - Fraction(v) for v in logs))
        values = tuple(
            sum(a * b for a, b in zip(row, terms, strict=True)) for row in self.coefficients
        )
        radius = tuple(
            sum(abs(a) * e for a, e in zip(row, errors, strict=True)) for row in self.coefficients
        )
        object.__setattr__(self, "reported", values)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "term_radius", errors)


def _interpolate(
    design: FloatArray, targets: FloatArray
) -> tuple[tuple[Fraction, ...], ...] | None:
    """Solve a square pivot system in exact rational arithmetic."""
    rows = [list(map(Fraction, row)) for row in np.column_stack((design, targets))]
    return _solve_rational(rows)


def _solve_rational(rows: list[list[Fraction]]) -> tuple[tuple[Fraction, ...], ...] | None:
    """Solve the right sides of a square, augmented rational matrix."""
    k = len(rows)
    if len(_reduce_rational(rows, range(k))) != k:
        return None
    return tuple(tuple(row[k:]) for row in rows)


def _reduce_rational(rows: list[list[Fraction]], columns: Iterable[int]) -> list[int]:
    """Reduce exact rows and return the independent pivot columns in scan order."""
    k = len(rows)
    pivots: list[int] = []
    for j in columns:
        rank = len(pivots)
        i = next((i for i in range(rank, k) if rows[i][j]), None)
        if i is None:
            continue
        rows[rank], rows[i] = rows[i], rows[rank]
        pivot = rows[rank][j]
        rows[rank] = [v / pivot for v in rows[rank]]
        for i, row in enumerate(rows):
            if i != rank and row[j]:
                multiple = row[j]
                rows[i] = [v - multiple * a for v, a in zip(row, rows[rank], strict=True)]
        pivots.append(j)
        if len(pivots) == k:
            break
    return pivots


def _zero_rows(rows: FloatArray, weights: tuple[int, ...]) -> np.ndarray:
    """Identify exactly which dyadic dot products vanish."""
    # A shared binary exponent and a common factor in a row can be removed
    # without changing its null space. Compare the rescaled numbers back to
    # the originals before using integers (very wide exponents may lose bits).
    exponent = np.frexp(np.max(np.abs(rows), axis=1))[1]
    shift = (53 - exponent)[:, None]
    with np.errstate(under="ignore", over="ignore"):
        integers = np.rint(np.ldexp(rows, shift)).astype(np.int64)
        represented = np.all(np.ldexp(integers.astype(float), -shift) == rows, axis=1)
    zero = np.empty(len(rows), dtype=bool)
    for index in np.flatnonzero(~represented):
        zero[index] = not sum(Fraction(x) * a for x, a in zip(rows[index], weights, strict=True))
    integers = integers[represented]
    if not len(integers):
        return zero
    divisor = np.gcd.reduce(np.abs(integers), axis=1)
    integers //= np.maximum(divisor, 1)[:, None]
    bound = int(np.max(np.abs(integers))) * sum(map(abs, weights))
    if bound <= np.iinfo(np.int64).max and max(map(abs, weights)) <= np.iinfo(np.int64).max:
        values = integers @ np.asarray(weights, dtype=np.int64)
    else:
        values = integers.astype(object) @ np.asarray(weights, dtype=object)
    zero[represented] = values == 0
    return zero


def _integer_weights(coefficients: tuple[Fraction, ...]) -> tuple[int, ...]:
    denominator = math.lcm(*(value.denominator for value in coefficients))
    return tuple(int(denominator * value) for value in coefficients)


def _explains(design: FloatArray, target: FloatArray, coefficients: tuple[Fraction, ...]) -> bool:
    active = [j for j, value in enumerate(coefficients) if value]
    if not active:
        return not np.any(target)
    weights = _integer_weights(tuple(coefficients[j] for j in active) + (Fraction(-1),))
    block = max(1, 65536 // len(weights))
    for start in range(0, len(target), block):
        section = slice(start, start + block)
        rows = np.column_stack((design[section][:, active], target[section]))
        if not _zero_rows(rows, weights).all():
            return False
    return True


def _dyadic_parts(outcome: FloatArray) -> tuple[np.ndarray, np.ndarray]:
    """Write a stored positive double exactly as odd_integer * 2**exponent."""
    mantissa, exponent = np.frexp(outcome)
    integer = np.ldexp(mantissa, 53).astype(np.int64)
    low_bit = integer & -integer
    shift = np.frexp(low_bit)[1] - 1
    return integer // low_bit, exponent - 53 + shift


def _primitive_base(value: int) -> int:
    """Strip perfect powers from a positive odd integer of at most 53 bits."""
    # A composite exponent has a prime divisor. Repeated exact tests recover
    # the primitive integer base without a prime factorization of the outcome.
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53):
        while value.bit_length() > prime:
            lo, hi = 1, 1 << ((value.bit_length() + prime - 1) // prime)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if mid**prime <= value:
                    lo = mid
                else:
                    hi = mid
            if lo**prime != value:
                break
            value = lo
    return value


def _log_bases(odd: np.ndarray) -> tuple[int, ...]:
    """Coprime generators of the pivot significands, including their rational powers."""
    bases = sorted({_primitive_base(int(v)) for v in odd if v != 1})
    while True:
        split = next(
            ((a, b, g) for i, a in enumerate(bases) for b in bases[i+1:]
             if (g := math.gcd(a, b)) > 1),
            None,
        )
        if split is None:
            return tuple(bases)
        a, b, g = split
        parts = {_primitive_base(v) for v in (g, a // g, b // g) if v > 1}
        bases = sorted((set(bases) - {a, b}) | parts)


def _ratio_parts(
    outcome: FloatArray, exposure: FloatArray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cancel the common integer factors before looking for log identities."""
    odd, exponent = _dyadic_parts(outcome)
    if exposure is None:
        return odd, np.ones_like(odd), exponent
    denominator, shift = _dyadic_parts(exposure)
    divisor = np.gcd(odd, denominator)
    return odd // divisor, denominator // divisor, exponent - shift


def _log_powers(
    parts: tuple[np.ndarray, np.ndarray, np.ndarray], bases: tuple[int, ...],
) -> FloatArray | None:
    """Verified signed exponents of 2 and the selected odd bases for every row."""
    odd, denominator, exponent = parts
    odd, denominator = odd.copy(), denominator.copy()
    columns = [exponent]
    for base in bases:
        powers = np.zeros(odd.shape, dtype=np.int8)
        divisible = (odd % base == 0)
        while np.any(divisible):
            odd[divisible] //= base
            powers[divisible] += 1
            divisible = (odd % base == 0)
        divisible = (denominator % base == 0)
        while np.any(divisible):
            denominator[divisible] //= base
            powers[divisible] -= 1
            divisible = (denominator % base == 0)
        columns.append(powers)
    if np.any(odd != 1) or np.any(denominator != 1):
        return None
    return np.column_stack(columns).astype(np.float64)


def _candidate_pivots(design: FloatArray) -> Iterator[np.ndarray]:
    """Propose independent rows in bounded blocks for an exact interpolation."""
    from scipy.linalg import qr

    k = design.shape[1]
    block = max(k, 65536 // k)
    pivots = np.empty(0, dtype=np.intp)
    with np.errstate(under="ignore"):
        scale = np.maximum(np.max(design, axis=0), -np.min(design, axis=0))
        scale = np.maximum(scale, np.finfo(float).tiny)
        for start in range(0, len(design), block):
            rows = np.r_[pivots, np.arange(start, min(start + block, len(design)))]
            _, order = qr((design[rows]/scale).T, mode="r", pivoting=True, check_finite=False)
            pivots = rows[order[:k]]
            yield pivots


def offset_origin(design: FloatArray, offset: FloatArray) -> tuple[ExactLogOrigin, bool] | None:
    """Interpolate the offset at independent rows, then test the full identity."""
    if design.shape[1] == 0 or len(offset) < design.shape[1]:
        return None
    for pivots in _candidate_pivots(design):
        basis = _interpolate(design[pivots], -offset[pivots,None])
        if basis is not None:
            return ExactLogOrigin((), basis), _explains(design, -offset, tuple(row[0] for row in basis))
    return None


def exact_log_origin(
    design: FloatArray, outcome: FloatArray, offset: FloatArray, *,
    exposure: FloatArray | None = None,
) -> ExactLogOrigin | None:
    """Prove exact log linearity by checking the offset and integer log powers.

    Each positive binary64 outcome is dyadic. On independent pivot rows, split
    their odd significands into coprime bases and keep their binary exponents.
    If every row factors over those bases, and the exponent of each base and
    the offset are affine in the supplied design, their linear combination
    gives the exact log equation. A failed identity leaves the numerical solve
    responsible for inference.
    """
    k = design.shape[1]
    if k == 0 or outcome.size < k:
        return None
    if np.all(outcome == (1. if exposure is None else exposure)) and not np.any(offset):
        return ExactLogOrigin((), ((Fraction(0),),) * k)
    for pivots in _candidate_pivots(design):
        selected = _ratio_parts(outcome[pivots], None if exposure is None else exposure[pivots])
        bases = _log_bases(np.concatenate(selected[:2]))
        powers = _log_powers(selected, bases)
        assert powers is not None
        targets = np.column_stack((-offset[pivots], powers))
        basis = _interpolate(design[pivots], targets)
        if basis is not None:
            break
    else:
        return None
    columns = tuple(zip(*basis, strict=True))
    if not _explains(design, -offset, columns[0]):
        return None
    # Keep the auxiliary row workspace bounded. The exact model may have
    # hundreds of levels, e.g. observations proportional to powers of two.
    block = max(1, 65536 // len(columns))
    for start in range(0, outcome.size, block):
        section = slice(start, start + block)
        ratio = _ratio_parts(outcome[section], None if exposure is None else exposure[section])
        powers = _log_powers(ratio, bases)
        if powers is None:
            return None
        for target, coefficients in zip(powers.T, columns[1:], strict=True):
            if not _explains(design[section], target, coefficients):
                return None
    return ExactLogOrigin((2., *map(float, bases)), basis)
