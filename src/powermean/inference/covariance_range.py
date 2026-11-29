"""Exact exceptional contractions in the accepted working coordinates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray

ScoreMap = tuple[FloatArray, FloatArray]


def _power_of_two(exponent: int) -> Fraction:
    if exponent >= 0:
        return Fraction(1 << exponent)
    return Fraction(1, 1 << -exponent)


def _binary64(value: Fraction, name: str) -> float:
    try:
        rounded = float(value)
    except OverflowError:
        rounded = math.inf
    if not math.isfinite(rounded) or (value and rounded == 0):
        raise FloatingPointError(f"a {name} is not representable in float64")
    return rounded


def _square_root(value: Fraction) -> float:
    """Round the nonnegative square root once, including ties and subnormals."""
    if not value:
        return 0.0
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < _power_of_two(exponent):
        exponent -= 1
    # Scale to the lattice of the result and compare to the exact squared
    # midpoint. Dividing to a double before taking the root can round twice.
    spacing = max(exponent // 2 - 52, -1074)
    squared = value / _power_of_two(2 * spacing)
    units = math.isqrt(squared.numerator // squared.denominator)
    midpoint = (2 * units + 1) ** 2 * squared.denominator
    four_times = 4 * squared.numerator
    if four_times > midpoint or (four_times == midpoint and units % 2):
        units += 1
    if not units:
        raise FloatingPointError("a reported standard error is not representable in float64")
    return _binary64(units * _power_of_two(spacing), "reported standard error")


@dataclass(frozen=True)
class ExactCovariance:
    """An internal symmetric covariance that need not fit its working units."""

    lower: tuple[tuple[Fraction, ...], ...]

    @classmethod
    def from_rounded(cls, matrix: FloatArray) -> ExactCovariance:
        """Lift a finite native matrix when an applied factor needs wider range."""
        return cls(tuple(
            tuple(Fraction(float(matrix[i, j])) for j in range(i + 1))
            for i in range(len(matrix))
        ))

    def scaled(self, numerator: int, denominator: int) -> ExactCovariance:
        """Apply a recorded integer count ratio without rounding it first."""
        factor = Fraction(numerator, denominator)
        return ExactCovariance(tuple(tuple(value * factor for value in row) for row in self.lower))

    def mapped(self, action: FloatArray) -> ExactCovariance:
        """Contract an inverse-bread action before rounding individual rows."""
        size = len(self.lower)
        matrix = tuple(
            tuple(self.lower[max(i, j)][min(i, j)] for j in range(size))
            for i in range(size)
        )
        transform = tuple(tuple(Fraction(float(value)) for value in row) for row in action)
        left = tuple(
            tuple(sum((a * b for a, b in zip(row, column, strict=True)), Fraction(0))
                  for column in zip(*matrix, strict=True))
            for row in transform
        )
        return ExactCovariance(tuple(
            tuple(sum((a * b for a, b in zip(row, other, strict=True)), Fraction(0))
                  for other in transform[:i + 1])
            for i, row in enumerate(left)
        ))

    @classmethod
    def combine(cls, parts: Sequence[tuple[ExactCovariance, Fraction]]) -> ExactCovariance:
        """Combine signed primitives with their exact count factors."""
        size = len(parts[0][0].lower)
        return cls(tuple(
            tuple(sum((part.lower[i][j] * factor for part, factor in parts), Fraction(0))
                  for j in range(i + 1))
            for i in range(size)
        ))

    def working(self) -> FloatArray:
        """Return the actual native entries, missing where unrepresentable."""
        size = len(self.lower)
        matrix = np.empty((size, size))
        for i, row in enumerate(self.lower):
            for j, value in enumerate(row):
                try:
                    rounded = _binary64(value, "working covariance")
                except FloatingPointError:
                    rounded = np.nan
                matrix[i, j] = matrix[j, i] = rounded
        return matrix

    def diagnostic(self) -> tuple[FloatArray, int]:
        """Common binary rescaling for relative spectral diagnostics."""
        largest = max(abs(value) for row in self.lower for value in row)
        exponent = largest.numerator.bit_length() - largest.denominator.bit_length() if largest else 0
        unit = _power_of_two(exponent)
        size = len(self.lower)
        matrix = np.empty((size, size))
        for i, row in enumerate(self.lower):
            for j, value in enumerate(row):
                matrix[i, j] = matrix[j, i] = float(value / unit)
        return matrix, exponent

    def diagonal(self) -> tuple[Fraction, ...]:
        """Include the sign of a diagonal entry outside native range."""
        return tuple(row[i] for i, row in enumerate(self.lower))

    def reported(self, order: OrderScale | None = None) -> FloatArray:
        """Map to coefficient units and round only the final covariance."""
        units = (Fraction(1),) * len(self.lower) if order is None else _reporting_units(order)
        if len(units) != len(self.lower):
            raise ValueError("covariance must have one row per coefficient")
        matrix = np.empty((len(units), len(units)))
        for i, row in enumerate(self.lower):
            for j, value in enumerate(row):
                entry = _binary64(value / (units[i] * units[j]), "reported covariance")
                matrix[i, j] = matrix[j, i] = entry
        return matrix

    def standard_errors(self, order: OrderScale | None = None) -> FloatArray:
        """Take the root in reported units independently of the matrix range."""
        units = (Fraction(1),) * len(self.lower) if order is None else _reporting_units(order)
        return np.array([
            _square_root(value / unit**2) if value >= 0 else np.nan
            for value, unit in zip(self.diagonal(), units, strict=True)
        ])


def _reporting_units(order: OrderScale) -> tuple[Fraction, ...]:
    omega = Fraction(order.omega or 1.0)
    return tuple(Fraction(float(value)) * omega for value in order.scale)


def gram_roundoff(gram: FloatArray, n_rows: int) -> FloatArray:
    """Conservative absolute bound using the nonnegative diagonal dot products."""
    # The count covers products and additions. The absolute allowance covers
    # rounding of subnormal intermediates, including backends treating them as zero.
    precision = 2 * n_rows * np.finfo(float).eps
    underflow = 2 * n_rows * np.finfo(float).tiny
    with np.errstate(over="ignore", invalid="ignore"):
        if precision >= 1:
            return np.full_like(gram, np.inf)
        norms = np.sqrt((np.diag(gram) + underflow) / (1 - precision))
        return (precision * norms[:, None]) * norms[None, :] + underflow


def gram_risk(rows: FloatArray, gram: FloatArray) -> tuple[bool, bool]:
    """Return whether contraction or earlier row mapping needs checking."""
    if not np.isfinite(gram).all():
        return True, True
    bound = gram_roundoff(gram, len(rows))
    suspects = np.argwhere(np.tril(np.abs(gram) <= bound))
    # Disjoint columns prove zero for the supplied rows. An earlier map can
    # round nonzero influence to zero, so retain the candidate pairs separately.
    overlap = any(np.any((rows[:, i] != 0) & (rows[:, j] != 0)) for i, j in suspects)
    return overlap, bool(len(suspects))


def reporting_boundary(matrix: FloatArray, order: OrderScale | None) -> bool:
    """Whether rounding in working units could change reported range."""
    if order is None:
        return False
    exponent = np.frexp(order.scale)[1] + math.frexp(abs(order.omega or 1.0))[1]
    reported = np.frexp(matrix)[1] - exponent[:, None] - exponent[None, :]
    return bool(np.any((matrix != 0) & ((reported <= -1020) | (reported >= 1020))))


def map_at_risk(source: ScoreMap | None, rows: FloatArray) -> bool:
    """Check whether a suspect sandwich can rely on the rounded mapped rows."""
    if source is None:
        return False
    scores, action = source
    tiny = np.finfo(float).tiny
    for column, coefficients in enumerate(action):
        active = np.flatnonzero(coefficients)
        if not active.size:
            continue
        mapped = rows[:, column]
        if active.size == 1:
            # No cancellation is possible. A structural zero in that score
            # also proves its mapped value is zero, regardless of other scores.
            values = scores[:, active[0]]
            if np.any((np.abs(mapped) < tiny) & (values != 0)):
                return True
            continue
        terms = scores[:, active]
        weights = coefficients[active]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            magnitude = np.abs(terms) @ np.abs(weights)
            bound = 2 * active.size * (np.finfo(float).eps * magnitude + tiny)
        positions = np.flatnonzero((np.abs(mapped) <= bound) & np.any(terms != 0, axis=1))
        if positions.size and _rounded_dot_changed(terms[positions], weights, mapped[positions]):
            return True
    return False


def _rounded_dot_changed(scores: FloatArray, weights: FloatArray, mapped: FloatArray) -> bool:
    """Check ambiguous mapped values against the exact binary64 products."""
    score_grid = _binary_lattice(scores)
    weight_grid = _binary_lattice(weights[:, None])
    if score_grid is not None and weight_grid is not None:
        grid = _lattice_product(score_grid, weight_grid)
        if grid is not None:
            integers, exponent = grid
            integers = integers[:, 0]
            with np.errstate(over="ignore", under="ignore"):
                scaled = np.ldexp(mapped, -exponent)
            return bool(np.any((scaled != integers) | ((mapped != 0) != (integers != 0))))

    coefficients = tuple(Fraction(float(value)) for value in weights)
    for row, rounded in zip(scores, mapped, strict=True):
        terms = (Fraction(float(value)) * coefficient
                 for value, coefficient in zip(row, coefficients, strict=True) if value)
        if sum(terms, Fraction(0)) != Fraction(float(rounded)):
            return True
    return False


def reported_influences(
    rows: FloatArray, order: OrderScale, source: ScoreMap | None,
) -> FloatArray:
    """Keep an exceptional score-map product in range until it is reported."""
    if (
        source is None or not np.any(np.abs(rows) < np.finfo(float).tiny)
        or not map_at_risk(source, rows)
    ):
        return order.influences(rows)
    scores, action = source
    units = _reporting_units(order)
    transform = tuple(
        tuple(Fraction(float(value)) / unit for value in row)
        for row, unit in zip(action, units, strict=True)
    )
    reported = np.empty_like(rows)
    for i, row in enumerate(scores):
        score = tuple(Fraction(float(value)) for value in row)
        for j, coefficients in enumerate(transform):
            value = sum((a * b for a, b in zip(score, coefficients, strict=True)), Fraction(0))
            reported[i, j] = _binary64(value, "reported influence")
    return reported


def _binary_lattice(values: FloatArray) -> tuple[FloatArray, int] | None:
    """Represent finite doubles as exact integer doubles in common binary units."""
    words = values.view(np.uint64)
    biased = (words >> 52) & 2047
    units = (words & ((1 << 52) - 1)) | ((biased != 0).astype(np.uint64) << 52)
    live = units != 0
    if not live.any():
        return values, 0
    significands = units[live]
    low_bit = significands & (~significands + 1)
    trailing = np.frexp(low_bit.astype(np.float64))[1] - 1
    exponent = int(np.min(np.maximum(biased[live], 1).astype(np.int64) - 1075 + trailing))
    _, upper = math.frexp(float(max(np.max(values), -np.min(values))))
    if upper - 1 - exponent > 52:
        return None
    return np.ldexp(values, -exponent), exponent


def _lattice_product(
    lhs: tuple[FloatArray, int], rhs: tuple[FloatArray, int],
) -> tuple[FloatArray, int] | None:
    left, a = lhs
    right, b = rhs
    left_bound = int(max(np.max(left), -np.min(left)))
    right_bound = int(max(np.max(right), -np.min(right)))
    # Every product and partial sum then fits as an exact integer in binary64.
    if left.shape[1] * left_bound * right_bound > 2**53:
        return None
    return left @ right, a + b


def _lattice_gram(
    rows: FloatArray, frequencies: FloatArray | None, multipliers: FloatArray | None,
) -> ExactCovariance | None:
    """Fast exact contraction for a common row factor and a proved integer grid."""
    factor = Fraction(1)
    if frequencies is not None:
        if (frequencies != frequencies[0]).any():
            return None
        factor /= int(frequencies[0])
    if multipliers is not None:
        if (multipliers != multipliers[0]).any():
            return None
        factor *= Fraction(float(multipliers[0]))
    encoded = _binary_lattice(rows)
    if encoded is None:
        return None
    integers, power = encoded
    found = _lattice_product((integers.T, power), encoded)
    if found is None:
        return None
    gram, exponent = found
    factor *= _power_of_two(exponent)
    return ExactCovariance(tuple(
        tuple(factor * int(gram[i, j]) for j in range(i + 1)) for i in range(len(gram))
    ))


def recover_hc(
    rows: FloatArray,
    gram: FloatArray,
    *,
    frequencies: FloatArray | None,
    multipliers: FloatArray | None,
    order: OrderScale | None = None,
    score_map: ScoreMap | None = None,
) -> ExactCovariance | None:
    """Recompute a suspect ordinary sandwich from the full accepted influence."""
    suspect, suspect_map = gram_risk(rows, gram)
    suspect = suspect or reporting_boundary(gram, order)
    if not (suspect or (suspect_map and map_at_risk(score_map, rows))):
        return None
    # Terms rounded out of normal mapped dots can survive in a small Gram
    # remainder. Replay from the original scores whenever the Gram needs it.
    if score_map is not None:
        scores, action = score_map
        return _exact_hc(scores, frequencies, multipliers).mapped(action)
    return _exact_hc(rows, frequencies, multipliers)


def _exact_hc(
    rows: FloatArray, frequencies: FloatArray | None, multipliers: FloatArray | None,
) -> ExactCovariance:
    """Contract the actual rows before applying a later exact change of units."""
    fast = _lattice_gram(rows, frequencies, multipliers)
    if fast is not None:
        return fast
    size = rows.shape[1]
    lower = [[Fraction(0) for _ in range(i + 1)] for i in range(size)]
    for position in np.flatnonzero(np.any(rows, axis=1)):
        row = rows[position]
        entries = [(int(i), Fraction(float(row[i]))) for i in np.flatnonzero(row)]
        multiplier = Fraction(1) if multipliers is None else Fraction(float(multipliers[position]))
        if frequencies is not None:
            multiplier /= int(frequencies[position])
        for index, (i, value) in enumerate(entries):
            for j, inner in entries[:index + 1]:
                lower[i][j] += multiplier * value * inner
    return ExactCovariance(tuple(tuple(row) for row in lower))


def exact_cluster_gram(rows: FloatArray, inverse: np.ndarray) -> ExactCovariance:
    """Contract one partition without rounding group sums or products."""
    size = rows.shape[1]
    lower = [[Fraction(0) for _ in range(i + 1)] for i in range(size)]
    order = np.argsort(inverse, kind="stable")
    labels = inverse[order]
    ends = np.r_[np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(order)]
    start = 0
    for end in ends:
        # A cluster contributes the outer product of its exact total.
        indices = order[start:end]
        totals = [
            sum((Fraction(float(value)) for value in rows[indices, col] if value), Fraction(0))
            for col in range(size)
        ]
        entries = [(i, value) for i, value in enumerate(totals) if value]
        for index, (i, value) in enumerate(entries):
            for j, inner in entries[:index + 1]:
                lower[i][j] += value * inner
        start = end
    return ExactCovariance(tuple(tuple(row) for row in lower))
