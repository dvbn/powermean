"""Weighted log least squares in an exact representation of the stored rows."""

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from powermean.fe._cancel_storage import FloatStorage
from powermean.model.log_exact import (
    ExactLogOrigin,
    _log_bases,
    _log_powers,
    _ratio_parts,
    _solve_rational,
)
from powermean.model.variance import FloatArray


@dataclass(frozen=True, slots=True)
class LogNormal:
    """The represented least-squares point and its action in reported coordinates."""

    origin: ExactLogOrigin
    inverse: tuple[tuple[Fraction, ...], ...]
    residual: FloatStorage = field(repr=False)
    weights: FloatStorage = field(repr=False)
    design_patterns: FloatStorage = field(repr=False)
    score_patterns: tuple[tuple[Fraction, bool], ...] = field(repr=False)
    pattern_index: np.ndarray = field(repr=False, compare=False)

    def projected(self, targets: FloatArray, active: np.ndarray) -> tuple[FloatArray, tuple[int, ...]]:
        """Project influence rows and identify targets with provably zero influence."""
        right = [list(map(Fraction, row)) for row in targets.tolist()]
        dual = [[sum(a*b for a, b in zip(row, target, strict=True)) for row in self.inverse]
                for target in right]
        values = np.empty((len(self.score_patterns), len(right)))
        zero = [True] * len(right)
        for i, (stored, (score, score_zero)) in enumerate(zip(
            self.design_patterns.view().tolist(), self.score_patterns, strict=True,
        )):
            row = list(map(Fraction, stored))
            for j, weights in enumerate(dual):
                action = sum(a*b for a, b in zip(row, weights, strict=True))
                values[i, j] = float(score * action)
                zero[j] &= score_zero or action == 0
        return values[self.pattern_index[active]], tuple(j for j, proved in enumerate(zero) if proved)


def _patterns(
    design: FloatArray, outcome: FloatArray, offset: FloatArray,
    exposure: FloatArray | None, weights: FloatArray,
) -> tuple[FloatArray, np.ndarray, np.ndarray] | None:
    """Coalesce identical stored rows in bounded blocks, preserving the inverse map."""
    n, k = design.shape
    block = max(1, 65536 // (k + 4))
    # This arithmetic is optional. Bound the rational work and the size of
    # the logarithm basis by the number of distinct inputs, after coalescing.
    capacity = max(1, 65536 // (k * (k + 3)))
    indices = np.empty(n, dtype=np.intp)
    stored: dict[tuple[float, ...], int] = {}
    totals: list[int] = []
    for start in range(0, n, block):
        section = slice(start, start + block)
        divisor = np.ones(len(outcome[section])) if exposure is None else exposure[section]
        packed = np.column_stack((
            design[section], outcome[section], offset[section], divisor, weights[section],
        ))
        rows, old, count = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
        mapping = np.empty(len(rows), dtype=np.intp)
        for j, (row, copies) in enumerate(zip(rows.tolist(), count, strict=True)):
            key = tuple(row)
            pos = stored.get(key)
            if pos is None:
                if len(stored) >= capacity:
                    return None
                pos = stored[key] = len(stored)
                totals.append(0)
            totals[pos] += int(copies)
            mapping[j] = pos
        indices[section] = mapping[old.reshape(-1)]
    return np.array(tuple(stored)), np.asarray(totals, dtype=np.intp), indices


def _normal_rows(
    design: list[list[Fraction]], targets: list[list[Fraction]], weights: list[Fraction],
) -> tuple[tuple[Fraction, ...], ...] | None:
    """Accumulate the exact weighted bread and symbolic log-response moments."""
    k = len(design[0])
    width = k + len(targets[0])
    moments = [[Fraction(0) for _ in range(width)] for _ in range(k)]
    for row, target, weight in zip(design, targets, weights, strict=True):
        if not weight:
            continue
        right = (*row, *target)
        for j, x in enumerate(row):
            if x:
                wx = weight * x
                for l, value in enumerate(right):
                    if value:
                        moments[j][l] += wx * value
    for j, row in enumerate(moments):
        row.extend(Fraction(j == i) for i in range(k))
    return _solve_rational(moments)


def log_normal(
    design: FloatArray, outcome: FloatArray, offset: FloatArray, weights: FloatArray,
    *, exposure: FloatArray | None = None,
) -> LogNormal | None:
    """Project the stored log outcomes, keeping their logarithms as separate terms.

    The design, weights and log powers are exact rationals. The same linear
    operator acts on each symbolic response. Form a row's log combination
    before evaluating it, so a genuine zero stays zero even when it depends
    on a common transcendental level.
    """
    packed = _patterns(design, outcome, offset, exposure, weights)
    if packed is None:
        return None
    rows, count, indices = packed
    k = design.shape[1]
    y, o, e, a = rows[:, k:].T
    raw = _ratio_parts(y, e)
    levels = np.unique(np.concatenate(raw[:2]))
    # The pairwise gcd work precedes the rational normal solve.
    if levels.size**2 + k*len(rows)*(k+levels.size) > 65536:
        return None
    bases = _log_bases(levels)
    powers = _log_powers(raw, bases)
    assert powers is not None
    if k*len(rows)*(k+powers.shape[1]) > 65536:
        return None
    x = [list(map(Fraction, row)) for row in rows[:, :k].tolist()]
    target = [list(map(Fraction, row)) for row in np.column_stack((-o, powers)).tolist()]
    weight = [int(c)*Fraction(w) for c, w in zip(count, a, strict=True)]
    action = _normal_rows(x, target, weight)
    if action is None:
        return None
    origin = ExactLogOrigin((2., *map(float, bases)), tuple(row[:-k] for row in action))
    affine = tuple(zip(*origin.coefficients, strict=True))
    residuals = []
    score_patterns = []
    for row, response, w in zip(x, target, a, strict=True):
        components = [
            value - sum(b*z for b, z in zip(term, row, strict=True))
            for value, term in zip(response, affine, strict=True)
        ]
        value = sum(x*t for x, t in zip(components, origin.terms, strict=True))
        bound = sum(abs(x)*t for x, t in zip(components, origin.term_radius, strict=True))
        try:
            lower, upper = float(value-bound), float(value+bound)
        except OverflowError:
            return None
        if lower != upper:
            return None
        residuals.append(lower)
        score_patterns.append((Fraction(float(w))*Fraction(lower), w == 0. or not any(components)))
    return LogNormal(
        origin,
        tuple(row[-k:] for row in action),
        FloatStorage.store(np.asarray(residuals, dtype=np.float64)[indices]),
        FloatStorage.store(weights),
        FloatStorage.store(rows[:, :k]),
        tuple(score_patterns),
        np.frombuffer(indices.tobytes(), dtype=indices.dtype),
    )
