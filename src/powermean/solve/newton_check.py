"""One unapplied original-Jacobian correction at a reported native endpoint.

This is the index-step part of the existing strict certificate, on its own.
It adds no condition-number, score-whitening or coefficient/SE gate. A failed
action is a named failed required equation; it never starts another fit or root search.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from powermean.model.variance import FloatArray
from powermean.solve.convergence import EquationCheck
from powermean.solve.quantities import root_mean_square

# The original-equation relative check already used by GammaInverse. There is
# deliberately no absolute floor: a tiny score can require a large correction.
ACTION_RTOL = 1e-10
NAME = "one more Newton step"
UNITS = "RMS original-row fitted-index correction"


def failed(tolerance: float, reason: str) -> EquationCheck:
    """An unavailable actual action cannot stand for a measured zero step."""
    return EquationCheck(NAME, float("nan"), UNITS, tolerance, reason)


def index_check(
    change: FloatArray, multiplicity: FloatArray, tolerance: float
) -> EquationCheck:
    """Measure the unchanged full-certificate RMS, without updating the point."""
    if not np.isfinite(change).all():
        return failed(tolerance, "the original-index Newton correction is not finite")
    return EquationCheck(NAME, root_mean_square(change, multiplicity), UNITS, tolerance)


def checked_action(
    score: FloatArray,
    correction: FloatArray,
    actual: Callable[[FloatArray], FloatArray],
) -> FloatArray:
    """Require the true forward Jacobian equation in its original small units."""
    if not np.isfinite(correction).all():
        raise FloatingPointError("the original Newton action is not finite")
    achieved = actual(correction)
    if not np.isfinite(achieved).all():
        raise FloatingPointError("the original Newton action replay is not finite")
    scale = max(
        float(np.max(np.abs(score), initial=0.0)),
        float(np.max(np.abs(achieved), initial=0.0)),
    )
    error = float(np.max(np.abs(achieved - score), initial=0.0))
    if (error != 0.0 if scale == 0.0 else error / scale > ACTION_RTOL):
        raise FloatingPointError(
            "the original Newton action misses its relative equation bound "
            f"(error={error!r}, scale={scale!r}, relative bound={ACTION_RTOL!r})"
        )
    return correction


def dense_action(matrix: FloatArray, score: FloatArray) -> FloatArray:
    """One equilibrated solve, without estimating or gating global conditioning."""
    if not score.size:
        return np.zeros_like(score)
    scale = np.sqrt(
        np.maximum(np.max(np.abs(matrix), axis=0), np.max(np.abs(matrix), axis=1))
    )
    if not np.isfinite(scale).all() or not (scale > 0).all():
        raise FloatingPointError("the original Newton matrix has no finite nonzero scale")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        scaled = (matrix / scale[:, None]) / scale[None, :]
        correction = np.linalg.solve(scaled, score / scale) / scale
    return checked_action(score, correction, lambda value: matrix @ value)


def dense_check(
    matrix: FloatArray | Callable[[], FloatArray],
    score: FloatArray | Callable[[], FloatArray],
    design: FloatArray,
    multiplicity: FloatArray,
    tolerance: float,
    *,
    inverse: FloatArray | None = None,
) -> EquationCheck:
    """Reuse a same-point observed inference map, else solve its small matrix."""
    try:
        matrix = matrix() if callable(matrix) else matrix
        score = score() if callable(score) else score
        correction = None
        if inverse is not None:
            try:
                correction = checked_action(
                    score, inverse @ score, lambda value: matrix @ value
                )
            except FloatingPointError:
                pass  # A declined rounded map leaves the original solve available.
        if correction is None:
            correction = dense_action(matrix, score)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            change = design @ correction
        return index_check(change, multiplicity, tolerance)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        return failed(tolerance, f"original Newton action unavailable: {error}")
