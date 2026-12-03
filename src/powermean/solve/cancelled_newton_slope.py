"""Observed slope elimination for an unapplied mixed Newton action.

Only the true forward slope columns are formed. The retained Schur equation
stays matrix-free, with the existing positive sweep as a preconditioner. No
symmetrization, FE-square matrix, fitted-point update or inference gate enters.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator

from powermean.fe.admission_records import WorkLog
from powermean.model.variance import CancelledFamily, FloatArray, PowerVariance
from powermean.solve.cancelled_gamma import (
    _CG_TOLERANCE, GammaInverse, bounded_gmres, inverse_available,
)
from powermean.solve.m1_options import AbsorbedOptions
from powermean.systems.identified import IdentifiedState


def available(state: IdentifiedState, controls: AbsorbedOptions | None) -> bool:
    """The existing selected mixed chart with slopes and an eligible sweep."""
    return bool(
        state.design.n_slopes_identified
        and state.design.n_retained_identified
        and controls is not None and inverse_available(state.design, controls)
    )


def solve(
    state: IdentifiedState, controls: AbsorbedOptions, variance: CancelledFamily,
    work: WorkLog,
) -> tuple[FloatArray, GammaInverse]:
    """Eliminate the actual observed slope block, then recover original coordinates."""
    design, score = state.design, state.score
    s, d = design.n_slopes_identified, design.n_identified
    r = d - s
    panel, unit = np.empty((d, s)), np.zeros(d)

    def forward(value: FloatArray) -> FloatArray:
        return work.run("newton_check_forward", lambda: state.jac_vec(value))

    for j in range(s):
        unit[j] = 1.0
        panel[:, j] = forward(unit)
        unit[j] = 0.0
    a, coupling = panel[:s], panel[s:]
    scale = np.sqrt(np.maximum(np.max(np.abs(a), axis=0), np.max(np.abs(a), axis=1)))
    if not np.isfinite(scale).all() or not (scale > 0.0).all():
        raise FloatingPointError("the observed slope block has no finite nonzero scale")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        scaled = (a / scale[:, None]) / scale[None, :]
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            factor = work.run(
                "newton_check_observed_slope_lu", lambda: lu_factor(scaled, check_finite=True),
            )

    def slope(right: FloatArray) -> FloatArray:
        def action() -> FloatArray:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                found = lu_solve(factor, right / scale, check_finite=True) / scale
            if not np.isfinite(found).all():
                raise FloatingPointError("the observed slope action is not finite")
            return found
        return work.run("newton_check_observed_slope_solve", action)

    remainder = score[s:] - coupling @ slope(score[:s])
    rows = state.full_state
    weights = rows.k if bool((rows.k > 0.0).all()) else (
        rows.pi * rows.group_t[design.structure.sorted_codes]
    )
    inverse = work.run(
        "newton_check_preconditioner",
        lambda: GammaInverse(
            design, weights, controls.absorb_max_sweeps,
            weight=None if variance == PowerVariance(2) else weights,
        ),
    )
    empty = np.zeros(s)

    def schur(value: FloatArray) -> FloatArray:
        image = forward(np.concatenate((empty, value)))
        return image[s:] - coupling @ slope(image[:s])

    def precondition(value: FloatArray) -> FloatArray:
        # One existing full sweep with zero slope RHS, including its first and
        # last small positive slope solves. Neither nested CG nor LU of FEs.
        return work.run(
            "newton_check_restricted_sweep",
            lambda: inverse.sweep(np.concatenate((empty, value)))[s:],
        )

    maximum = float(np.max(np.abs(remainder), initial=0.0))
    retained = np.zeros(r)
    if maximum:
        normalized = remainder / maximum
        if not np.isfinite(normalized).all() or np.any((remainder != 0.0) & (normalized == 0.0)):
            raise FloatingPointError("the reduced RHS lost a represented nonzero coordinate")
        retained, status, _ = work.run(
            "newton_check_reduced_gmres",
            lambda: bounded_gmres(
                LinearOperator((r, r), matvec=schur, dtype=np.float64), normalized,
                LinearOperator((r, r), matvec=precondition, dtype=np.float64),
                rtol=_CG_TOLERANCE, limit=inverse.limit,
            ),
        )
        if status != 0 or not np.isfinite(retained).all():
            raise FloatingPointError(f"the observed retained action is unresolved (GMRES {status})")
        scaled_retained = retained * maximum
        if np.any((retained != 0.0) & (scaled_retained == 0.0)):
            raise FloatingPointError("the retained action lost a represented nonzero coordinate")
        retained = scaled_retained
    image = forward(np.concatenate((empty, retained)))
    correction = np.concatenate((slope(score[:s] - image[:s]), retained))
    if not np.isfinite(correction).all():
        raise FloatingPointError("the recovered original Newton action is not finite")
    return correction, inverse
