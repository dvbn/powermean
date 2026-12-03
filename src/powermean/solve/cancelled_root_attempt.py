"""One nonsymmetric H delta=S attempt with fixed-SPD difference Armijo merit.

Design 02.5.3/5.7: equilibrated LU, explicit native gradient control and bounded
backtracking; fresh final certification belongs to the stage orchestrator.  The
iteration is the shared kernel of :mod:`powermean.solve.root_kernel`, step for step;
this module supplies its cancelled seams: the fresh identified equations of the
capture, the materialized actual negative Jacobian solved by equilibrated LU, and the
dense whitening by the fixed merit factor, with the work labels of the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from powermean.fe._cancel_storage import FloatStorage, finite_product
from powermean.fe.admission_records import WorkLog
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    cancelled_score_unit,
)
from powermean.solve.assessment import CertificateControls
from powermean.solve.cancelled_certificate import CancelledScaleProvider, newton_factor
from powermean.solve.cancelled_merit import FixedMerit
from powermean.solve.cancelled_operator import AttemptBounds
from powermean.solve.cancelled_records import (
    CancelledCertificate,
    RootAttemptRecord,
    RootOptions,
)
from powermean.solve.convergence import Certification
from powermean.solve.mixed_absorbed import MixedNewton
from powermean.solve.options import SolverOptions
from powermean.solve.root_kernel import (
    RootBudget,
    RootKernel,
    run_root_attempt,
)
from powermean.systems.admitted import CapturedFit
from powermean.systems.identified import IdentifiedState

# The name under which the cancelled stages construct their budgets.
_RootBudget = RootBudget


@dataclass(frozen=True)
class _RootContext:
    """Shared solver context for root-Newton attempts and stages."""

    capture: CapturedFit
    merit: FixedMerit
    options: SolverOptions
    root_options: RootOptions
    controls: CertificateControls
    bounds: AttemptBounds
    reported: CancelledScaleProvider
    budget: RootBudget
    iter_budget: RootBudget
    initializer_certified: bool
    work: WorkLog
    history: list[CancelledCertificate]
    mixed: MixedNewton | None = None
    certification: Certification = "full"
    precision_target: CancelledFamily | None = None
    precision_points: list[FloatStorage] | None = None


def _newton_direction(
    ctx: _RootContext, state: IdentifiedState, score_tolerance: float
) -> FloatArray:
    """Compute the nonsymmetric root-Newton step ``H delta = S``."""
    mixed = ctx.mixed
    if mixed is not None:
        iterative = ctx.work.run(
            "root_absorbed_direction", lambda: mixed.direction(state, score_tolerance)
        )
        if iterative is not None:
            return iterative
    factor = newton_factor(state, ctx.work, ctx.options.rcond_min)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return finite_product(
            ctx.work.run(
                "root_direction_solve",
                lambda: factor.solve(state.score),
            )
        )


def root_kernel(ctx: _RootContext) -> RootKernel[IdentifiedState]:
    """The shared kernel with the cancelled seams of ``ctx`` and its live budget."""
    # The native score and its correction check use the same outcome unit.
    unit = cancelled_score_unit(ctx.capture.z, ctx.capture.obs_weights)
    score_tolerance = ctx.options.gradient_tol * unit

    latest_target: IdentifiedState | None = None

    def equations(theta: FloatArray, variance: CancelledFamily) -> IdentifiedState:
        nonlocal latest_target
        state = ctx.capture.equations(theta, variance=variance)
        latest_target = state if ctx.precision_target == variance else None
        return state

    def direction(state: IdentifiedState) -> FloatArray:
        if state is latest_target and ctx.precision_points is not None:
            ctx.precision_points.append(state._theta)
        return _newton_direction(ctx, state, score_tolerance)

    # The kernel's native criterion compares max |S| with gradient_tol, and the
    # cancelled moment is linear in the outcome: the tolerance is read in that unit,
    # so that the attempt stops at the same step whatever the unit (ruling 68).
    return RootKernel(
        equations,
        direction,
        ctx.merit.whiten,
        replace(ctx.options, gradient_tol=score_tolerance),
        ctx.root_options,
        ctx.budget,
        ctx.work,
        require_native_stop=ctx.certification == "convergence",
    )


def _run_root_attempt(
    ctx: _RootContext,
    stage_variance: CancelledFamily,
    start_theta: FloatArray,
    *,
    max_iter: int,
) -> RootAttemptRecord:
    """Execute one damped nonsymmetric root-Newton attempt on ``stage_variance``."""
    return run_root_attempt(
        root_kernel(ctx), stage_variance, start_theta, max_iter=max_iter
    )
