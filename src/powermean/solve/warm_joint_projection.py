"""Checked positive-curvature WLS inner projections for the shared Newton solve.

Native LSMR offers coefficients only. Each offered slope point receives the
original fresh group-mean check once. The RHS uses the complete original cold
predicate, exact relative forcing and guarded native residual. A declined offer
leaves the original recurrence and its own sweep budget available. Zero curvature
never divides away a signed RHS row. No FE factor or nonlinear profile is formed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from powermean.fe.absorb import AbsorptionResult, AbsorptionState, _result, absorb
from powermean.fe.absorb_acceleration import CONVERGED, Outcome, Work, evaluate_point
from powermean.fe.absorb_numeric import (
    InputReductions,
    PreparedWeights,
    _input_reductions,
    checked_quotient,
    zero_coefficients,
)
from powermean.model.variance import FloatArray
from powermean.solve import absorbed_rhs as rhs
from powermean.solve.warm_joint_native import (
    NativeProjection,
    NativeStep,
    NativeWork,
    _seed,
)

_LIMIT = 80
_EPS = float(np.finfo(np.float64).eps)
_NATIVE_ERRORS = (FloatingPointError, RuntimeError, ValueError, TypeError, MemoryError)


@dataclass(frozen=True)
class ProjectionControls:
    """The origin's original absolute, relative, guard and sweep controls."""

    tolerance: float
    forcing: float
    guard: rhs.RHSGuard
    max_sweeps: int
    acceleration: bool


@dataclass(frozen=True)
class SlopeControls:
    """The admitted reduced caller's actual slope projection limits."""

    tolerance: float
    max_sweeps: int
    acceleration: bool


@dataclass(frozen=True, eq=False)
class JointProjection:
    """Actual projection outcomes/work, never a root or existence verdict."""

    slopes: AbsorptionResult | None
    rhs: rhs.RHSResult | None
    native: NativeWork


def _rhs_result(
    outcome: rhs._Outcome,
    target: rhs._Target,
    controls: ProjectionControls,
    extra: Work,
) -> rhs.RHSResult:
    """Combine actual original checks; keep LSMR counts in their own record."""
    point = outcome.point
    return rhs.RHSResult(
        point.h[:, 0],
        point.u[:, 0],
        tuple(a[:, 0] for a in point.alpha),
        point.check,
        point.native,
        outcome.status,
        outcome.reason,
        target.tolerance,
        target.forcing,
        target.initial,
        target.guard,
        controls.max_sweeps,
        controls.acceleration,
        outcome.work.checked(extra.diagnostic_passes),
    )


def _fallback(
    right: FloatArray,
    prepared: PreparedWeights,
    target: rhs._Target,
    controls: ProjectionControls,
    cold: tuple[rhs._Point, Work],
) -> rhs._Outcome:
    """Resume the original cold solve after its already completed failed check."""
    run = (
        rhs._conjugate_gradient
        if controls.acceleration and prepared.n_blocks > 1
        else rhs._sweeps
    )
    return run(
        right,
        prepared,
        cold[0],
        target=target,
        max_sweeps=controls.max_sweeps,
        _checked_cold=cold,
    )


def _rhs_offer(
    step: NativeStep,
    right: FloatArray,
    prepared: PreparedWeights,
    target: rhs._Target,
) -> tuple[rhs._Outcome | None, Work, str]:
    """Offer direct native lifts only after the complete cold predicate failed."""
    if not (prepared.weights > 0).all():
        return None, Work(), "zero curvature uses the undivided original RHS"
    solver = step.solver()
    if solver is None:
        return None, Work(), ""
    work = Work()
    try:
        working = checked_quotient(right[:, 0], prepared.weights, "native RHS")
        peak = max(1.0, float(np.max(np.abs(working))))
        tolerance = max(8 * _EPS, min(1e-3, target.tolerance * 0.01 / peak))
        for _ in range(2):
            alpha = step.projection.rhs(
                solver, working, tolerance=tolerance, limit=_LIMIT, calls=step.calls
            )
            point = rhs._evaluate(right, prepared, alpha)
            work = work.checked(point.passes)
            outcome, _, work = rhs._settled(prepared, point, work, target)
            if outcome is not None:
                if outcome.status == CONVERGED:
                    return outcome, work, ""
                return None, work, f"native RHS declined: {outcome.reason}"
            tolerance = max(8 * _EPS, min(tolerance * 0.001, 1e-12))
    except _NATIVE_ERRORS as error:
        return None, work, f"native RHS declined: {error}"
    return None, work, "native RHS did not meet the original forcing bounds"


def _full_rhs(
    step: NativeStep,
    prepared: PreparedWeights,
    right: FloatArray,
    controls: ProjectionControls,
) -> tuple[rhs.RHSResult, str]:
    """Run the original cold check once, before native setup and before fallback."""
    start = rhs._evaluate(right, prepared, zero_coefficients(prepared.grouping, 1))
    initial = None if start.check is None else start.check.maximum
    target = rhs._Target(
        controls.tolerance, controls.forcing, initial or 0.0, controls.guard
    )
    cold_work = Work().checked(start.passes)
    settled, point, cold_work = rhs._settled(prepared, start, cold_work, target)
    if settled is not None:
        result = _rhs_result(settled, target, controls, Work())
        return (replace(result, initial=None) if initial is None else result), ""
    offered, extra, refusal = _rhs_offer(step, right, prepared, target)
    if offered is not None:
        return _rhs_result(offered, target, controls, cold_work), refusal
    fallback = _fallback(right, prepared, target, controls, (point, cold_work))
    return _rhs_result(fallback, target, controls, extra), refusal


def _checked_warm_slopes(
    step: NativeStep,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: ProjectionControls | SlopeControls,
    seed: AbsorptionState,
) -> tuple[AbsorptionResult | None, Work, InputReductions | None]:
    """Check the inbound seed before setting up a solver at the current metric."""
    work = Work()
    inputs = None
    columns = step.projection.columns
    if prepared.grouping is not step.projection.grouping:
        return None, work, inputs
    try:
        coefficients = _seed(prepared.grouping, columns, seed)
        assert coefficients is not None
        inputs = _input_reductions(prepared)
        point = evaluate_point(values, coefficients, prepared, _inputs=inputs)
        work = work.checked(point.passes)
        if point.check is not None and point.check.passing(controls.tolerance).all():
            result = _result(
                Outcome(point, CONVERGED, "", work),
                prepared,
                columns,
                controls.tolerance,
                controls.acceleration,
            )
            return result, work, inputs
    except _NATIVE_ERRORS:
        # The original offer and fallback still receive the same inbound seed.
        pass
    return None, work, inputs


def _native_slope_schedule(
    step: NativeStep,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: ProjectionControls | SlopeControls,
    seed: AbsorptionState | None,
    *,
    work: Work,
    inputs: InputReductions | None,
) -> tuple[AbsorptionResult | None, int, str]:
    """Try the tighter offer once, then keep the original schedule after a decline."""
    solver = step.solver()
    if solver is None:
        return None, work.diagnostic_passes, ""
    try:
        if inputs is None:
            inputs = _input_reductions(prepared)
        projection = step.projection
        loose = float(max(1e-5, min(1e-2, np.sqrt(controls.tolerance))))
        tight = max(8 * _EPS, min(loose * 0.001, controls.tolerance * 0.01))
        offers: tuple[tuple[float, bool], ...] = ((loose, False), (tight, False))
        if projection.tight_slopes_first:
            offers = ((tight, True), *offers)
        for tolerance, tight_first in offers:
            try:
                trial = projection.slopes(
                    solver,
                    values,
                    seed,
                    tolerance=tolerance,
                    limit=_LIMIT,
                    calls=step.calls,
                )
                point = evaluate_point(
                    values, trial.coefficients, prepared, _inputs=inputs
                )
                work = work.checked(point.passes)
                if (
                    point.check is not None
                    and point.check.passing(controls.tolerance).all()
                ):
                    accepted = Outcome(point, CONVERGED, "", work)
                    return (
                        _result(
                            accepted,
                            prepared,
                            projection.columns,
                            controls.tolerance,
                            controls.acceleration,
                        ),
                        0,
                        "",
                    )
            except _NATIVE_ERRORS:
                if not tight_first:
                    raise
            else:
                if not tight_first:
                    if point.check is None:
                        return (
                            None,
                            work.diagnostic_passes,
                            point.failure or "native slope check refused",
                        )
                    seed = trial
                    continue
            # Keep the original seed for the stock schedule and skip further offers
            # of this kind on the fit's projection.
            projection.tight_slopes_first = False
    except _NATIVE_ERRORS as error:
        return None, work.diagnostic_passes, f"native slopes declined: {error}"
    return (
        None,
        work.diagnostic_passes,
        "native slopes did not meet original group means",
    )


def _slope_offer(
    step: NativeStep,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: ProjectionControls | SlopeControls,
    seed: AbsorptionState | None,
) -> tuple[AbsorptionResult | None, int, str]:
    """Check the inbound seed first, then offer a freshly checked native lift."""
    work = Work()
    inputs = None
    if seed is not None:
        warm_result, work, inputs = _checked_warm_slopes(
            step, values, prepared, controls, seed
        )
        if warm_result is not None:
            return warm_result, 0, ""
    return _native_slope_schedule(
        step, values, prepared, controls, seed, work=work, inputs=inputs
    )


def _slopes(
    step: NativeStep,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: ProjectionControls | SlopeControls,
    state: AbsorptionState | None,
) -> tuple[AbsorptionResult | None, str]:
    """A failed offer leaves the caller's original seed and full budget intact."""
    if not step.projection.columns:
        return None, ""
    seed = state if (prepared.weights > 0).all() else None
    offered, passes, refusal = _slope_offer(step, values, prepared, controls, seed)
    if offered is not None:
        return offered, refusal
    found = absorb(
        values,
        prepared,
        step.projection.columns,
        tolerance=controls.tolerance,
        max_sweeps=controls.max_sweeps,
        acceleration=controls.acceleration,
        state=seed,
    )
    return replace(found, diagnostic_passes=found.diagnostic_passes + passes), refusal


def _validate(
    native: NativeProjection,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: ProjectionControls,
) -> ProjectionControls:
    """Validate original controls before any native allocation or call."""
    if prepared.grouping is not native.grouping:
        raise ValueError("native projection belongs to another grouping")
    if values.shape != (prepared.n_rows, len(native.columns)):
        raise ValueError("native slope projection has other rows/columns")
    if not np.isfinite(values).all():
        raise FloatingPointError("native slope values are not finite")
    if type(controls.guard) is not rhs.RHSGuard:
        raise ValueError("native projection requires the actual RHS guard")
    return replace(
        controls,
        tolerance=rhs._tolerance(controls.tolerance),
        forcing=rhs._forcing(controls.forcing),
        max_sweeps=rhs._budget(controls.max_sweeps),
        acceleration=rhs._flag(controls.acceleration),
    )


def project(
    native: NativeProjection,
    values: FloatArray,
    prepared: PreparedWeights,
    b: FloatArray,
    controls: ProjectionControls,
    *,
    state: AbsorptionState | None = None,
) -> JointProjection:
    """Project on actual C, preserving original predicates and fallback.

    LSMR work is separate from block sweeps. The shared solver's caller retains
    explicit inner-control overrides until native budgets are qualified; this
    helper does not reinterpret those controls or choose an outer solver.
    """
    controls = _validate(native, values, prepared, controls)
    right = rhs._right(b, prepared.n_rows)
    step = NativeStep(native, prepared.weights)
    slopes, refusal = _slopes(step, values, prepared, controls, state)
    if slopes is not None and not slopes.converged:
        return JointProjection(slopes, None, step.work(refusal))
    result, right_refusal = _full_rhs(step, prepared, right, controls)
    reason = "; ".join(filter(None, (refusal, right_refusal)))
    return JointProjection(slopes, result, step.work(reason))
