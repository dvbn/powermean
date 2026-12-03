"""Nonsymmetric root-Newton solver for general cancelled working variances.

The attempt, the stage retry and the continuation schedule are the shared kernel of
:mod:`powermean.solve.root_kernel`, step for step; this module supplies the cancelled
certification of stage points and keeps the solver's records and its order of work.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    NB2Variance,
    PowerVariance,
)
from powermean.solve.assessment import Assessment, certificate_controls
from powermean.solve.cancelled_certificate import (
    CancelledEndpoint,
    CancelledScaleProvider,
    CertifiedCancelledPoint,
    certify_cancelled,
    failed_root_result,
    root_initializer,
)
from powermean.solve.cancelled_convergence import ReplayedCancelledPoint, replay
from powermean.solve.cancelled_gamma_support import GammaSupport
from powermean.solve.cancelled_merit import FixedMerit
from powermean.solve.cancelled_operator import AttemptBounds
from powermean.solve.cancelled_ppml_origin import ppml_continuation
from powermean.solve.cancelled_records import (
    CONTINUATION_POLICIES,
    MERIT_METRICS,
    CancelledCertificate,
    ContinuationPolicy,
    MeritMetric,
    RootAttemptRecord,
    RootExecutionBounds,
    RootInitializerRecord,
    RootOptions,
    RootSolveResult,
    RootStageRecord,
    resolve_absorbed_options,
    resolve_root_options,
)
from powermean.solve.cancelled_root_attempt import (
    _RootBudget,
    _RootContext,
    _run_root_attempt,
    root_kernel,
)
from powermean.solve.convergence import Certification
from powermean.solve.mixed_absorbed import MixedNewton
from powermean.solve.newton_trace import NativeReason
from powermean.solve.options import SolverOptions
from powermean.solve.root_kernel import (
    RootRun,
    StageOutcome,
    run_continuation,
    run_root_stage,
)
from powermean.solve.status import Status
from powermean.systems.admitted import CapturedFit
from powermean.systems.identified import IdentifiedState

__all__ = [
    "CONTINUATION_POLICIES",
    "MERIT_METRICS",
    "ContinuationPolicy",
    "MeritMetric",
    "RootAttemptRecord",
    "RootExecutionBounds",
    "RootInitializerRecord",
    "RootOptions",
    "RootSolveResult",
    "RootStageRecord",
    "resolve_root_options",
    "solve_cancelled_root",
]

# The ``tau`` of the cancelled solver's certified initializer, its Gamma start.
GAMMA_ORIGIN = 2.0


def _certify_stage_point(
    ctx: _RootContext, stage_variance: CancelledFamily, point: FloatArray
) -> CertifiedCancelledPoint:
    """Certify a stage point on ``stage_variance`` with the fixed merit metric."""
    certified = certify_cancelled(
        ctx.capture,
        point,
        ctx.controls,
        bounds=ctx.bounds,
        reported=ctx.reported,
        work=ctx.work,
        variance=stage_variance,
        merit_cholesky=ctx.merit.lower,
        merit_metric=ctx.root_options.merit_metric,
    )
    ctx.history.append(certified.certificate)
    return certified


@dataclass(frozen=True, eq=False)
class _StageCertifier:
    """The cancelled certification of stage points, as the shared kernel reads it."""

    ctx: _RootContext

    def certify(
        self, variance: CancelledFamily, point: FloatArray
    ) -> CertifiedCancelledPoint:
        """Certify ``point`` on ``variance``, recorded in the solve's history."""
        return _certify_stage_point(self.ctx, variance, point)

    def accepted(self, certified: CancelledEndpoint) -> bool:
        """Whether the original point passes all gates at either level."""
        return certified.accepted

    def assessment(self, certified: CancelledEndpoint) -> Assessment:
        """The existing retry arithmetic of the certificate."""
        if isinstance(certified, ReplayedCancelledPoint):
            raise ValueError("native stage does not perform certificate assessment")
        return certified.certificate.assessment()

    def status(self, certified: CancelledEndpoint, native: NativeReason) -> Status:
        """The existing status precedence of the certificate."""
        if isinstance(certified, ReplayedCancelledPoint):
            return certified.status
        return certified.certificate.status(native)

    def point(self, certified: CancelledEndpoint) -> FloatArray:
        """The identified point that the certificate assessed."""
        return certified.point


def _root_run(ctx: _RootContext) -> RootRun[IdentifiedState, CancelledEndpoint]:
    """The shared kernel's run over the live budgets and history of ``ctx``."""

    def attempt(
        variance: CancelledFamily, point: FloatArray, max_iter: int
    ) -> RootAttemptRecord:
        return _run_root_attempt(ctx, variance, point, max_iter=max_iter)

    def stage(
        variance: CancelledFamily, point: FloatArray
    ) -> StageOutcome[CancelledEndpoint]:
        record = _run_root_stage(ctx, variance, point)
        return StageOutcome(
            record.variance,
            record.attempts,
            record.retained,
            record.certified,
            record.status,
            record.iterations,
            record.evaluations,
        )

    def stage_replay(
        variance: CancelledFamily, point: FloatArray, native: NativeReason
    ) -> tuple[CancelledEndpoint, Status]:
        endpoint = replay(
            ctx.capture,
            point,
            variance,
            native,
            equation="root",
            gradient_tol=ctx.options.gradient_tol,
            work=ctx.work,
        )
        return endpoint, endpoint.status

    return RootRun(
        root_kernel(ctx),
        ctx.iter_budget,
        _StageCertifier(ctx),
        ctx.initializer_certified,
        attempt,
        stage,
        native_admission=ctx.certification == "convergence",
        replay=stage_replay if ctx.certification == "convergence" else None,
    )


def _stage_record(outcome: StageOutcome[CancelledEndpoint]) -> RootStageRecord:
    """The cancelled record of one stage outcome, field for field."""
    return RootStageRecord(
        outcome.variance,
        outcome.attempts,
        outcome.retained,
        outcome.certified,
        outcome.status,
        outcome.iterations,
        outcome.evaluations,
    )


def _run_root_stage(
    ctx: _RootContext, stage_variance: CancelledFamily, start_theta: FloatArray
) -> RootStageRecord:
    """Run one root-Newton stage (including optional retry) and certify."""
    return _stage_record(run_root_stage(_root_run(ctx), stage_variance, start_theta))


def _run_continuation_fallback(
    ctx: _RootContext,
    target_variance: CancelledFamily,
    theta_start: FloatArray,
    direct: RootStageRecord,
    *,
    automatic: bool = False,
) -> tuple[tuple[RootStageRecord, ...], RootStageRecord, bool]:
    """Execute the lazy continuation schedule from ``theta_start`` when applicable."""
    opened = StageOutcome(
        direct.variance,
        direct.attempts,
        direct.retained,
        direct.certified,
        direct.status,
        direct.iterations,
        direct.evaluations,
    )
    stages, final, used = run_continuation(
        _root_run(ctx),
        target_variance,
        theta_start,
        opened,
        origin=GAMMA_ORIGIN,
        refine=True,
    )
    if (
        automatic
        and final.status != "equation_check_failed"
        and not final.certified.accepted
        and ctx.root_options.continuation == "fallback"
        and (not ctx.initializer_certified or isinstance(target_variance, NB2Variance))
        and ctx.budget.used < ctx.budget.limit
        and ctx.iter_budget.used < ctx.iter_budget.limit
    ):
        stages, final, used = ppml_continuation(
            _root_run(ctx), target_variance, theta_start, opened
        )
    records = tuple(
        direct if stage is opened else _stage_record(stage) for stage in stages
    )
    position = next(index for index, stage in enumerate(stages) if stage is final)
    return records, records[position], used


def _precision_context(
    ctx: _RootContext,
    direct: RootStageRecord,
    variance: CancelledFamily,
) -> tuple[_RootContext, list[FloatStorage]]:
    """Keep evaluated target neighbors for a possible recovery diagnostic."""
    precision_points: list[FloatStorage] = []
    if ctx.certification == "convergence" and not direct.certified.accepted:
        # Start collecting only genuine target points from the recovery, for R14.
        retained_attempt = direct.attempts[direct.retained]
        if retained_attempt.evaluations and np.isfinite(retained_attempt.initial_merit):
            precision_points.append(retained_attempt._opening)
            if np.isfinite(retained_attempt.final_merit):
                precision_points.append(retained_attempt._point)
        ctx = replace(ctx, precision_points=precision_points, precision_target=variance)
    return ctx, precision_points


def _validate_root_family(variance: CancelledFamily) -> None:
    """Refuse families that belong to the convex tau=2 or absorbed tau=1 routes."""
    if isinstance(variance, PowerVariance) and variance.tau in (1.0, 2.0):
        raise ValueError("tau in {1, 2} belongs to convex/absorbed routes")
    if isinstance(variance, NB2Variance) and variance.kappa == 0.0:
        raise ValueError("NB2Variance(0.0) belongs to the tau=1 absorbed route")


def solve_cancelled_root(  # noqa: PLR0913 -- preserve solve inputs and private full default
    capture: CapturedFit,
    variance: CancelledFamily,
    options: SolverOptions,
    root_options: RootOptions | Mapping[str, Any] | None = None,
    *,
    bounds: AttemptBounds | RootExecutionBounds,
    reported: CancelledScaleProvider,
    work: WorkLog,
    start: FloatArray | None = None,
    certification: Certification = "full",
    _variance_pilot: ReplayedCancelledPoint | None = None,
) -> RootSolveResult:
    """Solve the general cancelled equation ``S(theta) = 0`` via root Newton."""
    _validate_root_family(variance)
    ro = resolve_root_options(root_options)
    eb = (
        bounds
        if isinstance(bounds, RootExecutionBounds)
        else RootExecutionBounds(certificate=bounds)
    )
    cb, ctrl = eb.certificate, certificate_controls(options)
    history: list[CancelledCertificate] = []
    geometry = capture.admission.geometry
    retained = geometry.design.structure.block_sizes
    support = (
        GammaSupport(geometry, capture.z, eb.attempt or cb, work) if retained else None
    )
    if _variance_pilot is None:
        init_rec, init_lower = root_initializer(
            capture,
            options,
            eb,
            reported=reported,
            work=work,
            history=history,
            start=start,
            support=support,
            certification=certification,
        )
    else:
        pilot = _variance_pilot
        if (
            start is not None
            or not pilot.accepted
            or pilot.state is None
            or pilot.state.design is not geometry
        ):
            raise ValueError("the variance pilot must own the admitted cancelled chart")
        init_lower = None
        init_rec = RootInitializerRecord(
            "variance_pilot",
            False,
            pilot.status,
            FloatStorage.store(pilot.point),
            None,
            None,
            convergence=pilot.convergence,
            variance=pilot.variance,
        )
    if init_rec.kind == "gamma_tau2" and not init_rec.admitted:
        # The Gamma equation has no certified root on this sample; that says nothing
        # of the target equation (owner's ruling 71: existence is decided per
        # estimator).  The root stage starts from zero, as from a caller's start,
        # without the continuation that needs a certified origin.
        zero = np.zeros(capture.admission.geometry.n_identified, dtype=np.float64)
        init_rec = replace(init_rec, kind="zero_start", _point=FloatStorage.store(zero))
        init_lower = None
        if ro.merit_metric == "gamma":
            # The Gamma metric there is the tau = 2 Jacobian at a point that equation
            # did not certify; where it is singular in exact arithmetic, whether its
            # factor forms is decided by rounding, hence by the outcome's unit (ruling
            # 68).  The Gram metric of the design is used at the zero start.
            ro = replace(ro, merit_metric="gram")
    absorbed = resolve_absorbed_options(eb.absorbed if retained else None)
    merit: FixedMerit | None = None
    if init_rec.kind != "gamma_tau2" or init_rec.admitted:
        try:
            merit = FixedMerit.bind(
                capture,
                init_rec,
                init_lower,
                kind=ro.merit_metric,
                controls=absorbed,
                work=work,
                support=support,
            )
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            merit = None
    if merit is None:
        if certification == "convergence":
            endpoint = replay(
                capture,
                init_rec.point,
                variance,
                "factorization_failure",
                equation="root",
                gradient_tol=options.gradient_tol,
                work=work,
            )
            return RootSolveResult(
                endpoint,
                (),
                endpoint.status,
                ro.merit_metric,
                replace(ro),
                None,
                init_rec,
                (),
                False,
                init_rec.iterations,
                init_rec.evaluations,
            )
        fc, fr = failed_root_result(
            capture,
            variance,
            init_rec,
            controls=ctrl,
            bounds=cb,
            reported=reported,
            work=work,
            root_options=ro,
        )
        history.append(fc.certificate)
        return replace(fr, history=tuple(history))

    del init_lower
    rem_ev = _RootBudget(max(0, options.max_evaluations - init_rec.evaluations))
    rem_it = _RootBudget(max(0, options.max_iter - init_rec.iterations))
    mixed = MixedNewton(capture, absorbed) if retained else None
    ctx = _RootContext(
        capture,
        merit,
        options,
        ro,
        ctrl,
        cb,
        reported,
        rem_ev,
        rem_it,
        init_rec.admitted,
        work,
        history,
        mixed,
        certification,
    )
    direct = _run_root_stage(ctx, variance, init_rec.point)
    if _variance_pilot is not None and init_rec.variance != PowerVariance(2):
        stages, final_st, cont = (direct,), direct, False
        precision_points = []
    else:
        ctx, precision_points = _precision_context(ctx, direct, variance)
        stages, final_st, cont = _run_continuation_fallback(
            ctx, variance, init_rec.point, direct,
            automatic=init_rec.kind not in ("user_start", "variance_pilot"),
        )
    final = final_st.certified
    if isinstance(final, CertifiedCancelledPoint):
        if cont and stages[-1] is not final_st:
            final = _certify_stage_point(ctx, variance, final.point)
        final_status = final.certificate.status(
            final_st.attempts[final_st.retained].native
        )
    else:
        final_status = final.status
    r_it = sum(st.iterations for st in stages)
    r_ev = sum(st.evaluations for st in stages)
    t_it, t_ev = init_rec.iterations + r_it, init_rec.evaluations + r_ev
    return RootSolveResult(
        final,
        tuple(history),
        final_status,
        ro.merit_metric,
        replace(ro),
        merit.lower,
        init_rec,
        stages,
        cont,
        t_it,
        t_ev,
        r_it,
        r_ev,
        tuple(precision_points) if cont else (),
    )
