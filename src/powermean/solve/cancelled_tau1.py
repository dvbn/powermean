"""Exact tau=1 and NB2(kappa=0) cancelled solve via the joint-absorbed engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np

from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.data.sample_fe_state import FESample
from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancelled_joint_basis import (
    _QUOTIENT_CODE,
    _QUOTIENT_ISSUER,
    _basis_from_cancelled_quotient,
)
from powermean.fe.profile import ProfileState
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    NB2Variance,
    PowerVariance,
    score_unit,
)
from powermean.solve import newton_absorbed, newton_profiled
from powermean.solve.absorbed_direction import IndexStart
from powermean.solve.assessment import (
    Assessment,
    CertificateControls,
    certificate_controls,
)
from powermean.solve.cancelled_certificate import (
    CancelledScaleProvider,
    CertifiedCancelledPoint,
    certified_again,
    certify_cancelled,
)
from powermean.solve.cancelled_convergence import ReplayedCancelledPoint, replay
from powermean.solve.cancelled_operator import AttemptBounds
from powermean.solve.cancelled_records import (
    CancelledCertificate,
    Tau1OriginError,
    Tau1SolveResult,
    resolve_absorbed_options,
)
from powermean.solve.cancelled_tau1_bridge import (
    _BridgeLayout,
    _build_bridge_layout,
    _effects_to_identified,
    _index_point_to_identified,
    _Tau1Context,
    _warm_effects_from_start,
)
from powermean.solve.convergence import Certification, ConvergenceCheck, EquationCheck
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_absorbed import (
    IndexCandidate,
    IndexWholePoint,
)
from powermean.solve.newton_absorbed import (
    solve as solve_absorbed,
)
from powermean.solve.newton_profiled import (
    FullPoint,
    ProfiledCandidate,
)
from powermean.solve.newton_profiled import (
    solve as solve_profiled,
)
from powermean.solve.newton_trace import NativeReason
from powermean.solve.options import SolverOptions
from powermean.solve.profiled_trigger import Admission, Trigger
from powermean.solve.reduced_execution import ReducedExecution
from powermean.solve.reduced_nonlinear import ConditionalSpace
from powermean.solve.starts import Start
from powermean.solve.status import NATIVE_STATUS, Status
from powermean.systems.admitted import CapturedFit
from powermean.systems.profiled import ProfiledProblem

__all__ = ["Tau1SolveResult", "resolve_absorbed_options", "solve_cancelled_tau1"]

_BRIDGE_LAYOUT = _build_bridge_layout
_PROFILED_SOLVE = solve_profiled
_PROFILED_PROBLEM = newton_profiled._problem
_DEFAULT_SOLVER = SolverOptions()
_DEFAULT_PROFILED = AbsorbedOptions(absorbed="profiled")


@dataclass(frozen=True)
class Tau1ExecutionBounds:
    """Certificate resources and an interface-owned genuine-origin factory."""

    certificate: AttemptBounds
    coordinator: Callable[[FESample, CancelledFamily], tuple[Trigger, Admission]] | None
    reduced_origin: (
        Callable[[], tuple[_BridgeLayout, Trigger, Admission] | None] | None
    ) = None


class _ReducedProgram(NamedTuple):
    """The prepared numerical engine for one accepted full-row origin."""

    problem: ProfiledProblem
    space: ConditionalSpace
    execution: ReducedExecution

    def release_projections(self) -> None:
        """Drop joint factors and current projection scratch before outer use."""
        self.execution.current = None
        self.execution.final = None
        self.execution.layout._structure = None


def _validate_tau1_family(variance: CancelledFamily) -> PowerVariance | NB2Variance:
    """Verify that ``variance`` is ``PowerVariance(1.0)`` or ``NB2Variance(0.0)``."""
    if isinstance(variance, PowerVariance) and variance.tau == 1.0:
        return variance
    if isinstance(variance, NB2Variance) and variance.kappa == 0.0:
        return variance
    raise ValueError("cancelled_tau1 requires PowerVariance(1.0) or NB2Variance(0.0)")


def _map_native_reason(reason: str) -> NativeReason:
    """Map an absorbed/profiled operative reason to ``NativeReason``."""
    if reason in ("native_stop", "profile_only", "no_progress"):
        return "native_stop"
    if reason in ("iteration_limit", "inner_limit"):
        return "iteration_limit"
    if reason == "evaluation_limit":
        return "evaluation_limit"
    if reason in ("line_search_failure", "line_search_failed"):
        return "line_search_failure"
    if reason == "factorization_failure":
        return "factorization_failure"
    if reason == "non_descent_direction":
        return "non_descent_direction"
    return "numerical_breakdown"


def _candidate_evaluations(
    candidate: IndexCandidate | ProfiledCandidate | None, cert_count: int
) -> int:
    """Count inner solver and fresh certificate evaluations performed."""
    if candidate is None:
        return cert_count
    iter_evals = sum(
        0 if att.iteration is None else att.iteration.evaluations.total
        for att in candidate.attempts
    )
    return max(iter_evals, len(candidate.work.profiles)) + cert_count


def _assess_theta(
    ctx: _Tau1Context, theta: FloatArray, cert_controls: CertificateControls
) -> Assessment:
    """Certify ``theta`` on ``ctx.capture`` and record its certificate."""
    certified = certify_cancelled(
        ctx.capture,
        theta,
        cert_controls,
        bounds=ctx.bounds,
        reported=ctx.reported,
        work=ctx.work,
        variance=ctx.family,
    )
    ctx.last_certified = certified
    ctx.history.append(certified.certificate)
    return certified.certificate.assessment()


def _run_index_organization(
    ctx: _Tau1Context,
) -> tuple[IndexCandidate, FloatArray | None]:
    """Return the evaluated canonical point, or None without substituting a start."""
    geometry, grouping = ctx.capture.admission.geometry, ctx.layout.sample.grouping
    assert grouping is not None

    def assess_index(pt: IndexWholePoint, ctrl: CertificateControls, /) -> Assessment:
        return _assess_theta(ctx, _index_point_to_identified(ctx, pt.point), ctrl)

    idx_start: IndexStart | None = None
    if ctx.start is not None and geometry.n_slopes_identified > 0:
        scaled, warm = _warm_effects_from_start(geometry, ctx.layout, ctx.fallback)
        idx_start = IndexStart(scaled, ProfileState(grouping, warm))

    assess_fn = (
        assess_index if ctx.certification == "full" and ctx.options.retry == 1 else None
    )
    s_in, fam, opts, ab = ctx.layout.sample, ctx.family, ctx.options, ctx.absorbed
    if ctx.certification == "convergence":
        call = newton_absorbed._IndexCall(
            s_in,
            fam,
            opts,
            ab,
            ctx.trigger,
            ctx.admit,
            None,
            idx_start,
            native_result_admission=True,
        )
        candidate = ctx.work.run(
            "tau1_absorbed_index_solve",
            lambda: newton_absorbed._solve_numeric(
                call, newton_absorbed._problem(s_in, fam)
            ),
        )
    else:
        candidate = ctx.work.run(
            "tau1_absorbed_index_solve",
            lambda: solve_absorbed(
                s_in,
                fam,
                opts,
                ab,
                trigger=ctx.trigger,
                admit=ctx.admit,
                assess=assess_fn,
                start=idx_start,
            ),
        )
    ctx.candidate = candidate
    # Only the canonical point reader is guarded; coordinate-mapping errors are not.
    try:
        point = candidate.point().point
    except ValueError:
        return candidate, None
    return candidate, _index_point_to_identified(ctx, point)


def _run_profiled_organization(
    ctx: _Tau1Context, *, reduced: _ReducedProgram | None = None
) -> tuple[ProfiledCandidate, FloatArray | None]:
    """Return the evaluated canonical point, or None without substituting a start."""
    geometry = ctx.capture.admission.geometry

    def assess_prof(pt: FullPoint, ctrl: CertificateControls, /) -> Assessment:
        if reduced is not None:
            # The independent cancelled certificate uses its own operator. A retry
            # rebuilds the joint projections and factors from its new curvature.
            reduced.release_projections()
        p = pt.point
        theta = _effects_to_identified(
            geometry, ctx.layout, p.theta, p.state.coefficients
        )
        return _assess_theta(ctx, theta, ctrl)

    p_start: Start | None = None
    if ctx.start is not None and geometry.n_slopes_identified > 0:
        scaled, _ = _warm_effects_from_start(geometry, ctx.layout, ctx.fallback)
        p_start = Start(scaled, "user")

    assess_fn = (
        assess_prof if ctx.certification == "full" and ctx.options.retry == 1 else None
    )
    s_in, fam, opts, ab = ctx.layout.sample, ctx.family, ctx.options, ctx.absorbed
    if reduced is not None:
        call = newton_profiled._ProfiledCall(
            s_in,
            fam,
            opts,
            ab,
            ctx.trigger,
            ctx.admit,
            assess_fn,
            p_start,
            native_result_admission=ctx.certification == "convergence",
        )
        candidate = _solve_with_quotient(reduced, call, ctx.work)
    elif ctx.certification == "convergence":
        candidate = ctx.work.run(
            "tau1_absorbed_profiled_solve",
            lambda: solve_profiled(
                s_in,
                fam,
                opts,
                ab,
                trigger=ctx.trigger,
                admit=ctx.admit,
                assess=None,
                start=p_start,
                _native_result_admission=True,
            ),
        )
    else:
        candidate = ctx.work.run(
            "tau1_absorbed_profiled_solve",
            lambda: solve_profiled(
                s_in,
                fam,
                opts,
                ab,
                trigger=ctx.trigger,
                admit=ctx.admit,
                assess=assess_fn,
                start=p_start,
            ),
        )
    ctx.candidate = candidate
    # Its documented ValueError means that no retained evaluated point is available.
    try:
        sp = candidate.point().point
    except ValueError:
        return candidate, None
    return candidate, _effects_to_identified(
        geometry, ctx.layout, sp.theta, sp.state.coefficients
    )


def _quotient_program(
    capture: CapturedFit, sample: FESample, variance: PowerVariance, work: WorkLog
) -> _ReducedProgram | None:
    """Bind the original coordinator's numeric rows and exact joint FE span."""
    admission = capture.admission
    geometry = admission.geometry
    quotient = geometry.exact_quotient
    if quotient is None or quotient[0] is not admission.quotient:
        return None
    design, grouping = sample.design, sample.grouping
    assert design is not None
    assert grouping is not None
    numeric = NumericFit.from_owned_parts(
        NumericParts(
            sample.problem.response,
            design.matrix,
            sample.problem.offset,
            sample.data.weight_values,
            sample.positions,
            sample.active,
            design.scale,
            grouping,
            sample.active_names,
            sample.omega,
            False,
        )
    )
    problem = ProfiledProblem._from_numeric(numeric, variance)
    basis = work.run(
        "tau1_quotient_binding",
        lambda: (
            _basis_from_cancelled_quotient(
                problem.grouping, geometry.structure, quotient[0], _owner=numeric
            )
            if _basis_from_cancelled_quotient is _QUOTIENT_ISSUER
            and _QUOTIENT_ISSUER.__code__ is _QUOTIENT_CODE
            else _basis_from_cancelled_quotient(
                problem.grouping, geometry.structure, quotient[0]
            )
        ),
    )
    if basis is None:
        return None
    space = ConditionalSpace.for_problem(problem, basis)
    if space is None or space.block != 0:
        return None
    # The mixed solve already keeps the cancelled geometry. Use the ordinary
    # emitter without also retaining the joint pair mappings during each factor.
    execution = (
        ReducedExecution(problem, basis)
        if geometry.structure.block_sizes
        else ReducedExecution._from_owned(problem, basis)
    )
    return _ReducedProgram(problem, space, execution)


def _solve_with_quotient(
    program: _ReducedProgram, call: newton_profiled._ProfiledCall, work: WorkLog
) -> ProfiledCandidate:
    """Run the chosen solver once and release its fit-scoped workspace."""
    problem, space, execution = program
    object.__setattr__(problem, "_reduced_nonlinear", space)
    object.__setattr__(problem, "_reduced_execution", execution)
    try:
        return work.run(
            "tau1_absorbed_profiled_solve",
            lambda: newton_profiled._solve_numeric(call, problem),
        )
    finally:
        program.release_projections()
        vars(problem).pop("_reduced_nonlinear", None)
        vars(problem).pop("_reduced_execution", None)


def _reduced_setup(
    capture: CapturedFit,
    family: PowerVariance | NB2Variance,
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    *,
    execution: Tau1ExecutionBounds,
    work: WorkLog,
    start: FloatArray | None,
) -> tuple[_BridgeLayout, Trigger, Admission, _ReducedProgram] | None:
    """Choose the shared numeric engine only before any Newton evaluation."""
    origin = execution.reduced_origin
    if not (
        origin is not None
        and start is None
        and type(family) is PowerVariance
        and options == _DEFAULT_SOLVER
        # The exact FE basis backend never reaches this solve: any value of it is
        # the default organization here.
        and type(absorbed) is AbsorbedOptions
        and replace(absorbed, basis_backend=_DEFAULT_PROFILED.basis_backend)
        == _DEFAULT_PROFILED
        and solve_profiled is _PROFILED_SOLVE
        and newton_profiled._problem is _PROFILED_PROBLEM
        and _build_bridge_layout is _BRIDGE_LAYOUT
    ):
        return None
    try:
        found = origin()
        if found is None:
            return None
        layout, trigger, admit = found
        program = _quotient_program(capture, layout.sample, family, work)
        return None if program is None else (layout, trigger, admit, program)
    except (ValueError, FloatingPointError, MemoryError, np.linalg.LinAlgError):
        # Only preparation failed. The ordinary preparation owns the refusal.
        return None


def _reuse_last_certified(
    ctx: _Tau1Context | None,
    theta: FloatArray,
    controls: CertificateControls,
    *,
    allow: bool,
) -> CertifiedCancelledPoint | None:
    held = ctx.last_certified if ctx is not None and allow else None
    certified = (
        certified_again((held,), theta)
        if held is not None and held.certificate.controls == controls
        else None
    )
    if certified is None and ctx is not None:
        ctx.last_certified = None
    return certified


def _tau1_status(
    native_reason: NativeReason,
    certified: CertifiedCancelledPoint,
    *,
    no_evaluated_point: bool,
    message: str,
) -> Status:
    if no_evaluated_point:
        return NATIVE_STATUS[native_reason]
    if message:
        return "solver_error"
    return certified.certificate.status(native_reason)


def _bridge_checks(
    candidate: IndexCandidate | ProfiledCandidate,
) -> tuple[EquationCheck, ...]:
    """Read the genuine native stop and independently formed final bridge rows."""
    attempt = candidate.attempts[candidate.retained]
    final = attempt.final
    if (
        final is None
        or not final.complete
        or final.alarm is not None
        or (candidate.reason == "profile_only" and candidate.sample.active.size != 0)
        or (attempt.iteration is None and candidate.reason != "profile_only")
        or candidate.reason not in ("native_stop", "profile_only")
        or (
            attempt.iteration is not None
            and attempt.iteration.native != "native_stop"
            and not (
                isinstance(candidate, ProfiledCandidate)
                and candidate.polished_alarm is not None
                and candidate.polished_alarm.converged
            )
        )
    ):
        return ()
    if isinstance(candidate, IndexCandidate):
        index_final = candidate.attempts[candidate.retained].final
        if (
            index_final is None
            or index_final.rows is None
            or index_final.equations is None
        ):
            return ()
        gradient = index_final.rows.gradient
        name = "PPML bridge full slope and FE gradient"
    else:
        profiled_final = candidate.attempts[candidate.retained].final
        if profiled_final is None or profiled_final.equations is None:
            return ()
        gradient = profiled_final.equations.gradient
        name = "PPML bridge profiled slope gradient"
    sample = candidate.sample
    unit = score_unit(
        sample.problem.response, sample.data.weight_values, candidate.variance
    )
    return (
        EquationCheck(
            name,
            float(np.max(np.abs(gradient), initial=0.0)),
            "averaged bridge gradient",
            candidate.options.gradient_tol * unit,
        ),
    )


def solve_cancelled_tau1(  # noqa: PLR0913, PLR0915 -- shared bridge lifecycle
    capture: CapturedFit,
    variance: CancelledFamily,
    options: SolverOptions,
    *,
    absorbed: AbsorbedOptions | Mapping[str, Any] | None = None,
    bounds: AttemptBounds | Tau1ExecutionBounds,
    reported: CancelledScaleProvider,
    work: WorkLog,
    start: FloatArray | None = None,
    certification: Certification = "full",
) -> Tau1SolveResult:
    """Solve the exact tau=1 / NB2(0) route via the configured joint-absorbed solver."""
    family, controls = _validate_tau1_family(variance), certificate_controls(options)
    execution = (
        bounds
        if isinstance(bounds, Tau1ExecutionBounds)
        else Tau1ExecutionBounds(bounds, None)
    )
    cb, coordinator = execution.certificate, execution.coordinator
    ab = resolve_absorbed_options(absorbed)
    org: Literal["index", "profiled"] = ab.absorbed
    geom = capture.admission.geometry
    fb = (
        np.zeros(geom.n_identified)
        if start is None
        else geom.checked_coefficients(start)
    )
    history: list[CancelledCertificate] = []
    candidate: IndexCandidate | ProfiledCandidate | None = None
    iters, rows = 0, 0
    ctx: _Tau1Context | None = None
    message = ""
    no_evaluated_point = False
    origin_failure: object | None = None
    try:
        reduced = _reduced_setup(
            capture, family, options, ab, execution=execution, work=work, start=start
        )
        if reduced is None:
            layout = work.run(
                "tau1_bridge_sample", lambda: _build_bridge_layout(capture)
            )
            rows = int(layout.active_rows.size)
            if coordinator is None:
                raise ValueError("tau=1 requires a genuine inner coordinator origin")
            trigger, admit = coordinator(layout.sample, family)
            program = None
        else:
            layout, trigger, admit, program = reduced
            rows = int(layout.active_rows.size)
        ctx = _Tau1Context(
            capture,
            layout,
            family,
            options,
            ab,
            cb,
            reported,
            work,
            fb,
            trigger,
            admit,
            start,
            history,
            certification=certification,
        )
        candidate, evaluated = (
            _run_index_organization(ctx)
            if org == "index"
            else _run_profiled_organization(ctx, reduced=program)
        )
        iters = candidate.iterations
        native_reason = _map_native_reason(candidate.reason)
        no_evaluated_point = evaluated is None
        message = (
            candidate.attempts[candidate.retained].message if no_evaluated_point else ""
        )
        theta = fb if evaluated is None else evaluated
    except (ValueError, FloatingPointError) as error:
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, Tau1OriginError):
            origin_failure = error.outcome
        candidate = None if ctx is None else ctx.candidate
        iters = 0 if candidate is None else candidate.iterations
        theta, native_reason = fb, "numerical_breakdown"

    if certification == "convergence":
        inner_checks = () if candidate is None else _bridge_checks(candidate)
        if native_reason == "native_stop" and (
            not inner_checks or message or no_evaluated_point
        ):
            native_reason = "numerical_breakdown"
        reason = message or (native_reason if candidate is None else candidate.reason)
        has_mapped_point = not message and not no_evaluated_point
        if has_mapped_point:
            endpoint = replay(
                capture,
                theta,
                family,
                native_reason,
                equation="bridge",
                gradient_tol=options.gradient_tol,
                work=work,
                bridge_checks=inner_checks,
                reason=reason,
            )
        else:
            endpoint = ReplayedCancelledPoint(
                FloatStorage.store(theta),
                family,
                None,
                ConvergenceCheck(reason, False, ()),
                native_reason,
                message,
            )
        return Tau1SolveResult(
            endpoint,
            (),
            endpoint.status,
            iters,
            _candidate_evaluations(candidate, int(has_mapped_point)),
            org,
            candidate,
            rows,
            message,
            origin_failure,
        )

    certified = _reuse_last_certified(
        ctx, theta, controls, allow=not (no_evaluated_point or message)
    )
    if certified is None:
        certified = certify_cancelled(
            capture,
            theta,
            controls,
            bounds=cb,
            reported=reported,
            work=work,
            variance=family,
        )
        history.append(certified.certificate)
    evals = _candidate_evaluations(candidate, len(history))
    status = _tau1_status(
        native_reason,
        certified,
        no_evaluated_point=no_evaluated_point,
        message=message,
    )
    return Tau1SolveResult(
        certified,
        tuple(history),
        status,
        iters,
        evals,
        org,
        candidate,
        rows,
        message,
        origin_failure,
    )
