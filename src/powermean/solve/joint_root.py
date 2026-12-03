"""The joint system outside ``tau in [1, 2]``: nearest convex start, then root Newton.

``design/02_computation.md``, Sections 5.3 (root Newton: the actual Jacobian by
equilibrated LU, the merit ``S' M^-1 S / 2`` with a fixed positive-definite ``M``,
Armijo on differences, native stops, then the certificate), 5.7 (its options), 6
("Joint outside [1,2]: the certified solution at the nearer of tau = 1 and tau = 2";
the continuation fallback) and 7; ``DESIGN.md``, Sections 3.4 (a selected local root,
certified as a regular root, not as unique), 6.2 and 6.3; the human approval of 31
October 2026 of the nearest-convex start (PPML below 1, Gamma above 2, on the same
sample and formulation; the cancelled and mixed Gamma start unchanged; caller starts
kept). Direct convex fits keep their solver, start, options and certificate. A root
initializer runs the same convex solver with native convergence and retry=0 (R41).

The steps of :func:`solve_joint_root`, in order:

1. The initializer.  A caller's start is accepted as given and recorded; it is not
   certified, and no continuation leaves from it.  Otherwise the nearest convex member
   of the family is fitted on the same system (the same rows, scaled design, offset
   and weights; no row dropped, added or reselected) by the unchanged convex Newton
   solver from its unchanged automatic start, with native convergence and no start
   certificate or assessment-driven retry (R41). An automatic start without
   a finite value ends the fit there, as on the convex route.
2. The merit metric. From a caller's start or a converged initializer, the lower
   Cholesky factor of the fixed metric at that start: ``"gamma"`` (the default), the
   observed bread of the Gamma equation of the same system, ``X' diag(a z/m) X``; or
   ``"gram"``, the Gram matrix ``X'X`` of the active scaled design, as the cancelled
   solver uses the structural Gram.  A factorization that fails refuses the requested
   metric; no other metric is substituted.
3. The root solve.  The shared kernel of :mod:`powermean.solve.root_kernel`: the
   fresh equations of the joint system under each stage variance (the row kernel of
   :mod:`powermean.model.rows` and the weighted sums of :mod:`powermean.systems.joint`),
   the direction ``C delta = S`` with the actual observed bread ``C = -dS/dgamma'``
   by the equilibrated LU of :mod:`powermean.solve.factorization` (never a Cholesky
   factor, ridge or expected curvature), and every stage point certified afresh by
   :func:`powermean.solve.certificate.certify` on that stage's equation with the fixed
   merit factor.  The continuation leaves from the initializer's own ``tau``.
4. The conclusion.  The point of the target stage, certified afresh on the target
   equation, with the status that the accepted rules
   (:func:`powermean.solve.status.compose_status`) give that certificate and the
   native reason of the retained attempt. Where no root stage opened (the automatic
   initializer was not converged, or the metric could not be factorized) the
   initializer's point is certified on the target equation for diagnosis without the
   reported scale, since no selected root exists whose standard errors could enter
   the coefficient gate.  The status is then the initializer's own; for a metric
   that cannot be formed at the start it is ``nonfinite`` where the target equation
   is not representable there and ``singular_system`` otherwise, with the native
   reason of the metric's failure (:func:`joint_root_status`).

Budgets.  The convex initializer's iterations and evaluations are charged to
``max_iter`` and ``max_evaluations`` before the root solve receives what remains, as in
the cancelled solver.  Every operation of the root solve is counted in the
candidate's work record.  The selected root is not claimed unique, global or a local
minimum of the quasi-likelihood: the certificate establishes a regular root.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

import numpy as np

from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.model.rows import (
    RowEvaluation,
    _immutable,
    evaluate_criterion,
    evaluate_rows,
)
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    PowerVariance,
    _finite_result,
    score_unit,
)
from powermean.solve.assessment import (
    Assessment,
    CertificateControls,
    certificate_controls,
)
from powermean.solve.cancelled_certificate import whitened_score
from powermean.solve.cancelled_records import MeritMetric, RootOptions
from powermean.solve.certificate import (
    Certificate,
    assessment,
    certify,
    outside_convex,
)
from powermean.solve.factorization import (
    SingularJacobianError,
    factorize,
    symmetric_cholesky,
)
from powermean.solve.joint_root_records import (
    InitializerKind,
    JointRootCandidate,
    JointRootInitializer,
    JointRootStage,
    RootConditionEstimate,
    StageSummary,
)
from powermean.solve.newton_convex import solve as newton_solve
from powermean.solve.newton_trace import NativeReason, NewtonCandidate, Timing
from powermean.solve.no_point import StartFailure
from powermean.solve.options import SolverOptions, root_initializer_options
from powermean.solve.ordinary_convergence import StagePoint, joint_check, nonlinear_status
from powermean.solve.reported import ReportedScaleProvider
from powermean.solve.root_kernel import (
    PathEnd,
    RootBudget,
    RootKernel,
    RootRun,
    StageOutcome,
    Whitened,
    run_path,
)
from powermean.solve.starts import Start, automatic_start
from powermean.solve.status import NATIVE_STATUS, Conclusion, Status, compose_status
from powermean.systems.joint import (
    JointSystem,
    _weighted_criterion,
    _weighted_moment,
    _weighted_product,
)

# The nearest convex members of the power family (file 02, Section 6).
PPML = PowerVariance(1.0)
GAMMA = PowerVariance(2.0)
NOT_ROOT = "the joint root solve needs a power variance with tau outside [1, 2]"


# ---------------------------------------------------------------- the system


def nearest_convex(variance: object) -> tuple[InitializerKind, PowerVariance]:
    """The nearest convex member of the family: PPML below 1, Gamma above 2."""
    if not isinstance(variance, PowerVariance) or not outside_convex(variance):
        raise ValueError(NOT_ROOT)
    if variance.tau < 1.0:
        return "ppml_tau1", PPML
    return "gamma_tau2", GAMMA


def same_system(system: JointSystem, variance: PowerVariance) -> JointSystem:
    """The joint system of the same rows, design, offset and weights under ``variance``.

    The system itself where ``variance`` is its own; otherwise a system built from its
    stored arrays, so that its active rows and units are the same.
    """
    if variance == system.variance:
        return system
    return JointSystem(
        system.z,
        system.design,
        variance=variance,
        offset=system.offset,
        weights=system.weights,
    )


@dataclass(frozen=True, eq=False)
class JointPoint:
    """One fresh state of the joint equations: the point, its rows and ``S``."""

    theta: FloatArray
    score: FloatArray
    rows: RowEvaluation
    index: FloatArray
    criterion: float


def equations_of(
    system: JointSystem,
) -> Callable[[FloatArray, CancelledFamily], JointPoint]:
    """Fresh rows and ``S = X'(a r)`` of the system's rows under a stage variance.

    The arithmetic of :meth:`JointSystem.evaluate`: the same coefficients check,
    index, row kernel and weighted sum, for the stage variance given.
    """

    def equations(theta: FloatArray, variance: CancelledFamily) -> JointPoint:
        coefficients = system._coefficients(theta)
        q = system._index(coefficients)
        rows = evaluate_rows(system.active_z, q, variance=variance)
        score = _weighted_moment(
            system.active_design,
            system.active_weights,
            rows.score,
            compensated=outside_convex(variance),
        )
        terms = evaluate_criterion(system.active_z, q, variance=variance)
        value = _weighted_criterion(system.active_weights, terms)
        return JointPoint(_immutable(coefficients), score, rows, q, value)

    return equations


def _bread(
    system: JointSystem, rows: RowEvaluation, *, expected: bool = False
) -> FloatArray:
    """The observed bread ``C = X' diag(a c) X`` of the rows, as the system forms it.

    With ``expected``, the expected curvature ``F = X' diag(a w) X``.
    """
    if expected:
        return _weighted_product(
            system.active_design,
            system.active_weights,
            rows.fisher_curvature,
            "expected curvature",
        )
    return _weighted_product(
        system.active_design,
        system.active_weights,
        rows.observed_curvature,
        "observed bread",
    )


def direction_of(
    system: JointSystem, rcond_min: float, work: WorkLog, *, newton_only: bool = False
) -> Callable[[JointPoint], FloatArray]:
    """The step of the single damped Newton (R48): ``C delta = S`` or ``F delta = S``.

    The observed bread ``C`` where its symmetric part has a Cholesky factor;
    otherwise the expected curvature ``F = X' diag(a w) X``, positive definite on a
    full-rank design, except with ``newton_only`` (the stages of the path in the
    power), where a ``C`` without a Cholesky factor fails the stage.  The step is
    solved by the equilibrated LU of the chosen matrix
    (:func:`~powermean.solve.factorization.factorize`), with its conditioning test.
    ``SingularJacobianError`` (an ``F`` without a Cholesky factor, an exact zero
    row or column, a singular factor or ``rcond <= rcond_min``) and
    ``FloatingPointError`` reach the attempt, which stops with
    ``factorization_failure`` or ``numerical_breakdown``.
    """

    def chosen(state: JointPoint) -> FloatArray:
        matrix = work.run("root_bread", lambda: _bread(system, state.rows))
        try:
            work.run("root_cholesky", lambda: symmetric_cholesky(matrix))
        except np.linalg.LinAlgError as error:
            if newton_only:
                raise SingularJacobianError(
                    "the Newton step of a path stage met an observed curvature "
                    f"that is not positive definite: {error}"
                ) from error
        else:
            return matrix
        expected = work.run(
            "root_expected", lambda: _bread(system, state.rows, expected=True)
        )
        try:
            work.run("root_cholesky", lambda: symmetric_cholesky(expected))
        except np.linalg.LinAlgError as error:
            raise SingularJacobianError(
                f"the expected curvature is not positive definite: {error}"
            ) from error
        return expected

    def direction(state: JointPoint) -> FloatArray:
        matrix = chosen(state)
        factor = work.run("root_lu", lambda: factorize(matrix, rcond_min))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = work.run("root_direction_solve", lambda: factor.solve(state.score))
        return _finite_result(delta, "root direction")

    return direction


def _whitener(merit: FloatArray, work: WorkLog) -> Callable[[FloatArray], Whitened]:
    """``u = L_M^-1 S``, its norm and ``phi`` by the fixed factor (cancelled helper)."""

    def whiten(score: FloatArray) -> Whitened:
        return whitened_score(score, merit, work)

    return whiten


def _gram(system: JointSystem) -> FloatArray:
    """The Gram matrix ``X'X`` of the active scaled design, unweighted."""
    design = system.active_design
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        value: FloatArray = design.T @ design
    return _finite_result(value, "design Gram")


def merit_factor(
    system: JointSystem, point: FloatArray, metric: MeritMetric, work: WorkLog
) -> FloatArray:
    """The lower Cholesky factor ``L_M`` of the fixed merit metric at ``point``.

    ``"gamma"``: the observed bread of the Gamma equation of the same rows at the
    start, ``X' diag(a z/m) X``; ``"gram"``: :func:`_gram`.  ``LinAlgError`` where
    the matrix is not positive definite, ``FloatingPointError`` or ``ValueError``
    where it cannot be formed: the requested metric is refused, never replaced.
    """
    if metric == "gamma":
        state = work.run(
            "merit_gamma_equations", lambda: equations_of(system)(point, GAMMA)
        )
        matrix = _bread(system, state.rows)
    else:
        matrix = work.run("merit_gram", lambda: _gram(system))
    return work.run("merit_cholesky", lambda: symmetric_cholesky(matrix))


# ------------------------------------------------------------ the certificates


def summary_of(certificate: Certificate) -> StageSummary:
    """The gates and quantities of a certificate, without its evaluation."""
    return StageSummary(
        certificate.level,
        certificate.strict,
        certificate.secondary,
        certificate.scaled_score,
        certificate.index_correction,
        certificate.rcond,
        certificate.positive_definite,
        certificate.conditioned,
        certificate.score_metric,
        MappingProxyType(dict(certificate.errors)),
    )


@dataclass(frozen=True, eq=False)
class _StageCertifier:
    """The fresh certificate of a stage point on that stage's equation (step 3)."""

    system: JointSystem
    controls: CertificateControls
    reported: ReportedScaleProvider | None
    frequency: bool
    merit: FloatArray
    work: WorkLog

    def certify(self, variance: CancelledFamily, point: FloatArray) -> Certificate:
        """Certify ``point`` on the equation of ``variance`` with the merit factor."""
        if not isinstance(variance, PowerVariance):
            raise TypeError(NOT_ROOT)
        stage = same_system(self.system, variance)
        return self.work.run(
            "root_certificate",
            lambda: certify(
                stage,
                point,
                self.controls,
                reported=self.reported,
                frequency=self.frequency,
                merit_cholesky=self.merit,
            ),
        )

    def accepted(self, certified: Certificate | StagePoint) -> bool:
        """Whether the certificate passes at either level."""
        return certified.accepted

    def assessment(self, certified: Certificate | StagePoint) -> Assessment:
        """The retry reading of the certificate (:func:`certificate.assessment`)."""
        if isinstance(certified, StagePoint):
            raise ValueError("a native stage has no certificate assessment")
        return assessment(certified)

    def status(self, certified: Certificate | StagePoint, native: NativeReason) -> Status:
        """The accepted status composition of the certificate and the reason."""
        if isinstance(certified, StagePoint):
            return nonlinear_status(certified.check, native)
        return compose_status(certified, native)

    def point(self, certified: Certificate | StagePoint) -> FloatArray:
        """The point that the certificate assessed."""
        return certified.gamma


# ------------------------------------------------------------------- the solve


@dataclass(frozen=True, eq=False)
class _Fit:
    """One solve's fixed inputs: the target system, settings, provider and work."""

    system: JointSystem
    options: SolverOptions
    root_options: RootOptions
    reported: ReportedScaleProvider | None
    frequency: bool
    work: WorkLog
    clock: tuple[float, float]
    native_admission: bool = False

    def timing(self) -> Timing:
        """The time since the solve began."""
        wall, cpu = self.clock
        return Timing(time.perf_counter() - wall, time.process_time() - cpu)


def _check(
    system: JointSystem,
    options: SolverOptions,
    root_options: RootOptions,
    start: Start | None,
) -> None:
    """The preconditions of :func:`solve_joint_root`, refused with built-in errors."""
    if type(system) is not JointSystem:
        raise TypeError("system must be a JointSystem")
    if type(options) is not SolverOptions:
        raise TypeError("options must be a SolverOptions")
    if type(root_options) is not RootOptions:
        raise TypeError("root_options must be a RootOptions")
    if start is not None and type(start) is not Start:
        raise TypeError("start must be a Start or None")
    if not outside_convex(system.variance):
        raise ValueError(NOT_ROOT)
    if start is not None and start.coefficients.shape != (system.dimension,):
        raise ValueError("start must have one value per column of the design")


def initializer_convergence(
    candidate: NewtonCandidate,
) -> tuple[bool, Status | Literal["converged"]]:
    """The same native stop and finite point required of an ordinary root start."""
    reason = candidate.attempts[candidate.retained].reason
    if reason == "native_stop":
        state = candidate.state
        if (
            state.raw_prediction is not None
            and state.loss is not None
            and state.gradient is not None
            and np.isfinite(candidate.coefficients).all()
            and np.isfinite(state.raw_prediction).all()
            and np.isfinite(state.loss)
            and np.isfinite(state.gradient).all()
        ):
            return True, "converged"
        return False, "nonfinite"
    return False, NATIVE_STATUS[reason]


def _initializer(
    fit: _Fit, start: Start | None, intercept: int | None
) -> JointRootInitializer | StartFailure:
    """The caller's start, or the nearest convex fit of the same system (step 1)."""
    if start is not None:
        point = FloatStorage.store(start.coefficients)
        return JointRootInitializer(
            "user_start", None, False, None, None, point, None, None
        )
    kind, variance = nearest_convex(fit.system.variance)
    convex = same_system(fit.system, variance)
    try:
        opening = automatic_start(convex, intercept=intercept)
    except FloatingPointError as error:
        assert intercept is not None  # the zero start of no intercept is finite
        with np.errstate(over="ignore"):
            mean = float(np.mean(convex.active_z))
        return StartFailure(message=str(error), mean=mean, intercept=intercept)
    candidate = newton_solve(
        convex, opening, root_initializer_options(fit.options),
        assess=None, _native_opening=True,
    )
    converged, status = initializer_convergence(candidate)
    reason = candidate.attempts[candidate.retained].reason
    return JointRootInitializer(
        kind,
        variance,
        converged,
        status,
        reason,
        FloatStorage.store(candidate.coefficients),
        candidate,
        None,
    )


def _merit(
    fit: _Fit, initializer: JointRootInitializer
) -> tuple[FloatArray | None, NativeReason]:
    """The fixed merit factor at the start, or ``None`` with the reason of its absence.

    An unconverged automatic initializer runs no root solve: its own native reason.
    A metric that is not positive definite is a ``factorization_failure``; one whose
    matrix cannot be formed in range a ``numerical_breakdown``.
    """
    if initializer.kind != "user_start" and not initializer.converged:
        if initializer.reason is None:
            raise ValueError("an automatic initializer keeps its native reason")
        return None, initializer.reason
    try:
        factor = merit_factor(
            fit.system, initializer.point, fit.root_options.merit_metric, fit.work
        )
    except np.linalg.LinAlgError:
        return None, "factorization_failure"
    except (FloatingPointError, ValueError):
        return None, "numerical_breakdown"
    return factor, "native_stop"


def _opening(initializer: JointRootInitializer, start: Start | None) -> Start:
    """The start of the fit: the caller's, or the convex fit's automatic start."""
    if start is not None:
        return start
    if initializer.newton is None:
        raise ValueError("an automatic initializer keeps its convex candidate")
    return initializer.newton.start


def joint_root_status(
    candidate: JointRootCandidate, certificate: Certificate
) -> Status:
    """The status of a joint root conclusion (module docstring, step 4).

    With a root stage (including a zero-step exact root), the accepted composition of
    the target certificate and the
    native reason. Without, the unconverged initializer's own status; else, where the
    merit metric could not be formed at the start, ``nonfinite`` if the target
    equation is not representable there and ``singular_system`` otherwise, as the
    cancelled solver reports a merit metric that does not factorize.
    """
    if candidate.stages:
        return compose_status(certificate, candidate.reason)
    initializer = candidate.initializer
    if initializer.kind != "user_start" and not initializer.converged:
        if initializer.status is None or initializer.status == "converged":
            raise ValueError("an automatic initializer keeps its status")
        return initializer.status
    if "evaluation" in certificate.strict:
        return "nonfinite"
    return "singular_system"


def _without_root(
    fit: _Fit,
    initializer: JointRootInitializer,
    start: Start | None,
    reason: NativeReason,
) -> Conclusion:
    """The conclusion where no root stage opened (module docstring, step 4)."""
    controls = certificate_controls(fit.options)
    certificate = fit.work.run(
        "root_certificate",
        lambda: certify(
            fit.system,
            initializer.point,
            controls,
            reported=None,
            frequency=fit.frequency,
        ),
    )
    candidate = JointRootCandidate(
        start=_opening(initializer, start),
        options=fit.options,
        root_options=fit.root_options,
        initializer=initializer,
        merit_metric=fit.root_options.merit_metric,
        _merit_cholesky=None,
        stages=(),
        target_stage=None,
        continuation_used=False,
        _point=FloatStorage.store(certificate.gamma),
        reason=reason,
        work=fit.work.snapshot(),
        timing=fit.timing(),
    )
    return _root_conclusion(candidate, certificate, ())


def _root_conclusion(
    candidate: JointRootCandidate,
    certificate: Certificate,
    stages: tuple[StageOutcome[Certificate | StagePoint], ...],
) -> Conclusion:
    """Keep the solve's conditioning diagnostics until its handoff has been bound."""
    estimates: dict[str | StageSummary, RootConditionEstimate] = {}
    for key, full in (
        ("target", certificate),
        ("initializer", candidate.initializer.certificate),
    ):
        if (
            full is not None
            and (estimate := RootConditionEstimate.capture(full)) is not None
        ):
            estimates[key] = estimate
    for index, stage in enumerate(stages):
        if not isinstance(stage.certified, Certificate):
            raise ValueError("a full root solve requires the stage certificate")
        if stage.certified is certificate:
            estimate = estimates.get("target")
        elif index > 0 or index == candidate.target_stage:
            # This evaluation will be discarded. It can differ from the full target
            # certificate if continuation stopped early and the target was rechecked.
            estimate = RootConditionEstimate.capture(stage.certified, intermediate=True)
        else:
            continue
        if estimate is not None:
            summary = candidate.stages[index].summary
            assert summary is not None
            estimates[summary] = estimate
    object.__setattr__(candidate, "_condition_estimates", MappingProxyType(estimates))
    return Conclusion(
        candidate,
        certificate,
        candidate.reason,
        joint_root_status(candidate, certificate),
    )


def _stage(outcome: StageOutcome[Certificate | StagePoint]) -> JointRootStage:
    """The record of one stage outcome, with the summary of its retained point."""
    variance = outcome.variance
    if not isinstance(variance, PowerVariance):
        raise TypeError(NOT_ROOT)
    return JointRootStage(
        variance,
        outcome.attempts,
        outcome.retained,
        summary_of(outcome.certified) if isinstance(outcome.certified, Certificate) else None,
        outcome.status,
        outcome.iterations,
        outcome.evaluations,
        outcome.certified.check if isinstance(outcome.certified, StagePoint) else None,
    )


def _root(
    fit: _Fit, initializer: JointRootInitializer, merit: FloatArray
) -> tuple[tuple[StageOutcome[Certificate | StagePoint], ...], int, PathEnd, Certificate | StagePoint]:
    """The stages, the target stage's index, how the path ended, its certificate."""
    target = fit.system.variance
    if not isinstance(target, PowerVariance):
        raise TypeError(NOT_ROOT)
    options, work = fit.options, fit.work
    certifier = _StageCertifier(
        fit.system,
        certificate_controls(options),
        fit.reported,
        fit.frequency,
        merit,
        work,
    )
    system = fit.system

    def unit(variance: CancelledFamily) -> float:
        return score_unit(system.active_z, system.active_weights, variance)

    start = initializer.point
    opening = equations_of(system)(start, target).index
    kernel = RootKernel(
        equations_of(system),
        direction_of(system, options.rcond_min, work),
        _whitener(merit, work),
        options,
        fit.root_options,
        RootBudget(max(0, options.max_evaluations - initializer.evaluations)),
        work,
        unit,
        certified_stop=True,
        criterion=_criterion,
        runaway=runaway_stop(system.active_z, system.active_weights, target, opening),
    )
    iterations = RootBudget(max(0, options.max_iter - initializer.iterations))
    def replay(variance: CancelledFamily, gamma: FloatArray, reason: NativeReason) -> tuple[StagePoint, Status]:
        stage = same_system(system, variance)
        endpoint = None
        try:
            if variance == target:
                endpoint = work.run("root_equation_replay", lambda: stage.replay(gamma))
                moment = endpoint.moment
            else:
                moment = work.run("root_equation_replay", lambda: stage.moment(gamma))
        except (FloatingPointError, ValueError):
            moment = None
        check = joint_check(stage, moment, options, reason, "root")
        return StagePoint(gamma, check, endpoint), nonlinear_status(check, reason)

    run: RootRun[JointPoint, Certificate | StagePoint] = RootRun(
        kernel, iterations, certifier, initializer.converged,
        native_admission=fit.native_admission,
        replay=replay if fit.native_admission else None,
    )
    _, origin = nearest_convex(target)
    # D1 (R41, R67): the path in the power is the outer algorithm; the direct stage
    # at the target runs only where the path ends before it.
    newton = direction_of(system, options.rcond_min, work, newton_only=True)
    corrector = replace(run, kernel=replace(kernel, direction=newton))
    stages, final, ended = run_path(
        run, target, initializer.point, origin=origin.tau, corrector=corrector
    )
    index = next(position for position, stage in enumerate(stages) if stage is final)
    return stages, index, ended, final.certified


def _criterion(state: JointPoint) -> float:
    """``L = sum a l`` of the state, the measure of progress (R48)."""
    return state.criterion


# The runaway stop above tau = 2 with zero outcomes (R48 study, Question 3): the
# criterion is unbounded below there, and a fit ends once some zero row's index is
# more than this many units below its value at the start of the root solve.
RUNAWAY_DROP = 12.0


def runaway_stop(
    z: FloatArray,
    weights: FloatArray,
    variance: PowerVariance,
    opening: FloatArray,
) -> Callable[[JointPoint], str] | None:
    """The runaway stop of the rows of zero outcome above ``tau = 2``, or ``None``.

    ``opening`` is the index of the active rows at the start of the root solve (the
    Gamma fit, or a caller's start).  Below ``tau = 1`` and without zero outcomes
    on rows of positive weight there is no stop.
    """
    zero = (z == 0) & (weights > 0)
    if not (variance.tau > 2.0 and zero.any()):
        return None
    start = np.array(opening[zero], dtype=np.float64)

    def stop(state: JointPoint) -> str:
        with np.errstate(all="ignore"):
            drop = float(np.min(state.index[zero] - start))
        if not drop < -RUNAWAY_DROP:
            return ""
        return (
            f"runaway stop: the index of a zero-outcome row fell {-drop:.3g} below "
            f"its value at the start (limit {RUNAWAY_DROP:g}); the criterion is "
            "unbounded below on this sample"
        )

    return stop


def solve_joint_root(
    system: JointSystem,
    options: SolverOptions,
    root_options: RootOptions,
    *,
    start: Start | None,
    intercept: int | None,
    reported: ReportedScaleProvider | None,
    frequency: bool,
    native_admission: bool = False,
) -> Conclusion | JointRootCandidate | StartFailure:
    """Solve the joint equation outside ``[1, 2]`` and conclude (module docstring).

    Parameters
    ----------
    system : JointSystem
        The joint system of the fit, with a power variance outside ``[1, 2]``.
    options : SolverOptions
        The resolved options: the convex initializer's, the root solve's native
        tolerance, budgets, contraction, retry and ``rcond_min``, and the
        certificate's controls.
    root_options : RootOptions
        ``root_armijo``, ``root_max_backtracks``, ``root_max_iter``,
        ``merit_metric``, ``continuation`` and ``continuation_step``.
    start : Start or None
        The caller's start in the solver's coordinates, or ``None`` for the nearest
        convex initializer.
    intercept : int or None
        The intercept column of the design, for the convex initializer's automatic
        start.
    reported : ReportedScaleProvider or None
        The reported scale and standard errors of the fit's requested inference.
    frequency : bool
        Whether the weights are frequency weights.

    Returns
    -------
    Conclusion or StartFailure
        The conclusion of the root candidate, or the failure of the convex
        initializer's automatic start, where no candidate exists.

    Raises
    ------
    TypeError, ValueError
        A precondition does not hold.
    SpecificationError
        ``newton_provider="sklearn"`` without a verified installation, from the
        convex initializer.
    """
    _check(system, options, root_options, start)
    clock = (time.perf_counter(), time.process_time())
    fit = _Fit(system, options, root_options, reported, frequency, WorkLog(), clock, native_admission)
    initializer = _initializer(fit, start, intercept)
    if isinstance(initializer, StartFailure):
        return initializer
    merit, absence = _merit(fit, initializer)
    if merit is None:
        if native_admission:
            return JointRootCandidate(
                start=_opening(initializer, start), options=options, root_options=root_options,
                initializer=initializer, merit_metric=root_options.merit_metric, _merit_cholesky=None,
                stages=(), target_stage=None, continuation_used=False,
                _point=FloatStorage.store(initializer.point), reason=absence,
                work=fit.work.snapshot(), timing=fit.timing(), _native_system=system,
            )
        return _without_root(fit, initializer, start, absence)
    stages, index, ended, certificate = _root(fit, initializer, merit)
    used = len(stages) > 1
    final = stages[index]
    reason = final.attempts[final.retained].native
    candidate = JointRootCandidate(
        start=_opening(initializer, start),
        options=options,
        root_options=root_options,
        initializer=initializer,
        merit_metric=root_options.merit_metric,
        _merit_cholesky=FloatStorage.store(merit),
        stages=tuple(_stage(stage) for stage in stages),
        target_stage=index,
        continuation_used=used,
        _point=FloatStorage.store(certificate.gamma),
        reason=reason,
        work=fit.work.snapshot(),
        timing=fit.timing(),
        path_end=ended,
        _native_system=system if native_admission else None,
    )
    if isinstance(certificate, StagePoint):
        object.__setattr__(candidate, "_native_endpoint", certificate.evaluation)
        return candidate
    return _root_conclusion(candidate, certificate, stages)
