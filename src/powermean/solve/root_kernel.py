"""The shared root-Newton kernel: one attempt, one stage with its retry, continuation.

``design/02_computation.md``, Sections 5.3 (root Newton), 5.7 (its options) and 6 (the
continuation fallback).  The iteration of the cancelled solver, extracted unchanged so
that every system without a usable criterion runs the same one: the cancelled equation
outside ``tau in {1, 2}`` (:mod:`powermean.solve.cancelled_root`) and the joint
equation outside ``tau in [1, 2]`` (:mod:`powermean.solve.joint_root`).  Nothing here
knows a system.  A :class:`RootKernel` names three seams:

    equations   the fresh state of the system at a point under one stage variance,
                with its unnormalized moment ``S``
    direction   the Newton step ``delta`` of ``H delta = S`` at a state, ``H`` the
                actual negative Jacobian, by the system's own factorization
    whiten      ``u = L_M^-1 S``, ``||u||`` and ``phi = ||u||^2 / 2`` for the fixed
                positive-definite merit metric ``M = L_M L_M'``

and a :class:`RootCertifier` names the independent certification of a stage point.

One attempt (:func:`run_root_attempt`): the opening evaluation; then, until the native
criterion ``max |S| <= gradient_tol * unit`` holds or ``max_iter`` steps are spent, the
direction and an Armijo backtracking on ``phi``, its change formed as
``(u_t - u)'(u_t + u) / 2`` to limit cancellation, with the constant ``root_armijo``,
the contraction ``backtrack_factor`` and at most ``root_max_backtracks`` trials, each
trial charged to the evaluation budget before it is made.  A trial whose evaluation is
not representable is contracted, never accepted.  The native reasons are those of
:mod:`powermean.solve.newton_trace`; a native stop certifies nothing.

A certified stop (``RootKernel.certified_stop``, the joint systems): the native
criterion is a raw ``max |S|``, which can hold where the certificate's whitened score
or index correction still fails, and the certificate is unit-free while no fixed
reading of ``max |S|`` is equivalent to it in every unit.  So the native criterion
ends such an attempt only at a point whose fresh certificate passes at the strict
level.  Otherwise the attempt goes on and certifies every later point, ending at the
first strict one, or, as soon as a point is no measurable improvement on the best so
far (accepted before not accepted, else a common error below ``RETRY_FACTOR`` times
the best one), at the best point, which keeps the reason ``native_stop``; any other
stop past the native criterion also returns the best point.  The certificate of the
point an attempt ends at is the one the stage reads, so a stop at the strict level
costs no certificate beyond the stage's own.

One stage (:func:`run_root_stage`): an attempt with the iterations left, its fresh
certification, and the single retry of the convex solver's rule
(:mod:`powermean.solve.newton_retry`) when the attempt stopped natively short of the
certificate with a finite error and improved on the start; the retained point is
certified afresh before its status is composed.

Continuation (:func:`run_continuation`): when the direct stage on the target fails,
the policy is ``"fallback"``, the initializer was certified, the target is a power
variance and budgets remain, the stage variances of
:func:`~powermean.solve.cancelled_records.iter_continuation_variances` lead from the
initializer's own ``origin`` toward the target, each stage from the last certified
point. A failed parameter interval is bisected without adopting its failed point;
work ends at the target, a spent allowance, or an interval that cannot be subdivided.
Successful scheduled stages keep the order of the cancelled solver, whose origin is
``tau = 2``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import numpy as np

from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    NB2Variance,
)
from powermean.solve.assessment import Assessment
from powermean.solve.cancelled_records import (
    RootAttemptRecord,
    RootOptions,
)
from powermean.solve.continuation_path import MAX_REFINED_STAGES, ContinuationPath
from powermean.solve.factorization import SingularJacobianError
from powermean.solve.newton_retry import (
    RETRY_FACTOR,
    improved,
    short_of_strict,
    verdict,
)
from powermean.solve.newton_trace import NativeReason
from powermean.solve.options import SolverOptions
from powermean.solve.quantities import euclidean_norm
from powermean.solve.status import Status

# ``u``, ``||u||`` and ``phi`` of a whitened moment.
Whitened = tuple[FloatArray, float, float]


class RootState(Protocol):
    """A fresh state of a system at one point: the point and its moment ``S``."""

    @property
    def theta(self) -> FloatArray:
        """The coefficients of the point, in the coordinates of the solve."""
        ...

    @property
    def score(self) -> FloatArray:
        """The unnormalized moment ``S`` at the point."""
        ...


@dataclass
class RootBudget:
    """Remaining root work, separate from convex pointwise-loss call kinds."""

    limit: int
    used: int = 0


@dataclass(frozen=True)
class RootKernel[StateT: RootState]:
    """The seams of one root solve (module docstring), its controls and its budget.

    ``budget`` is the evaluation budget shared by every attempt of the solve; it is
    charged before each evaluation is made.  ``work`` counts the operations.
    ``unit``, where given, is the unit of the moment under a stage variance, so that
    the native criterion reads ``max |S|`` in the unit of the outcome (ruling 68);
    without it ``options.gradient_tol`` is read as given.  ``certified_stop`` makes
    the native criterion end an attempt only at a point whose certificate passes at
    the strict level (module docstring); a system adapter with its own attempt seam
    does not read it.  ``criterion``, where given (the joint systems, R48 and R59),
    is the value ``L`` of the system's criterion at a state, with ``S = -grad L``:
    the search is then Armijo on ``L`` (:func:`_criterion_step`) instead of on the
    merit.  ``runaway``, where given, reads each accepted state and returns the
    message of the runaway stop, or an empty string.
    """

    equations: Callable[[FloatArray, CancelledFamily], StateT]
    direction: Callable[[StateT], FloatArray]
    whiten: Callable[[FloatArray], Whitened]
    options: SolverOptions
    root_options: RootOptions
    budget: RootBudget
    work: WorkLog
    unit: Callable[[CancelledFamily], float] | None = None
    certified_stop: bool = False
    criterion: Callable[[StateT], float] | None = None
    runaway: Callable[[StateT], str] | None = None
    # Only convergence-mode assessed stages require an actual native score stop.
    # Existing light intermediate stages retain their established floor rule.
    require_native_stop: bool = False


class RootCertifier[CertifiedT](Protocol):
    """The independent certification of a stage point, and what a stage reads of it."""

    def certify(self, variance: CancelledFamily, point: FloatArray) -> CertifiedT:
        """The fresh certificate of ``point`` on the equation of ``variance``."""
        ...

    def accepted(self, certified: CertifiedT) -> bool:
        """Whether the certificate passes at either level."""
        ...

    def assessment(self, certified: CertifiedT) -> Assessment:
        """The retry reading of the certificate."""
        ...

    def status(self, certified: CertifiedT, native: NativeReason) -> Status:
        """The status of the certificate beside the native reason of its attempt."""
        ...

    def point(self, certified: CertifiedT) -> FloatArray:
        """The point that the certificate assessed."""
        ...


@dataclass(frozen=True)
class RootRun[StateT: RootState, CertifiedT]:
    """One root solve, with optional canonical system-adapter call-through seams.

    The cancelled adapter preserves its existing attempt/stage mutation boundaries;
    those wrappers delegate back to this one shared numerical implementation.
    ``light``, where given, records a stage before the target of :func:`run_path`
    from its attempt's point and native reason, without a certificate (R43).
    """

    kernel: RootKernel[StateT]
    iter_budget: RootBudget
    certifier: RootCertifier[CertifiedT]
    continuation_origin_ready: bool
    attempt: Callable[[CancelledFamily, FloatArray, int], RootAttemptRecord] | None = (
        None
    )
    stage: Callable[[CancelledFamily, FloatArray], StageOutcome[CertifiedT]] | None = (
        None
    )
    light: (
        Callable[[CancelledFamily, FloatArray, NativeReason], tuple[CertifiedT, Status]]
        | None
    ) = None
    runaway_certificate: Callable[[CancelledFamily, FloatArray], CertifiedT] | None = (
        None
    )
    native_admission: bool = False
    replay: (
        Callable[[CancelledFamily, FloatArray, NativeReason], tuple[CertifiedT, Status]]
        | None
    ) = None
    # An optional current-point stop after the native line search stalls. A
    # declined offer leaves the original native failure and path intact.
    stall: Callable[[CancelledFamily, FloatArray], CertifiedT | None] | None = None

    def __post_init__(self) -> None:
        """A convergence stage names its fresh replay, separate from its solver."""
        if self.native_admission:
            if self.replay is None:
                raise ValueError("native stage admission requires a fresh replay")
            object.__setattr__(
                self,
                "kernel",
                replace(self.kernel, certified_stop=False, require_native_stop=True),
            )


@dataclass(frozen=True, eq=False)
class StageOutcome[CertifiedT]:
    """Trace and certification of one variance stage (direct or continuation)."""

    variance: CancelledFamily
    attempts: tuple[RootAttemptRecord, ...]
    retained: int
    certified: CertifiedT
    status: Status
    iterations: int = 0
    evaluations: int = 0


# ------------------------------------------------------------------- one attempt


def converged[StateT: RootState](
    kernel: RootKernel[StateT], score: FloatArray, variance: CancelledFamily
) -> bool:
    """Apply native gradient_tol; final certificate tolerances are independent."""
    grad_inf = float(np.max(np.abs(score))) if score.size else 0.0
    tolerance = kernel.options.gradient_tol
    if kernel.unit is not None:
        tolerance *= kernel.unit(variance)
    return grad_inf <= tolerance


def _line_search_step[StateT: RootState](
    kernel: RootKernel[StateT],
    stage_variance: CancelledFamily,
    theta: FloatArray,
    delta: FloatArray,
    *,
    u_curr: FloatArray,
    phi_curr: float,
) -> tuple[StateT | None, FloatArray, float, int, NativeReason | None]:
    """Run difference-based Armijo backtracking from ``theta`` along ``delta``."""
    step_size, backtracks = 1.0, 0
    for _ in range(kernel.root_options.root_max_backtracks):
        if kernel.budget.used >= kernel.budget.limit:
            return None, u_curr, phi_curr, backtracks, "evaluation_limit"
        kernel.budget.used += 1
        backtracks += 1
        theta_trial = theta + step_size * delta

        def evaluate_trial(point: FloatArray = theta_trial) -> StateT:
            return kernel.equations(point, stage_variance)

        try:
            trial_state = kernel.work.run("root_equations", evaluate_trial)
            u_trial, _norm_trial, phi_trial = kernel.whiten(trial_state.score)
            delta_phi = 0.5 * float(np.dot(u_trial - u_curr, u_trial + u_curr))
        except (FloatingPointError, ValueError):
            step_size *= kernel.options.backtrack_factor
            continue

        rhs = -2.0 * kernel.root_options.root_armijo * step_size * phi_curr
        if delta_phi <= rhs or converged(kernel, trial_state.score, stage_variance):
            return trial_state, u_trial, phi_trial, backtracks, None
        step_size *= kernel.options.backtrack_factor
    return None, u_curr, phi_curr, backtracks, "line_search_failure"


# The roundoff band of the convex solver's line search (:mod:`powermean.solve.
# line_search`): 16 spacings of the doubles at one, relative to the criterion.
_ROUNDOFF = 16.0 * float(np.finfo(np.float64).eps)


def _criterion_step[StateT: RootState](
    kernel: RootKernel[StateT],
    stage_variance: CancelledFamily,
    state: StateT,
    delta: FloatArray,
    value: float,
) -> tuple[StateT | None, float, int, NativeReason | None, bool]:
    """Armijo backtracking on the criterion from ``state`` along ``delta`` (R48).

    The convex solver's rule and constants (``armijo``, ``backtrack_factor``,
    ``max_backtracks``; :func:`powermean.solve.line_search.line_search`): a trial is
    accepted when ``L(t) - L <= -t armijo S'delta``, or, within the roundoff band
    ``16 eps |L|``, when ``sum |S(t)| < sum |S|``.  A trial is never accepted because
    the caller's gradient test passes there.  A direction that is not a descent
    direction of ``L`` (``S'delta <= 0``) stops the attempt before any trial.  The
    last value says whether the accepted trial was taken in the roundoff band: the
    criterion no longer measures progress there.
    """
    criterion = kernel.criterion
    assert criterion is not None
    options = kernel.options
    with np.errstate(all="ignore"):
        decrement = float(np.dot(state.score, delta))
    if not (math.isfinite(decrement) and decrement > 0.0):
        return None, value, 0, "non_descent_direction", False
    armijo_term = -options.armijo * decrement
    tiny = abs(value) * _ROUNDOFF
    absolute = float(np.sum(np.abs(state.score)))
    theta = state.theta
    step_size, backtracks = 1.0, 0
    for _ in range(options.max_backtracks):
        if kernel.budget.used >= kernel.budget.limit:
            return None, value, backtracks, "evaluation_limit", False
        kernel.budget.used += 1
        backtracks += 1
        with np.errstate(all="ignore"):
            theta_trial = theta + step_size * delta

        def evaluate_trial(point: FloatArray = theta_trial) -> StateT:
            return kernel.equations(point, stage_variance)

        try:
            trial_state = kernel.work.run("root_equations", evaluate_trial)
            trial_value = criterion(trial_state)
        except (FloatingPointError, ValueError):
            step_size *= options.backtrack_factor
            continue
        change = trial_value - value
        smaller = float(np.sum(np.abs(trial_state.score))) < absolute
        if change <= step_size * armijo_term:
            return trial_state, trial_value, backtracks, None, False
        if abs(change) <= tiny and smaller:
            return trial_state, trial_value, backtracks, None, True
        step_size *= options.backtrack_factor
    return None, value, backtracks, "line_search_failure", False


def _recorded_merit[StateT: RootState](
    kernel: RootKernel[StateT], score: FloatArray
) -> tuple[FloatArray, float]:
    """``u`` and ``phi`` of an accepted state, kept for the record only.

    Under the criterion search the merit decides nothing; a merit that is not
    representable at an accepted point is recorded as infinite.
    """
    try:
        u, _norm, phi = kernel.whiten(score)
    except (FloatingPointError, ValueError):
        return np.full(score.shape, math.inf), math.inf
    return u, phi


def _search[StateT: RootState](
    kernel: RootKernel[StateT],
    stage_variance: CancelledFamily,
    state: StateT,
    delta: FloatArray,
    current: tuple[FloatArray, float, float],
) -> tuple[StateT | None, FloatArray, float, int, NativeReason | None, float, bool]:
    """One line search: on the merit, or on the kernel's criterion where given.

    ``current`` holds ``u``, ``phi`` and the criterion value at ``state``; returns
    the accepted state, its ``u`` and ``phi``, the trials, the stop reason, the
    criterion value at the accepted state (unchanged without one) and whether the
    criterion's search accepted it in its roundoff band.
    """
    u_curr, phi_curr, value = current
    if kernel.criterion is None:
        found, u_next, phi_next, bt, reason = _line_search_step(
            kernel,
            stage_variance,
            state.theta,
            delta,
            u_curr=u_curr,
            phi_curr=phi_curr,
        )
        return found, u_next, phi_next, bt, reason, value, False
    found, value, bt, reason, floor = _criterion_step(
        kernel, stage_variance, state, delta, value
    )
    if found is None:
        return found, u_curr, phi_curr, bt, reason, value, False
    u_next, phi_next = _recorded_merit(kernel, found.score)
    return found, u_next, phi_next, bt, reason, value, floor


def _stop_record(
    opening: FloatStorage,
    theta: FloatArray,
    native: NativeReason,
    counts: tuple[int, int, int],
    merit: tuple[float, float],
    *,
    msg: str,
) -> RootAttemptRecord:
    """Construct an immutable ``RootAttemptRecord``."""
    pt, (it, ev, bt), (m0, m1) = FloatStorage.store(theta), counts, merit
    return RootAttemptRecord(opening, pt, native, it, ev, bt, m0, m1, msg)


def _strict(assessed: Assessment, tol: float) -> bool:
    """Whether an assessment passes at the strict level.

    The two levels of a certificate differ only in the tolerance on the scaled score
    and the index correction (:func:`~powermean.solve.newton_retry.short_of_strict`).
    """
    return assessed.accepted and not short_of_strict(assessed, tol)


def _progress(assessed: Assessment, best: Assessment) -> bool:
    """Measurable improvement of a certificate on the best one of the attempt."""
    if assessed.accepted != best.accepted:
        return assessed.accepted
    return math.isfinite(assessed.error) and assessed.error < RETRY_FACTOR * best.error


@dataclass(frozen=True)
class _End:
    """Where an attempt ends at a check of the stop: the point, its merit, why."""

    theta: FloatArray
    merit: float
    msg: str


class _Stop[StateT: RootState]:
    """The stop of one attempt: native, or certified (module docstring).

    ``best`` is the best certified point past the native criterion; once there is
    one, every later point is certified.
    """

    def __init__(
        self,
        kernel: RootKernel[StateT],
        variance: CancelledFamily,
        assess: Callable[[FloatArray], Assessment] | None,
    ) -> None:
        self._kernel, self._variance, self._assess = kernel, variance, assess
        self._best: tuple[FloatArray, Assessment, float] | None = None

    def check(
        self,
        theta: FloatArray,
        score: FloatArray,
        merit: float,
        *,
        floor: bool = False,
    ) -> _End | None:
        """The end of the attempt at ``theta`` with moment ``score``, or ``None``.

        ``floor``: the point was accepted in the roundoff band of the criterion's
        search, which no longer measures progress; the certified stop then reads
        the certificate there as it does past the native criterion.
        """
        kernel, best = self._kernel, self._best
        if best is None and not floor and not converged(kernel, score, self._variance):
            return None
        if self._assess is None:
            if kernel.require_native_stop and not converged(
                kernel, score, self._variance
            ):
                return None
            return _End(theta, merit, "root tol met")
        assessed = self._assess(theta)
        if _strict(assessed, kernel.options.tol):
            msg = "root tol met" if best is None else "root tol met; certified"
            return _End(theta, merit, msg)
        if best is not None and not _progress(assessed, best[1]):
            return self.at_best("certificate stopped improving")
        self._best = (np.array(theta, dtype=np.float64), assessed, merit)
        return None

    def at_best(self, why: str) -> _End | None:
        """The best certified point past the native criterion, if there is one."""
        if self._best is None:
            return None
        theta, _, merit = self._best
        return _End(theta, merit, f"root tol met; {why}")


def run_root_attempt[StateT: RootState](
    kernel: RootKernel[StateT],
    stage_variance: CancelledFamily,
    start_theta: FloatArray,
    *,
    max_iter: int,
    assess: Callable[[FloatArray], Assessment] | None = None,
) -> RootAttemptRecord:
    """Execute one damped nonsymmetric root-Newton attempt on ``stage_variance``.

    ``assess``, the assessment of a point's fresh certificate on the stage equation,
    makes the stop a certified one (module docstring); without it the native
    criterion ends the attempt.  Past the native criterion, every other stop ends at
    the best certified point with the reason ``native_stop``.
    """
    opening = FloatStorage.store(start_theta)
    theta, nan_pair = opening.view(), (float("nan"), float("nan"))
    if kernel.budget.used >= kernel.budget.limit:
        msg = "evaluation limit reached before opening evaluation"
        return _stop_record(
            opening, theta, "evaluation_limit", (0, 0, 0), nan_pair, msg=msg
        )
    evals_start = kernel.budget.used
    kernel.budget.used += 1
    try:
        state = kernel.work.run(
            "root_equations", lambda: kernel.equations(theta, stage_variance)
        )
        u_curr, _norm_curr, phi_curr = kernel.whiten(state.score)
        value = math.nan if kernel.criterion is None else kernel.criterion(state)
    except (FloatingPointError, ValueError) as err:
        counts = (0, kernel.budget.used - evals_start, 0)
        return _stop_record(
            opening, theta, "numerical_breakdown", counts, nan_pair, msg=str(err)
        )

    initial_merit, total_bt = phi_curr, 0
    stop = _Stop(kernel, stage_variance, assess)
    reason: NativeReason = "iteration_limit"
    msg = "root_max_iter reached"
    floor = False
    for step_idx in range(max_iter + 1):
        counts = (step_idx, kernel.budget.used - evals_start, total_bt)
        end = stop.check(theta, state.score, phi_curr, floor=floor)
        if end is not None:
            merit_pair = (initial_merit, end.merit)
            return _stop_record(
                opening, end.theta, "native_stop", counts, merit_pair, msg=end.msg
            )
        if floor and kernel.require_native_stop:
            reason = "line_search_failure"
            msg = "roundoff floor reached before the native root tolerance"
            break
        if step_idx == max_iter:
            break
        try:
            delta = kernel.direction(state)
        except (SingularJacobianError, FloatingPointError, ValueError) as err:
            reason = (
                "factorization_failure"
                if isinstance(err, SingularJacobianError)
                else "numerical_breakdown"
            )
            msg = str(err)
            break
        next_state, u_next, phi_next, bt, stop_reason, value, floor = _search(
            kernel, stage_variance, state, delta, (u_curr, phi_curr, value)
        )
        total_bt += bt
        if stop_reason is not None or next_state is None:
            reason = "line_search_failure" if stop_reason is None else stop_reason
            msg = f"line search stopped with {reason}"
            counts = (step_idx, kernel.budget.used - evals_start, total_bt)
            break
        theta, state, u_curr, phi_curr = next_state.theta, next_state, u_next, phi_next
        _norm_curr = euclidean_norm(u_curr)
        runaway = "" if kernel.runaway is None else kernel.runaway(state)
        if runaway:
            reason, msg = "numerical_breakdown", runaway
            counts = (step_idx + 1, kernel.budget.used - evals_start, total_bt)
            break

    if reason == "iteration_limit":
        counts = (max_iter, kernel.budget.used - evals_start, total_bt)
    end = stop.at_best(f"then {reason}")
    if end is not None:
        merit_pair = (initial_merit, end.merit)
        return _stop_record(
            opening, end.theta, "native_stop", counts, merit_pair, msg=end.msg
        )
    return _stop_record(
        opening, theta, reason, counts, (initial_merit, phi_curr), msg=msg
    )


# --------------------------------------------------------------------- one stage


def _should_retry[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    stage_variance: CancelledFamily,
    start_theta: FloatArray,
    first: RootAttemptRecord,
    first_cert: CertifiedT,
    *,
    stage_max_iter: int,
) -> tuple[bool, bool]:
    """Whether a stage attempt warrants its single retry; whether the start was read."""
    kernel, certifier = run.kernel, run.certifier
    if run.native_admission:
        return False, False
    can_retry = (
        kernel.options.retry == 1
        and not certifier.accepted(first_cert)
        and first.native == "native_stop"
        and first.iterations < stage_max_iter
        and run.iter_budget.used < run.iter_budget.limit
        and kernel.budget.used < kernel.budget.limit
    )
    if not can_retry:
        return False, False
    first_assess = certifier.assessment(first_cert)
    if not first_assess.finite_error:
        return False, False
    init_cert = certifier.certify(stage_variance, start_theta)
    return improved(first_assess, certifier.assessment(init_cert)), True


class _Latest[CertifiedT]:
    """The certifier of one attempt's stage, keeping the latest certificate it made.

    The certificate of the point that a certified stop ends at was made by the attempt
    as its last one; the stage reads it instead of certifying that point again.  Only
    the latest certificate is kept, and only for the same point, so that no
    certificate made before another one is read.
    """

    def __init__(
        self, certifier: RootCertifier[CertifiedT], variance: CancelledFamily
    ) -> None:
        self._certifier, self._variance = certifier, variance
        self._latest: tuple[FloatArray, CertifiedT] | None = None

    def certify(self, point: FloatArray) -> CertifiedT:
        """The fresh certificate of ``point``, or the latest one if made at it."""
        latest = self._latest
        if latest is not None and _same_point(latest[0], point):
            return latest[1]
        certified = self._certifier.certify(self._variance, point)
        self._latest = (np.array(point, dtype=np.float64), certified)
        return certified

    def assess(self, point: FloatArray) -> Assessment:
        """The assessment of the certificate of ``point`` (made afresh)."""
        self._latest = None
        return self._certifier.assessment(self.certify(point))


def _same_point(kept: FloatArray, point: FloatArray) -> bool:
    """Whether two points hold the same values bit for bit."""
    found = np.asarray(point, dtype=np.float64)
    return kept.shape == found.shape and kept.tobytes() == found.tobytes()


def run_root_stage[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    stage_variance: CancelledFamily,
    start_theta: FloatArray,
) -> StageOutcome[CertifiedT]:
    """Run one root-Newton stage (including its optional retry) and certify it."""
    kernel, certifier = run.kernel, run.certifier
    rem_global = max(0, run.iter_budget.limit - run.iter_budget.used)
    stage_max_iter = min(kernel.root_options.root_max_iter, rem_global)
    first, latest = _attempt(run, stage_variance, start_theta, stage_max_iter)
    run.iter_budget.used += first.iterations
    if run.native_admission:
        assert run.replay is not None
        checked = (
            run.stall(stage_variance, first.point)
            if run.stall is not None and first.native == "line_search_failure"
            else None
        )
        if checked is None:
            replayed, status = run.replay(stage_variance, first.point, first.native)
        else:
            first = replace(
                first, native="native_stop", newton_stall=True,
                message=f"{first.message}; original-index Newton stop at the stalled point",
            )
            replayed, status = checked, "converged"
        return StageOutcome(
            stage_variance,
            (first,),
            0,
            replayed,
            status,
            first.iterations,
            first.evaluations,
        )
    runaway_certificate = run.runaway_certificate
    first_cert = (
        runaway_certificate(stage_variance, first.point)
        if runaway_certificate is not None and _attempt_ran_away(first)
        else latest.certify(first.point)
    )
    retry, assessed_start = _should_retry(
        run,
        stage_variance,
        start_theta,
        first,
        first_cert,
        stage_max_iter=stage_max_iter,
    )
    if not retry:
        if assessed_start:
            first_cert = certifier.certify(stage_variance, first.point)
        status = certifier.status(first_cert, first.native)
        it, ev = first.iterations, first.evaluations
        return StageOutcome(stage_variance, (first,), 0, first_cert, status, it, ev)

    first_assess = certifier.assessment(first_cert)
    rem_iter = min(
        stage_max_iter - first.iterations,
        max(0, run.iter_budget.limit - run.iter_budget.used),
    )
    second, latest = _attempt(run, stage_variance, first.point, rem_iter)
    run.iter_budget.used += second.iterations
    second_cert = latest.certify(second.point)
    _, keep_first = verdict(first_assess, certifier.assessment(second_cert))
    idx = 0 if keep_first else 1
    chosen_cert = first_cert if keep_first else second_cert
    chosen_att = first if keep_first else second
    if keep_first:
        chosen_cert = certifier.certify(stage_variance, chosen_att.point)
    status = certifier.status(chosen_cert, chosen_att.native)
    it = first.iterations + second.iterations
    ev = first.evaluations + second.evaluations
    return StageOutcome(
        stage_variance, (first, second), idx, chosen_cert, status, it, ev
    )


def _attempt[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    variance: CancelledFamily,
    point: FloatArray,
    max_iter: int,
) -> tuple[RootAttemptRecord, _Latest[CertifiedT]]:
    """Keep a system adapter's canonical attempt seam, without copying the kernel.

    Returns the attempt and the certifier of its stage, which holds the certificate
    of the point a certified stop ended at.
    """
    latest = _Latest(run.certifier, variance)
    if run.attempt is not None:
        return run.attempt(variance, point, max_iter), latest
    assess = (
        latest.assess
        if run.kernel.certified_stop and not run.native_admission
        else None
    )
    record = run_root_attempt(
        run.kernel, variance, point, max_iter=max_iter, assess=assess
    )
    return record, latest


# ------------------------------------------------------------------ continuation


def _stage_accepted[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT], stage: StageOutcome[CertifiedT]
) -> bool:
    """A fresh replay alone cannot admit a failed native convergence stage."""
    if run.native_admission and (
        not stage.attempts
        or stage.attempts[stage.retained].native != "native_stop"
    ):
        return False
    return run.certifier.accepted(stage.certified)


def run_continuation[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    target_variance: CancelledFamily,
    theta_start: FloatArray,
    direct: StageOutcome[CertifiedT],
    *,
    origin: float | NB2Variance,
    refine: bool = False,
) -> tuple[tuple[StageOutcome[CertifiedT], ...], StageOutcome[CertifiedT], bool]:
    """The lazy continuation schedule from ``theta_start``, when it applies.

    A numeric origin is tau. An NB2 origin explicitly admits a kappa path; a tau
    initializer does not itself define such a path.

    Returns every stage run (the direct one first), the stage of the target variance
    (the direct one unless a continuation stage reached the target) and whether any
    continuation stage ran.
    """
    kernel, certifier = run.kernel, run.certifier
    if (
        _stage_accepted(run, direct)
        or (run.native_admission and direct.status == "equation_check_failed")
        or kernel.root_options.continuation != "fallback"
        or not run.continuation_origin_ready
        or (
            isinstance(target_variance, NB2Variance)
            and not isinstance(origin, NB2Variance)
        )
        or kernel.budget.used >= kernel.budget.limit
        or run.iter_budget.used >= run.iter_budget.limit
    ):
        return (direct,), direct, False

    max_stages = min(
        kernel.budget.limit - kernel.budget.used,
        max(1, run.iter_budget.limit - run.iter_budget.used),
    )
    stages: list[StageOutcome[CertifiedT]] = [direct]
    final_stage, curr_theta = direct, theta_start
    path = ContinuationPath(
        target_variance,
        kernel.root_options.continuation_step,
        max_stages,
        origin=origin,
        refine=refine and kernel.root_options.root_max_iter >= 3,
    )
    refined_stages = 0
    while len(stages) <= max_stages:
        step_var = path.next_variance()
        if (
            step_var is None
            or kernel.budget.used >= kernel.budget.limit
            or run.iter_budget.used >= run.iter_budget.limit
        ):
            break
        if path.refined:
            if refined_stages >= MAX_REFINED_STAGES:
                break
            refined_stages += 1
            # Added stages use the same kernel's certified stopping method. Native
            # raw-score stopping alone can stall a path near weak curvature.
            refining = replace(
                run,
                kernel=replace(kernel, certified_stop=not run.native_admission),
                attempt=None,
                stage=None,
            )
            stage = run_root_stage(refining, step_var, curr_theta)
        else:
            stage = (
                run_root_stage(run, step_var, curr_theta)
                if run.stage is None
                else run.stage(step_var, curr_theta)
            )
        stages.append(stage)
        if step_var == target_variance:
            final_stage = stage
            if run.native_admission and stage.status == "equation_check_failed":
                break
        if _stage_accepted(run, stage):
            curr_theta = certifier.point(stage.certified)
            path.accepted(step_var)
        elif not path.rejected(step_var):
            break
    return tuple(stages), final_stage, len(stages) > 1


# ------------------------------------------------------- the path as the outer loop

# How a path solve ended (:func:`run_path`): the path reached the target; a stage
# ended on the kernel's runaway stop; the path ended before the target and the
# direct stage at the target ran from the start; or no path applied and only the
# direct stage ran.
PathEnd = Literal["path", "runaway", "direct after path", "direct"]
# The message of an attempt ended by the kernel's runaway stop begins with this.
RUNAWAY_PREFIX = "runaway stop"
# R27: a failed step of the path is halved at most a small number of times (2 to
# 4); on the path of :func:`run_path` the bound holds for each failed scheduled step.
PATH_HALVINGS = 4


def _attempt_ran_away(attempt: RootAttemptRecord) -> bool:
    """Whether this attempt ended on the runaway stop."""
    return attempt.native == "numerical_breakdown" and attempt.message.startswith(
        RUNAWAY_PREFIX
    )


def _ran_away[CertifiedT](stage: StageOutcome[CertifiedT]) -> bool:
    """Whether an attempt of the stage ended on the runaway stop."""
    return any(_attempt_ran_away(attempt) for attempt in stage.attempts)


def run_path[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    target_variance: CancelledFamily,
    theta_start: FloatArray,
    *,
    origin: float,
    refine: bool = True,
    corrector: RootRun[StateT, CertifiedT] | None = None,
) -> tuple[tuple[StageOutcome[CertifiedT], ...], StageOutcome[CertifiedT], PathEnd]:
    """The path in the power from the start's ``origin`` to the target (R41, R67).

    The joint systems' order: the stages of the continuation schedule
    (:func:`~powermean.solve.cancelled_records.iter_continuation_variances`, the
    target last; a target within one step of the origin is the only stage), each
    from the last accepted point by :func:`run_root_stage` with ``corrector`` (the
    same solve with the path's own direction, sharing ``run``'s budgets; ``run``
    itself where not given; where it has a ``light`` seam, the stages before the
    target carry only the light check of R43, :func:`_light_stage`); a failed stage
    interval is bisected by
    :class:`~powermean.solve.continuation_path.ContinuationPath`, at most
    :data:`PATH_HALVINGS` times for each failed scheduled step (R27).  A stage ended
    by the runaway stop ends the solve there, after one closing stage on the target
    equation from its point: the criterion is unbounded below on the sample.  Only
    when the path ends before the target does the direct stage at the target run,
    from ``theta_start``.
    Where no path applies (policy ``"never"``, an initializer that is not the
    converged convex fit, or an NB2 target) the direct stage alone runs.

    Returns every stage run, the stage retained at the target and how it ended.
    """
    kernel, certifier = run.kernel, run.certifier
    if (
        kernel.root_options.continuation != "fallback"
        or not run.continuation_origin_ready
        or isinstance(target_variance, NB2Variance)
    ):
        direct = run_root_stage(run, target_variance, theta_start)
        return (direct,), direct, "direct"
    max_stages = min(
        kernel.budget.limit - kernel.budget.used,
        max(1, run.iter_budget.limit - run.iter_budget.used),
    )
    path = ContinuationPath(
        target_variance,
        kernel.root_options.continuation_step,
        max_stages,
        origin=origin,
        refine=refine and kernel.root_options.root_max_iter >= 3,
        direct_failed=False,
        max_refinements=PATH_HALVINGS,
        per_step=True,
    )
    stages: list[StageOutcome[CertifiedT]] = []
    curr_theta = theta_start
    stage_run = run if corrector is None else corrector
    while len(stages) < max_stages:
        step_var = path.next_variance()
        if (
            step_var is None
            or kernel.budget.used >= kernel.budget.limit
            or run.iter_budget.used >= run.iter_budget.limit
        ):
            break
        if stage_run.light is not None and step_var != target_variance:
            stage = _light_stage(stage_run, step_var, curr_theta)
        else:
            stage = run_root_stage(stage_run, step_var, curr_theta)
        stages.append(stage)
        if (
            stage_run.native_admission
            and step_var == target_variance
            and stage.status == "equation_check_failed"
        ):
            return tuple(stages), stage, "path"
        if _stage_accepted(stage_run, stage):
            if step_var == target_variance:
                return tuple(stages), stage, "path"
            curr_theta = certifier.point(stage.certified)
            path.accepted(step_var)
        elif _ran_away(stage):
            if step_var != target_variance:
                # The closing stage on the target equation, from the point where the
                # path ran away, by the direct stage's own iteration: the solve's
                # conclusion is always on the target.
                runaway = stage.attempts[stage.retained].point
                stage = run_root_stage(run, target_variance, runaway)
                stages.append(stage)
            return tuple(stages), stage, "runaway"
        elif not path.rejected(step_var):
            break
    direct = run_root_stage(run, target_variance, theta_start)
    stages.append(direct)
    return tuple(stages), direct, "direct after path"


def _light_stage[StateT: RootState, CertifiedT](
    run: RootRun[StateT, CertifiedT],
    variance: CancelledFamily,
    start: FloatArray,
) -> StageOutcome[CertifiedT]:
    """A stage before the target of the path, with the light check of R43.

    One attempt ended by the native test (no certified stop, no retry); the
    adapter's ``light`` record of its point and native reason is what the path
    reads (accepted on a native stop).  No certificate is formed: the full
    certificate is for the final result.
    """
    assert run.light is not None
    kernel = replace(run.kernel, certified_stop=False, require_native_stop=False)
    remaining = max(0, run.iter_budget.limit - run.iter_budget.used)
    max_iter = min(kernel.root_options.root_max_iter, remaining)
    record = run_root_attempt(kernel, variance, start, max_iter=max_iter)
    run.iter_budget.used += record.iterations
    certified, status = run.light(variance, record.point, record.native)
    return StageOutcome(
        variance,
        (record,),
        0,
        certified,
        status,
        record.iterations,
        record.evaluations,
    )


def path_max_stages(evaluations: int, iterations: int) -> int:
    """The stage allowance of :func:`run_path` from its fresh root budgets."""
    return min(evaluations, max(1, iterations))


@dataclass(frozen=True)
class PathStage:
    """What :func:`replay_path` reads of one recorded stage."""

    variance: CancelledFamily
    accepted: bool
    ran_away: bool
    equation_check_failed: bool = False


def replay_path(
    target: CancelledFamily,
    stages: tuple[PathStage, ...],
    *,
    step: float,
    origin: float,
    max_stages: int,
    refine: bool,
    end: str,
) -> tuple[int | None, ...] | None:
    """The opening of each recorded stage of :func:`run_path`, or ``None``.

    Replays the path on the recorded acceptances: each entry is the position of
    the stage whose retained point that stage opened at, ``None`` for the start.
    ``None`` is returned when the recorded variances, their order or the end are
    not the path's.  A path cut short by the budgets is a prefix of its schedule.
    """
    count = len(stages)
    if count == 0 or count > max_stages + 2:
        return None
    if end == "direct":
        return (None,) if count == 1 and stages[0].variance == target else None
    path = ContinuationPath(
        target,
        step,
        max_stages,
        origin=origin,
        refine=refine,
        direct_failed=False,
        max_refinements=PATH_HALVINGS,
        per_step=True,
    )
    openings: list[int | None] = []
    last: int | None = None
    ended = False
    for position, stage in enumerate(stages):
        closing = position == count - 1
        if closing and end == "direct after path":
            return (*openings, None) if stage.variance == target else None
        if (
            closing
            and end == "runaway"
            and position > 0
            and stages[position - 1].ran_away
            and stages[position - 1].variance != target
        ):
            return (*openings, position - 1) if stage.variance == target else None
        if ended or stage.variance != path.next_variance():
            return None
        openings.append(last)
        if stage.equation_check_failed:
            return (
                tuple(openings)
                if closing
                and end == "path"
                and stage.variance == target
                and not stage.accepted
                and not stage.ran_away
                else None
            )
        if stage.accepted:
            if stage.variance == target:
                return tuple(openings) if closing and end == "path" else None
            last = position
            path.accepted(stage.variance)
        elif stage.ran_away:
            if stage.variance == target:
                return tuple(openings) if closing and end == "runaway" else None
        elif not path.rejected(stage.variance):
            ended = True
    return None
