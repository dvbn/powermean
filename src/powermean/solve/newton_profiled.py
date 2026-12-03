"""The internal profiled Newton solver of the joint system with absorbed effects.

``design/02_computation.md``, Sections 4, 5.1, 5.2, 5.7 and 6; ``DESIGN.md``, Sections
5.3 and 6.2; decisions D10, D24, D40, D47, D48, D50, D51 and D68 to D72; the ledger row
M1.11 and its iteration-trigger note; the M1.11 contract with its conditional outline,
mechanics B, sample bridge, partial trace, correction C reconciliation and D addendum.
Task M1.11: the explicitly selected private organization ``absorbed='profiled'`` for the
power family with ``tau`` in ``[1, 2]`` and NB2.  No public route, default organization,
certificate, covariance or other organization.

:func:`solve` takes the accepted immutable final sample of task M1.10, the working
variance of its request, the resolved options, the explicit absorbed options, a required
trigger with its admission of an outcome and an optional independent full-point
assessor, and returns a candidate with its trace (:class:`ProfiledCandidate`), never a
certified fit.

The private normal NumericFit entry can select the human-authorized retained
nonlinear backend. Its execution tag and history route say so explicitly: trials
and the first cold opening solve one conditional FE block, with the remaining FE
coordinates updated by Newton, not profiled to completion. Warm retry openings
and fresh final work remain all-FE. After an eligible cold solver failure, the
same backend may use its single retry with a cold all-FE opening. Public/direct
and ineligible calls retain the original organization below.

Slopes.  The damped Newton iteration of :mod:`powermean.solve.newton_convex` with the
provider of ``newton_provider`` (both drive the same profiled linear loss), from zero
slopes (the intercept is absorbed) or the caller's start, with one budget of pointwise
evaluations and one of accepted steps for the whole solve, and the whole-point state of
:mod:`powermean.solve.profiled_loss`.  After a native stop the fresh final work runs;
its failure is the operative reason ``final_failure``.  The retry is the existing rule
(:func:`powermean.solve.newton_retry.run_attempts`), decided on an operative native
stop with the caller's assessor of whole points: ``retry=1`` without one is refused
before any work.  A native stop accepted at the secondary level only is retried too.
The second attempt starts from the first's whole point with what remains of the
budgets.

Effects only.  Without an active slope there is no provider, start, Newton step or
retry: the effects are profiled from the cold state, ZC is evaluated, and the fresh
final profile runs; the operative reason is ``profile_only``.

Indications and the trigger.  An alarm stops the attempt with the operative reason
``alarm``: not a native stop, not retry eligible, the native flag kept in the alarm.
The caller's trigger is then called once, and its trace read, by
:mod:`powermean.solve.profiled_trigger` (whose request, views and record this module
still provides): the trace is bound to this sample, its origin and this request, its
first fresh diagnostic is admitted again on the solver's own problem, and the
coordinator's outcome is kept only when the caller's admission, the coordinator's own,
admits it (correction A).  The solver never resumes, re-solves, certifies, adopts a new
sample or deletes a row: its stopped point and its sample are unchanged.

Evaluations.  The profiled linear loss charges each evaluation to the solve's one budget
before its profile, rows and absorption (correction A,
:class:`~powermean.solve.profiled_linear_loss.Admissions`); a retry receives what
remains.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal, NamedTuple, Protocol

import numpy as np

from powermean.data.sample_fe_state import FESample, same_bits
from powermean.fe.profile import ProfileState
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.solve import support, support_gamma
from powermean.solve.assessment import Assessment, CertificateControls
from powermean.solve.assessment import certificate_controls as controls_of
from powermean.solve.group_mean_start import group_mean_state
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_convex import (
    IndicationError,
    InnerLimitError,
    NewtonProblem,
    NewtonProvider,
    ProfiledIteration,
    resolve_provider,
    run_index_attempt,
    run_profiled_attempt,
)
from powermean.solve.newton_retry import improved, kept, short_of_strict, verdict
from powermean.solve.newton_trace import NativeReason, Timing
from powermean.solve.options import Provider, SolverOptions
from powermean.solve.point_loss import PointLoss
from powermean.solve.profiled_indications import Alarm, ZeroRowAlarm, zero_row_alarm
from powermean.solve.profiled_linear_loss import Admissions, ProfiledPointLoss
from powermean.solve.profiled_loss import (
    FinalWork,
    FinalWorkPurpose,
    ProfiledEvaluator,
    SolveWork,
    WorkLog,
    final_work,
)
from powermean.solve.profiled_trigger import (
    RECESSIONS,
    Admission,
    EventView,
    FullPoint,
    OutcomeView,
    RequestView,
    TraceView,
    Trigger,
    TriggerRecord,
    TriggerRequest,
    TriggerStatus,
    triggered,
)
from powermean.solve.reduced_nonlinear import ConditionalPoint, ConditionalSpace
from powermean.solve.reduced_nonlinear_loss import ReducedEvaluator
from powermean.solve.starts import Start
from powermean.systems.profiled import PointProfile, ProfiledProblem

# The names of this module and of the trigger boundary that correction A moved from it
# to solve/profiled_trigger.py: their import routes from here are kept.
__all__ = [
    "RECESSIONS",
    "EventView",
    "Family",
    "FullAssessor",
    "FullPoint",
    "OutcomeView",
    "ProfiledAttempt",
    "ProfiledCandidate",
    "ProfiledReason",
    "RequestView",
    "TraceView",
    "Trigger",
    "TriggerRecord",
    "TriggerRequest",
    "TriggerStatus",
    "solve",
    "stopped_point",
]

Family = PowerVariance | NB2Variance
# The deferred existence decision of a sample (owner's rulings R39 and R61), called
# where the solver sees its own existence indication: at a non-converged accepted
# point ("accepted"), before a further attempt from a point that carries it
# ("retry"), before the trigger of an alarm ("alarm"), and, when the trigger is
# declined, before the alarm's polish or resume without it ("light_alarm");
# ``False`` stops there.
Where = Literal["accepted", "retry", "alarm", "light_alarm"]
Existence = Callable[[Where], bool]
ProfiledReason = Literal[
    NativeReason, "inner_limit", "alarm", "final_failure", "profile_only"
]
# ---------------------------------------------------------------------- the points


class FullAssessor(Protocol):
    """An independent assessment of a whole point (the full certificate's role)."""

    def __call__(
        self, point: FullPoint, controls: CertificateControls, /
    ) -> Assessment:
        """The assessment of ``point`` under the controls of the certificate."""
        ...


class _ZeroRowPolish(NamedTuple):
    """Owner checks for polishing a freshly disproved zero-row indication."""

    same_sample: Callable[[FESample, FESample], bool]
    strict: Callable[[FullPoint, CertificateControls], bool]


@dataclass(frozen=True, eq=False)
class ProfiledAttempt:
    """One attempt: its iteration, operative reason, points, final work and alarm.

    ``iteration`` is the provider's trace (``None`` without slopes); ``reason`` the
    operative stop and ``message`` its text; ``opening`` the attempt's actual start
    (a conditional point for the retained backend's first cold opening);
    ``point`` the accepted point at the stop, or the whole point the attempt started
    from when it profiled nothing (``None`` for a cold start); ``loss`` its averaged
    criterion when evaluated; ``final`` the fresh final work; ``alarm`` the indication
    that stopped it; ``assessment`` the retry rule's assessment of it, if made.
    """

    iteration: ProfiledIteration | None
    reason: ProfiledReason
    message: str
    opening: PointProfile | ConditionalPoint | None
    point: PointProfile | ConditionalPoint | None
    loss: float | None
    final: FinalWork | None
    alarm: Alarm | None
    assessment: Assessment | None = None
    # The original convergence bit when an indication interrupted the native
    # return and this exact endpoint subsequently reached fresh finalization.
    native_converged: bool = False

    @property
    def iterations(self) -> int:
        """The accepted Newton steps of the attempt."""
        return 0 if self.iteration is None else self.iteration.iterations


def stopped_point(attempt: ProfiledAttempt) -> PointProfile | ConditionalPoint:
    """The point an attempt stopped at: its complete fresh final point, else ``point``.

    ``ValueError`` when the attempt holds no profiled point.
    """
    final = attempt.final
    if final is not None and final.point is not None and final.complete:
        return final.point
    if attempt.point is None:
        raise ValueError("the attempt holds no profiled point")
    return attempt.point


# ------------------------------------------------------------------ the candidate


@dataclass(frozen=True, eq=False)
class ProfiledCandidate:
    """The candidate of one profiled solve, with its trace; not a certified solution.

    ``attempts`` holds one attempt, or two when the retry ran, and ``retained`` the
    index of the attempt whose point is the candidate; ``start`` and ``provider`` are
    ``None`` without slopes.  ``work`` holds every profile and absorption call;
    ``trigger`` the one call of the trigger after an alarm.  The assessment fields are
    those of :class:`~powermean.solve.newton_trace.NewtonCandidate`.
    """

    sample: FESample
    variance: Family
    start: Start | None
    options: SolverOptions
    absorbed: AbsorbedOptions
    provider: Provider | None
    provider_version: str | None
    attempts: tuple[ProfiledAttempt, ...]
    retained: int
    initial_assessment: Assessment | None
    no_measurable_progress: bool
    assessments: int
    assessment_timing: Timing
    work: SolveWork
    trigger: TriggerRecord | None
    timing: Timing
    execution: Literal["profiled", "reduced_nonlinear"] = "profiled"
    final_work_purpose: FinalWorkPurpose = "result"

    @property
    def reason(self) -> ProfiledReason:
        """The operative reason of the retained attempt."""
        return self.attempts[self.retained].reason

    @property
    def iterations(self) -> int:
        """The accepted Newton steps of every attempt, charged to ``max_iter``."""
        return sum(attempt.iterations for attempt in self.attempts)

    def point(self) -> FullPoint:
        """The whole point of the retained attempt (``ValueError`` without one)."""
        retained = self.attempts[self.retained]
        return FullPoint(self.sample, self.variance, stopped_point(retained))

    @property
    def polished_alarm(self) -> Alarm | None:
        """The original zero-row warning of a selected point polished after it."""
        attempt, record = self.attempts[self.retained], self.trigger
        if attempt.final is None or record is None:
            return None
        asked = record.request
        if asked.alarm.zero_rows is None or record.status != "false_alarm":
            return None
        if asked.alarm.where == "accepted" and asked.point.point is attempt.point:
            return asked.alarm
        if self.retained == 1 and self.attempts[0].alarm is asked.alarm:
            return asked.alarm
        return None


# ---------------------------------------------------------------------- the solve


@dataclass(frozen=True, eq=False)
class _Context:
    """The fixed parts of one solve, shared by its attempts."""

    sample: FESample
    variance: Family
    problem: ProfiledProblem
    options: SolverOptions
    absorbed: AbsorbedOptions
    log: WorkLog
    budget: Admissions
    final_work_purpose: FinalWorkPurpose = "result"
    existence: Existence | None = None
    marginal_opening: bool = False
    group_mean_opening: bool = False
    native_result_admission: bool = False


class _Assessments:
    """The caller's assessments of whole points: each one made, counted and timed."""

    def __init__(self, assess: FullAssessor, context: _Context) -> None:
        self.assess = assess
        self.context = context
        self.controls = controls_of(context.options)
        self.count = 0
        self.wall = 0.0
        self.cpu = 0.0

    def __call__(self, point: PointProfile | ConditionalPoint) -> Assessment:
        """The assessment of ``point``, which must be an :class:`Assessment`."""
        full = FullPoint(self.context.sample, self.context.variance, point)
        wall, cpu = time.perf_counter(), time.process_time()
        result = self.assess(full, self.controls)
        self.wall += time.perf_counter() - wall
        self.cpu += time.process_time() - cpu
        self.count += 1
        if not isinstance(result, Assessment):
            raise TypeError("an assessor must return an Assessment")
        return result


def _check(
    sample: FESample,
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    trigger: object,
    admit: object,
    *,
    assess: FullAssessor | None,
    native_result_admission: bool = False,
) -> None:
    """The preconditions of :func:`solve`, each refused with a built-in error."""
    if type(sample) is not FESample:
        raise TypeError("sample must be an FESample")
    if type(options) is not SolverOptions or type(absorbed) is not AbsorbedOptions:
        raise TypeError("options must be a SolverOptions and an AbsorbedOptions")
    if not callable(trigger):
        raise TypeError("trigger must be the caller's callable")
    if not callable(admit):
        raise TypeError("admit must be the caller's admission of an outcome")
    if absorbed.absorbed != "profiled":
        raise ValueError("this is the profiled organization, not 'index'")
    if sample.omega == 0:
        raise ValueError("omega = 0 is the linear path, not a Newton solve")
    if native_result_admission and assess is not None:
        raise ValueError("native result admission does not use a full assessor")
    if options.retry == 1 and assess is None and not native_result_admission:
        raise ValueError("retry=1 needs an independent assessment of the whole point")


def _problem(sample: FESample, variance: Family) -> ProfiledProblem:
    """The profiled problem of the sample's final rows and active scaled columns."""
    grouping, design = sample.grouping, sample.design
    if grouping is None:
        raise ValueError("the profiled solver needs fixed-effect blocks")
    matrix = np.zeros((sample.count, 0)) if design is None else design.matrix
    return ProfiledProblem(
        z=sample.problem.response,
        design=matrix,
        offset=sample.problem.offset,
        weights=sample.data.weight_values,
        grouping=grouping,
        variance=variance,
        columns=() if design is None else design.column_names,
    )


def _evaluator(
    context: _Context, attempt: int, warm: ProfileState | None
) -> ProfiledEvaluator:
    """The whole-point state of one attempt."""
    return ProfiledEvaluator(
        context.problem,
        context.absorbed,
        context.options.curvature,
        context.log,
        attempt=attempt,
        warm=warm,
        positions=context.sample.positions,
    )


def _finished(
    evaluator: ProfiledEvaluator,
    iteration: ProfiledIteration,
    origin: PointProfile | ConditionalPoint | None,
    purpose: FinalWorkPurpose,
) -> ProfiledAttempt:
    """The attempt of an iteration: its operative reason and its final work.

    The fresh final work runs after a native stop only.
    """
    accepted, opening = evaluator.accepted, evaluator.opening
    point = opening if opening is not None else origin
    loss = None
    if accepted is not None:
        point, loss = accepted.point, accepted.loss
    found = (opening, point, loss)
    if iteration.native is None:
        stop: ProfiledReason = "alarm"
        if iteration.stop == "inner_limit":
            stop = "inner_limit"
        alarm = evaluator.alarm
        return ProfiledAttempt(iteration, stop, iteration.message, *found, None, alarm)
    if iteration.native != "native_stop" or accepted is None:
        return ProfiledAttempt(
            iteration, iteration.native, iteration.message, *found, None, None
        )
    final = final_work(evaluator, accepted.point, accepted.loss, purpose=purpose)
    reason: ProfiledReason = "native_stop"
    if final.alarm is not None:
        reason = "alarm"
    elif not final.complete:
        reason = "final_failure"
    return ProfiledAttempt(iteration, reason, final.reason, *found, final, final.alarm)


class _Newton(NamedTuple):
    """The provider and the fixed inputs of the iteration of one solve."""

    provider: NewtonProvider
    point: PointLoss
    problem: NewtonProblem


def _conditional_group_mean_opening(space: ConditionalSpace) -> bool:
    """Use the cold Gamma and NB2 opening when only two smaller blocks remain."""
    variance = space.problem.variance
    if type(variance) is PowerVariance and variance.tau != 2.0:
        return True
    blocks = space.problem.grouping.blocks
    if len(blocks) != 3:
        return True
    selected = blocks[space.block].n_levels
    return any(
        block.n_levels >= selected
        for index, block in enumerate(blocks)
        if index != space.block
    )


def _attempt(  # noqa: PLR0913
    context: _Context,
    newton: _Newton,
    theta: FloatArray,
    *,
    origin: PointProfile | ConditionalPoint | None,
    max_iter: int,
    all_effects_opening: bool = False,
    strict_stop: Callable[[PointProfile | ConditionalPoint], bool] | None = None,
    certify_opening: bool = False,
    diverging: ZeroRowAlarm | None = None,
    bound_opening: bool = False,
    cleared_zero_rows: ZeroRowAlarm | None = None,
    opening_effects: ProfileState | None = None,
) -> ProfiledAttempt:
    """One attempt from ``theta`` and carried or newly initialized effects.

    ``diverging`` (R63): the first attempt stopped where the zero rows collapse.
    ``bound_opening``: the opening profile of this attempt (the cold opening of a
    retry or of a light resume) runs in chunks of ``DIVERGENCE_SWEEPS`` sweeps and
    stops before the caller's budget only when its errors do not contract fast
    enough to reach the tolerance within it (``opening_contracts``, D4).
    """
    index = 1 if origin is not None or all_effects_opening else 0
    warm = opening_effects if origin is None else origin.state
    space = context.problem.__dict__.get("_reduced_nonlinear")
    means = context.group_mean_opening and index == 0
    if space is not None:
        conditional_seed = (
            opening_effects is not None and type(space) is ConditionalSpace
        )
        reduced = ReducedEvaluator(
            context,
            newton.point,
            space,
            attempt=index,
            warm=None if conditional_seed else warm,
        )
        if conditional_seed:
            reduced.group_seed = opening_effects
        elif (
            context.marginal_opening
            and type(space) is ConditionalSpace
            and index == 0
            and warm is None
        ):
            reduced.marginal_block = space.marginal_block()
        elif (
            means
            and type(space) is ConditionalSpace
            and _conditional_group_mean_opening(space)
        ):
            reduced.group_seed = group_mean_state(
                context.problem, conditional_block=space.block
            )
        reduced.strict_stop = strict_stop
        reduced.cleared_zero_rows = cleared_zero_rows
        reduced.certify_opening = certify_opening
        reduced.existence = context.existence
        reduced.diverging, reduced.bound_opening = diverging, bound_opening
        iteration = run_index_attempt(
            newton.provider,
            newton.point,
            newton.problem,
            theta,
            context.options,
            evaluation=reduced,
            max_iter=max_iter,
            budget=context.budget,
        )
        return _finished(reduced, iteration, origin, context.final_work_purpose)
    if means:
        warm = group_mean_state(context.problem)
    evaluator = _evaluator(context, index, warm)
    evaluator.strict_stop = strict_stop
    evaluator.cleared_zero_rows = cleared_zero_rows
    evaluator.certify_opening = certify_opening
    evaluator.existence = context.existence
    evaluator.diverging = diverging
    evaluator.bound_opening = bound_opening
    iteration = run_profiled_attempt(
        newton.provider,
        newton.point,
        newton.problem,
        theta,
        context.options,
        evaluation=evaluator,
        max_iter=max_iter,
        budget=context.budget,
    )
    return _finished(evaluator, iteration, origin, context.final_work_purpose)


class _Attempts(NamedTuple):
    """The attempts of a solve, the one retained, and what the retry rule read."""

    attempts: tuple[ProfiledAttempt, ...]
    retained: int
    initial: Assessment | None
    no_measurable_progress: bool


def _opened(attempt: ProfiledAttempt) -> PointProfile | ConditionalPoint:
    """The actual opening point of an attempt that evaluated it."""
    if attempt.opening is None:
        raise ValueError("the attempt did not profile its start")
    return attempt.opening


def _retry_all_effects(
    context: _Context,
    newton: _Newton,
    start: Start,
    first: ProfiledAttempt,
    assess: _Assessments | None,
    *,
    existence: Existence | None = None,
) -> _Attempts:
    """Restart once on the same sample, retaining the original refusal if needed."""
    left = context.options.max_iter - first.iterations
    if (
        first.reason
        not in ("numerical_breakdown", "line_search_failure", "inner_limit")
        or type(first.opening) is not ConditionalPoint
        or first.alarm is not None
        or left <= 0
        or context.budget.used >= context.budget.limit
        or not _exists(existence, "retry", context, first)
    ):
        return _Attempts((first,), 0, None, False)
    second = _attempt(
        context,
        newton,
        start.coefficients,
        origin=None,
        max_iter=left,
        all_effects_opening=True,
        diverging=_collapsed(context, first),
        bound_opening=True,
    )
    if second.reason != "native_stop" or second.final is None:
        return _Attempts((first, second), 0, None, False)
    if assess is None:
        native_stop = (
            second.iteration is not None
            and second.iteration.native == "native_stop"
            and (
                second.final.purpose in ("root_initializer", "variance_pilot")
                or context.native_result_admission
            )
            and second.final.complete
            and second.final.point is not None
            and second.final.equations is not None
        )
        return _Attempts((first, second), int(native_stop), None, False)
    checked = assess(stopped_point(second))
    return _Attempts(
        (first, replace(second, assessment=checked)), int(checked.accepted), None, False
    )


def _collapsed(context: _Context, attempt: ProfiledAttempt) -> ZeroRowAlarm | None:
    """ZC at the point a failed attempt stopped at, if its zero rows collapse (R63)."""
    try:
        point = stopped_point(attempt)
    except ValueError:
        return None
    opening = attempt.opening
    rows = context.problem.z == 0
    if opening is None or not rows.any():
        return None
    zero = zero_row_alarm(context.problem.z, point.index, context.sample.positions)
    fell = float(np.min(point.index[rows])) < float(np.min(opening.index[rows])) - 1.0
    return zero if fell else None


def _exists(
    existence: Existence | None,
    where: Where,
    context: _Context | None = None,
    attempt: ProfiledAttempt | None = None,
) -> bool:
    """Whether the solve goes on where the existence decision of the sample is asked.

    Owner's rulings R39 and R61.  Without a deferred sample (``existence`` None) the
    solve goes on exactly as before.  Before a further attempt the decision is asked
    only when the point the attempt stopped at carries the solver's own indication,
    ZC: fitted means of zero rows collapsing (:func:`~powermean.solve.
    profiled_indications.zero_row_alarm`); otherwise the attempt runs as before.
    """
    if existence is None:
        return True
    if where == "retry":
        assert context is not None
        assert attempt is not None
        try:
            point = stopped_point(attempt)
        except ValueError:
            return True
        if (
            zero_row_alarm(context.problem.z, point.index, context.sample.positions)
            is None
        ):
            return True
    return existence(where)


def _attempts(
    context: _Context,
    newton: _Newton,
    start: Start,
    assess: _Assessments | None,
    *,
    existence: Existence | None = None,
    root_initializer_restart: bool = False,
    opening_effects: ProfileState | None = None,
) -> _Attempts:
    """The first attempt and, if the existing rule allows it, the second.

    The statements of :func:`powermean.solve.newton_retry.run_attempts`, read on the
    operative reason and on whole points, with one addition: a first point accepted at
    the secondary level only is retried like one not accepted, and the second point is
    then kept only when it is accepted with a smaller common error
    (:func:`~powermean.solve.newton_retry.kept`).  ``existence``: :func:`_exists`
    before the second attempt.  An authorized root initializer can use the same cold
    restart after a failed conditional opening, with native admission only.
    """
    options, budget = context.options, context.budget
    first = _attempt(
        context,
        newton,
        start.coefficients,
        origin=None,
        max_iter=options.max_iter,
        opening_effects=opening_effects,
    )
    if options.retry == 0:
        assess = None
    if first.reason != "native_stop" and (
        assess is not None
        or root_initializer_restart
        or (context.native_result_admission and options.retry == 1)
    ):
        return _retry_all_effects(
            context, newton, start, first, assess, existence=existence
        )
    if assess is None:
        return _Attempts((first,), 0, None, False)
    origin = stopped_point(first)
    assessed = assess(origin)
    first = replace(first, assessment=assessed)
    budgets_remain = first.iterations < options.max_iter and budget.used < budget.limit
    polish = short_of_strict(assessed, options.tol)
    settled = assessed.accepted and not polish
    if settled or not assessed.finite_error or not budgets_remain:
        return _Attempts((first,), 0, None, False)
    initial = assess(_opened(first))
    if not improved(assessed, initial) or not _exists(
        existence, "retry", context, first
    ):
        return _Attempts((first,), 0, initial, False)
    left = options.max_iter - first.iterations
    second = _attempt(context, newton, origin.theta, origin=origin, max_iter=left)
    reassessed = assess(stopped_point(second))
    second = replace(second, assessment=reassessed)
    no_progress, keep_first = (kept if polish else verdict)(assessed, reassessed)
    return _Attempts((first, second), 0 if keep_first else 1, initial, no_progress)


def _profile_only(
    context: _Context, opening_effects: ProfileState | None = None
) -> ProfiledAttempt:
    """The branch without slopes: profile, ZC, fresh final work; no Newton step."""
    warm = opening_effects
    if warm is None and context.group_mean_opening:
        warm = group_mean_state(context.problem)
    evaluator = _evaluator(context, 0, warm)
    reason: ProfiledReason
    try:
        evaluator.start(np.zeros(0))
        opening = evaluator.inspect()
    except (InnerLimitError, IndicationError, FloatingPointError) as error:
        reason = "numerical_breakdown"
        if isinstance(error, InnerLimitError):
            reason = "inner_limit"
        elif isinstance(error, IndicationError):
            reason = "alarm"
        point = evaluator.opening
        found = (point, point, None, None, evaluator.alarm)
        return ProfiledAttempt(None, reason, str(error), *found)
    final = final_work(evaluator, opening, None, purpose=context.final_work_purpose)
    reason = "profile_only"
    if final.alarm is not None:
        reason = "alarm"
    elif not final.complete:
        reason = "final_failure"
    points = (opening, opening, None)
    return ProfiledAttempt(None, reason, final.reason, *points, final, final.alarm)


def _request(
    context: _Context, attempt: ProfiledAttempt, alarm: Alarm
) -> TriggerRequest:
    """The trigger's request: the stopped point, the alarm, the TIGHTER controls."""
    variance = context.variance
    gpml = type(variance) is PowerVariance and variance.tau == 2.0
    point = FullPoint(context.sample, variance, stopped_point(attempt))
    return TriggerRequest(
        context.sample,
        variance,
        None if gpml else support.TIGHTER,
        support_gamma.TIGHTER if gpml else None,
        alarm,
        point,
    )


class _LightRecord(NamedTuple):
    """The alarm's request when no analysis ran (owner's rulings R60 and R61).

    By default the alarm's trigger, whose walk runs the exact analysis, is not
    called; a zero-row alarm without a chord is then treated as the trigger's false
    alarm would be (polish, or resume within the budgets), and only the certificate
    decides.  ``reason`` is empty: no cell balance was proved.
    """

    request: TriggerRequest
    reason: str = ""


def _admitted_zero_rows(
    record: TriggerRecord | _LightRecord, policy: _ZeroRowPolish
) -> bool:
    """A fresh support result and its completed walk on the identical sample.

    A light record (no analysis ran) admits a zero-row alarm without a chord.
    """
    if type(record) is _LightRecord:
        # The divergence stop at a non-converged accepted point (R63) is not a false
        # alarm to polish or resume; every other zero-row alarm without a chord is.
        light = record.request.alarm
        divergence = light.where == "accepted" and not light.converged
        return light.zero_rows is not None and light.chord is None and not divergence
    assert type(record) is TriggerRecord
    asked, outcome = record.request, record.outcome
    alarm = asked.alarm
    return (
        alarm.zero_rows is not None
        and alarm.chord is None
        and (
            asked.support == support.TIGHTER or asked.recession == support_gamma.TIGHTER
        )
        and record.status == "false_alarm"
        and not record.admission
        and not record.removed.size
        and outcome is not None
        and outcome.status == "complete"
        and outcome.sample is not None
        and policy.same_sample(asked.sample, outcome.sample)
    )


def _polished_attempt(
    context: _Context,
    attempt: ProfiledAttempt,
    record: TriggerRecord | _LightRecord,
    policy: _ZeroRowPolish,
) -> ProfiledAttempt:
    """Use ordinary final work at the stopped slopes and keep it only if strict."""
    alarm, start, iteration = record.request.alarm, attempt.point, attempt.iteration
    if (
        attempt.final is not None
        or start is None
        or record.request.point.point is not start
        or record.request.sample is not context.sample
        or iteration is None
        or iteration.stop != "indication"
        or alarm.iteration != iteration.iterations
        or alarm.where != "accepted"
        or not alarm.converged
        or not _admitted_zero_rows(record, policy)
    ):
        return attempt
    assert alarm.zero_rows is not None
    log = WorkLog()
    evaluator = _evaluator(replace(context, log=log), alarm.attempt, None)
    evaluator.steps = alarm.iteration
    final = final_work(
        evaluator, start, attempt.loss, purpose=context.final_work_purpose
    )
    point, final_alarm = final.point, final.alarm
    if not final.complete or point is None or not same_bits(point.theta, start.theta):
        return attempt
    if final_alarm is not None and (
        final_alarm.chord is not None
        or final_alarm.zero_rows is None
        or not np.array_equal(
            final_alarm.zero_rows.positions, alarm.zero_rows.positions
        )
    ):
        return attempt
    whole = FullPoint(context.sample, context.variance, point)
    passed = policy.strict(whole, controls_of(context.options))
    if not passed and not context.native_result_admission:
        return attempt
    context.log.profiles.extend(log.profiles)
    context.log.absorptions.extend(log.absorptions)
    reason: ProfiledReason = "native_stop" if final_alarm is None else "alarm"
    return replace(
        attempt,
        reason=reason,
        final=final,
        alarm=final_alarm,
        native_converged=context.native_result_admission,
    )


def _two_point_gamma_start(problem: ProfiledProblem) -> FloatArray | None:
    """Propose the common profiled slope of two-point positive support cells."""
    if problem.n_slopes != 1 or problem.n_rows > 1024:
        return None
    cells: dict[tuple[int, ...], list[int]] = {}
    for i, key in enumerate(
        zip(*(b.codes for b in problem.grouping.blocks), strict=True)
    ):
        cells.setdefault(key, []).append(i)
    x, z, a, offset = problem.design[:, 0], problem.z, problem.weights, problem.offset
    candidate = None
    try:
        for rows in cells.values():
            active = [i for i in rows if z[i] > 0.0]
            support = np.unique(x[active])
            if support.size != 2:
                return None
            lo, hi = map(float, support)
            low, high = Fraction(lo), Fraction(hi)
            weights = [Fraction(float(a[i])) for i in rows]
            values = [Fraction(float(x[i])) for i in rows]
            above = sum(w * (v - low) for w, v in zip(weights, values, strict=True))
            below = sum(w * (high - v) for w, v in zip(weights, values, strict=True))
            if above <= 0 or below <= 0:
                return None
            log_mass = np.log(a[active]) + np.log(z[active]) - offset[active]
            left = float(np.logaddexp.reduce(log_mass[x[active] == lo]))
            right = float(np.logaddexp.reduce(log_mass[x[active] == hi]))
            slope = math.fsum(
                (right, -left, math.log(float(below)), -math.log(float(above)))
            ) / (hi - lo)
            if not math.isfinite(slope) or (
                candidate is not None and candidate != slope
            ):
                return None
            candidate = slope
    except (OverflowError, FloatingPointError, ValueError):
        return None
    return None if candidate is None else np.array([candidate])


def _resume_zero_row_alarm(
    context: _Context,
    newton: _Newton,
    outcome: _Attempts,
    record: TriggerRecord | _LightRecord,
    policy: _ZeroRowPolish,
) -> _Attempts:
    """Continue within the original budgets after a same-sample support check."""
    first = outcome.attempts[0]
    left = context.options.max_iter - first.iterations
    if (
        len(outcome.attempts) != 1
        or first.final is not None
        or first.point is None
        or context.options.retry == 0
        or left <= 0
        or context.budget.used >= context.budget.limit
        or not _admitted_zero_rows(record, policy)
    ):
        return outcome
    controls = controls_of(context.options)

    def strict_stop(point: PointProfile | ConditionalPoint) -> bool:
        return policy.strict(
            FullPoint(context.sample, context.variance, point), controls
        )

    resolved = record.reason == support_gamma.CELL_BALANCE
    # A light record proves nothing: the same proposal is tried, and only the
    # certificate keeps it (R61).
    light = type(record) is _LightRecord
    proposed = _two_point_gamma_start(context.problem) if resolved or light else None
    second = _attempt(
        context,
        newton,
        first.point.theta if proposed is None else proposed,
        origin=first.point,
        max_iter=left,
        strict_stop=None if context.native_result_admission else strict_stop,
        certify_opening=proposed is not None and not context.native_result_admission,
        bound_opening=light,
        cleared_zero_rows=(
            record.request.alarm.zero_rows if context.native_result_admission else None
        ),
    )
    accepted = (
        second.reason == "native_stop"
        and second.final is not None
        and (
            second.final.complete
            if context.native_result_admission
            else strict_stop(stopped_point(second))
        )
    )
    # An exact balance proves finite support even when floating-point
    # conditioning prevents certification. Keep the numerical stop in that case.
    return outcome._replace(
        attempts=(first, second),
        retained=int(accepted or (resolved and not context.native_result_admission)),
    )


def solve(  # noqa: PLR0913
    sample: FESample,
    variance: Family,
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    *,
    trigger: Trigger,
    admit: Admission,
    assess: FullAssessor | None = None,
    start: Start | None = None,
    zero_row_polish: _ZeroRowPolish | None = None,
    _final_work_purpose: FinalWorkPurpose = "result",
    existence: Existence | None = None,
    _root_initializer_restart: bool = False,
    _group_mean_opening: bool = False,
    _native_result_admission: bool = False,
) -> ProfiledCandidate:
    """Solve the profiled joint problem of ``sample``: a candidate and its trace.

    Parameters
    ----------
    sample : FESample
        The accepted immutable final sample of task M1.10, with fixed-effect blocks.
    variance : PowerVariance or NB2Variance
        The working variance of the sample's request: ``tau`` in ``[1, 2]``, or NB2.
    options : SolverOptions
        The resolved options: the provider, the native tolerance, the budgets, the
        line search, the retry and the curvature, and the certificate's controls for
        the assessor only.
    absorbed : AbsorbedOptions
        The explicit absorbed options; ``absorbed`` must be ``'profiled'``.
    trigger : Trigger
        The caller's trigger, bound to the actual completed M1.10 outcome; called at
        most once, after an alarm.
    admit : Admission
        The caller's admission of the trigger call's outcome, the coordinator's own
        (``powermean.interface.sample.admitted_outcome``); only an outcome it admits is
        kept, apart from the stopped solve.
    assess : FullAssessor, optional
        The independent assessment of a whole point; required with ``retry=1``.
    start : Start, optional
        The start of the slopes in the coordinates of the sample's scaled design; zero
        slopes when omitted.  Refused without slopes.
    existence : callable, optional
        The existence decision of a deferred sample (owner's rulings R39 and R61),
        asked where the solver sees its own indication (:data:`Where`); ``False``
        stops the solve there.

    Returns
    -------
    ProfiledCandidate
        The candidate and its trace; no claim of convergence or existence.

    Raises
    ------
    SpecificationError
        ``newton_provider="sklearn"`` without a verified installed scikit-learn.
    TypeError, ValueError
        A precondition does not hold; nothing is run.
    """
    _check(
        sample,
        options,
        absorbed,
        trigger,
        admit,
        assess=assess,
        native_result_admission=_native_result_admission,
    )
    call = _ProfiledCall(
        sample,
        variance,
        options,
        absorbed,
        trigger,
        admit,
        assess,
        start,
        zero_row_polish,
        _final_work_purpose,
        existence,
        _root_initializer_restart,
        group_mean_opening=_group_mean_opening,
        native_result_admission=_native_result_admission,
    )
    return _run_profiled(call, _problem(sample, variance))


@dataclass(frozen=True)
class _ProfiledCall:
    """The unchanged solver inputs, separate from their owned numeric representation."""

    sample: FESample
    variance: Family
    options: SolverOptions
    absorbed: AbsorbedOptions
    trigger: Trigger
    admit: Admission
    assess: FullAssessor | None
    start: Start | None
    zero_row_polish: _ZeroRowPolish | None = None
    final_work_purpose: FinalWorkPurpose = "result"
    existence: Existence | None = None
    root_initializer_restart: bool = False
    marginal_opening: bool = False
    group_mean_opening: bool = False
    native_result_admission: bool = False
    opening_effects: ProfileState | None = None


def _marginal_opening_family(variance: Family, purpose: FinalWorkPurpose) -> bool:
    """The PPML mean fit and the two convex root initializers."""
    return type(variance) is PowerVariance and (
        variance.tau == 1.0
        or (purpose == "root_initializer" and variance.tau in (1.0, 2.0))
    )


def _solve_numeric(call: _ProfiledCall, problem: ProfiledProblem) -> ProfiledCandidate:
    """Owned entry; the chosen nonlinear backend is explicitly recorded."""
    effects = call.opening_effects
    if effects is not None:
        if (
            type(effects) is not ProfileState
            or effects.grouping is not problem.grouping
        ):
            raise ValueError("opening effects must belong to the target grouping")
        if problem.n_slopes and call.start is None:
            raise ValueError("opening effects require the matching slope start")
    _check(
        call.sample,
        call.options,
        call.absorbed,
        call.trigger,
        call.admit,
        assess=call.assess,
        native_result_admission=call.native_result_admission,
    )
    return _run_profiled(call, problem)


def _run_profiled(  # noqa: PLR0912
    call: _ProfiledCall, problem: ProfiledProblem
) -> ProfiledCandidate:
    """Shared starts, provider, budgets, retry and final-work lifecycle."""
    sample, variance, options, absorbed = (
        call.sample,
        call.variance,
        call.options,
        call.absorbed,
    )
    trigger, admit, assess, start = call.trigger, call.admit, call.assess, call.start
    purpose = call.final_work_purpose
    if purpose not in ("result", "root_initializer", "variance_pilot"):
        raise ValueError("unknown profiled final-work purpose")
    if purpose != "result" and (
        assess is not None
        or call.zero_row_polish is not None
        or (purpose == "root_initializer" and options.retry != 0)
    ):
        raise ValueError(f"{purpose} requires native-only final work")
    if start is not None and (
        type(start) is not Start or start.coefficients.shape != (problem.n_slopes,)
    ):
        raise ValueError("start must be a Start with one value per slope column")
    provider = (
        None if not problem.n_slopes else resolve_provider(options.newton_provider)
    )
    wall, cpu = time.perf_counter(), time.process_time()
    budget = Admissions(options.max_evaluations)
    found = (sample, variance, problem, options, absorbed, WorkLog(), budget)
    marginal = (
        call.marginal_opening
        and start is None
        and call.opening_effects is None
        and _marginal_opening_family(variance, purpose)
    )
    context = _Context(
        *found,
        purpose,
        existence=call.existence,
        marginal_opening=marginal,
        group_mean_opening=(
            call.group_mean_opening
            and start is None
            and call.opening_effects is None
            and not marginal
        ),
        native_result_admission=call.native_result_admission,
    )
    assessments = None if assess is None else _Assessments(assess, context)
    newton = None
    if provider is None:
        outcome = _Attempts(
            (_profile_only(context, call.opening_effects),), 0, None, False
        )
    else:
        if start is None:
            start = Start(np.zeros(problem.n_slopes), "automatic")
        zero_offset = np.zeros(problem.n_rows)
        zero_offset.flags.writeable = False
        point = ProfiledPointLoss(
            problem,
            offset=zero_offset,
            variance=variance,
            curvature=options.curvature,
            budget=budget,
        )
        design = NewtonProblem(problem.design, problem.z, problem.weights)
        newton = _Newton(provider, point, design)
        outcome = _attempts(
            context,
            newton,
            start,
            assessments,
            existence=call.existence,
            opening_effects=call.opening_effects,
            root_initializer_restart=(
                purpose == "root_initializer" and call.root_initializer_restart
            ),
        )
    last = outcome.attempts[-1]
    record = None
    # A declined cold restart cannot initiate a new sample/admission cycle.
    # R39: on a deferred sample whose analysis does not establish the estimate, the
    # fit is refused by the walk without deferral; the trigger would only repeat it.
    if last.alarm is not None and (
        len(outcome.attempts) == 1 or outcome.attempts[0].reason == "native_stop"
    ):
        alarmed: TriggerRecord | _LightRecord | None
        if _exists(call.existence, "alarm"):
            record = triggered(trigger, admit, _request(context, last, last.alarm))
            alarmed = record
        elif _exists(call.existence, "light_alarm"):
            alarmed = _LightRecord(_request(context, last, last.alarm))
        else:
            alarmed = None
        policy = call.zero_row_polish
        if (
            alarmed is not None
            and policy is not None
            and outcome.retained == len(outcome.attempts) - 1
        ):
            polished = _polished_attempt(context, last, alarmed, policy)
            outcome = outcome._replace(attempts=(*outcome.attempts[:-1], polished))
            if newton is not None and polished is last:
                outcome = _resume_zero_row_alarm(
                    context, newton, outcome, alarmed, policy
                )
    timing = Timing(0.0, 0.0)
    if assessments is not None:
        timing = Timing(assessments.wall, assessments.cpu)
    return ProfiledCandidate(
        sample=sample,
        variance=variance,
        start=start,
        options=options,
        absorbed=absorbed,
        provider=None if provider is None else provider.name,
        provider_version=None if provider is None else provider.version,
        attempts=outcome.attempts,
        retained=outcome.retained,
        initial_assessment=outcome.initial,
        no_measurable_progress=outcome.no_measurable_progress,
        assessments=0 if assessments is None else assessments.count,
        assessment_timing=timing,
        work=context.log.frozen(),
        trigger=record,
        timing=Timing(time.perf_counter() - wall, time.process_time() - cpu),
        execution=(
            "profiled"
            if problem.__dict__.get("_reduced_nonlinear") is None
            else "reduced_nonlinear"
        ),
        final_work_purpose=purpose,
    )
