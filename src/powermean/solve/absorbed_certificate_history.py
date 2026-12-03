"""Admitted snapshots of absorbed candidates: reasons, selected points, partial history.

``design/02_computation.md``, Sections 1 (a solver proposes, the certificate decides),
5.2 and 7; the M1.14 readiness revision A, Section 1, the WLS binding and
implementation revision A (``plan/evidence/M1.14_readiness.txt``,
``M1.14_WLS_binding.txt``); decision D51.  Task M1.14, private.  No certificate verdict
is formed here, and no optimizer is replayed.

Admission (:func:`profiled_history`, :func:`index_history`, :func:`linear_history`)
checks the coherence of the evidence, not that recorded work established success: the
exact candidate type, sample, family, options and absorbed organization; one or two
attempts and a valid retained index; every logged call under the candidate's controls,
naming one of its attempts and a step within that attempt's accepted steps, with
counters that are nonnegative integers within the call's budget and absent exactly
when it was refused; no final call for an attempt without final work; each final
record admitted by :mod:`powermean.solve.absorbed_certificate_final` (its owned parts,
the accepted sequence, its partials bound to its OWN final point, its calls bound to
what they returned); and the operative reason by the accepted precedence: a final alarm
gives ``alarm``, else a failed final gives ``final_failure``, else ``native_stop``
(``profile_only`` on the profiled ``K = 0`` branch).  Other reasons stay historical
facts.  The WLS candidate is re-admitted by its accepted constructor
(``dataclasses.replace``), which rebinds every record.

The snapshot keeps the sample and family, retained index, ordered attempts, operative
reason and message, native reason (``None`` without an iteration), the retained final
record with its present and unreached parts, alarm, trigger, historical work and
timing; unavailable parts stay ``None``, never zero or success.  An attempt whose final
record had to be re-formed is held with that owned record (and its alarm), and the
candidate with those attempts; otherwise both are the caller's objects.  The selected
point is the accepted ``stopped_point`` rule: a profiled final point only when that
final is complete, an index final point whenever a final exists, else the attempt's
point; the WLS point attribute if it was formed.  ``ValueError`` (``TypeError`` for a
wrong type) refuses an incoherent history.

Root candidates (:func:`root_history`, route ``"root"``;
:mod:`powermean.solve.absorbed_root`).  The coherence of an
:class:`~powermean.solve.absorbed_root_records.AbsorbedRootCandidate`: the exact
sample, family (a power variance outside ``[1, 2]``), options, root options and the
requested organization's options; the initializer: a caller's start (uncertified, no
convex candidate) or the nearest convex member (PPML below 1, Gamma above 2) solved
by the requested organization on the SAME sample object, with its native convergence
flag, status, reason and history (R41); stages on variances outside ``[1, 2]``, the
direct one on the target, each with one or two attempts and a valid retained one, the
native reason that of the target stage's retained attempt, a merit wherever a stage
ran; a selected point and its certificate together or neither, none without a stage;
an operative reason of the accepted vocabulary.  The snapshot's attempts are the
stages, ``retained`` the target stage; no final work, alarm or trigger belongs to the
root stages (the initializer's are in its own native history).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from powermean.data.sample_fe_state import FESample, same_bits
from powermean.fe.absorb import AbsorptionResult
from powermean.fe.profile import Work
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.solve.absorbed_certificate_final import (
    REFUSED,
    index_final,
    logged_final,
    profiled_final,
    require,
)
from powermean.solve.absorbed_certificate_point import problem_of
from powermean.solve.absorbed_direction import IndexPoint, IndexWork
from powermean.solve.absorbed_rhs import RHSCall
from powermean.solve.absorbed_root_records import (
    LIGHT_ACCEPTED,
    LIGHT_KEY,
    AbsorbedRootCandidate,
    AbsorbedRootInitializer,
    AbsorbedRootStage,
    AbsorbedRootWork,
    RootPoint,
)
from powermean.solve.cancelled_records import (
    RootAttemptRecord,
    RootOptions,
    iter_continuation_variances,
)
from powermean.solve.certificate import outside_convex
from powermean.solve.linear_absorbed_point import LinearPoint
from powermean.solve.linear_absorbed_state import AbsorbedLinearCandidate, LinearWork
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_absorbed import IndexAttempt, IndexCandidate, IndexFinal
from powermean.solve.newton_profiled import (
    ProfiledAttempt,
    ProfiledCandidate,
    _marginal_opening_family,
)
from powermean.solve.newton_trace import Timing
from powermean.solve.options import SolverOptions, root_initializer_options
from powermean.solve.profiled_indications import Alarm
from powermean.solve.profiled_loss import (
    DIVERGENCE_SWEEPS,
    AbsorptionCall,
    FinalWork,
    FinalWorkPurpose,
    MarginalOpeningWork,
    ProfileCall,
    SolveWork,
)
from powermean.solve.profiled_trigger import TriggerRecord
from powermean.solve.reduced_nonlinear import ConditionalPoint
from powermean.solve.root_kernel import (
    RUNAWAY_PREFIX,
    PathStage,
    path_max_stages,
    replay_path,
)
from powermean.systems.profiled import PointProfile, ProfiledProblem

Route = Literal["profiled", "reduced", "index", "linear", "root", "iols"]
Family = PowerVariance | NB2Variance
FinalRecord = FinalWork | IndexFinal | AbsorptionResult
NATIVE = (
    "native_stop",
    "iteration_limit",
    "evaluation_limit",
    "line_search_failure",
    "factorization_failure",
    "non_descent_direction",
    "numerical_breakdown",
)
FINAL_REASONS = ("native_stop", "final_failure", "profile_only")
# An unconverged convex initializer's reason is the root candidate's.
ROOT_REASONS = (*NATIVE, "inner_limit", "alarm", "final_failure", "profile_only")


@dataclass(frozen=True, eq=False)
class CandidateHistory:
    """The admitted history of one candidate (module docstring); no verdict.

    ``partials`` and ``unreached`` name the parts of the retained final record that
    are present and absent, in the order of the final work; ``point`` is the selected
    point, ``None`` when the candidate holds none.
    """

    route: Route
    candidate: (
        ProfiledCandidate
        | IndexCandidate
        | AbsorbedLinearCandidate
        | AbsorbedRootCandidate
    )
    sample: FESample
    variance: Family | None
    retained: int | None
    attempts: (
        tuple[ProfiledAttempt, ...]
        | tuple[IndexAttempt, ...]
        | tuple[AbsorbedRootStage, ...]
    )
    reason: str
    message: str
    native: str | None
    final: FinalRecord | None
    partials: tuple[str, ...]
    unreached: tuple[str, ...]
    alarm: Alarm | None
    trigger: TriggerRecord | None
    work: SolveWork | IndexWork | LinearWork | AbsorbedRootWork
    timing: Timing | None
    point: PointProfile | ConditionalPoint | IndexPoint | LinearPoint | RootPoint | None


def _expected(final: FinalWork | IndexFinal, k: int, profiled: bool) -> str:
    """The accepted operative reason of an attempt with ``final``."""
    if final.alarm is not None:
        return "alarm"
    if not final.complete:
        return "final_failure"
    return "profile_only" if profiled and not k else "native_stop"


def _parts(
    names: tuple[str, ...], values: tuple[object, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The names of the present and of the absent parts, in order."""
    present = tuple(n for n, v in zip(names, values, strict=True) if v is not None)
    return present, tuple(n for n in names if n not in present)


# ---------------------------------------------------------------- the calls


def _count(value: object) -> bool:
    """Whether ``value`` is a nonnegative integer, never a boolean."""
    return type(value) is int and value >= 0


def _counted(call: AbsorptionCall | RHSCall) -> bool:
    """A logged absorption or RHS call's counters: absent iff refused, else in range."""
    counts = (call.sweeps, call.visits, call.operators, call.diagnostic_passes)
    if call.status == REFUSED:
        return all(c is None for c in counts) and call.maximum is None
    sweeps = call.sweeps
    in_budget = sweeps is not None and sweeps <= call.max_sweeps
    return all(_count(c) for c in counts) and in_budget


def _profile_counted(call: ProfileCall) -> bool:
    """A logged profile call's work: absent iff refused, else exact and in order."""
    work = call.work
    if call.status == REFUSED:
        return work is None and call.scalar is None and call.maximum is None
    if type(work) is not Work:
        return False
    pairs = (
        (work.sweeps_attempted, work.sweeps_completed),
        (work.blocks_attempted, work.blocks_completed),
        (work.checks_attempted, work.checks_completed),
    )
    return all(_count(a) and _count(c) and c <= a for a, c in pairs)


def _marginal_work(candidate: ProfiledCandidate) -> None:
    """Check the optional analytic visit in the admitted solve history."""
    work = candidate.work.marginal_opening
    if work is None:
        return
    require(type(work) is MarginalOpeningWork)
    grouping = candidate.sample.grouping
    require(
        _marginal_opening_family(candidate.variance, candidate.final_work_purpose)
        and candidate.execution == "reduced_nonlinear"
        and candidate.start is not None
        and candidate.start.source == "automatic"
        and grouping is not None
    )
    assert grouping is not None
    blocks = grouping.blocks
    largest = max(range(len(blocks)), key=lambda i: blocks[i].n_levels)
    require(type(work.block) is int and work.block == largest)
    if work.stage == "accepted":
        require(work.refusal is None)
    else:
        require(work.stage in ("base", "block", "coordinates", "conditional", "loss"))
        require(type(work.refusal) is str and bool(work.refusal))
    if work.stage in ("loss", "accepted"):
        require(
            any(
                call.attempt == call.iteration == 0
                and call.role == "initial"
                and call.scope == "conditional"
                and call.block != largest
                and call.status == "converged"
                for call in candidate.work.profiles
            )
        )


def _controls(candidate: ProfiledCandidate | IndexCandidate) -> None:
    """Every logged call ran under the candidate's controls, within its domains."""
    if isinstance(candidate, ProfiledCandidate):
        _marginal_work(candidate)
    options, work, attempts = candidate.absorbed, candidate.work, candidate.attempts
    budget, flag = options.absorb_max_sweeps, options.absorb_acceleration
    rhs: tuple[RHSCall, ...] = work.rhs if isinstance(work, IndexWork) else ()
    calls: list[AbsorptionCall | RHSCall] = [*work.absorptions, *rhs]
    require(all(c.max_sweeps == budget and c.acceleration is flag for c in calls))
    # R63: a trial profile from a diverging point runs under the divergence bound;
    # the opening of a retry or a light resume runs in chunks of at most that bound,
    # the last one cut to the caller's budget (D4).
    bounded = min(options.profile_max_sweeps, DIVERGENCE_SWEEPS)
    require(
        all(
            p.max_sweeps in (options.profile_max_sweeps, 1)
            or (p.role == "trial" and p.max_sweeps == bounded)
            or (p.role == "initial" and 1 <= p.max_sweeps <= bounded)
            for p in work.profiles
        )
    )
    for call in (*work.profiles, *calls):
        attempt, step = call.attempt, call.iteration
        require(type(attempt) is int and 0 <= attempt < len(attempts))
        require(type(step) is int and 0 <= step <= attempts[attempt].iterations)
    require(all(_profile_counted(c) for c in work.profiles))
    grouping = candidate.sample.grouping
    for call in work.profiles:
        if call.scope == "conditional":
            require(
                type(candidate) is ProfiledCandidate
                and candidate.execution == "reduced_nonlinear"
            )
            require(
                type(call.block) is int
                and grouping is not None
                and 0 <= call.block < len(grouping.blocks)
            )
        else:
            require(call.scope == "all_fe" and call.block is None)
    require(all(_counted(c) for c in calls))


def _common(
    candidate: ProfiledCandidate | IndexCandidate,
    organization: str,
    problem: ProfiledProblem | None,
) -> ProfiledProblem:
    """The types, controls and retained index of a nonlinear candidate; its problem."""
    sample, absorbed = candidate.sample, candidate.absorbed
    if type(candidate) is ProfiledCandidate:
        require(candidate.execution in ("profiled", "reduced_nonlinear"))
        require(
            candidate.final_work_purpose
            in ("result", "root_initializer", "variance_pilot")
        )
        if candidate.final_work_purpose == "root_initializer":
            require(candidate.options.retry == 0)
        if candidate.final_work_purpose != "result":
            require(candidate.assessments == 0 and candidate.initial_assessment is None)
    require(type(sample) is FESample and type(candidate.options) is SolverOptions)
    require(type(absorbed) is AbsorbedOptions and absorbed.absorbed == organization)
    attempts, retained = candidate.attempts, candidate.retained
    require(isinstance(attempts, tuple) and 1 <= len(attempts) <= 2)
    require(type(retained) is int and 0 <= retained < len(attempts))
    return problem_of(sample, candidate.variance) if problem is None else problem


def _unfinished(candidate: ProfiledCandidate | IndexCandidate, index: int) -> None:
    """An attempt without final work: no final reason and no logged final call."""
    attempt = candidate.attempts[index]
    require(attempt.reason not in FINAL_REASONS)
    require(not any(logged_final(candidate.work, index)))


# ------------------------------------------------------------------- profiled


def _profiled_attempt(
    problem: ProfiledProblem, candidate: ProfiledCandidate, index: int
) -> FinalWork | None:
    """One profiled attempt: its reason and alarm; its owned final record."""
    attempt = candidate.attempts[index]
    require(type(attempt) is ProfiledAttempt)
    allowed = (*NATIVE, "inner_limit", "alarm", "final_failure", "profile_only")
    require(attempt.reason in allowed)
    if attempt.final is None:
        _unfinished(candidate, index)
        return None
    expected = _expected(
        attempt.final,
        problem.n_slopes,
        profiled=candidate.execution == "profiled",
    )
    require(attempt.reason == expected and attempt.alarm is attempt.final.alarm)
    return profiled_final(problem, candidate, index, attempt)


def profiled_history(
    candidate: object,
    *,
    _problem: ProfiledProblem | None = None,
    purpose: FinalWorkPurpose = "result",
) -> CandidateHistory:
    """Admit a candidate for this caller's purpose; reported results by default."""
    if type(candidate) is not ProfiledCandidate:
        raise TypeError("candidate must be a ProfiledCandidate")
    if (
        purpose not in ("result", "root_initializer", "variance_pilot")
        or candidate.final_work_purpose != purpose
    ):
        raise ValueError("candidate final-work purpose does not match this history")
    problem = _common(candidate, "profiled", _problem)
    _controls(candidate)
    count = range(len(candidate.attempts))
    finals = tuple(_profiled_attempt(problem, candidate, i) for i in count)
    attempts = tuple(
        a if f is None or f is a.final else replace(a, final=f, alarm=f.alarm)
        for a, f in zip(candidate.attempts, finals, strict=True)
    )
    if attempts != candidate.attempts:
        candidate = replace(candidate, attempts=attempts)
    attempt = attempts[candidate.retained]
    final = attempt.final
    point = final.point if final is not None and final.complete else attempt.point
    names: tuple[str, ...] = ("point", "equations", "absorbed", "alarm")
    present: tuple[str, ...] = ()
    unreached: tuple[str, ...] = ()
    if final is not None:
        values: tuple[object, ...] = (
            final.point,
            final.equations,
            final.absorbed,
            final.alarm,
        )
        if final.purpose != "result":
            names = ("point", "equations", "alarm")
            values = (final.point, final.equations, final.alarm)
        present, unreached = _parts(names, values)
    native = None if attempt.iteration is None else attempt.iteration.native
    return CandidateHistory(
        "profiled" if candidate.execution == "profiled" else "reduced",
        candidate,
        candidate.sample,
        candidate.variance,
        candidate.retained,
        attempts,
        attempt.reason,
        attempt.message,
        native,
        final,
        present,
        unreached,
        attempt.alarm,
        candidate.trigger,
        candidate.work,
        candidate.timing,
        point,
    )


# ---------------------------------------------------------------------- index


def _index_attempt(
    problem: ProfiledProblem, candidate: IndexCandidate, index: int
) -> IndexFinal | None:
    """One index attempt: its reason and alarm; its owned final record."""
    attempt = candidate.attempts[index]
    require(type(attempt) is IndexAttempt)
    require(attempt.reason in (*NATIVE, "inner_limit", "alarm", "final_failure"))
    if attempt.final is None:
        _unfinished(candidate, index)
        return None
    expected = _expected(attempt.final, problem.n_slopes, profiled=False)
    require(attempt.reason == expected and attempt.alarm is attempt.final.alarm)
    return index_final(problem, candidate, index, attempt)


def index_history(
    candidate: object, *, _problem: ProfiledProblem | None = None
) -> CandidateHistory:
    """The admitted history of an :class:`IndexCandidate` (module docstring)."""
    if type(candidate) is not IndexCandidate:
        raise TypeError("candidate must be an IndexCandidate")
    problem = _common(candidate, "index", _problem)
    _controls(candidate)
    count = range(len(candidate.attempts))
    finals = tuple(_index_attempt(problem, candidate, i) for i in count)
    attempts = tuple(
        a if f is None or f is a.final else replace(a, final=f, alarm=f.alarm)
        for a, f in zip(candidate.attempts, finals, strict=True)
    )
    if attempts != candidate.attempts:
        candidate = replace(candidate, attempts=attempts)
    attempt = attempts[candidate.retained]
    final = attempt.final
    point = final.point if final is not None else attempt.point
    names = ("recovery", "rows", "equations", "absorbed", "rhs", "alarm")
    present: tuple[str, ...] = ()
    unreached: tuple[str, ...] = ()
    if final is not None:
        values = (
            final.point.recovered,
            final.rows,
            final.equations,
            final.absorbed,
            final.rhs,
            final.alarm,
        )
        present, unreached = _parts(names, values)
    return CandidateHistory(
        "index",
        candidate,
        candidate.sample,
        candidate.variance,
        candidate.retained,
        attempts,
        attempt.reason,
        attempt.message,
        attempt.iteration.native,
        final,
        present,
        unreached,
        attempt.alarm,
        candidate.trigger,
        candidate.work,
        candidate.timing,
        point,
    )


# ----------------------------------------------------------------------- root


def convex_convergence(history: CandidateHistory) -> tuple[bool, str]:
    """Native convergence and completed final work of an uncertified start."""
    converged = (
        history.reason in ("native_stop", "profile_only")
        and history.native in (None, "native_stop")
        and isinstance(history.final, FinalWork | IndexFinal)
        and history.final.complete
    )
    return converged, "converged" if converged else history.reason


def _root_initializer(candidate: AbsorbedRootCandidate) -> None:
    """The start of a root candidate: a caller's, or the same-sample convex fit."""
    initializer = candidate.initializer
    require(type(initializer) is AbsorbedRootInitializer)
    start = initializer.point
    require(start is None or type(start) is RootPoint)
    require(start is not None or not candidate.stages)
    gap = initializer.gap
    if initializer.kind == "user_start":
        require(candidate.start is not None)
        require(initializer.variance is None and not initializer.converged)
        require(initializer.candidate is None and initializer.history is None)
        require(gap is None and initializer.status is None)
        require(initializer.reason is None)
        return
    below = candidate.variance.tau < 1.0
    kind, tau = ("ppml_tau1", 1.0) if below else ("gamma_tau2", 2.0)
    pilot = initializer.kind == "variance_pilot"
    require(candidate.start is None)
    if pilot:
        require(type(initializer.variance) is PowerVariance)
        require(not outside_convex(initializer.variance))
        if initializer.variance != PowerVariance(tau):
            require(len(candidate.stages) <= 1 and candidate.path_end in ("", "direct"))
    else:
        require(initializer.kind == kind and initializer.variance == PowerVariance(tau))
    convex = initializer.candidate
    require(type(convex) is IndexCandidate or type(convex) is ProfiledCandidate)
    assert convex is not None
    require(convex.sample is candidate.sample)
    require(convex.variance == initializer.variance)
    require(convex.absorbed == candidate.absorbed)
    controls = (
        candidate.options if pilot else root_initializer_options(candidate.options)
    )
    require(convex.options == controls)
    if type(convex) is ProfiledCandidate:
        purpose = "variance_pilot" if pilot else "root_initializer"
        require(convex.final_work_purpose == purpose)
    require(convex.assessments == 0 and convex.initial_assessment is None)
    history = initializer.history
    require(type(history) is CandidateHistory)
    assert history is not None
    require(history.sample is candidate.sample)
    require(history.candidate is convex)
    require(history.variance == initializer.variance)
    converged, status = convex_convergence(history)
    require(initializer.converged == converged)
    require(initializer.status == status and initializer.reason == history.reason)
    require(gap is None or (type(gap) is float and gap >= 0.0))


def _root_stages(candidate: AbsorbedRootCandidate) -> None:
    """The stages, the target stage and its native reason."""
    stages, target = candidate.stages, candidate.target_stage
    require(isinstance(stages, tuple))
    require(candidate.continuation_used == (len(stages) > 1))
    if not stages:
        require(target is None and candidate.native is None)
        require(candidate.point is None)
        return
    require(candidate.merit is not None)
    require(type(target) is int and 0 <= target < len(stages))
    assert target is not None
    for stage in stages:
        require(type(stage) is AbsorbedRootStage)
        require(type(stage.variance) is PowerVariance)
        require(outside_convex(stage.variance))
        attempts, retained = stage.attempts, stage.retained
        require(isinstance(attempts, tuple) and 1 <= len(attempts) <= 2)
        require(type(retained) is int and 0 <= retained < len(attempts))
    start = candidate.initializer.point
    require(start is not None)
    assert start is not None
    if candidate.path_end:
        _root_path(candidate)
        final = stages[target]
        require(candidate.native == final.attempts[final.retained].native)
        return
    require(stages[0].variance == candidate.variance)
    opening = start.gamma
    for position, stage in enumerate(stages):
        _root_attempts(candidate, stage)
        require(same_bits(stage.attempts[0].opening, opening))
        chosen = stage.attempts[stage.retained]
        opening = start.gamma if position == 0 else chosen.point
    _root_continuation(candidate)
    final = stages[target]
    require(candidate.native == final.attempts[final.retained].native)


def _root_path(candidate: AbsorbedRootCandidate) -> None:
    """The stages of the path in the power, as ``root_kernel.run_path`` runs them.

    Its schedule and bisections, each stage from its replayed opening, and the
    target stage last, on the target equation.
    """
    stages, start = candidate.stages, candidate.initializer.point
    assert start is not None
    require(candidate.target_stage == len(stages) - 1)
    require(stages[-1].variance == candidate.variance)
    if candidate.path_end != "direct":
        require(candidate.initializer.converged)
        require(candidate.root_options.continuation == "fallback")
    origin = 1.0 if candidate.variance.tau < 1 else 2.0
    root_options, options = candidate.root_options, candidate.options
    initializer = candidate.initializer
    recorded = tuple(
        PathStage(
            stage.variance,
            stage.summary.level is not None
            or stage.status == LIGHT_ACCEPTED
            or (
                stage.summary.convergence is not None
                and stage.summary.convergence.accepted
            ),
            any(
                a.native == "numerical_breakdown"
                and a.message.startswith(RUNAWAY_PREFIX)
                for a in stage.attempts
            ),
            stage.summary.convergence is not None
            and stage.status == "equation_check_failed",
        )
        for stage in stages
    )
    openings = replay_path(
        candidate.variance,
        recorded,
        step=root_options.continuation_step,
        origin=origin,
        max_stages=path_max_stages(
            max(0, options.max_evaluations - initializer.evaluations),
            max(0, options.max_iter - initializer.iterations),
        ),
        refine=root_options.root_max_iter >= 3,
        end=candidate.path_end,
    )
    require(openings is not None)
    assert openings is not None
    for position, (stage, opened) in enumerate(zip(stages, openings, strict=True)):
        _root_attempts(candidate, stage)
        # Only a stage before the target, other than the runaway's closing stage
        # and the direct stage, may carry the light check.
        if LIGHT_KEY in stage.summary.errors:
            require(position < len(stages) - 1)
            require(stage.variance != candidate.variance)
        source = (
            start.gamma
            if opened is None
            else stages[opened].attempts[stages[opened].retained].point
        )
        require(same_bits(stage.attempts[0].opening, source))


def _root_attempts(candidate: AbsorbedRootCandidate, stage: AbsorbedRootStage) -> None:
    """Exact typed attempts, openings, dimensions, counts and summary verdict."""
    start = candidate.initializer.point
    assert start is not None
    for attempt in stage.attempts:
        require(type(attempt) is RootAttemptRecord and attempt.native in NATIVE)
        if attempt.newton_stall:
            require(candidate.certification == "convergence" and stage.variance == candidate.variance)
            require(attempt.native == "native_stop" and stage.summary.convergence is not None)
            assert stage.summary.convergence is not None
            require(stage.summary.convergence.accepted and any(
                check.name == "one more Newton step" for check in stage.summary.convergence.equations
            ))
        counts = (attempt.iterations, attempt.evaluations, attempt.backtracks)
        require(all(_count(count) for count in counts))
        require(attempt.iterations <= candidate.root_options.root_max_iter)
        require(attempt.opening.shape == start.gamma.shape)
        require(attempt.point.shape == start.gamma.shape)
        require(np.isfinite(attempt.opening).all() and np.isfinite(attempt.point).all())
    if len(stage.attempts) == 2:
        first, second = stage.attempts
        require(candidate.options.retry == 1 and first.native == "native_stop")
        require(same_bits(second.opening, first.point))
    require(stage.iterations == sum(a.iterations for a in stage.attempts))
    require(stage.evaluations == sum(a.evaluations for a in stage.attempts))
    summary = stage.summary
    if summary.convergence is not None:
        require(candidate.certification == "convergence")
        require(summary.level is None)
        require(len(stage.attempts) == 1)
        native = stage.attempts[stage.retained].native
        require(summary.convergence.native_reason == native)
        require(summary.convergence.native_converged == (native == "native_stop"))
        require(stage.status == summary.convergence.status)
        return
    if LIGHT_KEY in summary.errors:
        # A stage before the target with the light check only (R43): no certificate.
        require(candidate.path_end != "" and summary.level is None)
        accepted = stage.attempts[stage.retained].native == "native_stop"
        require((stage.status == LIGHT_ACCEPTED) == accepted)
        return
    level = (
        "strict"
        if not summary.strict
        else "secondary"
        if not summary.secondary
        else None
    )
    require(summary.level == level)
    if level is not None:
        require(
            stage.status == ("verified" if level == "strict" else "verified_secondary")
        )


def _root_continuation(candidate: AbsorbedRootCandidate) -> None:
    """Only the canonical continuation prefix, from each last certified point."""
    stages = candidate.stages
    reached = len(stages) - 1 if stages[-1].variance == candidate.variance else 0
    require(candidate.target_stage == reached)
    if len(stages) == 1:
        return
    require(candidate.initializer.converged)
    require(candidate.root_options.continuation == "fallback")
    require(stages[0].summary.level is None)
    origin = 1.0 if candidate.variance.tau < 1 else 2.0
    schedule = tuple(
        iter_continuation_variances(
            candidate.variance,
            candidate.root_options.continuation_step,
            len(stages) - 1,
            origin=origin,
        )
    )
    require(tuple(stage.variance for stage in stages[1:]) == schedule)
    require(
        all(
            stage.summary.level is not None
            or (
                stage.summary.convergence is not None
                and stage.summary.convergence.accepted
            )
            for stage in stages[1:-1]
        )
    )
    direct = stages[0]
    require(
        candidate.initializer.iterations + direct.iterations
        < candidate.options.max_iter
    )
    require(
        candidate.initializer.evaluations + direct.evaluations
        < candidate.options.max_evaluations
    )


def _root_work(candidate: AbsorbedRootCandidate) -> None:
    """Bind aggregate root counts to actual stages, directions and merit actions."""
    work = candidate.work
    require(type(work) is AbsorbedRootWork)
    counts = work.counts.counts
    require(len({c.name for c in counts}) == len(counts))
    require(
        all(
            _count(c.begun) and _count(c.completed) and c.completed <= c.begun
            for c in counts
        )
    )
    begun = {c.name: c.begun for c in counts}
    require(begun.get("root_equations", 0) == candidate.root_evaluations)
    require(begun.get("root_hessian", 0) == len(work.directions))
    require(all(_count(count) for count in work.merit_actions.values()))
    completed = {c.name: c.completed for c in counts}
    require(
        completed.get("merit_solve", 0)
        <= work.merit_actions.get("triangular", 0)
        <= begun.get("merit_solve", 0)
    )
    require(all(_count(count) for d in work.directions for count in d.actions.values()))
    # The initializer can itself stop on its budget; no invented root work follows.
    require(
        candidate.root_iterations
        <= max(0, candidate.options.max_iter - candidate.initializer.iterations)
    )
    require(
        candidate.root_evaluations
        <= max(0, candidate.options.max_evaluations - candidate.initializer.evaluations)
    )


def root_history(candidate: object) -> CandidateHistory:
    """The admitted history of an :class:`AbsorbedRootCandidate` (module docstring)."""
    if type(candidate) is not AbsorbedRootCandidate:
        raise TypeError("candidate must be an AbsorbedRootCandidate")
    sample, variance = candidate.sample, candidate.variance
    require(type(sample) is FESample and sample.omega != 0)
    require(sample.grouping is not None)
    require(type(candidate.options) is SolverOptions)
    require(type(candidate.root_options) is RootOptions)
    absorbed = candidate.absorbed
    require(type(absorbed) is AbsorbedOptions)
    require(absorbed.absorbed in ("index", "profiled"))
    require(type(variance) is PowerVariance and outside_convex(variance))
    _root_initializer(candidate)
    _root_stages(candidate)
    point, certificate = candidate.point, candidate.certificate
    if candidate.certification == "convergence":
        require(certificate is None)
        convergence = candidate.convergence
        require((point is None) == (convergence is None))
        if convergence is not None:
            require(convergence.point.record is point)
            require(convergence.point.sample is sample)
            require(convergence.point.variance == variance)
    else:
        require(candidate.certification == "full" and candidate.convergence is None)
        require((point is None) == (certificate is None))
    require(point is None or type(point) is RootPoint)
    require(candidate.reason in ROOT_REASONS)
    _root_work(candidate)
    return CandidateHistory(
        "root",
        candidate,
        sample,
        variance,
        candidate.target_stage,
        candidate.stages,
        candidate.reason,
        candidate.message,
        candidate.native,
        None,
        (),
        (),
        None,
        None,
        candidate.work,
        candidate.timing,
        point,
    )


# ------------------------------------------------------------------------ WLS


def linear_history(candidate: object) -> CandidateHistory:
    """The admitted history of an :class:`AbsorbedLinearCandidate`, re-admitted."""
    if type(candidate) is not AbsorbedLinearCandidate:
        raise TypeError("candidate must be an AbsorbedLinearCandidate")
    admitted = replace(candidate)
    names = ("prepared", "joint", "seed", "final", "point", "normalized", "equations")
    present, unreached = _parts(names, tuple(getattr(admitted, n) for n in names))
    return CandidateHistory(
        "linear",
        admitted,
        admitted.sample,
        None,
        None,
        (),
        admitted.status,
        admitted.reason,
        None,
        admitted.final,
        present,
        unreached,
        None,
        None,
        admitted.work,
        None,
        admitted.point,
    )
