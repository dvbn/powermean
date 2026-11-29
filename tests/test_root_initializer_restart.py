"""The profiled root initializer can recover without a point assessor."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import powermean as pm
from powermean.interface import fe_root
from powermean.model.variance import FloatArray
from powermean.results.absorbed_assessment_handoff import AssessmentHandoff
from powermean.results.numeric_assessment import NumericAssessmentHandoff
from powermean.solve import absorbed_root, newton_profiled
from powermean.solve.absorbed_certificate_history import profiled_history, root_history
from powermean.solve.absorbed_loss import OriginRows
from powermean.solve.absorbed_root import solve_absorbed_root
from powermean.solve.absorbed_root_records import AbsorbedRootCandidate
from powermean.solve.newton_profiled import (
    ProfiledAttempt,
    ProfiledCandidate,
    _Context,
    _Newton,
)
from powermean.solve.options import SolverOptions
from powermean.solve.profiled_indications import Alarm
from powermean.solve.profiled_linear_loss import Admissions
from powermean.solve.reduced_nonlinear import ConditionalPoint
from powermean.solve.reduced_nonlinear_loss import ReducedEvaluator
from powermean.solve.root_kernel import RootRun, StageOutcome, run_path, run_root_stage
from powermean.solve.starts import Start
from powermean.systems.profiled import PointProfile
from powermean.testing import threeway_data

MAX_ITER = 1000
MAX_EVALUATIONS = 10000
FAILURE = "injected conditional direction failure"
type AttemptWork = tuple[int, Admissions, int, int]


def _fit_with_breakdown(
    monkeypatch: pytest.MonkeyPatch,
    *,
    retry: int,
    gradient_tol: float,
    reject_restart: bool = False,
) -> tuple[AbsorbedRootCandidate, list[AttemptWork], list[tuple[int, int]]]:
    calls: list[AttemptWork] = []
    roots: list[AbsorbedRootCandidate] = []
    stage_limits: list[tuple[int, int]] = []
    attempt = newton_profiled._attempt
    direction = ReducedEvaluator.row_direction
    search = ReducedEvaluator.search

    def fail_direction(evaluation: ReducedEvaluator, rows: OriginRows) -> None:
        direction(evaluation, rows)
        # Let the first attempt accept a step, then exercise the real native guard.
        if evaluation.attempt == 0 and evaluation.steps == 1:
            raise FloatingPointError(FAILURE)

    def run_search(evaluation: ReducedEvaluator, *args: Any, **kwargs: Any) -> bool:
        if reject_restart and evaluation.attempt == 1:
            return False
        return search(evaluation, *args, **kwargs)

    def capture_attempt(
        context: _Context,
        newton: _Newton,
        theta: FloatArray,
        *,
        max_iter: int,
        **kwargs: Any,
    ) -> ProfiledAttempt:
        assert context.final_work_purpose == "root_initializer"
        budget = context.budget
        before = budget.used
        found = attempt(context, newton, theta, max_iter=max_iter, **kwargs)
        calls.append((max_iter, budget, before, budget.used))
        return found

    def capture_root(*args: Any, **kwargs: Any) -> AbsorbedRootCandidate:
        root = solve_absorbed_root(*args, **kwargs)
        roots.append(root)
        return root

    def capture_stage(
        run: RootRun[Any, Any], *args: Any, **kwargs: Any
    ) -> StageOutcome[Any]:
        stage_limits.append((run.iter_budget.limit, run.kernel.budget.limit))
        return run_root_stage(run, *args, **kwargs)

    def capture_path(
        run: RootRun[Any, Any], *args: Any, **kwargs: Any
    ) -> tuple[tuple[StageOutcome[Any], ...], StageOutcome[Any], str]:
        # The absorbed root now enters through the continuation path. Observe
        # that real entry as well as the existing factored-stage fallback.
        stage_limits.append((run.iter_budget.limit, run.kernel.budget.limit))
        return run_path(run, *args, **kwargs)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a root initializer may not invoke a point assessor")

    monkeypatch.setattr(ReducedEvaluator, "row_direction", fail_direction)
    monkeypatch.setattr(ReducedEvaluator, "search", run_search)
    monkeypatch.setattr(newton_profiled, "_attempt", capture_attempt)
    monkeypatch.setattr(fe_root, "solve_absorbed_root", capture_root)
    monkeypatch.setattr(absorbed_root, "run_root_stage", capture_stage)
    monkeypatch.setattr(absorbed_root, "run_path", capture_path)
    for assessor in (AssessmentHandoff, NumericAssessmentHandoff):
        for method in ("__call__", "audit", "strictly_assess"):
            monkeypatch.setattr(assessor, method, forbidden)
    data = threeway_data("wz2", countries=6, years=4)
    pm.fit(
        "y ~ x | pair",
        data.frame,
        omega=1,
        tau=2.1,
        ssc="none",
        on_failure="return",
        solver_options={
            "retry": retry,
            "gradient_tol": gradient_tol,
            "max_iter": MAX_ITER,
            "max_evaluations": MAX_EVALUATIONS,
        },
    )
    (root,) = roots
    return root, calls, stage_limits


@pytest.mark.parametrize("gradient_tol", [1e-5, 1e-11])
def test_root_initializer_cold_restart_owns_native_final_and_shared_work(
    gradient_tol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, calls, stage_limits = _fit_with_breakdown(
        monkeypatch, retry=1, gradient_tol=gradient_tol
    )
    start = root.initializer
    assert start.converged
    assert not start.certified
    candidate, history = start.candidate, start.history
    assert isinstance(candidate, ProfiledCandidate)
    assert history is not None
    assert history.candidate is candidate
    assert history.sample is root.sample
    assert history.retained == candidate.retained == 1
    first, second = candidate.attempts
    assert type(first.opening) is ConditionalPoint
    assert first.reason == "numerical_breakdown"
    assert first.message == FAILURE
    assert first.iterations == 1
    assert first.final is None
    assert type(second.opening) is PointProfile
    assert first.iteration is not None
    assert second.iteration is not None
    assert second.final is not None
    assert second.reason == second.iteration.native == "native_stop"
    np.testing.assert_array_equal(first.iteration.start, second.iteration.start)
    assert history.final is second.final
    assert history.point is second.final.point
    assert second.final.complete
    assert second.final.purpose == "root_initializer"
    assert second.final.equations is not None
    assert second.final.absorbed is None
    assert candidate.options.retry == 0
    assert candidate.options.gradient_tol == min(1e-10, gradient_tol)
    assert candidate.assessments == 0
    assert candidate.initial_assessment is None
    assert all(attempt.assessment is None for attempt in candidate.attempts)
    assert not any(call.role == "final" for call in candidate.work.absorptions)

    first_call, second_call = calls
    assert first_call[0] == MAX_ITER
    assert second_call[0] == MAX_ITER - first.iterations
    assert first_call[1] is second_call[1]
    assert first_call[2] == 0
    assert first_call[3] == second_call[2] > 0
    assert first_call[3] == first.iteration.evaluations.total
    assert (
        start.evaluations
        == second_call[3]
        == first.iteration.evaluations.total + second.iteration.evaluations.total
    )
    assert start.iterations == first.iterations + second.iterations
    assert stage_limits[0] == (
        MAX_ITER - start.iterations,
        MAX_EVALUATIONS - start.evaluations,
    )

    root_history(root)
    with pytest.raises(ValueError, match="purpose"):
        profiled_history(candidate, purpose="result")
    forged = replace(second, final=replace(second.final, purpose="result"))
    with pytest.raises(ValueError, match="history"):
        profiled_history(
            replace(candidate, attempts=(first, forged)), purpose="root_initializer"
        )


@pytest.mark.parametrize(("retry", "expected_attempts"), [(0, 1), (1, 2)])
def test_root_initializer_preserves_first_refusal_if_restart_disabled_or_fails(
    retry: int, expected_attempts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, calls, stage_limits = _fit_with_breakdown(
        monkeypatch, retry=retry, gradient_tol=1e-10, reject_restart=True
    )
    start = root.initializer
    assert start.reason == "numerical_breakdown"
    assert not start.converged
    assert root.reason == "numerical_breakdown"
    assert not root.stages
    assert not stage_limits
    candidate = start.candidate
    history = start.history
    assert isinstance(candidate, ProfiledCandidate)
    assert history is not None
    assert candidate.retained == history.retained == 0
    assert history.message == FAILURE
    assert len(candidate.attempts) == len(calls) == expected_attempts
    if expected_attempts == 2:
        assert candidate.attempts[1].reason == "line_search_failure"
    assert candidate.assessments == 0
    assert candidate.initial_assessment is None
    assert all(attempt.assessment is None for attempt in candidate.attempts)
    assert start.evaluations == calls[-1][3]
    root_history(root)


def test_native_cold_restart_declines_existing_alarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("an attempt with an alarm must not start a cold retry")

    monkeypatch.setattr(newton_profiled, "_attempt", forbidden)
    # The restart guard reads the opening's type and the alarm before any point data.
    opening = object.__new__(ConditionalPoint)
    alarm = Alarm("accepted", 0, 0, False, None, None)
    first = newton_profiled.ProfiledAttempt(
        None, "numerical_breakdown", FAILURE, opening, None, None, None, alarm
    )
    context = SimpleNamespace(
        options=SolverOptions(), budget=SimpleNamespace(used=2, limit=20)
    )
    outcome = newton_profiled._retry_all_effects(
        cast("_Context", context),
        cast("_Newton", None),
        Start(np.zeros(1), "automatic"),
        first,
        None,
    )
    assert outcome.attempts == (first,)
    assert outcome.retained == 0
