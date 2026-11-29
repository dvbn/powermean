"""Independent normal-equation oracles and accepted-origin transactions.

Keep tiny deterministic fixtures here: pytest uses importlib mode, and the tests
directory is not a package, so this file does not import another test module.
"""

from types import SimpleNamespace
from typing import Any, NamedTuple, Never, cast
from unittest.mock import Mock

import numpy as np
import pytest

from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.fe.absorb import AbsorptionState
from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.certificate_basis import certificate_basis
from powermean.fe.groups import encode_blocks
from powermean.fe.profile import ProfileState
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve import accepted_forcing, joint_absorbed_step, joint_weighted_metric
from powermean.solve import reduced_execution as execution_module
from powermean.solve import reduced_nonlinear_loss as reduced_loss
from powermean.solve.absorbed_loss import OriginRows, SearchView, TrialRows
from powermean.solve.accepted_forcing import AcceptedForcing
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.profiled_loss import Bundle, WorkLog
from powermean.solve.reduced_execution import ReducedExecution
from powermean.solve.reduced_nonlinear import ConditionalPoint, ConditionalSpace
from powermean.solve.reduced_nonlinear_loss import ReducedEvaluator
from powermean.systems.profiled import ProfiledProblem


def _decline_native_row(*_args: object, **_kwargs: object) -> None:
    """Exercise the unchanged grouped-CG forcing and budget controls."""


class _Case(NamedTuple):
    execution: ReducedExecution
    canonical: FloatArray
    indicators: FloatArray


def _case() -> _Case:
    grouping = encode_blocks(([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0, 1, 1]))
    design = np.column_stack(
        ([-1.0, 1, -1, 1, -1, 1, -1, 1], [-1.0, -1, 1, 1, 1, 1, -1, -1])
    )
    fit = NumericFit.from_owned_parts(
        NumericParts(
            response=np.ones(8),
            design=design,
            offset=np.zeros(8),
            weights=np.ones(8),
            positions=grouping.positions,
            active=np.arange(2, dtype=np.intp),
            scale=np.ones(2),
            grouping=grouping,
            columns=("x", "interaction"),
            omega=1.0,
            frequency=False,
        )
    )
    problem = ProfiledProblem._from_numeric(fit, PowerVariance(1.5))
    basis = certificate_basis(problem.grouping)
    execution = ReducedExecution._from_owned(problem, basis)
    columns = [design]
    original = []
    for block, positions in zip(grouping.blocks, basis.positions, strict=True):
        indicators = (block.codes[:, None] == np.arange(block.n_levels)).astype(float)
        original.append(indicators)
        columns.append(indicators[:, positions >= 0])
    return _Case(execution, np.column_stack(columns), np.column_stack(original))


def _prepared(case: _Case, curvature: FloatArray) -> PreparedWeights:
    return prepare_weights(case.execution.problem.grouping, curvature)


def _unexpected(*_args: object, **_kwargs: object) -> Never:
    raise AssertionError("a checked absorbed offer reached the factor fallback")


def test_forcing_accepts_an_inexact_step_but_keeps_strict_calls_strict() -> None:
    case = _case()
    prepared = _prepared(case, np.ones(8))
    theta = np.array([1.0, -0.25, 0.5, 0.5, 0.0])
    exact = case.canonical @ theta
    right = exact.copy()
    tolerance, eta = 1e-5, 0.1
    change = exact + 0.5 * tolerance
    # Independent row-equation oracle: both requested bounds pass, while this
    # deliberately non-machine-accurate direction must fail a strict call.
    residual = right - prepared.weights * change
    means = (case.indicators.T @ residual) / (case.indicators.T @ prepared.weights)
    assert np.max(np.abs(means)) < tolerance
    scaled_error = np.abs(case.canonical.T @ residual) / np.sqrt(
        (case.canonical * case.canonical).T @ prepared.weights
    )
    peak = np.max(
        np.abs(case.canonical.T @ right)
        / np.sqrt((case.canonical * case.canonical).T @ prepared.weights)
    )
    assert np.max(scaled_error) < eta * peak
    assert np.max(scaled_error) > 512 * np.finfo(float).eps * peak
    forced = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        right,
        tolerance,
        forcing=eta,
    )
    strict = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        right,
        tolerance,
    )
    assert forced.check(change) == (True, None)
    assert not strict.check(change)[0]


def test_relative_forcing_does_not_replace_the_original_fe_mean_ceiling() -> None:
    case = _case()
    prepared = _prepared(case, np.ones(8))
    exact = case.canonical @ np.array([100.0, -25.0, 0.5, 0.5, 0.0])
    tolerance, eta = 1e-5, 0.1
    change = exact + 2 * tolerance
    residual = exact - change
    scale = np.sqrt((case.canonical * case.canonical).T @ prepared.weights)
    assert np.max(np.abs(case.canonical.T @ residual) / scale) < eta * np.max(
        np.abs(case.canonical.T @ exact) / scale
    )
    assert (
        np.max(
            np.abs(case.indicators.T @ residual)
            / (case.indicators.T @ prepared.weights)
        )
        > tolerance
    )
    bound = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        exact,
        tolerance,
        forcing=eta,
    )
    assert not bound.check(change)[0]


def test_passing_every_fe_mean_cannot_hide_a_wrong_slope_step() -> None:
    case = _case()
    prepared = _prepared(case, np.ones(8))
    exact = case.canonical @ np.array([1.0, -0.25, 0.5, 0.5, 0.0])
    change = exact + 0.1 * case.canonical[:, 0]
    residual = exact - change
    np.testing.assert_allclose(case.indicators.T @ residual, 0, atol=1e-14)
    assert abs(case.canonical[:, 0] @ residual) > 0.5
    bound = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        exact,
        1e-5,
        forcing=1e-3,
    )
    assert not bound.check(change)[0]


def test_exact_zero_forcing_is_a_valid_exact_goal() -> None:
    case = _case()
    prepared = _prepared(case, np.ones(8))
    right = np.ones(8)
    bound = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        right,
        1e-5,
        forcing=0.0,
    )
    assert bound.peak > 0
    assert bound.check(np.ones(8)) == (True, None)
    assert not bound.check(np.full(8, 1.0 + 2.0**-20))[0]


@pytest.mark.parametrize("zero_curvature", [False, True])
def test_forced_action_keeps_all_scores_and_checks_the_original_system(
    monkeypatch: pytest.MonkeyPatch, zero_curvature: bool
) -> None:
    case = _case()
    curvature = np.array([1.0, 2, 3, 4, 2, 1, 4, 3])
    if zero_curvature:
        curvature[1] = 0
    right = np.array([1.0, -12, -2, 3, -1, 4, -3, 2])
    seed = AbsorptionState(
        case.execution.problem.grouping,
        case.execution.problem.columns,
        tuple(
            np.zeros((b.n_levels, 2)) for b in case.execution.problem.grouping.blocks
        ),
    )
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    solved, change, prepared = case.execution.joint_step(
        curvature,
        right,
        tolerance=1e-5,
        max_sweeps=64,
        acceleration=True,
        forcing=0.05,
        seed=seed,
    )
    z = case.canonical
    h = z.T @ (curvature[:, None] * z)
    score = z.T @ right
    scale = np.sqrt(np.diag(h))
    normal_error = score - h @ solved
    assert np.max(np.abs(normal_error) / scale) <= 0.05 * np.max(np.abs(score) / scale)
    means = (case.indicators.T @ (right - curvature * change)) / (
        case.indicators.T @ curvature
    )
    assert np.max(np.abs(means)) <= 1e-5
    np.testing.assert_allclose(change, z @ solved, rtol=0, atol=1e-13)
    # A dense independent solution need not equal an inexact direction, but its
    # error must obey the linear sensitivity bound for the ORIGINAL full RHS.
    expected = np.linalg.solve(h, score)
    bound = np.linalg.norm(np.linalg.inv(h), ord=np.inf) * np.linalg.norm(
        normal_error, ord=np.inf
    )
    assert np.linalg.norm(solved - expected, ord=np.inf) <= bound + 1e-12
    np.testing.assert_array_equal(prepared.weights, curvature)
    if zero_curvature:
        assert right[1] < 0
        omitted = right.copy()
        omitted[1] = 0
        assert np.max(np.abs(z.T @ (right - omitted))) >= 12
        assert case.execution.last_absorbed_state is None
    else:
        assert case.execution.last_absorbed_state is not None


def test_changed_curvature_uses_fresh_normals_despite_a_previous_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        joint_weighted_metric.GroupedJointAction, "_native_row", _decline_native_row
    )
    case = _case()
    theta = np.array([1.0, -0.25, 0.5, 0.5, 0.0])
    right = case.canonical @ theta
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    monkeypatch.setattr(case.execution, "coordinates", _unexpected)
    monkeypatch.setattr(joint_absorbed_step, "coordinates", _unexpected)
    seed = None
    records = []
    for multiplier in (1.0, 2.0):
        solved, change, prepared = case.execution.joint_step(
            np.full(8, multiplier),
            right,
            tolerance=1e-6,
            max_sweeps=64,
            acceleration=True,
            forcing=0.1,
            seed=seed,
        )
        seed = case.execution.last_absorbed_state
        records.append(prepared)
        work = case.execution.last_absorbed_work
        assert work is not None
        assert work.dual.solves == 1
        np.testing.assert_allclose(solved, theta / multiplier, rtol=0, atol=1e-6)
        np.testing.assert_allclose(change, right / multiplier, rtol=0, atol=1e-6)
        np.testing.assert_allclose(case.canonical @ solved, change, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(prepared.weights, np.full(8, multiplier))
    assert records[0] is not records[1]
    assert records[0].weights is not records[1].weights


def test_forced_offer_still_requires_every_original_reference_level_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case()
    tolerance = 1e-5
    prepared = _prepared(case, np.ones(8))
    basis = case.execution.basis
    second = basis.grouping.blocks[1]
    kept = basis.positions[1] >= 0
    # A means = .75*tol; kept B mean = -.75*tol; omitted B mean = 2.25*tol.
    residual = np.where(kept[second.codes], -0.75, 2.25) * tolerance
    right = np.ones(8)
    change = right - residual
    original_means = (case.indicators.T @ residual) / (
        case.indicators.T @ prepared.weights
    )
    assert np.max(np.abs(original_means)) > 2 * tolerance
    bound = joint_absorbed_step._JacobiBound(
        case.execution.problem.design,
        basis,
        prepared,
        right,
        tolerance,
        forcing=0.1,
    )
    assert bound.check(change) == (True, None)
    solved = np.linalg.lstsq(case.canonical, change, rcond=None)[0]
    np.testing.assert_allclose(case.canonical @ solved, change, rtol=0, atol=1e-13)
    state = AbsorptionState(
        basis.grouping,
        case.execution.problem.columns,
        tuple(np.zeros((b.n_levels, 2)) for b in basis.grouping.blocks),
    )
    offer = joint_absorbed_step.JointOffer(
        joint_absorbed_step.JointStep(solved, change),
        None,
        state=state,
    )
    monkeypatch.setattr(
        execution_module, "absorbed_joint_step", lambda *_a, **_k: offer
    )

    def fallback(
        self: ReducedExecution, current: PreparedWeights, **_kwargs: Any
    ) -> Never:
        assert self is case.execution
        np.testing.assert_array_equal(current.weights, prepared.weights)
        assert self.last_absorbed_state is None
        raise FloatingPointError("reference-level refusal reached the base factor")

    monkeypatch.setattr(ReducedExecution, "_joint_factor", fallback)
    with pytest.raises(FloatingPointError, match="reference-level refusal"):
        case.execution.joint_step(
            prepared.weights,
            right,
            tolerance=tolerance,
            max_sweeps=64,
            acceleration=True,
            forcing=0.1,
        )


def test_original_goals_and_metric_are_reused_for_a_corrective_rhs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        joint_weighted_metric.GroupedJointAction, "_native_row", _decline_native_row
    )
    case = _case()
    prepared = _prepared(case, np.ones(8))
    right = case.canonical @ np.array([1.0, -0.25, 0.5, 0.5, 0.0])
    original_initial = joint_absorbed_step._JointMetric.initial_action
    original_action = joint_absorbed_step._JointMetric.action
    action_calls: list[
        tuple[
            object,
            FloatArray,
            object,
            FloatArray,
            joint_absorbed_step._DualNuisance,
            int,
        ]
    ] = []
    bound_calls: list[tuple[object, float, FloatArray]] = []
    original_check = joint_absorbed_step._JacobiBound.check
    slope_factor = Mock(wraps=joint_weighted_metric.SlopeFactor)

    def observe(point: joint_absorbed_step._JointMetric, normal: FloatArray) -> None:
        dual = point.dual
        assert dual.goals is not None
        action_calls.append(
            (point, normal.copy(), dual.goals, dual.goals.copy(), dual, dual.sweeps)
        )

    def initial_action(
        self: joint_absorbed_step._JointMetric, normal: FloatArray, b: FloatArray
    ) -> FloatArray:
        assert b is right
        assert not action_calls
        observe(self, normal)
        result = original_initial(self, normal, b).copy()
        first = case.execution.basis.positions[0]
        result[2 + first[first >= 0]] += 2e-5
        return result

    def action(
        self: joint_absorbed_step._JointMetric,
        normal: FloatArray,
        *,
        row_score: FloatArray | None = None,
    ) -> FloatArray:
        observe(self, normal)
        return original_action(self, normal, row_score=row_score)

    def check(self: Any, change: FloatArray) -> tuple[bool, FloatArray | None]:
        bound_calls.append((self, self.peak, self.goals.copy()))
        return original_check(self, change)

    monkeypatch.setattr(
        joint_absorbed_step._JointMetric, "initial_action", initial_action
    )
    monkeypatch.setattr(joint_absorbed_step._JointMetric, "action", action)
    monkeypatch.setattr(joint_absorbed_step._JacobiBound, "check", check)
    monkeypatch.setattr(joint_weighted_metric, "SlopeFactor", slope_factor)
    offered = joint_absorbed_step.solve(
        case.execution.native,
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        right,
        tolerance=1e-5,
        max_sweeps=64,
        acceleration=True,
        forcing=0.1,
    )
    assert offered.step is not None
    assert 2 <= len(action_calls) == len(bound_calls) <= 4
    slope_factor.assert_called_once()
    first_point, original_normal, original_goals, saved_goals, first_dual, spent = (
        action_calls[0]
    )
    assert spent == 0
    for point, normal, goals, copied, dual, before in action_calls[1:]:
        assert point is first_point
        assert dual is first_dual
        assert spent < before < dual.max_sweeps
        spent = before
        assert goals is original_goals
        np.testing.assert_array_equal(copied, saved_goals)
        assert np.max(np.abs(normal)) < 1e-3 * np.max(np.abs(original_normal))
    for bound, peak, goals in bound_calls[1:]:
        assert bound is bound_calls[0][0]
        assert peak == bound_calls[0][1]
        np.testing.assert_array_equal(goals, bound_calls[0][2])
    assert offered.work is not None
    assert offered.work.dual.solves == len(action_calls)
    assert offered.work.dual == first_dual.work()
    assert spent < offered.work.dual.sweeps <= first_dual.max_sweeps


def test_accepted_forcing_issues_by_origin_identity_not_equal_score() -> None:
    history = AcceptedForcing()
    first, second = object(), object()
    assert history.value == 1e-3
    assert history.issued is None
    assert history.issue(first, np.array([-4.0, 3.0])) == 1e-3
    saved = history.issued
    assert history.issue(first, np.array([100.0])) == 1e-3
    assert history.issued is saved
    assert history.issue(second, np.array([4.0])) == 0.9
    assert history.origin is second
    assert AcceptedForcing().value == 1e-3


def test_failed_forcing_selection_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    history = AcceptedForcing()
    accepted, next_origin = object(), object()
    history.issue(accepted, np.array([1.0]))
    issued = history.issued

    def refuse(_previous: tuple[float, float], _score: float) -> Never:
        raise FloatingPointError("controlled nonrepresentable forcing")

    monkeypatch.setattr(accepted_forcing, "next_forcing", refuse)
    with pytest.raises(FloatingPointError, match="controlled"):
        history.issue(next_origin, np.array([0.5]))
    assert history.issued is issued
    assert history.origin is accepted
    assert history.value == 1e-3


def _point(space: ConditionalSpace, values: FloatArray) -> ConditionalPoint:
    theta, alpha = space.unpack(values)
    effects = execution_module.embed(space.basis, alpha)
    base = space.problem.design @ theta + space.problem.offset
    index = base + execution_module.lift(space.basis, effects)
    return ConditionalPoint(
        theta,
        base,
        index,
        ProfileState(space.problem.grouping, effects),
        values,
        space.block,
        None,
    )


def _evaluator(case: _Case, *, attempt: int = 0, warm: Any = None) -> ReducedEvaluator:
    problem = case.execution.problem
    controls = AbsorbedOptions(absorbed="profiled")
    context = SimpleNamespace(
        problem=problem,
        absorbed=controls,
        log=WorkLog(),
        variance=problem.variance,
        options=SimpleNamespace(curvature="observed", tol=1e-8, gradient_tol=1e-8),
        sample=SimpleNamespace(positions=problem.grouping.positions, omega=1.0),
        budget=SimpleNamespace(admit=lambda _kind: None),
    )
    space = ConditionalSpace(problem, case.execution.basis)
    result = ReducedEvaluator(
        cast("Any", context),
        cast("Any", object()),
        space,
        attempt=attempt,
        warm=warm,
    )
    opening = np.zeros(space.dimension)
    result.accepted = Bundle(_point(space, opening), 0.0, None)
    result.view = SearchView(opening, opening, np.float64(0))
    return result


def test_real_profile_transactions_commit_only_the_successful_origin_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case()
    evaluator = _evaluator(case)
    prepared = _prepared(case, np.ones(8))
    problem = case.execution.problem
    problem.__dict__["_reduced_execution"] = case.execution
    states = [
        AbsorptionState(
            problem.grouping,
            problem.columns,
            tuple(np.full((b.n_levels, 2), float(j)) for b in problem.grouping.blocks),
        )
        for j in (1, 2, 3)
    ]
    calls: list[dict[str, Any]] = []

    def step(
        _weights: FloatArray, _right: FloatArray, **kwargs: Any
    ) -> tuple[FloatArray, FloatArray, PreparedWeights]:
        calls.append(kwargs)
        case.execution.last_absorbed_state = states[len(calls) - 1]
        return np.zeros(case.canonical.shape[1]), np.zeros(8), prepared

    monkeypatch.setattr(case.execution, "joint_step", step)
    # Only numerical trial production is replaced. Exercise the actual reduced
    # _trial and dynamically dispatched end, with genuine conditional coordinates
    # and ProfileState; do not bypass the production ConditionalPoint check.
    monkeypatch.setattr(
        evaluator, "_conditional", lambda values, _role: _point(evaluator.space, values)
    )
    trial_gradients = iter((np.array([100.0]), np.array([4.0])))
    monkeypatch.setattr(
        reduced_loss,
        "trial_rows",
        lambda *_args: TrialRows(np.float64(1.0), next(trial_gradients)),
    )
    rows = OriginRows(
        np.zeros(8), np.ones(8) / 8, np.ones(8), np.ones(8), np.array([4.0]), 8.0
    )
    origin = evaluator._accepted()
    evaluator.row_direction(rows)
    assert evaluator.slope_pending == (origin, states[0])
    assert evaluator.slope_seed is None
    issued = evaluator._forcing.issued
    evaluator.begin()
    trial_coordinates = np.ones(evaluator.space.dimension)
    evaluator._trial(trial_coordinates, np.zeros(8))
    assert evaluator._forcing.issued is issued  # Trials do not issue forcing.
    evaluator.end(None)
    assert evaluator._accepted() is origin
    assert evaluator.slope_pending is None
    assert evaluator.slope_seed is None
    evaluator.row_direction(rows)
    assert calls[0]["forcing"] == calls[1]["forcing"] == 1e-3
    assert calls[0]["seed"] is calls[1]["seed"] is None
    evaluator.begin()
    evaluator._trial(trial_coordinates, np.zeros(8))
    evaluator.end(trial_coordinates)
    accepted_point = evaluator._accepted().point
    assert isinstance(accepted_point, ConditionalPoint)
    np.testing.assert_array_equal(accepted_point.coordinates, trial_coordinates)
    assert evaluator.slope_seed is states[1]
    assert evaluator._forcing.issued is issued
    evaluator.row_direction(rows)
    assert calls[2]["seed"] is states[1]
    assert calls[2]["forcing"] == 0.9  # New accepted identity, equal score.
    evaluator.begin()
    evaluator.end(None)
    assert evaluator.slope_seed is states[1]  # Failed search does not commit state3.
    retry = _evaluator(case, attempt=1, warm=evaluator.warm)
    assert retry.slope_seed is None
    assert retry.slope_pending is None
    assert retry._forcing.issued is None
    assert retry._forcing.value == 1e-3
