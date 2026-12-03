"""The checked joint direction in the admitted FE chart."""

from dataclasses import replace
from itertools import product
from typing import NamedTuple, Never, cast
from unittest.mock import Mock

import numpy as np
import pytest
import within

from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.fe import absorb_numeric
from powermean.fe.absorb import AbsorptionResult, AbsorptionState
from powermean.fe.absorb_numeric import Attempted, PreparedWeights, fresh_check, lift
from powermean.fe.certificate_basis import certificate_basis
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve import (
    joint_absorbed_step,
    joint_newton_check,
    joint_weighted_metric,
    warm_joint_projection,
)
from powermean.solve.absorbed_certificate_factor import factor_record
from powermean.solve.absorbed_certificate_point import FreshRows, InnerControls
from powermean.solve.compact_assembly import JointLayout
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.reduced_execution import JointFactor, ReducedExecution
from powermean.solve.warm_joint_native import NativeProjection, NativeStep
from powermean.systems import profiled
from powermean.systems.profiled import ProfiledProblem

_TOLERANCE = 1e-10
_original_slopes = joint_absorbed_step._slopes


class _Case(NamedTuple):
    execution: ReducedExecution
    canonical: FloatArray
    indicators: FloatArray
    curvature: FloatArray
    score: FloatArray


def _case(
    blocks: int,
    slopes: int,
    *,
    zero_curvature: bool = False,
    slope_rank_loss: bool = False,
    repeats: int = 4,
) -> _Case:
    # B and C have two connected components, joined through block A. This
    # leaves a genuine third-block dependency beyond the component references.
    labels = np.array(
        [
            cell
            for cell in product(range(3), range(4), range(4), range(repeats))
            if cell[1] // 2 == cell[2] // 2
        ]
    )
    n = labels.shape[0]
    grouping = encode_blocks(tuple(labels[:, j] for j in range(blocks)))
    rng = np.random.default_rng(901)
    design = rng.integers(-12, 13, size=(n, slopes)) / 8
    if slope_rank_loss:
        design[:, 0] = labels[:, -1] == 3
    fit = NumericFit.from_owned_parts(
        NumericParts(
            response=np.ones(n),
            design=design,
            offset=np.zeros(n),
            weights=np.ones(n),
            positions=grouping.positions,
            active=np.arange(slopes, dtype=np.intp),
            scale=np.ones(slopes),
            grouping=grouping,
            columns=tuple(f"x{j}" for j in range(slopes)),
            omega=1.0,
            frequency=False,
        )
    )
    problem = ProfiledProblem._from_numeric(fit, PowerVariance(1.5))
    basis = certificate_basis(problem.grouping)
    execution = ReducedExecution._from_owned(problem, basis)
    canonical = np.empty((n, slopes + basis.n_kept))
    canonical[:, :slopes] = design
    indicators = []
    for block, positions in zip(problem.grouping.blocks, basis.positions, strict=True):
        matrix = (block.codes[:, None] == np.arange(block.n_levels)).astype(float)
        indicators.append(matrix)
        kept = positions >= 0
        canonical[:, slopes + positions[kept]] = matrix[:, kept]
    if blocks == 3:
        assert basis.n_kept == 8
        assert any(
            np.any((columns >= 0) & (positions < 0))
            for columns, positions in zip(basis.columns, basis.positions, strict=True)
        )
    curvature = np.array([1.0, 2.0, 4.0, 8.0])[labels[:, -1]]
    score = rng.integers(-12, 13, size=n) / 8
    if zero_curvature:
        omitted = labels[:, -1] == 3
        curvature[omitted] = 0
        score[omitted] += 2
        assert np.max(np.abs(canonical[omitted].T @ score[omitted])) > 1
    return _Case(execution, canonical, np.column_stack(indicators), curvature, score)


def _assert_direction(
    case: _Case, curvature: FloatArray, solved: FloatArray, change: FloatArray
) -> None:
    design = case.canonical
    expected = np.linalg.solve(
        design.T @ (curvature[:, None] * design), design.T @ case.score
    )
    np.testing.assert_allclose(solved, expected, rtol=5e-12, atol=5e-13)
    np.testing.assert_allclose(change, design @ expected, rtol=5e-12, atol=5e-13)
    error = case.score - curvature * change
    error_means = (case.indicators.T @ error) / (case.indicators.T @ curvature)
    assert np.max(np.abs(error_means)) <= _TOLERANCE
    jacobi = np.sqrt((design * design).T @ curvature)
    right = (design.T @ case.score) / jacobi
    achieved = (design.T @ (curvature * change)) / jacobi
    bound = min(_TOLERANCE, 512 * np.finfo(np.float64).eps) * np.max(np.abs(right))
    assert np.max(np.abs(achieved - right)) <= bound


def _unexpected(*_args: object, **_kwargs: object) -> Never:
    raise AssertionError("an absorbed direction reached factor-only setup")


@pytest.mark.parametrize("factor_state", ["available", "refused", "nonfinite"])
def test_cold_endpoint_uses_one_factor_then_the_original_absorbed_fallback(
    monkeypatch: pytest.MonkeyPatch, factor_state: str
) -> None:
    case = _case(2, 2)
    execution = case.execution
    sample = Mock(
        grouping=execution.problem.grouping, active_names=execution.problem.columns
    )
    sample.design.matrix = execution.problem.design
    point = Mock(
        sample=sample, inner=InnerControls(_TOLERANCE, 24, True, None),
        _numeric_problem=execution.problem,
    )
    rows = FreshRows(case.score, case.curvature, np.ones_like(case.score), False)
    score = case.canonical.T @ rows.b
    factored = Mock(wraps=joint_newton_check.block_factorized)
    absorbed = Mock(wraps=joint_newton_check.solve)
    if factor_state == "available":
        monkeypatch.setattr(joint_newton_check, "_workspace", _unexpected)
    elif factor_state == "refused":
        record = factor_record("ordinary", "refused", "unavailable")
        factored.return_value = record, None
    else:
        record = factor_record("ordinary", "factored", "")
        unusable = Mock()
        unusable.solve.return_value = np.full_like(score, np.nan)
        factored.return_value = record, unusable
    monkeypatch.setattr(joint_newton_check, "block_factorized", factored)
    monkeypatch.setattr(joint_newton_check, "solve", absorbed)

    checked = joint_newton_check.joint_check(
        point, execution.basis, rows, 1e-8,
        native=execution.native, score=score, layout=execution.layout,
    )

    factored.assert_called_once()
    if factor_state == "available":
        absorbed.assert_not_called()
        assert checked.factor is not None
    else:
        absorbed.assert_called_once()
        assert absorbed.call_args.kwargs["score"] is score
        assert absorbed.call_args.args[4] is rows.b
        assert absorbed.call_args.kwargs["max_sweeps"] == 24
        assert checked.factor is None
        assert [(w.name, w.status) for w in checked.work if w.counters is not None] == [
            ("Newton check factor", "refused"), ("Newton check absorption", "completed")
        ]
    assert checked.correction is not None
    change = case.canonical @ checked.correction
    _assert_direction(case, case.curvature, checked.correction, change)
    assert checked.equation.residual == pytest.approx(np.sqrt(np.mean(change**2)))
    assert checked.equation.residual > checked.equation.bound == 1e-8


def _decline_native_row(*_args: object, **_kwargs: object) -> None:
    """Keep the existing grouped-CG regression controls on their own backend."""


def _slightly_inaccurate_slopes(
    step: NativeStep,
    values: FloatArray,
    prepared: PreparedWeights,
    controls: (
        warm_joint_projection.ProjectionControls | warm_joint_projection.SlopeControls
    ),
    seed: AbsorptionState | None,
) -> tuple[AbsorptionResult | None, str]:
    result, refusal = _original_slopes(step, values, prepared, controls, seed)
    assert result is not None
    assert result.converged
    first, *later = result.state.coefficients
    shifted = first.copy()
    shifted[:, 0] += 0.5 * controls.tolerance
    state = replace(result.state, coefficients=(shifted, *later))
    residual = values - lift(state.coefficients, prepared.grouping)
    check = fresh_check(residual, prepared, Attempted())
    assert 0.4 * controls.tolerance <= check.maximum <= controls.tolerance
    return (
        replace(
            result,
            residual=residual,
            state=state,
            column_errors=check.column_errors,
            maximum=check.maximum,
        ),
        refusal,
    )


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("slopes", [0, 2])
@pytest.mark.parametrize("zero_curvature", [False, True], ids=["positive-C", "zero-C"])
def test_absorbed_step_matches_canonical_dense_system_without_factor_or_layout(
    monkeypatch: pytest.MonkeyPatch, blocks: int, slopes: int, zero_curvature: bool
) -> None:
    monkeypatch.setattr(JointLayout, "__init__", _unexpected)
    case = _case(blocks, slopes, zero_curvature=zero_curvature)
    monkeypatch.setattr(type(case.execution), "_assemble", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    solved, change, prepared = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=True,
    )
    _assert_direction(case, case.curvature, solved, change)
    assert prepared.grouping is case.execution.problem.grouping
    np.testing.assert_array_equal(prepared.weights, case.curvature)


@pytest.mark.parametrize("zero_curvature", [False, True], ids=["positive-C", "zero-C"])
def test_exactly_zero_kept_score_returns_zero_without_setup(
    monkeypatch: pytest.MonkeyPatch, zero_curvature: bool
) -> None:
    monkeypatch.setattr(JointLayout, "__init__", _unexpected)
    case = _case(3, 0, zero_curvature=zero_curvature)
    score = np.zeros_like(case.score)
    # Same FE cell, opposite scores on a positive-C and a possibly zero-C row.
    score[[0, 3]] = [1.0, -1.0]
    np.testing.assert_array_equal(
        case.indicators.T @ score, np.zeros(case.indicators.shape[1])
    )
    np.testing.assert_array_equal(
        case.canonical.T @ score, np.zeros(case.canonical.shape[1])
    )
    monkeypatch.setattr(NativeProjection, "solver", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)

    solved, change, prepared = case.execution.joint_step(
        case.curvature, score, tolerance=_TOLERANCE, max_sweeps=1, acceleration=True
    )

    np.testing.assert_array_equal(solved, np.zeros(case.canonical.shape[1]))
    np.testing.assert_array_equal(change, np.zeros_like(score))
    np.testing.assert_array_equal(prepared.weights, case.curvature)


def test_near_orthogonal_row_score_uses_the_grouped_normal_rhs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        joint_weighted_metric.GroupedJointAction, "_native_row", _decline_native_row
    )
    monkeypatch.setattr(JointLayout, "__init__", _unexpected)
    case = _case(2, 0, repeats=3)
    small = 2.0**-30
    triplet = np.array([1.0, 3.0, -4.0 + small])
    case = case._replace(
        curvature=np.ones_like(case.curvature),
        score=np.tile(triplet, case.curvature.size // 3),
    )
    for repeat in (1, 2):
        np.testing.assert_array_equal(case.canonical[::3], case.canonical[repeat::3])
    expected = small / 3
    assert small - 3 * expected == 0
    row_mean_roundoff = abs(float(np.sum(triplet - expected))) / 3
    scale = np.sqrt(case.canonical.T @ case.curvature)
    peak = np.max(np.abs((case.canonical.T @ case.score) / scale))
    jacobi_ceiling = min(_TOLERANCE, 512 * np.finfo(np.float64).eps) * peak
    largest_total = np.max(case.indicators.T @ case.curvature)
    assert row_mean_roundoff > jacobi_ceiling / (8 * np.sqrt(largest_total))

    monkeypatch.setattr(NativeProjection, "solver", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    solved, change, _ = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=True,
    )

    np.testing.assert_allclose(change, expected, rtol=512 * np.finfo(float).eps, atol=0)
    _assert_direction(case, case.curvature, solved, change)
    work = case.execution.last_absorbed_work
    assert work is not None
    assert work.dual.solves == 1
    assert work.dual.checks == 1


def test_zero_curvature_slope_rank_loss_reaches_the_existing_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 1, zero_curvature=True, slope_rank_loss=True)
    positive = case.curvature > 0
    design = case.canonical
    assert not design[positive, 0].any()
    assert np.all(case.indicators.T @ case.curvature > 0)
    assert np.linalg.matrix_rank(design[positive, 1:]) == design.shape[1] - 1
    assert np.linalg.matrix_rank(design) == design.shape[1]
    # The rank-deficient weighted system has a direction with exactly zero
    # residual. A passing score does not demonstrate a nonsingular direction.
    score = case.curvature

    def observed_fallback(
        self: ReducedExecution,
        prepared: PreparedWeights,
        *,
        complete: bool,
        **_: object,
    ) -> Never:
        assert complete
        np.testing.assert_array_equal(prepared.weights, case.curvature)
        raise FloatingPointError("controlled slope rank fallback")

    monkeypatch.setattr(ReducedExecution, "_joint_factor", observed_fallback)
    with pytest.raises(FloatingPointError, match="controlled slope rank fallback"):
        case.execution.joint_step(
            case.curvature,
            score,
            tolerance=_TOLERANCE,
            max_sweeps=24,
            acceleration=True,
        )


def test_joint_step_reuses_native_design_but_rebuilds_each_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 2)
    steps: list[NativeStep] = []
    setups: list[tuple[within.Design | None, FloatArray, within.Solver]] = []
    start, solver = NativeStep.__init__, NativeProjection.solver
    constructor = Mock(wraps=within.Solver)

    def observed_start(
        self: NativeStep, projection: NativeProjection, weights: FloatArray
    ) -> None:
        start(self, projection, weights)
        steps.append(self)

    def observed_solver(self: NativeProjection, weights: FloatArray) -> within.Solver:
        result = solver(self, weights)
        setups.append((self._design, weights, result))
        return result

    monkeypatch.setattr(NativeStep, "__init__", observed_start)
    monkeypatch.setattr(NativeProjection, "solver", observed_solver)
    monkeypatch.setattr(within, "Solver", constructor)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    prepared = []
    # This changes replicate weights within each design cell, not just the scale.
    for curvature in (case.curvature, 9.0 - case.curvature):
        solved, change, record = case.execution.joint_step(
            curvature,
            case.score,
            tolerance=_TOLERANCE,
            max_sweeps=24,
            acceleration=True,
        )
        prepared.append(record)
        _assert_direction(case, curvature, solved, change)

    assert len(steps) == len(setups) == 2
    assert steps[0] is not steps[1]
    assert steps[0].projection is steps[1].projection
    assert setups[0][0] is not None
    assert setups[0][0] is setups[1][0]
    assert setups[0][2] is not setups[1][2]
    assert prepared[0].weights is not prepared[1].weights
    diagonal = within.PreconditionerConfig.Diagonal
    for step, (_, weights, built), record, call in zip(
        steps, setups, prepared, constructor.call_args_list, strict=True
    ):
        assert weights is step.weights is record.weights
        config = (
            call.args[2] if len(call.args) > 2 else call.kwargs.get("preconditioner")
        )
        assert isinstance(config, diagonal)
        preconditioner = built.preconditioner
        if preconditioner is not None:
            assert isinstance(preconditioner.config, diagonal)
        assert built.has_escalated is False


def _assert_dual_work(point: joint_absorbed_step._JointMetric, count: int) -> None:
    work = point.dual.work()
    assert work.solves == work.checks == count
    assert 0 < work.sweeps <= point.dual.max_sweeps


type _BoundCheck = tuple[
    joint_absorbed_step._JacobiBound, float, float, bool, FloatArray | None
]
type _Action = tuple[joint_absorbed_step._JointMetric, FloatArray, FloatArray]


def _assert_fixed_bound(
    original_normal: FloatArray,
    canonical: FloatArray,
    curvature: FloatArray,
    checks: list[_BoundCheck],
) -> None:
    expected_peak = np.max(
        np.abs(original_normal / np.sqrt((canonical * canonical).T @ curvature))
    )
    ceiling = min(_TOLERANCE, 512 * np.finfo(np.float64).eps) * expected_peak
    assert all(
        found is checks[0][0] and peak == expected_peak and limit == ceiling
        for found, peak, limit, _, _ in checks
    )


def _assert_accumulated_corrections(
    actions: list[_Action], checks: list[_BoundCheck], solved: FloatArray
) -> None:
    assert 2 <= len(actions) == len(checks) <= 4
    point, original_normal, _ = actions[0]
    for (reused, correction, _), (_, _, _, accepted, fresh) in zip(
        actions[1:], checks[:-1], strict=True
    ):
        assert reused is point
        assert not accepted
        assert fresh is not None
        assert correction is fresh
        assert correction.shape == original_normal.shape
        assert 0 < np.max(np.abs(correction)) < 1e-6 * np.max(np.abs(original_normal))
    assert checks[-1][3]
    assert checks[-1][4] is None
    accumulated = np.zeros_like(solved)
    for _, _, increment in actions:
        accumulated += increment
    np.testing.assert_array_equal(solved, accumulated)


def test_refinement_reuses_the_checked_point_and_corrects_a_mean_passing_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        joint_weighted_metric.GroupedJointAction, "_native_row", _decline_native_row
    )
    case = _case(3, 2)
    case = case._replace(score=case.curvature * (2.0 + case.canonical[:, 0]))
    action_calls: list[_Action] = []
    initial_action, action = (
        joint_absorbed_step._JointMetric.initial_action,
        joint_absorbed_step._JointMetric.action,
    )
    solver_setups = Mock(wraps=NativeProjection.solver)
    slope_offer = Mock(wraps=_slightly_inaccurate_slopes)
    slope_factor = Mock(wraps=joint_weighted_metric.SlopeFactor)
    coordinates = Mock(wraps=case.execution.coordinates)
    moments = Mock(wraps=joint_absorbed_step.moment)
    bound_check = joint_absorbed_step._JacobiBound.check
    checks: list[_BoundCheck] = []

    def observed_initial(
        self: joint_absorbed_step._JointMetric, normal: FloatArray, b: FloatArray
    ) -> FloatArray:
        assert b is case.score
        increment = initial_action(self, normal, b)
        action_calls.append((self, normal, increment))
        return increment

    def observed_action(
        self: joint_absorbed_step._JointMetric,
        normal: FloatArray,
        *,
        row_score: FloatArray | None = None,
    ) -> FloatArray:
        increment = action(self, normal, row_score=row_score)
        action_calls.append((self, normal, increment))
        return increment

    def observed_solver(self: NativeProjection, weights: FloatArray) -> within.Solver:
        return cast("within.Solver", solver_setups(self, weights))

    def observed_check(
        self: joint_absorbed_step._JacobiBound, change: FloatArray
    ) -> tuple[bool, FloatArray | None]:
        if not checks:
            coordinates.assert_not_called()
        accepted, fresh = bound_check(self, change)
        checks.append((self, self.peak, self.ceiling, accepted, fresh))
        return accepted, fresh

    monkeypatch.setattr(joint_absorbed_step, "_slopes", slope_offer)
    monkeypatch.setattr(
        joint_absorbed_step._JointMetric, "initial_action", observed_initial
    )
    monkeypatch.setattr(joint_absorbed_step._JointMetric, "action", observed_action)
    monkeypatch.setattr(case.execution, "coordinates", coordinates)
    monkeypatch.setattr(NativeProjection, "solver", observed_solver)
    monkeypatch.setattr(joint_weighted_metric, "SlopeFactor", slope_factor)
    monkeypatch.setattr(joint_absorbed_step, "moment", moments)
    monkeypatch.setattr(joint_absorbed_step._JacobiBound, "check", observed_check)
    monkeypatch.setattr(JointLayout, "__init__", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    solved, change, prepared = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=True,
    )

    for producer in (slope_offer, solver_setups, slope_factor):
        producer.assert_called_once()
    assert solver_setups.call_args.args[1] is prepared.weights
    _assert_accumulated_corrections(action_calls, checks, solved)
    point, original_normal, _ = action_calls[0]
    assert point.dual.prepared is prepared
    assert point.step.weights is prepared.weights
    assert original_normal is checks[0][0].normal
    np.testing.assert_array_equal(original_normal, case.canonical.T @ case.score)
    assert coordinates.call_count == case.execution.problem.n_slopes
    assert all(
        call.args[0] is case.execution.basis for call in coordinates.call_args_list
    )
    _assert_fixed_bound(original_normal, case.canonical, case.curvature, checks)
    assert (
        sum(np.array_equal(call.args[1], case.score) for call in moments.call_args_list)
        == 1
    )
    _assert_dual_work(point, len(action_calls))
    _assert_direction(case, case.curvature, solved, change)


def test_disabled_acceleration_respects_forward_budget_before_base_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2, 2)
    factor = ReducedExecution._joint_factor
    calls: list[PreparedWeights] = []

    def observed_factor(
        self: ReducedExecution,
        prepared: PreparedWeights,
        *,
        complete: bool = False,
        raw: CompactMatrix | None = None,
    ) -> JointFactor | None:
        work = self.last_absorbed_work
        assert work is not None
        assert work.dual.method == "forward"
        assert work.dual.sweeps == 24
        assert work.dual.visits == 48
        calls.append(prepared)
        return factor(self, prepared, complete=complete, raw=raw)

    monkeypatch.setattr(joint_weighted_metric, "_cg", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", observed_factor)
    solved, change, prepared = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=False,
    )
    assert calls == [prepared]
    _assert_direction(case, case.curvature, solved, change)


def test_failed_original_check_falls_back_on_the_same_prepared_weights_and_rhs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 2, zero_curvature=True)
    preparations: list[PreparedWeights] = []
    stages: list[str] = []
    from_checked = absorb_numeric._from_checked_weights
    check = ReducedExecution._check_joint_levels
    factor = ReducedExecution._joint_factor
    direct = ReducedExecution._direct_step

    def observed_preparation(
        grouping: Grouping, owned: FloatArray, totals: tuple[FloatArray, ...]
    ) -> PreparedWeights:
        result = from_checked(grouping, owned, totals)
        preparations.append(result)
        return result

    def reject_first_checked_offer(
        self: ReducedExecution,
        solved: FloatArray,
        prepared: PreparedWeights,
        b: FloatArray,
        *,
        tolerance: float,
    ) -> None:
        assert prepared is preparations[0]
        assert b is case.score
        check(self, solved, prepared, b, tolerance=tolerance)
        if not stages:
            stages.append("absorbed check")
            raise FloatingPointError("controlled refusal of the absorbed offer")
        stages.append("direct check")

    def observed_factor(
        self: ReducedExecution,
        prepared: PreparedWeights,
        *,
        complete: bool = False,
        raw: CompactMatrix | None = None,
    ) -> JointFactor | None:
        assert prepared is preparations[0]
        stages.append("factor setup")
        return factor(self, prepared, complete=complete, raw=raw)

    def observed_direct(
        self: ReducedExecution, current: JointFactor, b: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        assert current.prepared is preparations[0]
        assert b is case.score
        stages.append("factor action")
        return direct(self, current, b)

    monkeypatch.setattr(absorb_numeric, "_from_checked_weights", observed_preparation)
    monkeypatch.setattr(profiled, "_from_checked_weights", observed_preparation)
    monkeypatch.setattr(
        ReducedExecution, "_check_joint_levels", reject_first_checked_offer
    )
    monkeypatch.setattr(ReducedExecution, "_joint_factor", observed_factor)
    monkeypatch.setattr(ReducedExecution, "_direct_step", observed_direct)
    solved, change, prepared = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=True,
    )

    assert preparations == [prepared]
    assert stages == ["absorbed check", "factor setup", "factor action", "direct check"]
    _assert_direction(case, case.curvature, solved, change)


def _reference_range_case(slopes: int = 2) -> _Case:
    case = _case(3, slopes)
    basis = case.execution.basis
    block = basis.grouping.blocks[-1]
    reference = int(np.flatnonzero(basis.positions[-1] < 0)[0])
    curvature = np.ones_like(case.curvature)
    curvature[block.codes == reference] = 2.0**-300
    return case._replace(curvature=curvature)


def test_reference_level_range_failure_declines_before_native_or_dual_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The observed 100k Gamma point had tiny curvature only at an omitted
    # reference, hidden by its ordinary kept diagonals. Keep that geometry here.
    case = _reference_range_case()
    prepared = profiled._prepare_curvature(case.execution.problem, case.curvature)
    for positions, totals in zip(
        case.execution.basis.positions, prepared.totals, strict=True
    ):
        assert np.min(totals[positions >= 0]) >= 1
    monkeypatch.setattr(joint_absorbed_step, "_JointMetric", _unexpected)
    offered = joint_absorbed_step.solve(
        case.execution.native,
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        case.score,
        tolerance=1e-4,
        max_sweeps=20_000,
        acceleration=True,
        forcing=0.016,
    )
    assert offered.step is None
    assert "curvature range" in offered.reason
    assert offered.work is not None
    assert offered.work.native.setups == 0
    assert offered.work.dual.iterations == offered.work.dual.sweeps == 0


def test_zero_grouped_rhs_still_passes_before_the_range_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _reference_range_case(slopes=0)
    prepared = profiled._prepare_curvature(case.execution.problem, case.curvature)
    right = np.tile([1.0, -1.0, 0.0, 0.0], case.curvature.size // 4)
    np.testing.assert_array_equal(case.canonical.T @ right, 0)
    monkeypatch.setattr(joint_absorbed_step, "_JointMetric", _unexpected)
    offered = joint_absorbed_step.solve(
        case.execution.native,
        case.execution.problem.design,
        case.execution.basis,
        prepared,
        right,
        tolerance=_TOLERANCE,
        max_sweeps=1,
        acceleration=True,
    )
    assert offered.step is not None
    np.testing.assert_array_equal(offered.step.solved, 0)
    np.testing.assert_array_equal(offered.step.change, 0)


def test_range_decline_uses_the_existing_factor_with_the_same_prepared_rhs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 2)
    factor, direct = ReducedExecution._joint_factor, ReducedExecution._direct_step
    prepared_calls: list[PreparedWeights] = []

    def observed_factor(
        self: ReducedExecution,
        prepared: PreparedWeights,
        *,
        complete: bool = False,
        raw: CompactMatrix | None = None,
    ) -> JointFactor | None:
        prepared_calls.append(prepared)
        assert "curvature range" in self.last_absorbed_reason
        return factor(self, prepared, complete=complete, raw=raw)

    def observed_direct(
        self: ReducedExecution, current: JointFactor, b: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        assert b is case.score
        assert current.prepared is prepared_calls[0]
        return direct(self, current, b)

    monkeypatch.setattr(joint_absorbed_step, "safe_curvature_range", lambda _c: False)
    monkeypatch.setattr(joint_absorbed_step, "_JointMetric", _unexpected)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", observed_factor)
    monkeypatch.setattr(ReducedExecution, "_direct_step", observed_direct)
    solved, change, prepared = case.execution.joint_step(
        case.curvature,
        case.score,
        tolerance=_TOLERANCE,
        max_sweeps=24,
        acceleration=True,
    )
    assert prepared_calls == [prepared]
    assert case.execution.last_absorbed_state is None
    _assert_direction(case, case.curvature, solved, change)
