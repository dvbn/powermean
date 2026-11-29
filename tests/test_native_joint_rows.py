"""Native row proposals keep the original grouped equation and fallback budget."""

from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest
import within

from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.certificate_basis import CertificateBasis, certificate_basis
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve import joint_absorbed_step as joint
from powermean.solve import joint_weighted_metric as weighted
from powermean.solve.joint_weighted_metric import (
    GroupedJointAction,
    WeightedJointMetric,
)
from powermean.solve.warm_joint_native import NativeBatch, NativeProjection
from powermean.systems.profiled import ProfiledProblem

_BUDGET = 256


class _Case(NamedTuple):
    grouping: Grouping
    basis: CertificateBasis
    design: FloatArray
    indicators: FloatArray
    canonical: FloatArray
    curvature: FloatArray


def _case(blocks: int, slopes: int, *, zeros: bool = False) -> _Case:
    labels = np.asarray(
        [
            cell
            for cell in product(range(3), range(4), range(4), range(4))
            if cell[1] // 2 == cell[2] // 2
        ]
    )
    grouping = encode_blocks(tuple(labels[:, slot] for slot in range(blocks)))
    basis = certificate_basis(grouping)
    design = np.random.default_rng(901).integers(-12, 13, (labels.shape[0], slopes)) / 8
    indicators = np.column_stack(
        [np.eye(block.n_levels)[block.codes] for block in grouping.blocks]
    )
    kept = np.empty((grouping.n_rows, basis.n_kept))
    for block, positions in zip(grouping.blocks, basis.positions, strict=True):
        active = positions >= 0
        kept[:, positions[active]] = block.codes[:, None] == np.flatnonzero(active)
    curvature = np.array([1.0, 2.0, 4.0, 8.0])[labels[:, -1]]
    if zeros:
        curvature[labels[:, -1] == 3] = 0
    return _Case(
        grouping, basis, design, indicators, np.column_stack((design, kept)), curvature
    )


def _metric(
    case: _Case,
    *,
    native: NativeProjection | None = None,
    curvature: FloatArray | None = None,
    native_x: bool = False,
) -> WeightedJointMetric:
    prepared = prepare_weights(
        case.grouping, case.curvature if curvature is None else curvature
    )
    if native is None:
        native = NativeProjection(
            case.grouping, tuple(f"x{j}" for j in range(case.design.shape[1]))
        )
    metric = WeightedJointMetric(native, case.design, prepared)
    if case.design.shape[1]:
        if native_x:
            batch = metric.native_batch(
                case.design, tolerance=1e-13, limit=_BUDGET, role="slopes"
            )
            assert batch is not None
            assert all(batch.converged)
            effects = batch.coefficients
            fitted = np.zeros_like(case.design)
            for block, values in zip(case.grouping.blocks, effects, strict=True):
                fitted += values[block.codes]
            residual = case.design - fitted
            np.testing.assert_allclose(
                case.indicators.T @ (prepared.weights[:, None] * residual),
                0,
                rtol=0,
                atol=2e-10,
            )
        else:
            root = np.sqrt(prepared.weights)[:, None]
            coefficients = np.linalg.lstsq(
                root * case.indicators, root * case.design, rcond=None
            )[0]
            effects_list = []
            first = 0
            for block in case.grouping.blocks:
                effects_list.append(coefficients[first : first + block.n_levels])
                first += block.n_levels
            effects = tuple(effects_list)
            residual = case.design - case.indicators @ coefficients
        metric.bind_slopes(residual, effects)
    return metric


def _action(
    case: _Case,
    metric: WeightedJointMetric,
    *,
    acceleration: bool = True,
) -> GroupedJointAction:
    scale = np.sqrt(
        case.canonical[:, case.design.shape[1] :].T @ metric.prepared.weights
    )
    return GroupedJointAction(
        metric,
        case.basis,
        scale,
        tolerance=1e-10,
        max_sweeps=_BUDGET,
        acceleration=acceleration,
    )


def _score(case: _Case, weights: FloatArray) -> FloatArray:
    theta = (np.arange(case.canonical.shape[1]) - 2.0) / 8
    score = weights * (case.canonical @ theta)
    score[weights == 0] -= 1.0
    return score


def _assert_solution(
    case: _Case,
    metric: WeightedJointMetric,
    normal: FloatArray,
    found: FloatArray,
) -> None:
    matrix = case.canonical.T @ (metric.prepared.weights[:, None] * case.canonical)
    expected = np.linalg.solve(matrix, normal)
    np.testing.assert_allclose(found, expected, rtol=2e-10, atol=2e-9)
    np.testing.assert_allclose(matrix @ found, normal, rtol=2e-10, atol=2e-9)


def _unexpected(*_args: object, **_kwargs: object) -> None:
    pytest.fail("a native proposal reached a forbidden backend")


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("slopes", [0, 2])
@pytest.mark.parametrize("zeros", [False, True])
def test_initial_positive_and_zero_curvature_actions_match_original_dense_rhs(
    blocks: int,
    slopes: int,
    zeros: bool,
) -> None:
    case = _case(blocks, slopes, zeros=zeros)
    metric = _metric(case)
    action = _action(case, metric)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    found = action.initial_action(normal, score)
    _assert_solution(case, metric, normal, found)
    native = metric.step.work()
    if zeros:
        assert np.any(score[case.curvature == 0] < 0)
        lost = np.where(case.curvature > 0, score, 0)
        assert np.max(np.abs(normal - case.canonical.T @ lost)) >= 1
        assert native.setups == 0
        assert not native.calls
        assert action.dual.native_offers == action.dual.native_accepts == 0
    else:
        assert native.setups == 1
        assert any(call.role == "joint FE RHS" for call in native.calls)
        assert action.dual.native_offers == 1


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("slopes", [0, 2])
def test_real_native_acceptance_needs_no_grouped_cg(
    monkeypatch: pytest.MonkeyPatch,
    blocks: int,
    slopes: int,
) -> None:
    case = _case(blocks, slopes)
    metric = _metric(case)
    action = _action(case, metric)
    monkeypatch.setattr(weighted, "_cg", _unexpected)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    found = action.initial_action(normal, score)
    _assert_solution(case, metric, normal, found)
    work = metric.step.work()
    assert len(work.calls) == 1
    assert work.calls[0].converged == (True,)
    assert work.calls[0].limit == _BUDGET
    assert work.calls[0].tolerance == min(
        action.dual.tolerance, 32 * np.finfo(float).eps
    )
    assert action.dual.solves == 0
    assert action.dual.sweeps == action.dual.iterations == 0
    assert action.dual.checks == 1
    assert action.dual.native_offers == action.dual.native_accepts == 1
    assert action.dual.work().method == "native_lsmr"


def test_admitted_numeric_detached_group_headers_keep_the_sample_basis_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _case(3, 2)
    rows = source.grouping.n_rows
    fit = NumericFit.from_owned_parts(
        NumericParts(
            response=np.ones(rows),
            design=source.design,
            offset=np.zeros(rows),
            weights=np.ones(rows),
            positions=source.grouping.positions,
            active=np.arange(source.design.shape[1], dtype=np.intp),
            scale=np.ones(source.design.shape[1]),
            grouping=source.grouping,
            columns=("x0", "x1"),
            omega=1.0,
            frequency=False,
        )
    )
    problem = ProfiledProblem._from_numeric(fit, PowerVariance(1.5))
    assert problem.grouping is not source.basis.grouping
    for original, detached in zip(
        source.grouping.blocks, problem.grouping.blocks, strict=True
    ):
        assert original is not detached
        assert original.codes is not detached.codes
        np.testing.assert_array_equal(original.codes, detached.codes)
    case = source._replace(grouping=problem.grouping, design=problem.design)
    native = NativeProjection(problem.grouping, problem.columns)
    metric = _metric(case, native=native)
    action = _action(case, metric)
    assert action.dual.basis is source.basis
    assert action.dual.prepared.grouping is problem.grouping
    monkeypatch.setattr(weighted, "_cg", _unexpected)
    score = _score(source, metric.prepared.weights)
    normal = source.canonical.T @ score
    found = action.initial_action(normal, score)
    _assert_solution(source, metric, normal, found)
    assert action.dual.native_offers == action.dual.native_accepts == 1
    assert action.dual.solves == 0
    assert metric.step.work().calls[0].converged == (True,)


def test_wrong_row_hint_is_rejected_against_original_grouped_normal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2, 0)
    metric = _metric(case)
    action = _action(case, metric)
    normal = case.canonical.T @ _score(case, metric.prepared.weights)
    cg = Mock(wraps=weighted._cg)
    passing = Mock(wraps=action.dual.passing)
    monkeypatch.setattr(weighted, "_cg", cg)
    monkeypatch.setattr(action.dual, "passing", passing)
    found = action.action(normal, row_score=np.zeros(case.grouping.n_rows))
    _assert_solution(case, metric, normal, found)
    cg.assert_called_once()
    assert passing.call_count == 2
    np.testing.assert_array_equal(
        passing.call_args_list[0].args[0], np.zeros_like(normal)
    )
    np.testing.assert_array_equal(
        passing.call_args_list[0].args[1], normal / action.dual.scale
    )
    assert metric.step.work().calls[0].converged == (True,)
    assert action.dual.native_offers == 1
    assert action.dual.native_accepts == 0
    assert action.dual.work().method == "cg_sgs"


@pytest.mark.parametrize("failure", ["flags", "exception", "check"])
def test_failed_native_offer_preserves_original_cg_preparation_and_allowance(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    case = _case(2, 0)
    metric = _metric(case)
    action = _action(case, metric)
    original = weighted._cg
    seen: list[tuple[int, int, object]] = []

    def cg(*args: Any, **kwargs: Any):
        seen.append((action.dual.sweeps, kwargs["maxiter"], action.dual.prepared))
        return original(*args, **kwargs)

    zeros = tuple(np.zeros((b.n_levels, 1)) for b in case.grouping.blocks)
    if failure == "exception":
        proposal = Mock(side_effect=RuntimeError("controlled native failure"))
    else:
        proposal = Mock(return_value=NativeBatch(zeros, (1,), (failure != "flags",)))
    monkeypatch.setattr(metric, "native_batch", proposal)
    monkeypatch.setattr(weighted, "_cg", cg)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    found = action.initial_action(normal, score)
    _assert_solution(case, metric, normal, found)
    proposal.assert_called_once()
    assert seen == [(0, _BUDGET // action.dual.symmetric_cost, metric.prepared)]
    assert action.dual.solves == 1
    assert 0 < action.dual.sweeps <= _BUDGET
    assert action.dual.native_offers == 1
    assert action.dual.native_accepts == 0


def test_disabled_acceleration_keeps_the_original_forward_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2, 0)
    metric = _metric(case)
    action = _action(case, metric, acceleration=False)
    monkeypatch.setattr(metric, "native_batch", _unexpected)
    monkeypatch.setattr(weighted, "_cg", _unexpected)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    found = action.initial_action(normal, score)
    _assert_solution(case, metric, normal, found)
    assert action.dual.work().method == "forward"
    assert 0 < action.dual.sweeps <= _BUDGET
    assert action.dual.native_offers == action.dual.native_accepts == 0


def test_bare_arbitrary_normal_has_no_native_row_preimage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 2)
    metric = _metric(case)
    action = _action(case, metric)
    monkeypatch.setattr(metric, "native_batch", _unexpected)
    normal = np.linspace(-1.0, 2.0, case.canonical.shape[1])
    found = action.action(normal)
    _assert_solution(case, metric, normal, found)
    assert action.dual.solves == 1
    assert action.dual.native_offers == action.dual.native_accepts == 0


def test_corrective_hint_preparation_failure_continues_original_cg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2, 2)
    metric = _metric(case)
    action = _action(case, metric)
    moment = action.dual.fe_moment
    calls = 0

    def fail_once(values: FloatArray) -> FloatArray:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise FloatingPointError("controlled optional hint product failure")
        return moment(values)

    monkeypatch.setattr(action.dual, "fe_moment", fail_once)
    monkeypatch.setattr(metric, "native_batch", _unexpected)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    found = action.action(normal, row_score=score)
    _assert_solution(case, metric, normal, found)
    assert calls > 1
    assert action.dual.solves == 1
    assert 0 < action.dual.sweeps <= _BUDGET
    assert action.dual.native_offers == action.dual.native_accepts == 0


@pytest.mark.parametrize("acceleration", [False, True])
def test_optional_p0_working_row_failure_cannot_defeat_grouped_solve(
    monkeypatch: pytest.MonkeyPatch,
    acceleration: bool,
) -> None:
    case = _case(2, 0)
    metric = _metric(case)
    action = _action(case, metric, acceleration=acceleration)
    score = _score(case, metric.prepared.weights)
    normal = case.canonical.T @ score
    divide = weighted.checked_quotient
    failures = []

    def unavailable(values, denominator, *args, **kwargs):
        if values is score and denominator is metric.prepared.weights:
            failures.append(values)
            raise MemoryError("controlled optional working-row allocation")
        return divide(values, denominator, *args, **kwargs)

    monkeypatch.setattr(weighted, "checked_quotient", unavailable)
    if not acceleration:
        monkeypatch.setattr(metric, "native_batch", _unexpected)
    found = action.initial_action(normal, score)
    _assert_solution(case, metric, normal, found)
    assert len(failures) == int(acceleration)
    assert action.dual.solves == 1
    assert not metric.step.work().calls
    assert action.dual.native_offers == action.dual.native_accepts == 0


def test_outer_row_hint_memory_failure_drops_only_the_optional_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2, 2)
    metric = _metric(case)
    score = _score(case, metric.prepared.weights)
    initial = joint._JointMetric.initial_action
    action = joint._JointMetric.action
    difference = joint.checked_difference
    hints = []

    def perturb(self, normal, b):
        result = initial(self, normal, b).copy()
        result[case.design.shape[1]] += 1e-3
        return result

    def fail_hint(left, right, *args, **kwargs):
        if left is score:
            raise MemoryError("controlled optional row-hint allocation")
        return difference(left, right, *args, **kwargs)

    def record_hint(self, normal, *, row_score=None):
        hints.append(row_score)
        return action(self, normal, row_score=row_score)

    monkeypatch.setattr(joint._JointMetric, "initial_action", perturb)
    monkeypatch.setattr(joint._JointMetric, "action", record_hint)
    monkeypatch.setattr(joint, "checked_difference", fail_hint)
    offered = joint.solve(
        metric.step.projection,
        case.design,
        case.basis,
        metric.prepared,
        score,
        tolerance=1e-10,
        max_sweeps=_BUDGET,
        acceleration=True,
        forcing=0.1,
    )
    assert offered.step is not None
    assert hints
    assert all(hint is None for hint in hints)
    _assert_solution(case, metric, case.canonical.T @ score, offered.step.solved)


def test_one_current_native_solver_serves_x_and_rhs_with_nonuniform_weight_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 2)
    native = NativeProjection(case.grouping, ("x0", "x1"))
    design = Mock(wraps=within.Design)
    solver = Mock(wraps=within.Solver)
    monkeypatch.setattr(within, "Design", design)
    monkeypatch.setattr(within, "Solver", solver)
    score = _score(case, case.curvature)
    curvatures = (
        case.curvature,
        case.curvature * (0.8 + 0.1 * (np.arange(case.grouping.n_rows) % 5)),
    )
    metrics = []
    for curvature in curvatures:
        metric = _metric(case, native=native, curvature=curvature, native_x=True)
        action = _action(case, metric)
        normal = case.canonical.T @ score
        found = action.initial_action(normal, score)
        _assert_solution(case, metric, normal, found)
        work = metric.step.work()
        assert work.setups == 1
        assert [call.role for call in work.calls] == ["slopes", "joint FE RHS"]
        assert solver.call_args.args[0] is native._design
        assert solver.call_args.args[1] is metric.prepared.weights
        metrics.append(metric)
    design.assert_called_once()
    assert solver.call_count == 2
    assert metrics[0].step.solver() is not metrics[1].step.solver()
    assert metrics[0].prepared.weights is not metrics[1].prepared.weights
