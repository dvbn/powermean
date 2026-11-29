"""Independent grouped-normal oracles and per-query work of the shared action."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest

from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.certificate_basis import CertificateBasis, certificate_basis
from powermean.fe.certificate_coordinates import coordinates
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray
from powermean.solve import joint_weighted_metric as weighted
from powermean.solve.joint_weighted_metric import (
    GroupedJointAction,
    WeightedJointMetric,
)
from powermean.solve.warm_joint_native import NativeProjection


class _Case(NamedTuple):
    grouping: Grouping
    basis: CertificateBasis
    design: FloatArray
    indicators: FloatArray
    canonical: FloatArray
    curvature: FloatArray


def _case(blocks: int, slopes: int = 2, *, zero_curvature: bool = False) -> _Case:
    # The third block has a real dependency beyond component references.
    labels = np.array(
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
    kept = np.empty((labels.shape[0], basis.n_kept))
    for block, positions in zip(grouping.blocks, basis.positions, strict=True):
        active = positions >= 0
        kept[:, positions[active]] = block.codes[:, None] == np.flatnonzero(active)
    curvature = np.array([1.0, 2.0, 4.0, 8.0])[labels[:, -1]]
    if zero_curvature:
        curvature[labels[:, -1] == 3] = 0
    return _Case(
        grouping, basis, design, indicators, np.column_stack((design, kept)), curvature
    )


def _metric(case: _Case, *, multiplier: float = 1.0) -> WeightedJointMetric:
    prepared = prepare_weights(case.grouping, multiplier * case.curvature)
    metric = WeightedJointMetric(
        NativeProjection(
            case.grouping, tuple(f"x{j}" for j in range(case.design.shape[1]))
        ),
        case.design,
        prepared,
    )
    if case.design.shape[1]:
        # Give the action an independently computed FE projection, so its generic
        # normal solve is tested separately from any native/MAP stopping policy.
        root = np.sqrt(prepared.weights)[:, None]
        coefficients = np.linalg.lstsq(
            root * case.indicators, root * case.design, rcond=None
        )[0]
        effects = []
        first = 0
        for block in case.grouping.blocks:
            effects.append(coefficients[first : first + block.n_levels])
            first += block.n_levels
        residual = case.design - case.indicators @ coefficients
        metric.bind_slopes(residual, effects)
    return metric


def _action(
    case: _Case,
    metric: WeightedJointMetric,
    *,
    max_sweeps: int = 256,
    acceleration: bool = True,
    convert: Callable[[CertificateBasis, tuple[FloatArray, ...]], FloatArray]
    | None = None,
) -> GroupedJointAction:
    k = case.design.shape[1]
    scale = np.sqrt(case.canonical[:, k:].T @ metric.prepared.weights)
    return GroupedJointAction(
        metric,
        case.basis,
        scale,
        tolerance=1e-10,
        max_sweeps=max_sweeps,
        acceleration=acceleration,
        coordinate_map=convert,
    )


def _hessian(case: _Case, metric: WeightedJointMetric) -> FloatArray:
    return case.canonical.T @ (metric.prepared.weights[:, None] * case.canonical)


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("slopes", [0, 2])
@pytest.mark.parametrize("zero_curvature", [False, True])
def test_arbitrary_grouped_right_sides_match_independent_full_dense_system(
    blocks: int, slopes: int, zero_curvature: bool
) -> None:
    case = _case(blocks, slopes, zero_curvature=zero_curvature)
    metric = _metric(case)
    action = _action(case, metric)
    hessian = _hessian(case, metric)
    dimension = hessian.shape[0]
    right_sides = (
        np.linspace(-1.0, 2.0, dimension),
        np.eye(dimension)[0],
        np.eye(dimension)[-1],
    )
    previous_sweeps = 0
    for normal in right_sides:
        saved = normal.copy()
        action.begin_query()
        found = action.action(normal)
        expected = np.linalg.solve(hessian, normal)
        np.testing.assert_allclose(found, expected, rtol=2e-11, atol=2e-10)
        np.testing.assert_allclose(hessian @ found, normal, rtol=0, atol=2e-10)
        np.testing.assert_array_equal(normal, saved)
        assert previous_sweeps <= action.dual.sweeps
        assert action.dual.sweeps - previous_sweeps <= action.dual.max_sweeps
        previous_sweeps = action.dual.sweeps


@pytest.mark.parametrize("blocks", [2, 3])
def test_initial_row_action_preserves_a_negative_score_on_a_zero_curvature_row(
    blocks: int,
) -> None:
    case = _case(blocks, zero_curvature=True)
    metric = _metric(case)
    convert = Mock(side_effect=AssertionError("initial row action mapped X"))
    action = _action(case, metric, convert=convert)
    score = np.zeros(case.grouping.n_rows)
    row = np.flatnonzero(case.curvature == 0)[0]
    score[row] = -7.0
    normal = case.canonical.T @ score
    assert np.max(np.abs(normal)) >= 7
    action.begin_query()
    found = action.initial_action(normal, score)
    expected = np.linalg.solve(_hessian(case, metric), normal)
    np.testing.assert_allclose(found, expected, rtol=2e-11, atol=2e-10)
    np.testing.assert_allclose(
        _hessian(case, metric) @ found, normal, rtol=0, atol=2e-10
    )
    convert.assert_not_called()
    assert action.x_coefficients is None
    assert action.dual.solves == 1
    # Erasing only this zero-C row would erase the entire original equation.
    np.testing.assert_array_equal(
        case.canonical.T @ np.where(case.curvature > 0, score, 0), np.zeros_like(normal)
    )


def test_lazy_coordinates_and_one_budget_are_shared_across_rhs_corrections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3)
    metric = _metric(case)
    convert = Mock(wraps=coordinates)
    action = _action(case, metric, convert=convert)
    # This test qualifies the generic grouped fallback. Native row proposals
    # and their canonical RHS conversion have separate direct-oracle tests.
    monkeypatch.setattr(action, "_native_rows", False)
    score = np.arange(case.grouping.n_rows, dtype=float) / 8 - 3
    normal = case.canonical.T @ score
    action.begin_query()
    initial_stop = action.dual._sweep_stop
    first = action.initial_action(normal, score)
    convert.assert_not_called()
    before = action.dual.work()
    assert before.sweeps > 0
    assert action.x_coefficients is None

    correction = normal / 100
    increment = action.action(correction)
    mapped = action.x_coefficients
    assert mapped is not None
    assert action.dual._sweep_stop == initial_stop
    assert before.sweeps < action.dual.sweeps <= initial_stop
    assert convert.call_count == case.design.shape[1]
    np.testing.assert_allclose(
        _hessian(case, metric) @ (first + increment),
        normal + correction,
        rtol=0,
        atol=2e-9,
    )

    spent = action.dual.work()
    action.begin_query()
    assert action.dual.work() == spent
    assert action.dual._sweep_stop == spent.sweeps + action.dual.max_sweeps
    next_rhs = np.linspace(0.5, 2.0, normal.size)
    next_action = action.action(next_rhs)
    assert action.x_coefficients is mapped
    assert convert.call_count == case.design.shape[1]
    assert action.dual.solves == 3
    assert spent.sweeps < action.dual.sweeps
    np.testing.assert_allclose(
        _hessian(case, metric) @ next_action, next_rhs, rtol=0, atol=2e-10
    )


def test_a_query_cannot_replenish_its_walk_budget_and_new_query_keeps_work() -> None:
    case = _case(2, 0)
    action = _action(case, _metric(case), max_sweeps=1, acceleration=False)
    dual = action.dual
    right = np.linspace(-2.0, 3.0, case.basis.n_kept)
    dual.begin_query()
    alpha = dual.walk(right, np.zeros_like(right), dual.forward, 1, cold=True)
    spent = dual.work()
    assert spent.sweeps == 1
    assert spent.visits == len(case.grouping.blocks)
    with pytest.raises(FloatingPointError, match="sweep budget"):
        dual.walk(right, alpha, dual.forward, 1)
    assert dual.work() == spent
    dual.begin_query()
    assert dual.work() == spent
    dual.walk(right, alpha, dual.forward, 1)
    assert dual.sweeps == 2
    assert dual.visits == 2 * len(case.grouping.blocks)


def test_group_codes_are_validated_once_but_values_weights_and_checks_are_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(3, 0)
    first_metric, second_metric = _metric(case), _metric(case, multiplier=2.0)
    validate = Mock(wraps=weighted._reductions._codes)
    reduce_rows = Mock(wraps=weighted._reductions._sum_rows)
    monkeypatch.setattr(weighted._reductions, "_codes", validate)
    monkeypatch.setattr(weighted._reductions, "_sum_rows", reduce_rows)
    first = _action(case, first_metric).dual
    blocks = len(case.grouping.blocks)
    assert validate.call_count == blocks
    values = np.arange(case.grouping.n_rows, dtype=float) / 8
    expected = case.canonical.T @ values
    np.testing.assert_array_equal(first.fe_moment(values), expected)
    values[0] += 7
    values[1] -= 2
    changed = first.fe_moment(values)
    np.testing.assert_array_equal(changed, case.canonical.T @ values)
    assert np.max(np.abs(changed - expected)) >= 5
    assert validate.call_count == blocks
    for calls in (
        reduce_rows.call_args_list[:blocks],
        reduce_rows.call_args_list[blocks:],
    ):
        for call, (_, _, _, codes) in zip(calls, first.blocks, strict=True):
            assert call.args[0] is values
            assert call.args[1] is codes

    alpha = np.arange(case.basis.n_kept, dtype=float) / 8
    normal = _hessian(case, first_metric) @ alpha
    np.testing.assert_array_equal(first.normal(alpha), normal)
    scaled = normal / first.scale
    peak = float(np.max(np.abs(scaled)))
    assert first.passing(alpha, scaled, peak)
    previous_checks = first.checks
    shifted = alpha.copy()
    shifted[0] += 0.5
    assert not first.passing(shifted, scaled, peak)
    assert first.checks == previous_checks + 1
    assert validate.call_count == blocks

    second = _action(case, second_metric).dual
    assert validate.call_count == 2 * blocks
    np.testing.assert_array_equal(second.normal(alpha), 2 * normal)
    assert not second.passing(alpha, scaled, peak)
    assert validate.call_count == 2 * blocks
