"""Dense WLS oracles and native lifetimes of the common positive joint metric."""

from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple, cast
from unittest.mock import Mock

import numpy as np
import pytest
import within

from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray
from powermean.solve import joint_weighted_metric
from powermean.solve.joint_weighted_metric import JointVector, WeightedJointMetric
from powermean.solve.warm_joint_native import NativeBatch, NativeProjection

_TOLERANCE = 1e-12


class _Case(NamedTuple):
    grouping: Grouping
    design: FloatArray
    indicators: FloatArray
    weights: FloatArray
    responses: FloatArray


def _case(blocks: int, slopes: int = 3) -> _Case:
    labels = np.array(list(product(range(3), range(3), range(2), range(4))))
    a, b, c, repeat = labels.T
    grouping = encode_blocks(tuple(labels[:, slot] for slot in range(blocks)))
    design = np.column_stack(
        (repeat - 1.5, (a - 1.0) * (b - 1.0), (c - 0.5) * (repeat - 1.5))
    )[:, :slopes]
    indicators = np.column_stack(
        [np.eye(block.n_levels)[block.codes] for block in grouping.blocks]
    )
    rows = np.arange(labels.shape[0], dtype=float)
    responses = np.column_stack(
        (
            0.3 * (repeat - 1.5) + 0.4 * a - 0.7 * b + 0.2 * c + np.cos(rows / 3),
            0.9 * (c - 0.5) * (repeat - 1.5) + a + b - c + np.sin(rows / 5),
        )
    )
    weights = 1.0 + ((a + 2 * b + 3 * c + repeat) % 7) / 4
    return _Case(grouping, design, indicators, weights, responses)


def _native(case: _Case) -> NativeProjection:
    return NativeProjection(
        case.grouping, tuple(f"x{column}" for column in range(case.design.shape[1]))
    )


def _fitted(case: _Case, coefficients: tuple[FloatArray, ...]) -> FloatArray:
    fitted = np.zeros((case.grouping.n_rows, coefficients[0].shape[1]))
    for block, values in zip(case.grouping.blocks, coefficients, strict=True):
        fitted += values[block.codes]
    return fitted


def _project_slopes(
    metric: WeightedJointMetric, case: _Case, *, symmetric: bool = False
) -> None:
    if not case.design.shape[1]:
        return
    found = metric.native_batch(case.design, tolerance=_TOLERANCE, limit=128)
    assert found is not None
    assert all(found.converged)
    residual = case.design - _fitted(case, found.coefficients)
    metric.bind_slopes(residual, found.coefficients, symmetric=symmetric)


def _oracle(
    case: _Case, prepared: PreparedWeights, response: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # Full redundant indicators give a unique fitted index and identified slopes;
    # the oracle neither chooses the service's FE gauge nor uses its Schur matrix.
    design = np.column_stack((case.design, case.indicators))
    root = np.sqrt(prepared.weights)
    coefficients = np.linalg.lstsq(root[:, None] * design, root * response, rcond=None)[
        0
    ]
    return coefficients[: case.design.shape[1]], design @ coefficients


def _assert_vector(case: _Case, found: JointVector) -> None:
    represented = case.design @ found.slopes
    for block, values in zip(case.grouping.blocks, found.effects, strict=True):
        represented += values[block.codes]
    np.testing.assert_allclose(found.index, represented, rtol=0, atol=2e-13)


@pytest.mark.parametrize(
    ("blocks", "slopes", "symmetric"),
    [
        (2, 3, False),
        (3, 3, False),
        (2, 3, True),
        (3, 3, True),
        (2, 0, False),
        (3, 0, False),
    ],
)
def test_projected_actions_match_full_weighted_least_squares_and_keep_one_gram(
    monkeypatch: pytest.MonkeyPatch, blocks: int, slopes: int, symmetric: bool
) -> None:
    case = _case(blocks, slopes)
    prepared = prepare_weights(case.grouping, case.weights)
    factor = Mock(wraps=joint_weighted_metric.SlopeFactor)
    monkeypatch.setattr(joint_weighted_metric, "SlopeFactor", factor)
    metric = WeightedJointMetric(_native(case), case.design, prepared)
    _project_slopes(metric, case, symmetric=symmetric)
    retained = metric.small
    vectors = []
    for column in range(case.responses.shape[1]):
        response = case.responses[:, column : column + 1]
        batch = metric.native_batch(response, tolerance=_TOLERANCE, limit=128)
        assert batch is not None
        assert all(batch.converged)
        residual = response - _fitted(case, batch.coefficients)
        found = metric.projected_action(residual, batch.coefficients)
        expected_slopes, expected_index = _oracle(case, prepared, response[:, 0])
        np.testing.assert_allclose(found.slopes, expected_slopes, rtol=0, atol=2e-9)
        np.testing.assert_allclose(found.index, expected_index, rtol=0, atol=2e-9)
        full = np.column_stack((case.design, case.indicators))
        np.testing.assert_allclose(
            full.T @ (prepared.weights * (response[:, 0] - found.index)),
            0,
            rtol=0,
            atol=2e-8,
        )
        _assert_vector(case, found)
        assert metric.small is retained
        vectors.append(found)

    saved = [tuple(a.copy() for a in vector.effects) for vector in vectors]
    combined = vectors[0].axpy(-0.35, vectors[1])
    expected_slopes, expected_index = _oracle(
        case, prepared, case.responses[:, 0] - 0.35 * case.responses[:, 1]
    )
    np.testing.assert_allclose(combined.slopes, expected_slopes, rtol=0, atol=2e-9)
    np.testing.assert_allclose(combined.index, expected_index, rtol=0, atol=2e-9)
    _assert_vector(case, combined)
    for vector, original in zip(vectors, saved, strict=True):
        for current, previous in zip(vector.effects, original, strict=True):
            np.testing.assert_array_equal(current, previous)
    assert factor.call_count == int(slopes > 0)
    if slopes:
        assert factor.call_args.kwargs == {"symmetric": symmetric}
        assert metric.residual is not None
        with pytest.raises(ValueError, match="already has"):
            metric.bind_slopes(metric.residual, metric.effects)
        factor.assert_called_once()


@pytest.mark.parametrize("blocks", [2, 3])
def test_row_scores_match_full_joint_oracle_for_distinct_signed_right_sides(
    blocks: int,
) -> None:
    case = _case(blocks)
    prepared = prepare_weights(case.grouping, case.weights)
    metric = WeightedJointMetric(_native(case), case.design, prepared)
    _project_slopes(metric, case)
    full = np.column_stack((case.design, case.indicators))
    root = np.sqrt(prepared.weights)
    for right in (case.responses[:, 0] - 1.0, -2 * case.responses[:, 1] + 0.5):
        saved = right.copy()
        assert np.any(right < 0)
        assert np.any(right > 0)
        # Solve B'WB theta=B'b through an independent rectangular least-squares
        # problem. These ordinary positive weights permit b/sqrt(W) in the oracle.
        expected = np.linalg.lstsq(root[:, None] * full, right / root, rcond=None)[0]
        np.testing.assert_allclose(
            metric.row_slopes(right),
            expected[: case.design.shape[1]],
            rtol=0,
            atol=2e-9,
        )
        np.testing.assert_array_equal(right, saved)


class _RecordingSolver:
    def __init__(self, solver: within.Solver) -> None:
        self.solver = solver
        self.results: list[within.BatchSolveResult] = []

    def solve_batch(
        self, values: FloatArray, options: within.LsmrOptions
    ) -> within.BatchSolveResult:
        found = self.solver.solve_batch(values, options)
        self.results.append(found)
        return found

    @property
    def has_escalated(self) -> bool:
        return bool(self.solver.has_escalated)


@pytest.mark.parametrize("blocks", [2, 3])
def test_native_batches_reuse_layout_and_weighted_solver_and_preserve_actual_flags(
    monkeypatch: pytest.MonkeyPatch, blocks: int
) -> None:
    case = _case(blocks)
    native = _native(case)
    design = Mock(wraps=within.Design)
    solver = Mock(wraps=within.Solver)
    options = Mock(wraps=within.LsmrOptions)
    built: list[_RecordingSolver] = []

    def record_solver(*args: Any, **kwargs: Any) -> _RecordingSolver:
        found = _RecordingSolver(solver(*args, **kwargs))
        built.append(found)
        return found

    monkeypatch.setattr(within, "Design", design)
    monkeypatch.setattr(within, "Solver", record_solver)
    monkeypatch.setattr(within, "LsmrOptions", options)
    weights = (
        case.weights,
        case.weights * (0.7 + 0.1 * (np.arange(case.grouping.n_rows) % 5)),
    )
    layouts = []
    for point, current in enumerate(weights):
        prepared = prepare_weights(case.grouping, current)
        metric = WeightedJointMetric(native, case.design, prepared)
        assert metric.step.work().setups == 0
        batches = (
            (case.design, 128),
            (case.responses, None),
            (case.responses[:, :1], 128),
            (case.responses[:, :1], 1),
        )
        for values, limit in batches:
            found = metric.native_batch(values, tolerance=_TOLERANCE, limit=limit)
            assert isinstance(found, NativeBatch)
            raw = built[point].results[-1]
            assert found.iterations == tuple(raw.iterations)
            assert found.converged == tuple(raw.converged)
            expected_options = {"tol": _TOLERANCE}
            if limit is not None:
                expected_options["maxiter"] = limit
            assert options.call_args.kwargs == expected_options
            if limit == 1:
                assert not all(found.converged)
            else:
                assert all(found.converged)
                root = np.sqrt(prepared.weights)[:, None]
                expected = (
                    case.indicators
                    @ np.linalg.lstsq(
                        case.indicators * root, values * root, rcond=None
                    )[0]
                )
                np.testing.assert_allclose(
                    _fitted(case, found.coefficients), expected, rtol=0, atol=2e-9
                )
        assert cast("object", metric.step.solver()) is built[point]
        assert metric.step.weights is prepared.weights
        work = metric.step.work()
        assert work.setups == 1
        assert len(work.calls) == len(batches)
        for call, raw, (_, limit) in zip(
            work.calls, built[point].results, batches, strict=True
        ):
            assert call.role == "projection"
            assert call.limit == limit
            assert call.iterations == tuple(raw.iterations)
            assert call.converged == tuple(raw.converged)
        layouts.append(native._design)
        assert solver.call_args.args[0] is native._design
        assert solver.call_args.args[1] is prepared.weights
    design.assert_called_once()
    assert solver.call_count == 2
    assert layouts[0] is layouts[1] is not None
    assert built[0] is not built[1]


def test_failed_native_setup_is_attempted_once_for_the_weighted_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(2)
    native = _native(case)
    setup = Mock(side_effect=RuntimeError("controlled optional setup refusal"))
    monkeypatch.setattr(native, "solver", setup)
    metric = WeightedJointMetric(
        native, case.design, prepare_weights(case.grouping, case.weights)
    )
    assert metric.native_batch(case.design, tolerance=_TOLERANCE) is None
    assert metric.native_batch(case.responses, tolerance=_TOLERANCE) is None
    setup.assert_called_once()
    work = metric.step.work()
    assert work.setups == 1
    assert work.calls == ()
    assert "controlled optional setup refusal" in work.refusal
