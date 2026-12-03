"""A native-only factored map acts on real issued layouts and original equations."""

from __future__ import annotations

import gc
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import product
from types import CodeType, FrameType
from typing import Any, NamedTuple
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.data.sample_fe_state import FESample
from powermean.fe import certificate_basis as basis_module
from powermean.fe import certificate_coordinates as original_coordinates
from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.certificate_basis import CertificateBasis, _prepare_fit_basis
from powermean.fe.certificate_witness import FactoredRows, HeadRows, OperationalBasis
from powermean.fe.groups import encode_blocks
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve import absorbed_direction, joint_coordinates
from powermean.solve import joint_weighted_metric as weighted
from powermean.solve.joint_coordinates import CoordinateMap
from powermean.solve.reduced_execution import ReducedExecution
from powermean.solve.warm_joint_native import NativeBatch, NativeProjection
from powermean.systems.profiled import ProfiledProblem

_BUDGET = 256


class _Live(NamedTuple):
    owner: FESample
    basis: CertificateBasis
    full: FloatArray
    kept: FloatArray


def _issued(*, disconnected: bool = False) -> _Live:
    # The known A/B/C topology has an additional B-C dependency, beyond the
    # component references. A second disjoint copy exercises both components.
    labels = np.array(
        [
            (a + 3 * component, b + 4 * component, c + 4 * component)
            for component in range(2 if disconnected else 1)
            for a, b, c in product(range(3), range(4), range(4))
            if b // 2 == c // 2
        ],
        dtype=np.intp,
    )
    grouping = encode_blocks(tuple(labels.T))
    owner = object.__new__(FESample)
    object.__setattr__(owner, "grouping", grouping)
    basis = _prepare_fit_basis(owner, basis_backend="python")
    data = basis_module._operational_data(basis)
    assert type(data) is OperationalBasis
    assert type(data.factors) is FactoredRows
    assert type(data.factors.heads) is HeadRows
    assert any(
        np.any((column >= 0) & (positions < 0))
        for column, positions in zip(basis.columns, basis.positions, strict=True)
    )
    assert all(values.size == (2 if disconnected else 1) for values in basis.references)
    full = np.column_stack(
        [np.eye(block.n_levels)[block.codes] for block in grouping.blocks]
    )
    kept = np.empty((grouping.n_rows, basis.n_kept))
    for block, positions in zip(grouping.blocks, basis.positions, strict=True):
        mask = positions >= 0
        kept[:, positions[mask]] = block.codes[:, None] == np.flatnonzero(mask)
    return _Live(owner, basis, full, kept)


def _effects(live: _Live, shift: float = 0.0) -> tuple[FloatArray, ...]:
    effects = tuple(
        (np.arange(block.n_levels, dtype=float) + 1) * ((-1.0) ** slot) / 8 + shift
        for slot, block in enumerate(live.basis.grouping.blocks)
    )
    assert all(
        np.all(effects[slot][references] != 0)
        for slot, references in enumerate(live.basis.references, start=1)
    )
    return effects


def _assert_map(
    live: _Live, effects: tuple[FloatArray, ...], alpha: FloatArray
) -> None:
    original_index = live.full @ np.concatenate(effects)
    dense = np.linalg.lstsq(live.kept, original_index, rcond=None)[0]
    np.testing.assert_allclose(alpha, dense, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(live.kept @ alpha, original_index, rtol=0, atol=1e-10)


def _forbidden_codes() -> set[CodeType]:
    return {
        OperationalBasis.dependent.__code__,
        OperationalBasis.references.__code__,
        OperationalBasis.audit.__code__,
        FactoredRows.dependent.__code__,
        HeadRows.anchor.__code__,
        basis_module.certificate_basis.__code__,
        basis_module._prepare_fit_basis.__code__,
        basis_module._operational_echelon.__code__,
        basis_module._retained_rows.__code__,
        basis_module._reporting_elimination.__code__,
    }


@contextmanager
def _calls() -> Iterator[Counter[CodeType]]:
    counts: Counter[CodeType] = Counter()

    def observe(frame: FrameType, event: str, _value: object) -> None:
        if event == "call":
            counts[frame.f_code] += 1

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield counts
    finally:
        sys.setprofile(previous)


def _assert_no_expansion(counts: Counter[CodeType], forbidden: set[CodeType]) -> None:
    assert not {code.co_name: counts[code] for code in forbidden if counts[code]}


def _numeric_problem(live: _Live) -> ProfiledProblem:
    grouping = live.basis.grouping
    rows = grouping.n_rows
    numeric = NumericFit.from_owned_parts(
        NumericParts(
            response=np.ones(rows),
            design=np.empty((rows, 0)),
            offset=np.zeros(rows),
            weights=np.ones(rows),
            positions=grouping.positions,
            active=np.empty(0, dtype=np.intp),
            scale=np.empty(0),
            grouping=grouping,
            columns=(),
            omega=1.0,
            frequency=False,
        )
    )
    problem = ProfiledProblem._from_numeric(numeric, PowerVariance(1.5))
    assert problem.grouping is not grouping
    for original, detached in zip(
        grouping.blocks, problem.grouping.blocks, strict=True
    ):
        assert original is not detached
        np.testing.assert_array_equal(original.codes, detached.codes)
    return problem


def _action(
    live: _Live,
    problem: ProfiledProblem,
    native: NativeProjection,
    mapping: CoordinateMap,
    weights: FloatArray,
) -> weighted.GroupedJointAction:
    prepared = prepare_weights(problem.grouping, weights)
    metric = weighted.WeightedJointMetric(native, problem.design, prepared)
    scale = np.sqrt(live.kept.T @ prepared.weights)
    return weighted.GroupedJointAction(
        metric,
        live.basis,
        scale,
        tolerance=1e-10,
        max_sweeps=_BUDGET,
        acceleration=True,
        goals=np.full(live.basis.n_kept, 1e-10),
        coordinate_map=mapping,
    )


def _unexpected(*_args: object, **_kwargs: object) -> None:
    pytest.fail("the actually taken factored native path reached a forbidden backend")


@pytest.mark.parametrize("disconnected", [False, True])
def test_issued_factored_map_acts_on_references_and_dependencies_without_expansion(
    disconnected: bool,
) -> None:
    live = _issued(disconnected=disconnected)
    mapping = CoordinateMap(live.basis)
    inputs = (_effects(live), _effects(live, 0.25), _effects(live, -0.5))
    original = [
        original_coordinates.coordinates(live.basis, values) for values in inputs
    ]
    issued_fields = vars(live.basis).copy()
    forbidden = _forbidden_codes()
    with _calls() as counts:
        found = [mapping.native_offer(live.basis, values) for values in inputs]
    assert all(value is not None for value in found)
    _assert_no_expansion(counts, forbidden)
    assert counts[joint_coordinates._factored_plan.__code__] == 1
    assert counts[original_coordinates._apply_reporting_rows.__code__] == len(inputs)
    assert vars(live.basis).keys() == issued_fields.keys()
    assert all(vars(live.basis)[name] is value for name, value in issued_fields.items())
    for values, actual, expected in zip(inputs, found, original, strict=True):
        assert actual is not None
        _assert_map(live, values, actual)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10)
    first, second = found[:2]
    assert first is not None
    assert second is not None
    assert not np.array_equal(first, second)
    # The required ordinary action retains its original bit pattern.
    assert mapping(live.basis, inputs[0]).tobytes() == original[0].tobytes()


def test_real_native_rows_share_one_plan_across_rhs_and_detached_weight_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _issued(disconnected=True)
    problem = _numeric_problem(live)
    mapping = CoordinateMap(live.basis)
    native = NativeProjection(problem.grouping, problem.columns)
    monkeypatch.setattr(weighted, "_cg", _unexpected)
    forbidden = _forbidden_codes()
    found = []
    with _calls() as counts:
        for offset in (0, 1):
            weights = 1.0 + ((np.arange(problem.n_rows) + offset) % 5) / 4
            action = _action(live, problem, native, mapping, weights)
            for shift in (0.0, 0.25):
                score = weights * (live.full @ np.concatenate(_effects(live, shift)))
                normal = live.kept.T @ score
                alpha = action.initial_action(normal, score)
                matrix = live.kept.T @ (weights[:, None] * live.kept)
                expected = np.linalg.solve(matrix, normal)
                np.testing.assert_allclose(alpha, expected, rtol=1e-10, atol=1e-9)
                np.testing.assert_allclose(matrix @ alpha, normal, rtol=0, atol=1e-9)
                found.append(alpha)
            assert action.dual.native_offers == action.dual.native_accepts == 2
            assert action.dual.solves == 0
            assert action.metric.step.work().setups == 1
    _assert_no_expansion(counts, forbidden)
    assert counts[joint_coordinates._factored_plan.__code__] == 1
    assert counts[original_coordinates._apply_reporting_rows.__code__] == 4
    assert not np.array_equal(found[0], found[1])


def test_wrong_native_coefficients_are_mapped_then_rejected_in_original_normals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _issued()
    problem = _numeric_problem(live)
    weights = np.ones(problem.n_rows)
    mapping = CoordinateMap(live.basis)
    native = NativeProjection(problem.grouping, problem.columns)
    action = _action(live, problem, native, mapping, weights)
    batch = action.metric.native_batch

    def wrong_batch(*args: Any, **kwargs: Any) -> NativeBatch | None:
        result = batch(*args, **kwargs)
        assert result is not None
        assert all(result.converged)
        coefficients = tuple(value.copy() for value in result.coefficients)
        coefficients[0][0, 0] += 0.125
        return NativeBatch(coefficients, result.iterations, result.converged)

    monkeypatch.setattr(action.metric, "native_batch", wrong_batch)
    cg = Mock(wraps=weighted._cg)
    monkeypatch.setattr(weighted, "_cg", cg)
    score = live.full @ np.concatenate(_effects(live))
    normal = live.kept.T @ score
    with _calls() as counts:
        alpha = action.initial_action(normal, score)
    assert counts[original_coordinates._apply_reporting_rows.__code__] == 1
    assert action.dual.native_offers == 1
    assert action.dual.native_accepts == 0
    assert action.dual.checks == 2
    cg.assert_called_once()
    matrix = live.kept.T @ live.kept
    np.testing.assert_allclose(matrix @ alpha, normal, rtol=0, atol=1e-9)


def test_taken_native_factored_offer_still_reaches_every_original_level_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _issued()
    problem = _numeric_problem(live)
    execution = ReducedExecution._from_owned(problem, live.basis)
    weights = np.ones(problem.n_rows)
    score = live.full @ np.concatenate(_effects(live))
    original = ReducedExecution._check_joint_levels
    checks = []

    def checked(
        self: ReducedExecution,
        solved: FloatArray,
        prepared: PreparedWeights,
        right: FloatArray,
        *,
        tolerance: float,
    ) -> None:
        original(self, solved, prepared, right, tolerance=tolerance)
        residual = right - prepared.weights * (live.kept @ solved)
        means = (live.full.T @ residual) / (live.full.T @ prepared.weights)
        assert np.max(np.abs(means)) <= tolerance
        checks.append(prepared)

    monkeypatch.setattr(ReducedExecution, "_check_joint_levels", checked)
    monkeypatch.setattr(ReducedExecution, "_joint_factor", _unexpected)
    with _calls() as counts:
        solved, change, prepared = execution.joint_step(
            weights,
            score,
            tolerance=1e-10,
            max_sweeps=_BUDGET,
            acceleration=True,
            forcing=0.1,
        )
    assert checks == [prepared]
    assert counts[original_coordinates._apply_reporting_rows.__code__] >= 1
    assert execution.last_absorbed_work is not None
    assert execution.last_absorbed_work.dual.native_accepts >= 1
    np.testing.assert_allclose(live.kept @ solved, change, rtol=0, atol=1e-12)


def test_public_compiled_gamma_reuses_the_taken_three_block_native_plan() -> None:
    rng = np.random.default_rng(917)
    labels = np.array(
        [
            (a, b, c)
            for a, b, c in product(range(3), range(4), range(4))
            if b // 2 == c // 2
            for _repeat in range(6)
        ]
    )
    a, b, c = labels.T
    x = rng.normal(size=a.size) + 0.3 * (a - 1)
    z = rng.normal(size=a.size)
    eta = 0.25 * x - 0.18 * z + 0.08 * a + 0.11 * b - 0.09 * c
    y = np.exp(eta + 0.15 * rng.normal(size=a.size))
    panel = pd.DataFrame({"y": y, "x": x, "z": z, "a": a, "b": b, "c": c})
    compiled = pm.prepare("y ~ x + z | a + b + c", panel)

    row_action = weighted.GroupedJointAction._native_row.__code__
    factored = joint_coordinates._factored_coordinates.__code__
    reporting = original_coordinates._apply_reporting_rows.__code__
    forbidden = _forbidden_codes()
    current: dict[str, Any] | None = None
    taken = []

    def observe(frame: FrameType, event: str, value: object) -> None:
        nonlocal current
        if frame.f_code is row_action:
            if event == "call":
                current = {
                    "basis": frame.f_locals["self"].dual.basis,
                    "plan": None,
                    "reports": 0,
                }
            elif event == "return":
                assert current is not None
                if value is not None and current["reports"]:
                    assert current["reports"] == 1
                    assert current["plan"] is not None
                    taken.append((current["basis"], current["plan"]))
                current = None
        elif current is not None and event == "call":
            if frame.f_code in forbidden:
                pytest.fail(
                    "a native map expanded witnesses or reconstructed its layout"
                )
            if frame.f_code is factored:
                assert frame.f_locals["basis"] is current["basis"]
                current["plan"] = frame.f_locals["plan"]
            elif frame.f_code is reporting:
                current["reports"] += 1

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        fit = compiled.fit(omega=1.0, tau=2.0)
    finally:
        sys.setprofile(previous)

    assert fit.success, fit.provenance.status
    assert fit.provenance.status == "converged"
    assert fit.certificate is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(a.size))
    assert len(taken) >= 2
    basis, plan = taken[0]
    assert type(plan.proof) is OperationalBasis
    assert type(plan.proof.factors.heads) is HeadRows
    assert plan.proof is basis_module._operational_data(basis)
    assert all(
        actual_basis is basis and actual_plan is plan
        for actual_basis, actual_plan in taken
    )


@pytest.mark.parametrize("changed", ["positions", "issuer"])
def test_changed_current_headers_or_issuer_use_the_required_ordinary_action(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    live = _issued()
    mapping = CoordinateMap(live.basis)
    effects = _effects(live)
    expected = original_coordinates.coordinates(live.basis, effects)
    assert mapping.native_offer(live.basis, effects) is not None
    ordinary = CoordinateMap.__call__.__code__
    if changed == "positions":
        first, *later = live.basis.positions
        monkeypatch.setitem(vars(live.basis), "positions", (first.view(), *later))
    else:
        monkeypatch.delitem(vars(live.basis), basis_module._GENERATED_RETAINED)
    with _calls() as counts:
        found = mapping.native_offer(live.basis, effects)
    assert counts[ordinary] == 1
    assert counts[original_coordinates._apply_reporting_rows.__code__] == 0
    assert found is not None
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


def test_expired_sample_owner_does_not_survive_in_the_factored_plan() -> None:
    live = _issued()
    basis = live.basis
    owner = ref(live.owner)
    effects = _effects(live)
    expected = original_coordinates.coordinates(basis, effects)
    mapping = CoordinateMap(basis)
    assert mapping.native_offer(basis, effects) is not None
    del live
    gc.collect()
    assert owner() is None
    ordinary = CoordinateMap.__call__.__code__
    with _calls() as counts:
        found = mapping.native_offer(basis, effects)
    assert counts[ordinary] == 1
    assert counts[original_coordinates._apply_reporting_rows.__code__] == 0
    assert found is not None
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("changed", ["normalization", "reporting"])
def test_changed_new_helper_declines_the_fast_map_before_calling_it(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    live = _issued()
    mapping = CoordinateMap(live.basis)
    effects = _effects(live)
    expected = original_coordinates.coordinates(live.basis, effects)
    assert mapping.native_offer(live.basis, effects) is not None
    module, name = (
        (absorbed_direction, "_normalize_with_plan")
        if changed == "normalization"
        else (original_coordinates, "_apply_reporting_rows")
    )
    replacement = Mock(wraps=getattr(module, name))
    monkeypatch.setattr(module, name, replacement)
    ordinary = CoordinateMap.__call__.__code__
    with _calls() as counts:
        found = mapping.native_offer(live.basis, effects)
    replacement.assert_not_called()
    assert counts[ordinary] == 1
    assert found is not None
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


def test_data_only_operational_copy_has_no_native_factored_admission() -> None:
    live = _issued()
    foreign = object.__new__(CertificateBasis)
    vars(foreign).update(
        {
            name: value
            for name, value in vars(live.basis).items()
            if name != basis_module._GENERATED_RETAINED
        }
    )
    assert basis_module._operational_data(foreign) is basis_module._operational_data(
        live.basis
    )
    mapping = CoordinateMap(foreign)
    effects = _effects(live)
    expected = original_coordinates.coordinates(foreign, effects)
    ordinary = CoordinateMap.__call__.__code__
    with _calls() as counts:
        found = mapping.native_offer(foreign, effects)
    assert counts[ordinary] == 1
    assert counts[original_coordinates._apply_reporting_rows.__code__] == 0
    assert found is not None
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("failure", [MemoryError, FloatingPointError])
def test_optional_action_failure_declines_without_poisoning_the_next_rhs(
    failure: type[Exception],
) -> None:
    live = _issued()
    mapping = CoordinateMap(live.basis)
    effects = _effects(live)
    reporting = original_coordinates._apply_reporting_rows.__code__
    entered = []

    def unavailable(frame: FrameType, event: str, _value: object) -> None:
        if event == "call" and frame.f_code is reporting:
            entered.append(True)
            raise failure("controlled optional action failure")

    previous = sys.getprofile()
    try:
        sys.setprofile(unavailable)
        found = mapping.native_offer(live.basis, effects)
    finally:
        sys.setprofile(previous)
    assert entered == [True]
    assert found is None
    next_effects = _effects(live, 0.25)
    recovered = mapping.native_offer(live.basis, next_effects)
    assert recovered is not None
    _assert_map(live, next_effects, recovered)
