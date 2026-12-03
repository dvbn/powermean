"""Ordered native row operations and their original guarded replay."""

import numpy as np
import pytest

from powermean.data import collinearity
from powermean.data.fe_component_storage import runs_for
from powermean.data.raw import Column, _OwnedMapping
from powermean.data.sample_fe_source import Derived, _owned_derived
from powermean.fe import absorb_numeric as rows
from powermean.fe.absorb import AbsorptionResult, absorb
from powermean.fe.groups import encode_blocks
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray


@pytest.fixture
def kernels() -> rows._RowKernels:
    native = rows._native_rows()
    if native is None:
        pytest.skip("the optional native row operations are unavailable")
    return native


@pytest.fixture
def design() -> rows.PreparedWeights:
    i = np.arange(128)
    group = encode_blocks([i % 7, (i // 3) % 11, (i // 5) % 19], names=("a", "b", "c"))
    return rows.prepare_weights(group, (i % 8) / 4)


@pytest.fixture
def owned_design(design: rows.PreparedWeights) -> rows.PreparedWeights:
    columns = {block.name: Column(block.codes) for block in design.grouping.blocks}
    runs = runs_for(columns)
    assert runs is not None
    derived = _owned_derived(
        tuple((name,) for name in columns), _OwnedMapping(columns),
        design.n_rows, design.grouping.positions, _runs=runs,
    )
    assert type(derived) is Derived
    return rows.prepare_weights(derived, design.weights)


@pytest.mark.parametrize("acceleration", [False, True])
@pytest.mark.parametrize("design_name", ["design", "owned_design"])
def test_presolve_rows_match_the_original_absorption(
    kernels: rows._RowKernels,
    request: pytest.FixtureRequest,
    design_name: str,
    acceleration: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design = request.getfixturevalue(design_name)
    values = np.random.default_rng(91).standard_normal((design.n_rows, 3))
    visits: list[tuple[int, ...]] = []
    lifts: list[tuple[int, ...]] = []
    products: list[tuple[int, ...]] = []

    def walk(
        z: FloatArray,
        weights: FloatArray,
        codes: tuple[IndexArray, ...],
        totals: tuple[FloatArray, ...],
        order: tuple[int, ...],
    ) -> tuple[FloatArray, rows.Coefficients]:
        result = kernels.walk(z, weights, codes, totals, order)
        assert result is not None
        visits.append(result[0].shape)
        return result

    def lift(
        coefficients: rows.Coefficients,
        codes: tuple[IndexArray, ...],
        nrows: int,
        width: int,
    ) -> FloatArray:
        result = kernels.lift(coefficients, codes, nrows, width)
        assert result is not None
        lifts.append(result.shape)
        return result

    def inner(a: FloatArray, b: FloatArray, weights: FloatArray) -> FloatArray:
        result = kernels.inner(a, b, weights)
        assert result is not None
        products.append(result.shape)
        return result

    monkeypatch.setattr(
        rows, "_native_rows", lambda: rows._RowKernels(walk, lift, inner)
    )

    def run(presolve: bool) -> AbsorptionResult:
        return absorb(
            values, design, ("x", "y", "z"), tolerance=1e-10, max_sweeps=500,
            acceleration=acceleration, _presolve_rows=presolve,
        )

    original = run(False)
    assert visits == lifts == products == []
    native = run(True)
    assert visits
    assert lifts
    assert bool(products) is acceleration
    assert original.converged
    assert native.converged
    for field in ("sweeps", "visits", "operators", "diagnostic_passes"):
        assert getattr(native, field) == getattr(original, field)
    assert native.column_errors is not None
    assert original.column_errors is not None
    assert native.column_errors.tobytes() == original.column_errors.tobytes()
    assert native.residual.tobytes() == original.residual.tobytes()
    for want, got in zip(
        original.state.coefficients, native.state.coefficients, strict=True
    ):
        assert got.tobytes() == want.tobytes()


def test_owned_presolve_rows_preserve_fallbacks(
    kernels: rows._RowKernels,
    owned_design: rows.PreparedWeights,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned = owned_design.grouping
    assert isinstance(owned, Derived)

    class Foreign(Derived):
        pass

    for constructor in (Derived, Foreign):
        foreign = constructor(owned.source, owned.positions)
        prepared = rows.prepare_weights(foreign, owned_design.weights)
        assert rows._input_reductions(prepared, presolve_rows=True) is None
    assert rows._input_reductions(owned_design) is None
    assert isinstance(
        rows._input_reductions(owned_design, presolve_rows=True), rows._PresolveRows
    )
    with monkeypatch.context() as patch:
        patch.setattr(rows, "_native_rows", lambda: None)
        assert rows._input_reductions(owned_design, presolve_rows=True) is None
    original = Derived.__getattribute__

    def foreign_read(self: Derived, name: str):
        return original(self, name)

    monkeypatch.setattr(Derived, "__getattribute__", foreign_read)
    assert rows._input_reductions(owned_design, presolve_rows=True) is None


@pytest.mark.parametrize("scale", [0.25, 4.0])
def test_owned_presolve_rows_preserve_near_rank_decisions(
    kernels: rows._RowKernels,
    owned_design: rows.PreparedWeights,
    monkeypatch: pytest.MonkeyPatch,
    scale: float,
) -> None:
    grouping = owned_design.grouping
    rng = np.random.default_rng(32)
    x, noise = rng.standard_normal((2, owned_design.n_rows))
    perturbation = scale * np.sqrt(collinearity.PIVOT_TOL) * noise
    values = np.column_stack([x, x + perturbation])
    problem = collinearity.CollinearityProblem(
        values, ("x", "near_x"), grouping.positions, grouping
    )
    controls = collinearity.DiagnosticControls(1e-10, 500, True)
    with monkeypatch.context() as patch:
        patch.setattr(rows, "_native_rows", lambda: None)
        original = collinearity.analyze_collinearity(problem, controls, mode="drop", near=True)
    candidate = collinearity.analyze_collinearity(problem, controls, mode="drop", near=True)
    assert candidate.status == original.status == "complete"
    assert candidate.reasons == original.reasons == (
        (None, collinearity.COLLINEAR) if scale < 1 else (None, None)
    )
    assert candidate.fresh is not None and original.fresh is not None
    assert candidate.fresh.column_errors.tobytes() == original.fresh.column_errors.tobytes()
    assert candidate.absorption is not None and original.absorption is not None
    assert candidate.absorption.residual.tobytes() == original.absorption.residual.tobytes()


def test_declined_second_native_visit_keeps_named_range_and_work(
    kernels: rows._RowKernels,
) -> None:
    i = np.arange(4)
    group = encode_blocks([i // 2, i % 2, i // 2], names=("a", "b", "c"))
    weights = rows.prepare_weights(group, np.ones(4))
    largest = np.finfo(float).max
    values = np.array([0.875, -0.625, 0.875, -0.625])[:, None] * largest
    order = rows.symmetric_order(3)
    reductions = rows._input_reductions(weights)
    assert reductions is not None
    inputs = rows._PresolveRows(weights, reductions, kernels)
    assert inputs.walk(values, order) is None
    before = values.tobytes()
    attempted = rows.Attempted()
    with pytest.raises(
        FloatingPointError, match="group sum: overflow encountered in at"
    ):
        rows.walk(values, weights, order, attempted, _inputs=inputs)
    assert attempted.count == 2
    assert values.tobytes() == before


def test_native_inner_replays_the_first_inexact_product(
    kernels: rows._RowKernels, design: rows.PreparedWeights,
) -> None:
    values = np.full((design.n_rows, 1), np.nextafter(0.0, 1.0))
    halves = np.full_like(values, 0.5)
    reductions = rows._input_reductions(design)
    assert reductions is not None
    inputs = rows._PresolveRows(design, reductions, kernels)
    assert inputs.inner(values, halves) is None
    with pytest.raises(FloatingPointError, match="inner product term: underflow"):
        rows.weighted_inner(design, values, halves, _inputs=inputs)
