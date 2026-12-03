"""Regression checks for the bounded mixed fixed-effect assembly."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from scipy.linalg import lu_factor  # type: ignore[import-untyped]
from scipy.linalg.lapack import dgecon  # type: ignore[import-untyped]

from powermean.fe import cancel, geometry_design, geometry_gram, geometry_rank
from powermean.fe._cancel_storage import FloatStorage, PackedFloatStorage
from powermean.fe.geometry import numerical_geometry
from powermean.fe.geometry_design import (
    NumericalGeometry,
    SparseUnitTerms,
    compensated_rows,
)
from powermean.fe.retained import centered_design
from powermean.model.variance import FloatArray
from powermean.solve.cancelled_tau1_bridge import _effects_to_identified
from powermean.solve.factorization import (
    SingularJacobianError,
    factorize,
    symmetric_cholesky,
)
from powermean.systems import cancelled


def test_pair_tiles_preserve_order_and_assembled_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cancel, "PAIR_TILE_SIZE", 7)
    monkeypatch.setattr(geometry_gram, "PAIR_TILE_SIZE", 7)
    rng = np.random.default_rng(117)
    group = np.repeat(np.arange(4), [1, 6, 3, 4])
    order = rng.permutation(group.size)
    retained = (np.arange(group.size) % 5, (np.arange(group.size) * 3 + group) % 7)
    structure = cancel.cancel_structure(
        group[order], tuple(block[order] for block in retained)
    )
    design = centered_design(structure, rng.normal(size=(group.size, 3)))
    pairs = list(cancel.pair_position_tiles(structure))
    assert len(pairs) > 1
    assert all(left.size <= 7 for left, _ in pairs)
    for axis, expected in enumerate(cancel.pair_positions(structure)):
        np.testing.assert_array_equal(
            np.concatenate([p[axis] for p in pairs]), expected
        )

    budget = geometry_gram.geometry_budget(design).prospective_bytes
    tiled = geometry_gram.assembled_gram(design, max_bytes=budget)
    monkeypatch.setattr(geometry_gram, "PAIR_TILE_SIZE", 1000)
    direct = geometry_gram.assembled_gram(design, max_bytes=budget)
    assert tiled is not None
    assert direct is not None
    assert tiled[0].tobytes() == direct[0].tobytes()

    levels = sum(structure.block_sizes)
    curvature = rng.normal(size=group.size)
    weights = rng.uniform(size=group.size)
    for share in (None, weights):
        actual = np.empty((levels, levels))
        expected_mat = np.empty_like(actual)
        cancelled._add_retained_jacobian_tiles(design, curvature, share, actual)
        cancelled._retained_block(design, curvature, share, expected_mat)
        assert actual.tobytes() == expected_mat.tobytes()


def test_packed_gram_round_trips_binary64_and_rejects_mutable_views() -> None:
    raw = np.zeros((1024, 1100))
    raw[1, 0] = -0.0
    raw[2, 1] = np.nextafter(0.0, 1.0)
    owned = FloatStorage.from_view(raw)
    raw[1, 0] = 1.0
    assert FloatStorage.from_view(owned.view()).data is owned.data
    assert FloatStorage.from_view(owned.view()[1:]).data != owned.data

    packed = PackedFloatStorage.pack(owned)
    assert type(packed) is PackedFloatStorage
    unpacked = packed.view()
    assert not unpacked.flags.writeable
    assert unpacked.tobytes() == owned.data
    np.testing.assert_array_equal(unpacked.reshape(-1), owned.view().reshape(-1))
    fresh = packed.view()
    assert fresh is not unpacked
    assert fresh.shape == owned.shape


def test_symmetric_cholesky_preserves_extreme_diagonals() -> None:
    diagonal = np.array([1.7e308, np.nextafter(0.0, 1.0)])
    factor = symmetric_cholesky(np.diag(diagonal))
    np.testing.assert_array_equal(factor, np.diag(np.sqrt(diagonal)))


def test_selected_reduction_uses_only_the_owned_witnesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = np.repeat(np.arange(4), 4)
    a = np.tile([0, 1, 0, 1], 4)
    b = np.tile([1, 1, 0, 0], 4)
    structure = cancel.cancel_structure(group, (a, b, a + 2))
    x = np.random.default_rng(119).normal(size=(group.size, 2))
    design = centered_design(structure, x)
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_gram.geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    assert geometry.selected_columns is not None
    assert geometry.nullity > 0
    reference = geometry.reduction_matrix

    def no_materialization(_: NumericalGeometry) -> FloatArray:
        pytest.fail("selected coefficient actions materialized a dense reduction")

    monkeypatch.setattr(NumericalGeometry, "_selected_reduction", no_materialization)
    full = np.arange(reference.shape[1], dtype=float)
    kept = np.arange(reference.shape[0], dtype=float)
    np.testing.assert_array_equal(geometry.reduce(full), reference @ full)
    np.testing.assert_array_equal(geometry.reduce_transpose(kept), reference.T @ kept)
    with pytest.raises(ValueError, match="shape"):
        geometry.reduce([])
    with pytest.raises(ValueError, match="shape"):
        geometry.reduce_transpose([])


def _cancelling_geometry() -> NumericalGeometry:
    """discussion_r4715462951: one group of four rows, x = (1, 1, -1, -1) and two
    identical retained two-level blocks labelled (0, 1, 0, 1); full columns
    [x, h, -h, h, -h] with h = (.5, -.5, .5, -.5), x and h kept, witnesses
    (1, -1, 1, -1)."""
    group = np.zeros(4, dtype=np.intp)
    labels = np.array([0, 1, 0, 1])
    design = centered_design(
        cancel.cancel_structure(group, (labels, labels.copy())),
        np.array([[1.0], [1.0], [-1.0], [-1.0]]),
    )
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_gram.geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    assert geometry.selected_columns is not None
    np.testing.assert_array_equal(geometry.selected_columns, [0, 1])
    np.testing.assert_array_equal(
        geometry.reduction_matrix, [[1, 0, 0, 0, 0], [0, 1, -1, 1, -1]]
    )
    return geometry


def test_selected_reduction_keeps_cancellation_against_kept_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometry = _cancelling_geometry()

    def no_materialization(_: NumericalGeometry) -> FloatArray:
        pytest.fail("selected coefficient actions materialized a dense reduction")

    monkeypatch.setattr(NumericalGeometry, "_selected_reduction", no_materialization)
    big = 2.0**54
    identified = geometry.reduce([0.0, big, 0.0, -big, 1.0])
    np.testing.assert_array_equal(identified, [0.0, -1.0])
    # The point reproduces the centered index of the full coefficients.
    np.testing.assert_array_equal(geometry.matvec(identified), [-0.5, 0.5, -0.5, 0.5])

    # The tau = 1 bridge maps block effects (N, 0) and (-N, 1) through reduce.
    layout = SimpleNamespace(
        sample=SimpleNamespace(
            design=SimpleNamespace(scale=np.ones(1)),
            grouping=SimpleNamespace(
                blocks=(
                    None,
                    SimpleNamespace(levels=[0, 1]),
                    SimpleNamespace(levels=[0, 1]),
                )
            ),
        ),
        retained_block_indices=(0, 1),
    )
    effects = (np.zeros(0), np.array([big, 0.0]), np.array([-big, 1.0]))
    bridged = _effects_to_identified(geometry, cast(Any, layout), np.zeros(1), effects)
    np.testing.assert_array_equal(bridged, [0.0, -1.0])


def test_compensated_rows_match_exact_sums_under_cancellation() -> None:
    rng = np.random.default_rng(4715462951)
    unit = 2.0**-53
    for _ in range(40):
        r, m = int(rng.integers(1, 6)), int(rng.integers(1, 30))
        witnesses = rng.integers(-3, 4, (r, m)) / rng.integers(1, 7, (r, m))
        dependent = rng.standard_normal(m) * 10.0 ** rng.integers(-5, 18, m)
        kept = rng.standard_normal(r) - witnesses @ dependent
        found = compensated_rows(kept, witnesses, dependent)
        for j in range(r):
            terms = [Fraction(kept[j])] + [
                Fraction(witnesses[j, c]) * Fraction(dependent[c]) for c in range(m)
            ]
            exact = sum(terms, Fraction(0))
            total = float(sum(abs(t) for t in terms))
            n = m + 1
            bound = (
                unit * abs(float(exact)) + 2 * n * (1 + np.log2(n)) * unit**2 * total
            )
            assert abs(Fraction(found[j]) - exact) <= Fraction(bound)


def test_sparse_unit_terms_preserve_dense_compensated_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(geometry_design, "CONTRACTION_PANEL", 1024)
    rng = np.random.default_rng(92345)
    for width in (13, 31, 32, 127, 209):
        witnesses = np.zeros((141, width))
        for row in range(len(witnesses)):
            terms = row % 4
            positions = rng.choice(width, terms, replace=False)
            witnesses[row, positions] = rng.choice([-1.0, 1.0], terms)
        packed = SparseUnitTerms.build(witnesses)
        assert packed is not None
        for magnitude in (1e-308, 1.0, 1e290):
            dep = rng.standard_normal(width) * magnitude
            dep[::11] = -0.0
            kept = rng.standard_normal(len(witnesses)) * magnitude - witnesses @ dep
            kept[::7] = -0.0
            expected = compensated_rows(kept, witnesses, dep)
            found = packed.apply(kept, dep)
            np.testing.assert_array_equal(
                found.view(np.uint64), expected.view(np.uint64)
            )
        witnesses[0, :4] = 1.0
        assert SparseUnitTerms.build(witnesses) is None
        witnesses[0, :4] = [-0.5, 0.0, 0.0, 0.0]
        assert SparseUnitTerms.build(witnesses) is None


def test_single_unit_witness_reduces_with_one_rounded_addition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels = np.tile(np.arange(17), 4)
    groups = np.repeat(np.arange(4), 17)
    design = centered_design(
        cancel.cancel_structure(groups, (levels,)), np.zeros((levels.size, 0))
    )
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_gram.geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    projection = geometry._null_projection
    assert projection is not None
    assert projection.unit_column
    selected = geometry.selected_columns
    assert selected is not None

    def compensated(*_args: object) -> FloatArray:
        raise AssertionError("the single-unit contraction needs no split product")

    monkeypatch.setattr(geometry_design, "compensated_rows", compensated)
    for dependent in (np.nextafter(0.0, 1.0), np.finfo(float).max):
        old = -projection.witnesses[:, 0] * dependent
        old[0] = np.nextafter(old[0], 0.0)
        full = np.zeros(design.n_columns)
        full[selected] = old
        full[projection.dep_indices] = dependent
        want = np.array(
            [
                float(Fraction(value) + Fraction(witness) * Fraction(dependent))
                for value, witness in zip(old, projection.witnesses[:, 0], strict=True)
            ]
        )
        np.testing.assert_array_equal(geometry.reduce(full), want)


def test_symmetric_cholesky_checks_empty_matrix_shape() -> None:
    assert symmetric_cholesky(np.empty((0, 0))).shape == (0, 0)
    with pytest.raises(ValueError, match="square"):
        symmetric_cholesky(np.empty((0, 2)))


def test_selected_transpose_uses_original_product_if_compact_action_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels = np.tile(np.arange(33), 4)
    groups = np.repeat(np.arange(4), 33)
    design = centered_design(
        cancel.cancel_structure(groups, (levels,)),
        np.random.default_rng(121).normal(size=(len(levels), 1)),
    )
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_gram.geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    assert geometry.selected_columns is not None
    assert geometry.nullity == 1
    probe = np.zeros(geometry.n_identified)
    probe[[1, 7, 23]] = [-1e308, 1e308, 1e308]
    dense = geometry.reduction_matrix.T
    original = NumericalGeometry._product
    # The native decision depends on BLAS layout and accumulation order.
    try:
        expected = original(dense, probe)
    except FloatingPointError:
        probe *= 0.5
        expected = original(dense, probe)
    else:
        np.testing.assert_array_equal(geometry.reduce_transpose(probe), expected)

    layouts: list[tuple[int, ...]] = []

    def product(matrix: FloatArray, vector: FloatArray) -> FloatArray:
        layouts.append(matrix.shape)
        if matrix.shape[0] == 1:
            raise FloatingPointError("compact transpose exceeds range")
        return original(matrix, vector)

    monkeypatch.setattr(NumericalGeometry, "_product", staticmethod(product))
    np.testing.assert_array_equal(geometry.reduce_transpose(probe), expected)
    assert layouts == [(1, geometry.n_retained_identified), dense.shape]


def test_split_witness_residual_bounds_cover_multiple_row_panels() -> None:
    shape = (1230, 470)
    rng = np.random.default_rng(191)
    numerators = rng.integers(-(10**8), 10**8, size=shape)
    witnesses = rng.integers(-2, 3, size=(shape[1], 3))
    delta = rng.integers(-3, 4, size=(shape[0], witnesses.shape[1]))
    unit = 2.0**-40
    left = np.asarray(numerators * unit, dtype=np.float64)
    target = np.asarray(((numerators @ witnesses) + delta) * unit, dtype=np.float64)
    tracker = geometry_rank.SelectionTracker()
    result = geometry_rank._split_residual(
        target, left, witnesses.astype(float), tracker
    )
    assert result is not None
    assert tracker.n_split_products == 1
    error, bound = result
    assert np.all(np.abs(error - delta * unit) <= bound)


def test_owned_dense_lu_keeps_the_original_strided_condition_estimate() -> None:
    dimension = 513
    rng = np.random.default_rng(846)
    matrix = rng.normal(size=(dimension, dimension))
    matrix *= np.exp2(rng.integers(-14, 15, size=dimension))[:, None]
    matrix *= np.exp2(rng.integers(-14, 15, size=dimension))[None, :]
    absolute = np.abs(matrix)
    scale = np.sqrt(np.maximum(absolute.max(axis=0), absolute.max(axis=1)))
    equilibrated = matrix / scale[:, None] / scale[None, :]
    lu, pivots = lu_factor(equilibrated, check_finite=False)
    rcond, info = dgecon(lu, float(np.abs(equilibrated).sum(axis=0).max()), norm="1")
    assert info == 0
    actual = factorize(matrix, 0.0)
    np.testing.assert_array_equal(actual.ds, scale)
    np.testing.assert_array_equal(actual.lu[0], lu)
    np.testing.assert_array_equal(actual.lu[1], pivots)
    assert actual.rcond == float(rcond)
    with pytest.raises(SingularJacobianError, match="rcond"):
        factorize(matrix, float(rcond))


def test_owned_dense_lu_leaves_masked_matrix_on_the_original_path() -> None:
    mask = np.zeros((512, 512), dtype=bool)
    mask[0, 1] = True
    matrix: np.ma.MaskedArray[tuple[int, int], np.dtype[np.float64]] = np.ma.array(
        4.0 * np.eye(512), mask=mask
    )
    matrix.data[0, 1] = 8.0
    # The original masked dot acts on the underlying 8 at this coordinate.
    # Writing a division into a new working buffer changes that LAPACK input.
    with pytest.raises(SingularJacobianError, match="rcond"):
        factorize(cast("FloatArray", matrix), 0.15)


@pytest.mark.parametrize("dimension", [511, 512])
def test_zero_scale_failure_releases_the_dense_workspace(dimension: int) -> None:
    matrix = np.eye(dimension)
    matrix[0, 0] = 0.0
    with pytest.raises(SingularJacobianError, match="zero row/column") as error:
        factorize(matrix, 0.0)
    trace = error.value.__traceback__
    while trace is not None and trace.tb_frame.f_code.co_name != "factorize":
        trace = trace.tb_next
    assert trace is not None
    assert "absolute" not in trace.tb_frame.f_locals
