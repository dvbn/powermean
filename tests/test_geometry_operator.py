"""Exact reference checks for original-operator projection evidence."""

import sys
from fractions import Fraction as Q

import numpy as np
import pytest
from test_geometry_sparse import _original_columns, _original_gram

from powermean.data.collinearity_numeric import norm
from powermean.fe import geometry as geometry_module
from powermean.fe.admission_incidence import quotient_rank
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import cancel_structure, to_original
from powermean.fe.geometry import _operator_geometry, numerical_geometry
from powermean.fe.geometry_checks import GeometryInputs, check_geometry
from powermean.fe.geometry_deferred import selected_null_basis
from powermean.fe.geometry_design import OperatorProof
from powermean.fe.geometry_errors import GeometryAdmissionError, GeometryBudgetError
from powermean.fe.geometry_gram import (
    assembled_gram,
    geometry_budget,
    geometry_gram,
    reserve_operator_geometry,
)
from powermean.fe.geometry_operator import (
    original_operator_bounds,
    projected_slope_bounds,
    retained_norm_bounds,
)
from powermean.fe.geometry_proof import _old_schur_error, prove_operator_geometry
from powermean.fe.geometry_rank import SelectionTracker, _spectral_rank
from powermean.fe.geometry_sparse import (
    one_block_cross_rounding,
    one_block_gram_rounding,
    one_block_tree_bound,
)
from powermean.fe.geometry_storage import _build_record
from powermean.fe.retained import centered_design


def _fixture(seed: int, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    counts = [4, 3, 5, 4, 6]
    groups = np.repeat([50, 10, 90, 20, 70], counts)
    levels = rng.integers(100, 105, size=len(groups))
    slopes = rng.normal(size=(len(groups), 3)) * scale
    order = rng.permutation(len(groups))
    structure = cancel_structure(
        groups[order], (levels[order],), positions=100 + 3 * order
    )
    return centered_design(structure, slopes[order])


def _product(a, b):
    return [
        [
            sum((x * y for x, y in zip(row, col, strict=True)), Q(0))
            for col in zip(*b, strict=True)
        ]
        for row in a
    ]


def _transpose(a):
    return [list(row) for row in zip(*a, strict=True)]


def _solve(a, b):
    n = len(a)
    rows = [list(row) + list(rhs) for row, rhs in zip(a, b, strict=True)]
    for j in range(n):
        pivot = rows[j][j]
        assert pivot > 0
        rows[j] = [value / pivot for value in rows[j]]
        for i in range(n):
            if i == j:
                continue
            factor = rows[i][j]
            rows[i] = [x - factor * y for x, y in zip(rows[i], rows[j], strict=True)]
    return [row[n:] for row in rows]


def _assert_psd(a):
    a = [row.copy() for row in a]
    for j in range(len(a)):
        pivot = a[j][j]
        assert pivot >= 0
        if pivot == 0:
            assert all(a[i][j] == 0 for i in range(j + 1, len(a)))
            continue
        for i in range(j + 1, len(a)):
            for k in range(j + 1, len(a)):
                a[i][k] -= a[i][j] * a[j][k] / pivot


def _squared_norm(a):
    return sum((value * value for row in a for value in row), Q(0))


def _small_reference(design, quotient, active):
    r = _original_columns(design.structure, quotient.kept)
    x = [
        [Q(float(value)) for value in row] for row in design.centered_slopes[:, active]
    ]
    gram = _product(_transpose(r), r)
    cross = _product(_transpose(r), x)
    coefficients = _solve(gram, cross)
    xx = _product(_transpose(x), x)
    removed = _product(_transpose(cross), coefficients)
    schur = [
        [a - b for a, b in zip(row, other, strict=True)]
        for row, other in zip(xx, removed, strict=True)
    ]
    means = [[Q(0) for _ in active] for _ in x]
    for g in range(design.structure.n_groups):
        rows = np.flatnonzero(design.structure.sorted_codes == g).tolist()
        average = [sum(x[i][j] for i in rows) / len(rows) for j in range(len(active))]
        for row in rows:
            means[row] = average
    return xx, schur, coefficients, x, means


@pytest.mark.parametrize("seed", [2, 7, 19])
def test_retained_norms_enclose_original_column_norms(seed):
    design = _fixture(seed)
    structure = design.structure
    rounding = one_block_gram_rounding(structure)
    assert rounding is not None
    bounds = retained_norm_bounds(structure, rounding, WorkLog())
    assert bounds is not None
    exact = _original_gram(structure, tuple(range(structure.block_sizes[0])))
    for i in range(len(exact)):
        assert Q(float(bounds.diagonal_low.view()[i])) <= exact[i][i]
        assert exact[i][i] <= Q(float(bounds.diagonal_high.view()[i]))


@pytest.mark.parametrize("scale", [1.0, 2.0**20, 2.0**-20])
@pytest.mark.parametrize("seed", [2, 7, 19])
def test_joint_projection_proves_original_schur_interval(seed, scale):
    design = _fixture(seed, scale)
    structure = design.structure
    quotient = quotient_rank(structure, WorkLog())
    rounding = one_block_gram_rounding(structure)
    tree = one_block_tree_bound(structure, quotient)
    assert rounding is not None
    assert tree is not None
    work = WorkLog()
    column = retained_norm_bounds(structure, rounding, work)
    assert column is not None
    retained_top = float(2 * column.diagonal_high.view().max())
    active = np.array([0, 2], dtype=np.intp)
    bounds = projected_slope_bounds(
        design,
        quotient,
        active,
        mu=tree.retained_min_low,
        retained_top=retained_top,
        rounding=rounding,
        work=work,
    )
    assert bounds is not None
    xx, schur, coefficients, x, means = _small_reference(design, quotient, active)
    assert _squared_norm(x) <= Q(bounds.slope_norm_high) ** 2
    assert _squared_norm(means) <= Q(bounds.cancelled_mean_norm_high) ** 2
    assert _squared_norm(coefficients) <= Q(bounds.coefficient_norm_high) ** 2
    gram_error = [
        [Q(float(v)) - ref for v, ref in zip(row, other, strict=True)]
        for row, other in zip(bounds.slope_gram.view(), xx, strict=True)
    ]
    assert _squared_norm(gram_error) <= Q(bounds.slope_gram_error_high) ** 2
    observed = [[Q(float(v)) for v in row] for row in bounds.residual_gram.view()]
    lower = [
        [
            schur[i][j] - observed[i][j] + (Q(bounds.schur_error_high) if i == j else 0)
            for j in range(len(active))
        ]
        for i in range(len(active))
    ]
    upper = [
        [
            observed[i][j]
            - schur[i][j]
            + (Q(bounds.residual_gram_error_high) if i == j else 0)
            for j in range(len(active))
        ]
        for i in range(len(active))
    ]
    _assert_psd(lower)
    _assert_psd(upper)
    assert any(
        count.name == "operator_projection_absorb" and count.completed == 1
        for count in work.snapshot().counts
    )


def test_original_checks_cover_disconnected_and_annihilated_levels():
    structure = cancel_structure([0, 0, 1, 1, 2, 2, 2], ([4, 7, 10, 20, 30, 30, 30],))
    design = centered_design(structure, np.empty((structure.n_rows, 0)))
    quotient = quotient_rank(structure, WorkLog())
    rounding = one_block_gram_rounding(structure)
    assert rounding is not None
    columns = retained_norm_bounds(structure, rounding, WorkLog())
    assert columns is not None
    bounds = original_operator_bounds(design, quotient, columns, 1e-12, WorkLog())
    assert bounds is not None
    kept = set(quotient.kept)
    for c, witness in enumerate(quotient.witnesses):
        if c in kept or not witness:
            continue
        unit = np.zeros(design.n_columns)
        unit[c] = 1.0
        reconstruction = np.zeros_like(unit)
        for pos, numerator, denominator in witness:
            reconstruction[quotient.kept[pos]] = numerator / denominator
        own = design.matvec_sorted(unit)
        actual = norm(own - design.matvec_sorted(reconstruction), "residual") / norm(
            own, "own"
        )
        assert actual <= bounds[1]
        null = unit - reconstruction
        assert not np.any(design.matvec_sorted(null))
    assert bounds[0] == 0.0


def test_projection_without_slopes_does_not_run_an_absorber():
    design = _fixture(2)
    quotient = quotient_rank(design.structure, WorkLog())
    rounding = one_block_gram_rounding(design.structure)
    assert rounding is not None
    work = WorkLog()
    bounds = projected_slope_bounds(
        design,
        quotient,
        np.zeros(0, dtype=np.intp),
        mu=1.0,
        retained_top=1.0,
        rounding=rounding,
        work=work,
    )
    assert bounds is not None
    assert bounds.absorber_status == "not_needed"
    assert not work.snapshot().counts


def _admission_fixture(seed, levels=7, slopes=3):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(max(30, levels * 3)), 4)
    retained = rng.integers(0, levels, len(groups))
    # Retain every declared level and keep the first-occurrence code contract.
    retained[:levels] = np.arange(levels)
    raw = rng.normal(size=(len(groups), slopes))
    positions = 1000 + 3 * rng.permutation(len(groups))
    structure = cancel_structure(groups, (retained,), positions=positions)
    return centered_design(structure, raw), raw, positions


@pytest.mark.parametrize("seed", [1, 7, 22])
def test_operator_record_matches_full_rank_and_original_maps(seed):

    design, raw, positions = _admission_fixture(seed)
    work = WorkLog()
    quotient = quotient_rank(design.structure, work)
    geometry = _operator_geometry(
        design,
        (quotient, work),
        (1e-12, 1.0, 1 << 30),
        np.arange(design.n_slopes),
        SelectionTracker(),
    )
    assert geometry is not None
    assert isinstance(geometry.selected_proof, OperatorProof)
    assert not geometry.materialization_work.counts
    check_geometry(
        geometry, GeometryInputs(raw, positions, ("x1", "x2", "x3")), max_bytes=1 << 30
    )
    assert not geometry.materialization_work.counts
    gram = geometry_gram(design, max_bytes=1 << 30)[0]
    _, _, null, _, _ = _spectral_rank(gram, 1e-12, 1.0, "test")
    assert int((~null).sum()) == geometry.n_identified
    eig = np.linalg.eigvalsh(gram)
    proof = geometry.selected_proof
    assert proof.full_min_low <= eig[~null].min()
    assert np.max(np.abs(eig[null]), initial=0.0) <= proof.delta_full
    assert geometry.passes.selection.n_assembled_gram_attempts == 0
    assert geometry.passes.selection.n_canonical_gram_builds == 0
    assert geometry.budget.gram_bytes == 0
    assert geometry.budget.eigensolver_bytes == 0
    assert np.array_equal(geometry.gram, gram)
    columns = geometry.selected_columns
    assert columns is not None
    assert np.array_equal(geometry.identified_gram, gram[np.ix_(columns, columns)])
    expected_null = selected_null_basis(
        design.n_slopes, quotient, columns, design.n_columns
    )
    assert np.array_equal(geometry.null_basis, expected_null)
    full = np.random.default_rng(seed + 100).normal(size=design.n_columns)
    assert np.allclose(
        geometry.reduction_matrix @ full, geometry.reduce(full), rtol=1e-14, atol=1e-14
    )
    assert np.allclose(
        geometry.basis_matrix @ geometry.reduce(full),
        geometry.project_full(full),
        rtol=1e-14,
        atol=1e-14,
    )
    counts = {
        count.name: count.completed for count in geometry.materialization_work.counts
    }
    assert counts["geometry_gram_materialization"] == 2
    assert counts["geometry_identified_gram_materialization"] == 1
    assert counts["geometry_null_basis_materialization"] == 1
    assert counts["geometry_basis_materialization"] == 1
    assert counts["geometry_reduction_materialization"] == 1
    assert not geometry.gram.flags.writeable


def test_large_clear_design_uses_operator_route_without_dense_views():

    design, raw, _ = _admission_fixture(32, levels=1040)
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=1.0,
        max_bytes=1 << 30,
        nuisance_basis="exact_selection",
        original_slopes=raw,
    )
    assert isinstance(geometry.selected_proof, OperatorProof)
    assert not geometry.materialization_work.counts
    assert geometry.retained_bytes < 8 * design.n_columns**2


@pytest.fixture
def pair_ineligible_operator_design():
    # One large cancelled group identifies one retained contrast and one
    # independent slope. Singleton cancelled groups add exactly null axes.
    large, levels = 1024, 1000
    cancelled = np.r_[np.zeros(large, dtype=int), np.arange(1, levels - 1)]
    retained = np.r_[np.arange(large) % 2, np.arange(2, levels)]
    raw = np.r_[np.tile([1.0, 1.0, -1.0, -1.0], large // 4), np.zeros(levels - 2)]
    design = centered_design(cancel_structure(cancelled, (retained,)), raw[:, None])
    return design, raw[:, None]


def test_canonical_operator_admits_pair_ineligible_design(
    pair_ineligible_operator_design,
    monkeypatch,
):
    design, raw = pair_ineligible_operator_design
    events = []
    reserve_operator = geometry_module.reserve_operator_geometry
    pair_assembly_available = geometry_module._pair_assembly_available

    def reserve(*args, **kwargs):
        budget = reserve_operator(*args, **kwargs)
        events.append("reserve")
        return budget

    def pair_check(*args):
        events.append("pair_check")
        return pair_assembly_available(*args)

    monkeypatch.setattr(geometry_module, "reserve_operator_geometry", reserve)
    monkeypatch.setattr(geometry_module, "_pair_assembly_available", pair_check)
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-10,
        gap_min=1.0,
        max_bytes=sys.maxsize,
        nuisance_basis="exact_selection",
        original_slopes=raw,
    )
    assert events == ["reserve", "pair_check", "reserve"]
    assert isinstance(geometry.selected_proof, OperatorProof)
    assert geometry.n_identified == 2
    assert geometry.kept_slope_indices.tolist() == [0]
    assert geometry.block_ranks == (1,)
    check_geometry(
        geometry,
        GeometryInputs(raw, design.structure.positions, ("x",)),
        max_bytes=sys.maxsize,
    )
    assert not geometry.materialization_work.counts


def test_canonical_operator_keeps_existing_type_and_budget_boundaries(
    pair_ineligible_operator_design,
):
    design, raw = pair_ineligible_operator_design

    class ForwardingDesign:
        def __getattr__(self, name):
            return getattr(design, name)

    options = {
        "gram_rtol": 1e-10,
        "gap_min": 1.0,
        "nuisance_basis": "exact_selection",
        "original_slopes": raw,
    }
    with pytest.raises(TypeError, match="design must come from centered_design"):
        numerical_geometry(ForwardingDesign(), max_bytes=sys.maxsize, **options)
    with pytest.raises(GeometryBudgetError) as caught:
        numerical_geometry(design, max_bytes=8_000_000, **options)
    assert caught.value.prospective_bytes == geometry_budget(design).prospective_bytes


@pytest.mark.parametrize("policy", [{"under": "warn"}, {"divide": "raise"}, {}])
def test_canonical_operator_decline_keeps_dense_route(
    pair_ineligible_operator_design,
    policy,
):
    design, raw = pair_ineligible_operator_design
    with np.errstate(**policy):
        geometry = numerical_geometry(
            design,
            gram_rtol=1e-10 if policy else 5e-11,
            gap_min=1.0,
            max_bytes=sys.maxsize,
            nuisance_basis="exact_selection",
            original_slopes=raw,
        )
    assert not isinstance(geometry.selected_proof, OperatorProof)
    assert geometry.n_identified == 2
    assert geometry.passes.selection.n_assembled_gram_attempts == 1
    assert geometry.passes.selection.n_canonical_gram_builds == 1


def test_operator_quotient_reservation_declines_before_proof_work():
    design = _fixture(7)
    work = WorkLog()
    quotient = quotient_rank(design.structure, work)
    preliminary = reserve_operator_geometry(
        design, 1 << 30, n_kept=0, n_dependent=0
    ).prospective_bytes
    dependent = sum(
        bool(witness)
        for column, witness in enumerate(quotient.witnesses)
        if column not in quotient.kept
    )
    complete = reserve_operator_geometry(
        design, 1 << 30, n_kept=quotient.rank, n_dependent=dependent
    ).prospective_bytes
    assert complete > preliminary
    tracker = SelectionTracker()
    assert (
        _operator_geometry(
            design,
            (quotient, work),
            (1e-9, 1.0, preliminary),
            np.arange(design.n_slopes),
            tracker,
        )
        is None
    )
    assert not tracker.operator_work.snapshot().counts


def test_both_reservations_refused_report_the_existing_dense_requirement():
    design, raw, _ = _admission_fixture(32, levels=1040)
    with pytest.raises(GeometryBudgetError) as caught:
        numerical_geometry(
            design,
            gram_rtol=1e-9,
            gap_min=1.0,
            max_bytes=1,
            nuisance_basis="exact_selection",
            original_slopes=raw,
        )
    assert caught.value.prospective_bytes == geometry_budget(design).prospective_bytes
    assert caught.value.max_bytes == 1


def test_operator_proof_declines_a_slope_in_the_retained_span():

    groups = np.repeat(np.arange(20), 3)
    retained = np.tile([0, 1, 2], 20)
    rng = np.random.default_rng(98)
    raw = retained.astype(float) + rng.normal(size=len(groups)) * 2.0**-27
    structure = cancel_structure(groups, (retained,))
    design = centered_design(structure, raw[:, None])
    quotient = quotient_rank(structure, WorkLog())
    assert (
        prove_operator_geometry(
            design, quotient, np.array([0]), (1e-12, 1.0), SelectionTracker()
        )
        is None
    )


@pytest.mark.parametrize("seed", [2, 7, 19])
@pytest.mark.parametrize("scale", [1.0, 2.0**20, 2.0**-20])
def test_old_eigenprojection_is_inside_original_schur_error(seed, scale):
    design = _fixture(seed, scale)
    original = design.structure
    groups = np.concatenate(
        [original.cancel_codes, np.arange(original.n_groups, original.n_groups + 10)]
    )
    retained = np.concatenate(
        [
            original.retained_sorted_codes[0][original.inverse],
            np.arange(original.block_sizes[0], original.block_sizes[0] + 10),
        ]
    )
    raw = np.vstack(
        [to_original(original, design.centered_slopes), np.zeros((10, design.n_slopes))]
    )
    design = centered_design(cancel_structure(groups, (retained,)), raw)
    structure = design.structure
    quotient = quotient_rank(structure, WorkLog())
    tree = one_block_tree_bound(structure, quotient)
    rounding = one_block_gram_rounding(structure)
    assert tree is not None
    assert rounding is not None
    norms = retained_norm_bounds(structure, rounding, WorkLog())
    assert norms is not None
    retained_top = np.nextafter(2 * norms.diagonal_high.view().max(), np.inf)
    active = np.arange(design.n_slopes)
    projection = projected_slope_bounds(
        design,
        quotient,
        active,
        mu=tree.retained_min_low,
        retained_top=retained_top,
        rounding=rounding,
        work=WorkLog(),
    )
    assert projection is not None
    cross = one_block_cross_rounding(
        rounding,
        projection.slope_norm_high,
        projection.cancelled_mean_norm_high,
        n_slopes=design.n_slopes,
        n_levels=structure.block_sizes[0],
    )
    assert cross is not None
    error = _old_schur_error(
        projection,
        mu=tree.retained_min_low,
        retained_top=retained_top
        + max(rounding.canonical_norm_high, rounding.assembled_norm_high),
        retained_error=max(rounding.canonical_norm_high, rounding.assembled_norm_high),
        cross_error=max(cross.canonical_norm_high, cross.assembled_norm_high),
        levels=structure.block_sizes[0],
        rank=quotient.rank,
    )
    _, exact, *_ = _small_reference(design, quotient, active)
    assembled = assembled_gram(design, max_bytes=1 << 30)
    assert assembled is not None
    for gram in (geometry_gram(design, max_bytes=1 << 30)[0], assembled[0]):
        k = design.n_slopes
        values, vectors = np.linalg.eigh(gram[k:, k:])
        kept = values > 1e-12 * values.max()
        removed = (vectors[:, kept].T @ gram[:k, k:].T) / np.sqrt(values[kept])[:, None]
        schur = gram[:k, :k] - removed.T @ removed
        schur = (schur + schur.T) * 0.5
        discrepancy = [
            [Q(float(v)) - ref for v, ref in zip(row, other, strict=True)]
            for row, other in zip(schur, exact, strict=True)
        ]
        assert _squared_norm(discrepancy) <= Q(float(error)) ** 2


def test_required_floor_can_use_more_than_half_the_tree_bound():
    design = _fixture(7)
    structure = design.structure
    quotient = quotient_rank(structure, WorkLog())
    tree = one_block_tree_bound(structure, quotient)
    assert tree is not None
    stored = to_original(structure, design.centered_slopes)
    scale = np.sqrt(0.75 * tree.retained_min_low / (2e-9 * np.sum(stored**2)))
    scaled = centered_design(structure, stored * scale)
    result = prove_operator_geometry(
        scaled, quotient, np.arange(scaled.n_slopes), (1e-9, 1.0), SelectionTracker()
    )
    assert result is not None
    proof = result[0]
    assert proof.full_min_low > 0.5 * tree.retained_min_low
    assert proof.full_min_low >= 2e-9 * proof.top_high
    gram = geometry_gram(scaled, max_bytes=1 << 30)[0]
    columns = list(proof.columns)
    assert (
        np.linalg.eigvalsh(gram[np.ix_(columns, columns)]).min()
        >= proof.selected_min_low
    )


def test_no_active_slope_margin_never_exceeds_exact_retained_eigenvalue():
    structure = cancel_structure([0, 0], ([0, 1],))
    design = centered_design(structure, np.empty((2, 0)))
    quotient = quotient_rank(structure, WorkLog())
    result = prove_operator_geometry(
        design,
        quotient,
        np.array([], dtype=np.intp),
        (0.1249999999999989, 1.0),
        SelectionTracker(),
    )
    assert result is not None
    proof = result[0]
    assert proof.selected_min_low == proof.full_min_low == proof.ret_min_low
    assert Q(proof.selected_min_low) <= Q(1, 2)


@pytest.mark.parametrize("raw_columns", [0, 2])
def test_no_active_slope_boundary_keeps_admission_with_valid_bound(raw_columns):
    # Exact kept Gram: 1.5*I - 11'/1039, with minimum eigenvalue exactly 1/2.
    groups = np.concatenate(
        [np.zeros(1039, dtype=int), np.repeat(np.arange(1, 1040), 2)]
    )
    levels = np.concatenate(
        [
            np.arange(1039),
            np.column_stack([np.arange(1039), np.full(1039, 1039)]).ravel(),
        ]
    )
    structure = cancel_structure(groups, (levels,))
    raw = (
        np.empty((len(groups), 0))
        if raw_columns == 0
        else np.column_stack([np.ones(len(groups)), groups])
    )
    names = () if raw_columns == 0 else ("constant", "group_constant")
    design = centered_design(structure, raw)
    controls = (8.020528567676312e-05, 1.0, 1 << 26)
    if raw_columns == 0:
        geometry = numerical_geometry(
            design,
            gram_rtol=controls[0],
            gap_min=controls[1],
            max_bytes=controls[2],
            nuisance_basis="exact_selection",
            original_slopes=raw,
        )
    else:
        # The public slope precheck deliberately declines all-zero columns.
        # Exercise the factory's distinct raw-K>0, active-K=0 case directly;
        # this regression must not broaden public eligibility.
        work = WorkLog()
        geometry = _operator_geometry(
            design,
            (quotient_rank(structure, work), work),
            controls,
            np.array([], dtype=np.intp),
            SelectionTracker(),
        )
        assert geometry is not None
    proof = geometry.selected_proof
    assert isinstance(proof, OperatorProof)
    assert geometry.n_slopes_identified == 0
    assert proof.selected_min_low == proof.full_min_low == proof.ret_min_low
    assert Q(proof.selected_min_low) <= Q(1, 2)
    checked = check_geometry(
        geometry, GeometryInputs(raw, structure.positions, names), max_bytes=1 << 26
    )
    assert checked.identification_status == "original_space_checked_candidate"
    assert not geometry.materialization_work.counts


def test_no_active_slope_validator_rejects_an_inflated_factory_bound():
    structure = cancel_structure([0, 0], ([0, 1],))
    raw = np.empty((2, 0))
    design = centered_design(structure, raw)
    work = WorkLog()
    quotient = quotient_rank(structure, work)
    geometry = _operator_geometry(
        design,
        (quotient, work),
        (0.1249999999999989, 1.0, 1 << 26),
        np.array([], dtype=np.intp),
        SelectionTracker(),
    )
    assert geometry is not None
    proof = geometry.selected_proof
    assert isinstance(proof, OperatorProof)
    fields = {field: getattr(proof, field) for field in proof.__slots__}
    fields["full_min_low"] = fields["selected_min_low"] = np.nextafter(
        proof.ret_min_low, np.inf
    )
    object.__setattr__(
        geometry, "_selected_proof", _build_record(OperatorProof, **fields)
    )
    with pytest.raises(GeometryAdmissionError, match="Gram candidate rank disagrees"):
        check_geometry(
            geometry, GeometryInputs(raw, structure.positions, ()), max_bytes=1 << 26
        )
