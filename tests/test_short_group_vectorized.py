"""Algebraic and oracle checks for vectorized short-group contractions and handoff."""

from __future__ import annotations

import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe.cancel import cancel_structure
from powermean.fe.geometry import numerical_geometry
from powermean.fe.geometry_checks import GeometryInputs
from powermean.fe.geometry_design import NumericalGeometry
from powermean.fe.geometry_gram import geometry_budget
from powermean.fe.retained import CenteredDesign, centered_design
from powermean.inference.correction import _cancelled_operator as cop
from powermean.inference.correction import short_group as sg
from powermean.inference.correction._inputs import BiasOperatorRequest
from powermean.inference.correction.budget import BiasBounds, reserve_short_group_bias
from powermean.inference.correction.operator import (
    IdentifiedBiasState,
    evaluate_identified_bias_state,
)
from powermean.inference.correction.selector import BiasEvalOptions
from powermean.interface import fe_bias
from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray, NB2Variance
from powermean.results.result import Result
from powermean.solve.factorization import Factor, factorize


@pytest.mark.parametrize(
    ("n_slopes", "n_blocks", "same_vecs"),
    [
        (0, 1, True),
        (2, 0, True),
        (3, 2, True),
        (3, 2, False),
        (1, 3, False),
    ],
)
def test_group_congruence_and_forms_match_pair_reference(
    n_slopes: int, n_blocks: int, same_vecs: bool
) -> None:
    rng = np.random.default_rng(701 + 13 * n_slopes + 5 * n_blocks + int(same_vecs))
    group = np.repeat(np.arange(9), [1, 4, 2, 7, 1, 5, 3, 6, 4])
    perm = rng.permutation(group.size)
    raw_blocks = [
        (np.arange(group.size) * (b + 2) + group) % (4 + b) for b in range(n_blocks)
    ]
    structure = cancel_structure(group[perm], tuple(blk[perm] for blk in raw_blocks))
    slopes = rng.normal(size=(group.size, n_slopes))
    design = centered_design(structure, slopes)
    left = rng.normal(size=group.size)
    right = left if same_vecs else rng.normal(size=group.size)

    actual_cong = cop.group_congruence(design, None, left, right)
    ref_cong = np.zeros((design.n_columns, design.n_columns), dtype=np.float64)
    for pairs in cop._pair_chunks(structure):
        cop._scatter(design, left[pairs.left] * right[pairs.right], pairs, ref_cong)
    np.testing.assert_allclose(actual_cong, ref_cong, rtol=1e-13, atol=1e-13)

    # Also verify diagonal != None stays exact.
    diag = rng.normal(size=group.size)
    with_diag = cop.group_congruence(design, diag, left, right)
    ref_diag = np.zeros_like(ref_cong)
    for pairs in cop._pair_chunks(structure):
        vals = left[pairs.left] * right[pairs.right]
        vals[pairs.diagonal] += diag[pairs.first : pairs.first + pairs.sizes.size]
        cop._scatter(design, vals, pairs, ref_diag)
    np.testing.assert_allclose(with_diag, ref_diag, rtol=1e-13, atol=1e-13)

    # Nonsymmetric matrix forms (with and without gather index).
    mat = rng.normal(size=(design.n_columns, design.n_columns))
    weights = rng.normal(size=group.size)
    own, r_form, l_form = cop.group_forms(design, mat, weights)
    r_only = cop.group_right_form(design, mat, weights)
    np.testing.assert_allclose(r_only, r_form, rtol=1e-14, atol=1e-14)

    # Dense column oracle: B_row_i' M B_row_j using matvec_sorted on unit vectors.
    b_dense = np.column_stack(
        [
            design.matvec_sorted(np.eye(design.n_columns)[col])
            for col in range(design.n_columns)
        ]
    )
    bm = b_dense @ mat
    own_oracle = np.sum(bm * b_dense, axis=1)
    r_oracle = np.zeros(group.size)
    l_oracle = np.zeros(group.size)
    for g in range(structure.n_groups):
        lo, hi = int(structure.segments[g]), int(structure.segments[g + 1])
        bg = b_dense[lo:hi]
        wg = weights[lo:hi]
        r_oracle[lo:hi] = bg @ (mat @ (bg.T @ wg))
        l_oracle[lo:hi] = (wg @ bg @ mat) @ bg.T
    np.testing.assert_allclose(own, own_oracle, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(r_form, r_oracle, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(l_form, l_oracle, rtol=1e-13, atol=1e-13)


def test_factor_inverse_matches_factor_solve_identity_bitwise() -> None:
    rng = np.random.default_rng(912)
    for dim in (1, 7, 65):
        mat = rng.normal(size=(dim, dim)) + (dim + 2.0) * np.eye(dim)
        mat *= np.exp2(rng.integers(-6, 7, size=dim))[:, None]
        factor = factorize(mat, 1e-12)
        expected = factor.solve(np.eye(dim, dtype=np.float64))
        actual = sg._factor_inverse(factor)
        np.testing.assert_array_equal(actual, expected)


def test_selected_short_group_never_materializes_dense_basis_or_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(404)
    g = 8
    pair = np.repeat(np.arange(g * g), 4)
    t_idx = np.tile(np.arange(4), g * g)
    orig = (pair // g) * 4 + t_idx
    dest = (pair % g) * 4 + t_idx
    x = rng.normal(size=(pair.size, 2))
    mu = np.exp(
        0.2 * x[:, 0] - 0.15 * x[:, 1] + 0.1 * np.sin(orig) - 0.1 * np.cos(dest)
    )
    y = rng.poisson(mu).astype(np.float64)

    structure = cancel_structure(pair, (orig, dest))
    design = centered_design(structure, x)
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    assert geometry.selected_columns is not None

    inputs = GeometryInputs(x, np.arange(pair.size, dtype=np.intp), ("x1", "x2"))
    bounds = BiasBounds(1 << 30, 1 << 34)
    theta = np.zeros(geometry.n_identified, dtype=np.float64)
    options = BiasEvalOptions(
        order=OrderScale(1.0, np.ones(2)),
        rcond_min=1e-12,
        bounds=bounds,
    )

    # Compare gathered path against column-loop oracle on NB2(0.7).
    res_gather = sg.bbp_short_group_correction(
        geometry, y, theta, inputs=inputs, variance=NB2Variance(0.7), options=options
    )

    op = evaluate_identified_bias_state(
        geometry,
        y,
        theta,
        inputs=inputs,
        variance=NB2Variance(0.7),
        request=BiasOperatorRequest(bounds=bounds),
    )
    h_inv = sg._factor_inverse(factorize(op.hessian(), 1e-12))
    meat_col, prow_col = sg._meat_and_prow_by_columns(op, h_inv)
    zeta_col = op._zeta_by_columns(res_gather.cov_theta)
    np.testing.assert_allclose(res_gather.meat, meat_col, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        res_gather._p_row.view(), prow_col, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        res_gather._zeta_row.view(), zeta_col, rtol=1e-13, atol=1e-13
    )

    def forbid_dense(_: NumericalGeometry) -> FloatArray:
        pytest.fail("short_group materialized dense basis_matrix or reduction_matrix")

    monkeypatch.setattr(NumericalGeometry, "basis_matrix", property(forbid_dense))
    monkeypatch.setattr(NumericalGeometry, "_selected_reduction", forbid_dense)
    res_checked = sg.bbp_short_group_correction(
        geometry, y, theta, inputs=inputs, variance=NB2Variance(0.7), options=options
    )
    np.testing.assert_allclose(res_checked.corrected, res_gather.corrected, rtol=1e-14)
    assert isinstance(res_checked.operator, IdentifiedBiasState)


@pytest.mark.parametrize(
    ("omega", "tau", "variance"),
    [
        (1.0, 1.0, None),
        (1.0, 1.5, None),
        (1.0, 2.0, None),
        (0.5, 2.0, None),
        (-0.5, 1.5, None),
        (1.0, None, NB2Variance(0.7)),
    ],
)
def test_short_group_handoff_matches_fresh_evaluation_across_families(
    monkeypatch: pytest.MonkeyPatch,
    omega: float,
    tau: float | None,
    variance: NB2Variance | None,
) -> None:
    rng = np.random.default_rng(1207)
    g = 7
    pair = np.repeat(np.arange(g * g), 5)
    t_idx = np.tile(np.arange(5), g * g)
    ot = (pair // g) * 5 + t_idx
    dt = (pair % g) * 5 + t_idx
    x1 = rng.normal(size=pair.size)
    x2 = rng.normal(size=pair.size)
    mu = np.exp(0.3 + 0.25 * x1 - 0.2 * x2 + 0.1 * np.sin(ot) - 0.1 * np.cos(dt))
    y = rng.gamma(shape=3.0, scale=mu / 3.0)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": ot, "dt": dt})

    def run_fit() -> Result:
        if variance is not None:
            return pm.fit(
                "y ~ x1 + x2 | pair + ot + dt",
                data=df,
                omega=omega,
                cancel="pair",
                bias_correction="short_group",
                variance=variance,
            )
        assert tau is not None
        return pm.fit(
            "y ~ x1 + x2 | pair + ot + dt",
            data=df,
            omega=omega,
            tau=tau,
            cancel="pair",
            bias_correction="short_group",
        )

    # Verify handoff runs ZERO extra factorize calls inside short_group.
    sg_factorize_calls = 0

    def counting_factorize(mat: FloatArray, rcond_min: float) -> Factor:
        nonlocal sg_factorize_calls
        sg_factorize_calls += 1
        return factorize(mat, rcond_min)

    monkeypatch.setattr(sg, "factorize", counting_factorize)
    res_handoff = run_fit()
    assert sg_factorize_calls == 0

    # Force fresh evaluation (no handoff) and verify exact agreement.
    monkeypatch.setattr(fe_bias, "_matching_bias_point", lambda *_a, **_k: None)
    res_fresh = run_fit()
    assert sg_factorize_calls == 1

    np.testing.assert_allclose(
        res_handoff.coef().to_numpy(),
        res_fresh.coef().to_numpy(),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        res_handoff.se().to_numpy(),
        res_fresh.se().to_numpy(),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        res_handoff.vcov().to_numpy(),
        res_fresh.vcov().to_numpy(),
        rtol=1e-13,
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# Codex review of PR #45, discussion_r4715485966: regrouped contractions must not
# lose finite cancellation or representable lower-range terms.


def _one_group(levels: list[int], slopes: FloatArray) -> CenteredDesign:
    structure = cancel_structure(
        np.zeros(len(levels), dtype=np.intp), (np.array(levels),)
    )
    return centered_design(structure, slopes)


def test_group_congruence_keeps_finite_cancellation() -> None:
    # Four rows, retained levels (0, 0, 1, 1), rho = (2, -2, -2**54, 2**54) on both
    # sides: the exact level scores and group sum are zero.
    rho = np.array([2.0, -2.0, -(2.0**54), 2.0**54])
    plain = _one_group([0, 0, 1, 1], np.zeros((4, 0)))
    np.testing.assert_array_equal(cop.group_congruence(plain, None, rho, rho), 0.0)
    sloped = _one_group([0, 0, 1, 1], np.array([[1.0], [2.0], [3.0], [4.0]]))
    out = cop.group_congruence(sloped, None, rho, rho)
    # The first level's meat diagonal (exact 0); the regrouped path gave 1.
    assert out[1, 1] == 0.0
    assert out[0, 0] == pytest.approx((2.0**54 - 2.0) ** 2, rel=1e-14)


def test_group_congruence_keeps_lower_range_terms() -> None:
    # Levels (0, 1, 0, 1), x = (2**-75, -2**-75, 0, 0) and
    # rho = (2**-1000, -2**-1000, 2**90, -2**90): the slope/first-level entry is
    # 2**-984 although each rho * x underflows.
    x = np.array([[2.0**-75], [-(2.0**-75)], [0.0], [0.0]])
    rho = np.array([2.0**-1000, -(2.0**-1000), 2.0**90, -(2.0**90)])
    out = cop.group_congruence(_one_group([0, 1, 0, 1], x), None, rho, rho)
    assert out[0, 1] == out[1, 0] == 2.0**-984
    assert out[0, 2] == out[2, 0] == -(2.0**-984)


def test_group_forms_keep_lower_range_weighted_products() -> None:
    # The same rows with weights rho and M = diag(2**200, 0, 0): each w_j x_j
    # underflows, yet sum_j (x_i' M x_j) w_j = 2**-949 is representable.
    x = np.array([[2.0**-75], [-(2.0**-75)], [0.0], [0.0]])
    rho = np.array([2.0**-1000, -(2.0**-1000), 2.0**90, -(2.0**90)])
    design = _one_group([0, 1, 0, 1], x)
    matrix = np.zeros((3, 3))
    matrix[0, 0] = 2.0**200
    expected = np.array([2.0**-949, -(2.0**-949), 0.0, 0.0])
    np.testing.assert_array_equal(cop.group_right_form(design, matrix, rho), expected)
    diagonal, right, left = cop.group_forms(design, matrix, rho)
    np.testing.assert_array_equal(right, expected)
    np.testing.assert_array_equal(left, expected)
    np.testing.assert_array_equal(diagonal, [2.0**50, 2.0**50, 0.0, 0.0])


def _random_design(rng: np.random.Generator) -> CenteredDesign:
    sizes = rng.integers(1, 8, int(rng.integers(5, 40)))
    group = np.repeat(np.arange(sizes.size), sizes)
    n = group.size
    order = rng.permutation(n)
    blocks = (rng.integers(0, 6, n)[order], rng.integers(0, 4, n)[order])
    structure = cancel_structure(group[order], blocks)
    return centered_design(structure, rng.normal(size=(n, 2)))


def test_unproved_groups_take_the_original_per_pair_forms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With a zero tolerance every group with a slope part is unproved and takes
    # the original kernel: the values are its values, bit for bit.
    rng = np.random.default_rng(4715485966)
    monkeypatch.setattr(cop, "REGROUPED_TOLERANCE", 0.0)
    for _ in range(5):
        design = _random_design(rng)
        p, n = design.n_columns, design.structure.n_rows
        matrix, weights = rng.normal(size=(p, p)), rng.normal(size=n)
        original = cop._pair_group_forms(design, matrix, weights, None, full=True)
        for found, expected in zip(
            cop.group_forms(design, matrix, weights), original, strict=True
        ):
            np.testing.assert_array_equal(found, expected)
        np.testing.assert_array_equal(
            cop.group_right_form(design, matrix, weights), original[1]
        )
        u = rng.normal(size=n)
        # Every group unproved: every entry is the original per-pair kernel's, which
        # the diagonal route of group_congruence still runs (a zero diagonal).
        original_meat = cop.group_congruence(design, np.zeros(n), u, u)
        np.testing.assert_array_equal(
            cop.group_congruence(design, None, u, u), original_meat
        )


def test_well_scaled_groups_are_proved() -> None:
    rng = np.random.default_rng(36)
    design = _random_design(rng)
    p, n = design.n_columns, design.structure.n_rows
    matrix, weights = rng.normal(size=(p, p)), rng.normal(size=n)
    assert not cop._regrouped_forms(design, matrix, weights, None, full=True)[3].any()
    u = rng.normal(size=n)
    assert not cop._fast_group_congruence(design, u, rng.normal(size=n))[1].any()


def test_unproved_group_terms_are_summed_with_the_proved_part() -> None:
    # Round 2 of discussion_r4715485966 (VERIFY-SPARSE repro45b_split.py,
    # cong_viol_1_134.npz): group 1 is unproved; its per-pair terms (products near
    # 1.9e22 that cancel to -512) were summed pairwise and apart from the proved
    # part, giving 536870912 and -4096 where the base and the exact values are
    # 536870400 and 0.
    structure = cancel_structure(
        np.array([0, 0, 1, 1, 1, 1, 2]),
        (np.array([0, 1, 1, 1, 1, 0, 1]), np.zeros(7, dtype=np.intp)),
    )
    x = np.array(
        [
            2.305843009213694e18,
            2.305843009213694e18,
            -2.305843009213694e18,
            1.581764761554231e-296,
            -5.556455193454558e-296,
            -5.64045995311129e-296,
            -8.650647854018743e-297,
        ]
    )
    u = np.array(
        [
            -(2.0**-5),
            2.0**-5,
            2.0**-25,
            -(2.0**-25),
            -(2.0**37),
            2.0**37,
            -7.105427357601002e-15,
        ]
    )
    v = np.array(
        [
            -(2.0**34),
            2.0**34,
            -(2.0**37),
            2.0**37,
            2.0**-28,
            -(2.0**-28),
            -3.637978807091713e-12,
        ]
    )
    design = centered_design(structure, x[:, None])
    assert cop._fast_group_congruence(design, u, v)[1].tolist() == [False, True, False]
    out = cop.group_congruence(design, None, u, v)
    np.testing.assert_array_equal(out, cop.group_congruence(design, np.zeros(7), u, v))
    # Here the base's values are also the exact ones.
    assert out[2, 2] == 536870400.0
    assert out[2, 3] == 0.0
    assert out[1, 2] == -536870400.0


def test_entries_of_unproved_groups_are_the_original_kernels() -> None:
    # Round 3 (VERIFY-SPARSE repro45b_r2_worse.py, r2_45b_worse_case.npz): one
    # unproved group of four rows with u = v = 2**65; the round-2 compensated
    # fallback returned a negative meat diagonal, -8.3e34, where the base returns 0.
    # Every entry an unproved group feeds is now the base kernel's, bit for bit.
    structure = cancel_structure(np.repeat([0, 1], 4), (np.zeros(8, dtype=np.intp),))
    x = np.array(
        [
            -0.029222823824545847,
            -12.255750561119608,
            2327.007419697694,
            -2514092.9231035523,
            0.00013652634843487805,
            8.838614124233025e-05,
            -0.000651878913797616,
            -1.1330093055009139e-06,
        ]
    )
    u = np.array(
        [2.0**65] * 4
        + [
            7.450822132463391e-282,
            -5.651525931859733e-281,
            6.565386634159144e-282,
            3.4376322470840055e-281,
        ]
    )
    design = centered_design(structure, x[:, None])
    assert cop._fast_group_congruence(design, u, u)[1][0]
    out = cop.group_congruence(design, None, u, u)
    # The bitwise same-platform base replay is the contract.  The base's value of
    # out[0, 0] itself is platform behavior inherited from the base kernel (0 on
    # Linux x86-64, -1.661534994731145e35 on macOS arm64; exact +1.66e20).
    np.testing.assert_array_equal(out, cop.group_congruence(design, np.zeros(8), u, u))


def test_balanced_design_takes_the_original_kernel_within_the_allowance() -> None:
    # Reviewer comment 7220508053 on PR 45: a balanced design (4,096 groups of
    # four, 200 levels, six slopes, x[:, 0] = (1, -1, 1, -1) per group) on which
    # every group's first score cancels naturally, so no group is proved.  The
    # round-2 fallback held about 98 MiB of concatenated cells and terms against
    # an 81.16 MiB allowance; the original kernel now forms the meat.
    rng = np.random.default_rng(70518)
    groups = np.repeat(np.arange(4096), 4)
    levels = rng.integers(0, 200, groups.size)
    x = rng.normal(size=(groups.size, 6))
    x[:, 0] = np.tile([1.0, -1.0, 1.0, -1.0], 4096)
    y = np.tile([3.0, 3.0, 1.0, 1.0], 4096)
    design = centered_design(cancel_structure(groups, (levels,)), x)
    geometry = numerical_geometry(
        design,
        gram_rtol=1e-12,
        gap_min=10.0,
        max_bytes=geometry_budget(design).prospective_bytes,
        nuisance_basis="exact_selection",
    )
    plan = reserve_short_group_bias(geometry, 6, bounds=BiasBounds(1 << 40, 1 << 62))
    bounds = BiasBounds(plan.total_bytes, plan.work_units)
    options = BiasEvalOptions(
        order=OrderScale(1.0, np.ones(6)), rcond_min=1e-12, bounds=bounds
    )
    inputs = GeometryInputs(x, np.arange(groups.size, dtype=np.intp), tuple("abcdef"))
    theta = np.zeros(geometry.n_identified)
    tracemalloc.start()
    try:
        result = sg.bbp_short_group_correction(
            geometry,
            y,
            theta,
            inputs=inputs,
            variance=NB2Variance(0.7),
            options=options,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= plan.total_bytes
    assert peak <= 32 << 20  # the base kernel's traced peak here is 17.7 MiB
    assert np.isfinite(result.corrected).all()
    rho = np.tile([1.0, 1.0, -1.0, -1.0], 4096) * 0.5882352941176471
    assert cop._fast_group_congruence(design, rho, rho)[1].all()
    np.testing.assert_array_equal(
        cop.group_congruence(design, None, rho, rho),
        cop.group_congruence(design, np.zeros(groups.size), rho, rho),
    )


def _bitwise(a: FloatArray, b: FloatArray) -> bool:
    return bool(np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b)))


def _cancelling(
    rng: np.random.Generator, n_groups: int, k: int, levels: tuple[int, ...], every: int
) -> tuple[CenteredDesign, FloatArray, FloatArray]:
    """Groups of four with distinct signed u and v; every ``every``-th group cancels."""
    group = np.repeat(np.arange(n_groups), 4)
    blocks = tuple(rng.integers(0, size, group.size) for size in levels)
    x = rng.normal(size=(group.size, k))
    u, v = rng.normal(size=group.size), rng.normal(size=group.size)
    for q in range(0, n_groups, every):
        rows = slice(4 * q, 4 * q + 4)
        x[rows, 0] = [1.0, -1.0, 1.0, -1.0]
        u[rows] = v[rows] = [0.59, 0.59, -0.59, -0.59]
    return centered_design(cancel_structure(group, blocks), x), u, v


@pytest.mark.parametrize("restricted", [True, False])
def test_reached_entries_are_the_base_kernels_by_either_route(
    monkeypatch: pytest.MonkeyPatch, restricted: bool
) -> None:
    # Round 4: the reached entries equal the original kernel bit for bit by either
    # route, on a two-block six-slope control (the reviewer's 80k shape scaled
    # down) and on the severe-cancellation fixture padded with singleton groups.
    monkeypatch.setattr(cop, "_restricted_fits", lambda *_: restricted)
    design, u, v = _cancelling(np.random.default_rng(80), 2000, 6, (300, 200), 25)
    unproved = cop._fast_group_congruence(design, u, v)[1]
    assert 70 <= unproved.sum() <= 200
    n = design.structure.n_rows
    out = cop.group_congruence(design, None, u, v)
    reached = np.full_like(out, np.nan)
    cop._base_entries(design, u, v, unproved, reached)
    mask = ~np.isnan(reached)
    original = cop.group_congruence(design, np.zeros(n), u, v)
    assert _bitwise(out[mask], original[mask])
    assert np.allclose(out[~mask], original[~mask], rtol=1e-12, atol=1e-12)

    padded = cancel_structure(
        np.r_[np.repeat([0, 1], 4), np.arange(2, 34)],
        (np.r_[np.zeros(8, dtype=np.intp), np.arange(1, 33)],),
    )
    x = np.r_[
        -0.029222823824545847,
        -12.255750561119608,
        2327.007419697694,
        -2514092.9231035523,
        0.00013652634843487805,
        8.838614124233025e-05,
        -0.000651878913797616,
        -1.1330093055009139e-06,
        np.zeros(32),
    ]
    w = np.r_[
        [2.0**65] * 4,
        [
            7.450822132463391e-282,
            -5.651525931859733e-281,
            6.565386634159144e-282,
            3.4376322470840055e-281,
        ],
        np.zeros(32),
    ]
    fixture = centered_design(padded, x[:, None])
    assert _bitwise(
        cop.group_congruence(fixture, None, w, w),
        cop.group_congruence(fixture, np.zeros(40), w, w),
    )


def test_observable_underflow_takes_the_original_kernels() -> None:
    # Reviewer comment 7221314018 on PR 45: a natural two-group witness padded
    # with 32 singleton groups and levels.  Under np.errstate(under="warn") the
    # kernels must emit what the original emits (one underflow in multiply here)
    # and return its values.
    x = np.r_[[1, -1, 1, -1], [0.103, 0.21, -0.13, 0.811], np.zeros(32)]
    left = np.r_[
        [1, 1, -1, -1], 8e-300 * np.array([0.81, 0.91, 0.72, 0.61]), np.zeros(32)
    ]
    right = np.r_[[1, -2, 3, -4], [1, 1 + 2e-14, 0.4, 1.6], np.zeros(32)]
    levels = np.r_[[0, 0, 0, 0], [1, 2, 1, 2], np.arange(3, 35)]
    group = np.r_[[0] * 4, [1] * 4, np.arange(2, 34)]
    design = centered_design(cancel_structure(group, (levels,)), x[:, None])
    assert cop._fast_group_congruence(design, left, right)[1][0]
    receipts = []
    for diagonal in (None, np.zeros(40)):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with np.errstate(under="warn"):
                out = cop.group_congruence(design, diagonal, left, right)
        receipts.append(([str(w.message) for w in seen], out))
    assert receipts[0][0] == receipts[1][0]
    assert _bitwise(receipts[0][1], receipts[1][1])


def test_restricted_route_scans_only_the_reached_levels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reviewer comment 7221314018 on PR 45, scaled: five unproved groups among
    # 12,500 made every chunk's pairs reach the cell selection; the reached levels
    # are now selected in row coordinates first.
    rng = np.random.default_rng(5)
    design, u, v = _cancelling(rng, 12_500, 3, (500, 400), 2_500)
    unproved = cop._fast_group_congruence(design, u, v)[1]
    assert unproved.sum() == 5
    scanned = [0]
    add_cells = cop._add_cells

    def counted(acc: Any, wanted: Any, cells: Any, weights: Any) -> None:
        scanned[0] += cells.size
        add_cells(acc, wanted, cells, weights)

    monkeypatch.setattr(cop, "_add_cells", counted)
    out = np.zeros((design.n_columns, design.n_columns))
    cop._base_entries(design, u, v, unproved, out)
    pairs = int(np.sum(design.structure.counts**2))
    full = pairs * (2 * 2 + 2 * 3 * 2)  # every pair: level pairs and slope/level cells
    assert scanned[0] <= full // 10
