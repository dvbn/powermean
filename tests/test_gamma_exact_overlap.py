"""Exact balance and diagnostic binding for a Gamma overlap witness."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from powermean.data.weights import ObservationWeights
from powermean.fe.certificate_basis import certificate_basis, positive_support
from powermean.fe.groups import encode_blocks
from powermean.model.variance import PowerVariance
from powermean.results.retained_gamma import RetainedGammaProblem, snapshot_gamma_result
from powermean.results.retained_inputs import ProblemIdentityMap
from powermean.solve import support_gamma
from powermean.solve import support_gamma_repair
from powermean.solve.support_gamma import (
    ALL_POSITIVE,
    BASELINE,
    EXACT_OVERLAP,
    GammaProblem,
    GammaResult,
    Solve,
)
from powermean.solve.support_gamma_lp import LPReport
from powermean.solve.support_gamma_overlap import GammaOverlap
from powermean.solve.support_gamma_repair import _balances, _repair
from powermean.solve.compact_assembly import CompactEntries
from powermean.solve.reduced_joint_direction import _schur_step


def _problem(slope, response, weights, *blocks):
    positions = np.arange(len(slope))
    named = tuple(f"block_{j}" for j in range(len(blocks)))
    grouping = encode_blocks(blocks, names=named, positions=positions)
    return GammaProblem(
        np.array(response, dtype=float),
        np.array(slope, dtype=float)[:, None],
        ("x",),
        grouping,
        positions,
        ObservationWeights(weights, "analytic"),
        np.zeros(len(slope)),
        PowerVariance(2),
        1.0,
    )


@pytest.mark.parametrize("omega", [-1.0, -0.5, 0.5, 2.0])
def test_positive_transformed_outcomes_prove_overlap_at_nonunit_orders(omega):
    problem = replace(
        _problem(
            [0, 1, 0, 1], [0.5, 1, 2, 4], [1, 2, 3, 4], [0, 0, 1, 1], [0, 1, 0, 1]
        ),
        omega=omega,
    )
    result = support_gamma.analyze_recession(problem, BASELINE)
    assert result.status == "no_recession"
    assert result.reason == ALL_POSITIVE
    assert result.attempts == 0


def test_exact_overlap_checks_original_columns_and_owns_its_loadings():
    numerators = np.array([3, 6], dtype=np.int64)
    overlap = GammaOverlap(numerators, 4)
    numerators[0] = 0
    assert not overlap.numerators.flags.writeable
    sample = _problem([0, 0.5, 0.25], [1, 1, 0], [0.5, 1.25, 0.5], [0, 0, 0])
    assert overlap.verifies(sample)
    changed = _problem(
        [0, 0.5, 0.25], [1, 1, 0], [0.5, 1.25, 0.5], [0, 0, 0], [0, 1, 0]
    )
    assert not overlap.verifies(changed)


def test_exact_overlap_rejects_rounded_balance_at_a_true_recession_boundary():
    ulp = 2.0**-53
    sample = _problem(
        [1, 1, 1, 1 - ulp, 0, ulp, 2, 2],
        [1, 1, 1, 1, 0, 0, 0, 0],
        np.ones(8),
        np.zeros(8, dtype=int),
    )
    overlap = GammaOverlap(np.array([2, 2, 2, 2], dtype=np.int64), 1)
    assert not overlap.verifies(sample)


def test_exact_overlap_handles_products_and_group_sums_beyond_int64():
    sample = _problem(
        [2.0**61, 2.0**61, 2.0**61],
        [1, 1, 0],
        [2.0**61, 2.0**61, 2.0**61],
        [0, 0, 0],
    )
    overlap = GammaOverlap(np.array([2**61, 2**62], dtype=np.int64), 1)
    assert overlap.verifies(sample)
    unequal = GammaOverlap(np.array([2**61, 2**62 + 1], dtype=np.int64), 1)
    assert not unequal.verifies(sample)


def test_exact_overlap_retains_original_limit_and_rejects_mismatched_claims():
    sample = _problem([0, 1, 0.5], [1, 1, 0], [1, 1, 1], [0, 0, 0])
    limited = LPReport(
        "negative", BASELINE, 2, 3, status=1, success=False,
        iterations=BASELINE.max_iterations,
    )
    witness = GammaOverlap(np.array([3, 3], dtype=np.int64), 2)
    result = GammaResult(sample, BASELINE, (Solve(limited),), EXACT_OVERLAP, witness)
    assert result.status == "no_recession"
    assert result.attempts == 1 and result.solves[0].report is limited
    assert result.witness is None
    retained = snapshot_gamma_result(result)
    assert retained.solves[0].report.status == 1 and retained.overlap is witness

    bad = GammaOverlap(np.array([3, 4], dtype=np.int64), 2)
    with pytest.raises(ValueError, match="does not balance"):
        GammaResult(sample, BASELINE, (Solve(limited),), EXACT_OVERLAP, bad)
    with pytest.raises(ValueError, match="own witness"):
        GammaResult(sample, BASELINE, (Solve(limited),), EXACT_OVERLAP)


@pytest.mark.parametrize("mapped", [False, True], ids=["standalone", "mapped"])
def test_retained_overlap_uses_bound_positive_row_order(mapped):
    sample = _problem([0, 0.5, 0.25], [1, 1, 0], [0.5, 1.25, 0.5], [0, 0, 0])
    reordered = _problem([0.5, 0, 0.25], [1, 1, 0], [1.25, 0.5, 0.5], [0, 0, 0])
    limited = LPReport("negative", BASELINE, 2, 3, status=1, success=False)
    witness = GammaOverlap(np.array([3, 6], dtype=np.int64), 4)
    assert witness.verifies(sample) and not witness.verifies(reordered)
    result = GammaResult(sample, BASELINE, (Solve(limited),), EXACT_OVERLAP, witness)
    problem_map = ProblemIdentityMap() if mapped else None
    retained = snapshot_gamma_result(
        result,
        problem_snapshot=RetainedGammaProblem.from_problem(reordered),
        problem_map=problem_map,
    )
    assert retained.overlap is witness and retained.status == "no_recession"
    assert retained.solves[0].report.status == 1
    np.testing.assert_array_equal(retained.problem.design, sample.design)
    np.testing.assert_array_equal(retained.problem.weights.values, sample.weights.values)
    np.testing.assert_array_equal(retained.problem.positions, sample.positions)
    if mapped:
        shared = snapshot_gamma_result(result, problem_map=problem_map)
        assert retained.problem is shared.problem


@pytest.mark.parametrize("boundary", [False, True], ids=["finite", "recession"])
def test_analysis_recovers_only_an_exactly_balanced_support(monkeypatch, boundary):
    edge = 2.0**-50
    slope = [1 - edge, 1, 0, 2 + edge] if boundary else [0, 1, 0.5, 0.5]
    sample = _problem(slope, [1, 1, 0, 0], [1, 1, 1, 1], [0] * 4, [0] * 4)
    limited = LPReport(
        "negative", BASELINE, 2, 6, status=1, success=False,
        iterations=BASELINE.max_iterations,
    )
    monkeypatch.setattr(support_gamma, "_solve", lambda *_: Solve(limited))

    result = support_gamma.analyze_recession(sample, BASELINE)

    assert result.attempts == 1 and result.solves[0].report is limited
    if boundary:
        assert result.status == "inconclusive" and result.overlap is None
    else:
        assert result.status == "no_recession" and result.reason == EXACT_OVERLAP


def test_sparse_chart_repairs_residuals_with_four_crossed_blocks():
    rows = np.arange(32, dtype=np.int64)
    groups = tuple((rows >> j) & 1 for j in range(4))
    slopes = (rows >> 4,)
    target = _balances(slopes, groups, (2,) * 4, np.full(32, 8, dtype=np.int64))
    proposed = np.full(32, 8, dtype=np.int64)
    proposed[0] -= 1
    proposed[18] += 1
    before = _balances(slopes, groups, (2,) * 4, proposed)
    residual = [a - b for a, b in zip(target, before, strict=True)]
    assert any(residual)

    answer = _repair(slopes, groups, (2,) * 4, residual, len(rows))

    assert answer is not None
    changes, denominator = answer
    repaired = proposed * denominator
    for row, adjustment in changes.items():
        repaired[row] += adjustment
    problem = _problem(slopes[0], np.ones(32), np.ones(32), *groups)
    assert GammaOverlap(repaired, 8 * denominator).verifies(problem)


def test_scan_limit_replays_the_minor_already_selected(monkeypatch):
    slopes = (np.array([0, 4099, 4111, 0], dtype=np.int64),)
    groups = (np.zeros(4, dtype=np.intp),)
    monkeypatch.setattr(support_gamma_repair, "_MAX_ELIMINATION_WORK", 4)
    answer = _repair(slopes, groups, (1,), [1, 0], 4)

    assert answer == ({0: -1, 1: 1}, 4099)


def test_scan_limit_cannot_skip_the_integer_workspace_check(monkeypatch):
    slopes = (np.array([0, 3, 5, 0], dtype=np.int64),)
    groups = (np.zeros(4, dtype=np.intp),)
    monkeypatch.setattr(support_gamma_repair, "_MAX_ELIMINATION_WORK", 4)

    assert _repair(slopes, groups, (1,), [1, 0], 4, budget=0) is None


def test_capped_order_hint_charges_its_fixed_input_storage(monkeypatch):
    slopes = (np.array([3], dtype=np.int64),)
    monkeypatch.setattr(support_gamma_repair, "_MAX_ELIMINATION_WORK", 0)
    budgets = []
    calls = []
    monkeypatch.setattr(support_gamma_repair, "_solve_exact_chart", lambda *args: budgets.append(args[-1]))
    monkeypatch.setattr(support_gamma_repair, "_solve_chart", lambda *args: calls.append(args))
    assert _repair(slopes, (), (), [1], 1, budget=0) is None
    retained = -budgets[-1]

    assert _repair(slopes, (), (), [1], 1, budget=retained + 1024) is None
    assert budgets[-1] == 1024
    assert not calls


def test_zero_curvature_schur_normalizes_before_projecting_large_rhs():
    entries = CompactEntries(2, (1, 2))
    row, col = np.indices((2, 2))
    entries.add(row.ravel(), col.ravel(), np.array([40., 16., 16., 8.]))
    scale = np.sqrt(np.array([40., 8.]))
    right = np.array([0., -1e308]) / scale
    with np.errstate(over="raise", invalid="raise"):
        step = _schur_step(entries.finish(), right, scale, float(np.max(np.abs(right))))

    np.testing.assert_allclose(step, [2.5e307, -6.25e307], rtol=1e-14)


def test_factored_positive_support_preserves_rank_with_missing_cells():
    rows = np.arange(8, dtype=np.intp)
    a, b, c = (rows >> 2, (rows >> 1) & 1, rows & 1)
    grouping = encode_blocks({"a": a, "b": b, "c": c})
    basis = certificate_basis(grouping)
    full = positive_support(basis, rows != 0)
    linked = positive_support(basis, b == c)
    missing = positive_support(basis, a == 1)

    assert full.full and full.distinct == 7 and full.eliminated
    assert linked.rank == missing.rank == 3
    assert not linked.full and not missing.full


@pytest.mark.parametrize("stage", ["eligibility", "proposal"])
def test_optional_repair_allocation_failure_returns_the_stopped_lp(monkeypatch, stage):
    sample = _problem([0, 1, 0.5], [1, 1, 0], [1, 1, 1], [0, 0, 0])
    limited = LPReport("negative", BASELINE, 2, 3, status=1, success=False)
    monkeypatch.setattr(support_gamma, "_solve", lambda *_: Solve(limited))

    def out_of_memory(*_):
        raise MemoryError

    if stage == "eligibility":
        monkeypatch.setattr(support_gamma, "_limited_lp", out_of_memory)
    else:
        monkeypatch.setattr(support_gamma_repair, "propose_overlap", out_of_memory)
    result = support_gamma.analyze_recession(sample, BASELINE)
    assert result.reason == "lp_failure" and result.overlap is None
    assert result.solves[0].report is limited


def test_repair_budget_is_shared_across_wide_integer_columns():
    column = np.array([1.0, 1.0, 2.0**-12 + 2.0**-64, -1.0])
    rows = np.array([0, 1, 2], dtype=np.intp)
    support_gamma_repair._slope_columns(column[:, None], rows, 728)
    with pytest.raises(OverflowError, match="integer workspace"):
        support_gamma_repair._slope_columns(
            np.column_stack((column, column)), rows, 728
        )


@pytest.mark.parametrize("outside", [False, True], ids=["finite", "recession"])
def test_exact_repair_uses_wide_loadings_only_for_positive_balance(
    monkeypatch, outside
):
    step = 2.0**-52
    a, b = 1 + step, 1 + 3 * step
    omitted = 4.0 if outside else 0.25
    sample = replace(
        _problem([0, a, 0, omitted], [1, 1, 1, 0], [1, 1, 1, 1], [0] * 4),
        design=np.array([[0, 0], [a, 0], [0, b], [omitted, omitted]]),
        columns=("x", "v"),
    )
    limited = LPReport("negative", BASELINE, 3, 4, status=1, success=False)
    monkeypatch.setattr(support_gamma, "_solve", lambda *_: Solve(limited))
    result = support_gamma.analyze_recession(sample, BASELINE)

    assert result.solves[0].report is limited
    ax = 1 + Fraction(omitted) / Fraction(a)
    by = 1 + Fraction(omitted) / Fraction(b)
    anchor = 4 - ax - by
    if outside:
        # The original direction 2 - x - v is positive on support and its
        # full-sample weighted sum is -a-b < 0.
        assert anchor < 0
        assert result.status == "inconclusive"
        assert result.overlap is None
    else:
        assert result.reason == EXACT_OVERLAP
        proof = result.overlap
        assert proof is not None and proof.denominator.bit_length() > 64
        assert isinstance(proof.numerators, tuple)
        assert tuple(Fraction(num, proof.denominator) for num in proof.numerators) == (
            anchor, ax, by
        )
        assert not GammaOverlap(
            (proof.numerators[0] + 1, *proof.numerators[1:]), proof.denominator
        ).verifies(sample)


def test_exact_chart_work_exhaustion_keeps_the_stopped_report(monkeypatch):
    sample = _problem([0, 3, 1], [1, 1, 0], [1, 1, 1], [0, 0, 0])
    limited = LPReport("negative", BASELINE, 2, 3, status=1, success=False)
    monkeypatch.setattr(support_gamma, "_solve", lambda *_: Solve(limited))
    monkeypatch.setattr(support_gamma_repair, "_solve_chart", lambda *_: None)
    monkeypatch.setattr(support_gamma_repair, "_MAX_EXACT_WORK", 0)
    result = support_gamma.analyze_recession(sample, BASELINE)
    assert result.status == "inconclusive" and result.overlap is None
    assert result.solves[0].report is limited


def test_exact_chart_reuses_modular_columns_and_checks_the_other_equations():
    prime = support_gamma_repair._PRIME
    large = 1 << 1075
    tail = (1 << 120) + 1
    selected = [
        (2, {0: prime * 4099 * large, 1: 4099, 3: 4099 * tail}),
        (9, {0: prime * 4111 * (large - 1), 2: 4111}),
    ]
    wanted = [prime * (2 * large - 1), 1, 1, tail]
    tails = {}
    for _, row in selected:
        support_gamma_repair._select(row, tails)
    assert tuple(tails) == (1, 2)
    assert support_gamma_repair._solve_chart(selected, tuple(tails), wanted) is None

    solve = support_gamma_repair._solve_exact_chart
    budget = support_gamma_repair._WORK_BYTES
    numerators, denominator = solve(selected, tuple(tails), wanted, budget)
    assert [Fraction(n, denominator) for n in numerators] == [
        Fraction(1, 4099), Fraction(1, 4111),
    ]
    wanted[3] += 1
    assert solve(selected, tuple(tails), wanted, budget) is None


def test_exact_replay_uses_only_remaining_integer_workspace(monkeypatch):
    sample = _problem([0, 3, 1], [1, 1, 0], [1, 1, 1], [0, 0, 0])
    limited = LPReport("negative", BASELINE, 2, 3, status=1, success=False)
    monkeypatch.setattr(support_gamma, "_solve", lambda *_: Solve(limited))
    monkeypatch.setattr(support_gamma_repair, "_solve_chart", lambda *_: None)
    solve = support_gamma_repair._solve_exact_chart
    received = []

    def record(selected, pivots, wanted, budget):
        received.append((selected, pivots, wanted, budget))
        return solve(selected, pivots, wanted, budget)

    monkeypatch.setattr(support_gamma_repair, "_solve_exact_chart", record)
    assert support_gamma.analyze_recession(sample, BASELINE).reason == EXACT_OVERLAP
    default_budget = support_gamma_repair._WORK_BYTES
    selected, pivots, wanted, budget = received[0]
    lower = 0
    while budget - lower > 1:
        midpoint = (budget + lower) // 2
        if solve(selected, pivots, wanted, midpoint) is None:
            lower = midpoint
        else:
            budget = midpoint
    monkeypatch.setattr(support_gamma_repair, "_WORK_BYTES", budget)
    refused = support_gamma.analyze_recession(sample, BASELINE)
    assert len(received) == 2
    selected, pivots, wanted, remaining = received[1]
    assert solve(selected, pivots, wanted, budget) is not None
    assert 0 < remaining < budget
    assert received[0][-1] - remaining == default_budget - budget
    assert refused.reason == "lp_failure" and refused.overlap is None
    assert refused.solves[0].report is limited


def test_exact_replay_charges_dense_tables_after_sparse_reduction():
    # Row subtraction leaves singletons but the dictionary tables stay dense.
    dimension = 350
    pivots = tuple(range(257, 257 + dimension))
    common = dict.fromkeys(pivots, 4099)
    selected = [(0, common)]
    selected.extend(
        (j, {**common, pivot: 8198})
        for j, pivot in enumerate(pivots[1:], start=1)
    )
    wanted = [0] * pivots[0] + [4099 * dimension + 1] + [4099 * (dimension + 1) + 1] * (
        dimension - 1
    )
    solve = support_gamma_repair._solve_exact_chart
    assert solve(selected, pivots, wanted, 5_000_000) is None
    numerators, denominator = solve(
        selected, pivots, wanted, support_gamma_repair._WORK_BYTES
    )
    assert denominator == 4099
    assert numerators == [4100] + [4099] * (dimension - 1)
