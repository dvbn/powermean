"""Exterior root-Newton (PM-019) and expected-bread (PM-005) Schur homogenization."""

import gc
import tracemalloc
import weakref
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe.admission_records import WorkLog
from powermean.inference import (
    absorbed_block_hc,
    absorbed_composition,
    absorbed_constant,
    bread,
)
from powermean.interface import retained_admission
from powermean.results import absorbed_binding
from powermean.results import absorbed_root_binding as binding
from powermean.solve import absorbed_certificate, absorbed_root
from powermean.solve import (
    absorbed_certificate_geometry as cert_geometry,
)
from powermean.solve import (
    absorbed_certificate_sparse as cert_sparse,
)
from powermean.solve.absorbed_certificate_block import (
    BlockFactor,
    block_factorized,
    distinct_bytes,
)
from powermean.solve.absorbed_certificate_factor import Calls
from powermean.solve.absorbed_certificate_sparse import merit_whitened
from powermean.solve.absorbed_dense_factor import SCHUR_WORKSPACE_BYTES, scoped_siblings
from powermean.solve.absorbed_root_step import AbsorptionFailedError
from powermean.solve.compact_assembly import CompactEntries
from powermean.solve.compact_matrix import CompactMatrix, SparseMatrix

pytestmark = pytest.mark.oracle


def _small_gravity(seed: int = 20261126, countries: int = 16, dates: int = 4):
    """Small synthetic 3-way gravity panel where r^2 > nnz for the Schur remainder."""
    rng = np.random.default_rng(seed)
    o, d = np.meshgrid(np.arange(countries), np.arange(countries), indexing="ij")
    off = o != d
    o, d = o[off], d[off]
    pairs = o.size
    t = np.repeat(np.arange(dates)[None, :], pairs, axis=0).ravel()
    o = np.repeat(o, dates)
    d = np.repeat(d, dates)
    pair = np.repeat(np.arange(pairs), dates)
    n = pair.size
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    fe = (
        rng.normal(0.0, 0.4, pairs)[pair]
        + rng.normal(0.0, 0.25, countries * dates)[o * dates + t]
        + rng.normal(0.0, 0.25, countries * dates)[d * dates + t]
    )
    mu = np.exp(0.25 * x - 0.15 * z + fe)
    y = mu * rng.lognormal(-0.5 * 0.25**2, 0.25, n)
    return pd.DataFrame(
        {
            "y": y,
            "x": x,
            "z": z,
            "pair": pair,
            "ot": o * dates + t,
            "dt": d * dates + t,
        }
    )


def _force_unpartitioned(monkeypatch):
    """Disable block elimination across root, certificate and bread routes."""
    monkeypatch.setattr(cert_geometry, "kept_block", lambda *_a, **_kw: None)
    monkeypatch.setattr(absorbed_root, "kept_block", lambda *_a, **_kw: None)
    monkeypatch.setattr(bread, "kept_block", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        absorbed_root,
        "JointLayout",
        lambda basis, k: type(
            "_NoBlockLayout",
            (),
            {"basis": basis, "n_slopes": k, "block": None},
        )(),
    )
    monkeypatch.setattr(cert_sparse, "elimination_block", lambda _g: None)


def _external_admission(monkeypatch):
    """Admit every fit's live audit at the boundary too, where the replay runs.

    The package's own fits skip the ``bind_root`` self-replay (owner's ruling of
    27 November). The tests that pin the replay admit the live audit through
    ``admit_absorbed_graph``, as a caller-supplied graph is admitted, before the
    fit consumes it; the receipts of those admissions are returned.
    """
    receipts = []
    internal = retained_admission._consume_fit_audit

    def both(audit, **options):
        external = absorbed_binding.admit_absorbed_graph(
            audit, keep_influence=options["keep_influence"]
        )
        receipts.append(external.receipt)
        return internal(audit, **options)

    monkeypatch.setattr(retained_admission, "_consume_fit_audit", both)
    return receipts


def _force_factored_root(monkeypatch) -> None:
    """Run the factored root stage, the fallback of the absorbed iteration (R76).

    These tests check that stage's factors and ledgers; the absorbed iteration is the
    default since the single damped Newton (R48, R73).
    """

    def refuse(*args, **kwargs):
        raise AbsorptionFailedError("the factored root stage under test")

    monkeypatch.setattr(absorbed_root, "absorbed_step", refuse)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize(
    ("tau", "omega", "metric"),
    [
        (2.1, 0.5, "gamma"),
        (2.1, 1.0, "gram"),
        (0.8, 1.0, "gamma"),
    ],
)
def test_exterior_root_newton_uses_compact_schur_and_matches_sparse(
    monkeypatch, tau, omega, metric
):
    data = _small_gravity(countries=16, dates=4)
    block_kinds: list[tuple[str, bool]] = []
    orig_block_factorized = absorbed_root.block_factorized

    def spy_block(matrix, kind, block, *, allowance=0, live=0):
        rec, fac = orig_block_factorized(
            matrix, kind, block, allowance=allowance, live=live
        )
        block_kinds.append((kind, isinstance(fac, BlockFactor)))
        return rec, fac

    monkeypatch.setattr(absorbed_root, "block_factorized", spy_block)
    _force_factored_root(monkeypatch)
    reduced_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        tau=tau,
        omega=omega,
        solver_options={"root_options": {"merit_metric": metric}},
        cluster="pair",
        ssc="none",
    )
    assert reduced_fit.success
    # Both the solve's merit and its ordinary root steps used BlockFactor.
    assert ("merit", True) in block_kinds
    assert ("ordinary", True) in block_kinds

    _force_unpartitioned(monkeypatch)
    sparse_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        tau=tau,
        omega=omega,
        solver_options={"root_options": {"merit_metric": metric}},
        cluster="pair",
        ssc="none",
    )
    assert sparse_fit.success
    np.testing.assert_allclose(reduced_fit.coef(), sparse_fit.coef(), rtol=1e-10)
    np.testing.assert_allclose(reduced_fit.se(), sparse_fit.se(), rtol=1e-10)
    np.testing.assert_allclose(reduced_fit.predict(), sparse_fit.predict(), rtol=1e-10)


@pytest.mark.parametrize("mode", ["dense_block", "sparse_block", "full_sparse"])
def test_block_merit_whitening_is_exact_linear_quadratic_form(monkeypatch, mode):
    data = _small_gravity(countries=10, dates=4)
    formula = (
        "y ~ 0 + x + z | pair + ot"
        if mode == "sparse_block"
        else "y ~ 0 + x + z | pair + ot + dt"
    )
    monkeypatch.setattr(
        absorbed_root,
        "SCHUR_WORKSPACE_BYTES",
        SCHUR_WORKSPACE_BYTES if mode == "dense_block" else 0,
    )
    if mode == "sparse_block":
        monkeypatch.setattr(
            "powermean.solve.absorbed_certificate_block.workspace_bytes",
            lambda _m: 10**12,
        )
    captured = []
    orig_merit = absorbed_root.merit_factor

    def spy_merit(sample, start, metric, *, work=None, layout=None):
        work_log = WorkLog() if work is None else work
        found = orig_merit(sample, start, metric, work=work_log, layout=layout)
        captured.append(found)
        return found

    monkeypatch.setattr(absorbed_root, "merit_factor", spy_merit)
    fit = pm.fit(
        formula,
        data,
        tau=2.1,
        cluster="pair",
        ssc="none",
    )
    assert fit.success
    merit = captured[0]
    assert isinstance(merit.matrix, CompactMatrix)
    if mode == "dense_block":
        assert merit.block_merit is not None
        assert merit.block_merit.dense_lower is not None
        assert merit.block_merit.dense_lower.flags.f_contiguous
        assert not merit.block_merit.dense_lower.flags.writeable
    elif mode == "sparse_block":
        assert merit.block_merit is not None
        assert merit.block_merit.dense_lower is None
        assert merit.block_merit.reduced_diagonal is not None
    else:
        assert merit.block_merit is None

    full_sym = merit.symmetric.materialize()
    dense_sym = np.zeros(full_sym.shape)
    dense_sym[full_sym.indices, full_sym.columns] = full_sym.data
    rng = np.random.default_rng(91)
    s1 = rng.normal(size=merit.dimension)
    s2 = rng.normal(size=merit.dimension)
    calls = Calls()
    u1 = merit_whitened(merit, s1, calls)
    u2 = merit_whitened(merit, s2, calls)
    assert calls.actions()["triangular"] == 2
    v1 = s1 / merit.scale
    v2 = s2 / merit.scale
    np.testing.assert_allclose(u1 @ u1, v1 @ np.linalg.solve(dense_sym, v1), rtol=1e-11)
    np.testing.assert_allclose(u2 @ u2, v2 @ np.linalg.solve(dense_sym, v2), rtol=1e-11)
    np.testing.assert_allclose(
        0.5 * float(np.dot(u2 - u1, u2 + u1)),
        0.5 * float(u2 @ u2 - u1 @ u1),
        rtol=1e-12,
        atol=1e-13,
    )


@pytest.mark.parametrize("bad_diag", [0.0, 2.0**-1074, 1e-12, -1e-12])
def test_near_zero_signed_ordinary_diagonal_falls_back_to_full_superlu(bad_diag):
    rng = np.random.default_rng(77)
    eliminated, remaining = 40, 20
    size = eliminated + remaining
    block = (2, eliminated + 2)
    kept = np.r_[0, 1, np.arange(block[1], size)]
    entries = CompactEntries(size, block)
    idx = np.arange(size)
    diagonal = rng.uniform(0.8, 1.5, size)
    diagonal[block[0]] = bad_diag
    entries.add(idx, idx, diagonal)
    row = np.repeat(np.arange(*block), 4)
    col = np.concatenate(
        [rng.choice(kept, size=4, replace=False) for _ in range(eliminated)]
    )
    left = rng.uniform(-0.2, 0.2, row.size)
    right = rng.uniform(-0.2, 0.2, row.size)
    # Give the cancelled diagonal coordinate an O(1) coupling so full LU can pivot.
    left[:4] = right[:4] = 0.0
    left[0] = right[0] = 1.0
    entries.add(row, col, left)
    entries.add(col, row, right)
    matrix = entries.finish()

    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert factor is not None, record.reason
    assert not isinstance(factor, BlockFactor)
    full = matrix.materialize()
    explicit = np.zeros((size, size))
    explicit[full.indices, full.columns] = full.data
    rhs = rng.normal(size=(size, 2))
    np.testing.assert_allclose(explicit @ factor.solve(rhs), rhs, atol=1e-11)
    np.testing.assert_allclose(
        explicit.T @ factor.solve(rhs, trans="T"), rhs, atol=1e-11
    )


@pytest.mark.parametrize(
    "vcov_kw",
    [
        {"cluster": "pair"},
        {"vcov": {"cluster": "ot + dt", "psd": "cgm"}},
        {"vcov": {"cluster": "ot + dt", "psd": "fixest"}},
        {"vcov": "HC0"},
    ],
)
def test_expected_bread_at_ppml_reuses_influence_with_zero_extra_assembly(
    monkeypatch, vcov_kw
):
    data = _small_gravity(countries=12, dates=4)
    extra_calls: list[str] = []
    orig_same = bread.same_point_influence

    def spy_same(*args, **kwargs):
        extra_calls.append("same_point_influence")
        return orig_same(*args, **kwargs)

    monkeypatch.setattr(absorbed_composition, "same_point_influence", spy_same)
    monkeypatch.setattr(absorbed_block_hc, "same_point_influence", spy_same)

    exp_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        tau=1.0,
        bread="expected",
        ssc="none",
        **vcov_kw,
    )
    obs_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        tau=1.0,
        bread="observed",
        ssc="none",
        **vcov_kw,
    )
    assert extra_calls == []
    np.testing.assert_array_equal(exp_fit.se().to_numpy(), obs_fit.se().to_numpy())
    np.testing.assert_array_equal(exp_fit.vcov().to_numpy(), obs_fit.vcov().to_numpy())


@pytest.mark.parametrize("tau", [1.5, 2.0, 2.1])
@pytest.mark.parametrize(
    "vcov_kw",
    [
        {"cluster": "pair"},
        {"vcov": {"cluster": "ot + dt", "psd": "cgm"}},
        {"vcov": "HC0"},
    ],
)
def test_expected_bread_off_ppml_uses_compact_block_schur_and_matches_sparse(
    monkeypatch, tau, vcov_kw
):
    monkeypatch.setattr(absorbed_constant, "_expected_slope_rows", lambda *_: None)
    data = _small_gravity(countries=12, dates=4)
    bread_factors: list[bool] = []
    orig_slope_map_of = bread.slope_map_of

    def spy_slope_map(hessian, n_slopes, *, bread, block=None):
        res = orig_slope_map_of(hessian, n_slopes, bread=bread, block=block)
        call = res.factor.call or {}
        bread_factors.append(call.get("factorization") == "diagonal_schur")
        return res

    monkeypatch.setattr(bread, "slope_map_of", spy_slope_map)
    compact_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        certification="full",
        tau=tau,
        bread="expected",
        ssc="none",
        keep_influence=True,
        **vcov_kw,
    )
    assert bread_factors
    assert all(bread_factors)
    before_post = len(bread_factors)
    post_vcov = compact_fit.with_vcov({"method": "HC1", "bread": "expected"}).vcov()
    assert len(bread_factors) == before_post + 1
    assert all(bread_factors)

    _force_unpartitioned(monkeypatch)
    sparse_fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        certification="full",
        tau=tau,
        bread="expected",
        ssc="none",
        keep_influence=True,
        **vcov_kw,
    )
    np.testing.assert_allclose(compact_fit.se(), sparse_fit.se(), rtol=1e-10)
    np.testing.assert_allclose(compact_fit.vcov(), sparse_fit.vcov(), rtol=1e-10)
    np.testing.assert_allclose(
        post_vcov,
        sparse_fit.with_vcov({"method": "HC1", "bread": "expected"}).vcov(),
        rtol=1e-10,
    )


@pytest.mark.parametrize("tau", [1.5, 2.0, 2.1])
def test_mixed_cancellation_root_and_interior_routes_stay_intact(tau):
    data = _small_gravity(countries=10, dates=4)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        data,
        cancel="pair",
        tau=tau,
        cluster="pair",
        ssc="none",
    )
    assert fit.provenance.status == "converged"
    assert np.isfinite(fit.coef()).all()
    assert np.isfinite(fit.se()).all()


# Codex review of PR #41 (discussion_r4715423554): an exterior model whose
# only categorical block is eliminated in full (r == 0). `y ~ 0 | g` itself is
# refused before any solve (a design needs a column, as on the base), so the
# public FE-only models are an absorbed intercept and a slope that the effects
# absorb.


def _one_way(seed: int = 5, groups: int = 30, size: int = 8):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), size)
    mu = np.exp(rng.normal(0.0, 0.5, groups))[g]
    y = mu * rng.lognormal(-0.5 * 0.3**2, 0.3, g.size)
    x = np.repeat(rng.normal(size=groups), size)
    return pd.DataFrame({"y": y, "g": g, "x": x})


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.filterwarnings("ignore:The regressor:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("formula", ["y ~ 1 | g", "y ~ x | g"])
def test_exterior_fixed_effects_only_fit_admits_the_diagonal_merit(
    monkeypatch, formula
):
    data = _one_way()
    captured = []
    original = absorbed_root.merit_factor

    def spy(sample, start, metric, *, work=None, layout=None):
        found = original(sample, start, metric, work=work, layout=layout)
        captured.append(found)
        return found

    monkeypatch.setattr(absorbed_root, "merit_factor", spy)
    reduced = pm.fit(formula, data, tau=2.1)
    assert reduced.success
    assert captured
    merit = captured[0]
    assert merit.block_merit is not None
    assert merit.block_merit.remaining.size == 0

    _force_unpartitioned(monkeypatch)
    full = pm.fit(formula, data, tau=2.1)
    assert full.success
    np.testing.assert_allclose(reduced.predict(), full.predict(), rtol=1e-10)
    np.testing.assert_allclose(reduced.coef(), full.coef(), rtol=1e-10)
    np.testing.assert_allclose(reduced.se(), full.se(), rtol=1e-10)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_diagonal_merit_whitening_is_one_counted_triangular_action(monkeypatch):
    captured = []
    original = absorbed_root.merit_factor

    def spy(sample, start, metric, *, work=None, layout=None):
        found = original(sample, start, metric, work=work, layout=layout)
        captured.append(found)
        return found

    monkeypatch.setattr(absorbed_root, "merit_factor", spy)
    pm.fit("y ~ 1 | g", _one_way(), tau=2.1)
    merit = captured[0]
    bm = merit.block_merit
    assert bm is not None
    assert bm.remaining.size == 0
    values = np.random.default_rng(3).normal(size=merit.dimension)
    calls = Calls()
    found = merit_whitened(merit, values, calls)
    assert calls.actions()["triangular"] == 1
    assert calls.actions()["triangular_columns"] == 1
    start, stop = bm.block
    expected = (values / merit.scale)[start:stop] / np.sqrt(bm.block_diagonal)
    np.testing.assert_array_equal(found, expected)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_root_newton_ledger_debits_the_live_merit_factor(monkeypatch):
    # The fixed merit (here a dense block Cholesky, 8 r^2 bytes) stays live
    # through every stage's ordinary factor; the ledger counts it.
    merits, seen = [], []
    original_merit = absorbed_root.merit_factor
    original_factor = absorbed_root.block_factorized

    def spy_merit(sample, start, metric, *, work=None, layout=None):
        found = original_merit(sample, start, metric, work=work, layout=layout)
        merits.append(found)
        return found

    def spy_factor(matrix, kind, block, **options):
        record, factor = original_factor(matrix, kind, block, **options)
        if kind == "ordinary":
            seen.append((options.get("live", 0), record))
        return record, factor

    monkeypatch.setattr(absorbed_root, "merit_factor", spy_merit)
    monkeypatch.setattr(absorbed_root, "block_factorized", spy_factor)
    _force_factored_root(monkeypatch)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        tau=2.1,
        omega=0.5,
        cluster="pair",
        ssc="none",
    )
    assert fit.success
    merit = merits[0]
    assert merit.block_merit is not None
    assert merit.block_merit.dense_lower is not None
    expected = cert_sparse.merit_bytes(merit)
    assert expected >= merit.block_merit.dense_lower.nbytes
    assert seen
    for live, record in seen:
        # Debited by the root's live_siblings scope, not by an explicit term.
        assert live == 0
        assert record.call is not None
        assert record.call["dense_workspace_sibling_bytes"] == expected
        assert record.call["dense_workspace_bytes"] <= SCHUR_WORKSPACE_BYTES


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_bread_factor_debits_the_live_merit(monkeypatch):
    # Verifier VERIFY-SCHUR 2.3: the expected-bread factor of the root's
    # certificate runs while the merit's dense factor is alive. The second merit
    # factorization of root history binding runs while the first is alive too
    # and debits it (Codex 41#issuecomment-7221619845); its record differs from
    # the first only in the ledger fields (bind_root).
    monkeypatch.setattr(absorbed_constant, "_expected_slope_rows", lambda *_: None)
    merits, merit_records, bread_records = [], [], []
    original_merit = absorbed_root.merit_factor
    original_root_factor = absorbed_root.block_factorized
    original_bread_factor = bread.block_factorized

    def spy_merit(sample, start, metric, *, work=None, layout=None):
        found = original_merit(sample, start, metric, work=work, layout=layout)
        merits.append(found)
        return found

    def spy_root(matrix, kind, block, **options):
        record, factor = original_root_factor(matrix, kind, block, **options)
        if kind == "merit":
            merit_records.append(record)
        return record, factor

    geometries, held = [], []
    original_coefficients = absorbed_certificate._coefficients

    def spy_coefficients(geometry, *args, **kwargs):
        geometries.append(geometry)
        try:
            return original_coefficients(geometry, *args, **kwargs)
        finally:
            geometries.pop()

    def spy_bread(matrix, kind, block, **options):
        record, factor = original_bread_factor(matrix, kind, block, **options)
        bread_records.append(record)
        live = cert_sparse._buffers(geometries[-1])
        held.append(distinct_bytes(live, matrix.buffers()))
        return record, factor

    monkeypatch.setattr(absorbed_certificate, "_coefficients", spy_coefficients)
    monkeypatch.setattr(absorbed_root, "merit_factor", spy_merit)
    monkeypatch.setattr(absorbed_root, "block_factorized", spy_root)
    monkeypatch.setattr(bread, "block_factorized", spy_bread)
    # The replay runs at the boundary admission only (owner's ruling).
    _external_admission(monkeypatch)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        tau=2.1,
        omega=0.5,
        bread="expected",
        cluster="pair",
        ssc="none",
    )
    assert fit.provenance.certified
    first = cert_sparse.merit_bytes(merits[0])
    assert merits[0].block_merit is not None
    assert first >= merits[0].block_merit.dense_lower.nbytes
    # The solve forms its merit with no live sibling; the binding replay forms
    # it while that merit is alive and debits exactly its bytes.
    assert len(merit_records) >= 2
    assert "dense_workspace_sibling_bytes" not in (merit_records[0].call or {})
    for replay in merit_records[1:]:
        call, solved = replay.call or {}, merit_records[0].call or {}
        assert call["dense_workspace_sibling_bytes"] == first
        assert call["dense_workspace_bytes"] == solved["dense_workspace_bytes"] + first
        assert binding.merit_value(merits[-1]) == binding.merit_value(merits[0])
    # The root certificate's expected-bread factor debits the live merit and,
    # since 41#issuecomment-7224506957, the live certificate geometry.
    siblings = [
        (r.call or {}).get("dense_workspace_sibling_bytes", 0) for r in bread_records
    ]
    assert any(
        found == first + geometry
        for found, geometry in zip(siblings, held, strict=True)
    )


def test_the_reviewers_exact_absorbed_slope_call_matches_the_base():
    # Codex review of PR #41 (discussion_r4715423554), the exact public call:
    # the absorbed slope leaves one eliminated block and no remainder (r == 0).
    data = pd.DataFrame({"y": [1.0, 2.0, 7.0, 2.0, 3.0, 8.0], "g": [0, 0, 0, 1, 1, 1]})
    data["x"] = 1.0 + data["g"]
    with pytest.warns(pm.errors.CoverageWarning, match="The regressor 'x' is omitted"):
        fit = pm.fit("y ~ 0 + x | g", data, omega=1, tau=2.1, ssc="none")
    assert fit.success
    assert fit.coef().size == 0
    assert fit.vcov().shape == (0, 0)
    fitted = fit.predict()
    # Six rows in input order; the group means 10/3 and 13/3 as on the base.
    assert list(fitted.index) == list(range(6))
    np.testing.assert_allclose(
        fitted.to_numpy(), [10 / 3] * 3 + [13 / 3] * 3, rtol=4 * 2.0**-52, atol=0
    )


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_replayed_merit_is_released_before_the_observed_replay(monkeypatch):
    # Codex 41#issuecomment-7221518119: the merit re-formed by root history
    # binding stayed alive through _observed, 154 MiB uncounted on 502k rows.
    replayed, alive_at_observed = [], []
    original_start = binding.merit_at_start
    original_observed = binding._observed

    def spy_start(*args, **kwargs):
        found = original_start(*args, **kwargs)
        if found[0] is not None:
            replayed.append(weakref.ref(found[0]))
        return found

    def spy_observed(*args, **kwargs):
        gc.collect()
        alive_at_observed.extend(ref() is not None for ref in replayed)
        return original_observed(*args, **kwargs)

    monkeypatch.setattr(binding, "merit_at_start", spy_start)
    monkeypatch.setattr(binding, "_observed", spy_observed)
    _external_admission(monkeypatch)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        tau=2.1,
        omega=0.5,
        bread="expected",
        cluster="pair",
        ssc="none",
    )
    assert fit.provenance.certified
    assert replayed
    assert alive_at_observed
    assert not any(alive_at_observed)


def _admissions(monkeypatch, *, external):
    """Run the exterior 12-country fit; record each admission path's receipt.

    Returns the fit, the receipts of the fit's own (internal) consumption, those
    of the boundary admission (``external``) and the calls of ``bind_root``.
    """
    internal_receipts, binds, audits = [], [], []
    original_bind = absorbed_binding.bind_root
    internal = retained_admission._consume_fit_audit

    def spy_bind(*args, **kwargs):
        binds.append(args[0])
        return original_bind(*args, **kwargs)

    def spy_internal(audit, **options):
        audits.append(audit)
        found = internal(audit, **options)
        internal_receipts.append(found.receipt)
        return found

    monkeypatch.setattr(absorbed_binding, "bind_root", spy_bind)
    monkeypatch.setattr(retained_admission, "_consume_fit_audit", spy_internal)
    external_receipts = _external_admission(monkeypatch) if external else []
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        tau=2.1,
        omega=0.5,
        cluster="pair",
        ssc="none",
    )
    return fit, internal_receipts, external_receipts, binds, audits


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_fits_own_admission_runs_no_binding_replay(monkeypatch):
    # Owner's ruling (27 November): the package's own fits skip the bind_root
    # self-replay. Codex 19#issuecomment-7226807506: zero internal replay steps.
    fit, internal, external, binds, audits = _admissions(monkeypatch, external=False)
    assert fit.provenance.certified
    assert not binds
    assert not external
    (receipt,) = internal
    assert receipt.route == "root"
    assert receipt.root_binding_work is None
    assert receipt.root_binding_steps == ()
    # The solve's own ledger and certificate steps remain on its records.
    (audit,) = audits
    counts = {c.name: c.completed for c in audit.history.candidate.work.counts.counts}
    assert counts["merit_factor"] >= 1
    assert audit.certificate.work


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_boundary_admission_keeps_the_binding_replay(monkeypatch):
    # Codex 19#issuecomment-7226807506: admit_absorbed_graph validates the same
    # audit with real replay steps, and a contradictory merit-status record is
    # refused by the preserved replay with its existing error.
    with pytest.MonkeyPatch.context() as patch:
        reference, *_ = _admissions(patch, external=False)
    fit, internal, external, binds, audits = _admissions(monkeypatch, external=True)
    assert fit.provenance.certified
    assert len(binds) == 1
    (receipt,) = external
    assert receipt.root_binding_work is not None
    names = {count.name for count in receipt.root_binding_work.counts}
    assert {"merit_assembly", "merit_factor"} <= names
    assert [step.name for step in receipt.root_binding_steps] == [
        "support",
        "assembly",
        "equilibration",
        "ordinary factor",
        "curvature factor",
        "solves",
    ]
    assert internal[0].root_binding_steps == ()
    # The boundary admission changes no output of the fit.
    for found, expected in zip(_results(fit), _results(reference), strict=True):
        np.testing.assert_array_equal(found, expected)
    (audit,) = audits
    candidate = audit.history.candidate
    assert candidate.merit is not None
    assert candidate.merit_reason == ""
    contradictory = replace(candidate, merit_reason="the merit is not formed")
    with pytest.raises(ValueError, match="merit or observed evidence is not bound"):
        binding.bind_root(contradictory, audit.certificate)


def _merit_ledgers(monkeypatch, allowance=None):
    """The public 12-country exterior fit with its merit ledgers recorded.

    Its audit is also admitted at the boundary, where the binding replay runs.
    """
    seen, merits = [], []
    original_factor = absorbed_root.block_factorized
    original_merit = absorbed_root.merit_factor

    def spy_factor(matrix, kind, block, **options):
        record, factor = original_factor(matrix, kind, block, **options)
        if kind == "merit":
            seen.append((scoped_siblings(), dict(record.call or {})))
        return record, factor

    def spy_merit(*args, **options):
        found = original_merit(*args, **options)
        merits.append(found)
        return found

    monkeypatch.setattr(absorbed_root, "block_factorized", spy_factor)
    monkeypatch.setattr(absorbed_root, "merit_factor", spy_merit)
    if allowance is not None:
        monkeypatch.setattr(absorbed_root, "SCHUR_WORKSPACE_BYTES", allowance)
    _external_admission(monkeypatch)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        tau=2.1,
        omega=0.5,
        bread="expected",
        cluster="pair",
        ssc="none",
    )
    return fit, seen, merits


def _results(fit):
    return [
        np.ascontiguousarray(v).view(np.uint64)
        for v in (
            fit.coef().to_numpy(),
            fit.vcov().to_numpy(),
            fit.predict().to_numpy(),
        )
    ]


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_binding_replay_debits_the_live_merit(monkeypatch):
    # Codex 41#issuecomment-7221619845: the second merit construction runs while
    # the original merit is alive. On this exterior test the solve's merit
    # ledger is 541,248 bytes and the merit owns 123,328; the debited replay
    # records 664,576 bytes with that sibling, on the same producer.
    fit, seen, merits = _merit_ledgers(monkeypatch)
    assert fit.provenance.certified
    first = cert_sparse.merit_bytes(merits[0])
    assert first == 123_328
    # The immutable views share the 203-double diagonal with its factor record;
    # the old duplicate occupied another 1,624 bytes. The ledger counts it once.
    assert merits[0].diagonal.nbytes == 1_624
    assert np.shares_memory(merits[0].diagonal, merits[0].record.diagonal)
    (live_solve, solved), (live_replay, replayed) = seen
    assert live_solve == 0
    assert solved["dense_workspace_bytes"] == 541_248
    assert "dense_workspace_sibling_bytes" not in solved
    assert live_replay == first
    assert replayed["dense_workspace_sibling_bytes"] == first
    assert replayed["dense_workspace_bytes"] == 664_576
    assert replayed["dense_workspace_allowance"] == SCHUR_WORKSPACE_BYTES
    assert {k: v for k, v in replayed.items() if k not in binding.LEDGER_FIELDS} == {
        k: v for k, v in solved.items() if k not in binding.LEDGER_FIELDS
    }
    assert binding.merit_value(merits[1]) == binding.merit_value(merits[0])


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("allowance", [664_576, 664_575])
def test_a_debit_across_the_allowance_keeps_the_solves_producer(monkeypatch, allowance):
    # Codex 41#issuecomment-7221619845, the cap crossing: with the original
    # merit debited the replay fits the dense producer at 664,576 bytes and not
    # at 664,575. Below the crossing the replay runs under the allowance of its
    # debited ledger, on the producer the solve admitted: the fit is bound and
    # bitwise equal to the fit at the larger allowance (owner's ruling: an
    # allowance never ends a fit that another route would return).
    with pytest.MonkeyPatch.context() as patch:
        reference, _, _ = _merit_ledgers(patch, 664_576)
    fit, seen, merits = _merit_ledgers(monkeypatch, allowance)
    assert fit.provenance.certified
    (_, solved), (_, replayed) = seen
    assert solved["dense_workspace_bytes"] == 541_248
    assert solved["dense_workspace_allowance"] == allowance
    assert replayed["dense_workspace_bytes"] == 664_576
    assert replayed["dense_workspace_allowance"] == 664_576
    assert replayed["factorization"] == solved["factorization"] == "diagonal_schur"
    assert merits[0].block_merit is not None
    assert merits[1].block_merit is not None
    assert merits[1].block_merit.dense_lower is not None
    assert binding.merit_value(merits[1]) == binding.merit_value(merits[0])
    for found, expected in zip(_results(fit), _results(reference), strict=True):
        np.testing.assert_array_equal(found, expected)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_without_the_crossing_rule_the_debit_would_refuse_the_fit(monkeypatch):
    # The hazard the rule removes: a truthful debit alone moves the replay to
    # another producer at 664,575 bytes, and binding refuses the fit.
    monkeypatch.setattr(binding, "replay_allowance", lambda *_a: None)
    with pytest.raises(ValueError, match="not bound"):
        _merit_ledgers(monkeypatch, 664_575)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_an_allowance_below_both_merits_routes_both_to_one_sparse_producer(
    monkeypatch,
):
    # The reviewer's 541,247-byte diagnostic allowance: the solve's merit and
    # the debited replay both take the full sparse factor; the fit is bound and
    # agrees with the default fit.
    reference = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        tau=2.1,
        omega=0.5,
        bread="expected",
        cluster="pair",
        ssc="none",
    )
    fit, seen, merits = _merit_ledgers(monkeypatch, 541_247)
    assert fit.provenance.certified
    assert len(seen) == 2
    assert all(call.get("factorization") != "diagonal_schur" for _, call in seen)
    assert all(m.block_merit is None for m in merits)
    for name in ("coef", "vcov", "predict"):
        found, expected = getattr(fit, name)(), getattr(reference, name)()
        np.testing.assert_allclose(found.to_numpy(), expected.to_numpy(), rtol=1e-12)


def _bread_and_constant_ledgers(monkeypatch, **options):
    """Records of the bread and D4-constant factors with the geometry they ran beside.

    Each entry: (kind of caller, record, the certificate geometry's distinct
    buffer bytes beyond the factored matrix's own, the live merit's bytes).
    """
    monkeypatch.setattr(absorbed_constant, "_expected_slope_rows", lambda *_: None)
    geometries, merits, found = [], [], []
    original_coefficients = absorbed_certificate._coefficients
    original_merit = absorbed_root.merit_factor

    def spy_coefficients(geometry, *args, **kwargs):
        geometries.append(geometry)
        try:
            return original_coefficients(geometry, *args, **kwargs)
        finally:
            geometries.pop()

    def spy_merit(sample, start, metric, **kwargs):
        merit = original_merit(sample, start, metric, **kwargs)
        merits.append(merit)
        return merit

    def spy(module, name):
        original = module.block_factorized

        def factored(matrix, kind, block, **keywords):
            record, factor = original(matrix, kind, block, **keywords)
            if geometries:
                own = (
                    matrix.buffers()
                    if isinstance(matrix, CompactMatrix)
                    else [matrix.data, matrix.indices, matrix.indptr]
                )
                held = distinct_bytes(cert_sparse._buffers(geometries[-1]), own)
                found.append((name, record, held, scoped_siblings()))
            return record, factor

        monkeypatch.setattr(module, "block_factorized", factored)

    monkeypatch.setattr(absorbed_certificate, "_coefficients", spy_coefficients)
    monkeypatch.setattr(absorbed_root, "merit_factor", spy_merit)
    spy(bread, "bread")
    spy(absorbed_constant, "constant")
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _small_gravity(countries=12, dates=4),
        certification="full",
        **options,
    )
    return fit, found, merits


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.filterwarnings(
    "ignore:The signed multiway covariance:powermean.errors.CovarianceWarning"
)
@pytest.mark.parametrize(
    "options",
    [
        # Exterior: the certificate keeps the geometry's working partitions.
        {
            "tau": 2.1,
            "omega": 0.5,
            "bread": "expected",
            "cluster": "pair",
            "ssc": "none",
        },
        # The reviewer's 20,400-row request on the same small panel: expected
        # slopes and the legacy D4 constant.
        {
            "tau": 2.1,
            "omega": 1.0,
            "bread": "expected",
            "vcov": {"cluster": "ot + dt", "psd": "cgm"},
            "ssc": "stata",
        },
        # Interior expected bread: only the raw geometry stays live.
        {
            "tau": 1.5,
            "omega": 1.0,
            "bread": "expected",
            "cluster": "pair",
            "ssc": "none",
        },
    ],
)
def test_the_bread_ledgers_debit_the_live_certificate_geometry(monkeypatch, options):
    # Codex 41#issuecomment-7224506957: the observed geometry (raw, ordinary and
    # curvature working storage) stays live while the certificate's provider
    # factors the expected slopes and the D4 constant; their ledgers omitted it.
    fit, found, _ = _bread_and_constant_ledgers(monkeypatch, **options)
    assert fit.provenance.certified
    dense = [
        (name, record, held, merit)
        for name, record, held, merit in found
        if "dense_workspace_bytes" in (record.call or {})
    ]
    assert dense
    for name, record, held, merit in dense:
        assert held > 0, name
        call = record.call
        assert call["dense_workspace_sibling_bytes"] == merit + held, name


@pytest.mark.parametrize("producer", ["dense", "predicted"])
def test_the_merit_attachment_takes_its_dense_factor_without_a_copy(
    monkeypatch, producer
):
    # Codex 41#issuecomment-7224506957, compact kernel check: r = 2200,
    # A = [[2I, I], [I, 3I]], admitted at exactly 55,334,400 bytes. The merit's
    # attachment copied the 38,720,000-byte dense factor while the producer's own
    # was alive (at least 77,950,428 bytes owned at once).
    r = 2200
    eye = np.eye(r)
    dense = np.block([[2 * eye, eye], [eye, 3 * eye]])
    rows, cols = np.nonzero(dense.T)
    order = np.lexsort((cols, rows))
    cols, rows = cols[order], rows[order]
    pointers = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=2 * r))))
    matrix = SparseMatrix(
        (2 * r, 2 * r),
        pointers.astype(np.intp),
        cols.astype(np.intp),
        dense.T[rows, cols].astype(np.float64),
    )
    scale = cert_geometry.equilibration(matrix)
    symmetric = cert_geometry.scaled_curvature(matrix, scale)
    if producer == "dense":
        # The remainder is diagonal, so the fill-aware choice takes the sparse
        # factor; withhold it to reach the batched dense producer.
        monkeypatch.setattr(
            "powermean.solve.absorbed_certificate_block.predicted_fill",
            lambda *_a: None,
        )
    record, factor = block_factorized(symmetric, "merit", (0, r), allowance=55_334_400)
    assert isinstance(factor, BlockFactor)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        merit = absorbed_root._block_merit_factor(
            "gamma", (matrix, scale, symmetric), record, factor
        )
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    bm = merit.block_merit
    assert bm is not None
    values = np.linspace(-1.0, 1.0, 2 * r)
    a, b = values[:r], values[r:]
    exact = float(np.sum(0.6 * a * a - 0.4 * a * b + 0.4 * b * b))
    u = merit_whitened(merit, values, Calls())
    np.testing.assert_allclose(float(u @ u), exact, rtol=1e-14)
    if producer == "dense":
        assert record.call["dense_workspace_bytes"] == 55_334_400
        assert np.shares_memory(bm.dense_lower, factor.reduced.values)
        assert not bm.dense_lower.flags.writeable
        # No second r x r factor while the merit attaches.
        assert peak < 8 * r * r // 2
        # A defensive copy, as for an external buffer, whitens bitwise alike.
        copied = replace(merit, block_merit=replace(bm, transfer=False))
        assert not np.shares_memory(copied.block_merit.dense_lower, bm.dense_lower)
        again = merit_whitened(copied, values, Calls())
        np.testing.assert_array_equal(u.view(np.uint64), again.view(np.uint64))
    else:
        assert bm.dense_lower is None
        assert "dense_workspace_bytes" not in (record.call or {})
