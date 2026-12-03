"""Fill-aware choice between the sparse and dense reduced Schur producers (SCHUR4)."""

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.solve import absorbed_certificate_block as certificate_block
from powermean.solve import reduced_execution, schur_fill
from powermean.solve.absorbed_certificate_factor import sparse
from powermean.solve.schur_fill import Pattern, predicted_fill

pytestmark = pytest.mark.algebra


def _patterns(origin, destination, levels, slopes):
    """C, B and G patterns of a two-way Hessian with the origins eliminated.

    Remaining coordinates: ``slopes`` slope columns touching every level, then
    the destination levels. G holds the slope block, slope-destination entries
    and the destination diagonal.
    """
    m, r = levels, slopes + levels
    pairs = np.unique(origin * levels + destination)
    o, d = pairs // levels, pairs % levels
    rows = np.concatenate([np.repeat(np.arange(slopes), m), slopes + d])
    cols = np.concatenate([np.tile(np.arange(m), slopes), o])
    coupling = sparse.csc_array((np.ones(rows.size), (rows, cols)), shape=(r, m))
    g = np.zeros((r, r))
    g[:slopes, :] = g[:, :slopes] = 1.0
    g[np.arange(r), np.arange(r)] = 1.0
    remainder = sparse.csc_array(g)
    right = sparse.csc_array(coupling.T)

    def pattern(matrix):
        matrix.sort_indices()
        return Pattern(matrix.shape, matrix.indptr, matrix.indices)

    return pattern(coupling), pattern(right), pattern(remainder)


def _ring(levels, neighbours):
    origin = np.repeat(np.arange(levels), neighbours)
    destination = (origin + np.tile(np.arange(1, neighbours + 1), levels)) % levels
    return origin, destination


@pytest.mark.parametrize("slopes", [3, 20])
def test_a_ring_remainder_stays_sparse_whatever_the_slopes(slopes):
    # PM-023 shape (bandwidth 10); the slope columns are ordered last and not
    # counted as fill of the FE pattern (the advisor's K-slope overcount).
    choice = predicted_fill(*_patterns(*_ring(1500, 10), 1500, slopes))
    assert choice is not None
    assert choice.sparse
    detail = choice.detail
    # Plain Python values, as a factor record holds them.
    assert all(type(v) in (str, int, float) for v in detail.values())
    assert detail["dense_coordinates"] == slopes
    assert detail["producer"] == "sparse"
    assert (
        schur_fill.SPARSE_COST_RATIO * detail["predicted_sparse_work"]
        <= detail["dense_work"]
    )


def test_a_random_incidence_fills_in_and_keeps_the_dense_producer():
    # Units with four randomly assigned levels each: the remainder starts at
    # about 0.5% density and fills in (PERF item 4, the reviewer's random case).
    rng = np.random.default_rng(3101)
    levels = 1200
    origin = np.repeat(np.arange(levels), 4)
    destination = rng.integers(0, levels, origin.size)
    choice = predicted_fill(*_patterns(origin, destination, levels, 2))
    assert choice is not None
    assert not choice.sparse
    assert choice.detail["producer"] == "dense"


def test_a_possibly_dense_remainder_is_not_predicted():
    # Gravity-like: every origin touches every destination; the product terms
    # exceed r^2 / 8, so no pattern is formed and the existing choice stands.
    levels = 600
    origin = np.repeat(np.arange(levels), levels)
    destination = np.tile(np.arange(levels), levels)
    assert predicted_fill(*_patterns(origin, destination, levels, 2)) is None


def test_a_small_remainder_is_not_predicted():
    size = schur_fill.MIN_PREDICTED_REMAINDER - 10
    assert predicted_fill(*_patterns(*_ring(size, 4), size, 0)) is None


def _ring_frame(levels=600, neighbours=6, dates=2, seed=4):
    rng = np.random.default_rng(seed)
    origin, destination = _ring(levels, neighbours)
    pair = np.arange(origin.size)
    origin, destination = np.repeat(origin, dates), np.repeat(destination, dates)
    pair = np.repeat(pair, dates)
    x = rng.normal(size=(origin.size, 3))
    effect = rng.normal(0, 0.5, levels)[origin]
    effect += rng.normal(0, 0.5, levels)[destination]
    mu = np.exp(0.5 + x @ np.array([0.3, -0.2, 0.1]) + effect)
    return pd.DataFrame(
        {
            "y": rng.poisson(mu).astype(float),
            "x1": x[:, 0],
            "x2": x[:, 1],
            "x3": x[:, 2],
            "o": origin,
            "d": destination,
            "pair": pair,
        }
    )


def _fit_routes(monkeypatch, frame, tau):
    seen = []
    original = certificate_block._factor_parts

    def recorded(parts, kind, **keywords):
        record, factor = original(parts, kind, **keywords)
        seen.append((kind, parts, record))
        return record, factor

    for module in (certificate_block, reduced_execution):
        monkeypatch.setattr(module, "_factor_parts", recorded)
    fit = pm.fit(
        "y ~ x1 + x2 + x3 | o + d",
        frame,
        certification="full",
        omega=1.0,
        tau=tau,
        cluster="pair",
        ssc="none",
    )
    for module in (certificate_block, reduced_execution):
        monkeypatch.setattr(module, "_factor_parts", original)
    return fit, seen


@pytest.mark.parametrize("tau", [1.0, 1.5])
def test_a_weak_graph_fit_takes_the_sparse_producer_in_both_stages(monkeypatch, tau):
    frame = _ring_frame()
    fit, seen = _fit_routes(monkeypatch, frame, tau)
    kinds = {kind for kind, _, _ in seen}
    assert {"ordinary", "curvature"} <= kinds
    for kind, parts, record in seen:
        assert parts.fill is not None, kind
        assert parts.fill.sparse, kind
        assert parts.dense_workspace == 0
        call = record.call
        assert call is not None
        # A truthful record: the sparse factor's call and the prediction, no
        # dense ledger.
        assert call["splu"] is not None
        assert call["fill_prediction"]["producer"] == "sparse"
        assert "dense_workspace_bytes" not in call
        assert "dense_lu" not in call
        assert "dense_cholesky" not in call
    # The dense producer that the allowance alone admitted gives the same fit.
    monkeypatch.setattr(certificate_block, "predicted_fill", lambda *_a: None)
    dense, dense_seen = _fit_routes(monkeypatch, frame, tau)
    assert all(parts.dense_workspace > 0 for _, parts, _ in dense_seen)
    assert fit.coef().index.equals(dense.coef().index)
    np.testing.assert_allclose(fit.coef(), dense.coef(), rtol=1e-9, atol=0)
    np.testing.assert_allclose(fit.vcov(), dense.vcov(), rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(fit.predict(), dense.predict(), rtol=1e-9, atol=0)


def test_a_random_firm_fit_keeps_the_dense_producer(monkeypatch):
    rng = np.random.default_rng(7)
    units, periods, firms = 1500, 4, 1000
    unit = np.repeat(np.arange(units), periods)
    firm = rng.integers(0, firms, unit.size)
    x1, x2 = rng.normal(size=(2, unit.size))
    mu = np.exp(0.3 + 0.25 * x1 - 0.2 * x2 + rng.normal(0, 0.3, firms)[firm])
    frame = pd.DataFrame(
        {"y": rng.gamma(3.0, mu / 3.0), "x1": x1, "x2": x2, "unit": unit, "firm": firm}
    )
    seen = []
    original = certificate_block._factor_parts

    def recorded(parts, kind, **keywords):
        seen.append((kind, parts))
        return original(parts, kind, **keywords)

    for module in (certificate_block, reduced_execution):
        monkeypatch.setattr(module, "_factor_parts", recorded)
    pm.fit("y ~ x1 + x2 | unit + firm", frame, omega=1.0, tau=1.5, cluster="unit")
    assert seen
    for kind, parts in seen:
        assert parts.fill is not None, kind
        assert not parts.fill.sparse, kind
        assert parts.dense_workspace > 0


def _raise_memory_error(*_args, **_kwargs):
    raise MemoryError("optional prediction storage")


def test_an_allocation_failure_declines_the_prediction(monkeypatch):
    # The prediction is optional: a failed allocation inside it keeps the
    # caller's existing producer choice (the reviewer's injected MemoryError).
    patterns = _patterns(*_ring(1500, 10), 1500, 3)
    assert predicted_fill(*patterns) is not None
    monkeypatch.setattr(schur_fill, "reverse_cuthill_mckee", _raise_memory_error)
    assert predicted_fill(*patterns) is None


def test_the_prediction_budget_counts_its_input_arrays(monkeypatch):
    # The arrays allocated before the pattern is formed count against the cap:
    # a cap that covers the formed pattern alone no longer admits the prediction.
    left, right, remainder = _patterns(*_ring(1500, 10), 1500, 3)
    choice = predicted_fill(left, right, remainder)
    assert choice is not None
    r, m = left.shape
    entries = choice.detail["product_terms"] + remainder.rows.size
    pattern_only = schur_fill.PATTERN_ENTRY_BYTES * entries + 64 * (r + m)
    monkeypatch.setattr(schur_fill, "PREDICTION_BYTES", pattern_only)
    assert predicted_fill(left, right, remainder) is None


def test_a_weak_graph_fit_survives_a_failed_prediction(monkeypatch):
    frame = _ring_frame()
    reference, _ = _fit_routes(monkeypatch, frame, 1.0)
    monkeypatch.setattr(schur_fill, "reverse_cuthill_mckee", _raise_memory_error)
    fit, seen = _fit_routes(monkeypatch, frame, 1.0)
    assert seen
    assert all(parts.fill is None for _, parts, _ in seen)
    np.testing.assert_allclose(fit.coef(), reference.coef(), rtol=1e-9, atol=0)
    np.testing.assert_allclose(fit.vcov(), reference.vcov(), rtol=1e-8, atol=1e-14)
