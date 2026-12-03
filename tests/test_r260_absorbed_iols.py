"""Independent explicit-FE references for the separate joint IOLS candidate."""

import json
import math
import warnings
from contextlib import nullcontext
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, optimize

import powermean.solve.iols.absorbed_fit as fitted
import powermean.solve.iols.absorbed_projection as projection
import powermean.solve.iols.absorbed_terminal as terminal
from powermean.errors import (
    ConvergenceError,
    CovarianceWarning,
    CoverageWarning,
    SpecificationError,
)
from powermean.fe.groups import encode_blocks
from powermean.inference.vcov import CovarianceWarning as PrimitiveCovarianceWarning
from powermean.interface import sample as sample_walk
from powermean.model.order_scale import OrderScale
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.solve.iols.absorbed_commuting import CommutingProjection
from powermean.solve.iols.absorbed_equation import Equation
from powermean.solve.iols.absorbed_fit import fit_absorbed_iols
from powermean.solve.iols.absorbed_projection import EffectSpace, ModelSpace
from powermean.solve.iols.options import IolsOptions
from powermean.solve.options import SolverOptions
from powermean.solve.support import SupportResult, select_method
from powermean.solve.support_light import FLAGGED_ATTEMPTS


def fixture(dimensions):
    rng = np.random.default_rng(260)
    n = 240
    groups = [rng.integers(levels, size=n) for levels in (7, 8, 4, 3)[:dimensions]]
    # Disconnected first two blocks, third block nested inside the second.
    if dimensions >= 2:
        groups[1] += 8 * (groups[0] > 3)
    if dimensions >= 3:
        groups[2] = groups[1] // 2
    x = rng.normal(size=(n, 2))
    w = rng.uniform(0.3, 2.5, n)
    o = rng.normal(0, 0.08, n)
    dummy = np.column_stack([np.eye(g.max() + 1)[g] for g in groups])
    q, _, _ = linalg.qr(dummy, pivoting=True, mode="economic")
    design = np.column_stack((x, q[:, : np.linalg.matrix_rank(dummy)]))
    y = np.exp(
        0.19 * x[:, 0] - 0.13 * x[:, 1] + 0.08 * groups[0] + o + rng.normal(0, 0.2, n)
    )
    d = pd.DataFrame({"y": y, "x": x[:, 0], "u": x[:, 1], "w": w, "o": o})
    for j, g in enumerate(groups):
        d[f"g{j}"] = g
    return d, groups, design, o, w


@pytest.mark.parametrize(
    ("dims", "omega", "family"),
    [
        (1, 1, PowerVariance(1)),
        (2, 0.5, PowerVariance(1.5)),
        (3, -1, PowerVariance(2)),
        (4, 1, NB2Variance(0.7)),
        (2, 1, NB2Variance(0)),
        (2, 0.75, PowerVariance(0.5)),
        (2, 1.2, PowerVariance(2.1)),
    ],
)
def test_explicit_fe(dims, omega, family):
    d, _, design, o, _ = fixture(dims)
    w = np.ones(len(d))
    z = d.y.to_numpy() ** omega

    def terms(t):
        m = np.exp(omega * o + design @ t)
        v = (
            m**family.tau
            if isinstance(family, PowerVariance)
            else m + family.kappa * m * m
        )
        return (z - m) * m / v, m * m / v

    start = linalg.lstsq(design, np.log(z) - omega * o)[0]
    root = optimize.root(lambda t: design.T @ (w * terms(t)[0]), start, tol=1e-12)
    assert np.max(np.abs(root.fun)) < 1e-10
    score, fisher = terms(root.x)
    bread = design.T @ ((w * fisher)[:, None] * design)
    influence = (
        linalg.solve(bread, design.T, assume_a="pos").T[:, :2]
        * (w * score)[:, None]
        / omega
    )
    cov = influence.T @ influence * len(d) / (len(d) - 1)
    formula = "y ~ x + u | " + " + ".join(f"g{j}" for j in range(dims))
    warning = isinstance(family, PowerVariance) and family.tau < 1
    with pytest.warns(CoverageWarning) if warning else nullcontext():
        fit = fit_absorbed_iols(
            formula, d, omega=omega, variance=family, offset="o", bread="expected"
        )
    np.testing.assert_allclose(fit.coefficients, root.x[:2] / omega, rtol=0, atol=5e-10)
    np.testing.assert_allclose(
        fit.log_power_mean, o + design @ root.x / omega, rtol=0, atol=5e-10
    )
    np.testing.assert_allclose(fit.covariance, cov, rtol=1e-8, atol=1e-14)
    np.testing.assert_array_equal(fit.positions, np.arange(len(d)))
    np.testing.assert_allclose(
        fit.log_power_mean, o + design[:, :2] @ fit.coefficients + fit.fe_index
    )


def test_log_ols_linear():
    d, _, design, o, _ = fixture(2)
    b = linalg.lstsq(design, np.log(d.y) - o)[0]
    fit = fit_absorbed_iols("y ~ x + u | g0 + g1", d, omega=0, offset="o")
    np.testing.assert_allclose(fit.coef(), b[:2], atol=1e-9)


def test_disconnected_cycle_projection(monkeypatch):
    factor = Mock(side_effect=AssertionError("scalar cycles need no FE factor"))
    monkeypatch.setattr(EffectSpace, "_prepare_cell_factor", factor)
    a = np.repeat(np.arange(12), 6)
    b = a // 6 * 6 + (a % 6 + np.tile(np.arange(6) % 2, 12)) % 6
    w = 0.3 + np.arange(len(a)) % 5
    y = np.sin(np.arange(len(a)))
    design = np.column_stack([np.eye(12)[a], np.eye(12)[b]])
    b0 = linalg.lstsq(np.sqrt(w)[:, None] * design, np.sqrt(w) * y)[0]
    space = EffectSpace((a, b), w, factor_fe=True)
    assert space.cycle_dual is not None and space.chol is None
    np.testing.assert_allclose(space.project(y), design @ b0, atol=1e-13)
    factor.assert_not_called()


def test_gamma_observed_bread_with_zero_rows(monkeypatch):
    factor = Mock(side_effect=AssertionError("nonnegative action should be grouped"))
    monkeypatch.setattr(terminal, "_observed_action", factor)
    d, _, design, o, _ = fixture(1)
    w = np.ones(len(d))
    d.loc[np.arange(0, len(d), 9), "y"] = 0
    z = d.y.to_numpy()

    def score(t):
        return z * np.exp(-o - design @ t) - 1

    root = optimize.root(
        lambda t: design.T @ (w * score(t)), np.zeros(design.shape[1]), tol=1e-12
    )
    assert np.max(np.abs(root.fun)) < 1e-10
    r = score(root.x)
    hessian = design.T @ ((w * (1 + r))[:, None] * design)
    influence = linalg.solve(hessian, design.T).T[:, :2] * (w * r)[:, None]
    fit = fit_absorbed_iols(
        "y ~ x + u | g0", d, omega=1, tau=2, offset="o", bread="observed"
    )
    np.testing.assert_allclose(
        fit.covariance, influence.T @ influence * len(d) / (len(d) - 1), rtol=1e-8
    )
    assert fit.fe_fallbacks == ()
    factor.assert_not_called()


def test_signed_observed_bread_records_factor_fallback():
    a = np.repeat([0, 0, 1, 1], 2)
    b = np.repeat([0, 1, 0, 1], 2)
    x = np.array([1.0, -1, 0, 0, 0, 0, 1, -1])[:, None]
    curvature = np.array([2.0, 2, -0.5, 1, -0.5, 1, 2, 2])
    score = 1e-10 * np.array([1.0, -2, 1, -1, 2, -1, 1, 1])
    space = ModelSpace(x, EffectSpace((a, b), np.ones(len(a))))
    sample = SimpleNamespace(
        active_names=("x",),
        grouping=encode_blocks((a, b)),
        data=SimpleNamespace(weights=None),
        order_scale=OrderScale(1, [1.0]),
    )
    point = SimpleNamespace(
        rows=SimpleNamespace(
            observed_curvature=curvature,
            fisher_curvature=np.ones(len(a)),
            score=score,
        )
    )
    inference, correction = terminal.endpoint(sample, space, point, "observed", 1e-8)
    design = np.column_stack((x, np.eye(2)[a], b == 1))
    hessian = design.T @ (curvature[:, None] * design)
    action = design @ linalg.solve(hessian, design.T @ score)
    influence = score * (design @ linalg.solve(hessian, np.eye(design.shape[1])[:, 0]))
    np.testing.assert_allclose(correction, np.sqrt(np.mean(action**2)), rtol=1e-12)
    np.testing.assert_allclose(
        inference.covariance, [[(influence @ influence) * 8 / 7]], rtol=1e-12
    )
    assert space.effects.fallbacks == [
        "observed endpoint uses checked factor: signed observed curvature"
    ]


@pytest.mark.parametrize(
    ("start", "bracket"), [(None, (0.5, 3)), ([-1.25], (-3, -0.5)), ([1.5], (0.5, 3))]
)
def test_selected_exterior_root(start, bracket):
    x = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    y = np.array([1.0, *([1 / 6] * 6), 1.1])

    def profile_score(beta):
        t = np.exp(beta * x)
        return (x * y) @ t / (y @ t) - x @ (t * t) / (t @ t)

    target = optimize.brentq(profile_score, *bracket)
    with pytest.warns(CoverageWarning):
        fit = fit_absorbed_iols(
            "y ~ x | g", pd.DataFrame({"y": y, "x": x, "g": 0}), tau=0, start=start
        )
    np.testing.assert_allclose(fit.coefficients, [target], rtol=0, atol=2e-10)


@pytest.mark.parametrize("kind", ["analytic", "probability", "frequency"])
@pytest.mark.parametrize("omega", [0.0, 0.5])
def test_weighted_full_call(kind, omega):
    d, _, design, offset, weight = fixture(2)
    weight = 1.0 + np.arange(len(d)) % 3 if kind == "frequency" else weight
    weight[::19] = 0
    d["w"] = weight
    keep = weight > 0
    x, w, o = design[keep], weight[keep], offset[keep]
    y = d.y.to_numpy()[keep]
    if omega == 0:
        root = linalg.lstsq(np.sqrt(w)[:, None] * x, np.sqrt(w) * (np.log(y) - o))[0]
        target = o + x @ root
        score = np.log(y) - target
        curvature = np.ones_like(w)
    else:
        z = y**omega

        def equation(b):
            return x.T @ (w * (z - np.exp(omega * o + x @ b)))

        root = optimize.root(equation, np.zeros(x.shape[1]), tol=1e-12).x
        target = o + x @ root / omega
        curvature = np.exp(omega * target)
        score = z - curvature
    n = w.sum() if kind == "frequency" else len(w)
    influence = linalg.solve(x.T @ ((w * curvature)[:, None] * x), x.T).T[:, :2]
    influence *= ((np.sqrt(w) if kind == "frequency" else w) * score / (omega or 1))[
        :, None
    ]
    fit = fit_absorbed_iols(
        "y ~ x + u | g0 + g1", d, omega=omega, offset="o", weights="w", weight_type=kind
    )
    np.testing.assert_array_equal(fit.positions, np.flatnonzero(keep))
    np.testing.assert_allclose(fit.log_power_mean, target, rtol=0, atol=2e-10)
    np.testing.assert_allclose(
        fit.covariance, influence.T @ influence * n / (n - 1), rtol=2e-8, atol=1e-13
    )
    np.testing.assert_allclose(fit.coefficients, root[:2] / (omega or 1), atol=2e-10)
    np.testing.assert_allclose(
        fit.fe_index + o + x[:, :2] @ fit.coefficients, target, atol=2e-10
    )


@pytest.mark.parametrize("omega", [0.0, 1.0])
def test_all_ones_and_rescaled_weights(omega):
    d, *_ = fixture(1)
    kwargs = {"omega": omega, "offset": "o"}
    plain = fit_absorbed_iols("y ~ x + u | g0", d, **kwargs)
    b, v = (
        (plain.coef(), plain.vcov())
        if omega == 0
        else (plain.coefficients, plain.covariance)
    )
    for scale, kind in [(1, "frequency"), (3.5, "analytic"), (8.0, "probability")]:
        fit = fit_absorbed_iols(
            "y ~ x + u | g0", d.assign(w=scale), weights="w", weight_type=kind, **kwargs
        )
        np.testing.assert_allclose(fit.coefficients, b, atol=1e-10)
        np.testing.assert_allclose(fit.covariance, v, atol=1e-13)


def test_commuting_complete_and_incomplete_tables(monkeypatch):
    # Three two-way margins in a full three-way table. A single missing cell
    # destroys commutativity. The independent residual is its three-way contrast.
    a, b, t = np.indices((25, 21, 20)).reshape(3, -1)
    g = (a * 20 + t, b * 20 + t, a * 21 + b)
    y = np.sin(np.arange(len(a)))
    factor = Mock(side_effect=AssertionError("commuting layouts need no FE factor"))
    monkeypatch.setattr(projection.ConditionalProjection, "prepare", factor)
    space = EffectSpace(g, np.ones(len(a)), factor_fe=True)
    assert space.commuting is not None
    factor.assert_not_called()
    assert (
        CommutingProjection.prepare(tuple(c[:-1] for c in g), np.ones(len(a) - 1))
        is None
    )
    residual = y.reshape(25, 21, 20)
    for axis in range(3):
        residual = residual - residual.mean(axis=axis, keepdims=True)
    np.testing.assert_allclose(space.project(y), y - residual.ravel(), atol=2e-12)

    old = EffectSpace(g, np.ones(len(a)), allow_fast=False)
    fast = space.commuting.coordinates(g, y + 4)
    np.testing.assert_allclose(fast, old.coordinates(y + 4), rtol=0, atol=2e-12)


def test_conditional_gauge():
    rng = np.random.default_rng(168)
    groups = tuple(rng.integers(k, size=12000) for k in (31, 47, 17))
    w = rng.uniform(0.1, 3, len(groups[0]))
    y = 5 + rng.normal(size=len(w))
    space = EffectSpace(groups, w, factor_fe=True)
    assert space.conditional is not None
    old = EffectSpace(groups, w, allow_fast=False)
    np.testing.assert_allclose(
        space.coordinates(y), old.coordinates(y), rtol=0, atol=2e-12
    )


def test_exterior_pilot_and_user_controls(monkeypatch):
    d, *_ = fixture(3)
    original = Equation.solve
    calls = []

    def record(self, *args, **kw):
        calls.append(
            (
                self.tau,
                self.profile_block,
                self.quotient,
                self.space.effects.allow_fast,
                kw.get("grouped_open", False),
            )
        )
        return original(self, *args, **kw)

    monkeypatch.setattr(Equation, "solve", record)
    with pytest.warns(CoverageWarning):
        fit_absorbed_iols("y ~ x + u | g0 + g1 + g2", d, tau=0.5)
    fit_absorbed_iols(
        "y ~ x + u | g0 + g1 + g2", d, tau=1, options=IolsOptions(delta_grid=(1.0,))
    )
    assert calls == [
        (1, 0, False, False, False),
        (0.5, 0, False, False, False),
        (1, 0, False, False, False),
    ]


def test_weak_graph_declines_raw_rank_view():
    a = np.repeat(np.arange(100), 2)
    b = (a + np.tile([0, 1], 100)) % 100
    c = a % 5
    x = np.sin(1.54 * np.arange(len(a)))[:, None]
    space = EffectSpace((a, b, c), np.ones(len(a)))
    theta = 2.0**-49 * np.minimum(a, 100 - a)
    cached = ModelSpace(x, space, rank_within=[(x[:, 0] + theta, 1.0, 2.0**-50)])
    cold = ModelSpace(x, space)
    assert (cached.rank_offers, cached.rank_reused) == (1, 0)
    np.testing.assert_array_equal(cached.slope_map, cold.slope_map)


def test_uniform_weight_extreme_response():
    g = tuple(np.tile(ar, 2000) for ar in np.indices((2, 2, 2)).reshape(3, -1))
    w = np.full(len(g[0]), 8192.0)
    geometry = CommutingProjection.prepare(g, w)
    result = geometry.coordinates(g, np.full(len(w), 2.0**1000))
    np.testing.assert_allclose(result / 2.0**1000, 1 / 3, rtol=2e-14)


def test_ppml_working_response_range_and_profile():
    g = np.arange(60) % 5
    x = np.tile([-1.0, 1.0], 30)[:, None]
    space = ModelSpace(x, EffectSpace((g,), np.ones(len(g))))
    eq = Equation(
        space, np.ones(len(g)), np.zeros(len(g)), PowerVariance(1), quotient=True
    )
    state = np.zeros(1 + len(eq.mass))
    state[0] = 0.7
    fast = eq._ppml_change(state, 0.75)
    np.testing.assert_allclose(
        fast, eq._log_change(state, 0.75, False), rtol=1e-14, atol=1e-14
    )
    state[0] = np.nan
    assert eq._ppml_change(state, 0.5) is None
    with pytest.raises(FloatingPointError, match="nonfinite IOLS trial"):
        eq.step(state, 0.5, False)
    state[0] = 355.0
    assert eq._ppml_change(state, np.exp(-20.0)) is None
    # Without profiling, the positive index reaches 710 on half the rows.
    eq.profile = False
    q = eq.index(state)
    assert np.max(q) > 709.78
    change = eq._log_change(state, np.exp(-20.0), False)
    np.testing.assert_allclose(change[q > 709], -np.exp(q[q > 709] - 20), rtol=2e-13)


def test_order_transform_after_singleton_closure():
    d, *_ = fixture(1)
    d.loc[len(d)] = d.iloc[1]
    d.loc[len(d) - 1, ["y", "g0"]] = [1e300, 99]
    fit = fit_absorbed_iols("y ~ x | g0", d, omega=2, tau=1)
    np.testing.assert_array_equal(fit.positions, np.arange(len(d) - 1))


def test_direct_opening_retries_failed_index_once(monkeypatch):

    d, *_ = fixture(1)
    original = fitted.endpoint
    attempts = []

    def once(*args, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise fitted.IndexCorrectionError("synthetic refused opening")
        return original(*args, **kw)

    monkeypatch.setattr(fitted, "endpoint", once)
    result = fit_absorbed_iols("y ~ x + u | g0", d, tau=1)
    assert len(attempts) == 2
    assert result.newton_rms < 1e-9


def test_cycle_coordinates_at_an_exact_model_root():
    a, b = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    z = np.array([1.02, 0.98, 0.98, 1.02])
    space = ModelSpace(np.empty((4, 0)), EffectSpace((a, b), np.ones(4)))
    eq = Equation(space, z, np.zeros(4), PowerVariance(1), quotient=True)
    update = eq.step(np.zeros(4), 0.5, False)
    np.testing.assert_array_equal(update, np.zeros(4))
    result = fit_absorbed_iols("y ~ 1 | a + b", pd.DataFrame({"y": z, "a": a, "b": b}))
    np.testing.assert_allclose(result.predict(), 1.0, rtol=0, atol=2e-15)


def test_commuting_curvature_bounds_profiled_model():
    a, b, t = np.indices((25, 21, 20)).reshape(3, -1)
    groups = (a * 20 + t, b * 20 + t, a * 21 + b)
    rng = np.random.default_rng(260)
    x = rng.normal(size=(len(a), 2))
    space = ModelSpace(x, EffectSpace(groups, np.ones(len(a))))
    eq = Equation(
        space, np.ones(len(a)), np.zeros(len(a)), PowerVariance(1), quotient=True
    )
    h = np.exp(rng.normal(size=len(a)))
    bound = eq._commuting_curvature(h)
    group = eq.group
    assert 0 < bound < np.max(h)
    for _ in range(4):
        v = space.lift(rng.normal(size=2 + space.effects.bounds[-1]))
        v -= (np.bincount(group, v) / eq.mass)[group]
        profiled = v - (np.bincount(group, h * v) / np.bincount(group, h))[group]
        assert h @ (profiled**2) <= bound * (v @ v)


def test_instruments_refused_on_formula_boundary():
    d, *_ = fixture(1)
    with pytest.raises(SpecificationError, match="instruments"):
        fit_absorbed_iols("y ~ x | g0 | u ~ o", d)


@pytest.mark.parametrize(("tau", "flagged"), [(1, True), (2, True), (1, False)])
def test_r85_original_positions_and_warning(monkeypatch, tau, flagged):
    # Singletons at input positions 0 and 4 disappear before the screen. Both
    # zero rows share a one-sided slope and the surviving positive rows have x=0.
    y = np.array([91, 2, 0, 4, 99, 0, 6, 8], dtype=float)
    d = pd.DataFrame(
        {"y": y, "x": (y == 0).astype(float), "g": [9, 0, 0, 0, 10, 0, 0, 0]}
    )
    if not flagged:
        d.loc[d.y == 0, "y"] = 5.0
    attempts = []

    def inconclusive(problem, controls):
        attempts.append(controls.ir.max_attempts)
        np.testing.assert_array_equal(problem.positions, [1, 2, 3, 5, 6, 7])
        return SupportResult(
            problem,
            controls,
            select_method(problem, controls),
            None,
            None,
            None,
            (),
            None,
            "",
            "attempt_limit",
        )

    monkeypatch.setattr(sample_walk, "analyze_support", inconclusive)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fit_absorbed_iols("y ~ x | g", d, tau=tau)
    notes = [
        w.message
        for w in caught
        if getattr(w.message, "identifier", None) == "coverage.separation_unconfirmed"
    ]
    assert fit.sample_analysis == ("light_flagged_unresolved" if flagged else "light")
    np.testing.assert_array_equal(fit.unconfirmed_positions, [2, 5] if flagged else [])
    assert not fit.unconfirmed_positions.flags.writeable
    assert attempts == ([FLAGGED_ATTEMPTS] if flagged else [])
    assert [note.fields for note in notes] == ([{"rows": 2}] if flagged else [])
    assert all(isinstance(note, CoverageWarning) for note in notes)
    np.testing.assert_array_equal(
        fit.positions, [1, 3, 6, 7] if flagged else [1, 2, 3, 5, 6, 7]
    )
    np.testing.assert_allclose(fit.predict(), 5, rtol=0, atol=1e-13)


@pytest.mark.parametrize("omega", [1, 0])
@pytest.mark.parametrize("case", ["saturated", "ordinary", "replicated"])
def test_saturation_disposition_and_replica_count(monkeypatch, omega, case):
    # The two independent columns are an intercept (one FE) and a binary slope.
    if case == "ordinary":
        d = pd.DataFrame({"y": [1.0, 3.0, 2.0], "x": [0.0, 0.0, 1.0], "g": 0, "w": 1.0})
        means = (
            np.array([2.0, 2.0, 2.0])
            if omega == 1
            else np.array([np.sqrt(3.0), np.sqrt(3.0), 2.0])
        )
        variance = 3 / 16 if omega == 1 else 3 * np.log(3.0) ** 2 / 16
    else:
        d = pd.DataFrame(
            {
                "y": [1.0, 1.0],
                "x": [0.0, 1.0],
                "g": 0,
                "w": [2.0, 1.0] if case == "replicated" else [1.0, 1.0],
            }
        )
        means = np.ones(2)
        variance = 0.0
    kwargs = {"weights": "w", "weight_type": "analytic"} if omega == 0 else {}
    if case == "replicated":
        kwargs = {"weights": "w", "weight_type": "frequency"}
    if case == "saturated":

        def forbidden(*_args, **_kwargs):
            pytest.fail("formed a sandwich for a saturated fit")

        monkeypatch.setattr(fitted, "slope_covariance", forbidden)
        monkeypatch.setattr(terminal, "slope_covariance", forbidden)
    else:
        monkeypatch.setattr(
            terminal, "_indicator_rank", lambda *_: pytest.fail("unneeded FE rank")
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit_absorbed_iols(
            "y ~ x | g", d, omega=omega, tau=None if omega == 0 else 1, **kwargs
        )
    notes = [w.message for w in caught if isinstance(w.message, CovarianceWarning)]
    np.testing.assert_array_equal(result.positions, np.arange(len(d)))
    np.testing.assert_allclose(result.predict(), means, rtol=0, atol=2e-10)
    beta = np.log(means[-1]) - np.log(means[0])
    np.testing.assert_allclose(result.coefficients, [beta], rtol=0, atol=2e-10)
    np.testing.assert_allclose(result.fe_index, np.log(means[0]), rtol=0, atol=2e-10)
    assert result.covariance.shape == (1, 1)
    if case == "saturated":
        assert result.covariance_note == "covariance.saturated"
        assert [(n.identifier, n.fields) for n in notes] == [
            ("covariance.saturated", {"count": 2, "rank": 2})
        ]
        assert np.isnan(result.covariance).all()
    else:
        assert result.covariance_note is None
        assert not any(n.identifier == "covariance.saturated" for n in notes)
        np.testing.assert_allclose(
            result.covariance, [[variance]], rtol=1e-10, atol=1e-15
        )


@pytest.mark.parametrize(
    ("magnitude", "scale", "variance", "se", "primitive_wide"),
    [
        pytest.param(
            2.0**-550,
            2.0**-200,
            3 * 2.0**-700,
            math.sqrt(3) * 2.0**-350,
            True,
            id="wide-working",
        ),
        pytest.param(
            5 * 2.0**509,
            2.0**200,
            75 * 2.0**618,
            math.sqrt(75) * 2.0**309,
            False,
            id="factor-overflow",
        ),
        pytest.param(
            2.0**-550,
            1.0,
            None,
            math.sqrt(3) * 2.0**-550,
            True,
            id="reported-matrix-underflow",
        ),
        pytest.param(0.25, 1.0, 3 / 16, math.sqrt(3) / 4, False, id="ordinary"),
    ],
)
def test_covariance_range_at_endpoint(
    monkeypatch, record_property, *, magnitude, scale, variance, se, primitive_wide
):
    # One coefficient, three original rows, Stata's 3/2 correction.
    # The exact variance and SE are 3*(magnitude/scale)**2 and sqrt(3)*magnitude/scale.
    rows = np.array([[magnitude], [-magnitude], [0.0]])
    sample = SimpleNamespace(
        data=SimpleNamespace(weights=None), order_scale=OrderScale(1, [scale])
    )
    primitive = terminal.ordinary_hc_covariance
    wide_calls = []

    def contract(*args, **kwargs):
        estimate = primitive(*args, **kwargs)
        wide_calls.append(estimate.exact is not None)
        return estimate

    monkeypatch.setattr(terminal, "ordinary_hc_covariance", contract)
    answer = terminal.slope_covariance(sample, rows)
    reported = fitted._reported_covariance(answer, SimpleNamespace(k=1), "observed")
    assert wide_calls == [primitive_wide]
    assert reported.note is None
    np.testing.assert_array_equal(reported.standard_errors, [se])
    assert not reported.standard_errors.flags.writeable
    if variance is None:
        assert reported.covariance is None
        assert (
            reported.covariance_error
            == "a reported covariance is not representable in float64"
        )
    else:
        assert reported.covariance_error is None
        np.testing.assert_array_equal(reported.covariance, [[variance]])
        assert not reported.covariance.flags.writeable
    record_property("hc_calls", len(wide_calls))
    record_property("primitive_wide", str(wide_calls[0]))
    record_property(
        "reported_variance",
        "unavailable" if variance is None else float(reported.covariance[0, 0]).hex(),
    )
    record_property("reported_se", float(reported.standard_errors[0]).hex())


def _weighted_rank_input(case):
    if case == "ordinary":
        return "y ~ x | g", pd.DataFrame(
            {"y": [1.0, 4.0, 2.0], "x": [0.0, 0.0, 1.0], "w": [2, 1, 3], "g": 0}
        )
    x = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    if case == "first-row-shift":
        x = np.vstack((-x, 2.0**-60 * x))
        weights = np.repeat([2.0**-240, 1.0], 4)
        groups = np.repeat([0, 1], 4)
    else:
        relative = 2.0**-60 if case == "rank-one" else 3 * np.finfo(float).eps
        weights = [1.0, 1.0, relative**2, relative**2]
        groups = 0
    return "y ~ x + u | g", pd.DataFrame(
        {"y": 1.0, "x": x[:, 0], "u": x[:, 1], "g": groups, "w": weights}
    )


def _assert_weighted_rank_fit(fit, case, rows):
    np.testing.assert_array_equal(fit.positions, np.arange(rows))
    if case == "ordinary":
        np.testing.assert_allclose(fit.coefficients, [math.log(2) / 3], rtol=1e-13)
        np.testing.assert_allclose(fit.fe_index, math.log(4) / 3, rtol=1e-13)
        np.testing.assert_allclose(
            fit.covariance, [[4 * math.log(4) ** 2 / 45]], rtol=1e-13
        )
        np.testing.assert_allclose(
            fit.predict(), [4 ** (1 / 3), 4 ** (1 / 3), 2], rtol=1e-13
        )
    else:
        np.testing.assert_array_equal(fit.coefficients, [0.0, 0.0])
        np.testing.assert_array_equal(fit.fe_index, np.zeros(8))
        np.testing.assert_array_equal(fit.predict(), np.ones(8))


@pytest.mark.parametrize(
    "case", ["rank-one", "original-dimensions", "first-row-shift", "ordinary"]
)
def test_weighted_log_ols_rank(monkeypatch, record_property, case):
    formula, data = _weighted_rank_input(case)
    size = 1 if case == "ordinary" else 2
    prepare = Mock(wraps=fitted._prepare_owned_sample)
    qr = Mock(wraps=linalg.qr)
    solve = Mock(wraps=linalg.solve_triangular)
    monkeypatch.setattr(fitted, "_prepare_owned_sample", prepare)
    monkeypatch.setattr(
        projection, "linalg", SimpleNamespace(qr=qr, solve_triangular=solve)
    )
    project = EffectSpace.project
    direct_svd = projection.direct_svd
    check_rank = projection._check_weighted_linear_rank
    columns = []
    shapes = []
    times = []

    def project_once(self, values):
        if not qr.called:
            columns.append(values.shape)
        return project(self, values)

    def track_svd(matrix):
        shapes.append(matrix.shape)
        return direct_svd(matrix)

    def timed_rank(within, factor):
        start = perf_counter_ns()
        try:
            return check_rank(within, factor)
        finally:
            times.append(perf_counter_ns() - start)

    monkeypatch.setattr(EffectSpace, "project", project_once)
    monkeypatch.setattr(projection, "direct_svd", track_svd)
    monkeypatch.setattr(projection, "_check_weighted_linear_rank", timed_rank)
    refused = case in {"rank-one", "original-dimensions"}
    warning = (
        pytest.warns(PrimitiveCovarianceWarning, match="zero_covariance")
        if case == "first-row-shift"
        else nullcontext()
    )
    failure = pytest.raises(ConvergenceError) if refused else nullcontext()
    with warning, failure as rejection:
        fit = fit_absorbed_iols(
            formula,
            data,
            omega=0,
            weights="w",
            weight_type="frequency" if case == "ordinary" else "analytic",
        )
    expected_shapes = [(size, size)]
    if refused:
        expected_shapes.append((4, 2))
        err = rejection.value
        assert err.status == "rank_deficient"
        assert err.last_state.shape == (4, 2)
        assert err.last_state.rank == 1
        assert err.last_state.cutoff == 4 * np.finfo(float).eps * math.sqrt(2.0)
        assert (
            err.fields["reason"]
            == f"numerical rank 1 of 2 at the cutoff {err.last_state.cutoff:.3e}"
        )
    else:
        _assert_weighted_rank_fit(fit, case, len(data))
    assert prepare.call_count == 1
    assert columns == [(len(data),)] * size
    assert qr.call_count == 1
    assert solve.call_count == int(not refused)
    assert shapes == expected_shapes
    assert len(times) == 1
    record_property(
        "weighted_rank",
        json.dumps(
            {
                "rank_check_ns": times[0],
                "svd_shapes": shapes,
                "qr_shape": qr.call_args.args[0].shape,
                "prepared_bytes": qr.call_args.args[0].nbytes,
                "preparations": prepare.call_count,
                "within_column_projections": len(columns),
                "triangular_solves": solve.call_count,
                "status": "rank_deficient" if refused else "accepted",
            }
        ),
    )


@pytest.mark.parametrize("case", ["weak", "mixed-weak", "ordinary"])
def test_failed_two_way_schur_projection(monkeypatch, record_property, case):
    left = np.repeat(np.arange(10), 2)
    right = np.tile([0, 1], 10)
    light = 2.0**-60
    weights = np.tile([light, 1.0] if case != "ordinary" else [1.0, 2.0], 10)
    if case == "mixed-weak":
        weights[:12] = np.tile([1.0, light], 6)
    values = right.astype(float)  # Already additive on every row, including weak edges.
    factor = Mock(wraps=linalg.cho_factor)
    monkeypatch.setattr(linalg, "cho_factor", factor)
    grouped_solve = projection.lsmr
    iterations = []

    def track(operator, rhs, **options):
        answer = grouped_solve(operator, rhs, **options)
        iterations.append({"stop": int(answer[1]), "iterations": int(answer[2])})
        return answer

    monkeypatch.setattr(projection, "lsmr", track)
    space = EffectSpace((left, right), weights, factor_fe=True)
    residual = values - space.project(values)
    level_errors = [
        float(np.max(np.abs(np.bincount(g, weights * residual) / m)))
        for g, m in zip(space.groups, space.mass, strict=True)
    ]
    row_error = float(np.max(np.abs(residual)))
    fallback = space.schur is None
    record_property(
        "two_way_projection",
        json.dumps(
            {
                "case": case,
                "schur_attempts": factor.call_count,
                "grounded_scalar": float(factor.call_args.args[0][0, 0]),
                "backend": "grouped LSMR" if fallback else "two-way Schur",
                "lsmr": iterations,
                "max_abs_row_error": row_error,
                "max_abs_level_mean_errors": level_errors,
                "indicator_rank": int(space.indicator_rank),
            }
        ),
    )
    assert factor.call_count == 1
    assert factor.call_args.args[0].shape == (1, 1)
    assert space.indicator_rank == 11
    assert fallback == (case != "ordinary")
    assert len(iterations) == int(fallback)
    if fallback:
        assert space.operator.shape == (20, 12)
    assert max(row_error, *level_errors) <= SolverOptions().tol
