"""The absorbed start of mixed fits (solve.mixed_absorbed)."""

from __future__ import annotations

import contextlib
import gc
import weakref
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface import cancelled_fit
from powermean.solve import (
    cancelled_certificate,
    cancelled_gamma_certificate,
    cancelled_gamma_support,
    cancelled_loss,
    cancelled_merit,
    cancelled_root_attempt,
    mixed_absorbed,
)
from powermean.solve.cancelled_gamma import GammaInverse
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.warm_joint_native import NativeProjection


def _panel(seed: int, units: int = 300, firms: int = 40, rows: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), rows)
    n = unit.size
    firm = rng.integers(0, firms, n)
    year = np.tile(np.arange(rows), units)
    x1, x2 = rng.normal(size=(2, n))
    eta = 0.2 + 0.2 * x1 - 0.1 * x2 + rng.normal(0, 0.3, units)[unit]
    eta = eta + rng.normal(0, 0.2, firms)[firm] + rng.normal(0, 0.1, rows)[year]
    y = rng.gamma(2.0, np.exp(eta) / 2.0)
    return pd.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "unit": unit, "firm": firm, "year": year}
    )


def test_demeaning_effects_indexed_by_code() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    groups = np.sort(rng.integers(0, 20, n))
    levels = rng.permutation(np.arange(n) % 300)
    work = mixed_absorbed.DemeaningWork()
    demeaning = mixed_absorbed.Demeaning([groups, levels], work)
    demeaning.reweight(np.ones(n))
    a, b = rng.normal(size=300), rng.normal(size=20)
    y = a[levels] + b[groups]
    residual, (cg, cl) = demeaning.demean(y[:, None], rtol=1e-15, atol=0.0)
    assert np.max(np.abs(residual)) < 1e-12
    assert np.max(np.abs(cg[groups, 0] + cl[levels, 0] - y)) < 1e-12
    assert work.calls == 1
    assert work.failed == 0


def test_demeaning_uses_one_checked_native_setup_for_each_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(41)
    n = 200
    blocks = [np.arange(n) % 10, rng.permutation(np.arange(n) % 13)]
    responses = rng.normal(size=(n, 3))
    dummy = np.column_stack([b[:, None] == np.unique(b) for b in blocks])
    work = mixed_absorbed.DemeaningWork()
    projection = mixed_absorbed.Demeaning(
        blocks, work, AbsorbedOptions(absorbed="index"), slope_count=2
    )
    setup_weights = []
    actual = NativeProjection.solver

    def counted(self, weights):
        setup_weights.append(weights)
        return actual(self, weights)

    monkeypatch.setattr(NativeProjection, "solver", counted)
    for iteration, weights in enumerate(
        (np.ones(n), rng.uniform(0.5, 1.5, n)), start=1
    ):
        projection.reweight(weights)
        slopes, _ = projection.demean(
            responses[:, :2], rtol=1e-10, atol=0.0, slopes=True
        )
        rhs, _ = projection.demean(responses[:, 2:], rtol=1e-10, atol=0.0)
        sqrt_weight = np.sqrt(weights)[:, None]
        coefficients = np.linalg.lstsq(
            sqrt_weight * dummy, sqrt_weight * responses, rcond=None
        )[0]
        expected = responses - dummy @ coefficients
        np.testing.assert_allclose(
            np.column_stack((slopes, rhs)), expected, rtol=1e-8, atol=1e-10
        )
        assert len(setup_weights) == iteration
        np.testing.assert_array_equal(setup_weights[-1], weights)
    assert work.native_setups == 2
    assert work.native_calls == 4


def _fit(df: pd.DataFrame, formula: str, **kw: object) -> pm.FitResult:
    return pm.fit(formula, df, **kw)


CASES = [
    ("y ~ x1 + x2 | unit + firm", "unit", {"tau": 1.5}),
    ("y ~ x1 + x2 | unit + firm + year", "unit", {"tau": 2.0}),
    ("y ~ x1 + x2 | unit + firm", "firm", {"tau": 2.1}),
    ("y ~ x1 + x2 | unit + firm", "unit", {"variance": pm.NB2(0.7), "omega": 0.5}),
]


@pytest.mark.parametrize(("formula", "cancel", "kw"), CASES)
def test_absorbed_start_keeps_the_fit(
    formula: str, cancel: str, kw: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _panel(11)
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    taken: list[mixed_absorbed.AbsorbedStart | None] = []
    original = mixed_absorbed.absorbed_start

    def counted(*args: object, **kwargs: object) -> object:
        found = original(*args, **kwargs)  # type: ignore[arg-type]
        taken.append(found)
        return found

    monkeypatch.setattr(cancelled_fit, "absorbed_start", counted)
    new = _fit(df, formula, cancel=cancel, **kw)
    assert taken
    start = taken[0]
    assert start is not None
    assert start.work.native_setups > 0
    assert start.work.native_calls > 0
    monkeypatch.setattr(cancelled_fit, "absorbed_start", lambda *_a, **_k: None)
    old = _fit(df, formula, cancel=cancel, **kw)
    assert str(new.provenance.status) == str(old.provenance.status)
    np.testing.assert_allclose(
        new.coef().values, old.coef().values, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        new.vcov().values, old.vcov().values, rtol=1e-8, atol=1e-14
    )
    assert np.array_equal(new.sample.positions, old.sample.positions)


def test_start_reuses_the_equations_at_an_accepted_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    points: list[tuple[object, bytes]] = []
    original = mixed_absorbed._Mixed.state

    def counted(self, theta, variance):
        points.append((variance, theta.tobytes()))
        return original(self, theta, variance)

    swept = mixed_absorbed._Mixed._swept_start
    full_projection = mixed_absorbed._Mixed.gmres
    projected: list[bool] = []
    rounding_fallbacks: list[float] = []

    def counted_sweep(self, st, opening, tol, rtol):
        assert tol * tol > mixed_absorbed.ROUNDING_STOP
        direction = swept(self, st, opening, tol, rtol)
        projected.append(direction is not None)
        return direction

    def counted_projection(self, st, opening, tol, rtol):
        if "rho" in st and tol * tol <= mixed_absorbed.ROUNDING_STOP:
            rounding_fallbacks.append(tol)
        return full_projection(self, st, opening, tol, rtol)

    monkeypatch.setattr(mixed_absorbed._Mixed, "state", counted)
    monkeypatch.setattr(mixed_absorbed._Mixed, "_swept_start", counted_sweep)
    monkeypatch.setattr(mixed_absorbed._Mixed, "gmres", counted_projection)
    panel, formula = _panel(11), "y ~ x1 + x2 | unit + firm"
    result = _fit(panel, formula, cancel="unit", tau=1.5)
    assert result.provenance.status == "converged"
    assert any(projected)
    assert rounding_fallbacks
    assert len(points) > 4
    assert all(previous != current for previous, current in pairwise(points))

    monkeypatch.setattr(mixed_absorbed._Mixed, "_swept_start", lambda *_: None)
    projected_fallback = _fit(panel, formula, cancel="unit", tau=1.5)
    _same(result, projected_fallback)
    np.testing.assert_array_equal(
        result.sample.positions, projected_fallback.sample.positions
    )


def test_cancel_only_and_small_fits_are_not_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _panel(3)
    seen_small: list[object] = []
    original_small = mixed_absorbed.absorbed_start

    def small(*args: object, **kwargs: object) -> object:
        seen_small.append(original_small(*args, **kwargs))  # type: ignore[arg-type]
        return seen_small[-1]

    monkeypatch.setattr(cancelled_fit, "absorbed_start", small)
    pm.fit("y ~ x1 + x2 | unit + firm", df, cancel="unit", tau=1.5)
    assert seen_small == [None]
    monkeypatch.undo()
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    seen: list[object] = []
    original = mixed_absorbed.absorbed_start

    def counted(capture: object, *args: object, **kwargs: object) -> object:
        seen.append(original(capture, *args, **kwargs))  # type: ignore[arg-type]
        return seen[-1]

    cancelled_fit.absorbed_start, saved = counted, cancelled_fit.absorbed_start  # type: ignore[assignment]
    try:
        pm.fit("y ~ x1 + x2 | unit", df, cancel="unit", tau=1.5)
    finally:
        cancelled_fit.absorbed_start = saved
    assert seen == [None]


def test_cost_routing_declines_where_dense_work_is_cheaper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _panel(11)
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e-5)
    seen: list[object] = []
    original = mixed_absorbed.absorbed_start

    def counted(*args: object, **kwargs: object) -> object:
        seen.append(original(*args, **kwargs))  # type: ignore[arg-type]
        return seen[-1]

    monkeypatch.setattr(cancelled_fit, "absorbed_start", counted)
    pm.fit("y ~ x1 + x2 | unit + firm", df, cancel="unit", tau=1.5)
    assert seen == [None]


def test_affordable_counts_rows_blocks_and_sweeps() -> None:
    ratio = mixed_absorbed.ROUTE_RATIO
    d = 5001
    limit = ratio * d**3
    assert mixed_absorbed._affordable(8, 20000, 2, d)
    assert not mixed_absorbed._affordable(int(limit // 40000) + 1, 20000, 2, d)


def _base_and_seams(
    monkeypatch: pytest.MonkeyPatch, seam: object, start: object = None
) -> tuple[pm.FitResult, pm.FitResult, list[str]]:
    """The fit with the absorbed start disabled, and with ``seam`` on _execute_route."""
    df = _panel(11)
    formula, kw = "y ~ x1 + x2 | unit + firm", {"cancel": "unit", "tau": 1.5}
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    monkeypatch.setattr(cancelled_fit, "absorbed_start", lambda *_a, **_k: None)
    base = pm.fit(formula, df, **kw)
    monkeypatch.undo()
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    if start is not None:
        monkeypatch.setattr(cancelled_fit, "absorbed_start", start)
    seen: list[str] = []
    original = cancelled_fit._execute_route

    def route(*args: object, **kwargs: Any) -> object:
        speculative = kwargs["policy"].start is not None
        seen.append("speculative" if speculative else "base")
        return seam(original, speculative, *args, **kwargs)  # type: ignore[operator]

    monkeypatch.setattr(cancelled_fit, "_execute_route", route)
    return base, pm.fit(formula, df, **kw), seen


def _same(a: pm.FitResult, b: pm.FitResult) -> None:
    assert str(a.provenance.status) == str(b.provenance.status)
    np.testing.assert_allclose(a.coef().values, b.coef().values, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a.vcov().values, b.vcov().values, rtol=1e-8, atol=1e-14)


def test_actual_mixed_root_can_take_a_checked_absorbed_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _panel(11)
    formula = "y ~ x1 + x2 | unit + firm"
    monkeypatch.setattr(cancelled_fit, "absorbed_start", lambda *_a, **_k: None)
    original = mixed_absorbed.MixedNewton._swept_direction
    directions: list[bool] = []

    def counted(self, state, omega, threshold):
        direction = original(self, state, omega, threshold)
        if direction is not None:
            assert np.max(np.abs(state.jac_vec(direction) - state.score)) <= threshold
        directions.append(direction is not None)
        return direction

    monkeypatch.setattr(mixed_absorbed.MixedNewton, "_swept_direction", counted)
    fit = pm.fit(formula, df, cancel="unit", tau=1.5)
    assert fit.provenance.status == "converged"
    assert any(directions)

    fallback_calls: list[bool] = []
    fallback_factor = cancelled_root_attempt.newton_factor

    def counted_factor(*args, **kwargs):
        fallback_calls.append(True)
        return fallback_factor(*args, **kwargs)

    def decline(self, *_):
        assert not self._projection_affordable

    def no_full_projection(*_a, **_k):
        raise AssertionError("a declined short sweep should go to the original factor")

    monkeypatch.setattr(mixed_absorbed.MixedNewton, "_swept_direction", decline)
    monkeypatch.setattr(mixed_absorbed._Mixed, "prepare", no_full_projection)
    monkeypatch.setattr(cancelled_root_attempt, "newton_factor", counted_factor)
    fallback = pm.fit(formula, df, cancel="unit", tau=1.5)
    assert fallback_calls
    _same(fit, fallback)
    np.testing.assert_array_equal(fit.sample.positions, fallback.sample.positions)


@pytest.mark.parametrize(
    ("decline_trial", "has_zeros"), [(False, False), (True, False), (False, True)]
)
def test_fixed_gamma_merit_matches_cholesky_across_line_search(
    decline_trial: bool, has_zeros: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _panel(11)
    if has_zeros:
        df.loc[df.index % 4 == 0, "y"] = 0.0
    formula = "y ~ x1 + x2 | unit + firm"
    options = {"cancel": "unit", "tau": 1.5, "start": [0.0, 0.0]}
    with monkeypatch.context() as patch:
        patch.setattr(cancelled_merit._GammaAbsorption, "bind", lambda *_: None)
        factored = _fit(df, formula, **options)
    original = cancelled_merit._GammaAbsorption.offer
    offers = []

    def offer(self, score):
        offers.append(score)
        if decline_trial and len(offers) == 2:
            return None
        return original(self, score)

    monkeypatch.setattr(cancelled_merit._GammaAbsorption, "offer", offer)
    fitted = _fit(df, formula, **options)
    assert fitted.provenance.status == "converged"
    _same(fitted, factored)
    assert len(offers) >= 2
    work = {step.name: step.completed for step in fitted._fe.envelope.work.counts}
    assert work.get("gamma_positive_support", 0) == int(has_zeros)
    assert work.get("merit_cholesky", 0) == int(decline_trial)
    assert work.get("merit_absorbed_fallback", 0) == int(decline_trial)
    before = factored._fe.envelope.root_stages[0].attempts[0]
    after = fitted._fe.envelope.root_stages[0].attempts[0]
    assert after.backtracks == before.backtracks
    np.testing.assert_allclose(
        [after.initial_merit, after.final_merit],
        [before.initial_merit, before.final_merit],
        rtol=1e-10,
        atol=1e-22,
    )


@pytest.mark.parametrize("tau", [2.0, 1.5])
@pytest.mark.parametrize("has_zeros", [False, True])
def test_convex_gamma_attempts_use_absorption_before_factoring(
    tau: float, has_zeros: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _panel(11)
    if has_zeros:
        df.loc[df.index % 4 == 0, "y"] = 0.0
    formula = "y ~ x1 + x2 | unit + firm"
    monkeypatch.setattr(cancelled_fit, "absorbed_start", lambda *_a, **_k: None)
    options = {"cancel": "unit", "tau": tau}
    fitted = _fit(df, formula, **options)
    work = {step.name: step.completed for step in fitted._fe.envelope.work.counts}
    assert fitted.provenance.status == "converged"
    assert work["gamma_absorbed_direction"] > 0
    assert work.get("gamma_positive_support", 0) == int(has_zeros)
    assert "gamma_attempt_hessian" not in work
    if tau != 2.0:
        assert fitted._fe.envelope.initializer.admitted

    monkeypatch.setattr(
        cancelled_loss.CancelledLinearLoss, "gamma_step", lambda *_: None
    )
    factored = _fit(df, formula, **options)
    work = {step.name: step.completed for step in factored._fe.envelope.work.counts}
    assert work["gamma_attempt_hessian"] > 0
    _same(fitted, factored)
    np.testing.assert_array_equal(fitted.sample.positions, factored.sample.positions)


def test_gamma_support_residues_use_exact_dyadic_values() -> None:
    prime = (1 << 31) - 1
    values = np.asarray(
        [0.0, -0.875, np.nextafter(0.0, 1.0), np.finfo(float).max, np.pi]
    )
    expected = [
        numerator * pow(denominator, -1, prime) % prime
        for numerator, denominator in [
            float(value).as_integer_ratio() for value in values
        ]
    ]
    np.testing.assert_array_equal(
        cancelled_gamma_support._residues(values, prime), expected
    )


@pytest.mark.parametrize(
    "family", ["gamma", "ppml", "nb2_zero", "interior", "nb2", "signed"]
)
def test_mixed_operator_certificate_reuses_checked_actions(
    family: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _panel(11)
    formula = "y ~ x1 + x2 | unit + firm"
    options: dict[str, object] = {"cancel": "unit"}
    signed_found: list[bool] = []
    if family == "nb2":
        options["variance"] = pm.NB2(0.7)
    elif family == "nb2_zero":
        options["variance"] = pm.NB2(0.0)
    elif family == "ppml":
        options["tau"] = 1.0
    elif family == "interior":
        options["tau"] = 1.5
    elif family == "signed":
        df = _panel(41, units=64, firms=24, rows=24)
        options["tau"] = 0.5
        original = cancelled_certificate.signed_certificate

        def record_signed(state, *args):
            found = original(state, *args)
            signed_found.append(
                found is not None and bool((state.full_state.k < 0).any())
            )
            return found

        monkeypatch.setattr(cancelled_certificate, "signed_certificate", record_signed)
    else:
        options["tau"] = 2.0
    use = _fit(df, formula, certification="full", **options)
    certificate = use._fe.envelope.certificate
    work = {part.name: part.completed for part in use._fe.envelope.work.counts}
    assert use.provenance.certified
    offer_family = "ppml" if family == "nb2_zero" else family
    assert work[f"{offer_family}_certificate_offer"] >= 1
    if family == "signed":
        assert any(signed_found)
    else:
        assert "hessian_materialization" not in work
    assert certificate.measures.conditioning_method == "operator_lower_bound"
    assert certificate.measures.rcond > certificate.controls.rcond_min

    offer = "signed_certificate" if family == "signed" else "operator_certificate"
    monkeypatch.setattr(cancelled_certificate, offer, lambda *_: None)
    factors = _fit(df, formula, certification="full", **options)
    factored = factors._fe.envelope.certificate
    assert factored.measures.conditioning_method == "factor_estimate"
    assert factored.measures.rcond >= certificate.measures.rcond
    assert certificate.measures.score_metric == "current_symmetric_hessian"
    np.testing.assert_allclose(
        certificate.measures.scaled_score, factored.measures.scaled_score, rtol=1e-8
    )
    _same(use, factors)
    np.testing.assert_array_equal(use.sample.positions, factors.sample.positions)
    np.testing.assert_array_equal(certificate.hessian, factored.hessian)
    np.testing.assert_allclose(
        certificate.correction, factored.correction, rtol=1e-8, atol=1e-18
    )


def test_mixed_ppml_reuses_the_checked_symmetric_solution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _panel(11)
    formula = "y ~ x1 + x2 | unit + firm"
    solve = GammaInverse.solve
    calls: list[tuple[str, str]] = []
    reject_symmetric = False

    def observe(self, score, original, *, action="gram", trial_action=None):
        calls.append((action, original.__name__))
        if (
            reject_symmetric
            and action == "symmetric"
            and original.__name__ == "jac_vec"
        ):
            return None
        return solve(self, score, original, action=action, trial_action=trial_action)

    monkeypatch.setattr(GammaInverse, "solve", observe)
    fitted = pm.fit(formula, df, certification="full", cancel="unit", tau=1.0)
    assert fitted.provenance.certified
    assert ("symmetric", "jac_vec") in calls
    assert ("symmetric", "jac_t_vec") in calls
    assert ("symmetric", "symmetrized") not in calls

    reject_symmetric = True
    calls.clear()
    fallback = pm.fit(formula, df, certification="full", cancel="unit", tau=1.0)
    assert fallback.provenance.certified
    assert ("general", "jac_vec") in calls
    assert ("symmetric", "symmetrized") in calls
    _same(fitted, fallback)


@pytest.mark.parametrize("dispersion", [None, 0.7])
def test_observed_certificate_preconditioner_retains_group_fallback(
    dispersion: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel(11)
    formula = "y ~ x1 + x2 | unit + firm"
    options = {"tau": 1.5} if dispersion is None else {"variance": pm.NB2(dispersion)}
    original = cancelled_gamma_certificate.checked_certificate_actions
    weighted_attempts: list[bool] = []
    reject_weighted = False

    def check(state, inverse, lower, **kwargs):
        if kwargs["nonuniform"]:
            weighted = inverse.weight is inverse.diagonal
            weighted_attempts.append(weighted)
            if weighted and reject_weighted:
                return None
        return original(state, inverse, lower, **kwargs)

    monkeypatch.setattr(
        cancelled_gamma_certificate, "checked_certificate_actions", check
    )
    fitted = _fit(panel, formula, certification="full", cancel="unit", **options)
    assert fitted.provenance.certified
    assert weighted_attempts == [True]

    reject_weighted = True
    weighted_attempts.clear()
    fallback = _fit(panel, formula, certification="full", cancel="unit", **options)
    assert fallback.provenance.certified
    assert weighted_attempts == [True, False]
    assert (
        fallback._fe.envelope.certificate.measures.conditioning_method
        == "operator_lower_bound"
    )
    _same(fitted, fallback)


def test_an_allocation_failure_of_the_speculative_route_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def seam(original: Any, speculative: bool, *args: object, **kwargs: Any) -> object:
        if speculative:
            raise MemoryError
        return original(*args, **kwargs)

    base, fit, seen = _base_and_seams(monkeypatch, seam)
    assert seen == ["speculative", "base"]
    _same(base, fit)


def test_an_allocation_failure_inside_the_absorbed_solve_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*_args: object, **_kwargs: object) -> object:
        raise MemoryError

    monkeypatch.setattr(mixed_absorbed, "_chart", failing)
    seen: list[object] = []
    original = mixed_absorbed.absorbed_start

    def counted(*args: object, **kwargs: object) -> object:
        seen.append(original(*args, **kwargs))  # type: ignore[arg-type]
        return seen[-1]

    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    monkeypatch.setattr(cancelled_fit, "absorbed_start", counted)
    pm.fit("y ~ x1 + x2 | unit + firm", _panel(11), cancel="unit", tau=1.5)
    assert seen == [None]


def test_the_rejected_attempt_is_released_before_the_base_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: list[weakref.ReferenceType[object]] = []
    alive_at_base: list[bool] = []
    provider_clear: list[bool] = []

    def seam(original: Any, speculative: bool, *args: object, **kwargs: Any) -> object:
        if speculative:
            ex = original(*args, **kwargs)
            rejected = replace(ex, status="solver_error")
            held.append(weakref.ref(rejected))
            return rejected
        gc.collect()
        alive_at_base.append(held[0]() is not None)
        provider = kwargs["provider"]
        provider_clear.append(
            provider.latest is None
            and provider.rhs is None
            and provider.wz_shared is None
            and not provider.held
        )
        return original(*args, **kwargs)

    base, fit, seen = _base_and_seams(monkeypatch, seam)
    assert seen == ["speculative", "base"]
    assert alive_at_base == [False]
    assert provider_clear == [True]
    _same(base, fit)


def test_the_absorbed_solve_is_charged_to_the_route_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budgets: list[tuple[int, int]] = []
    used: list[tuple[int, int]] = []
    original_start = mixed_absorbed.absorbed_start

    def start(*args: object, **kwargs: Any) -> object:
        found = original_start(*args, **kwargs)  # type: ignore[arg-type]
        assert found is not None
        used.append((found.work.outer, found.work.evaluations))
        return found

    def seam(original: Any, speculative: bool, *args: object, **kwargs: Any) -> object:
        options = args[3]
        budgets.append((options.max_iter, options.max_evaluations))  # type: ignore[attr-defined]
        return original(*args, **kwargs)

    _, _, seen = _base_and_seams(monkeypatch, seam, start)
    assert seen == ["speculative"]
    defaults = pm.SolverOptions() if hasattr(pm, "SolverOptions") else None
    full = (
        (100000, 1000000)
        if defaults is None
        else (defaults.max_iter, defaults.max_evaluations)
    )
    assert budgets == [(full[0] - used[0][0], full[1] - used[0][1])]
    assert used[0][0] >= 1
    assert used[0][1] >= used[0][0]


@pytest.mark.parametrize(("limit", "value"), [("max_iter", 3), ("max_evaluations", 5)])
def test_restricted_budgets_decline_to_the_base_route(
    limit: str, value: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mixed_absorbed, "ROUTE_RATIO", 1e6)
    seen: list[object] = []
    original = mixed_absorbed.absorbed_start

    def counted(*args: object, **kwargs: object) -> object:
        seen.append(original(*args, **kwargs))  # type: ignore[arg-type]
        return seen[-1]

    monkeypatch.setattr(cancelled_fit, "absorbed_start", counted)
    with contextlib.suppress(pm.ConvergenceError):
        pm.fit(
            "y ~ x1 + x2 | unit + firm",
            _panel(11),
            cancel="unit",
            tau=1.5,
            solver_options={limit: value},
            on_failure="return",
        )
    assert seen == [None]
