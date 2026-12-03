"""PPML continuation must recover the original census roots and their inference."""

import warnings
from collections.abc import Mapping
from hashlib import sha256
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from fe_route_panels import arithmetic_effect_mean

import powermean as pm
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.results.result import Result
from powermean.solve.cancelled_ppml_origin import ppml_continuation
from powermean.solve.continuation_path import ContinuationPath

FORMULA = "y ~ x1 + x2 | pair + ot + dt"
CASES = [
    (1.0, "pair", True),
    (0.5, "pair", True),
    (1.0, "ot", False),
    (1.0, "dt", False),
    (0.5, "ot", False),
]


@pytest.fixture(scope="module")
def census() -> pd.DataFrame:
    # Exact D1 seed/order: fixed effects are drawn before the two covariates.
    rng = np.random.default_rng(101)
    origin, destination = np.where(~np.eye(7, dtype=bool))
    pair = np.repeat(np.arange(len(origin)), 4)
    date = np.tile(np.arange(4), len(origin))
    ot, dt = origin[pair] * 4 + date, destination[pair] * 4 + date
    effect = 0.5 * rng.normal(size=len(origin))[pair]
    eta = effect + 0.3 * rng.normal(size=28)[ot] + 0.3 * rng.normal(size=28)[dt]
    x1 = rng.normal(size=len(pair)) + 0.5 * effect
    x2 = rng.normal(size=len(pair))
    y = rng.poisson(np.exp(-0.8 + 0.25 * x1 - 0.2 * x2 + eta)).astype(float)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": ot, "dt": dt})


def _chart(
    data: pd.DataFrame, cancel: str
) -> tuple[FloatArray, FloatArray, np.ndarray, np.ndarray]:
    # Dense orthonormal chart; nothing here calls a package solver or inference.
    _, group = np.unique(data[cancel], return_inverse=True)
    count = np.bincount(group)
    columns = [data[["x1", "x2"]].to_numpy()]
    for name in ("pair", "ot", "dt"):
        if name != cancel:
            _, codes = np.unique(data[name], return_inverse=True)
            columns.append(np.eye(int(codes.max()) + 1)[codes])
    raw: FloatArray = np.column_stack(columns)
    sums = np.zeros((len(count), raw.shape[1]))
    np.add.at(sums, group, raw)
    centered = raw - (sums / count[:, None])[group]
    left, singular, right = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1e-12))
    assert singular[rank - 1] > 1e-3
    assert singular[rank] < 1e-12
    design = left[:, :rank]
    slope_map = right[:rank, :2].T / singular[:rank]
    return design, slope_map, group, count


def _reference(
    data: pd.DataFrame, omega: float, cancel: str, nb2: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    design, slope_map, group, count = _chart(data, cancel)
    rank = design.shape[1]
    outcome = data.y.to_numpy() ** omega

    def equations(
        theta: FloatArray, parameter: float
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        q = design @ theta
        if nb2:
            mean = np.exp(q)
            denominator = 1.0 + parameter * mean
            w, t = mean / denominator, outcome / denominator
            elasticity = (1.0 + 2.0 * parameter * mean) / denominator
        else:
            w = np.exp((2.0 - parameter) * q)
            t = outcome * np.exp((1.0 - parameter) * q)
            elasticity = np.full(len(data), parameter)
        total_w = np.bincount(group, weights=w)
        total_t = np.bincount(group, weights=t)
        ratio = total_t / total_w
        bars = np.zeros((len(count), rank))
        np.add.at(bars, group, w[:, None] * design)
        bars /= total_w[:, None]
        rho = t - w * ratio[group]
        group_scores = np.zeros((len(count), rank))
        np.add.at(group_scores, group, design * rho[:, None])
        curvature = (elasticity - 1.0) * t + (2.0 - elasticity) * w * ratio[group]
        hessian = ((design - bars[group]).T * curvature) @ design
        # BBP Section 6's reported effect uses an arithmetic cancelled-group scale,
        # independent of the variance used to estimate the slopes.
        scale = np.bincount(group, weights=outcome * np.exp(-q)) / count
        means = (np.exp(q) * scale[group]) ** (1.0 / omega)
        return group_scores.sum(axis=0), hessian, group_scores, means

    theta: FloatArray = np.zeros(rank)
    for parameter in np.linspace(0.0 if nb2 else 1.0, 0.5, 26):
        for _ in range(100):
            score, hessian, _, _ = equations(theta, float(parameter))
            correction = np.linalg.solve(hessian, score)
            if np.max(abs(correction)) < 1e-12:
                break
            norm = np.linalg.norm(score)
            fraction = 1.0
            for _ in range(50):
                proposed = theta + fraction * correction
                residual, _, _, _ = equations(proposed, float(parameter))
                if np.linalg.norm(residual) < norm:
                    theta = proposed
                    break
                fraction *= 0.5
            else:
                pytest.fail("independent reference line search did not settle")
        else:
            pytest.fail("independent reference did not converge")
    score, hessian, groups, means = equations(theta, 0.5)
    assert np.max(abs(score)) < 1e-11
    assert np.max(abs(np.linalg.solve(hessian, score))) < 1e-11
    influence = slope_map @ np.linalg.solve(hessian, groups.T) / omega
    return slope_map @ theta / omega, influence @ influence.T, means


def _fit(
    data: pd.DataFrame,
    omega: float,
    cancel: str,
    nb2: bool,
    *,
    solver_options: Mapping[str, object] | None = None,
    certification: str = "convergence",
) -> Result:
    return pm.fit(
        FORMULA,
        data,
        omega=omega,
        cancel=cancel,
        cluster=cancel,
        ssc="none",
        on_failure="return",
        certification=certification,
        variance=NB2Variance(0.5) if nb2 else PowerVariance(0.5),
        solver_options={} if solver_options is None else solver_options,
    )


@pytest.mark.parametrize(("omega", "cancel", "nb2"), CASES)
@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_ppml_origin_recovers_the_census_equation_and_covariance(
    census: pd.DataFrame, omega: float, cancel: str, nb2: bool, certification: str
) -> None:
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        fit = _fit(census, omega, cancel, nb2, certification=certification)
    if certification == "convergence" and (omega, cancel, nb2) == (1., "dt", False):
        # R136 records the refusal from the accepted group-means start.
        assert not fit.success and fit.provenance.status == "solver_error"
        assert fit.certificate is None
        assert fit.provenance.convergence["native_reason"] == "numerical_breakdown"
        assert not fit.provenance.convergence["native_converged"]
        assert fit.provenance.failure["no_point"]
        assert not emitted
        positions = np.asarray(fit.sample.positions, dtype="<i8")
        assert positions.shape == (128,)
        assert sha256(positions.tobytes()).hexdigest() == (
            "f94631d507be680f7dbc7979311d9c08a0fa450d6fcaf1fd878deb6d54c6c88a"
        )
        with pytest.raises(pm.ConvergenceError):
            fit.coef()
        with pytest.raises(pm.ConvergenceError):
            fit.se()
        return
    assert fit.success
    assert fit.provenance.certified == (certification == "full")
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    assert envelope.continuation_used
    assert envelope.root_stages[1].variance == PowerVariance(1.0)
    assert len(fit.sample.positions) == 128
    data = census.iloc[np.asarray(fit.sample.positions)]
    coefficients, covariance, means = _reference(data, omega, cancel, nb2)
    np.testing.assert_allclose(fit.coef(), coefficients, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(fit.vcov(), covariance, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(arithmetic_effect_mean(fit, data), means, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(("omega", "cancel", "nb2"), CASES[:1] + CASES[2:3])
def test_never_policy_does_not_try_a_ppml_origin(
    census: pd.DataFrame, omega: float, cancel: str, nb2: bool
) -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = _fit(
            census,
            omega,
            cancel,
            nb2,
            solver_options={"root_options": {"continuation": "never"}},
        )
    assert not fit.success
    assert not cast("CancelledResultBackend", fit._fe).envelope.continuation_used


def test_nb2_schedule_starts_at_its_ppml_limit() -> None:
    path = ContinuationPath(NB2Variance(0.5), 0.5, 10, origin=NB2Variance(0.0))
    first = path.next_variance()
    assert first == NB2Variance(0.25)
    path.accepted(first)
    assert path.next_variance() == NB2Variance(0.5)


@pytest.mark.parametrize("tau", [1.0, 1.5, 2.0, 2.1, 3.5])
def test_power_policy_declines_before_attempting_a_ppml_start(tau: float) -> None:
    # An unreadable run and opening ensure that this policy is checked before
    # spending any work or changing the original failed outcome.
    run = cast("Any", object())
    direct = cast("Any", object())
    stages, final, used = ppml_continuation(
        run, PowerVariance(tau), cast("FloatArray", object()), direct
    )
    assert stages == (direct,)
    assert final is direct
    assert not used


def test_uncertified_gamma_start_does_not_try_ppml_above_two(
    census: pd.DataFrame,
) -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            FORMULA,
            census,
            tau=2.1,
            certification="full",
            cancel="ot",
            on_failure="return",
        )
    assert not fit.success
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    assert envelope.initializer is not None
    assert not envelope.initializer.certified
    assert len(envelope.root_stages) == 1
    assert envelope.root_stages[0].variance == PowerVariance(2.1)


@pytest.mark.parametrize(("nb2", "cancel"), [(True, "pair"), (False, "ot")])
def test_explicit_start_keeps_its_existing_direct_policy(
    census: pd.DataFrame, nb2: bool, cancel: str
) -> None:
    variance = NB2Variance(0.5) if nb2 else PowerVariance(0.5)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            FORMULA,
            census,
            variance=variance,
            cancel=cancel,
            cluster=cancel,
            ssc="none",
            start=[0.0, 0.0],
            on_failure="return",
        )
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    assert envelope.initializer is not None
    assert envelope.initializer.kind == "user_start"
    assert not envelope.continuation_used
    assert len(envelope.root_stages) == 1


@pytest.mark.parametrize("kind", ["max_iter", "max_evaluations"])
@pytest.mark.parametrize(("nb2", "cancel"), [(True, "pair"), (False, "ot")])
def test_ppml_recovery_does_not_add_to_a_spent_shared_allowance(
    census: pd.DataFrame, kind: str, nb2: bool, cancel: str
) -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        full = _fit(census, 1.0, cancel, nb2)
        envelope = cast("CancelledResultBackend", full._fe).envelope
        assert envelope.initializer is not None
        first = envelope.root_stages[0]
        limit = (
            envelope.initializer.iterations + first.iterations
            if kind == "max_iter"
            else envelope.initializer.evaluations + first.evaluations
        )
        limited = _fit(census, 1.0, cancel, nb2, solver_options={kind: limit})
    record = cast("CancelledResultBackend", limited._fe).envelope
    assert record.initializer is not None
    spent = (
        record.initializer.iterations + sum(s.iterations for s in record.root_stages)
        if kind == "max_iter"
        else record.initializer.evaluations
        + sum(s.evaluations for s in record.root_stages)
    )
    assert spent <= limit
    assert not record.continuation_used
