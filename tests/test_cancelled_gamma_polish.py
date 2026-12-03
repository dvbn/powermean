"""A native Gamma stop can need another step to meet the strict certificate."""

import warnings
from typing import cast

import numpy as np
import pandas as pd
import pytest
from fe_route_panels import arithmetic_effect_mean

import powermean as pm
from powermean.errors import NumericalWarning
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import FloatArray
from powermean.results.result import Result
from powermean.solve.newton_retry import Attempts


@pytest.fixture(scope="module")
def gravity() -> pd.DataFrame:
    rng = np.random.default_rng(100)
    countries, years = 20, 4
    origin, destination = np.where(~np.eye(countries, dtype=bool))
    firm = np.repeat(np.arange(len(origin)), years)
    year = np.tile(np.arange(years), len(origin))
    ot = np.repeat(origin, years) * years + year
    dt = np.repeat(destination, years) * years + year
    x = rng.normal(size=(len(firm), 3))
    eta = x @ [0.2, -0.1, 0.15] + rng.normal(0, 0.4, len(origin))[firm]
    eta += rng.normal(0, 0.25, countries * years)[ot]
    eta += rng.normal(0, 0.25, countries * years)[dt]
    y = np.exp(eta) * rng.gamma(1.0, 1.0, len(firm))
    return pd.DataFrame(
        {
            "y": y,
            "x": x[:, 0],
            "z": x[:, 1],
            "w": x[:, 2],
            "firm": firm,
            "ot": ot,
            "dt": dt,
        }
    )


def _fit(data: pd.DataFrame, **options: float | int) -> Result:
    return pm.fit(
        "y ~ 0 + x + z + w | firm + ot + dt",
        data,
        certification="full",  # This helper tests certificate-driven polishing.
        tau=2.0,
        cancel="firm",
        cluster="firm",
        ssc="none",
        solver_options=options,
        on_failure="return",
    )


def _attempts(fit: Result) -> Attempts:
    attempts = cast("CancelledResultBackend", fit._fe).envelope.attempts
    assert attempts is not None
    return attempts


def _centered_columns(data: pd.DataFrame) -> FloatArray:
    columns: FloatArray = np.column_stack(
        (data[["x", "z", "w"]], np.eye(80)[data.ot], np.eye(80)[data.dt])
    )
    centered: FloatArray = columns.reshape(-1, 4, columns.shape[1])
    return (centered - centered.mean(axis=1, keepdims=True)).reshape(columns.shape)


def _independent_score(data: pd.DataFrame, prediction: FloatArray) -> float:
    # At tau=2 the cancelled equation is B' t=0, with ordinary within-firm
    # centering, t=y exp(-q). All declared columns are tested, including aliases.
    centered = _centered_columns(data)
    q: FloatArray = np.log(prediction).reshape(-1, 4)
    q = (q - q.mean(axis=1, keepdims=True)).reshape(-1)
    t = data.y.to_numpy() * np.exp(-q)
    return float(np.max(np.abs(centered.T @ t)) / t.mean())


def _independent_reference(
    data: pd.DataFrame,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    # A dense orthonormal chart, independent of the package's geometry and solver.
    left, singular, right = np.linalg.svd(_centered_columns(data), full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1e-12))
    assert singular[rank - 1] > 1e-3
    assert singular[rank] < 1e-12
    design = left[:, :rank]
    slope_map = right[:rank, :3].T / singular[:rank]
    theta: FloatArray = np.zeros(rank)
    y = data.y.to_numpy()
    for _ in range(12):
        q = design @ theta
        t = y * np.exp(-q)
        score = design.T @ t
        hessian = (design.T * t) @ design
        correction = np.linalg.solve(hessian, score)
        if np.max(np.abs(correction)) < 1e-13:
            break
        theta += correction
    else:
        pytest.fail("independent dense Gamma root did not settle")
    # Cluster sandwich at the independently solved root, including its covariance.
    rho = (t.reshape(-1, 4) - t.reshape(-1, 4).mean(axis=1, keepdims=True)).reshape(-1)
    group_scores = (design * rho[:, None]).reshape(-1, 4, rank).sum(axis=1)
    influence = slope_map @ np.linalg.solve(hessian, group_scores.T)
    means = np.exp(q) * np.repeat(t.reshape(-1, 4).mean(axis=1), 4)
    assert _independent_score(data, means) < 1e-10
    return slope_map @ theta, influence @ influence.T, means


def test_cancelled_gamma_polishes_a_secondary_native_stop(
    gravity: pd.DataFrame,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _fit(gravity)
    assert fit.provenance.status == "verified"
    assert fit.certificate is not None
    assert fit.certificate.level == "strict"
    assert not [item for item in caught if issubclass(item.category, NumericalWarning)]
    attempts = _attempts(fit)
    assert len(attempts.attempts) == 2
    first, second = attempts.attempts
    assert first.assessment is not None
    assert second.assessment is not None
    assert first.assessment.accepted
    assert first.assessment.error > 1e-8
    assert second.assessment.error < first.assessment.error * 0.01
    assert attempts.retained == 1
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(gravity)))
    arithmetic = arithmetic_effect_mean(fit, gravity)
    assert _independent_score(gravity, arithmetic) < 1e-10
    coefficients, covariance, means = _independent_reference(gravity)
    np.testing.assert_allclose(fit.coef(), coefficients, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(fit.vcov(), covariance, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(arithmetic, means, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("limit", ["retry", "max_iter", "max_evaluations"])
def test_secondary_polishing_respects_the_original_solve_allowance(
    gravity: pd.DataFrame,
    limit: str,
) -> None:
    with pytest.warns(NumericalWarning, match="secondary tolerance"):
        stopped = _fit(gravity, retry=0)
    first = _attempts(stopped).attempts[0]
    value = {
        "retry": 0,
        "max_iter": first.iterations,
        "max_evaluations": first.evaluations.total,
    }[limit]
    with pytest.warns(NumericalWarning, match="secondary tolerance"):
        fit = _fit(gravity, **{limit: value})
    assert fit.provenance.status == "verified_secondary"
    assert len(_attempts(fit).attempts) == 1
    np.testing.assert_array_equal(fit.coef(), stopped.coef())
    np.testing.assert_array_equal(fit.vcov(), stopped.vcov())
    np.testing.assert_array_equal(fit.predict(), stopped.predict())


def test_exhausted_polish_keeps_the_first_accepted_point(gravity: pd.DataFrame) -> None:
    with pytest.warns(NumericalWarning, match="secondary tolerance"):
        stopped = _fit(gravity, retry=0)
    first = _attempts(stopped).attempts[0]
    allowance = first.evaluations.total + 1
    with pytest.warns(NumericalWarning, match="secondary tolerance"):
        fit = _fit(gravity, max_evaluations=allowance)
    attempts = _attempts(fit)
    assert len(attempts.attempts) == 2
    assert attempts.retained == 0
    assert attempts.no_measurable_progress
    assert sum(item.evaluations.total for item in attempts.attempts) <= allowance
    np.testing.assert_array_equal(fit.coef(), stopped.coef())
    np.testing.assert_array_equal(fit.vcov(), stopped.vcov())
    np.testing.assert_array_equal(fit.predict(), stopped.predict())
