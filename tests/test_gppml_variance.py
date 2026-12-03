"""Check the transported CVMR variance stage and the archived Stata records."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import powermean as pm
from powermean.solve.gppml_variance import cvmrtest

KIT = Path(__file__).with_name("fixtures") / "gppml-stata"


def _pilot(seed, columns):
    rng = np.random.default_rng(seed)
    origin, destination, date = np.indices((25, 25, 4)).reshape(3, -1)
    size = len(origin)
    x1 = rng.normal(size=size)
    x2 = rng.normal(size=size) + 0.3 * x1
    ot, dt, pair = 4 * origin + date, 4 * destination + date, 25 * origin + destination
    eta = (
        0.5
        + 0.4 * x1
        - 0.2 * x2
        + rng.normal(0, 0.3, 100)[ot]
        + rng.normal(0, 0.3, 100)[dt]
        + rng.normal(0, 0.3, 625)[pair]
    )
    mean = np.exp(eta)
    shape = mean**0.5 / 0.4
    data = pd.DataFrame(
        {"y": rng.gamma(shape, mean / shape), "x1": x1, "x2": x2, "ot": ot, "dt": dt}
    )
    formula = "y ~ " + " + ".join(columns) + " | ot + dt"
    fit = pm.fit(formula, data, tau=1)
    assert fit.success
    retained = data.iloc[fit.sample.positions]
    return (
        retained.y.to_numpy(),
        fit.predict().to_numpy(),
        retained[list(columns)].to_numpy(),
    )


def test_cvmrtest_just_identified_moments_zero():
    y, mu, regressors = _pilot(4, ("x1",))
    result = cvmrtest(y, mu, regressors, stata_float=False, polish=True)
    squared_residual = (y - mu) ** 2
    error = squared_residual - result["h"] * mu ** result["lam"]
    instruments = np.column_stack([regressors, np.ones(len(y))])
    moments = instruments.T @ error / len(y)
    assert result["converged"]
    assert np.max(np.abs(moments)) <= 1e-10 * np.mean(squared_residual)


def test_cvmrtest_overidentified_foc():
    y, mu, regressors = _pilot(5, ("x1", "x2"))
    result = cvmrtest(y, mu, regressors, stata_float=False, polish=True)
    log_mu = np.log(mu)
    squared_residual = (y - mu) ** 2
    power = mu ** result["lam"]
    error = squared_residual - result["h"] * power
    instruments = np.column_stack([regressors, np.ones(len(y))])
    n = len(y)
    moments = instruments.T @ error / n
    weight_inverse = (instruments * (error**2)[:, None]).T @ instruments / n
    jacobian = (
        -instruments.T @ np.column_stack([power, result["h"] * log_mu * power]) / n
    )
    score = jacobian.T @ np.linalg.solve(weight_inverse, moments)
    scale = jacobian.T @ np.linalg.solve(
        weight_inverse, instruments.T @ squared_residual / n
    )
    assert result["converged"]
    assert np.all(np.abs(score) <= 1e-8 * np.abs(scale))


@pytest.fixture(scope="module")
def unit_pilot():
    arrays = _pilot(6, ("x1", "x2"))
    return arrays, cvmrtest(*arrays, stata_float=False, polish=True)


def test_polished_power_is_invariant_to_outcome_units(unit_pilot):
    (y, mu, regressors), base = unit_pilot
    converted = cvmrtest(
        1_000 * y, 1_000 * mu, regressors, stata_float=False, polish=True
    )
    assert_allclose(converted["lam"], base["lam"], rtol=0, atol=1e-8)
    assert_allclose(converted["h"], base["h"] * 1_000 ** (2 - base["lam"]), rtol=1e-6)


def test_polished_power_is_invariant_to_instrument_units(unit_pilot):
    (y, mu, regressors), base = unit_pilot
    converted = cvmrtest(y, mu, regressors * [10, 1], stata_float=False, polish=True)
    assert_allclose(converted["lam"], base["lam"], rtol=0, atol=1e-7)


def test_default_returns_the_stata_stop(unit_pilot):
    arrays, _ = unit_pilot
    result = cvmrtest(*arrays)
    assert result["converged"]
    assert result["lam"] == result["stata_stop_lambda"]
    assert result["h"] == result["stata_stop_h"]


def test_archived_stata_fixture_coverage():
    manifest = json.loads((KIT / "manifest.json").read_text())
    comparison = json.loads((KIT / "results" / "comparison.json").read_text())
    with (KIT / "results" / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {item["panel"] for item in manifest}
    assert (
        len(names) == len(manifest) == len(list((KIT / "panels").glob("*.csv"))) == 34
    )
    assert all((KIT / "panels" / item["file"]).is_file() for item in manifest)
    assert {row["panel"] for row in rows if row["stage"] == "cvmrtest"} == names
    assert {
        row["panel"]
        for row in rows
        if row["stage"] == "gppml"
        and row["key"] == "rc"
        and int(row["value"].strip()) == 3001
    } == {"ex_sub", "nofe_3"}
    example = comparison["panels"]["ex_sub"]["lambda"]
    assert abs(example["stata"] - example["stata_stop"]) < 1e-5
    assert abs(example["stata"] - example["exact"]) > 0.02
