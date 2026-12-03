"""Public fits with independent roots preserved by the R port review."""

from fractions import Fraction
from itertools import product
from math import atanh, log, log1p
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import powermean as pm


@pytest.mark.parametrize(
    ("exponent", "perturbation"),
    [(-80, 0.0), (-1022, 0.0), (-1074, 0.0), (-80, 2.0**-20)],
    ids=["tiny", "smallest-normal", "smallest-subnormal", "nonzero-slope"],
)
@pytest.mark.filterwarnings(
    "ignore:Covariance diagnostics:powermean.inference.vcov.CovarianceWarning"
)
def test_clustered_logols_slope_at_tiny_regressor_scales(exponent, perturbation):
    signs = np.tile([1.0, 1.0, -1.0, -1.0], 2)
    response = np.tile([0.5, -0.5, 0.5, -0.5], 2)
    response[0] += perturbation
    data = pd.DataFrame(
        {
            "y": np.exp(response),
            "x": np.ldexp(signs, exponent),
            "group": np.repeat([0, 1], 4),
        }
    )

    # The regressor sums to zero in both groups, so the raw cross-product
    # with the log outcomes gives the within slope without demeaning.
    regressor = list(map(Fraction, data.x))
    log_outcome = map(Fraction, np.log(data.y))
    expected = sum(x * y for x, y in zip(regressor, log_outcome, strict=True)) / sum(
        x * x for x in regressor
    )
    fit = pm.logols("y ~ 0 + x | group", data, cluster="group", ssc="none")

    assert fit.success, fit.provenance.status
    assert fit.provenance.status == "converged"
    assert fit.certificate is None
    assert fit.sample.positions.tolist() == list(range(len(data)))
    assert fit.coef()["x"] == pytest.approx(float(expected), abs=1e-12, rel=1e-7)
    assert np.isfinite(fit.se()["x"])
    if not perturbation:
        assert fit.se()["x"] == pytest.approx(0.0, abs=1e-12)
    if exponent == -1074:
        with pytest.raises(pm.ConvergenceError) as raised:
            fit.influence(unit="row")
        assert raised.value.status == "range"


@pytest.mark.parametrize(
    ("direction", "retry", "bias"),
    [(1, None, False), (1, 0, False), (1, 0, True), (-1, 0, False)],
    ids=["default", "no-retry", "wz-bias", "negative"],
)
@pytest.mark.filterwarnings(
    "ignore:Covariance diagnostics:powermean.inference.vcov.CovarianceWarning"
)
@pytest.mark.parametrize("mode", ["full", "convergence"])
def test_cancelled_ppml_wz_certifies_a_dyadic_exact_fit(direction, retry, bias, mode):
    sign = [1, 1, -1, -1]
    epsilon = direction * 2.0**-16
    data = pd.DataFrame(
        [
            (i, j, t, 4 * i + j, sign[i] * sign[j] * sign[t])
            for i, j, t in product(range(4), repeat=3)
        ],
        columns=["exporter", "importer", "year", "pair", "x"],
    )
    data["y"] = 1 + epsilon * data["x"]
    options = {
        "tau": 1,
        "certification": mode,
        "cancel": "pair",
        "vcov": {"cluster": "pair", "adjustment": "wz"},
        "ssc": "none",
        "on_failure": "return",
    }
    if retry is not None:
        options["solver_options"] = {"retry": retry}
    if bias:
        options["bias_correction"] = "wz"
    fit = pm.fit("y ~ 0 + x | pair + exporter^year + importer^year", data, **options)

    assert fit.success, fit.provenance.status
    assert fit.provenance.certified == (mode == "full")
    assert fit.sample.positions.tolist() == list(range(64))
    assert fit.coef()["x"] == pytest.approx(atanh(epsilon), abs=2e-14)
    if mode == "full":
        np.testing.assert_array_equal(
            fit.certificate.measures.coefficients.corrections, [0.0]
        )
    else:
        assert fit.certificate is None
    np.testing.assert_array_equal(fit.vcov(), [[0.0]])
    if bias:
        predicted = fit.predict()
        assert predicted.attrs["nuisance_correction"] == "not_supplied"
        np.testing.assert_allclose(predicted, data["y"], rtol=1e-12)


@pytest.mark.parametrize(
    ("case", "effects", "options", "excluded", "expected"),
    [
        pytest.param(
            "00242",
            "g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8",
            {"omega": 1.0, "variance": pm.NB2(0.3), "vcov": {"cluster": "pair + year"}},
            (23, 51, 79),
            [0.0706849342431531, -0.6526284445659194],
            id="fuzz-00242",
        ),
        pytest.param(
            "00467",
            "g8 + g7 + g6 + g5 + g4 + g3 + g2 + g1",
            {"omega": 0.5, "tau": 2.0},
            (1, 42, 75),
            [-117.07742422662969, 0.35908491761604555],
            id="fuzz-00467",
        ),
        pytest.param(
            "00908",
            "g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8",
            {"omega": 0.5, "tau": 1.25, "vcov": {"cluster": "pair"}},
            (),
            [-0.35165259096786017, -0.6715948463203323],
            id="fuzz-00908",
        ),
        pytest.param(
            "02964",
            "g3 + g2 + g1",
            {"omega": 1.0, "tau": 1.75, "vcov": {"cluster": "pair + year"}},
            (),
            [0.05709007404520906, 0.07619480620464354],
            id="fuzz-02964",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:Low fitted means:powermean.errors.NumericalWarning")
@pytest.mark.filterwarnings(
    "ignore:The signed multiway covariance:powermean.errors.CovarianceWarning"
)
@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_joint_convex_fit_certifies_the_explicit_dummy_root(
    case, effects, options, excluded, expected, certification
):
    data = pd.read_csv(
        Path(__file__).parent / "data" / f"fuzz-{case}.csv",
        dtype={"pair": str},
        index_col="_row_label",
        converters={"x": float, "z": float, "offset": float, "y": float},
    )
    fit = pm.fit(
        f"y ~ 0 + x + z | {effects}",
        data,
        offset="offset",
        on_failure="return",
        certification=certification,
        **options,
    )
    if certification == "convergence" and case == "00467":
        # The native stop is an alarm; only the opt-in full policy may perform
        # the historical certificate/recovery work at this opening.
        assert not fit.success and fit.provenance.status == "alarm"
        assert fit.certificate is None
        with pytest.raises(pm.ConvergenceError):
            fit.se()
        return
    assert fit.success, fit.provenance.status
    assert fit.provenance.certified == (certification == "full")
    assert fit.sample.positions.tolist() == [
        row for row in range(len(data)) if row not in excluded
    ]
    np.testing.assert_allclose(
        fit.coef().loc[["x", "z"]], expected, rtol=1e-7, atol=1e-10
    )


@pytest.mark.parametrize("change", [0.0, -(2.0**-48)], ids=["original", "perturbed"])
@pytest.mark.filterwarnings(
    "ignore:Covariance diagnostics:powermean.inference.vcov.CovarianceWarning"
)
def test_dense_ppml_certifies_the_frequency_weighted_exposure_root(change):
    data = pd.DataFrame(
        {
            "y": [0, 1, 2, 3, 2, 3, 4],
            "x": [1, 0, 0, 0, 1, 1, 1],
            "w": [1, 1, 2, 3, 4, 1, 3],
            "exposure": [3.0, 1.0 + change, 2.0, 3.0, 1.0, 2.0, 3.0],
        }
    )
    fit = pm.fit(
        "y ~ x",
        data,
        exposure="exposure",
        weights="w",
        weight_type="frequency",
        vcov="robust",
        ssc="none",
        on_failure="return",
    )
    assert fit.success, fit.provenance.status
    assert fit.provenance.status == "converged"
    assert fit.certificate is None
    assert fit.sample.positions.tolist() == list(range(7))
    intercept = -log1p(change / 14)
    expected = [intercept, log(23 / 18) - intercept]
    np.testing.assert_allclose(fit.coef().loc[["Intercept", "x"]], expected, atol=1e-12)
