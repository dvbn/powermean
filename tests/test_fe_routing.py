"""Exercise the public FE routes selected in the shared routing audit.

The test cases project the audit table onto the supported requests and stable
provenance fields. The table's findings still under review do not define the
expected answer. For exterior joint fits, use the trace of the executed stage.
"""

import json
from collections.abc import Mapping
from functools import cache
from itertools import product
from pathlib import Path
from runpy import run_path
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import powermean as pm
from powermean.inference.vcov import CovarianceWarning

TESTS = Path(__file__).resolve().parent
PANELS = run_path(str(TESTS / "fe_route_panels.py"))
JOCHMANS_PANEL = run_path(str(TESTS / "test_jochmans.py"))["example"]
CASES = {
    row["id"]: row
    for row in json.loads((TESTS / "fe_route_cases.json").read_text())["cases"]
}


@cache
def _panel(name):
    if name in PANELS["ROUTING_PANELS"]:
        return PANELS["routing_panel"](name)
    if name == "firm-data":
        example = TESTS.parent / "examples" / "short_panel.py"
        return run_path(str(example))["firm_data"]()
    if name == "few-groups":
        panel = run_path(str(TESTS / "test_cancelled_few_groups_note.py"))["_panel"](150, 4)
        return panel.assign(x_t=panel.t.astype(float), x_unit=panel.unit.astype(float))
    if name == "jochmans-extra":
        panel = JOCHMANS_PANEL("rectangular")
        return panel.assign(third=np.arange(len(panel)) % 4)
    if name.startswith("jochmans-"):
        return JOCHMANS_PANEL(name.removeprefix("jochmans-"))
    if name == "wz-dyadic":
        sign = [1, 1, -1, -1]
        frame = pd.DataFrame(
            [
                (i, j, t, 4 * i + j, sign[i] * sign[j] * sign[t])
                for i, j, t in product(range(4), repeat=3)
            ],
            columns=["exporter", "importer", "year", "pair", "x"],
        )
        return frame.assign(y=1 + 2.0**-16 * frame.x)
    if name == "mixed-245":
        rng = np.random.default_rng(1207)
        pair = np.repeat(np.arange(49), 5)
        date = np.tile(np.arange(5), 49)
        ot = (pair // 7) * 5 + date
        dt = (pair % 7) * 5 + date
        x1 = rng.normal(size=pair.size)
        x2 = rng.normal(size=pair.size)
        mean = np.exp(0.3 + 0.25 * x1 - 0.2 * x2 + 0.1 * np.sin(ot) - 0.1 * np.cos(dt))
        y = rng.gamma(shape=3.0, scale=mean / 3.0)
        return pd.DataFrame(
            {"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": ot, "dt": dt}
        )
    raise ValueError(f"Unknown route test panel {name!r}")


def _fit(case, options):
    options = dict(options)
    if "variance" in options:
        options["variance"] = pm.NB2(options["variance"]["nb2"])
    with catch_warnings():
        for warning in case.get("fixture_warnings", ()):
            if warning == "CoverageWarning":
                filterwarnings("ignore", category=pm.CoverageWarning)
            elif warning == "CovarianceWarning":
                filterwarnings(
                    "ignore",
                    message="Covariance diagnostics:",
                    category=CovarianceWarning,
                )
            else:
                raise ValueError(f"Unhandled expected fixture warning {warning!r}")
        return pm.fit(case["formula"], _panel(case["panel"]).copy(), **options)


@cache
def _recorded_fit(case_id):
    case = CASES[case_id]
    return _fit(case, case["kwargs"])


def _provenance_field(value, path):
    for name in path.split("."):
        value = value[name] if isinstance(value, Mapping) else getattr(value, name)
    return list(value) if isinstance(value, tuple) else value


@pytest.mark.parametrize("case_id", CASES)
def test_requested_route(case_id):
    case = CASES[case_id]
    refusal = case.get("refusal")
    if refusal is not None:
        error_kind = getattr(pm, refusal["type"])
        with pytest.raises(error_kind) as exc:
            _fit(case, case["kwargs"])
        assert exc.value.identifier == refusal["identifier"]
        for field, expected in refusal["fields"].items():
            assert exc.value.fields[field] == expected, field
        return

    fit = _recorded_fit(case_id)
    provenance = fit.provenance
    assert getattr(fit, "success", provenance.certified)
    for field, expected in case["expected"].items():
        assert _provenance_field(provenance, field) == expected, field
    if case.get("absorbed_target"):
        route = provenance.trace["root_route"]
        assert route.startswith("absorbed iteration")
        assert "reached the target" in route
        assert route in provenance.solver

    plain_twin = case.get("plain_twin")
    plain_override = case.get("plain_override")
    if plain_twin is not None or plain_override is not None:
        if plain_twin is not None:
            plain = _recorded_fit(plain_twin)
        else:
            options = dict(case["kwargs"])
            del options["bias_correction"]
            plain = _fit(case, {**options, **plain_override})
        correction = provenance.options["bias_correction"]
        assert correction["status"] == "applied"
        assert correction["evaluation_point"] == (
            "certified_uncorrected_root" if provenance.certified else "converged_uncorrected_root"
        )
        assert_array_equal(fit.sample.positions, plain.sample.positions)
        plain_slopes = plain.coef()
        assert list(fit.coef().index) == list(plain_slopes.index)
        backend = fit._fe
        owner = getattr(backend, "envelope", None) or backend.retained_result
        assert_array_equal(correction["uncorrected"], owner.coef())
        assert_allclose(correction["uncorrected"], plain_slopes, rtol=0, atol=2e-12)


def test_joint_and_cancelled_ppml_share_the_same_slopes_and_rows():
    joint = _recorded_fit("joint-tau-1")
    cancelled = _recorded_fit("cancel-tau-1")
    assert_array_equal(joint.sample.positions, cancelled.sample.positions)
    assert list(joint.coef().index) == list(cancelled.coef().index)
    assert_allclose(joint.coef(), cancelled.coef(), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    ("column", "cancel", "block", "tau"),
    [("x_t", "t", "t", 1.5), ("x_unit", "unit", "unit", 1), ("x_unit", True, "unit", 1)],
)
def test_no_slope_cancellation_returns_the_joint_effects_fit(column, cancel, block, tau):
    formula = f"y ~ {column} | unit + t"
    panel = _panel("few-groups")
    with pytest.warns(pm.CoverageWarning) as noticed:
        fit = pm.fit(formula, panel, tau=tau, cancel=cancel)
    assert [warning.message.identifier for warning in noticed] == [
        "coverage.cancel_no_slope", "coverage.collinear_omitted"
    ]
    assert noticed[0].message.fields["block"] == block
    with pytest.warns(pm.CoverageWarning, match="omitted because of collinearity"):
        direct = pm.fit(formula, panel, tau=tau)

    assert fit.success and fit.provenance.status == direct.provenance.status
    assert fit.provenance.solver == direct.provenance.solver
    assert fit.provenance.estimator["fixed_effects"]["cancelled"] is None
    assert_array_equal(fit.sample.positions, direct.sample.positions)
    assert fit.coef().empty
    assert_array_equal(fit.predict(), direct.predict())


@pytest.mark.parametrize("case_id", ("firm-cell", "wz-joint-applied", "axis-wz-pair-ordinary-stata"))
def test_full_certificate_labels_the_correction_point(case_id):
    case = CASES[case_id]
    fit = _fit(case, {**case["kwargs"], "certification": "full"})
    assert fit.provenance.certified
    correction = fit.provenance.options["bias_correction"]
    assert correction["evaluation_point"] == "certified_uncorrected_root"


@pytest.mark.parametrize(
    ("case_id", "term"), (("firm-cell", "price_index"), ("wz-joint-applied", "x1"))
)
@pytest.mark.parametrize("full", (False, True))
def test_derived_inference_reports_the_uncorrected_root_admission(case_id, term, full):
    case = CASES[case_id]
    fit = (
        _fit(case, {**case["kwargs"], "certification": "full"})
        if full
        else _recorded_fit(case_id)
    )
    assert fit.success and fit.provenance.certified is full
    label = "certified uncorrected root" if full else "converged uncorrected root"
    tidy = fit.tidy()
    effect = fit.effect(term)
    assert effect.metadata["covariance_point"] == tidy.attrs["covariance_point"] == label
    assert effect.metadata["coefficient_point"] == tidy.attrs["coefficient_point"]
    assert fit.effects([term]).attrs["covariance_point"] == label
    if case_id == "firm-cell":
        rows = fit.influence(unit="row")
        assert rows.attrs["point"] == label
        assert_array_equal(rows.index, fit.sample.positions)
