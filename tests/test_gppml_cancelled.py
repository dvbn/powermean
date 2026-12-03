"""The one-pass power estimator on the existing cancelled and mixed routes."""

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface import fe_dispatch
from powermean.results.summary import convergence_text, render

PANELS = Path(__file__).with_name("fixtures") / "gppml-stata" / "panels"
OPTIONS = {"cancel": "pair", "vcov": {"cluster": "pair"}, "ssc": "stata"}


def _fit(call, **options):
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        result = call(**options)
    return result, [(note.category, str(note.message)) for note in notes]


def _check_fixed(call, adaptive, observed, options):
    stage = adaptive.provenance.gppml
    assert stage is not None
    assert stage["variance_converged"]
    fixed, expected = _fit(call, tau=stage["tau"], **options)
    assert adaptive.success
    assert fixed.success
    assert adaptive.provenance.status == fixed.provenance.status
    assert observed == expected
    np.testing.assert_array_equal(adaptive.sample.positions, fixed.sample.positions)
    np.testing.assert_allclose(adaptive.coef(), fixed.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(adaptive.se(), fixed.se(), atol=1e-5, rtol=0)
    return stage


@pytest.mark.parametrize(
    ("panel", "effects", "pilot_tau", "prepared"),
    [
        ("wz1_01", "pair", 1.0, False),
        ("wz1_01", "oi + dj + pair", 1.0, True),
        ("wz4_01", "pair", 1.5, True),
        ("wz4_01", "oi + dj + pair", 2.0, False),
    ],
)
def test_estimated_exterior_power_uses_owned_cancelled_point(
    panel, effects, pilot_tau, prepared
):
    frame = pd.read_csv(PANELS / f"{panel}.csv")
    formula = f"y ~ x | {effects}"

    def direct(**options):
        return pm.fit(formula, frame, **options)

    call = pm.prepare(formula, frame).fit if prepared else direct
    adaptive, observed = _fit(call, variance=pm.GPPML(pilot_tau=pilot_tau), **OPTIONS)
    stage = _check_fixed(call, adaptive, observed, OPTIONS)
    assert stage["tau"] < 1 if panel == "wz1_01" else stage["tau"] > 2
    assert stage["pilot_tau"] == pilot_tau
    assert stage["pilot_rows"] == len(frame)
    assert stage["variance_steps"] > 0


@pytest.mark.parametrize("power", [1.0, 1.5, 2.0])
def test_mixed_power_uses_the_fixed_destination_route(power, monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")
    frame["exposure"] = np.linspace(1.0, 1.01, len(frame))
    call = pm.prepare("y ~ x | oi + dj + pair", frame, exposure="exposure").fit
    original = fe_dispatch.cvmrtest
    held = []

    def target(y, means, instruments):
        held.append(means.copy())
        return {**original(y, means, instruments), "lam": power}

    monkeypatch.setattr(fe_dispatch, "cvmrtest", target)
    options = {**OPTIONS, "start": [0.1], "sample_analysis": "exact"}
    adaptive, observed = _fit(call, variance=pm.GPPML(), **options)
    stage = _check_fixed(call, adaptive, observed, options)
    assert stage["tau"] == power
    assert len(held) == 1
    fixed_pilot, _ = _fit(call, tau=1, **options)
    rows = frame.iloc[fixed_pilot.sample.positions]
    effects = fixed_pilot.fixef()
    relative_mean = rows.exposure * np.exp(
        rows.x * fixed_pilot.coef()["x"]
        + rows.oi.map(effects["oi"]) + rows.dj.map(effects["dj"])
    )
    # The variance pilot still uses the arithmetic cancelled scale.
    scale = (rows.y / relative_mean).groupby(rows.pair).transform("mean")
    np.testing.assert_allclose(held[0], relative_mean * scale, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("method", ["cell", "short_group"])
def test_fractional_mixed_power_corrects_only_the_final_point(method, monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")
    call = pm.prepare("y ~ x | oi + dj + pair", frame).fit
    correction = fe_dispatch.apply_cancelled_bias
    calls = []

    def observe(envelope, sampling, inputs, **options):
        calls.append(inputs.variance.tau)
        return correction(envelope, sampling, inputs, **options)

    monkeypatch.setattr(fe_dispatch, "apply_cancelled_bias", observe)
    options = {
        **OPTIONS,
        "omega": 0.5,
        "bias_correction": method,
        "certification": "full",
    }
    adaptive, observed = _fit(call, variance=pm.GPPML(), **options)
    assert calls == [adaptive.provenance.gppml["tau"]]
    assert adaptive.provenance.certified
    _check_fixed(call, adaptive, observed, options)


def test_cancelled_unidentified_power_withholds_final():
    frame = pd.DataFrame(
        {
            "y": [0.0, 1.0, 1.0, 2.0] * 2,
            "x": [0] * 4 + [1] * 4,
            "pair": [0, 1, 1, 0] * 2,
        }
    )
    call = pm.prepare("y ~ x | pair", frame).fit
    options = {"cancel": "pair", "variance": pm.GPPML()}
    fit = call(on_failure="return", **options)
    assert not fit.success
    assert fit.provenance.status == "variance_unidentified"
    stage = fit.provenance.gppml
    assert stage["pilot_status"] == "native_stop"
    assert stage["variance_steps"] == 0
    assert stage["tau"] is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(frame)))
    with pytest.raises(pm.ConvergenceError) as caught:
        call(**options)
    assert caught.value.status == "variance_unidentified"
    assert caught.value.last_state == stage


def test_mixed_power_refuses_changed_destination_chart(monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")
    frame["indicator"] = 0.0
    zeros = frame.groupby("pair").head(1).index[:8]
    frame.loc[zeros, "y"] = 0.0
    frame.loc[zeros, "indicator"] = 1.0
    call = pm.prepare("y ~ x + indicator | oi + dj + pair", frame).fit
    original = fe_dispatch.cvmrtest

    def gamma_target(*args):
        return {**original(*args), "lam": 2.0}

    monkeypatch.setattr(fe_dispatch, "cvmrtest", gamma_target)
    options = {"cancel": "pair", "variance": pm.GPPML(), "sample_analysis": "exact"}
    fit = call(on_failure="return", **options)
    assert not fit.success
    assert fit.provenance.status == "pilot_handover_failed"
    stage = fit.provenance.gppml
    assert stage["pilot_rows"] == 784
    assert stage["tau"] == 2.0
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(frame)))
    with pytest.raises(pm.ConvergenceError) as caught:
        call(**options)
    assert caught.value.status == "pilot_handover_failed"


def test_unidentified_variance_summary_labels_withheld_result():
    provenance = SimpleNamespace(
        estimator={"mean": {"omega": 1.0}, "variance": {"tau": 1.0}},
        covariance=None,
        references=(),
        status="variance_unidentified",
        solver="newton",
        trace=None,
        convergence=None,
        linear=None,
        failure=None,
        gppml={
            "pilot_iterations": 1,
            "variance_status": "variance_unidentified",
            "variance_steps": 0,
            "variance_converged": False,
        },
    )
    sample = SimpleNamespace(count=8, nobs=8, zeros=2)
    summary = render(
        provenance,
        sample,
        None,
        0.95,
        outcome="y",
        convergence=convergence_text(provenance, False),
    )

    assert (
        "Estimator: G-PPML (variance unidentified, no final estimates)"
        " · pilot PPML (ω = 1, τ = 1)    Outcome: y"
    ) in summary.splitlines()
    assert (
        "Converged: no (pilot: 1 iteration, variance: 0 steps, variance unidentified)"
        in summary.splitlines()
    )
    assert "No estimates available." in summary


@pytest.mark.parametrize(("family", "parameter"), [("power", "tau"), ("nb2", "kappa")])
@pytest.mark.parametrize("cancel", [None, "unit"], ids=["joint", "fallback"])
def test_effects_only_fit_returns_selected_pilot(family, parameter, cancel):
    unit = np.repeat(np.arange(8), 4)
    period = np.tile(np.arange(4), 8)
    frame = pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "x": unit,
            "y": 1.0 + 0.3 * unit + 0.1 * period,
        }
    )
    options = {"cancel": cancel, "variance": pm.GPPML(family=family)}
    with warnings.catch_warnings(record=True) as noticed:
        warnings.simplefilter("always")
        fit = pm.fit("y ~ x | unit + period", frame, on_failure="return", **options)
    warning_ids = [
        note.message.identifier
        for note in noticed
        if isinstance(note.message, pm.CoverageWarning)
    ]
    assert warning_ids.count("coverage.cancel_no_slope") == int(cancel is not None)
    assert "coverage.collinear_omitted" in warning_ids
    assert fit.provenance.estimator["fixed_effects"]["cancelled"] is None
    assert fit.success
    assert fit.provenance.status == "converged"
    assert fit.coef().empty and fit.vcov().empty
    np.testing.assert_array_equal(fit.predict(), fit.predict(type="raw_outcome"))
    summary = fit.summary()
    heading = next(line for line in summary.splitlines() if line.startswith("Estimator:"))
    assert "G-PPML pilot (variance unidentified)" in heading
    assert "Effects-only fit." in summary
    stage = fit.provenance.gppml
    assert stage["family"] == family
    assert stage["pilot_status"] in ("native_stop", "profile_only")
    assert stage["pilot_rows"] == len(frame)
    assert stage["variance_status"] == "variance_unidentified"
    assert stage["variance_steps"] == 0
    assert stage["variance_converged"] is False
    assert stage["scale"] is None
    assert stage[parameter] is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(frame)))


def test_literal_slope_free_gppml_returns_the_direct_pilot(monkeypatch):
    unit = np.repeat(np.arange(8), 4)
    period = np.tile(np.arange(4), 8)
    frame = pd.DataFrame({"a": unit, "b": period, "y": 1 + unit + period})
    formula = "y ~ 0 | a + b"
    direct = pm.ppml(formula, frame)

    def unexpected(*args, **kwargs):
        pytest.fail("a structurally unidentified variance stage must not run")

    monkeypatch.setattr(fe_dispatch.GPPMLPlan, "estimate", unexpected)
    with pytest.warns(pm.CoverageWarning) as notices:
        result = pm.prepare(formula, frame).fit(variance=pm.GPPML(), cancel="a")
    assert [item.message.identifier for item in notices] == ["coverage.cancel_effects_only"]
    assert result.success
    assert result.sample.active_names == ()
    assert result.provenance.estimator["fixed_effects"]["cancelled"] is None
    assert result.provenance.gppml["variance_status"] == "variance_unidentified"
    assert result.provenance.gppml["variance_steps"] == 0
    assert "final_seconds" not in result.provenance.gppml
    pd.testing.assert_series_equal(result.coef(), direct.coef())
    pd.testing.assert_frame_equal(result.vcov(), direct.vcov())
    for target in ("power_mean", "raw_outcome"):
        pd.testing.assert_series_equal(result.predict(type=target), direct.predict(type=target))
