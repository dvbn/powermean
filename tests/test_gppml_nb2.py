"""G-PPML's NB2 moments and final fits at the finite and quadratic endpoints."""

import json
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.solve import newton_convex
from powermean.solve.gppml_variance import nb2_gmm

ADAPTIVE = pm.GPPML(family="nb2")


def _panel(scale=0.08, quadratic=0.02):
    """Repeated design rows with known means and prescribed residual squares."""
    rows = []
    for pair in range(8):
        for period in range(2):
            for x in range(3):
                mean = float(2**x)
                variance = scale * mean + quadratic * mean**2
                for fraction in (0.5, 1.5):
                    residual = np.sqrt(fraction * variance)
                    for sign in (-1, 1):
                        rows.append((mean + sign * residual, x, pair, period))
    return pd.DataFrame(rows, columns=["y", "x", "pair", "period"])


def _fit(call, **options):
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        result = call(**options)
    return result, [(note.category, str(note.message)) for note in notes]


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    ("formula", "options", "pilot_tau"),
    [
        ("y ~ x", {}, 1.5),
        ("y ~ x | pair + period", {"solver_options": {"absorbed": "index"}}, 2.0),
        ("y ~ x | pair", {"cancel": "pair"}, 1.0),
        ("y ~ x | pair + period", {"cancel": "pair", "bias_correction": "cell"}, 1.0),
    ],
    ids=["ordinary", "joint", "cancelled", "mixed"],
)
def test_nb2_gppml_estimates_scale_and_kappa(formula, options, pilot_tau, prepared):
    frame = _panel()

    def direct(**options):
        return pm.fit(formula, frame, **options)

    call = pm.prepare(formula, frame).fit if prepared else direct
    variance = pm.GPPML(family="nb2", pilot_tau=pilot_tau)
    adaptive, actual = _fit(call, variance=variance, **options)
    stage = adaptive.provenance.gppml
    assert stage["family"] == "nb2"
    assert stage["pilot_tau"] == pilot_tau
    assert stage["pilot_rows"] == len(frame)
    assert stage["scale"] == pytest.approx(0.08, abs=1e-8)
    assert stage["kappa"] == pytest.approx(0.25, abs=1e-8)
    assert stage["variance_converged"]
    assert stage["variance_steps"] >= 2
    fixed, expected = _fit(call, variance=pm.NB2(stage["kappa"]), **options)
    assert adaptive.success
    assert fixed.success
    assert adaptive.provenance.status == fixed.provenance.status
    assert actual == expected
    np.testing.assert_array_equal(adaptive.sample.positions, fixed.sample.positions)
    np.testing.assert_allclose(adaptive.coef(), fixed.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(adaptive.se(), fixed.se(), atol=1e-5, rtol=0)


def test_nb2_gppml_uses_the_poisson_boundary():
    frame = _panel(scale=0.08, quadratic=-0.006)
    call = pm.prepare("y ~ x | pair + period", frame).fit
    adaptive, actual = _fit(call, variance=ADAPTIVE, cancel="pair")
    stage = adaptive.provenance.gppml
    assert stage["kappa"] == 0.0
    assert stage["scale"] > 0.0
    fixed, expected = _fit(call, variance=pm.NB2(0.0), cancel="pair")
    assert adaptive.success
    assert fixed.success
    assert adaptive.provenance.status == fixed.provenance.status
    assert actual == expected
    np.testing.assert_array_equal(adaptive.sample.positions, fixed.sample.positions)
    np.testing.assert_allclose(adaptive.coef(), fixed.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(adaptive.se(), fixed.se(), atol=1e-5, rtol=0)


def test_nb2_gppml_uses_the_gamma_boundary():
    frame = _panel(scale=-0.02, quadratic=0.04)
    fit = pm.fit("y ~ x", frame, variance=ADAPTIVE)
    fixed = pm.fit("y ~ x", frame, tau=2)
    stage = fit.provenance.gppml
    assert fit.success and fixed.success
    assert fit.provenance.status == fixed.provenance.status
    assert fit.estimator == fixed.estimator
    assert stage["family"] == "nb2"
    assert stage["pilot_status"] == "native_stop"
    assert stage["variance_status"] == "variance_quadratic_boundary"
    assert stage["variance_converged"] and stage["variance_steps"] >= 2
    assert stage["scale"] == 0.0 and stage["kappa"] is None
    assert stage["quadratic_scale"] > 0.0
    assert json.loads(json.dumps(fit.provenance.to_dict()["gppml"], allow_nan=False)) == stage
    assert "Gamma endpoint" in fit.summary()
    np.testing.assert_array_equal(fit.sample.positions, fixed.sample.positions)
    np.testing.assert_allclose(fit.coef(), fixed.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(fit.se(), fixed.se(), atol=1e-5, rtol=0)


def test_nb2_joint_gamma_reuses_admitted_numeric_basis():
    from powermean.fe.certificate_basis import _prepare_fit_basis
    from powermean.interface.numeric_execution import NumericFit

    frame = _panel(scale=-0.02, quadratic=0.04)
    prepared = pm.prepare("y ~ x | pair + period", frame, cluster="pair")
    tracked = {
        NumericFit.from_owned_parts.__code__: "owner",
        _prepare_fit_basis.__code__: "basis",
    }
    work = Counter()

    def observe(frame, event, _result):
        if event == "call" and frame.f_code in tracked:
            work[tracked[frame.f_code]] += 1

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        fit = prepared.fit(variance=ADAPTIVE)
    finally:
        sys.setprofile(previous)

    assert fit.success
    assert fit.provenance.gppml["variance_status"] == "variance_quadratic_boundary"
    assert work == {"owner": 1, "basis": 1}


def test_nb2_gmm_withholds_the_zero_variance_origin():
    mean = np.arange(1.0, 5.0)
    stage = nb2_gmm(mean, mean, np.log(mean))
    assert stage["status"] == "variance_scale_boundary"
    assert not stage["converged"]
    assert stage["h"] is stage["kappa"] is None


def test_nb2_gppml_frequency_weights_match_replication(monkeypatch):
    frame = _panel().assign(n=np.tile([1, 1, 2, 2], 48))
    # These means make the NB2 final move from its PPML pilot.
    frame["y"] += 0.15 * (frame["x"] == 2)
    expanded = frame.loc[frame.index.repeat(frame["n"])].reset_index(drop=True)
    checked = []
    existing = newton_convex._opening_converged

    def observe(solver, problem):
        accepted = existing(solver, problem)
        checked.append(accepted)
        return accepted

    monkeypatch.setattr(newton_convex, "_opening_converged", observe)
    compressed = pm.fit(
        "y ~ x", frame, variance=ADAPTIVE, weights="n", weight_type="frequency"
    )
    replicated = pm.fit("y ~ x", expanded, variance=ADAPTIVE)
    assert checked == [False, False]
    a, b = compressed.provenance.gppml, replicated.provenance.gppml
    assert a["pilot_effective_n"] == b["pilot_effective_n"] == len(expanded)
    assert a["scale"] == pytest.approx(b["scale"], abs=1e-8)
    assert a["kappa"] == pytest.approx(b["kappa"], abs=1e-8)
    np.testing.assert_allclose(compressed.coef(), replicated.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(compressed.se(), replicated.se(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("certification", ["convergence", "full"])
def test_owned_nb2_warm_final_accepts_the_native_opening(certification, monkeypatch):
    frame = _panel().assign(n=np.tile([1, 1, 2, 2], 48))
    existing = newton_convex._opening_converged
    checked = []

    def observe(solver, problem):
        accepted = existing(solver, problem)
        checked.append(accepted)
        return accepted

    monkeypatch.setattr(newton_convex, "_opening_converged", observe)
    call = pm.prepare("y ~ x", frame, weights="n", weight_type="frequency").fit
    adaptive = call(variance=ADAPTIVE, certification=certification)
    stage = adaptive.provenance.gppml
    fixed = call(variance=pm.NB2(stage["kappa"]), certification=certification)
    assert checked == [True]
    assert adaptive.success
    assert fixed.success
    assert adaptive.provenance.status == fixed.provenance.status
    np.testing.assert_array_equal(adaptive.sample.positions, fixed.sample.positions)
    np.testing.assert_allclose(adaptive.coef(), fixed.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(adaptive.vcov(), fixed.vcov(), atol=1e-10, rtol=0)


def test_nb2_gmm_reweights_overidentified_moments():
    groups = np.repeat(np.arange(4), 4)
    means = 1.0 + groups
    instruments = np.column_stack((groups, groups**2))
    variance = 0.08 * means + 0.02 * means**2
    variance += np.array([0.01, -0.01, 0.03, 0.0])[groups]
    residual = np.sqrt(variance * np.tile([0.5, 0.5, 1.5, 1.5], 4))
    y = means + np.tile([-1, 1, -1, 1], 4) * residual
    result = nb2_gmm(y, means, instruments)
    assert result["converged"]
    assert result["steps"] == 4
    # Independent NNLS solves of the whitened moment system at each weight.
    expected = [0.08501879113867357, 0.019342293653539844]
    np.testing.assert_allclose(
        [result["h"], result["h"] * result["kappa"]], expected, atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("prepared", [False, True])
def test_nb2_gmm_stop_checks_reported_dispersion(prepared):
    groups = np.repeat(np.arange(4), 4)
    mean = 1.0 + groups
    log_mean = np.log(mean)
    variance = 0.08 * mean + 0.02 * mean**2
    variance += np.array([0.01, -0.01, 0.03, 0.0])[groups]
    residual = np.sqrt(0.000125 * variance * np.tile([0.5, 0.5, 1.5, 1.5], 4))
    frame = pd.DataFrame(
        {
            "x": log_mean,
            "x2": log_mean**2,
            "y": mean + np.tile([-1, 1, -1, 1], 4) * residual,
        }
    )

    def direct(**options):
        return pm.fit("y ~ x + x2", frame, **options)

    call = pm.prepare("y ~ x + x2", frame).fit if prepared else direct
    result = call(variance=ADAPTIVE)
    assert result.success
    stage = result.provenance.gppml
    assert stage["variance_steps"] == 4
    assert stage["scale"] == pytest.approx(1.09515648486138e-5, abs=1e-12)
    assert stage["kappa"] == pytest.approx(0.21023608509110, abs=1e-10)
