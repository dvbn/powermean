"""Ordinary fits admit native endpoints and retain their requested inference."""

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.errors import ConvergenceError
from powermean.results import point
from powermean.solve import original_newton, status


def _sample() -> pd.DataFrame:
    x = np.array([-1., -.4, .2, .9, 1.4, -.8, .1, .7] * 3)
    i = np.arange(x.size)
    return pd.DataFrame({"y": np.exp(.4 + .23*x + .27*np.cos(i)), "x": x, "g": i % 5})


@pytest.mark.parametrize("omega", [0., .5])
@pytest.mark.parametrize("covariance", ["HC0", {"cluster": "g"}])
def test_admitted_result_serves_requested_and_retained_covariance(omega, covariance):
    data = _sample()
    options = {"omega": omega, "vcov": covariance, "ssc": "none"}
    full = pm.fit("y ~ x", data, certification="full", **options)
    fit = pm.fit("y ~ x", data, **options)
    assert fit.success and fit.provenance.status == "converged"
    assert fit.certificate is None and not fit.provenance.certified
    check = fit.provenance.to_dict()["convergence"]
    assert check["accepted"] and check["equations"]
    bound = check["equations"][0]["bound"]
    if omega == 0:
        assert bound is None
    else:
        assert bound > 0
    assert full.success and full.certificate.accepted
    assert "Converged: yes (" in fit.summary()
    np.testing.assert_array_equal(fit.sample.positions, full.sample.positions)
    np.testing.assert_allclose(fit.coef(), full.coef(), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(fit.vcov(), full.vcov(), rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(fit.vcov("HC0"), full.vcov("HC0"), rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(fit.influence(), full.influence(), rtol=1e-7, atol=1e-12)


def test_unrepresentable_linear_bread_refuses_the_required_newton_step():
    frame = pd.DataFrame({
        "x": [1.85, 1.90, 1.92, 1.94, 1.96, 1.91, 1.87, 1.89],
        "y": np.exp([.3, -.1, .8, .2, .6, -.7, .2, .1]),
        "weight": 8e306,
    })
    fit = pm.fit(
        "y ~ 0 + x", frame, omega=0., weights="weight", ssc="none",
        on_failure="return",
    )
    check = fit.provenance.to_dict()["convergence"]
    assert not fit.success and fit.provenance.status == "equation_check_failed"
    assert check["native_converged"] and not check["accepted"]
    step = check["equations"][-1]
    assert step["name"] == "one more Newton step"
    assert "observed bread is not representable" in step["reason"]
    with pytest.raises(ConvergenceError) as caught:
        fit.se()
    assert caught.value.identifier == "convergence.equation_check_failed"


def test_expected_bread_succeeds_without_observed_inverse_or_certificate(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("an unrequested observed inverse or full certificate ran")

    monkeypatch.setattr(point, "joint_influence", unexpected)
    monkeypatch.setattr(status, "certify", unexpected)
    monkeypatch.setattr(original_newton, "certify", unexpected)
    fit = pm.fit("y ~ x", _sample(), tau=1.5, bread="expected", ssc="none")
    assert fit.success and np.isfinite(fit.vcov()).all().all()
    assert np.isfinite(fit.vcov("HC0", bread="expected")).all().all()


def test_an_actual_limit_cannot_be_promoted_by_passing_fresh_rows():
    # Full certification may verify a root even if the solver ran no iteration.
    data = pd.DataFrame({"y": [1., 1., 1.]})
    request = {"start": [0.], "solver_options": {"max_evaluations": 1}, "on_failure": "return"}
    fit = pm.fit("y ~ 1", data, **request)
    assert fit.provenance.status == "iteration_limit" and not fit.success
    assert fit.certificate is None
    with pytest.raises(ConvergenceError) as caught:
        fit.vcov()
    assert caught.value.identifier == "convergence.not_converged"


def test_root_stages_record_native_admission_and_preserve_initializer():
    fit = pm.fit("y ~ x", _sample(), omega=.5, tau=2.1, ssc="none")
    assert fit.success and fit.certificate is None
    trace = fit.provenance.to_dict()["trace"]
    assert trace["initializer"]["converged"] and not trace["initializer"]["certified"]
    assert all(stage["certificate"] is None for stage in trace["stages"])
    target = trace["stages"][trace["target_stage"]]
    assert target["convergence"]["native_converged"] and len(target["attempts"]) == 1
    assert target["convergence"]["equations"][0]["units"] == "sum in scaled design coordinates"


@pytest.mark.parametrize("keep_singletons", [False, True])
def test_absorbed_log_ols_retains_inference_without_a_nonlinear_proof(keep_singletons):
    data = _sample()
    options = {"omega": 0., "keep_singletons": keep_singletons, "ssc": "none"}
    native = pm.fit("y ~ x | g", data, **options)
    full = pm.fit("y ~ x | g", data, certification="full", **options)
    for result in (native, full):
        assert result.success and result.certificate is None
        assert "Converged: yes (least squares by absorption)" in result.summary()
    assert native.provenance.status == "converged"
    assert not native.provenance.certified and native.provenance.level is None
    assert full.provenance.status == "verified"
    assert full.provenance.certified and full.provenance.level == "strict"
    check = native.provenance.to_dict()["convergence"]
    assert check["accepted"] and len(check["equations"]) == 4
    step, = [x for x in check["equations"] if x["name"] == "one more Newton step"]
    assert step["residual"] <= step["bound"] == 1e-8
    index = native._fe._core.fitted_index if not keep_singletons else native._fe.retained_result.selected_point.q
    original = np.log(data.y.to_numpy()) - index
    expected = float(np.max(np.abs(np.bincount(data.g, original) / np.bincount(data.g))))
    assert check["equations"][1]["residual"] == pytest.approx(expected, abs=1e-15)
    np.testing.assert_allclose(native.coef(), full.coef(), rtol=1e-12)
    np.testing.assert_allclose(native.vcov(), full.vcov(), rtol=1e-12)
    np.testing.assert_allclose(native.fixef()["g"], full.fixef()["g"], rtol=1e-12)


def test_issued_root_reuses_endpoint_while_imported_handoff_rechecks(monkeypatch):
    from powermean.interface import dispatch
    from powermean.results import handoff

    calls = []
    records = []
    original = handoff.native_start_gradient
    public_bind = dispatch.bind

    def gradient(*args, **kwargs):
        calls.append("rebound gradient")
        return original(*args, **kwargs)

    def capture(record):
        records.append(record)
        return public_bind(record)

    monkeypatch.setattr(handoff, "native_start_gradient", gradient)
    monkeypatch.setattr(dispatch, "bind", capture)
    fit = pm.fit("y ~ x", _sample(), tau=2.1, ssc="none")
    assert fit.success and not calls
    external = handoff.bind(records[0])
    assert external.admitted and calls == ["rebound gradient"]
    np.testing.assert_array_equal(external.default.reported, fit.vcov().to_numpy())


def test_retained_named_hc_uses_its_requested_map_once(monkeypatch):
    from powermean.inference import contributions, hc

    calls = []
    original = hc.moment_influence_map

    def mapping(jacobian):
        calls.append(jacobian.shape)
        return original(jacobian)

    monkeypatch.setattr(hc, "moment_influence_map", mapping)
    monkeypatch.setattr(contributions, "moment_influence_map", mapping)
    fit = pm.fit("y ~ x", _sample(), tau=1.5, vcov="HC3", bread="expected", ssc="none")
    assert fit.success and calls == [(2, 2)]
    assert np.isfinite(fit.influence().to_numpy()).all()


def test_failed_light_log_endpoint_is_terminal(monkeypatch):
    from dataclasses import replace

    from powermean.interface import fe_light

    original = fe_light._check_linear_endpoint

    def interrupted(*args, **kwargs):
        evidence = original(*args, **kwargs)
        slopes, levels, normalization = evidence.equations
        return replace(evidence, equations=(slopes, replace(levels, residual=1.), normalization))

    monkeypatch.setattr(fe_light, "_check_linear_endpoint", interrupted)
    fit = pm.fit("y ~ x | g", _sample(), omega=0., ssc="none", on_failure="return")
    assert not fit.success and fit.provenance.status == "equation_check_failed"
    with pytest.raises(ConvergenceError, match="least-squares effect equations"):
        fit.vcov()
