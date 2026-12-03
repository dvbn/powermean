"""Returned-point replay and actual inference for cancelled and mixed estimators."""

import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from test_cgm_adjustment_note import _indefinite_multiway_frame
from test_mixed_absorbed import _panel

import powermean as pm
from powermean.errors import ConvergenceError
from powermean.inference.vcov import CovarianceWarning as PortWarning
from powermean.interface import cancelled_fit
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import (
    FloatArray,
    NB2Variance,
    PowerVariance,
    cancelled_score_unit,
)
from powermean.results.cancelled_inference import same_point_inference
from powermean.results.cancelled_retained import RetainedCancelledEnvelope
from powermean.results.retained_inference import RetainedInference
from powermean.solve.cancelled_attempt import run_cancelled_attempts
from powermean.systems.admitted import CapturedFit


@pytest.mark.parametrize("terms", ["unit", "unit + firm"])
@pytest.mark.parametrize(
    "family",
    [
        PowerVariance(1.0),
        NB2Variance(0),
        PowerVariance(2),
        PowerVariance(1.5),
        PowerVariance(0.5),
        NB2Variance(0.7),
    ],
)
def test_native_cancelled_fit_replays_in_its_own_units_and_answers_inference(
    terms: str,
    family: PowerVariance | NB2Variance,
) -> None:
    frame = _panel(68, units=90, firms=7, rows=4)
    formula = f"y ~ 0 + x1 + x2 | {terms}"
    options: dict[str, Any] = (
        {"tau": family.tau}
        if isinstance(family, PowerVariance)
        else {"variance": pm.NB2(family.kappa)}
    )
    fit = pm.fit(formula, frame, cancel="unit", cluster="unit", ssc="none", **options)
    full = pm.fit(
        formula,
        frame,
        cancel="unit",
        cluster="unit",
        ssc="none",
        certification="full",
        **options,
    )
    assert isinstance(fit._fe, CancelledResultBackend)
    envelope = fit._fe.envelope
    check = envelope.convergence
    assert check is not None
    assert check.accepted
    assert envelope.accepted
    assert not envelope.certified
    assert fit.provenance.status == "converged"
    assert fit.certificate is None
    assert fit.provenance.convergence is not None
    assert fit.provenance.failure is None
    assert fit.provenance.options["certification"] == "convergence"
    assert fit.provenance.options["sample_analysis"] == "light"
    assert fit.provenance.level is None
    assert not envelope.history
    assert full.provenance.certified
    assert full.provenance.convergence is None
    assert full.certificate is not None
    np.testing.assert_array_equal(fit.sample.positions, full.sample.positions)
    np.testing.assert_allclose(fit.coef(), full.coef(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(fit.se(), full.se(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(fit.vcov(), full.vcov(), atol=1e-7, rtol=0)
    means, reference = np.asarray(fit.predict()), np.asarray(full.predict())
    assert np.max(np.abs(means - reference) / (1 + np.abs(reference))) <= 1e-5
    _check_equations(envelope, family)


def _check_equations(
    envelope: RetainedCancelledEnvelope, family: PowerVariance | NB2Variance
) -> None:
    check = envelope.convergence
    assert check is not None
    capture = envelope._capture
    assert capture is not None
    state = capture.equations(envelope.identified_point, variance=family)
    score = np.max(np.abs(state.score))
    outer, = [x for x in check.equations if x.name == "cancelled identified score"]
    step, = [x for x in check.equations if x.name == "one more Newton step"]
    identity = np.eye(state.score.size)
    jacobian = np.column_stack([state.jac_vec(column) for column in identity])
    correction = np.linalg.solve(jacobian, state.score)
    change = state.design.matvec(correction)
    assert step.bound == envelope.options.tol
    assert step.residual == pytest.approx(np.sqrt(np.mean(change**2)), abs=1e-12)
    assert step.passed
    if envelope.route == "absorbed_tau1":
        assert len(check.equations) >= 2
        assert check.equations[0].bound is not None
        assert outer.bound is None
        assert outer.residual == score
    else:
        if envelope.route == "convex_tau2":
            assert envelope.attempts is not None
            assert len(envelope.attempts.attempts) == 1
            assert envelope.attempts.attempts[0].assessment is None
            score /= envelope.n_rows
        else:
            assert all(len(stage.attempts) == 1 for stage in envelope.root_stages)
        assert outer.residual == score
        assert outer.bound == envelope.options.gradient_tol * cancelled_score_unit(
            capture.z, capture.obs_weights
        )
    counts = {entry.name for entry in envelope.work.counts}
    assert counts.isdisjoint({"correction_solve", "index_action", "same_point_scale"})


@pytest.mark.parametrize("error", [FloatingPointError, np.linalg.LinAlgError])
def test_declined_newton_preconditioner_keeps_the_original_factor_action(monkeypatch, error):
    from powermean.fe.admission_records import WorkLog
    from powermean.solve import cancelled_newton_check, cancelled_newton_slope
    from powermean.solve.m1_options import AbsorbedOptions

    fit = pm.fit(
        "y ~ 0 + x1 + x2 | unit + firm", _panel(68, units=90, firms=7, rows=4),
        cancel="unit", tau=2, cluster="unit", ssc="none",
    )
    envelope = fit._fe.envelope
    theta = envelope.identified_point.copy()
    theta[0] += .01
    state = envelope._capture.equations(theta, variance=PowerVariance(2))
    original = state.theta.copy()
    controls = AbsorbedOptions(absorbed="profiled")
    assert cancelled_newton_check.inverse_available(state.design, controls)
    assert cancelled_newton_slope.available(state, controls)
    assert np.any(state.score)

    def refused(*args, **kwargs):
        raise error("controlled optional preconditioner refusal")

    monkeypatch.setattr(cancelled_newton_slope, "GammaInverse", refused)
    work = WorkLog()
    checked = cancelled_newton_check.check(state, 1e-8, work, controls, PowerVariance(2))
    assert checked.correction is not None and checked.factor is not None
    identity = np.eye(state.score.size)
    matrix = np.column_stack([state.jac_vec(column) for column in identity])
    delta = np.linalg.solve(matrix, state.score)
    expected = np.sqrt(np.mean(state.design.matvec(delta)**2))
    assert checked.equation.residual == pytest.approx(expected, abs=1e-12)
    np.testing.assert_array_equal(state.theta, original)
    counts = {x.name: x for x in work.snapshot().counts}
    assert counts["newton_check_preconditioner"].begun == 1
    assert counts["newton_check_preconditioner"].completed == 0
    assert counts["newton_check_solve"].completed == 1


@pytest.mark.parametrize("on_failure", ["raise", "return"])
def test_failed_gamma_replay_keeps_its_point_and_skips_inference(
    monkeypatch: pytest.MonkeyPatch,
    on_failure: str,
) -> None:
    frame = _panel(163, units=68, firms=7, rows=4)
    starts: list[FloatArray] = []
    original = run_cancelled_attempts

    def read_attempt(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        starts.append(result.attempts[result.retained].state.coefficients.copy())
        return result

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise FloatingPointError("original Gamma rows unavailable")

    def no_inference(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("requested covariance ran after a failed replay")

    monkeypatch.setattr(cancelled_fit, "run_cancelled_attempts", read_attempt)
    monkeypatch.setattr(CapturedFit, "equations", refuse)
    monkeypatch.setattr(cancelled_fit._ScaleCapture, "requested", no_inference)
    kwargs: dict[str, Any] = {"on_failure": on_failure}
    if on_failure == "raise":
        with pytest.raises(ConvergenceError) as caught:
            pm.fit("y ~ 0 + x1 + x2 | unit", frame, cancel="unit", tau=2.0, **kwargs)
        error = caught.value
        assert error.identifier == "convergence.equation_check_failed"
        assert "original Gamma rows unavailable" in str(error)
        assert "bound=" in str(error)
        envelope = error.last_state
        assert isinstance(envelope, RetainedCancelledEnvelope)
    else:
        fit = pm.fit("y ~ 0 + x1 + x2 | unit", frame, cancel="unit", tau=2.0, **kwargs)
        assert isinstance(fit._fe, CancelledResultBackend)
        envelope = fit._fe.envelope
        with pytest.raises(ConvergenceError, match="original Gamma rows unavailable"):
            fit.vcov()
        assert isinstance(fit.provenance.failure, Mapping)
    assert len(starts) == 1
    assert envelope.status == "equation_check_failed"
    assert envelope.certificate is None
    assert not envelope.accepted
    np.testing.assert_array_equal(envelope.identified_point, starts[0])


@pytest.mark.parametrize("organization", ["index", "profiled"])
def test_ppml_bridge_checks_returned_inner_and_all_outer_rows(
    organization: str,
) -> None:
    frame = _panel(74, units=72, firms=10, rows=5)
    result = pm.fit(
        "y ~ x1 + x2 | unit + firm",
        frame,
        cancel="unit",
        tau=1,
        solver_options={"absorbed_options": {"absorbed": organization}},
    )
    assert isinstance(result._fe, CancelledResultBackend)
    envelope = result._fe.envelope
    bridge = envelope.tau1_result
    assert bridge is not None
    assert bridge.organization == organization
    assert envelope.convergence is not None
    assert envelope.convergence.native_converged
    inner, outer = [
        x for x in envelope.convergence.equations if x.name != "one more Newton step"
    ]
    step, = [x for x in envelope.convergence.equations if x.name == "one more Newton step"]
    assert step.passed and step.bound == envelope.options.tol
    assert inner.bound is not None
    assert inner.passed
    assert outer.bound is None
    assert outer.passed
    assert envelope.n_rows == len(frame)


def test_named_hc_requests_only_its_actual_sandwich_and_survives_discard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _panel(95, units=90, firms=8, rows=5)
    formula = "y ~ 0 + x1 + x2 | unit + firm"
    full = pm.fit(
        formula, frame, cancel="unit", tau=2, vcov="HC1", certification="full"
    )

    def wrong_covariance(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("named HC evaluated an unrelated calibration covariance")

    monkeypatch.setattr(cancelled_fit, "same_point_inference", wrong_covariance)
    point = pm.fit(
        formula, frame, cancel="unit", tau=2, vcov="HC1", keep_influence=False
    )
    assert isinstance(point._fe, CancelledResultBackend)
    assert point._fe.envelope.initial_scale is None
    assert point._fe.envelope.initial_hc is not None
    np.testing.assert_allclose(point.vcov(), full.vcov(), rtol=0, atol=1e-7)
    np.testing.assert_allclose(point.se(), full.se(), rtol=0, atol=1e-7)
    np.testing.assert_array_equal(point.vcov(), point.vcov("HC1"))


@pytest.mark.parametrize("mode", ["convergence", "full"])
def test_cancelled_multiway_reports_requested_raw_covariance(mode: str) -> None:
    # Every crossed cell forms one cancelled group. Its slope scores have opposite
    # signs, so subtracting the cell contribution makes the raw variance negative.
    frame = _indefinite_multiway_frame()
    frame["group"] = np.repeat(np.arange(5), 2)
    formula = "y ~ 0 + x | group"
    options: dict[str, Any] = {"cancel": "group", "certification": mode, "ssc": "none"}
    request = {"cluster": "a + b", "psd": "none"}
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        fit = pm.ppml(formula, frame, vcov=request, **options)
    assert fit.success
    assert isinstance(fit._fe, CancelledResultBackend)
    assert fit.vcov().loc["x", "x"] < 0
    assert np.isnan(fit.se().loc["x"])
    assert any(
        issubclass(n.category, (pm.CovarianceWarning, PortWarning)) for n in notes
    )
    if mode == "full":
        certificate = fit._fe.envelope.certificate
        assert certificate is not None
        calibrated = certificate.measures.coefficients
        assert calibrated is not None
        assert np.isfinite(calibrated.standard_errors).all()
    else:
        assert fit.certificate is None
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        one_way = pm.ppml(formula, frame, cluster="group", retain=("a", "b"), **options)
        view = one_way.with_vcov(request)
    np.testing.assert_array_equal(fit.coef(), view.coef())
    np.testing.assert_allclose(fit.vcov(), view.vcov(), atol=1e-12, rtol=1e-12)
    assert np.isnan(view.se().loc["x"])


@pytest.mark.parametrize("policy", ["raise", "return"])
def test_cancelled_fit_refuses_an_unusable_one_way_reporting_scale(
    policy: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This one-way request itself provided the full policy's reporting scale.
    # Preserve its usability requirement after actual native convergence.
    frame = _panel(79, units=60, firms=8, rows=4)
    calls = 0

    def no_second_se(*args: Any, **kwargs: Any) -> RetainedInference:
        nonlocal calls
        calls += 1
        result = same_point_inference(*args, **kwargs)
        errors = result.standard_errors.copy()
        errors[:] = (0.0, np.nan)
        return replace(result, standard_errors=errors)

    monkeypatch.setattr(cancelled_fit, "same_point_inference", no_second_se)
    options: dict[str, Any] = {
        "cancel": "unit",
        "tau": 2.0,
        "cluster": "unit",
        "ssc": "none",
        "on_failure": policy,
    }
    if policy == "return":
        result = pm.fit("y ~ 0 + x1 + x2 | unit", frame, **options)
        assert not result.success
        assert result.provenance.status == "solver_error"
        assert result.provenance.convergence is not None
        assert result.provenance.convergence["accepted"] is True
        with pytest.raises(ConvergenceError) as caught:
            result.se()
    else:
        with pytest.raises(ConvergenceError) as caught:
            pm.fit("y ~ 0 + x1 + x2 | unit", frame, **options)
    assert calls == 1
    assert caught.value.identifier == "convergence.unusable_covariance"
    assert caught.value.fields["coefficients"] == "'x2'"
    assert caught.value.certificate is None
