"""Original-outcome Poisson retries preserve the equation and its inference."""

import warnings

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference.vcov import CovarianceWarning


def _data(identical):
    cells = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    x = np.repeat(cells, 2, axis=0)
    lo = float.fromhex("0x1.c05c0a7166b4ap+432")
    hi = lo if identical else lo + 64 * np.spacing(lo)
    exponent = x @ [1, -2]
    side = np.arange(len(x)) % 2
    y = np.ldexp(np.where(side, hi, lo), exponent)
    weight = 1 + np.repeat(np.arange(len(cells)) % 3, 2)
    cluster = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    frame = pd.DataFrame(dict(y=y, x=x[:, 0], z=x[:, 1], w=weight, group=cluster))
    # Both omitted rows have a duplicate frame label. Influence follows positions.
    frame = pd.concat([frame.iloc[:1].assign(y=0.), frame, frame.iloc[-1:].assign(w=0)],
                      ignore_index=True)
    frame.index = np.arange(len(frame)) // 2
    return frame, exponent, side, lo, hi


def _reference(frame, exponent, side, lo, hi):
    active = frame.iloc[1:-1]
    x = np.column_stack((np.ones(len(active)), active[["x", "z"]]))
    weight = active.w.to_numpy()
    curvature = np.exp2(-exponent.astype(float))
    # The exact cell has transformed mean (1/lo + 1/hi)/2 times 2**(-exponent).
    # Relative scores avoid subtracting nearly identical rounded levels.
    rel = -(hi-lo)/hi
    score = curvature * (2*side-1) * (-rel/(2+rel))
    operator = (x.T * (weight*curvature)) @ x
    influence = np.linalg.solve(operator, (x.T * (weight*score))).T
    totals = np.stack([influence[active.group == group].sum(axis=0)
                       for group in np.unique(active.group)])
    return influence, totals.T @ totals


def _fit(frame, *, options=None, keep=True):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning,
                                message=r"^Covariance diagnostics: singular_covariance")
        return pm.fit(
            "y ~ x + z", frame, omega=-1., tau=1., cluster="group", ssc="none",
            positive_only=True, weights="w", weight_type="frequency",
            certification="full", keep_influence=keep, solver_options={} if options is None else options,
            on_failure="return",
        )


@pytest.mark.parametrize("identical", [False, True])
def test_poisson_retry_uses_the_original_rows_and_covariance(identical):
    frame, exp, side, lo, hi = _data(identical)
    influence, reference = _reference(frame, exp, side, lo, hi)
    fit = _fit(frame)
    assert fit.certificate.level == "strict"
    trace = fit.provenance.to_dict()["trace"]
    assert trace["attempts"][trace["retained"]]["coordinates"] == "compensated Poisson"
    np.testing.assert_array_equal(fit.sample.positions, np.arange(1, 9))
    np.testing.assert_array_equal(fit.predict(), fit.predict(frame.iloc[1:-1]))
    np.testing.assert_allclose(fit.vcov(), reference, rtol=1e-11, atol=np.max(abs(reference))*1e-12)
    np.testing.assert_allclose(fit.influence(), influence, rtol=1e-11, atol=np.max(abs(influence))*1e-12)
    weights = frame.w.iloc[1:-1].to_numpy()
    hc0 = influence.T @ (influence / weights[:, None])
    if identical:
        with pytest.warns(CovarianceWarning, match="zero_covariance"):
            requested = fit.vcov("HC0", ssc="none")
    else:
        requested = fit.vcov("HC0", ssc="none")
    np.testing.assert_allclose(requested, hc0, rtol=1e-11, atol=np.max(abs(hc0))*1e-12)
    np.testing.assert_array_equal(fit.predict(type="residual"), fit.certificate.evaluation.residual)
    if identical:
        np.testing.assert_array_equal(fit.se(), np.zeros(3))
    else:
        assert np.all(fit.se() > 0.)
    fit_without_influence = _fit(frame, keep=False)
    np.testing.assert_array_equal(fit_without_influence.vcov(), fit.vcov())
    np.testing.assert_array_equal(fit_without_influence.predict(), fit.predict())


def test_poisson_retry_respects_shared_iteration_and_evaluation_limits():
    frame, *_ = _data(False)
    recovered = _fit(frame)
    assert recovered.certificate.level == "strict"
    for options in ({"max_iter": 1}, {"max_evaluations": 2}):
        limited = _fit(frame, options=options)
        assert not limited.provenance.certified
        trace = limited.provenance.to_dict()["trace"]
        assert trace["retries"] == 0
        if "max_evaluations" in options:
            assert trace["evaluations"] <= options["max_evaluations"]
        if "max_iter" in options:
            assert trace["iterations"] <= options["max_iter"]


@pytest.mark.parametrize("omega", [-1., -.5, .5, 1.])
@pytest.mark.parametrize("ulps", [0, 64, 512])
def test_poisson_resolves_original_dispersion_in_the_first_attempt(omega, ulps):
    lo = float.fromhex("0x1.c05c0a7166b4ap+432")
    hi = lo + ulps * np.spacing(lo)
    frame = pd.DataFrame(dict(y=[lo, lo, hi, hi]))
    relative = np.expm1(omega*np.log1p((hi-lo)/lo))
    expected = abs(relative/(2+relative)/omega)/2
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning,
                                message=r"^Covariance diagnostics: singular_covariance")
        fitted = pm.fit("y ~ 1", frame, omega=omega, tau=1., positive_only=True,
                        vcov="HC0", ssc="none", solver_options={"retry": 0})
    trace = fitted.provenance.to_dict()["trace"]
    assert trace["retries"] == 0 and fitted.success
    assert fitted.se().iloc[0] == pytest.approx(expected, abs=0., rel=1e-11)
    np.testing.assert_array_equal(fitted.predict(), fitted.predict(frame))


def test_exhausted_pre_search_does_not_certify_a_rounded_zero():
    lo = float.fromhex("0x1.c05c0a7166b4ap+432")
    hi = lo + 64 * np.spacing(lo)
    frame = pd.DataFrame(dict(y=[lo, lo, hi, hi]))
    fitted = pm.fit("y ~ 1", frame, omega=-1., tau=1., positive_only=True,
                    vcov="HC0", ssc="none", solver_options={"max_evaluations": 2},
                    on_failure="return")
    trace = fitted.provenance.to_dict()["trace"]
    assert trace["evaluations"] == 2 and trace["retries"] == 0
    assert fitted.provenance.status == "iteration_limit"
    assert not fitted.provenance.degenerate and not fitted.success


def test_exact_response_proof_does_not_replace_the_last_allowed_iterate():
    frame = pd.DataFrame(dict(y=[1.]*4, o=[-1e15]*4))
    fitted = pm.fit(
        "y ~ 1", frame, omega=1., tau=1., offset="o", start=[1e15 + 1.],
        vcov="HC0", ssc="none", certification="full", solver_options={"retry": 0, "max_iter": 1, "gradient_tol": 1.},
        on_failure="return",
    )
    trace = fitted.provenance.to_dict()["trace"]
    assert fitted.provenance.status == "iteration_limit" and trace["iterations"] == 1
    assert trace["retries"] == 0
    assert fitted.certificate.gamma[0] == 1e15 + .375
    np.testing.assert_array_equal(fitted.certificate.evaluation.log_mean, np.full(4, .375))


@pytest.mark.parametrize("max_evaluations", [2, 3])
def test_unrepresentable_rounded_stop_obeys_the_public_failure_mode(max_evaluations):
    beta = float(2**64 + 3*2**12)
    frame = pd.DataFrame(dict(y=[1.,1.], x=[1., .75], o=[-beta, -(.75*beta)]))
    args = dict(
        omega=1., tau=1., offset="o", start=[beta], vcov="HC0", ssc="none",
        certification="full", solver_options={"retry": 0, "max_evaluations": max_evaluations},
    )
    fitted = pm.fit("y ~ 0 + x", frame, on_failure="return", **args)
    trace = fitted.provenance.to_dict()["trace"]
    assert fitted.provenance.status == "nonfinite"
    assert trace["evaluations"] == max_evaluations and trace["iterations"] == trace["retries"] == 0
    assert fitted.certificate.gamma[0] == beta and fitted.certificate.evaluation is None
    assert "evaluation" in fitted.certificate.strict
    with pytest.raises(pm.ConvergenceError) as error:
        pm.fit("y ~ 0 + x", frame, on_failure="raise", **args)
    assert error.value.status == "nonfinite"
