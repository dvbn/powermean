"""Owner R113/R119: small original scores do not imply small Newton steps."""

import math
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from test_cancelled_root_continuation import _data as cancelled_data
from test_ordinary_original_outcomes import _data as original_data
from test_r_port_gamma_regressions import fit_joint_gamma
from test_joint_convergence_mode import _panel


def _refused_by_step(fit):
    assert not fit.success
    assert fit.provenance.status == "equation_check_failed"
    assert fit.certificate is None
    check = fit.provenance.to_dict()["convergence"]
    if "check" in check:
        check = check["check"]
    assert check["native_converged"]
    step, = [x for x in check["equations"] if x["name"] == "one more Newton step"]
    assert step["bound"] == 1e-8
    assert step["residual"] > step["bound"] or (
        not math.isfinite(step["residual"]) and "unavailable" in step["reason"]
    )
    with pytest.raises(pm.ConvergenceError):
        fit.se()
    return step


@pytest.mark.parametrize("epsilon", [2.0**-31, 0.0], ids=["finite-Gamma", "boundary-Gamma"])
def test_joint_gamma_small_score_requires_a_small_actual_step(epsilon):
    _refused_by_step(fit_joint_gamma(epsilon, False, certification="convergence"))


def test_nb2_original_dispersion_requires_a_small_actual_step():
    data, names, *_ = original_data(6, 512)
    fit = pm.fit(
        "y ~ " + " + ".join(names), data, omega=-.5,
        variance=pm.NB2(.7), positive_only=True, weights="w",
        weight_type="frequency", cluster="g", ssc="none",
        certification="convergence", on_failure="return",
    )
    step = _refused_by_step(fit)
    assert step["residual"] == pytest.approx(0.5279258259274985, rel=1e-8, abs=0)


def test_eight_row_cancelled_tail_requires_a_small_actual_step():
    fit = pm.fit(
        "y ~ 0 + x | g", cancelled_data(30), tau=.5,
        cancel="g", cluster="g", ssc="none",
        certification="convergence", on_failure="return",
    )
    _refused_by_step(fit)


@pytest.mark.parametrize("bread", ["expected", "observed"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("case", ["signed-six", "nonnegative-six", "signed-ten"])
def test_weak_original_coordinate_does_not_look_like_a_small_step(case, sign, bread):
    """Frozen blind witnesses: a global residual masks a resolved weak equation."""
    t, u = 2.0**-50, 2.0**-36
    if case == "signed-ten":
        y = [2., 2., 3., .25, .25, .25, .25, .5, .5 + u, 1.]
        tau, level_hessian = 0., 10. - u
    else:
        y = ([.5, .5, .25, 1.75, 2. + u, 1.] if case == "signed-six"
             else [.5, .5, .5, 1.75, 1.75 + u, 1.])
        tau, level_hessian = 3., 6. + 2*u
    n = len(y)
    x = np.zeros(n)
    x[[0, 1, -1]] = sign * np.array([1., -1., t])
    frame = pd.DataFrame({"y": y, "x": x, "g": np.zeros(n, dtype=int)})
    # The unchanged endpoint has S=(0,u), H_xx=t^2, H_xg=sign*t.
    # Elimination gives d_g=u/(H_gg-1), d_x=-d_g/(sign*t).
    level_step = u / (level_hessian - 1.)
    oracle = abs(level_step) * np.sqrt((n - 1. + 2./(t*t)) / n)
    with pytest.warns(pm.CoverageWarning) if case == "signed-ten" else nullcontext():
        fit = pm.fit(
            "y ~ x | g", frame, tau=tau, omega=1., start=[0.], bread=bread,
            ssc="none", certification="convergence", on_failure="return",
        )
    step = _refused_by_step(fit)
    assert math.isfinite(step["residual"])
    assert step["residual"] == pytest.approx(oracle, rel=1e-10, abs=0)
    np.testing.assert_array_equal(fit.coef(), [0.])


@pytest.mark.parametrize("route", ["ordinary", "light", "exact", "only-effects"])
def test_log_ols_checks_its_full_index_without_a_certificate(route):
    frame = _panel()
    kwargs = {"omega": 0.0, "on_failure": "return", "ssc": "none"}
    if route == "ordinary":
        formula = "y ~ x1 + x2"
    elif route == "only-effects":
        formula = "y ~ 1 | a"
    else:
        formula = "y ~ x1 + x2 | a + b"
        if route == "exact":
            frame = frame.assign(o=0.0)
            kwargs["offset"] = "o"
    fit = pm.fit(formula, frame, **kwargs)
    assert fit.success, fit.provenance.to_dict()
    assert fit.provenance.status == "converged"
    assert fit.certificate is None
    check = fit.provenance.to_dict()["convergence"]
    if "check" in check:
        check = check["check"]
    step, = [x for x in check["equations"] if x["name"] == "one more Newton step"]
    assert 0 <= step["residual"] <= step["bound"] == 1e-8


@pytest.mark.parametrize("offset", [None, "o"], ids=["light", "exact"])
@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_fixed_effect_log_ols_preserves_full_provenance(offset, certification):
    rng = np.random.default_rng(91)
    n = 180
    frame = pd.DataFrame({
        "x": rng.normal(size=n), "y": np.exp(rng.normal(size=n)),
        "g": np.repeat(np.arange(18), 10), "o": np.zeros(n),
    })
    options = {} if offset is None else {"offset": offset}
    fit = pm.fit("y ~ x | g", frame, omega=0, ssc="none",
                 certification=certification, **options)
    assert fit.success and fit.certificate is None
    full = certification == "full"
    assert fit.provenance.status == ("verified" if full else "converged")
    assert fit.provenance.certified is full
    assert fit.provenance.level == ("strict" if full else None)
