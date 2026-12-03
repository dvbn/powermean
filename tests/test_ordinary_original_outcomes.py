"""The standard Newton attempt and retry retain positive stored dispersion."""

import itertools
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference.vcov import CovarianceWarning
from powermean.model.log_partial import log_row_basis
from powermean.model.original_deviance import original_deviance
from powermean.model.represented_point import RepresentedPoint
from powermean.model.rows import RowEvaluation
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.results.log_contrast import _component_influence
from powermean.solve.newton_convex import NewtonProblem, _resolution_limited
from powermean.systems.joint import JointSystem


def _data(slopes, ulps):
    levels = np.array(list(itertools.product((-1, 1), repeat=slopes)))
    directions = [1, -2, 1, -1, 2, -1][:slopes]
    x = np.repeat(levels, 2, axis=0)
    exponent = x @ directions
    row = np.arange(len(x))
    side = row % 2
    low = float.fromhex("0x1.c05c0a7166b4ap+432")
    high = low + ulps * np.spacing(low)
    y = np.ldexp(np.where(side, high, low), exponent)
    names = [f"x{j}" for j in range(slopes)]
    group = (7*(row//2) + row//6 + side*(3 + (row//2) % 5)) % 17
    data = pd.DataFrame(x, columns=names).assign(y=y, g=group, w=1 + (row//2) % 3)
    data = pd.concat([data.iloc[[0]].assign(y=0.), data, data.iloc[[-1]].assign(w=0)])
    return data, names, exponent, side, low, high


def _reference(data, names, exponent, side, low, high, *, omega, family):
    original = data.iloc[1:-1]
    relative = np.expm1(omega*np.log1p((high-low)/low))
    ratio = (2*side-1)*relative/(2+relative)
    mean = (low**omega)*(1 + relative/2) * np.exp2(omega*exponent)
    if family == 2:
        fisher, elasticity = 1., 1.
    else:
        odds = .7*mean
        fisher, elasticity = mean/(1 + odds), odds/(1 + odds)
    design = np.column_stack((np.ones(len(original)), original[names]))
    weight = original.w.to_numpy()
    curvature = fisher * (1 + elasticity*ratio)
    # QR on the explicitly weighted design supplies the bread independently.
    _, r = np.linalg.qr(np.sqrt(weight*curvature)[:, None]*design, mode="reduced")
    right = (design.T * (weight*fisher*ratio/omega))
    influence = np.linalg.solve(r, np.linalg.solve(r.T, right)).T
    groups = original.g.to_numpy()
    sums = np.stack([influence[groups == group].sum(axis=0) for group in np.unique(groups)])
    return sums.T @ sums, influence.T @ (influence/weight[:, None]), mean*ratio


@pytest.mark.parametrize(("slopes", "omega", "ulps", "family"), [
    (4, .5, 64, 2),
    (6, -.5, 512, "NB2"),
    (4, .5, 0, 2),
    (6, -.5, 0, "NB2"),
])
def test_weighted_original_dispersion_uses_the_corrected_newton_point(slopes, omega, ulps, family):
    data, names, *args = _data(slopes, ulps)
    covariance, hc0, residual = _reference(data, names, *args, omega=omega, family=family)
    var = {"tau": 2.} if family == 2 else {"variance": pm.NB2(.7)}
    formula = "y ~ " + " + ".join(names)
    # This regression checks the historical compensated-point refinement, which
    # is requested explicitly under the native-convergence default.
    options = dict(omega=omega, certification="full", positive_only=True, weights="w", weight_type="frequency",
                   ssc="none", **var)
    with warnings.catch_warnings():
        if ulps == 0:
            warnings.filterwarnings("ignore", category=CovarianceWarning,
                                    message=r"^Covariance diagnostics: singular_covariance")
        fit = pm.fit(formula, data, cluster="g", **options)
        alternate = fit.vcov("HC0", ssc="none")
        compact = pm.fit(formula, data, cluster="g", keep_influence=False, **options)
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(1, len(data) - 1))
    np.testing.assert_array_equal(fit.predict(), fit.predict(data.iloc[1:-1]))
    np.testing.assert_array_equal(compact.vcov(), fit.vcov())
    np.testing.assert_array_equal(compact.predict(), fit.predict())
    for found, expected in [(fit.vcov(), covariance), (alternate, hc0)]:
        assert np.max(np.abs(found.to_numpy() - expected)) <= 1e-7*np.max(np.abs(expected))
    np.testing.assert_allclose(fit.se(), np.sqrt(np.diag(covariance)), rtol=1e-7, atol=0.)
    # The public response residual has no working variance factor.
    np.testing.assert_allclose(fit.predict(type="residual"), residual, rtol=1e-7, atol=0.)


@pytest.mark.parametrize(("slopes", "omega", "ulps", "family"), [
    (4, .5, 64, 2), (6, -.5, 512, "NB2"), (4, .5, 0, 2), (6, -.5, 0, "NB2"),
])
def test_native_original_outcome_inference_uses_its_actual_endpoint(slopes, omega, ulps, family):
    data, names, *_ = _data(slopes, ulps)
    variance = {"tau": 2.} if family == 2 else {"variance": pm.NB2(.7)}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ " + " + ".join(names), data, omega=omega, positive_only=True,
            weights="w", weight_type="frequency", cluster="g", ssc="none",
            on_failure="return", **variance,
        )
    np.testing.assert_array_equal(fit.sample.positions, np.arange(1, len(data)-1))
    assert fit.certificate is None
    if family == "NB2":
        assert not fit.success and fit.provenance.status == "equation_check_failed"
        step, = [x for x in fit.provenance.convergence["equations"] if x["name"] == "one more Newton step"]
        assert step["residual"] == pytest.approx(.5279258259275, rel=1e-10)
        with pytest.raises(pm.ConvergenceError):
            fit.vcov()
        return
    assert fit.success and fit.provenance.status == "converged"
    retained = fit._retained
    rows = retained.evaluation
    x, weight = rows.design, rows.weights
    # Independent dense normal equations at this unchanged native endpoint.
    # The historical polished-point oracle above remains a separate full test.
    hessian = x.T @ ((weight*rows.curvature)[:, None]*x)
    scores = (weight*rows.residual)[:, None]*x
    influence = np.linalg.solve(hessian, scores.T).T
    groups = data.iloc[fit.sample.positions].g.to_numpy()
    totals = np.stack([influence[groups == g].sum(axis=0) for g in np.unique(groups)])
    cluster = retained.sample.order_scale.covariance(totals.T@totals)
    hc0 = retained.sample.order_scale.covariance(influence.T@(influence/weight[:, None]))
    np.testing.assert_allclose(fit.vcov(), cluster, rtol=1e-7, atol=0)
    np.testing.assert_allclose(fit.vcov("HC0", ssc="none"), hc0, rtol=1e-7, atol=0)


@pytest.mark.parametrize("omega", [-1., -.5, .5, 1.])
def test_interior_power_resolves_close_outcomes_within_one_attempt(omega):
    low = float.fromhex("0x1.c05c0a7166b4ap+432")
    high = low + 512*np.spacing(low)
    y = pd.DataFrame(dict(y=[low, low, high, high]))
    rel = np.expm1(omega*np.log1p((high-low)/low))
    expected = abs(rel/(2+rel)/omega)/2
    fit = pm.fit("y ~ 1", y, omega=omega, tau=1.5, vcov="HC0",
                 ssc="none", solver_options={"retry": 0})
    assert fit.success
    assert fit.se().iloc[0] == pytest.approx(expected, abs=0., rel=1e-10)
    assert fit.provenance.to_dict()["trace"]["retries"] == 0


def test_ordinary_retry_keeps_the_assessment_of_its_compensated_point():
    data, names, *_ = _data(4, 64)
    fit = pm.fit(
        "y ~ " + " + ".join(names), data, omega=.5, tau=2.,
        positive_only=True, weights="w", weight_type="frequency",
        cluster="g", ssc="none", certification="full", solver_options={"tol_secondary": 1e-12},
    )
    trace = fit.provenance.to_dict()["trace"]
    assert trace["retained"] == 1 and trace["attempts"][1]["coordinates"] == "compensated"
    item = trace["attempts"][1]["assessment"]
    assert item["accepted"] and item["score"] == fit.certificate.scaled_score


@pytest.mark.parametrize("limits", [{"max_iter": 4}, {"max_evaluations": 8}])
def test_nb2_original_outcome_retry_shares_the_existing_budgets(limits):
    data, names, *_ = _data(6, 512)
    fit = pm.fit(
        "y ~ " + " + ".join(names), data, omega=-.5, variance=pm.NB2(.7),
        positive_only=True, weights="w", weight_type="frequency", cluster="g", ssc="none",
        certification="full", solver_options=limits, on_failure="return",
    )
    assert not fit.provenance.certified
    trace = fit.provenance.to_dict()["trace"]
    assert trace["retries"] <= 1
    if "max_iter" in limits:
        assert trace["iterations"] == limits["max_iter"]
    else:
        assert trace["evaluations"] == limits["max_evaluations"]


def test_nb2_can_average_a_deviance_above_the_unweighted_row_range():
    big = 2.**61
    # The last row's original loss is finite. Its deviance alone overflows,
    # but that weighted term in the average is finite.
    frame = pd.DataFrame(dict(
        y=[.5, 1.5, 1., 2., 1.6e308], x=[1., 1., 0., 0., 0.],
        b=[0., 0., 1., 1., 0.], o=[-big, -big, 0., 0., -.5],
    ))
    fit = pm.fit(
        "y ~ 0 + x + b", frame, omega=1., variance=pm.NB2(.7), start=[big, 0.],
        vcov="HC0", ssc="none", offset="o", solver_options={"retry": 0},
    )
    assert fit.success
    assert fit.provenance.to_dict()["trace"]["retries"] == 0
    np.testing.assert_array_equal(fit.sample.positions, np.arange(5))
    np.testing.assert_allclose(fit.coef(), [big, np.log(1.5)], rtol=1e-12, atol=0.)
    np.testing.assert_allclose(fit.se(), [1/np.sqrt(8), 1/(3*np.sqrt(2))], rtol=1e-12)


def test_gamma_response_residual_does_not_exponentiate_the_rounded_index():
    y = float.fromhex("0x1.1a83123e38f0ap+1")
    omega = float.fromhex("0x1.c0452a8217eddp+9")
    frame = pd.DataFrame(dict(y=[y]*4, o=[-2.**-58, 2.**-58]*2))
    fit = pm.fit(
        "y ~ 1", frame, omega=omega, tau=2., offset="o",
        start=[float.fromhex("0x1.95587d8d1abc2p-1")], vcov="HC0", ssc="none",
    )
    assert fit.success and fit.se().iloc[0] > 0.
    assert np.all(np.isfinite(fit.predict()))
    # For the balanced offsets, the fitted z-scale means are
    # y**omega * cosh(omega * 2**-58) * exp(omega * offset).
    expected = [5.591723090959556e293, -5.591723090959591e293]*2
    np.testing.assert_allclose(fit.predict(type="residual"), expected, rtol=1e-12, atol=0.)


def test_small_weighting_scales_are_combined_before_rounding_deviance():
    z = np.array([3*2.**-1022])
    power = PowerVariance(np.nextafter(1., 2.))
    found = original_deviance(z, np.log(z), np.array([2.**51]), np.zeros(1), power)
    assert found[0] == pytest.approx(1.950219967803325e-292, rel=1e-11, abs=0.)
    tiny = np.nextafter(0., 1.)
    found = original_deviance(
        np.array([tiny]), 1.0005*np.log([tiny]), np.array([100.]), np.zeros(1), NB2Variance(.7),
    )
    assert found[0] == 68*tiny


@pytest.mark.parametrize("omega", [-.5, .5])
@pytest.mark.parametrize("adjacent", [False, True])
@pytest.mark.parametrize("reference_group", [False, True])
def test_gamma_precision_is_local_to_independent_row_components(omega, adjacent, reference_group):
    low = float.fromhex("0x1.d945df4f8ec8ep+1009")
    high = np.nextafter(low, np.inf) if adjacent else low
    data = pd.DataFrame({
        "y": [low, low, high, high, 1., 2., 1., 2.],
        "A": [1.]*4 + [0.]*4, "B": [0.]*4 + [1.]*4,
        "const": 1., "g": [1, 1, 2, 2]*2,
    })
    ratio = np.expm1(omega*np.log1p((high-low)/low))
    se = abs(ratio/(2+ratio)/omega)/2
    beta_a = np.log(low) + np.log1p(ratio/2)/omega
    beta_b = np.log((1 + 2**omega)/2)/omega
    if reference_group:
        formula, start, target = "y ~ 0 + const + A", [beta_b, beta_a-beta_b], "const + A"
        data = data.iloc[::-1]
    else:
        formula, start, target = "y ~ 0 + A + B", [beta_a, beta_b], "A"
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        fit = pm.fit(
            formula, data, omega=omega, tau=2., start=start,
            vcov="HC0", ssc="none", keep_influence=False, certification="full",
        )
        clustered = pm.fit(
            formula, data, omega=omega, tau=2., start=start,
            cluster="g", ssc="none", certification="full",
        )
    assert fit.success and clustered.success
    assert {note.category for note in notes} == {CovarianceWarning}
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    np.testing.assert_array_equal(fit.predict(), fit.predict(data))
    estimate = fit.lincom(target).numeric.inference.std_error
    clustered_se = clustered.lincom(target).numeric.inference.std_error
    assert estimate == pytest.approx(se, rel=1e-10, abs=0.)
    assert clustered_se == pytest.approx(np.sqrt(2)*se, rel=1e-10, abs=0.)
    residual = fit.predict(type="residual").to_numpy()[data.A == 1.]
    relative = ratio/(2+ratio)
    expected = low**omega * (1+ratio/2) * relative * np.array([-1., -1., 1., 1.])
    np.testing.assert_allclose(residual, expected[::-1] if reference_group else expected,
                               rtol=1e-7, atol=0.)


def test_an_exact_nonzero_design_entry_connects_row_components():
    smallest = np.nextafter(0., 1.)
    assert log_row_basis(np.array([[1., 0.], [0., 1.], [1., smallest]])) is None


def test_evaluation_limit_cannot_verify_a_rounded_group_score():
    low = float.fromhex("0x1.d945df4f8ec8ep+1009")
    high = np.nextafter(low, np.inf)
    other = 2*np.log((1 + np.sqrt(2.))/2)
    data = pd.DataFrame({
        "y": [low, low, high, high, 1., 2., 1., 2.],
        "A": [1.]*4 + [0.]*4, "const": 1.,
    })
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning)
        fit = pm.fit(
            "y ~ 0 + const + A", data, omega=.5, tau=2.,
            start=[other, np.log(low)-other],
            vcov="HC0", ssc="none", on_failure="return",
            certification="full", solver_options={"max_evaluations": 1, "retry": 0},
        )
    assert fit.provenance.status == "iteration_limit"
    assert fit.certificate.strict == ("score",)
    trace = fit.provenance.to_dict()["trace"]
    assert trace["evaluations"] == 1 and trace["iterations"] == 0
    assert trace["attempts"][0]["reason"] == "evaluation_limit"
    assert trace["attempts"][0]["coordinates"] == "compensated"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("adjacent", [False, True])
def test_equal_columns_in_a_row_component_do_not_define_its_chart(reverse, adjacent):
    low = float.fromhex("0x1.d945df4f8ec8ep+1009")
    high = np.nextafter(low, np.inf) if adjacent else low
    m = 2.**60
    # The first component has two distinct parameters even though the two
    # largest columns coincide there. The remaining groups have regular spread.
    design = [(m, m, x, x) for x in (0., 1., 2.) for _ in range(2)]
    design += [(m, -m, 0., 0.)]*2 + [(0., 0., 1., -1.)]*2
    data = pd.DataFrame(design, columns=["a", "b", "c", "d"])
    data["y"] = [low, high]*3 + [1., 2.]*2
    if reverse:
        data = data.iloc[::-1]
    relative = np.expm1(.5*np.log1p((high-low)/low))
    expected = relative/(2+relative)
    near = np.log(low) + 2*np.log1p(relative/2)
    other = 2*np.log((1+np.sqrt(2.))/2)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning)
        fit = pm.fit(
            "y ~ 0 + a + b + c + d", data, omega=.5, tau=2.,
            start=[(near+other)/(2*m), (near-other)/(2*m), other/2, -other/2],
            vcov="HC0", ssc="none",
        )
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    np.testing.assert_array_equal(fit.predict(), fit.predict(data))
    assert fit.lincom("c + d").numeric.inference.std_error == pytest.approx(
        expected, rel=1e-10, abs=0.,
    )
    if not adjacent:
        first = (data.a == m) & (data.b == m)
        np.testing.assert_array_equal(fit.predict(type="residual")[first], np.zeros(6))


def test_resolution_screen_requires_actual_independent_rows():
    visit = np.random.default_rng(6267).permutation(502000)[:32768] % 10
    cells = [(1., 1., x, x) for x in (0., .5, 1.) for _ in range(2)]
    cells += [(1., -1., 0., 0.)]*2 + [(0., 0., .5, -.5)]*2
    design = np.asarray(cells)[visit]
    # The two distinct resolved row vectors cannot span four columns.
    # A long, rounded triangular factor can appear to have rank four.
    outcomes = np.where(visit < 6, 1., 2.)
    zero = np.zeros(len(visit))
    solver = SimpleNamespace(coef=np.zeros(4), raw_prediction=zero)
    problem = NewtonProblem(design, outcomes, np.ones(len(visit)))
    assert _resolution_limited(solver, problem, SimpleNamespace(offset=zero), True)


def test_independent_newton_component_keeps_small_column_curvature():
    low = float.fromhex("0x1.d945df4f8ec8ep+1009")
    high = np.nextafter(low, np.inf)
    tiny = 2.**-600
    data = pd.DataFrame(dict(y=[low, high, 1., 2.], a=[tiny,tiny,1.,1.], b=[1.,1.,0.,0.]))
    rel = np.expm1(.5*np.log1p((high-low)/low))
    expected = np.sqrt(2.)*rel/(2+rel)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning)
        fit = pm.fit(
            "y ~ 0 + a + b", data, omega=.5, tau=2., vcov="HC0", ssc="none",
            start=[2*np.log((1+np.sqrt(2.))/2), np.nextafter(np.log(low), -np.inf)],
        )
    assert fit.success
    assert fit.se().loc["b"] == pytest.approx(expected, rel=1e-10, abs=0.)
    np.testing.assert_array_equal(fit.predict(), fit.predict(data))


def test_large_target_is_scaled_until_after_its_component_influence():
    q = 2.**-600
    matrix = np.array([(.5, .5)]*8 + [(q/2, q/2)]*2 + [(1., -1.)]*2)
    response = np.ones(len(matrix))
    system = JointSystem(response, matrix, variance=PowerVariance(2.))
    beta = np.zeros(2)
    curvature = np.full(len(matrix), 8.)
    score = np.array([0.]*8 + [.5, -.5, .5, -.5])
    rows = RowEvaluation(score, curvature, curvature, np.zeros(len(matrix)))
    evaluation = system.at_point(beta, rows).evaluate(beta)
    basis = log_row_basis(matrix)
    assert basis is not None
    point = RepresentedPoint((Fraction(0), Fraction(0)), basis=basis)
    sample = SimpleNamespace(
        omega=.5, data=SimpleNamespace(design=matrix),
        design=SimpleNamespace(matrix=matrix, scale=np.ones(2)),
    )
    target = np.full((1, 2), 2.**1022)
    influence, zero = _component_influence(
        SimpleNamespace(sample=sample), SimpleNamespace(bread="expected"),
        target, point, evaluation,
    )
    assert zero == ()
    expected = np.array([0.]*8 + [2.**417, -2.**417, 0., 0.])
    np.testing.assert_array_equal(influence[:, 0], expected)
    assert float(influence[:, 0] @ influence[:, 0]) == 2.**835
