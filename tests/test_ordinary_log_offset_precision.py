"""Retain observable variation when log outcomes nearly equal a supplied offset."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ulp

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.effects.targets import ReportingContext, ReportingPoint
from powermean.inference.coefficient_combinations import joint_estimate
from powermean.inference.ssc import ReferenceDistribution
from powermean.inference.vcov import CovarianceWarning


@pytest.mark.parametrize("level", [-700.0, 700.0])
@pytest.mark.parametrize("slopes", [2, 4, 6])
def test_weighted_log_offset_covariance_at_the_recorded_outcomes(level, slopes):
    rows = np.arange(67)
    primes = (7, 11, 13, 17, 19, 23)
    matrix = np.column_stack([
        ((2*j + 3)*rows + rows**2) % prime - prime//2
        for j, prime in enumerate(primes[:slopes])
    ])
    names = [f"x{j}" for j in range(slopes)]
    data = pd.DataFrame(matrix, columns=names, index=rows//2)
    data["w"], data["g"], data["o"] = rows%4, (rows*13)%9, level
    # Form the small multiplicative variation before rounding to the stored outcome.
    b = np.array([(-1)**j * (j+1) * 2.0**-48 for j in range(slopes)])
    with localcontext() as context:
        context.prec = 80
        large = Decimal.from_float(level)
        data["y"] = [
            float((large + Decimal.from_float(eta)).exp()) if i%23 else 0.0
            for i, eta in enumerate(matrix@b + (rows*11%17 - 8)*2.0**-51)
        ]
        active = np.flatnonzero((data.y.to_numpy()>0) & (data.w.to_numpy()>0))
        y = data.y.to_numpy()[active]
        z = np.array([float(Decimal.from_float(v).ln()-large) for v in y])
    x, w, g = matrix[active], data.w.to_numpy()[active], data.g.to_numpy()[active]
    # Frequency replication provides a separate QR and cluster-aggregation route.
    xr, zr = np.repeat(x,w,axis=0), np.repeat(z,w)
    q, r = np.linalg.qr(xr,mode="reduced")
    beta = np.linalg.solve(r,q.T@zr)
    actions = np.linalg.solve(r,q.T).T * (zr-xr@beta)[:,None]
    groups = np.repeat(g,w)
    totals = np.array([actions[groups==label].sum(axis=0) for label in np.unique(groups)])
    fit = pm.fit("y ~ 0 + " + " + ".join(names), data, omega=0, positive_only=True,
                 offset="o", weights="w", weight_type="frequency", vcov={"cluster":"g"},
                 ssc="none")
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, active)
    np.testing.assert_allclose(fit.coef(), beta, rtol=1e-12, atol=0)
    for found, expected in [(fit.vcov(),totals.T@totals),(fit.vcov("HC0"),actions.T@actions)]:
        gap = np.max(np.abs(found.to_numpy()-expected))
        assert gap < 1e-12 * np.max(np.abs(expected))
    np.testing.assert_allclose(fit.se(), np.linalg.norm(totals,axis=0),rtol=1e-12,atol=0)
    error = z - x@beta
    assert max(abs(fit.predict(type="residual").to_numpy()-error)) < 1e-12*max(abs(error))
    with localcontext() as context:
        context.prec = 80
        b = [Decimal.from_float(value) for value in fit.coef()]
        means = [float((large+sum(Decimal(int(v))*coef for v,coef in zip(row,b,strict=True))).exp()) for row in x]
    fitted = fit.predict()
    assert fitted.index.equals(data.index.take(active))
    assert np.max(abs(fitted-means) / np.spacing(means)) <= 2
    np.testing.assert_array_equal(fitted, fit.predict(data.iloc[active]))


def test_common_outcome_different_offsets_preserve_hc0():
    # A log error common to all rows cancels from the intercept residual.
    # Applying its correction to just the second pair inflated HC0 by 15%.
    first, second = map(float.fromhex, ("0x1.7fffffa000000p+0", "0x1.7fffffa000002p+0"))
    data = pd.DataFrame({"y": float.fromhex("0x1.1ed3fe64fc541p+2"),
                         "o": [first, first, second, second]})
    fit = pm.fit("y ~ 1", data, omega=0, offset="o", vcov="HC0", ssc="none")
    assert fit.success
    np.testing.assert_allclose(fit.se().iloc[0], (second-first)/4, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(fit.sample.positions, np.arange(4))


def test_compensated_prediction_rounds_once_at_float_limits():
    from powermean.model.log_affine import fitted_means

    minimum = np.nextafter(0., 1.)
    for shift, rows, expected in [
        ("0x1p+11", ["-0x1.5d244354b4c14p+11", "-0x1.df5d427c07a91p-43"], minimum),
        ("-0x1.73c30b431398bp+9", ["-0x1.169f0e012a018p-45"], 3*minimum),
        ("0x1.62e42fefa39efp+9", ["0x1.aac9e3b39803fp-46"], np.finfo(float).max),
    ]:
        x = np.array([list(map(float.fromhex, rows))])
        value = fitted_means(x, np.array([float.fromhex(shift)]), np.ones(x.shape[1]))
        assert value[0] == expected
    for shift in [-746., 711.]:
        with pytest.raises(FloatingPointError):
            fitted_means(np.ones((1,1)), np.array([shift]), np.zeros(1))


@pytest.mark.parametrize("positive_only", [False, True])
@pytest.mark.parametrize("keep_influence", [False, True])
@pytest.mark.parametrize("full", [False, True], ids=["default", "full"])
def test_split_intercept_residual_and_reported_contrasts(
    positive_only, keep_influence, full
):
    from scipy.stats import norm

    a, b = map(float.fromhex, ("0x1.e85f5e7040cfep-5", "0x1.e85f5e7040d06p-5"))
    data = pd.DataFrame({"y": [1.75] * 4, "o": [a, a, b, b]})
    with localcontext() as context:
        context.prec = 90
        mean = Decimal.from_float(1.75).ln() - (Decimal(a) + Decimal(b)) / 2
        difference = mean - Decimal("0.5")
        transformed = float(difference.exp() - 1)
        error = (b - a) / 4
        half = Decimal.from_float(float(norm.ppf(0.975)) * error)
        interval = (float(mean - half), float(mean + half))
    policy = {"certification": "full"} if full else {}
    fit = pm.fit("y ~ 1", data, omega=0, vcov="HC0", offset="o", ssc="none",
                 positive_only=positive_only, keep_influence=keep_influence, **policy)
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(4))
    trace = fit.provenance.to_dict()["linear"]
    assert trace["coordinates"] == "scaled displacement from the anchor"
    if full:
        # The initial rounded solve may see a zero or a one-ulp error depending
        # on the native log and least-squares arithmetic.
        initial_se, = trace["initial_reported_standard_errors"]
        assert 0 <= initial_se <= ulp(float(mean))
    else:
        assert fit.provenance.status == "converged"
        assert fit.certificate is None
        assert "initial_reported_standard_errors" not in trace
    assert trace["reported_remainder"][0] == pytest.approx(float(difference), rel=1e-13, abs=0)
    assert fit.coef().iloc[0] == float(mean)
    assert fit.se().iloc[0] == pytest.approx(error, rel=1e-13, abs=0)
    np.testing.assert_array_equal(fit.confint().iloc[0], interval)
    assert fit.lincom("Intercept").interval == interval
    assert fit.nlcom("Intercept").interval == interval
    for actual in (fit.lincom("Intercept - 0.5").estimate, fit.wald([[1]], [0.5]).difference[0]):
        assert actual == pytest.approx(float(difference), rel=1e-13, abs=0)
    assert fit.nlcom("exp(Intercept - 0.5) - 1").estimate == pytest.approx(
        transformed, rel=1e-13, abs=0
    )
    residual = np.array([2 * error, 2 * error, -2 * error, -2 * error])
    np.testing.assert_allclose(fit.predict(type="residual"), residual, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(fit.predict(), fit.predict(data))
    if keep_influence:
        np.testing.assert_allclose(fit.influence().iloc[:, 0], residual / 4, rtol=1e-13, atol=0)
        assert fit.vcov("HC1").iloc[0, 0] == pytest.approx(error**2 * 4 / 3, rel=1e-13, abs=0)


def test_wald_checks_the_actual_offset_discrepancy_in_a_zero_variance_direction():
    group = np.repeat([1., 0.], 4)
    scale = 2.**200
    data = pd.DataFrame(dict(x=3*group, b=1-group, y=[1, 1, 1, 1, 1, 2, 1, 2], o=-scale*group))
    with pytest.warns(CovarianceWarning, match="singular_covariance"):
        fit = pm.fit("y ~ 0 + x + b", data, omega=0., offset="o", vcov="HC0", ssc="none")
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    rounded = float(Fraction(scale) / 3)
    target = fit.wald([[1., 0.], [0., 1.]], [rounded, 0.])
    assert target.difference[0] == float(Fraction(scale)/3-Fraction(rounded))
    assert np.isnan(target.statistic) and np.isnan(target.p_value)
    assert "outside the covariance range" in target.metadata["unavailable_reason"]
    compatible = fit.wald([[3., 0.], [0., 1.]], [scale, 0.])
    assert compatible.statistic == pytest.approx(4., rel=1e-14)
    assert compatible.metadata["df_num"] == target.metadata["df_num"] == 1


def test_compensated_wald_tests_each_null_projection_on_its_own_scale():
    point = (Fraction(2.**-60), Fraction(2.**60))
    context = ReportingContext(
        ("a", "b"), tuple(map(float, point)), ((0., 0.), (0., 1.)),
        ReferenceDistribution("normal", None), 0., ReportingPoint("verified"), exact_beta=point,
    )
    r = ((1., 0.), (0., 1.))
    q = (0., 0.)
    assert joint_estimate(context, r, q).status == "degenerate"
    assert joint_estimate(context, r, (2.**-60, 0.)).status == "ok"
    uncertain = replace(context, beta_radius=(2*point[0], Fraction(0)))
    assert joint_estimate(uncertain, r, q).status == "ok"
    correlated = replace(context, covariance=((1., 1.), (1., 1.)))
    assert joint_estimate(correlated, r, q).status == "degenerate"
    common = replace(correlated, beta=(1., 1.), exact_beta=(Fraction(1), Fraction(1)))
    assert joint_estimate(common, r, q).status == "ok"


@pytest.mark.parametrize("positive_only", [False, True])
def test_exact_third_with_a_scaled_column(positive_only):
    from powermean.errors import SpecificationError
    from powermean.inference.vcov import CovarianceWarning

    data = pd.DataFrame({"y": [1., 1., 1.], "x": [0., 3., 0.], "o": [0., -1., 0.]})
    with pytest.warns(CovarianceWarning, match="zero_covariance"):
        fit = pm.fit("y ~ 0+x", data, omega=0, offset="o", vcov="HC0", ssc="none",
                     positive_only=positive_only)
    assert fit.success
    assert fit.coef().iloc[0] == 1/3
    assert fit.se().iloc[0] == 0.
    assert fit.lincom("3*x - 1").estimate == 0.
    assert fit.nlcom("3*x - 1").estimate == 0.
    with pytest.raises(SpecificationError):
        fit.nlcom("x + 0 / (3 * (1 / 3) - 1)")
    np.testing.assert_array_equal(fit.predict(), data.y)
    np.testing.assert_array_equal(fit.predict(type="residual"), np.zeros(3))


@pytest.mark.parametrize("positive_only", [False, True])
def test_multislope_exact_and_one_ulp_hc0(positive_only):
    import itertools
    from powermean.inference.vcov import CovarianceWarning

    # The log of each unperturbed response level and the offset are in span(X).
    # Duplicating the factorial design lets one recorded observation change
    # without any change in rank or in the set of fitted covariate patterns.
    groups = np.array(list(itertools.product((0, 1), repeat=4)) * 2)
    x = np.column_stack((np.ones(len(groups)), groups * [3, 5, 7, 11]))
    data = pd.DataFrame(x[:, 1:], columns=list("abcd"))
    data["o"] = 1/16 + (groups[:, 1] - 2*groups[:, 2] + groups[:, 3])/256
    y = np.where(groups[:, 0] == 0, 1.75, 3.)
    data["y"] = y.copy()
    options = dict(omega=0, offset="o", vcov="HC0", ssc="none", positive_only=positive_only)
    with pytest.warns(CovarianceWarning, match="zero_covariance"):
        exact = pm.fit("y~a+b+c+d", data, **options)
    assert exact.success
    np.testing.assert_array_equal(exact.vcov(), np.zeros((5, 5)))
    np.testing.assert_array_equal(exact.predict(), y)
    np.testing.assert_array_equal(exact.sample.positions, np.arange(len(data)))

    data.loc[16, "y"] = np.nextafter(y[16], np.inf)
    fit = pm.fit("y~a+b+c+d", data, **options)
    # An independent QR on log(y / original_y) removes the known affine part.
    z = np.log1p((data.y.to_numpy() - y)/y)
    q, r = np.linalg.qr(x, mode="reduced")
    h = np.linalg.solve(r, q.T)
    residual = z - x @ (h @ z)
    scores = h * residual
    cov = scores @ scores.T
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    np.testing.assert_allclose(fit.predict(type="residual"), residual, rtol=2e-13, atol=1e-33)
    assert np.max(abs(fit.vcov().to_numpy() - cov)) < 1e-13 * np.max(abs(cov))
    np.testing.assert_allclose(fit.se(), np.sqrt(np.diag(cov)), rtol=1e-13, atol=0)


@pytest.mark.parametrize("base", [2., 3., 1.75])
def test_exact_geometric_responses_and_exponential_domain(base):
    from powermean.errors import SpecificationError
    from powermean.inference.vcov import CovarianceWarning

    x = np.array([0., 1., 2., 3., 0., 1.])
    data = pd.DataFrame({"x": x, "y": base**x})
    with pytest.warns(CovarianceWarning, match="zero_covariance"):
        fit = pm.fit("y~0+x", data, omega=0, positive_only=True, vcov="HC0", ssc="none")
    assert fit.success
    assert fit.se().iloc[0] == 0.
    np.testing.assert_array_equal(fit.predict(), data.y)
    with pytest.raises(SpecificationError):
        fit.nlcom(f"x + 0/(exp(x) - {base})")


def test_nonlinear_gradient_preserves_representable_chain_rule():
    a, b = map(float.fromhex, ("0x1.e85f5e7040cfep-5", "0x1.e85f5e7040d06p-5"))
    data = pd.DataFrame({"y": [1.75] * 4, "o": [a, a, b, b]})
    fit = pm.fit("y~1", data, omega=0, offset="o", vcov="HC0", ssc="none")
    answer = fit.nlcom("(1e-320 * Intercept) ** 0.01")
    with localcontext() as ctx:
        ctx.prec = 90
        intercept = Decimal.from_float(1.75).ln() - (Decimal(a) + Decimal(b)) / 2
        exponent = Decimal.from_float(0.01)
        value = (Decimal.from_float(1e-320) * intercept)**exponent
        derivative = exponent * value / intercept
    assert answer.estimate == pytest.approx(float(value), rel=1e-15)
    assert answer.gradient[0] == pytest.approx(float(derivative), rel=1e-15)


def test_repeated_log_residual_is_bound_to_original_rows_and_displacement(monkeypatch):
    from powermean.model.log_affine import LogDisplacement

    y = np.array([1., 2., 3.])
    chart = LogDisplacement(y, np.zeros(3), np.ones((3, 1)), np.zeros(1), np.ones(1))
    calls = []
    evaluate = LogDisplacement._original_residual

    def counted(self, displacement):
        calls.append(displacement.copy())
        return evaluate(self, displacement)

    monkeypatch.setattr(LogDisplacement, "_original_residual", counted)
    displacement = np.zeros(1)
    first = chart.residual(displacement)
    y[:] = 5.
    same = chart.residual(displacement.copy())
    np.testing.assert_allclose(same, np.log([1., 2., 3.]))
    assert same is not first and np.shares_memory(same, first)
    assert not same.flags.writeable and len(calls) == 1

    displacement[0] = .5
    np.testing.assert_allclose(chart.residual(displacement), same - .5)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="match the anchor"):
        chart.residual(displacement.reshape(1, 1))


def test_large_affine_offset_preserves_the_original_reported_slope():
    x = np.repeat([-1., 0., 1.], 2)
    y = 1. + (16*x + np.tile([-4., 4.], 3))*2.**-52
    data = pd.DataFrame({"x":3*x, "y":y, "o":-x*2.**800})
    fit = pm.fit("y~x", data, omega=0, offset="o", vcov="HC0", ssc="none")
    with localcontext() as ctx:
        ctx.prec = 80
        dx = tuple(map(Decimal, x))
        log_y = tuple(Decimal(v).ln() for v in y)
        center = sum(log_y) / len(y)
        slope = sum(a*b for a,b in zip(dx,log_y,strict=True)) / 4
        index = [center + v*slope for v in dx]
        se = sum((v*(a-b))**2 for v,a,b in zip(dx,log_y,index,strict=True)).sqrt() / 12
    assert fit.success
    assert fit.lincom(f"3*x-{2**800}").estimate == pytest.approx(float(slope), rel=1e-13, abs=0)
    assert fit.se().loc["x"] == pytest.approx(float(se), rel=1e-13, abs=0)
    assert fit.wald([[0.,3.]],[2.**800]).statistic == pytest.approx(64.)
    np.testing.assert_array_equal(fit.sample.positions,np.arange(len(y)))
    np.testing.assert_array_equal(fit.predict(data),[float(v.exp()) for v in index])


def test_column_scaling_does_not_turn_an_offset_reference_into_an_exact_fit():
    from powermean.model.log_affine import LogDisplacement

    x = np.array([0.,2.**1022,5*2.**-55,0.])
    o = np.array([0.,-2.**1022,-2.**-52,0.])
    chart = LogDisplacement(
        np.ones(4), o, np.column_stack((np.ones(4),x)), np.zeros(2),
        np.array([1.,2.**1022]), remove_offset=True,
    )
    assert chart.origin_scope == "reference"
    np.testing.assert_array_equal(chart.residual(np.zeros(2)),[0.,0.,3*2.**-55,0.])


def test_a_common_log_level_preserves_an_offset_below_its_coefficient_spacing():
    gap = 2.**-120
    data = pd.DataFrame({"y":2., "o":[0.,0.,gap,gap]})
    fit = pm.fit("y~1", data, omega=0, offset="o", vcov="HC0", ssc="none")
    assert fit.success
    assert fit.se().iloc[0] == gap / 4
    assert fit.nlcom("exp(Intercept)-2").estimate == -gap


def test_stored_exposure_keeps_a_one_step_outcome_difference():
    exposure = np.array([1.75,3.,17.,81.,.75,1.,.1,.3])
    y = exposure.copy()
    y[0] = np.nextafter(y[0],np.inf)
    data = pd.DataFrame({"y":y,"e":exposure})
    fit = pm.fit("y~1", data, omega=0, exposure="e", vcov="HC0", ssc="none")
    with localcontext() as ctx:
        ctx.prec = 80
        difference = (Decimal(float(y[0]))/Decimal(float(exposure[0]))).ln()
        target = [difference]+[Decimal(0)]*7
        center = difference/8
        error = [v-center for v in target]
        se = sum(v*v for v in error).sqrt()/8
        expected = [float(Decimal(float(e))*center.exp()) for e in exposure]
    assert fit.success
    assert fit.se().iloc[0] == pytest.approx(float(se), rel=1e-13, abs=0)
    np.testing.assert_allclose(fit.predict(type="residual"),np.array(error,dtype=float),rtol=1e-13,atol=0.)
    np.testing.assert_array_equal(fit.predict(),expected)
    np.testing.assert_array_equal(fit.predict(data),expected)


@pytest.mark.parametrize("sign",[-1,1])
def test_log_exposure_ratio_outside_double_range_preserves_fitted_units(sign):
    from powermean.inference.vcov import CovarianceWarning

    scale = np.array([1.,1.25,1.5,1.75,1.875])
    data = pd.DataFrame({"y":np.ldexp(scale,700*sign),"e":np.ldexp(scale,-700*sign)})
    with pytest.warns(CovarianceWarning,match="zero_covariance"):
        fit = pm.fit("y~1",data,omega=0,exposure="e",vcov="HC0",ssc="none")
    assert fit.success
    assert fit.se().iloc[0] == 0.
    np.testing.assert_array_equal(fit.predict(),data.y)
    np.testing.assert_array_equal(fit.predict(data),data.y)


@pytest.mark.parametrize("spread", [0.0, 2.0**-40, 2.0**-22])
def test_recorded_log_fit_recovers_the_full_weighted_cluster_sandwich(spread):
    rows = np.arange(80)
    x, z, offset = np.sin(rows), np.cos(rows / 3), .03*np.cos(rows / 7)
    y = np.exp(.41 - .26*x + .11*z + offset) * np.exp(spread*np.sin(rows/2))
    y[::13] = 0
    data = pd.DataFrame(dict(y=y, x=x, z=z, o=offset, w=rows%3, g=rows%7), index=rows//2)
    fit = pm.fit("y~x+z", data, omega=0, positive_only=True, offset="o", weights="w",
                 weight_type="frequency", vcov={"cluster": "g"}, ssc="none")
    active = np.flatnonzero((y > 0) & (rows % 3 > 0))
    design = np.column_stack((np.ones(len(rows)), x, z))[active]
    with localcontext() as ctx:
        ctx.prec = 80
        anchor = tuple(map(Decimal.from_float, (.41, -.26, .11)))
        target = np.asarray([
            float(Decimal.from_float(y[i]).ln() - Decimal.from_float(offset[i])
                  - sum(Decimal(v)*a for v, a in zip(row, anchor, strict=True)))
            for row, i in zip(design, active, strict=True)
        ])
    copies = (rows % 3)[active]
    xr, yr = np.repeat(design, copies, axis=0), np.repeat(target, copies)
    q, r = np.linalg.qr(xr, mode="reduced")
    residual = yr - xr @ np.linalg.solve(r, q.T @ yr)
    actions = np.linalg.solve(r, q.T).T * residual[:, None]
    groups = np.repeat((rows % 7)[active], copies)
    totals = np.array([actions[groups == g].sum(axis=0) for g in np.unique(groups)])
    expected = totals.T @ totals
    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, active)
    # The regular-spread case uses the ordinary arithmetic. The near-zero
    # cases preserve the recorded-outcome residual during refinement.
    tolerance = 1e-8 if spread == 2.0**-22 else 1e-12
    assert np.max(abs(fit.vcov().to_numpy() - expected)) < tolerance*np.max(abs(expected))
    np.testing.assert_allclose(fit.se(), np.sqrt(np.diag(expected)), rtol=tolerance, atol=0)
    hc = actions.T @ actions
    assert np.max(abs(fit.vcov("HC0").to_numpy() - hc)) < tolerance*np.max(abs(hc))
