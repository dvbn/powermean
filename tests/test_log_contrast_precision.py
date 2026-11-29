"""A group contrast retains its standard error across equivalent log-OLS charts."""

from decimal import Decimal, localcontext
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference.vcov import CovarianceWarning


def _group_rows(case):
    group = np.repeat([1., 0.], 8)
    sign = np.tile(np.repeat([-1., 1.], 4), 2)
    lo = float.fromhex("0x1.d945df4f8ec8ep+1009")
    hi = float.fromhex("0x1.d945df4f8ec8fp+1009")
    levels = {
        "stored": (np.repeat([lo, hi, 1., 2.], 4), np.zeros(16)),
        "offset": (np.ones(16), sign*np.where(group, 2.**-55, .5)),
        "genuine_zero": (np.repeat([3., 3., 1., 2.], 4), np.zeros(16)),
        "regular": (np.ones(16), sign*np.where(group, .25, .5)),
    }
    y, offset = levels[case]
    return pd.DataFrame(dict(y=y, a=group, b=1-group, offset=offset,
                             cluster=np.repeat(np.arange(4), 4), nested=np.arange(16)//2))


def _oracle(data, method, weight_type):
    rows = data.loc[data.a == 1.]
    with localcontext() as h:
        h.prec = 84
        y = [Decimal(x).ln()-Decimal(o) for x, o in zip(rows.y, rows.offset, strict=True)]
        weights = [Decimal(int(w)) for w in rows.w]
        total = sum(weights)
        change = [value-y[0] for value in y]
        mean = sum(w*u for w, u in zip(weights, change, strict=True))/total
        u = [w*(v-mean)/total for w, v in zip(weights, change, strict=True)]
        if method in {"cluster", "CGM"}:
            # The nested and intersection sums cancel in the signed CGM.
            groups = {g: Decimal(0) for g in rows.cluster}
            for key, value in zip(rows.cluster, u, strict=True):
                groups[key] += value
            variance = sum(value*value for value in groups.values())
        else:
            divisor = weights if weight_type == "frequency" else [Decimal(1)]*len(weights)
            if method == "HC3":
                u = [value/(1-w/total) for value, w in zip(u, weights, strict=True)]
            variance = sum(value*value/f for value, f in zip(u, divisor, strict=True))
        return float(y[0]+mean), float(variance.sqrt())


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("case", ["stored", "offset", "genuine_zero", "regular"])
@pytest.mark.parametrize("method,weight_type", [
    ("HC0", "frequency"), ("HC3", "analytic"), ("cluster", "analytic"), ("CGM", "analytic"),
])
def test_masked_log_contrast_recovers_the_same_full_inference(case, keep, method, weight_type):
    data = _group_rows(case).assign(w=np.tile([2, 3, 1, 4], 4))
    # Interleave every group and keep duplicate frame-index labels.
    order = np.r_[np.arange(0, 16, 2), np.arange(1, 16, 2)]
    data = data.iloc[order].set_axis(order//2)
    average, reference = _oracle(data, method, weight_type)
    covariance = {
        "HC0": "HC0", "HC3": "HC3", "cluster": {"cluster": "cluster"},
        "CGM": {"cluster": "cluster + nested"},
    }[method]
    for formula, term, gradient in [
        ("y ~ 0 + a + b", "a", [1., 0.]),
        ("y ~ a", "Intercept + a", [1., 1.]),
    ]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=CovarianceWarning,
                                    message=r"^Covariance diagnostics: singular_covariance")
            model = pm.fit(formula, data, offset="offset", weights="w", weight_type=weight_type,
                           omega=0., vcov=covariance, ssc="none", keep_influence=keep)
        assert model.certificate.level == "strict"
        np.testing.assert_array_equal(model.sample.positions, np.arange(len(data)))
        np.testing.assert_array_equal(model.predict(), model.predict(data))
        lin = model.lincom(term)
        estimate_atol = 1e-15 if case == "regular" else 1e-30
        assert lin.estimate == pytest.approx(average, rel=1e-13, abs=estimate_atol)
        assert lin.std_error == pytest.approx(reference, rel=1e-12, abs=0)
        assert model.nlcom(f"2*({term})").std_error == pytest.approx(2*reference, rel=1e-12, abs=0)
        wald = model.wald([gradient], [0.])
        assert wald.covariance[0,0] == pytest.approx(reference**2, rel=1e-12, abs=0)
        if reference:
            assert wald.statistic == pytest.approx((average/reference)**2, rel=1e-12, abs=1e-26)
        else:
            assert np.isnan(wald.statistic)
        if not keep:
            with pytest.raises(pm.SpecificationError, match="discarded"):
                model.influence()


def _constant_group_fit(outcome):
    data = pd.DataFrame(dict(y=[outcome, outcome, 1., 1.], a=[1., 1., 0., 0.],
                             offset=[0., 0., -.5, .5]))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning,
                                message=r"^Covariance diagnostics: singular_covariance")
        return pm.fit("y ~ a", data, omega=0., offset="offset", vcov="HC0", ssc="none",
                      keep_influence=False)


def test_range_refusal_in_projected_covariance_preserves_scalar_output():
    fit = _constant_group_fit(3.)
    target = fit.lincom("1e200 * Intercept")
    assert target.estimate == 0.
    assert np.isnan(target.std_error) and np.isnan(target.p_value)


def test_overflowing_contrast_envelope_keeps_a_representable_variance():
    data = _group_rows("offset").assign(w=np.tile([2, 3, 1, 4], 4))
    _, reference = _oracle(data, "HC0", "frequency")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=CovarianceWarning,
                                message=r"^Covariance diagnostics: singular_covariance")
        fit = pm.fit("y ~ a", data, offset="offset", weights="w", weight_type="frequency",
                     omega=0., vcov="HC0", ssc="none", keep_influence=False)
    found = fit.lincom("(2 ** 520) * (Intercept + a)")
    assert found.std_error == pytest.approx(math.ldexp(reference, 520), rel=1e-12, abs=0.)


@pytest.mark.parametrize("outcome,rhs,outside", [(3., 1.0986122886681098, True), (1., 0., False)])
def test_redundant_wald_row_preserves_the_proved_zero_direction(outcome, rhs, outside):
    fit = _constant_group_fit(outcome)
    rows = [[1., 1.], [1., 0.], [1.1, 0.]]
    for count in (2, 3):
        wald = fit.wald(rows[:count], [rhs, 0., 0.][:count])
        np.testing.assert_array_equal(wald.covariance[0], np.zeros(count))
        assert wald.to_dict()["df_num"] == 1
        if outside:
            assert "outside the covariance range" in wald.metadata["unavailable_reason"]
            assert np.isnan(wald.statistic) and np.isnan(wald.p_value)
        else:
            assert wald.statistic == 0. and wald.p_value == 1.
