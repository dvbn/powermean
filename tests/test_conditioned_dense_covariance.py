"""Independent row influences on nearly collinear weighted group equations."""

from contextlib import nullcontext
from fractions import Fraction
from math import fsum

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.model.variance import PowerVariance
from powermean.systems.joint import JointSystem


def _panel(exponent):
    z = np.array([.5, 1., 1.5] * 3 + [.25, 1., 1.75] * 4)
    group = np.array([0.] * 9 + [1.] * 12)
    weight = np.where(group == 0, 1., float(2**exponent))
    pair = np.r_[np.arange(9) % 4, np.tile([0, 1, 2], 4)]
    frame = pd.DataFrame({"z": z, "t": group, "w": weight, "pair": pair})
    # The two group means are exactly 1. The within-group weight is common.
    # Transform the two group log-mean influences to intercept and difference.
    score = np.where(group == 0, (z - 1.) / 9., (z - 1.) / 12.)
    influence = np.column_stack([score * (group == 0), score * (2.*group - 1.)])
    return frame, influence


@pytest.mark.parametrize("tau,omega,bread", [
    (1., 1., "expected"), (.7, 1., "observed"), (2.1, .5, "observed"),
])
def test_conditioned_named_covariance_matches_group_equations(tau, omega, bread):
    data, influence = _panel(40)
    data["y"] = data.z ** (1./omega)
    reference = influence.T @ influence / omega**2
    with pytest.warns(pm.CoverageWarning) if tau == .7 else nullcontext():
        fit = pm.fit("y ~ t", data, weights="w", omega=omega, tau=tau,
                     start=np.zeros(2), certification="full", vcov="HC0", bread=bread, ssc="none")
    assert fit.provenance.certified
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    np.testing.assert_allclose(fit.predict(), 1., rtol=0, atol=1e-11)
    np.testing.assert_allclose(fit.vcov(), reference, rtol=1e-8, atol=0)
    np.testing.assert_allclose(fit.influence(), influence/omega, rtol=0, atol=3e-9)


@pytest.mark.parametrize("weight_type", ["analytic", "frequency"])
def test_conditioned_robust_and_cluster_use_the_same_influences(weight_type):
    data, influence = _panel(40)
    scale = np.sqrt(data.w.to_numpy())[:, None] if weight_type == "frequency" else 1.
    replicated = influence / scale
    reference = replicated.T @ replicated
    opts = dict(certification="full", weights="w", weight_type=weight_type, omega=1., tau=1., start=np.zeros(2))
    robust = pm.fit("z ~ t", data, **opts, vcov="robust", ssc="none")
    np.testing.assert_allclose(robust.vcov(), reference, rtol=1e-8, atol=0)
    np.testing.assert_allclose(robust.vcov("HC0", ssc="none"), reference, rtol=1e-8, atol=0)
    np.testing.assert_allclose(robust.influence(), influence, rtol=0, atol=3e-9)
    total = np.zeros((4,2))
    np.add.at(total, data.pair, influence)
    cluster = pm.fit("z ~ t", data, **opts, cluster="pair", ssc="none")
    np.testing.assert_allclose(cluster.vcov(), total.T @ total, rtol=1e-8, atol=0)


def test_conditioned_covariance_keeps_the_outer_rank_refusal():
    data, _ = _panel(42)
    result = pm.fit("z ~ t", data, weights="w", start=np.zeros(2), certification="full", vcov="HC0",
                    bread="expected", tau=1., on_failure="return")
    assert result.provenance.status == "singular_system"


@pytest.mark.parametrize("covariance", ["HC0", "robust"])
def test_conditioned_covariance_preserves_admitted_signed_cancellation(covariance):
    pattern = np.array([[1.], [-1.], [2.], [-2.]])
    design = np.kron(np.eye(2), pattern)
    weight = np.repeat([1., 2.**28], 4)
    y = np.tile(np.repeat([11. - 2.**-35, 1.], 2), 2)
    frame = pd.DataFrame({"y": y, "l": design[:, 0], "r": design[:, 1], "w": weight})
    # Independent disjoint equations at the zero root. Sum the computed row
    # curvatures exactly enough to avoid dependence on small libm differences.
    point = JointSystem(y, design, weights=weight, variance=PowerVariance(.5)).evaluate(np.zeros(2))
    diagonal = [fsum(weight * point.curvature * column**2) for column in design.T]
    influence = (weight * point.residual)[:, None] * design / diagonal
    with pytest.warns(pm.CoverageWarning):
        fitted = pm.fit("y ~ 0 + l + r", frame, weights="w", start=np.zeros(2),
                        tau=.5, vcov=covariance, ssc="none")
    assert fitted.success
    assert fitted.certificate is None
    np.testing.assert_array_equal(fitted.sample.positions, np.arange(len(frame)))
    np.testing.assert_array_equal(fitted.predict(), np.ones(len(frame)))
    np.testing.assert_allclose(fitted.influence(), influence, rtol=1e-12, atol=0)
    np.testing.assert_allclose(fitted.vcov(), influence.T @ influence, rtol=1e-12, atol=0)


def test_conditioned_covariance_ignores_curvature_on_zero_design_row():
    t = 1. - 2.**-20
    design = [[1., 1.], [-1., -1.], [1., t], [-1., -t], [t, 1.], [-t, -1.], [0., 0.]]
    y = [3.5, 3.5, 1., 1., 1.75, 1.75, 1.]
    # At eta=0, the score is (y-1)X and curvature is (3-y)/2. The last row
    # contributes zero to the bread and meat, whatever its outcome.
    rows = [(Fraction(x), Fraction(z), Fraction(value)) for (x, z), value in zip(design, y)]
    a = sum(x*x*(3-value)/2 for x, _, value in rows)
    b = sum(x*z*(3-value)/2 for x, z, value in rows)
    c = sum(z*z*(3-value)/2 for _, z, value in rows)
    determinant = a*c - b*b
    influence = np.array([[(value-1)*(c*x-b*z)/determinant, (value-1)*(a*z-b*x)/determinant]
                          for x,z,value in rows], dtype=float)
    for outcome in (1., 3. + 2.**28):
        data = pd.DataFrame(design, columns=["x", "z"]).assign(y=[*y[:-1], outcome])
        with pytest.warns(pm.CoverageWarning):
            fitted = pm.fit("y ~ 0 + x + z", data, start=np.zeros(2), tau=.5,
                            vcov="HC0", ssc="none")
        assert fitted.success
        assert fitted.certificate is None
        np.testing.assert_array_equal(fitted.sample.positions, np.arange(len(data)))
        np.testing.assert_array_equal(fitted.predict(), np.ones(len(data)))
        np.testing.assert_allclose(fitted.vcov(), influence.T @ influence, rtol=1e-8, atol=0)
