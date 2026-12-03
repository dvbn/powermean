"""Original-unit covariance boundaries for ordinary inference."""

import math

import numpy as np
import pandas as pd
import pytest

import powermean as pm


@pytest.mark.parametrize("keep", [False, True])
def test_covariance_uses_scores_before_rounding_the_bread_action(keep):
    unit = 2.0**-1022
    offset = np.array([0.0, -2.0, 2.0, 0.0]) * math.ulp(0.0)
    data = pd.DataFrame({"y": 1.0, "x": unit, "o": offset})

    fit = pm.fit("y ~ 0 + x", data, omega=0, offset="o",
                 vcov="HC0", ssc="none", keep_influence=keep)

    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(4))
    assert fit.vcov().loc["x", "x"] == 2.0**-105
    if keep:
        np.testing.assert_array_equal(
            fit.influence()["x"].to_numpy(), [0.0, 2.0**-53, -(2.0**-53), 0.0],
        )


@pytest.mark.parametrize("increment", [0.0, 2.0**-28])
def test_covariance_rounds_the_reported_subnormal_once(increment):
    residuals = [0.0, 0.0, 0.5, -0.5, increment, -increment, 0.0, 0.0]
    data = pd.DataFrame({"y": 1.0 + np.array(residuals), "x": 2.0**534})

    def fit(**options):
        return pm.fit("y ~ 0 + x", data, omega=1, tau=1, start=[0.0],
                      vcov="HC0", ssc="none", **options)

    if not increment:
        with pytest.raises(FloatingPointError, match="reported covariance"):
            fit(certification="full").vcov()
        with pytest.raises(pm.ConvergenceError, match="reported covariance") as caught:
            fit()
        assert caught.value.identifier == "convergence.inference_failed"
        return

    fitted = fit()
    assert fitted.success
    np.testing.assert_array_equal(fitted.sample.positions, np.arange(8))
    assert fitted.vcov().loc["x", "x"] == math.ulp(0.0)


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("clustered", [False, True])
def test_disjoint_rounded_influences_can_have_nonzero_covariance(keep, clustered):
    tiny = 2.0**-1068
    residual = 2.0**-6
    data = pd.DataFrame({
        "y": np.ones(8),
        "x": np.array([1., 1., 1., 1., 0., 0., 0., 0.]) * 2.0**-128,
        "z": np.array([tiny, tiny, -tiny, -tiny, 1., 1., 1., 1.]) * 2.0**-4,
        "o": -np.array([residual, -residual, 0, 0, residual, -residual, 0, 0]),
        "g": np.arange(8),
    })
    request = {"cluster": "g"} if clustered else "HC0"
    fit = pm.fit("y ~ 0 + x + z", data, omega=0, offset="o",
                 vcov=request, ssc="none", keep_influence=keep)

    assert fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(8))
    assert fit.vcov().loc["x", "z"] == 2.0**-951
    if keep:
        if clustered:
            assert fit.vcov("HC0").loc["x", "z"] == 2.0**-951
        rows = fit.influence()
        assert rows["x"].to_numpy() @ rows["z"].to_numpy() == 2.0**-951


def test_cancellation_of_normal_score_products_can_hide_covariance():
    from fractions import Fraction

    from powermean.inference.covariance_range import recover_hc
    from powermean.model.order_scale import OrderScale

    eps, small = 2.0**-52, 2.0**-980
    scores = np.array([
        [-small, small * (1 - eps)], [small, -small * (1 - eps)],
        [-(1 + eps), 1], [1 + eps, -1], [1, -2], [-1, 2],
    ])
    action = np.array([[2., 1.], [1., 1 + eps]])
    rows = scores @ action.T
    gram = rows.T @ rows
    order = OrderScale(0.0, np.full(2, 2.0**-500))

    covariance = recover_hc(
        rows, gram, frequencies=None, multipliers=None, order=order,
        score_map=(scores, action),
    )
    expected = float(2 * (1 + Fraction(eps)) * Fraction(eps)**2 * Fraction(2.0**-480)**2)
    assert covariance is not None
    assert covariance.reported(order)[1, 0] == expected == 2.0**-1063


def test_covariance_reporter_transforms_before_rounding():
    from powermean.inference.contributions import Influence
    from powermean.inference.convention import reported_covariance, robust_covariance
    from powermean.systems.joint import SamplingUnits

    tiny = 2.0**-600
    rows = np.array([[1., 0.], [-1., 0.], [0., tiny], [0., -tiny]])
    influence = Influence(
        np.zeros(2), -np.eye(2), np.eye(2), rows, np.ones(4),
        SamplingUnits(np.arange(4), np.empty(0, np.intp), 4), False, 4,
    )
    with pytest.warns(UserWarning, match="singular_covariance"):
        covariance = robust_covariance(influence)
    transform = np.array([[1., 1.], [1., -1.], [1., 0.]])
    result = reported_covariance(covariance, transform)

    np.testing.assert_array_equal(result.covariance, np.full((3, 3), 8 / 3))
    np.testing.assert_array_equal(result.standard_errors, np.full(3, math.sqrt(8 / 3)))


def test_normal_mapped_residual_can_disappear_before_sandwiching():
    from powermean.inference.vcov import ordinary_cluster_covariance, ordinary_hc_covariance
    from powermean.model.order_scale import OrderScale

    eps, tiny = 2.0**-52, 2.0**-880
    score_pairs = np.array([[tiny * (1 - eps), -tiny], [1., -(1 + eps)], [-2., 1.]])
    scores = np.stack((score_pairs, -score_pairs), axis=1).reshape(-1, 2)
    action = np.array([[1. + eps, 1.], [1., 2.]])
    # Explicit storage of products exercises a backend without fused contraction.
    rows = np.sum(scores[:, None, :] * action[None, :, :], axis=2)
    assert not np.any((rows[:, 0] != 0) & (rows[:, 1] != 0))
    order = OrderScale(0.0, np.full(2, 2.0**-500))
    options = {"order": order, "score_map": (scores, action)}
    expected = (1 + eps) * 2.0**-863

    hc = ordinary_hc_covariance(rows, **options)
    cluster = ordinary_cluster_covariance(rows, np.arange(len(rows)), **options)
    for covariance in (hc, cluster):
        assert covariance.exact is not None
        assert covariance.exact.reported(order)[1, 0] == expected


def test_disjoint_score_support_keeps_native_hc_and_cluster_contractions():
    from powermean.inference.vcov import ordinary_cluster_covariance, ordinary_hc_covariance

    tiny = 2.0**-972
    scores = np.array([[1., 0.], [-1., 0.], [tiny, 0.], [-tiny, 0.],
                       [0., 1.], [0., -1.], [0., 0.], [0., 0.]])
    action = np.eye(2) / 4
    rows = scores @ action.T
    options = {"score_map": (scores, action)}

    hc = ordinary_hc_covariance(rows, **options)
    cluster = ordinary_cluster_covariance(rows, np.arange(len(rows)), **options)
    for covariance in (hc, cluster):
        assert covariance.exact is None
        np.testing.assert_array_equal(covariance.covariance, np.eye(2) / 8)


@pytest.mark.parametrize("exponent", [-1074, -900])
def test_replay_retains_small_terms_hidden_inside_normal_mapped_dots(exponent):
    from powermean.inference.vcov import ordinary_cluster_covariance, ordinary_hc_covariance
    from powermean.model.order_scale import OrderScale

    tiny = 2.0**exponent
    scores = np.array([[1., tiny], [-1., -tiny], [1., -1.], [-1., 1.]])
    action = np.array([[1., .5], [.5, 1.5]])
    rows = scores @ action.T
    np.testing.assert_array_equal(rows.T @ rows, np.eye(2) * 2.5)
    order = OrderScale(0.0, np.full(2, 2.0**-500))
    options = {"order": order, "score_map": (scores, action)}
    expected = 3.5 * 2.0**(exponent + 1000)

    hc = ordinary_hc_covariance(rows, **options)
    cluster = ordinary_cluster_covariance(rows, np.arange(len(rows)), **options)
    for covariance in (hc, cluster):
        assert covariance.exact is not None
        assert covariance.exact.reported(order)[1, 0] == expected


@pytest.mark.parametrize(
    "rows, sizes, subset",
    [
        (120, (3, 5, 4), (2, 0, 1)),                 # Dense key space with missing tuples
        (120, (17, 31, 11), (0, 2, 1)),              # Sparse, packed key space
        (1024, (1024,) * 7, tuple(range(7))),         # Product exceeds native index range
    ],
)
def test_cluster_intersection_keeps_lexicographic_labels(rows, sizes, subset):
    from powermean.inference.vcov import _subset_groups

    rng = np.random.default_rng(42073)
    codes = np.column_stack([
        rng.permutation(np.arange(rows, dtype=np.intp) % size) for size in sizes
    ])
    labels = [tuple(int(code) for code in row) for row in codes[:, subset]]
    ordered = {label: i for i, label in enumerate(sorted(set(labels)))}
    inverse, groups = _subset_groups(codes, sizes, subset)

    assert groups == len(ordered)
    np.testing.assert_array_equal(inverse, [ordered[label] for label in labels])
