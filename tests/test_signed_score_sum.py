"""Regression controls for cancellation in the ordinary signed-power score."""

import numpy as np
import pytest

from powermean.systems import joint


@pytest.fixture(params=("numpy", "native"))
def moment(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(joint, "_native_product_limbs", lambda: None)
    elif joint._native_product_limbs() is None:
        pytest.skip("optional compiled projection is not installed")

    def evaluate(design, weights, score):
        return joint._weighted_moment(design, weights, score, compensated=True)

    return evaluate


def test_accurate_moment_preserves_a_small_component_in_both_orders(moment):
    design = np.array([[1., 1.], [1., 0.], [1., 1.]])
    weights = np.array([2., .5, 2.])
    residual = np.array([2.**53, 2., -(2.**53)])
    for order in ([0, 1, 2], [2, 1, 0]):
        np.testing.assert_array_equal(
            moment(design[order], weights[order], residual[order]),
            [1., 0.],
        )


def test_accurate_moment_preserves_a_finite_sum_after_partial_overflow(moment):
    extreme = float.fromhex("0x1p+1023")
    design, weights = np.ones((3, 1)), np.ones(3)
    score = np.array([extreme, extreme, -extreme])
    np.testing.assert_array_equal(moment(design, weights, score), [extreme])
    with pytest.raises(FloatingPointError, match="not representable"):
        moment(design, weights, abs(score))


def test_accurate_moment_preserves_the_smallest_subnormal_across_exponents(moment):
    small = float.fromhex("0x1p-1074")
    big = float.fromhex("0x1.fffffffffffffp+1023")
    design, weights = np.ones((5, 1)), np.ones(5)
    score = np.array([big, 2.**100, small, -big, -(2.**100)])
    np.testing.assert_array_equal(moment(design, weights, score), [small])
