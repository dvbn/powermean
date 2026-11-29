import numpy as np
import pytest

from powermean.solve import absorbed_certificate_geometry as geometry
from powermean.solve import absorbed_slope_products as products

pytestmark = pytest.mark.algebra


@pytest.fixture
def native():
    kernel = products._kernel()
    if kernel is None:
        pytest.skip("the installed wheel has no ordered slope symbol")
    return kernel


def test_native_slope_block_keeps_each_ordered_sum_bitwise(native, monkeypatch):
    rng = np.random.default_rng(20261128)
    design = rng.normal(size=(251, 7))
    curvature = rng.normal(size=len(design))
    design[:2] = 0.0
    design[:, 0] = -0.0
    found = native(design, curvature)
    assert found is not None
    assert geometry.original_values()
    with monkeypatch.context() as patch:
        patch.setattr(products, "_kernel", lambda: None)
        expected = np.stack(
            list(geometry._slope_values(design, curvature, design.shape[1]))
        )
    actual = np.stack(list(geometry._slope_values(design, curvature, design.shape[1])))
    for result in (found, actual):
        np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))
    assert geometry.original_values()


_NORMAL_MIN = float.fromhex("0x1.0000000000000p-1022")


@pytest.mark.parametrize(
    ("row", "weights", "message"),
    [
        ([1e154, 1e154], [2.0, 1.0, 0.0, 0.0], "Hessian term: overflow"),
        ([1.0, 0.5], [1e308, 1e308, -1e308, 0.0], "group sum: overflow"),
        ([0.1, 1.0], [_NORMAL_MIN, 0.0, 0.0, 0.0], "curvature product: underflow"),
        ([0.25, 0.1], [_NORMAL_MIN * 8, 0.0, 0.0, 0.0], "Hessian term: underflow"),
    ],
)
def test_ranged_native_slope_uses_the_original_refusal(native, row, weights, message):
    design, curvature = np.tile(row, (len(weights), 1)), np.asarray(weights)
    assert native(design, curvature) is None
    with pytest.raises(FloatingPointError, match=message):
        list(geometry._slope_values(design, curvature, 2))


def test_native_slope_workspace_and_layout_decline(native):
    design = np.ones((9, 4))
    curvature = np.ones(len(design))
    assert native(design, curvature) is None
    assert (
        products.ordered_slope_values(np.asfortranarray(design), curvature, 4) is None
    )
    np.testing.assert_array_equal(
        np.stack(list(geometry._slope_values(design, curvature, 4))),
        np.full((4, 4), 9.0),
    )
