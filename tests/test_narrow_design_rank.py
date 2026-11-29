"""Exact rank and structural leverage for the bounded no-FE minor proof."""

import numpy as np
import pytest

from powermean.inference import leverage


def test_disjoint_narrow_minors_use_only_active_rows(monkeypatch):
    # Independent witnesses at opposite ends of the binary64 scale.
    tiny = np.nextafter(0.0, 1.0)
    huge = 2.0**1000
    design = np.array([[huge, huge], [tiny, 0], [0, huge], [0, tiny], [huge, 0]])
    weights = np.array([0.0, 1.0, 2.0, 1.0, 1.0])

    def unexpected_fallback(*args):
        pytest.fail("two disjoint exact minors establish full rank")

    monkeypatch.setattr(leverage, "_dense_decided", unexpected_fallback)
    result = leverage.exact_full_rank(design, weights, frequency=True)
    assert result.rank == 2
    np.testing.assert_array_equal(result.active, [1, 2, 3, 4])
    np.testing.assert_array_equal(result.unit, [])


@pytest.mark.parametrize("frequency, unit", [(False, [1]), (True, [])])
def test_inconclusive_minor_preserves_structural_units(frequency, unit):
    # The determinant 65537 is nonzero over rationals and vanishes in the prime
    # field. The second row is essential to the design's rank.
    design = np.array([[1, 0], [0, 65537], [3, 0], [2, 0]], dtype=float)
    weights = np.array([1, 2, 1, 1], dtype=float)
    result = leverage.exact_full_rank(design, weights, frequency=frequency)
    assert result.rank == 2
    np.testing.assert_array_equal(result.unit, unit)


def test_inconclusive_minor_does_not_admit_a_rank_deficient_design():
    design = np.array([[1, 1], [2, 2], [-1, -1], [3, 3]], dtype=float)
    with pytest.raises(ValueError, match="rank"):
        leverage.exact_full_rank(design, np.ones(4), frequency=False)
