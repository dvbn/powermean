"""Exact original-Gram controls for the private incidence-tree bound."""

from fractions import Fraction
from math import inf, isqrt, ldexp, nextafter, sqrt

import numpy as np
import pytest

from powermean.fe.admission_incidence import QuotientRank, quotient_rank
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import CancelStructure, cancel_structure
from powermean.fe.geometry_gram import assembled_gram, geometry_gram
from powermean.fe.geometry_sparse import (
    one_block_cross_rounding,
    one_block_gram_rounding,
    one_block_tree_bound,
)
from powermean.fe.retained import centered_design


def _quotient(structure: CancelStructure) -> QuotientRank:
    return quotient_rank(structure, WorkLog())


def _original_columns(
    structure: CancelStructure, kept: tuple[int, ...]
) -> list[list[Fraction]]:
    # Independent dense row-space construction, only on the tiny controls.
    codes = structure.retained_sorted_codes[0]
    groups = structure.sorted_codes
    columns = [[Fraction(int(code == level)) for level in kept] for code in codes]
    for group in range(structure.n_groups):
        rows = np.flatnonzero(groups == group).tolist()
        means = [sum(columns[i][j] for i in rows) / len(rows) for j in range(len(kept))]
        for row in rows:
            columns[row] = [
                value - mean for value, mean in zip(columns[row], means, strict=True)
            ]
    return columns


def _original_gram(
    structure: CancelStructure, kept: tuple[int, ...]
) -> list[list[Fraction]]:
    columns = _original_columns(structure, kept)
    return [
        [sum(row[i] * row[j] for row in columns) for j in range(len(kept))]
        for i in range(len(kept))
    ]


def _assert_shift_positive(gram: list[list[Fraction]], lower: float) -> None:
    # Exact Gaussian Schur elimination verifies G-lower*I positive definite.
    matrix = [row.copy() for row in gram]
    for i, row in enumerate(matrix):
        row[i] -= Fraction(lower)
    for col in range(len(matrix)):
        pivot = matrix[col][col]
        assert pivot > 0
        for i in range(col + 1, len(matrix)):
            for j in range(col + 1, len(matrix)):
                matrix[i][j] -= matrix[i][col] * matrix[col][j] / pivot


@pytest.mark.parametrize("seed", range(8))
def test_tree_bound_is_below_the_exact_original_gram(seed: int) -> None:
    rng = np.random.default_rng(seed)
    # A connected backbone plus groups with repeated and unequally frequent cells.
    groups = np.repeat(np.arange(5), 2).tolist()
    levels = np.column_stack((np.arange(5), np.arange(1, 6))).ravel().tolist()
    for group in range(5, 12):
        size = int(rng.integers(1, 9))
        groups.extend([group] * size)
        levels.extend(rng.integers(0, 6, size=size).tolist())
    structure = cancel_structure(groups, (levels,))
    quotient = _quotient(structure)
    bound = one_block_tree_bound(structure, quotient)
    assert bound is not None
    assert bound.n_components == 1
    assert bound.n_incidence_edges <= structure.n_rows
    assert bound.n_tree_edges == structure.n_groups + 6 - 1
    _assert_shift_positive(
        _original_gram(structure, quotient.kept), bound.retained_min_low
    )


def test_disconnected_components_include_an_annihilated_level() -> None:
    structure = cancel_structure([0, 0, 1, 1, 2, 2], ([0, 1, 2, 3, 4, 4],))
    quotient = _quotient(structure)
    bound = one_block_tree_bound(structure, quotient)
    assert bound is not None
    assert bound.n_components == 3
    assert bound.n_incidence_edges == 5
    assert bound.n_tree_edges == 5
    _assert_shift_positive(
        _original_gram(structure, quotient.kept), bound.retained_min_low
    )


def test_path_has_the_required_quadratic_decay() -> None:
    edges = 4096
    groups = np.repeat(np.arange(edges), 2)
    levels = np.column_stack((np.arange(edges), np.arange(1, edges + 1))).ravel()
    structure = cancel_structure(groups, (levels,))
    bound = one_block_tree_bound(structure, _quotient(structure))
    assert bound is not None
    exact_upper = edges * (edges + 1)
    assert Fraction(bound.retained_min_low) <= Fraction(1, exact_upper)
    assert exact_upper <= bound.inverse_level_row_high <= exact_upper * (1 + 2e-12)
    # An independent exact Rayleigh quotient supplies a spectral upper bound.
    assert Fraction(bound.retained_min_low) < Fraction(3, (edges + 1) * (2 * edges + 1))


@pytest.mark.parametrize("repeat", [1, 7, 31])
def test_conductance_uses_cell_counts_and_original_units(repeat: int) -> None:
    groups = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    levels = np.array([0, 0, 1, 1, 2, 0, 2, 2, 2])
    original = cancel_structure(groups, (levels,))
    repeated = cancel_structure(np.repeat(groups, repeat), (np.repeat(levels, repeat),))
    first = one_block_tree_bound(original, _quotient(original))
    second = one_block_tree_bound(repeated, _quotient(repeated))
    assert first is not None
    assert second is not None
    assert second.retained_min_low == pytest.approx(
        repeat * first.retained_min_low, rel=1e-14
    )
    _assert_shift_positive(
        _original_gram(repeated, _quotient(repeated).kept), second.retained_min_low
    )


@pytest.mark.parametrize("ground", range(3))
def test_bound_follows_the_supplied_reference_chart(ground: int) -> None:
    structure = cancel_structure([0, 0, 1, 1, 1, 2, 2], ([0, 1, 1, 2, 2, 0, 2],))
    quotient = _quotient(structure)
    # The primitive proves only the matrix on these coordinates, not the
    # quotient witness maps. Full geometry admission must authenticate those.
    kept = tuple(i for i in range(3) if i != ground)
    bound = one_block_tree_bound(structure, quotient._replace(kept=kept))
    assert bound is not None
    _assert_shift_positive(_original_gram(structure, kept), bound.retained_min_low)


def test_invalid_or_missing_component_ground_declines() -> None:
    structure = cancel_structure([0, 0, 1, 1], ([0, 1, 1, 2],))
    quotient = _quotient(structure)
    assert one_block_tree_bound(structure, quotient._replace(rank=1, kept=(0,))) is None
    assert (
        one_block_tree_bound(structure, quotient._replace(rank=3, kept=(0, 1, 2)))
        is None
    )
    assert (
        one_block_tree_bound(structure, quotient._replace(rank=2, kept=(0, 0))) is None
    )


def test_empty_or_multiblock_retained_span_declines() -> None:
    constant = cancel_structure([0, 0, 1, 1], ([1, 1, 2, 2],))
    assert one_block_tree_bound(constant, _quotient(constant)) is None
    two = cancel_structure([0, 0, 1, 1], ([0, 1, 0, 1], [0, 0, 1, 1]))
    assert one_block_tree_bound(two, _quotient(two)) is None


def _error_row_norm(actual: np.ndarray, expected: list[list[Fraction]]) -> Fraction:
    return max(
        sum(
            abs(Fraction(float(value)) - exact)
            for value, exact in zip(row, ref, strict=True)
        )
        for row, ref in zip(actual, expected, strict=True)
    )


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 7, 11])
def test_original_floating_gram_errors_are_enclosed_exactly(size: int) -> None:
    structure = _counts_fixture(size)
    design = centered_design(structure, np.empty((structure.n_rows, 0)))
    bound = one_block_gram_rounding(structure)
    assert bound is not None
    expected = _original_gram(structure, tuple(range(structure.block_sizes[0])))
    canonical = geometry_gram(design, max_bytes=32 << 20)[0]
    assembled = assembled_gram(design, max_bytes=32 << 20)
    assert assembled is not None
    assert _error_row_norm(canonical, expected) <= Fraction(bound.canonical_norm_high)
    assert _error_row_norm(assembled[0], expected) <= Fraction(
        bound.assembled_norm_high
    )
    assert bound.max_group_rows == size + 2
    assert bound.max_level_rows == int(
        np.bincount(structure.retained_sorted_codes[0]).max()
    )


def _counts_fixture(size: int) -> CancelStructure:
    rng = np.random.default_rng(9100 + size)
    sizes = [size, size + 1, size + 2]
    groups = np.repeat(np.arange(3), sizes).tolist()
    levels = rng.integers(0, size + 2, size=len(groups)).tolist()
    # Singleton levels make the existing pair assembly eligible without
    # changing the original groups or their non-dyadic centering arithmetic.
    extra = max(0, isqrt(sum(n * n for n in sizes)) + 2 - len(set(levels)))
    groups.extend(range(3, 3 + extra))
    levels.extend(range(size + 2, size + 2 + extra))
    return cancel_structure(groups, (levels,))


def test_rounding_bound_does_not_substitute_independent_block_bounds() -> None:
    structure = cancel_structure([0, 0, 1, 1], ([0, 1, 0, 1], [0, 0, 1, 1]))
    assert one_block_gram_rounding(structure) is None


def _sqrt_high(value: Fraction) -> float:
    if not value:
        return 0.0
    exponent = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    found = ldexp(sqrt(float(value / Fraction(2) ** (2 * exponent))), exponent)
    while Fraction(found) ** 2 < value:
        found = nextafter(found, inf)
    return found


def _fraction_norm_squared(values: list[list[Fraction]]) -> Fraction:
    return sum((value * value for row in values for value in row), Fraction(0))


def _cross_reference(
    structure: CancelStructure, stored: np.ndarray
) -> tuple[list[list[Fraction]], float, float]:
    columns = _original_columns(structure, tuple(range(structure.block_sizes[0])))
    slopes = [[Fraction(float(v)) for v in row] for row in stored]
    means = [[Fraction(0) for _ in row] for row in slopes]
    for group in range(structure.n_groups):
        rows = np.flatnonzero(structure.sorted_codes == group).tolist()
        average = [
            sum(slopes[i][j] for i in rows) / len(rows) for j in range(stored.shape[1])
        ]
        for row in rows:
            means[row] = average
    expected = [
        [
            sum(x[j] * f[a] for x, f in zip(slopes, columns, strict=True))
            for a in range(len(columns[0]))
        ]
        for j in range(stored.shape[1])
    ]
    return (
        expected,
        _sqrt_high(_fraction_norm_squared(slopes)),
        _sqrt_high(_fraction_norm_squared(means)),
    )


def _error_norm_squared(actual: np.ndarray, expected: list[list[Fraction]]) -> Fraction:
    return sum(
        (
            (Fraction(float(value)) - exact) ** 2
            for row, ref in zip(actual, expected, strict=True)
            for value, exact in zip(row, ref, strict=True)
        ),
        Fraction(0),
    )


@pytest.mark.parametrize("size", [2, 3, 5, 7])
@pytest.mark.parametrize("scale", [1.0, 2.0**20, 2.0**-20])
def test_original_cross_block_errors_are_enclosed_exactly(
    size: int, scale: float
) -> None:
    structure = _counts_fixture(size)
    rng = np.random.default_rng(9220 + size)
    raw = rng.normal(size=(structure.n_rows, 3)) * scale
    raw += rng.normal(size=structure.n_groups)[structure.cancel_codes, None] * scale
    design = centered_design(structure, raw)
    rounding = one_block_gram_rounding(structure)
    assert rounding is not None
    expected, x_high, mean_high = _cross_reference(structure, design.centered_slopes)
    bound = one_block_cross_rounding(
        rounding, x_high, mean_high, n_slopes=3, n_levels=structure.block_sizes[0]
    )
    assert bound is not None
    canonical = geometry_gram(design, max_bytes=32 << 20)[0]
    assembled = assembled_gram(design, max_bytes=32 << 20)
    assert assembled is not None
    assert (
        _error_norm_squared(canonical[:3, 3:], expected)
        <= Fraction(bound.canonical_norm_high) ** 2
    )
    assert (
        _error_norm_squared(assembled[0][:3, 3:], expected)
        <= Fraction(bound.assembled_norm_high) ** 2
    )


def test_cross_bound_preserves_exact_zero() -> None:
    rounding = one_block_gram_rounding(_counts_fixture(3))
    assert rounding is not None
    bound = one_block_cross_rounding(rounding, 0.0, 0.0, n_slopes=1, n_levels=1)
    assert bound is not None
    assert bound.canonical_norm_high == 0.0
    assert bound.assembled_norm_high == 0.0


def test_cross_bound_does_not_accept_a_nonfinite_supplied_endpoint() -> None:
    rounding = one_block_gram_rounding(_counts_fixture(3))
    assert rounding is not None
    assert one_block_cross_rounding(rounding, inf, 0.0, n_slopes=1, n_levels=1) is None


@pytest.mark.parametrize(("n_groups", "n_slopes"), [(50, 1), (60, 60)])
def test_canonical_cross_floor_encloses_gradual_underflow(n_groups, n_slopes):
    groups = np.repeat(np.arange(n_groups), 3)
    retained = np.tile([0, 1, 2], n_groups)
    structure = cancel_structure(groups, (retained,))
    raw = np.full((len(groups), n_slopes), 1e-307)
    if n_slopes == 1:
        raw[::3] = np.nextafter(1e-307, np.inf)
    else:
        raw[:] = 0.0
        raw[::3] = 5e-310
    design = centered_design(structure, raw)
    expected, x_high, mean_high = _cross_reference(structure, design.centered_slopes)
    rounding = one_block_gram_rounding(structure)
    assert rounding is not None
    bounds = one_block_cross_rounding(
        rounding,
        x_high,
        mean_high,
        n_slopes=n_slopes,
        n_levels=structure.block_sizes[0],
    )
    assert bounds is not None
    actual = geometry_gram(design, max_bytes=32 << 20)[0][:n_slopes, n_slopes:]
    assert (
        _error_norm_squared(actual, expected)
        <= Fraction(bounds.canonical_norm_high) ** 2
    )
