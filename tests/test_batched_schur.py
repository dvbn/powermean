"""Column-batched direct Schur producer and its routing allowance (WS-1)."""

import threading
from fractions import Fraction
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.solve import absorbed_certificate
from powermean.solve import absorbed_certificate_block as certificate_block
from powermean.solve import absorbed_certificate_sparse as certificate_sparse
from powermean.solve import absorbed_dense_factor as dense_factor
from powermean.solve.absorbed_certificate_block import (
    BlockFactor,
    _dense_remainder,
    _parts,
    _remainder,
    block_factorized,
    factor_bytes,
)
from powermean.solve.absorbed_certificate_factor import (
    Calls,
    factor_record,
    factorized,
    sparse,
)
from powermean.solve.absorbed_certificate_geometry import (
    equilibration,
    scaled_curvature,
    scaled_ordinary,
)
from powermean.solve.absorbed_certificate_sparse import whitened_score
from powermean.solve.absorbed_dense_factor import (
    DENSE_WORKSPACE_BYTES,
    SCHUR_WORKSPACE_BYTES,
    DenseLU,
    _dense_buffer,
    batched_schur_workspace_bytes,
    schur_workspace_bytes,
)
from powermean.solve.compact_assembly import CompactEntries
from powermean.solve.compact_matrix import CompactMatrix

pytestmark = pytest.mark.algebra


@pytest.fixture(params=["predicted", "dense"])
def producer(request, monkeypatch):
    """Both reduced producers of the padded witnesses (m = r = 2048).

    Their remainder is diagonal, so the fill-aware choice (schur_fill) takes the
    sparse factor; "dense" withholds the prediction, which leaves the batched
    dense producer that these witnesses were first written against.
    """
    if request.param == "dense":
        monkeypatch.setattr(certificate_block, "predicted_fill", lambda *_a: None)
    return request.param


def _assert_producer(factor, producer):
    # Below the prediction's size floor both arms take the same producer.
    if isinstance(factor, BlockFactor) and factor.remaining.size >= 512:
        assert isinstance(factor.reduced, DenseLU) == (producer == "dense")


# The allowance under which PR #40 was argued, before the owner ruling of
# 27 November 2026 made the value an internal routing choice.
SCHUR_320M = 320 * 2**20

TINY = 2.0**-1074


def _bits(values):
    return np.ascontiguousarray(values).view(np.uint64)


def _unbatched(parts):
    """The P77 producer before WS-1: one full sparse product."""
    product = parts.left @ parts.right
    dense = np.asarray(parts.remainder.toarray(order="F"), dtype=np.float64)
    with np.errstate(all="ignore"):
        dense -= np.asarray(product.toarray(order="F"), dtype=np.float64)
    dense[dense == 0] = 0.0
    return dense


def _system(seed, *, eliminated=180, remaining=90, symmetric=False, spd=True):
    """A raw compact joint matrix with a diagonal categorical block."""
    rng = np.random.default_rng(seed)
    size = eliminated + remaining
    block = (2, eliminated + 2)
    kept = np.r_[0, 1, np.arange(block[1], size)]
    entries = CompactEntries(size, block)
    index = np.arange(size)
    diagonal = rng.uniform(1.0, 2.0, size)
    if not spd:
        # A small remainder diagonal leaves an indefinite curvature Schur.
        diagonal[kept] = 1e-3
    entries.add(index, index, diagonal)
    row = np.repeat(np.arange(*block), 6)
    column = np.concatenate(
        [rng.choice(kept, size=6, replace=False) for _ in range(eliminated)]
    )
    left = rng.uniform(-0.3, 0.3, row.size)
    right = left.copy() if symmetric else rng.uniform(-0.3, 0.3, row.size)
    # Exact zeros, signed values and subnormal couplings.
    left[::17], right[::19] = 0.0, -0.0
    left[5::23], right[7::29] = TINY, -3 * TINY
    entries.add(row, column, left)
    entries.add(column, row, right)
    tail = rng.choice(kept, size=(remaining, 2))
    off = tail[:, 0] != tail[:, 1]
    pairs = np.unique(np.sort(tail[off], axis=1), axis=0)
    values = rng.uniform(-0.05, 0.05, pairs.shape[0])
    entries.add(pairs[:, 0], pairs[:, 1], values)
    entries.add(pairs[:, 1], pairs[:, 0], values if symmetric else -values)
    return entries.finish(), block


def _explicit(matrix):
    full = matrix.materialize() if isinstance(matrix, CompactMatrix) else matrix
    dense = np.zeros(full.shape)
    dense[full.indices, full.columns] = full.data
    return dense


@pytest.mark.parametrize("width", [1, 3, 7, 64, 89, 90, 128, 500])
def test_column_batches_reproduce_the_full_product_bitwise(width):
    raw, block = _system(3)
    ordinary = scaled_ordinary(raw, equilibration(raw))
    parts = _parts(ordinary, block, ordinary=True, allowance=SCHUR_WORKSPACE_BYTES)
    assert parts is not None
    assert parts.dense_workspace > 0
    found = _dense_remainder(parts, width=width)
    expected = _unbatched(parts)
    assert found.flags.f_contiguous
    assert found.flags.owndata
    np.testing.assert_array_equal(_bits(found), _bits(expected))
    # The sparse route scatters the same values.
    reference = _dense_buffer(_remainder(parts, "ordinary"))
    np.testing.assert_array_equal(_bits(found), _bits(reference))


def test_column_batches_keep_signed_and_subnormal_products_bitwise():
    rng = np.random.default_rng(11)
    left = sparse.random_array((40, 70), density=0.3, rng=rng, format="csc")
    right = sparse.random_array((70, 40), density=0.3, rng=rng, format="csc")
    left.data[:] = rng.choice([TINY, -TINY, 0.5, -0.0, 3.0, -1e-300], left.nnz)
    right.data[:] = rng.choice([TINY, 1e-10, -2.0, 0.0, 1e300], right.nnz)
    remainder = sparse.random_array((40, 40), density=0.2, rng=rng, format="csc")
    remainder.data[:] = rng.choice([-0.0, TINY, 1.0], remainder.nnz)

    class _Fake:
        pass

    parts = _Fake()
    parts.left, parts.right, parts.remainder = left, right, remainder
    expected = _unbatched(parts)
    for width in (1, 2, 5, 13, 40, 41):
        found = _dense_remainder(parts, width=width)
        np.testing.assert_array_equal(_bits(found), _bits(expected))
        assert not np.signbit(found[found == 0]).any()


def test_symmetric_panels_match_the_sparse_curvature_mirror_bitwise():
    raw, block = _system(5, symmetric=True)
    curvature = scaled_curvature(raw, equilibration(raw))
    parts = _parts(curvature, block, curvature=True, allowance=SCHUR_WORKSPACE_BYTES)
    assert parts is not None
    assert parts.dense_workspace > 0
    reference = _dense_buffer(_remainder(parts, "curvature"))
    for width in (1, 4, 37, 128):
        found = _dense_remainder(parts, symmetric=True, width=width)
        np.testing.assert_array_equal(_bits(found), _bits(found.T))
        np.testing.assert_array_equal(_bits(found), _bits(reference))


@pytest.mark.parametrize("allowance", [SCHUR_WORKSPACE_BYTES, 1])
def test_ordinary_allowance_selects_the_producer_and_keeps_both_actions(allowance):
    raw, block = _system(7)
    ordinary = scaled_ordinary(raw, equilibration(raw))
    record, factor = block_factorized(ordinary, "ordinary", block, allowance=allowance)
    assert factor is not None, record.reason
    assert record.call is not None
    if allowance == 1:
        # The stored-entry rule declines this remainder: the full sparse LU.
        assert "dense_workspace_allowance" not in record.call
    else:
        assert record.call["dense_workspace_allowance"] == SCHUR_WORKSPACE_BYTES
        assert record.call["schur_column_batch_size"] == 128
        assert 0 < record.call["dense_workspace_bytes"] <= SCHUR_WORKSPACE_BYTES
        assert "dense_lu" in record.call
    explicit = _explicit(ordinary)
    target = np.random.default_rng(1).normal(size=(explicit.shape[0], 3))
    np.testing.assert_allclose(explicit @ factor.solve(target), target, atol=1e-11)
    np.testing.assert_allclose(
        explicit.T @ factor.solve(target, trans="T"), target, atol=1e-11
    )


@pytest.mark.parametrize("compact", [True, False])
def test_transpose_only_allowance_selects_the_producer_and_guards_forward_solves(
    compact,
):
    raw, block = _system(7)
    scaled = scaled_ordinary(raw, equilibration(raw))
    m = block[1] - block[0]
    n = scaled.shape[0]
    if compact:
        ordinary = scaled
        couplings = scaled.raw.left.nnz + scaled.raw.right.nnz
        batch = certificate_block._panel_entries(
            scaled.raw.right.pointers.view(), n - m
        )
        entries = scaled.raw.nnz
    else:
        ordinary = scaled.materialize()
        entries = ordinary.data.size
        couplings, batch = entries - m, None
    sizes = (n, n - m, entries, couplings)
    usual = batched_schur_workspace_bytes(*sizes, compact=compact, batch_entries=batch)
    transpose = batched_schur_workspace_bytes(
        *sizes, compact=compact, batch_entries=batch, transpose_only=True
    )
    assert transpose < usual

    record, narrow = block_factorized(
        ordinary, "ordinary", block, allowance=transpose, transpose_only=True
    )
    _, sparse_at_cap = block_factorized(
        ordinary, "ordinary", block, allowance=transpose
    )
    _, generous = block_factorized(ordinary, "ordinary", block, allowance=usual)
    assert isinstance(narrow, BlockFactor)
    assert not isinstance(sparse_at_cap, BlockFactor)
    assert isinstance(generous, BlockFactor)
    assert record.call is not None
    assert record.call["transpose_only"] is True
    assert record.call["dense_workspace_bytes"] == transpose
    target = np.random.default_rng(3).normal(size=(n, 2))
    with pytest.raises(ValueError, match="only transposed solves"):
        narrow.solve(target, trans="N")
    np.testing.assert_array_equal(
        _bits(narrow.solve(target, trans="T")), _bits(generous.solve(target, trans="T"))
    )


def test_transpose_workspace_keeps_the_remainder_indices_and_the_existing_cap():
    # A large remainder can own more entries than either coupling.
    n, r, e, c = 100, 70, 1000, 10
    m = n - r
    fixed = 40 * e + 16 * m + 56 * r + 48
    refinement = 8 * r * r + 8 * (e - c) + 8 * (n + 1) + 160 * e + 96 * n
    assert (
        batched_schur_workspace_bytes(n, r, e, c, compact=True, transpose_only=True)
        == fixed + refinement
    )

    # Seven-slope observed live owners in the measured expected-bread call.
    sizes = (54_206, 4_477, 3_800_772, 2_684_904)
    options = {"compact": True, "batch_entries": 375_086, "live": 308_763_456}
    found = batched_schur_workspace_bytes(*sizes, transpose_only=True, **options)
    usual = batched_schur_workspace_bytes(*sizes, **options)
    assert found <= SCHUR_WORKSPACE_BYTES < usual


def test_compact_ordinary_workspace_converts_one_partition(monkeypatch):
    raw, block = _system(7)
    ordinary = scaled_ordinary(raw, equilibration(raw))
    parts = ordinary.raw
    n, r = ordinary.shape[0], parts.remainder.shape[0]
    couplings = parts.left.nnz + parts.right.nnz
    largest = max(parts.left.nnz, parts.right.nnz, parts.remainder.nnz)
    sizes = (n, r, parts.nnz, couplings)
    bound = batched_schur_workspace_bytes(
        *sizes, compact=True, largest_partition_entries=largest
    )
    assert bound < batched_schur_workspace_bytes(*sizes, compact=True)

    record, factor = block_factorized(
        ordinary, "ordinary", block, allowance=bound, certificate_workspace=True
    )
    _, below = block_factorized(
        ordinary, "ordinary", block, allowance=bound - 1, certificate_workspace=True
    )
    _, newton = block_factorized(ordinary, "ordinary", block, allowance=bound)
    assert isinstance(factor, BlockFactor)
    assert not isinstance(below, BlockFactor)
    assert not isinstance(newton, BlockFactor)
    assert record.call["dense_workspace_bytes"] == bound
    rhs = np.random.default_rng(38).normal(size=n)
    operator = _explicit(ordinary)
    for matrix, trans in [(operator, "N"), (operator.T, "T")]:
        np.testing.assert_allclose(
            factor.solve(rhs, trans=trans),
            np.linalg.solve(matrix, rhs),
            rtol=1e-12,
            atol=5e-15,
        )

    monkeypatch.setattr(certificate_block, "_CSC_ARRAY", object())
    _, foreign = block_factorized(
        ordinary, "ordinary", block, allowance=bound, certificate_workspace=True
    )
    assert not isinstance(foreign, BlockFactor)


def test_compact_normal_workspace_counts_a_large_remainder_and_live_siblings():
    n, r, e, c = 100, 70, 1000, 10
    largest, live = 960, 13_000
    fixed = 40 * e + 16 * (n - r) + 56 * r + 48 + live
    refinement = 8 * r * r + 24 * largest + 16 * (n + 1) + 160 * e + 96 * n
    assert (
        batched_schur_workspace_bytes(
            n, r, e, c, compact=True, largest_partition_entries=largest, live=live
        )
        == fixed + refinement
    )


def test_wide_certificate_factors_fit_the_existing_allowance():
    # The measured seven-slope expected-bread geometry, including the exact
    # live siblings during each separate final certificate factor.
    sizes = (54_206, 4_477, 3_800_772, 2_684_904)
    batch = 375_086
    normal = batched_schur_workspace_bytes(
        *sizes,
        compact=True,
        batch_entries=batch,
        live=307_860_344,
        largest_partition_entries=1_342_452,
    )
    curvature = batched_schur_workspace_bytes(
        *sizes, compact=True, batch_entries=batch, live=246_578_504, symmetric=True
    )
    assert normal == 670_061_576 <= SCHUR_WORKSPACE_BYTES
    assert curvature == 665_987_240 <= SCHUR_WORKSPACE_BYTES


def test_compact_final_factor_uses_its_accounted_workspace_by_default(monkeypatch):
    raw, block = _system(7)
    ordinary = scaled_ordinary(raw, equilibration(raw))
    parts = _parts(ordinary, block, ordinary=True, allowance=SCHUR_WORKSPACE_BYTES)
    assert parts is not None
    required = parts.dense_workspace
    former_limit = required // 2
    assert 0 < former_limit < required
    monkeypatch.setattr(certificate_block, "SCHUR_WORKSPACE_BYTES", former_limit)
    record, factor = block_factorized(ordinary, "ordinary", block, allowance=None)
    assert isinstance(factor, BlockFactor)
    assert record.call["dense_workspace_bytes"] == required
    assert record.call["dense_workspace_allowance"] == required

    _, explicit = block_factorized(ordinary, "ordinary", block, allowance=required - 1)
    _, full_csc = block_factorized(
        ordinary.materialize(), "ordinary", block, allowance=None
    )
    assert not isinstance(explicit, BlockFactor)
    assert not isinstance(full_csc, BlockFactor)


def test_default_compact_dense_allocation_failure_uses_the_sparse_factor(monkeypatch):
    raw, block = _system(7)
    ordinary = scaled_ordinary(raw, equilibration(raw))
    reference, expected = block_factorized(ordinary, "ordinary", block, allowance=0)

    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(certificate_block, "_dense_remainder", fail)
    record, factor = block_factorized(ordinary, "ordinary", block, allowance=None)
    assert record.status == reference.status == "factored"
    assert not isinstance(factor, BlockFactor)
    assert factor is not None
    assert expected is not None
    rhs = np.random.default_rng(42).normal(size=ordinary.shape[0])
    np.testing.assert_array_equal(factor.solve(rhs), expected.solve(rhs))


def _scores(curvature, block, allowance):
    scaled = np.random.default_rng(2).normal(size=curvature.shape[0])
    return whitened_score(curvature, scaled, Calls(), block, allowance=allowance)


def test_curvature_workspace_uses_the_paired_sizes_and_preserves_the_full_csc_bound():
    raw, block = _system(9, symmetric=True)
    curvature = scaled_curvature(raw, equilibration(raw))
    n, r = curvature.shape[0], raw.raw.remainder.shape[0]
    paired = curvature.parts
    couplings = paired.left.nnz + paired.right.nnz
    assert couplings > raw.raw.left.nnz + raw.raw.right.nnz
    batch = certificate_block._panel_entries(paired.right.pointers.view(), r)
    bound = batched_schur_workspace_bytes(
        n,
        r,
        max(raw.nnz, paired.nnz),
        couplings,
        compact=True,
        batch_entries=batch,
        symmetric=True,
    )

    record, score = _scores(curvature, block, bound)
    below, below_score = _scores(curvature, block, bound - 1)
    explicit, explicit_score = _scores(curvature.materialize(), block, bound)
    merit, _ = block_factorized(curvature, "merit", block, allowance=bound)
    assert record.call["dense_workspace_bytes"] == bound
    assert "dense_cholesky" not in (below.call or {})
    assert "dense_cholesky" not in (explicit.call or {})
    assert "dense_cholesky" not in (merit.call or {})
    np.testing.assert_allclose([below_score, explicit_score], score, rtol=1e-12)


def test_dense_curvature_whitening_matches_the_sparse_reference():
    raw, block = _system(9, symmetric=True)
    curvature = scaled_curvature(raw, equilibration(raw))
    r = raw.raw.remainder.shape[0]
    assert r * r > curvature.nnz
    record, score = _scores(curvature, block, SCHUR_WORKSPACE_BYTES)
    curvature._release_working()
    sparse_record, sparse_score = _scores(curvature, block, 0)
    assert record.status == sparse_record.status == "factored"
    assert record.call is not None
    assert sparse_record.call is not None
    assert "dense_cholesky" in record.call
    assert record.call["dense_workspace_allowance"] == SCHUR_WORKSPACE_BYTES
    assert "dense_cholesky" not in sparse_record.call
    assert np.isfinite(score)
    np.testing.assert_allclose(score, sparse_score, rtol=1e-12)
    explicit = _explicit(curvature)
    vector = np.random.default_rng(2).normal(size=explicit.shape[0])
    np.testing.assert_allclose(
        score**2, vector @ np.linalg.solve(explicit, vector), rtol=1e-10
    )
    assert record.diagonal is not None
    assert (record.diagonal > 0).all()


def test_dense_curvature_keeps_the_nonpositive_verdict():
    raw, block = _system(13, symmetric=True, spd=False)
    curvature = scaled_curvature(raw, equilibration(raw))
    assert np.linalg.eigvalsh(_explicit(curvature)).min() < 0
    record, score = _scores(curvature, block, SCHUR_WORKSPACE_BYTES)
    curvature._release_working()
    sparse_record, sparse_score = _scores(curvature, block, 0)
    assert np.isnan(score)
    assert np.isnan(sparse_score)
    assert record.status == sparse_record.status == "failed"
    assert "not positive definite" in record.reason
    assert "not positive definite" in sparse_record.reason


def test_a_nonpositive_eliminated_curvature_diagonal_keeps_the_original_route():
    raw, block = _system(17, symmetric=True)
    curvature = scaled_curvature(raw, equilibration(raw))
    full = curvature.materialize()
    data = full.data.copy()
    start = block[0]
    data[(full.indices == start) & (full.columns == start)] *= -1
    flipped = type(full)(full.shape, full.indptr, full.indices, data)
    assert (
        _parts(flipped, block, curvature=True, allowance=SCHUR_WORKSPACE_BYTES) is None
    )


def test_the_batched_bound_admits_the_pm021_remainder_without_the_product_spike():
    # PM-021 first-Newton ordinary block system (66,260 coordinates).
    n, r, entries, couplings = 66_260, 3_510, 2_695_992, 2_632_000
    previous = schur_workspace_bytes(n, r, entries, couplings, compact=True)
    batched = batched_schur_workspace_bytes(n, r, entries, couplings, compact=True)
    assert previous > SCHUR_320M
    assert DENSE_WORKSPACE_BYTES < batched <= SCHUR_WORKSPACE_BYTES
    # At least one full worst-case product CSC is no longer charged.
    assert previous - batched > 16 * r * r
    wide = batched_schur_workspace_bytes(
        66_260, 4_500, entries, couplings, compact=True, batch_entries=40_000
    )
    assert wide <= SCHUR_WORKSPACE_BYTES
    assert batched_schur_workspace_bytes(
        n, r, entries, couplings, compact=True
    ) < batched_schur_workspace_bytes(
        n, r, entries, couplings, compact=False, symmetric=True
    )


def test_the_p77_bound_and_allowance_are_unchanged():
    assert DENSE_WORKSPACE_BYTES == 128 * 2**20
    # Owner ruling of 27 November 2026: an internal routing value (was 320 MiB).
    assert SCHUR_WORKSPACE_BYTES == 640 * 2**20
    assert schur_workspace_bytes(1000, 100, 5000, 4000, compact=True) == (
        40 * 5000
        + 16 * 900
        + 56 * 100
        + 48
        + max(
            16 * 5000 + 16 * 1001,
            2 * (16 * 100 * 100 + 8 * 101) + 8 * 4000 + 8 * 1002 + 16 * 100,
            16 * 100 * 100 + 8 * 101 + 16 * 100 * 100,
            9 * 100 * 100 + 48 * 1000 + 128 * 100,
        )
    )


# Codex review of PR #40 (discussion_r4715436430) and of PR #41
# (discussion_r4715423549): unpivoted elimination of a signed diagonal block.


def _core_system(core, eliminated, remaining, size, block):
    """A 2 x 2 core coupling one eliminated and one remaining coordinate.

    ``core`` is ordered (eliminated, remaining); every other coordinate is an
    independent identity coordinate.
    """
    entries = CompactEntries(size, block)
    index = np.arange(size)
    diagonal = np.ones(size)
    diagonal[eliminated] = core[0][0]
    diagonal[remaining] = core[1][1]
    entries.add(index, index, diagonal)
    entries.add(np.array([remaining]), np.array([eliminated]), np.array([core[1][0]]))
    entries.add(np.array([eliminated]), np.array([remaining]), np.array([core[0][1]]))
    return entries.finish()


def _ordinary_solves(matrix, block, rhs):
    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert factor is not None, record.reason
    return record, factor, {t: factor.solve(rhs, trans=t) for t in ("N", "T")}


def _assert_full_lu(record, factor):
    # The fully pivoted sparse LU of the base, not the reduced block route.
    assert not isinstance(factor, BlockFactor)
    assert record.call is None or record.call.get("factorization") != "diagonal_schur"


@pytest.mark.parametrize(("size", "block"), [(2, (0, 1)), (4096, (0, 2048))])
def test_a_tiny_signed_eliminated_pivot_keeps_the_fully_pivoted_lu(size, block):
    # Codex witness: core [[2^-54, 1], [1, 1]], eliminate the first coordinate,
    # b = [1, 0]; padded with identity to m = r = 2048 (e = 4098, two couplings).
    eliminated, remaining = 0, block[1]
    matrix = _core_system(
        [[2.0**-54, 1.0], [1.0, 1.0]], eliminated, remaining, size, block
    )
    if size == 4096:
        assert matrix.nnz == 4098
        # Before PR #40 the compact ledger declined the direct producer and
        # r^2 > e kept the full LU; the batched ledger admits it.
        assert schur_workspace_bytes(4096, 2048, 4098, 2, compact=True) == 134_627_504
        assert (
            batched_schur_workspace_bytes(
                4096, 2048, 4098, 2, compact=True, batch_entries=1
            )
            == 40_487_104
        )
    rhs = np.zeros(size)
    rhs[eliminated] = 1.0
    explicit = _explicit(matrix)
    record, factor, solves = _ordinary_solves(matrix, block, rhs)
    # Full SuperLU returns [-1, 1] to binary64 precision; the unpivoted block
    # route returned [0, 1] for both the N and the T action.
    found = np.stack([solves[t][[eliminated, remaining]] for t in ("N", "T")])
    np.testing.assert_allclose(
        found, [[-1.0, 1.0], [-1.0, 1.0]], rtol=4 * 2.0**-53, atol=0
    )
    for trans, operator in (("N", explicit), ("T", explicit.T)):
        np.testing.assert_allclose(
            operator @ solves[trans], rhs, rtol=0, atol=4 * 2.0**-53
        )
    _assert_full_lu(record, factor)


@pytest.mark.parametrize(("size", "block"), [(2, (1, 2)), (258, (1, 130))])
def test_a_bounded_multiplier_with_large_schur_growth_keeps_the_full_lu(size, block):
    # Codex witness on #41: equilibrated symmetric A = [[2^-29, 1], [1, -2^-25]],
    # eliminate block (1, 2), b = (-2^-27, -2); multiplier only 2^25, inverse-norm
    # rcond 0.9999999403953579 on both routes. Also padded to dimension 258.
    eliminated, remaining = 1, 0
    matrix = _core_system(
        [[-(2.0**-25), 1.0], [1.0, 2.0**-29]], eliminated, remaining, size, block
    )
    rhs = np.zeros(size)
    rhs[remaining], rhs[eliminated] = -(2.0**-27), -2.0
    explicit = _explicit(matrix)
    record, factor, solves = _ordinary_solves(matrix, block, rhs)
    # Full pivoted SuperLU: the FE component is -2^-28 for both actions; the
    # block route gave zero for N and T, a residual of 2^-28.
    found = np.stack([solves[t][[eliminated, remaining]] for t in ("N", "T")])
    np.testing.assert_allclose(
        found, [[-(2.0**-28), -2.0], [-(2.0**-28), -2.0]], rtol=4 * 2.0**-53, atol=0
    )
    for trans, operator in (("N", explicit), ("T", explicit.T)):
        np.testing.assert_allclose(
            operator @ solves[trans], rhs, rtol=0, atol=4 * 2.0**-53
        )
    _assert_full_lu(record, factor)


def test_a_large_multiplier_without_schur_growth_keeps_the_reduced_route():
    # SPD with a tiny eliminated pivot: multiplier 2^30, yet C^2/d = 1 <= G, so
    # the unpivoted elimination is backward stable and stays reduced.
    size, block = 2, (1, 2)
    matrix = _core_system([[2.0**-60, 2.0**-30], [2.0**-30, 2.0]], 1, 0, size, block)
    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor), record.reason
    explicit = _explicit(matrix)
    rhs = np.array([1.0, 1.0])
    for trans in ("N", "T"):
        found = factor.solve(rhs, trans=trans)
        operator = explicit if trans == "N" else explicit.T
        residual = np.abs(operator @ found - rhs).max()
        scale = np.abs(explicit).max() * np.abs(found).max()
        assert residual <= 8 * 2.0**-53 * scale


def test_dense_whitening_of_an_out_of_range_rhs_keeps_the_infinite_score():
    # Codex review of PR #40 (discussion_r4715436438): SPD [[1, .75], [.75, 1]]
    # plus I2, eliminate coordinate 0, finite scaled RHS [1.2e308, -1.2e308, 0, 0].
    # r^2 = 9 > nnz = 6, so the base used the full sparse curvature factor and
    # returned a factored record with score inf; the dense branch raised.
    size, block = 4, (0, 1)
    entries = CompactEntries(size, block)
    index = np.arange(size)
    entries.add(index, index, np.ones(size))
    entries.add(np.array([1, 0]), np.array([0, 1]), np.array([0.75, 0.75]))
    raw = entries.finish()
    curvature = scaled_curvature(raw, equilibration(raw))
    assert curvature.nnz == 6
    scaled = np.array([1.2e308, -1.2e308, 0.0, 0.0])
    calls = Calls()
    record, score = whitened_score(
        curvature, scaled, calls, block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert record.call is not None
    assert "dense_cholesky" in record.call
    curvature._release_working()
    sparse_calls = Calls()
    sparse_record, sparse_score = whitened_score(
        curvature, scaled, sparse_calls, block, allowance=0
    )
    assert sparse_record.call is not None
    assert "dense_cholesky" not in sparse_record.call
    assert record.status == sparse_record.status == "factored"
    assert score == sparse_score == np.inf
    # One counted whitening action on either route.
    assert calls.actions()["triangular"] == sparse_calls.actions()["triangular"] == 1


@pytest.mark.parametrize(
    "counts",
    [
        [40_000, 0] * 14,
        [0, 4_097, 0, 300_000, 121, 0, 30_001, 931, 0],
        [0, 0, 0],
    ],
)
def test_refinement_chunks_bound_the_entries_and_cover_whole_rows(counts):
    pointers = np.r_[0, np.cumsum(counts, dtype=np.intp)]
    chunks = certificate_block._chunks(pointers)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(counts)
    assert all(left[1] == right[0] for left, right in pairwise(chunks))
    for first, stop in chunks:
        entries = pointers[stop] - pointers[first]
        assert first < stop
        if entries > dense_factor.REFINE_CHUNK:
            assert stop == first + 1
        elif stop < len(counts):
            assert entries + counts[stop] > dense_factor.REFINE_CHUNK


# Codex review of PR #40 (discussion_r4715436433): sibling owners of the ledger.


def test_the_certificate_ordinary_ledger_debits_live_curvature_partitions():
    # Codex sizing example, ledger arithmetic only: m = r = 5500, c = 753500
    # entries per coupling, e = 1518000, largest batch 137 * 128 entries.
    m = r = 5500
    c, e = 753_500, 1_518_000
    sizes = (m + r, r, e, 2 * c)
    batch = 137 * 128
    without = batched_schur_workspace_bytes(*sizes, compact=True, batch_entries=batch)
    # The reviewer's 334,598,048 B: fixed storage plus the factor peak, before
    # the refinement peak (round 2) was added to the ordinary ledger.
    n = m + r
    factor_peak = 40 * e + 16 * m + 56 * r + 48 + 9 * r * r + 48 * n + 128 * r
    assert factor_peak == 334_598_048 <= SCHUR_320M
    assert without == 338_857_816 >= factor_peak
    raw = 16 * (e - m)  # raw values and row indices
    ordinary = 8 * (e - m)  # ordinary-scaled values on the shared raw pattern
    divided_left = 8 * c  # _compact_parts' divided left coupling
    dense = 9 * r * r  # the dense buffer and its finite mask at the LU
    curvature = 16 * (e - m)  # scored curvature values on their own pattern
    live = raw + ordinary + curvature + divided_left + dense
    # Before pointers, scales and permutations the live owners exceed the
    # former 320 MiB allowance.
    assert live == 338_778_000 > SCHUR_320M > factor_peak
    # The certificate keeps the scored curvature partitions (root history
    # admission binds them), so its ordinary ledger debits their bytes.
    found = batched_schur_workspace_bytes(
        *sizes, compact=True, batch_entries=batch, live=curvature
    )
    assert found == without + curvature
    assert found >= live
    # Above the former 320 MiB allowance; within the routing allowance.
    assert SCHUR_320M < found <= SCHUR_WORKSPACE_BYTES


def test_the_routing_allowance_covers_targets_with_every_live_sibling():
    # PM-021 metadata (66,260 coordinates, 2,695,992 entries, 2,632,000
    # couplings) at the documented range of remainders up to r = 4500.
    m, e, couplings, batch = 62_750, 2_695_992, 2_632_000, 40_000
    c = couplings // 2
    for r in (3_510, 4_020, 4_500):
        n = m + r
        curvature_cache = 16 * (e - m) + 24 * m + 24 * r
        reused_final = 8 * r * r + 16 * c + 32 * r
        merit = 8 * r * r + 16 * c + 16 * m
        ledgers = (
            # certificate ordinary LU with the scored curvature live
            batched_schur_workspace_bytes(
                n,
                r,
                e,
                couplings,
                compact=True,
                batch_entries=batch,
                live=curvature_cache,
            ),
            # interior certificate curvature with the reused final LU live
            batched_schur_workspace_bytes(
                n,
                r,
                e,
                couplings,
                compact=False,
                batch_entries=batch,
                symmetric=True,
                live=reused_final,
            ),
            # exterior certificate ordinary LU with a dense merit factor live
            batched_schur_workspace_bytes(
                n,
                r,
                e,
                couplings,
                compact=True,
                batch_entries=batch,
                live=merit + curvature_cache,
            ),
        )
        assert max(ledgers) <= SCHUR_WORKSPACE_BYTES
        if r == 3_510:
            # Honest accounting already exceeded 320 MiB at PM-021's remainder.
            assert max(ledgers) > SCHUR_320M


def test_working_bytes_count_only_unshared_scaled_partitions():
    raw, _ = _system(23)
    scale = equilibration(raw)
    ordinary = scaled_ordinary(raw, scale)
    curvature = scaled_curvature(raw, scale)
    assert raw.working_bytes() == 0
    parts, m = raw.raw, raw.raw.diagonal.view().size
    values = sum(
        p.values.view().nbytes for p in (parts.left, parts.right, parts.remainder)
    )
    # Ordinary scaling shares the raw pattern: only new values and diagonal.
    assert ordinary.working_bytes() == values + 8 * m
    # Curvature partitions own their symmetric pattern.
    formed = curvature.working_bytes()
    assert formed > ordinary.working_bytes()
    curvature._release_working()
    assert curvature.working_bytes() == 0
    _ = curvature.parts
    assert curvature.working_bytes() == formed


def _gravity(seed=20261126, countries=12, dates=4):
    rng = np.random.default_rng(seed)
    o, d = np.meshgrid(np.arange(countries), np.arange(countries), indexing="ij")
    off = o != d
    o, d = o[off], d[off]
    pairs = o.size
    t = np.tile(np.arange(dates), pairs)
    o, d = np.repeat(o, dates), np.repeat(d, dates)
    pair = np.repeat(np.arange(pairs), dates)
    x, z = rng.normal(size=pair.size), rng.normal(size=pair.size)
    fe = (
        rng.normal(0.0, 0.4, pairs)[pair]
        + rng.normal(0.0, 0.25, countries * dates)[o * dates + t]
        + rng.normal(0.0, 0.25, countries * dates)[d * dates + t]
    )
    mu = np.exp(0.25 * x - 0.15 * z + fe)
    y = mu * rng.lognormal(-0.5 * 0.25**2, 0.25, pair.size)
    return pd.DataFrame(
        {"y": y, "x": x, "z": z, "pair": pair, "ot": o * dates + t, "dt": d * dates + t}
    )


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_the_certificate_ordinary_factor_debits_its_live_curvature(monkeypatch):
    geometries, seen, merits = [], [], []
    original_score = certificate_sparse.curvature_score
    original_factor = certificate_sparse.block_factorized
    original_measures = certificate_sparse.sparse_measures

    def measures(geometry, rcond_min, merit=None, *, ordinary=None):
        merits.append(0 if merit is None else certificate_sparse.merit_bytes(merit))
        return original_measures(geometry, rcond_min, merit, ordinary=ordinary)

    def score(geometry, calls, block=None, **options):
        geometries.append(geometry)
        return original_score(geometry, calls, block, **options)

    def factor(matrix, kind, block, **options):
        record, found = original_factor(matrix, kind, block, **options)
        if kind == "ordinary":
            curvature = geometries[-1].curvature
            assert isinstance(curvature, CompactMatrix)
            # The selected root's fixed merit (PR #41) is debited by its scope.
            scope = dense_factor.scoped_siblings()
            if merits[-1]:
                assert scope == merits[-1]
            seen.append(
                (options.get("live", 0), curvature.working_bytes(), scope, record)
            )
        return record, found

    monkeypatch.setattr(certificate_sparse, "curvature_score", score)
    monkeypatch.setattr(certificate_sparse, "block_factorized", factor)
    monkeypatch.setattr(certificate_sparse, "sparse_measures", measures)
    monkeypatch.setattr(absorbed_certificate, "sparse_measures", measures)
    # An exterior fit factors the certificate's fresh ordinary system while the
    # scored curvature partitions of the same geometry stay live.
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _gravity(),
        tau=2.1,
        certification="full",
        omega=0.5,
        cluster="pair",
        ssc="none",
    )
    assert fit.provenance.certified
    assert seen
    assert any(scope for _, _, scope, _ in seen)
    for live, curvature_bytes, scope, record in seen:
        assert live == curvature_bytes > 0
        assert record.call is not None
        assert record.call["dense_workspace_sibling_bytes"] == live + scope
        assert record.call["dense_workspace_bytes"] <= SCHUR_WORKSPACE_BYTES


def test_the_certificate_curvature_factor_debits_a_reused_ordinary_factor(
    monkeypatch,
):
    # An interior fit offers the solver's final ordinary factor to the
    # certificate; it stays live while the curvature factor is formed.
    seen = []
    original_score = certificate_sparse.curvature_score

    def score(geometry, calls, block=None, *, live=0):
        record, found = original_score(geometry, calls, block, live=live)
        seen.append((live, record))
        return record, found

    original_measures = certificate_sparse.sparse_measures
    reused = []

    def measures(geometry, rcond_min, merit=None, *, ordinary=None):
        if ordinary is not None:
            reused.append(
                certificate_block.factor_bytes(
                    *ordinary, certificate_sparse._buffers(geometry)
                )
            )
        return original_measures(geometry, rcond_min, merit, ordinary=ordinary)

    monkeypatch.setattr(certificate_sparse, "curvature_score", score)
    monkeypatch.setattr(certificate_sparse, "sparse_measures", measures)
    monkeypatch.setattr(absorbed_certificate, "sparse_measures", measures)
    fit = pm.fit(
        "y ~ 0 + x + z | pair + ot + dt",
        _gravity(),
        tau=1.5,
        certification="full",
        omega=1.0,
        cluster="pair",
        ssc="none",
    )
    assert fit.provenance.certified
    assert reused
    assert len(seen) == len(reused)
    for (live, record), expected in zip(seen, reused, strict=True):
        assert live == expected > 0
        assert record.call is not None
        assert record.call["dense_workspace_sibling_bytes"] == live


# Round 2 (Codex 40#issuecomment-7218528067 and -7219284687, verifier case):
# cancellation in recovering eliminated coordinates, x_e = (b_e - B x_r) / d.

_U = 2.0**-53


def _exact_core(core, rhs):
    """The exact rational solution of a 2 x 2 system of binary64 entries."""
    a = [[Fraction(v) for v in row] for row in core]
    b = [Fraction(v) for v in rhs]
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    return [
        (b[0] * a[1][1] - a[0][1] * b[1]) / det,
        (a[0][0] * b[1] - a[1][0] * b[0]) / det,
    ]


# (core ordered (eliminated, remaining), eliminated, remaining, size, block,
#  (b_remaining, b_eliminated) on the scaled system, equilibrate)
_WITNESSES = {
    "r4715436430 m=r=2048": (
        [[2.0**-54, 1.0], [1.0, 1.0]],
        0,
        2048,
        4096,
        (0, 2048),
        (0.0, 1.0),
        False,
    ),
    "r4715423549 2x2": (
        [[-(2.0**-25), 1.0], [1.0, 2.0**-29]],
        1,
        0,
        2,
        (1, 2),
        (-(2.0**-27), -2.0),
        False,
    ),
    "r4715423549 258": (
        [[-(2.0**-25), 1.0], [1.0, 2.0**-29]],
        1,
        0,
        258,
        (1, 130),
        (-(2.0**-27), -2.0),
        False,
    ),
    "7218528067 growth 16": (
        [[-(2.0**-40), 2.0**-18], [2.0**-18, 1.0]],
        2048,
        0,
        4096,
        (2048, 4096),
        (2.0**100, 2.0**91 * (1 - 2.0**-52)),
        True,
    ),
    "7219284687 [[1,1],[1,-1/2]]": (
        [[-0.5, 1.0], [1.0, 1.0]],
        2048,
        0,
        4096,
        (2048, 4096),
        (2.0**100 - 2.0**47, 2.0**100),
        True,
    ),
    "verifier worst_1 omega_ratio_True": (
        [
            [
                float.fromhex("-0x1.0d8f8e4921cfap-5"),
                float.fromhex("0x1.dc75778dad5fdp-3"),
            ],
            [
                float.fromhex("0x1.802b0f8e1479fp-2"),
                float.fromhex("0x1.3af3a0ed4b8ddp-35"),
            ],
        ],
        0,
        1,
        2,
        (0, 1),
        (0.0, 1.0),
        True,
    ),
}


@pytest.mark.parametrize("name", list(_WITNESSES))
def test_returned_coordinates_are_as_accurate_as_the_pivoted_lu(name, producer):
    core, eliminated, remaining, size, block, (b_rem, b_elim), scale = _WITNESSES[name]
    matrix = _core_system(core, eliminated, remaining, size, block)
    if scale:
        matrix = scaled_ordinary(matrix, equilibration(matrix))
    explicit = _explicit(matrix)
    rhs = np.zeros(size)
    rhs[remaining], rhs[eliminated] = b_rem, b_elim
    # Every other coordinate is an independent identity row with b = 0.
    others = np.setdiff1d(np.arange(size), [remaining, eliminated])
    np.testing.assert_array_equal(explicit[np.ix_(others, others)], np.eye(others.size))
    active = [remaining, eliminated]
    sub = explicit[np.ix_(active, active)]
    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert factor is not None, record.reason
    _assert_producer(factor, producer)
    _, full = factorized(matrix.materialize(), "ordinary")
    assert full is not None
    if name.startswith("7219284687"):
        # The reviewer's exact value; production equilibration leaves the core.
        np.testing.assert_array_equal(sub, [[1.0, 1.0], [1.0, -0.5]])
        assert _exact_core(sub, rhs[active])[1] == Fraction(-(2**48), 3)
    if name.startswith("7218528067"):
        np.testing.assert_array_equal(sub, [[1.0, 2.0**-9], [2.0**-9, -(2.0**-22)]])
        assert _exact_core(sub, rhs[active])[1] == Fraction(2**61, 17)
    for trans in ("N", "T"):
        operator = sub if trans == "N" else sub.T
        exact = _exact_core(operator, rhs[active])
        found = factor.solve(rhs, trans=trans)
        pivoted = np.asarray(full.solve(rhs.copy(), trans=trans))
        np.testing.assert_array_equal(found[others], 0.0)
        for position, coordinate in enumerate(active):
            truth = exact[position]
            error = abs(Fraction(float(found[coordinate])) - truth)
            allowed = max(
                abs(Fraction(float(pivoted[coordinate])) - truth),
                4 * Fraction(_U) * abs(truth),
            )
            assert error <= allowed, (trans, coordinate, float(found[coordinate]))


def test_the_compensated_row_sums_are_accurate_to_u_squared():
    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 40, 50)
    pointers = np.concatenate(([0], np.cumsum(lengths))).astype(np.intp)
    nnz = int(pointers[-1])
    data = rng.normal(size=nnz) * 10.0 ** rng.integers(-8, 8, nnz)
    values = rng.normal(size=60) * 10.0 ** rng.integers(-8, 8, 60)
    indices = rng.integers(0, 60, nnz).astype(np.intp)
    # Force cancellation: each even segment ends with the negated first term.
    for k in range(0, 50, 2):
        if lengths[k] >= 2:
            first, last = pointers[k], pointers[k + 1] - 1
            indices[last] = indices[first]
            data[last] = -data[first]
    hi, lo = certificate_block._segment_dot(pointers, indices, data, values)
    for k in range(50):
        terms = [
            Fraction(float(a)) * Fraction(float(b))
            for a, b in zip(
                data[pointers[k] : pointers[k + 1]],
                values[indices[pointers[k] : pointers[k + 1]]],
                strict=True,
            )
        ]
        exact = sum(terms, Fraction(0))
        scale = sum((abs(t) for t in terms), Fraction(0))
        assert abs(Fraction(float(hi[k])) + Fraction(float(lo[k])) - exact) <= (
            4 * Fraction(_U) ** 2 * scale
        )


def _cancelling_witness():
    core, eliminated, remaining, size, block, (b_rem, b_elim), _ = _WITNESSES[
        "7219284687 [[1,1],[1,-1/2]]"
    ]
    matrix = _core_system(core, eliminated, remaining, size, block)
    rhs = np.zeros(size)
    rhs[remaining], rhs[eliminated] = b_rem, b_elim
    return matrix, block, rhs


def test_an_unresolved_cancellation_falls_back_to_the_pivoted_lu(monkeypatch, producer):
    matrix, block, rhs = _cancelling_witness()
    _, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor)
    _assert_producer(factor, producer)
    assert factor.reduced is not None
    monkeypatch.setattr(BlockFactor, "_refined", lambda *_a: None)
    _, full = factorized(matrix.materialize(), "ordinary")
    for trans in ("N", "T"):
        found = factor.solve(rhs, trans=trans)
        expected = np.asarray(full.solve(rhs.copy(), trans=trans))
        np.testing.assert_array_equal(_bits(found), _bits(expected))
    # Built once; the reduced factor is kept (no field changes) and counted.
    assert factor.fallback is not None
    assert factor.backend == "pivoted_lu"
    assert factor.reduced is not None
    detail = factor.fallback_detail
    assert detail is not None
    assert detail["fallback_failed"] is False
    assert detail["fallback_lu_bytes"] > 0
    assert detail["reduced_bytes_kept"] > 0
    assert (
        detail["live_bytes"]
        == detail["reduced_bytes_kept"] + detail["fallback_lu_bytes"]
    )
    # Later solves, even without cancellation, use the same pivoted factor.
    plain = np.ones(rhs.size)
    np.testing.assert_array_equal(
        _bits(factor.solve(plain)), _bits(np.asarray(full.solve(plain.copy())))
    )


def test_a_failed_pivoted_fallback_serves_no_solution(monkeypatch, producer):
    matrix, block, rhs = _cancelling_witness()
    _, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor)
    _assert_producer(factor, producer)
    monkeypatch.setattr(BlockFactor, "_refined", lambda *_a: None)
    failed = factor_record("ordinary", "failed", "exactly singular")
    monkeypatch.setattr(certificate_block, "factorized", lambda *_a: (failed, None))
    assert np.isnan(factor.solve(rhs)).all()
    detail = factor.fallback_detail
    assert detail is not None
    assert detail["fallback_failed"] is True
    # A terminal refusal: no second attempt, and every later solve is refused,
    # an easy one too (Codex 40#issuecomment-7221503679, sequential case).
    assert factor.backend == "refused"
    assert factor.reduced is not None
    assert np.isnan(factor.solve(rhs, trans="T")).all()
    easy = np.ones(rhs.size)
    easy[0] = 2.0
    assert np.isnan(factor.solve(easy)).all()
    assert np.isnan(factor.solve(easy, trans="T")).all()


def test_a_fallback_records_its_backend_and_bytes(monkeypatch, producer):
    matrix, block, rhs = _cancelling_witness()
    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor)
    _assert_producer(factor, producer)
    before = factor_bytes(record, factor)
    assert factor.current_record(record) is record
    monkeypatch.setattr(BlockFactor, "_refined", lambda *_a: None)
    factor.solve(rhs)
    after = factor.current_record(record)
    assert after.call is not None
    assert after.call["backend"] == "pivoted_lu"
    lu_bytes = after.call["fallback"]["fallback_lu_bytes"]
    assert lu_bytes > 0
    # The ledger term counts both live backends, never fewer bytes than before.
    assert factor_bytes(record, factor) == before + lu_bytes


def test_a_solve_concurrent_with_the_fallback_uses_one_backend(monkeypatch, producer):
    # Codex 40#issuecomment-7221503679: an easy solve paused on entry to the
    # block route while another thread falls back must still write every
    # coordinate; its snapshot is the reduced factor, which stays intact.
    matrix, block, hard = _cancelling_witness()
    _, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor)
    _assert_producer(factor, producer)
    easy = np.ones(hard.size)
    easy[0] = 2.0
    sentinel = 12345.678
    real_empty = np.empty_like
    monkeypatch.setattr(
        np, "empty_like", lambda a, *_k, **_w: np.full_like(a, sentinel)
    )
    entered, release = threading.Event(), threading.Event()
    original = BlockFactor._recovered
    easy_thread = {}

    def paused(self, rhs, trans):
        if threading.get_ident() == easy_thread.get("id"):
            entered.set()
            assert release.wait(30)
        return original(self, rhs, trans)

    monkeypatch.setattr(BlockFactor, "_recovered", paused)
    monkeypatch.setattr(BlockFactor, "_refined", lambda *_a: None)
    found = {}

    def run_easy():
        easy_thread["id"] = threading.get_ident()
        found["easy"] = factor.solve(easy)

    reader = threading.Thread(target=run_easy)
    reader.start()
    assert entered.wait(30)
    found["hard"] = factor.solve(hard)  # rejects refinement and falls back
    assert factor.fallback is not None
    release.set()
    reader.join(30)
    assert not reader.is_alive()
    monkeypatch.setattr(np, "empty_like", real_empty)
    _, full = factorized(matrix.materialize(), "ordinary")
    value = found["easy"]
    assert not (value == sentinel).any()
    np.testing.assert_allclose(
        value, np.asarray(full.solve(easy.copy())), rtol=4 * 2.0**-52, atol=0
    )


def test_a_conditioning_refusal_after_a_fallback_records_the_backend(
    monkeypatch, producer
):
    # Codex 40#issuecomment-7222636244: with the refinement refused, the
    # inverse-norm estimator's solves move the published padded cancellation
    # factor to the pivoted LU; the conditioning refusal (rcond 0.5 against
    # rcond_min 0.99) must return the record of that backend, as the
    # conditioned branch does.
    matrix, block, _ = _cancelling_witness()
    record, factor = block_factorized(
        matrix, "ordinary", block, allowance=SCHUR_WORKSPACE_BYTES
    )
    assert isinstance(factor, BlockFactor)
    _assert_producer(factor, producer)
    monkeypatch.setattr(BlockFactor, "_refined", lambda *_a: None)
    explicit = _explicit(matrix)
    geometry = SimpleNamespace(
        ordinary=matrix,
        scale=np.ones(explicit.shape[0]),
        norm=float(np.abs(explicit).sum(axis=0).max()),
        dimension=explicit.shape[0],
        n_slopes=0,
        refusal="",
    )
    found, measured, correction, mapped = certificate_sparse._ordinary(
        geometry, 0.99, Calls(), block, prepared=(record, factor)
    )
    assert measured[2].startswith("rcond")
    assert measured[1] == pytest.approx(0.5)
    assert correction[0] is None
    assert mapped is None
    assert factor.backend == "pivoted_lu"
    assert found.call is not None
    assert found.call["backend"] == "pivoted_lu"
    detail = found.call["fallback"]
    assert detail is factor.fallback_detail
    # The reviewer's 131,096 LU bytes, beside the kept reduced state.
    assert detail["fallback_lu_bytes"] == 131_096
    assert detail["reduced_bytes_kept"] > 0
    assert detail["live_bytes"] == detail["reduced_bytes_kept"] + 131_096
