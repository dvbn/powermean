"""The accurate residual of an ordinary block operator: compiled kernel and NumPy."""

import sys
from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse

from powermean.solve import absorbed_certificate_residual as residual
from powermean.solve.absorbed_certificate_residual import BlockOperator, block_residual

pytestmark = pytest.mark.algebra
U = Fraction(1, 2**53)


def _operator(dense, start, stop, index=np.int32):
    """BlockOperator of a dense matrix whose [start, stop) block is diagonal."""
    n = dense.shape[0]
    remaining = np.concatenate((np.arange(start), np.arange(stop, n))).astype(np.intp)
    block = np.arange(start, stop)

    def csc(part):
        matrix = sparse.csc_array(part)
        matrix.indices = matrix.indices.astype(index)
        matrix.indptr = matrix.indptr.astype(index)
        return matrix

    return BlockOperator(
        (start, stop),
        remaining,
        np.array(np.diag(dense)[start:stop], dtype=np.float64),
        csc(dense[np.ix_(block, remaining)]),
        csc(dense[np.ix_(remaining, block)]),
        csc(dense[np.ix_(remaining, remaining)]),
    )


def _system(rng, m, r, *, spread=8, density=0.5):
    n = m + r
    dense = np.where(
        rng.random((n, n)) < density,
        rng.normal(size=(n, n)) * 10.0 ** rng.integers(-spread, spread + 1, (n, n)),
        0.0,
    )
    block = np.zeros((m, m))
    np.fill_diagonal(
        block, rng.normal(size=m) * 10.0 ** rng.integers(-spread, spread + 1, m)
    )
    dense[:m, :m] = block
    return dense


def _exact(dense, b, x, trans):
    """b - op(A) x and |b| + |op(A)||x| in exact rationals, and each row's M."""
    op = dense if trans == "N" else dense.T
    rows = []
    for i in range(op.shape[0]):
        terms = [
            Fraction(float(op[i, j])) * Fraction(float(x[j]))
            for j in np.flatnonzero(op[i])
        ]
        value = Fraction(float(b[i])) - sum(terms, Fraction(0))
        scale = abs(Fraction(float(b[i]))) + sum((abs(t) for t in terms), Fraction(0))
        count = 1 + 2 * len(terms)
        rows.append((value, scale, int(count + 1).bit_length()))
    return rows


def _assert_accurate(found, rows):
    for k, (value, scale, bits) in enumerate(rows):
        error = abs(Fraction(float(found[k])) - value)
        allowed = (U + 2 * U**2) * abs(value) + 2 ** (4 * bits + 2) * U**3 * scale
        assert error <= allowed, (k, float(error), float(value), float(scale))


def _cases(seed, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        m, r = int(rng.integers(1, 9)), int(rng.integers(1, 9))
        dense = _system(rng, m, r)
        n = m + r
        start = int(rng.integers(0, r + 1))
        perm = np.concatenate(
            (np.arange(m, m + start), np.arange(m), np.arange(m + start, n))
        )
        dense = dense[np.ix_(perm, perm)]
        x = rng.normal(size=n) * 10.0 ** rng.integers(-8, 9, n)
        for trans in ("N", "T"):
            op = dense if trans == "N" else dense.T
            # Near cancellation: b agrees with op(A) x to a few units of roundoff.
            b = op @ x
            b *= 1 + rng.normal(size=n) * 2.0**-50 * rng.integers(0, 2, n)
            yield dense, start, start + m, b, x, trans


@pytest.mark.parametrize("native", [False, True])
def test_the_residual_matches_exact_rationals_in_both_actions(native):
    if native and residual.native_kernel() is None:
        pytest.skip("the compiled extension is not installed")
    for dense, start, stop, b, x, trans in _cases(20261127, 150):
        found = block_residual(
            _operator(dense, start, stop), trans, b, x, native=native
        )
        assert found is not None
        _assert_accurate(found, _exact(dense, b, x, trans))


@pytest.mark.parametrize("native", [False, True])
def test_the_residual_resolves_adversarial_cancellation(native):
    if native and residual.native_kernel() is None:
        pytest.skip("the compiled extension is not installed")
    # Each row sums 2^100, -2^100 and tiny terms whose exact sum must survive:
    # a binary64 dot product returns 0 or garbage, the residual returns the tail.
    tiny = [2.0**-60, 3 * 2.0**-90, -(2.0**-200)]
    for magnitude in (2.0**100, 1e100, 1e-100, 2.0**-200):
        dense = np.zeros((4, 4))
        dense[0, 0] = 1.0
        dense[1, 1] = 3.0
        dense[0, 2:] = [1.0, -1.0]
        dense[1, 2:] = [1.0, -(1 + 2.0**-52)]
        dense[2:, 0] = [1.0, 1.0]
        dense[2:, 1] = [-1.0, 1.0]
        dense[2:, 2:] = [[magnitude, 1.0], [1.0, -magnitude]]
        x = np.array([magnitude, -magnitude / 3, 1.0, 1.0 + 2.0**-52])
        for trans in ("N", "T"):
            op = dense if trans == "N" else dense.T
            exact = [
                sum(
                    (
                        Fraction(float(op[i, j])) * Fraction(float(x[j]))
                        for j in range(4)
                    ),
                    Fraction(0),
                )
                for i in range(4)
            ]
            b = np.array([float(v) for v in exact])
            b = b + np.array([*tiny, 0.0]) * magnitude
            found = block_residual(_operator(dense, 0, 2), trans, b, x, native=native)
            assert found is not None
            _assert_accurate(found, _exact(dense, b, x, trans))


def test_the_compiled_residual_equals_the_numpy_reference_bit_for_bit():
    if residual.native_kernel() is None:
        pytest.skip("the compiled extension is not installed")
    checked = 0
    for index in (np.int32, np.int64):
        for dense, start, stop, b, x, trans in _cases(7, 120):
            operator = _operator(dense, start, stop, index)
            compiled = block_residual(operator, trans, b, x)
            reference = block_residual(operator, trans, b, x, native=False)
            assert compiled is not None
            assert reference is not None
            np.testing.assert_array_equal(
                compiled.view(np.uint64), reference.view(np.uint64)
            )
            checked += compiled.size
    # Larger rows: a dense remainder of 300 and a 2,000-wide eliminated block.
    rng = np.random.default_rng(3)
    for m, r in ((2000, 40), (50, 300)):
        n = m + r
        right = sparse.random(m, r, density=0.05, random_state=rng, format="csc")
        coupling = sparse.random(r, m, density=0.05, random_state=rng, format="csc")
        remainder = sparse.random(r, r, density=0.5, random_state=rng, format="csc")
        for part in (right, coupling, remainder):
            part.data = rng.normal(size=part.nnz) * 10.0 ** rng.integers(
                -30, 31, part.nnz
            )
        operator = BlockOperator(
            (0, m),
            np.arange(m, n),
            rng.normal(size=m) * 10.0 ** rng.integers(-30, 31, m),
            sparse.csc_array(right),
            sparse.csc_array(coupling),
            sparse.csc_array(remainder),
        )
        x = rng.normal(size=n) * 10.0 ** rng.integers(-30, 31, n)
        for trans in ("N", "T"):
            b = rng.normal(size=n)
            compiled = block_residual(operator, trans, b, x)
            reference = block_residual(operator, trans, b, x, native=False)
            np.testing.assert_array_equal(
                compiled.view(np.uint64), reference.view(np.uint64)
            )
            checked += n
    assert checked > 5000


@pytest.mark.parametrize("native", [False, True])
def test_values_outside_the_supported_range_are_safe(native):
    if native and residual.native_kernel() is None:
        pytest.skip("the compiled extension is not installed")
    dense = np.array([[2.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 3.0]])
    operator = _operator(dense, 0, 1)
    tiny = 5e-324
    for x, b in (
        (np.array([tiny, 3 * tiny, -tiny]), np.array([tiny, 0.0, 2 * tiny])),
        (np.array([1e300, -1e300, 1e300]), np.ones(3)),
        (np.array([1e308, 1e308, 1e308]), np.zeros(3)),
        (np.array([np.nan, 1.0, 1.0]), np.ones(3)),
        (np.array([np.inf, 1.0, 1.0]), np.ones(3)),
    ):
        for trans in ("N", "T"):
            found = block_residual(operator, trans, b, x, native=native)
            assert found is None or np.isfinite(found).all()
    # Subnormal products stay finite and accurate to the subnormal spacing.
    found = block_residual(
        operator,
        "N",
        np.array([tiny, 0.0, 2 * tiny]),
        np.array([tiny, 3 * tiny, -tiny]),
        native=native,
    )
    assert found is not None
    assert np.max(np.abs(found)) <= 16 * tiny


def test_the_kernel_refuses_inconsistent_partitions():
    if residual.native_kernel() is None:
        pytest.skip("the compiled extension is not installed")
    dense = np.array([[2.0, 1.0], [1.0, 1.0]])
    operator = _operator(dense, 0, 1)
    broken = sparse.csc_array(operator.remainder)
    broken.indices = broken.indices.copy()
    broken.indices[0] = 7
    bad = BlockOperator(
        operator.block,
        operator.remaining,
        operator.diagonal,
        operator.right,
        operator.coupling,
        broken,
    )
    with pytest.raises(ValueError, match="out of range"):
        block_residual(bad, "N", np.ones(2), np.ones(2))
    short = BlockOperator(
        operator.block,
        operator.remaining,
        np.ones(2),
        operator.right,
        operator.coupling,
        operator.remainder,
    )
    with pytest.raises(ValueError, match="dimensions"):
        block_residual(short, "N", np.ones(2), np.ones(2))


def test_without_the_extension_the_numpy_residual_serves(monkeypatch):
    # A None entry in sys.modules makes the static import raise ImportError,
    # as an absent extension does.
    residual.native_kernel.cache_clear()
    monkeypatch.setitem(sys.modules, residual.NATIVE_MODULE, None)
    try:
        assert residual.native_kernel() is None
        for dense, start, stop, b, x, trans in _cases(11, 20):
            operator = _operator(dense, start, stop)
            found = block_residual(operator, trans, b, x)
            reference = block_residual(operator, trans, b, x, native=False)
            np.testing.assert_array_equal(
                found.view(np.uint64), reference.view(np.uint64)
            )
    finally:
        monkeypatch.undo()
        residual.native_kernel.cache_clear()


def test_the_segment_sums_are_accurate_to_u_squared():
    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 40, 50)
    pointers = np.concatenate(([0], np.cumsum(lengths))).astype(np.intp)
    nnz = int(pointers[-1])
    data = rng.normal(size=nnz) * 10.0 ** rng.integers(-8, 8, nnz)
    values = rng.normal(size=60) * 10.0 ** rng.integers(-8, 8, 60)
    indices = rng.integers(0, 60, nnz).astype(np.intp)
    for k in range(0, 50, 2):  # forced cancellation in every other segment
        if lengths[k] >= 2:
            first, last = pointers[k], pointers[k + 1] - 1
            indices[last] = indices[first]
            data[last] = -data[first]
    hi, lo = residual.segment_sums(pointers, indices, data, values)
    for k in range(50):
        segment = slice(pointers[k], pointers[k + 1])
        terms = [
            Fraction(float(a)) * Fraction(float(b))
            for a, b in zip(data[segment], values[indices[segment]], strict=True)
        ]
        exact = sum(terms, Fraction(0))
        scale = sum((abs(t) for t in terms), Fraction(0))
        found = Fraction(float(hi[k])) + Fraction(float(lo[k]))
        assert abs(found - exact) <= 4 * U**2 * scale
