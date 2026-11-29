"""The accurate residual of an ordinary block operator, compiled or in NumPy.

For A = [[D, B], [C, G]] (``BlockFactor``: D the eliminated diagonal, B the right
coupling, C the undivided left coupling, G the remainder, each as stored by the
factor) :func:`block_residual` returns ``b - A x`` (``trans="N"``) or
``b - A' x`` (``"T"``) in binary64, each entry from the exact terms:

1. every product ``a v`` is split exactly into ``p + e`` (Dekker's TwoProduct
   here, ``std::fma`` in the extension; both exact while every nonzero ``|a|``,
   ``|v|`` is below ``2**996`` and every nonzero ``|a v|`` is at least
   ``2**-969``);
2. each target row holds the terms ``b``, ``-d x`` for an eliminated row, and
   ``-a v`` for its stored entries (N: rows of B; C and G. T: columns of C; B
   and G);
3. with ``mu`` the row's largest ``|term|``, ``n = 1 + 2 * products`` and ``M``
   the least integer with ``2**M >= n + 2``, three levels of error-free
   extraction (Rump, Ogita and Oishi, "Accurate floating-point summation part
   I", SIAM J. Sci. Comput. 31(1), 2008, ExtractVector) against
   ``sigma1 = 2**(M + E)`` (``mu < 2**E``), ``sigma2 = 2**(M - 53) sigma1`` and
   ``sigma3 = 2**(M - 53) sigma2`` give exact sums ``S1``, ``S2`` and ``S3``; the
   low parts enter at the second level, and what is left after the third is
   dropped;
4. the entry is ``fl(s + fl(e + S3))`` with ``s + e = S1 + S2`` (TwoSum).

Every extracted part is exact, and so is every sum of them in any order: the
result does not depend on the order of accumulation, and the two implementations
agree bit for bit within the range of step 1. The rounded entry ``r^`` of the
exact residual ``r`` satisfies

    |r^ - r| <= (u + 2 u^2) |r| + 2**(4M + 2) u^3 (|b| + |op(A)| |x|),

u = 2**-53, per row (M is the row's own): the dropped third leftovers are at
most n u sigma3 <= 2**(4M + 1) u^3 mu, and the two final roundings add u |r| and
second-order terms. A row whose term count needs
``M > 26`` (more than about 3.3e7 products) is refused, and so is any entry that is
not finite: the result is then None.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_dense_factor import REFINE_CHUNK

_SPLIT = float(2**27 + 1)
# The extraction is exact while 2**M u <= 2**(1 - M), M <= 27; see the module text.
_MAX_LEVEL_BITS = 26
# Stored entries per NumPy chunk (a longer column alone), as the ledger's
# refinement term (batched_schur_workspace_bytes) assumes.
CHUNK_ENTRIES = REFINE_CHUNK


class Partition(Protocol):
    """A CSC partition: values, row indices and column pointers."""

    @property
    def data(self) -> FloatArray:
        """Stored values."""
        ...

    @property
    def indices(self) -> NDArray[np.integer]:
        """Row index of each stored value."""
        ...

    @property
    def indptr(self) -> NDArray[np.integer]:
        """Column pointers."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Rows and columns."""
        ...


Pair = tuple[FloatArray, FloatArray]
Kernel = Callable[..., tuple[FloatArray | None, FloatArray | None]]
NATIVE_MODULE = "powermean._native.iols._kernel_cpp"


@dataclass(frozen=True)
class BlockOperator:
    """A = [[D, B], [C, G]] as an ordinary block factor stores it.

    ``block`` is the eliminated range, ``remaining`` the other coordinates in
    order; ``right`` is B (m x r), ``coupling`` the undivided C (r x m) and
    ``remainder`` G (r x r), all CSC.
    """

    block: tuple[int, int]
    remaining: IndexArray
    diagonal: FloatArray
    right: Partition
    coupling: Partition
    remainder: Partition


@cache
def native_kernel() -> tuple[Kernel, Callable[..., object]] | None:
    """The compiled residual and its partition type, when the extension provides it.

    The import stays static so that the import contracts see this edge; it is
    local because the extension is optional and is read once (``cache``). A
    missing module or name raises ImportError alike.
    """
    try:
        from powermean._native.iols._kernel_cpp import (  # type: ignore[import-not-found]  # noqa: PLC0415
            _block_residual,
            _BlockPiece,
        )
    except ImportError:
        return None
    function: Kernel = _block_residual
    piece: Callable[..., object] = _BlockPiece
    return function, piece


def block_residual(
    operator: BlockOperator,
    trans: str,
    rhs: FloatArray,
    x: FloatArray,
    *,
    native: bool = True,
) -> FloatArray | None:
    """``rhs - op(A) x`` for one column, or None out of range (module text).

    ``native=False`` forces the NumPy implementation, which is also the
    reference of the extension's tests.
    """
    start, stop = operator.block
    remaining = operator.remaining
    vectors = (
        np.ascontiguousarray(rhs[start:stop], dtype=np.float64),
        np.ascontiguousarray(rhs[remaining], dtype=np.float64),
        np.ascontiguousarray(x[start:stop], dtype=np.float64),
        np.ascontiguousarray(x[remaining], dtype=np.float64),
    )
    pieces = (operator.right, operator.coupling, operator.remainder)
    kernel = native_kernel() if native else None
    if kernel is not None:
        function, piece = kernel
        found_e, found_r = function(
            trans == "T",
            vectors[0],
            vectors[1],
            operator.diagonal,
            vectors[2],
            vectors[3],
            *(
                piece(p.data, p.indices, p.indptr, p.shape[0], p.shape[1])
                for p in pieces
            ),
        )
    else:
        found_e, found_r = _numpy_residual(
            trans == "T", vectors, operator.diagonal, pieces
        )
    if found_e is None or found_r is None:
        return None
    if not (np.isfinite(found_e).all() and np.isfinite(found_r).all()):
        return None
    out = np.empty(rhs.shape[0])
    out[start:stop] = found_e
    out[remaining] = found_r
    return out


def segment_sums(
    pointers: IndexArray, indices: IndexArray, data: FloatArray, values: FloatArray
) -> Pair:
    """Per segment ``sum_j data_j values[indices_j]`` as an unevaluated (hi, lo) pair.

    The NumPy summation of :func:`block_residual` with b = 0, segment k (entries
    ``pointers[k]:pointers[k + 1]``) as target k: hi + lo is the segment's sum to
    about u^2 L^2 times its largest |term|, L its length (module text).
    """
    count = pointers.size - 1
    group = _Group(count)
    piece = _Segments(np.asarray(data), np.asarray(indices), np.asarray(pointers))
    with np.errstate(all="ignore"):
        for targets, a, v in _entries(piece, True, values):
            np.maximum.at(group.mu, targets, np.abs(a * v))
            group.count += np.bincount(targets, minlength=count)
        if not group.sigmas(0):
            raise FloatingPointError("a segment is too long for exact extraction")
        group.open(np.zeros(count))
        for targets, a, v in _entries(piece, True, values):
            group.terms(targets, a, v)
        hi, lo = group.pair()
    return -hi, -lo


@dataclass(frozen=True)
class _Segments:
    """Segments as the columns of a CSC partition."""

    data: FloatArray
    indices: IndexArray
    indptr: IndexArray

    @property
    def shape(self) -> tuple[int, int]:
        """Rows are not read by the segment sums."""
        return (0, self.indptr.size - 1)


class _Group:
    """The per-target state of one group of rows (eliminated or remaining)."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.mu = np.zeros(size)
        self.count = np.zeros(size, dtype=np.int64)
        self.sigma = (np.zeros(size), np.zeros(size), np.zeros(size))
        self.sums = [np.zeros(size), np.zeros(size), np.zeros(size)]

    def sigmas(self, extra: int) -> bool:
        """The three sigmas of every target; False when a row is too long."""
        terms = 1 + 2 * (self.count + extra)
        _, bits = np.frexp((terms + 1).astype(np.float64))
        if bits.size and int(bits.max()) > _MAX_LEVEL_BITS:
            return False
        _, exponent = np.frexp(self.mu)
        power = exponent.astype(np.int64)
        self.sigma = (
            np.ldexp(1.0, power + bits),
            np.ldexp(1.0, power + 2 * bits - 53),
            np.ldexp(1.0, power + 3 * bits - 106),
        )
        return True

    def open(self, b: FloatArray) -> None:
        """The right-hand side term opens every target's sums."""
        left = np.array(b, dtype=np.float64, copy=True)
        self.sums = [_extract(sigma, left) for sigma in self.sigma]

    def terms(self, targets: IndexArray, a: FloatArray, v: FloatArray) -> None:
        """Add the terms -(a v) of ``targets`` (any order: every sum is exact)."""
        p, e = _two_product(a, v)
        np.negative(p, out=p)
        np.negative(e, out=e)
        first, second, third = (sigma[targets] for sigma in self.sigma)
        q = _extract(first, p)
        self._add(0, targets, q)
        q = _extract(second, p)
        q += _extract(second, e)
        self._add(1, targets, q)
        q = _extract(third, p)
        q += _extract(third, e)
        self._add(2, targets, q)

    def _add(self, level: int, targets: IndexArray, parts: FloatArray) -> None:
        self.sums[level] += np.bincount(targets, weights=parts, minlength=self.size)

    def pair(self) -> Pair:
        """(s, fl(e + S3)) with s + e = S1 + S2 (TwoSum)."""
        a, b, c = self.sums
        s = a + b
        z = s - a
        error = (a - (s - z)) + (b - z)
        return s, error + c

    def finish(self) -> FloatArray:
        """fl(s + fl(e + S3)) with s + e = S1 + S2."""
        high, low = self.pair()
        return high + low


def _extract(sigma: FloatArray, values: FloatArray) -> FloatArray:
    """Extract q = fl(fl(sigma + t) - sigma) and set t -= q, both exact."""
    q = (sigma + values) - sigma
    values -= q
    return q


def _two_product(a: FloatArray, b: FloatArray) -> Pair:
    """Dekker's TwoProduct: p + e == a b exactly, p = fl(a b), barring range."""
    product = a * b
    ca, cb = _SPLIT * a, _SPLIT * b
    ah = ca - (ca - a)
    bh = cb - (cb - b)
    al, bl = a - ah, b - bh
    error = ((ah * bh - product) + ah * bl + al * bh) + al * bl
    return product, error


def _numpy_residual(
    transpose: bool,
    vectors: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
    diagonal: FloatArray,
    pieces: tuple[Partition, Partition, Partition],
) -> tuple[FloatArray | None, FloatArray | None]:
    """The NumPy implementation of the extension's ``_block_residual``."""
    b_e, b_r, head, tail = vectors
    right, coupling, remainder = pieces
    steps = (
        (True, coupling if transpose else right, tail),
        (False, right if transpose else coupling, head),
        (False, remainder, tail),
    )
    eliminated, rest = _Group(diagonal.size), _Group(b_r.size)
    with np.errstate(all="ignore"):
        eliminated.mu = np.fmax(np.abs(b_e), np.abs(diagonal * head))
        eliminated.mu[np.isnan(diagonal * head)] = np.nan
        rest.mu = np.abs(b_r)
        for is_eliminated, piece, source in steps:
            group = eliminated if is_eliminated else rest
            for targets, a, v in _entries(piece, transpose, source):
                np.maximum.at(group.mu, targets, np.abs(a * v))
                group.count += np.bincount(targets, minlength=group.count.size)
        if not (eliminated.sigmas(1) and rest.sigmas(0)):
            return None, None
        eliminated.open(b_e)
        rest.open(b_r)
        eliminated.terms(np.arange(diagonal.size), diagonal, head)
        for is_eliminated, piece, source in steps:
            group = eliminated if is_eliminated else rest
            for targets, a, v in _entries(piece, transpose, source):
                group.terms(targets, a, v)
        return eliminated.finish(), rest.finish()


def _entries(
    piece: Partition, transpose: bool, source: FloatArray
) -> Iterator[tuple[IndexArray, FloatArray, FloatArray]]:
    """(target, value, source value) of the stored entries, in storage order.

    N: the target is the row and the source the column; T: the reverse. Whole
    columns of about CHUNK_ENTRIES stored entries at a time.
    """
    pointers = np.asarray(piece.indptr, dtype=np.int64)
    rows = np.asarray(piece.indices)
    data = np.asarray(piece.data, dtype=np.float64)
    for first, stop in _chunks(pointers):
        lo, hi = int(pointers[first]), int(pointers[stop])
        columns = np.repeat(
            np.arange(first, stop, dtype=np.intp), np.diff(pointers[first : stop + 1])
        )
        index = rows[lo:hi].astype(np.intp, copy=False)
        if transpose:
            yield columns, data[lo:hi], source[index]
        else:
            yield index, data[lo:hi], source[columns]


def _chunks(pointers: np.ndarray) -> list[tuple[int, int]]:
    """Column ranges of about CHUNK_ENTRIES stored entries (a longer column alone)."""
    if pointers.size <= 1:
        return []
    bounds = np.searchsorted(
        pointers, np.arange(0, int(pointers[-1]), CHUNK_ENTRIES), side="right"
    )
    starts = np.unique(np.concatenate(([0], bounds - 1)))
    starts = starts[starts < pointers.size - 1]
    stops = np.append(starts[1:], pointers.size - 1)
    return list(zip(starts.tolist(), stops.tolist(), strict=True))
