"""Predicted fill of a reduced Schur system: the sparse/dense producer choice.

The block elimination of :mod:`powermean.solve.absorbed_certificate_block` leaves
S = G - C D^-1 B on the r remaining coordinates. Its factor is formed either
densely (the batched producer, about r^3/3 multiply-add pairs for a Cholesky and
twice that for an LU) or by SuperLU on the sparse S. On a dense or expanding
graph (three-way gravity, two-way panels with randomly assigned firms) the
sparse factor fills in and is slower than the dense one; on a graph of low
bandwidth (the weak two-way ring of PM-023) S stays sparse after factorization
and the dense factor costs thousands of times more. A memory allowance alone
cannot tell these apart; the fill of the factor does.

Rule. Let n be the full dimension, d_i the full-matrix degree of remaining
coordinate i (its stored entries in C plus its column of G) and
d_max = max(16, 10 sqrt(n)) the dense-row cut of AMD (Amestoy, Davis and Duff,
SIAM J. Matrix Anal. Appl. 17(4), 1996). The n_d coordinates above d_max (the
slopes, any hub level) are ordered last. On the others, the pattern of S
symmetrized is ordered by reverse Cuthill-McKee, and w_i, the distance of row i
to its first stored column, is its envelope width. Every Cholesky factor of a
symmetric matrix with that pattern lies in its envelope (George and Liu,
Computer Solution of Large Sparse Positive Definite Systems, 1981, Thm 4.1.1), so

    F = sum_i (w_i + n_d)^2 + n_d^3 / 3

bounds the multiply-add pairs of a factor in that order, against r^3 / 3 for the
dense factor (both counts double for an LU). The sparse producer is chosen when
SPARSE_COST_RATIO * F <= r^3 / 3. The ratio stands for the slower arithmetic of
a sparse factor per operation: it is about 2 to 3 on the review machine and
larger where dense BLAS is faster; 64 keeps a margin over both, so a sparse
factor is chosen only where it is predicted to be cheaper by far. SuperLU orders
by minimum degree, which on these graphs fills at most about the envelope; the
bound is an estimate of its work, not a promise.

Inputs are patterns only (CSC pointers and row indices), so the choice is the
same for the ordinary, curvature and merit factors of one point and does not
depend on values, on the allowance, or on whether a native extension is built.
The prediction runs only where it is cheap against what it decides: for at least
MIN_PREDICTED_REMAINDER remaining coordinates (below it the dense factor costs
less than the prediction would save), and when the product terms that form S,
plus the stored entries of G, number at most r^2 / 8 (S may otherwise be dense,
and the dense producer is kept without forming its pattern) and their pattern
work fits PREDICTION_BYTES. Its arrays are released before either producer runs;
below the dense producer's own accounted peak (17 r^2 bytes and more) wherever that
producer is admitted.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Untyped SciPy modules, resolved as the other solve modules do.
sparse: Any = importlib.import_module("scipy.sparse")
reverse_cuthill_mckee: Any = importlib.import_module(
    "scipy.sparse.csgraph"
).reverse_cuthill_mckee

# Predicted dense/sparse operation ratio required for the sparse producer.
SPARSE_COST_RATIO = 64.0
# Fewest remaining coordinates for which the prediction is made.
MIN_PREDICTED_REMAINDER = 512
# Largest S density (upper bound from the product terms) whose pattern is formed.
PREDICTED_DENSITY = 0.125
# Bytes per formed pattern entry (product, symmetrized copy, CSR conversion and the
# envelope arrays, with eight-byte indices) and the fixed cap of that work. The cap
# is the default batched routing allowance, a constant, so that the choice never
# depends on a caller's allowance or debited siblings.
PATTERN_ENTRY_BYTES = 48
# Bytes per stored input entry of C, B and G that the prediction allocates before
# and beside the formed pattern (the column index of each C entry, its mask, and
# the unit values of the three patterns).
INPUT_ENTRY_BYTES = 16
PREDICTION_BYTES = 640 * 2**20


@dataclass(frozen=True)
class Pattern:
    """CSC pointers and row indices of one partition, values unused."""

    shape: tuple[int, int]
    pointers: NDArray[np.integer[Any]]
    rows: NDArray[np.integer[Any]]


@dataclass(frozen=True)
class FillPrediction:
    """The inputs and outcome of one producer choice, for the factor record."""

    sparse: bool
    detail: MappingProxyType[str, object]


def predicted_fill(
    left: Pattern, right: Pattern, remainder: Pattern
) -> FillPrediction | None:
    """The producer choice for S = G - C D^-1 B, or None where none is made.

    ``left`` is C (r x m), ``right`` is B (m x r) and ``remainder`` is G (r x r).
    None means that the prediction does not apply (too small, or S possibly
    dense) and the caller's existing choice stands. The prediction is optional:
    when its own working arrays cannot be allocated it is declined in the same
    way, so that it never ends a fit.
    """
    try:
        return _predicted_fill(left, right, remainder)
    except MemoryError:
        return None


def _predicted_fill(
    left: Pattern, right: Pattern, remainder: Pattern
) -> FillPrediction | None:
    r, m = left.shape
    if r < MIN_PREDICTED_REMAINDER:
        return None
    n = r + m
    c_ptr, c_rows = np.asarray(left.pointers), np.asarray(left.rows)
    g_ptr, g_rows = np.asarray(remainder.pointers), np.asarray(remainder.rows)
    b_ptr, b_rows = np.asarray(right.pointers), np.asarray(right.rows)
    inputs = INPUT_ENTRY_BYTES * (c_rows.size + b_rows.size + g_rows.size) + 64 * n
    if inputs > PREDICTION_BYTES:
        return None
    degree = np.bincount(c_rows, minlength=r) + np.diff(g_ptr)
    keep = degree <= max(16.0, 10.0 * math.sqrt(n))
    dense = r - int(np.count_nonzero(keep))
    size = r - dense
    if size == 0:
        return None
    columns = np.repeat(np.arange(m), np.diff(c_ptr))
    inside = keep[c_rows]
    counts = np.bincount(columns[inside], minlength=m).astype(np.int64)
    terms = int(counts @ counts)
    detail: dict[str, object] = {
        "rule": "rcm_envelope",
        "reduced_dimension": int(r),
        "dense_coordinates": int(dense),
        "product_terms": terms,
    }
    entries = terms + g_rows.size
    if (
        entries > PREDICTED_DENSITY * size * size
        or PATTERN_ENTRY_BYTES * entries + inputs > PREDICTION_BYTES
    ):
        return None
    new = np.cumsum(keep) - 1
    one = np.float32(1.0)
    coupling = sparse.csc_array(
        (
            np.full(int(np.count_nonzero(inside)), one),
            new[c_rows[inside]],
            np.concatenate(([0], np.cumsum(counts))),
        ),
        shape=(size, m),
    )
    del columns, inside, counts
    right_full = sparse.csc_array(
        (np.full(b_rows.size, one), b_rows, b_ptr), shape=right.shape
    )
    g_full = sparse.csc_array(
        (np.full(g_rows.size, one), g_rows, g_ptr), shape=remainder.shape
    )
    selected = np.flatnonzero(keep)
    schur = coupling @ right_full[:, selected] + g_full[selected, :][:, selected]
    del coupling, right_full, g_full
    # With the diagonal stored, every row is nonempty.
    graph = sparse.csr_array(
        schur + schur.T + sparse.eye_array(size, dtype=np.float32, format="csr")
    )
    del schur
    order = reverse_cuthill_mckee(graph, symmetric_mode=True)
    position = np.empty(size, dtype=np.int64)
    position[order] = np.arange(size)
    del order
    first = np.minimum.reduceat(position[graph.indices], graph.indptr[:-1])
    width = (position - first).astype(np.float64)
    work = float(np.sum((width + dense) ** 2)) + float(dense) ** 3 / 3.0
    dense_work = float(r) ** 3 / 3.0
    chosen = SPARSE_COST_RATIO * work <= dense_work
    detail.update(
        {
            "schur_pattern_nnz": int(graph.nnz),
            "envelope_entries": int(width.sum()),
            "predicted_sparse_work": work,
            "dense_work": dense_work,
            "sparse_cost_ratio": SPARSE_COST_RATIO,
            "producer": "sparse" if chosen else "dense",
        }
    )
    return FillPrediction(chosen, MappingProxyType(detail))
