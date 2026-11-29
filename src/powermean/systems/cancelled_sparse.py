"""The actual cancelled negative Jacobian on selected columns, assembled sparse.

``systems.cancelled`` writes ``H = B'[diag(k) - pi sum_g(k .)]B``, ``B = M_C [X, F_R]``,
as a dense matrix. Where the identified coordinates select columns of ``B``
(``exact_selection``), ``T'HT`` is the principal submatrix of ``H`` on them, and its
retained-by-retained part has one entry per pair of retained levels that share a
cancelled group: with short groups it is sparse. This module assembles that same
matrix from the same rows and weights as canonical CSC arrays (sorted row indices,
duplicates summed), without forming any dense ``p x p`` or row-by-level array.

Entries, with ``D u = k u - pi sum_g(k u)`` and ``D' u = k (u - sum_g(pi u))``:

- slopes by slopes, ``X'DX``; retained by slopes, ``F_R' M_C D X``; slopes by
  retained, ``X'D M_C F_R``, by grouped reductions as in ``_slope_blocks``;
- retained by retained, ``F_R' M_C D M_C F_R``, one term per ordered pair ``(i, j)``
  of rows of one group, ``k_i [i = j] - (k_i + k_j - mean k)/c - (pi_i - mean pi)
  (k_j - mean k)``, at the levels of ``i`` and ``j``, as in ``_retained_block``.

The sums are taken in another order than the dense assembly's, so the entries agree
to rounding, not bit for bit. ``pi=None`` omits the group term (the symmetric
``B'diag(k)B`` of the tau = 2 criterion). Nothing here decides a route: the caller
chooses whether to use the matrix. A value that is not representable, or more
ordered pairs than ``pair_limit``, returns None.
"""

from __future__ import annotations

import importlib
from typing import NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean.fe.cancel import center_sorted, pair_position_tiles, segment_sum
from powermean.fe.retained import CenteredDesign
from powermean.model.variance import FloatArray

IndexArray = NDArray[np.intp]


class _Csc(Protocol):
    """The parts of a SciPy CSC array read here."""

    @property
    def data(self) -> FloatArray:
        """Stored values."""
        ...

    @property
    def indices(self) -> NDArray[np.integer]:
        """Row indices."""
        ...

    @property
    def indptr(self) -> NDArray[np.integer]:
        """Column pointers."""
        ...

    def sum_duplicates(self) -> None:
        """Sum duplicate entries and sort the row indices in place."""
        ...


class _Coo(Protocol):
    def tocsc(self) -> _Csc:
        """Convert to CSC; duplicates are summed."""
        ...


class _Sparse(Protocol):
    def coo_array(
        self,
        arg1: tuple[FloatArray, tuple[ArrayLike, ArrayLike]],
        /,
        *,
        shape: tuple[int, int],
    ) -> _Coo:
        """A COO array of ``(data, (rows, cols))``."""
        ...


sparse = cast("_Sparse", importlib.import_module("scipy.sparse"))


class SparseJacobian(NamedTuple):
    """Canonical CSC arrays of a square ``d x d`` matrix (sorted, no duplicates)."""

    size: int
    indptr: IndexArray
    indices: IndexArray
    data: FloatArray

    def matvec(self, values: FloatArray) -> FloatArray:
        """``A v`` from the stored entries."""
        columns = np.repeat(np.arange(self.size), np.diff(self.indptr))
        return np.bincount(
            self.indices, weights=self.data * values[columns], minlength=self.size
        )

    def rmatvec(self, values: FloatArray) -> FloatArray:
        """``A' v`` from the stored entries."""
        columns = np.repeat(np.arange(self.size), np.diff(self.indptr))
        return np.bincount(
            columns, weights=self.data * values[self.indices], minlength=self.size
        )

    def toarray(self) -> FloatArray:
        """A dense C-ordered float64 copy."""
        dense = np.zeros((self.size, self.size), dtype=np.float64)
        columns = np.repeat(np.arange(self.size), np.diff(self.indptr))
        dense[self.indices, columns] = self.data
        return dense


def ordered_pairs(design: CenteredDesign) -> int:
    """``sum_g c_g^2``: the ordered pairs of rows of one cancelled group."""
    counts = design.structure.counts.astype(np.int64)
    return int(counts @ counts)


def sparse_jacobian(
    design: CenteredDesign,
    k: FloatArray,
    pi: FloatArray | None,
    columns: IndexArray,
    *,
    pair_limit: int,
) -> SparseJacobian | None:
    """``T'HT`` on the selected ``columns`` as canonical CSC arrays, or None.

    Parameters
    ----------
    design : CenteredDesign
        The full-column implicit design ``B``.
    k, pi : ndarray, ndarray or None
        Sorted row weights of the negative Jacobian; ``pi=None`` omits the group term.
    columns : ndarray
        The full columns that the identified coordinates select, in coordinate order.
    pair_limit : int
        The most ordered pairs of rows of one group whose terms are formed.

    Returns
    -------
    SparseJacobian or None
        Column ``j`` equals, in exact arithmetic, ``T'H(T e_j)`` of
        ``CancelledState.jac_vec``. None where the pairs exceed ``pair_limit`` or a
        value is not representable; nothing is raised for either.
    """
    if ordered_pairs(design) > pair_limit:
        return None
    p, d = design.n_columns, int(columns.size)
    position = np.full(p, -1, dtype=np.intp)
    position[columns] = np.arange(d, dtype=np.intp)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rows, cols, values = _entries(design, k, pi, position)
    except FloatingPointError:
        return None
    data = np.concatenate(values)
    if not np.isfinite(data).all():
        return None
    matrix = sparse.coo_array(
        (data, (np.concatenate(rows), np.concatenate(cols))), shape=(d, d)
    ).tocsc()
    matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all():
        return None
    return SparseJacobian(
        d,
        np.asarray(matrix.indptr, dtype=np.intp),
        np.asarray(matrix.indices, dtype=np.intp),
        np.asarray(matrix.data, dtype=np.float64),
    )


def _kept(
    position: IndexArray, row: IndexArray, col: IndexArray, value: FloatArray
) -> tuple[IndexArray, IndexArray, FloatArray]:
    """The entries whose full row and column are both selected, as coordinates."""
    i, j = position[row], position[col]
    keep = (i >= 0) & (j >= 0)
    return i[keep], j[keep], value[keep]


def _entries(
    design: CenteredDesign,
    k: FloatArray,
    pi: FloatArray | None,
    position: IndexArray,
) -> tuple[list[IndexArray], list[IndexArray], list[FloatArray]]:
    structure, x, slopes = design.structure, design.centered_slopes, design.n_slopes
    codes = structure.sorted_codes
    rows: list[IndexArray] = []
    cols: list[IndexArray] = []
    values: list[FloatArray] = []

    def add(row: IndexArray, col: IndexArray, value: FloatArray) -> None:
        found = _kept(position, row, col, value)
        rows.append(found[0])
        cols.append(found[1])
        values.append(found[2])

    forward = k[:, None] * x
    adjoint = forward
    if pi is not None and slopes:
        adjoint = k[:, None] * (x - segment_sum(structure, pi[:, None] * x)[codes])
        forward = forward - pi[:, None] * segment_sum(structure, forward)[codes]
    if slopes:
        block = x.T @ forward
        grid_r, grid_c = np.meshgrid(
            np.arange(slopes, dtype=np.intp),
            np.arange(slopes, dtype=np.intp),
            indexing="ij",
        )
        add(grid_r.ravel(), grid_c.ravel(), block.ravel())
    blocks = tuple(
        zip(
            structure.retained_sorted_codes,
            design.block_starts,
            structure.block_sizes,
            strict=True,
        )
    )
    if slopes and blocks:
        centered_forward = center_sorted(structure, forward)
        centered_adjoint = (
            centered_forward if pi is None else center_sorted(structure, adjoint)
        )
        for level_codes, start, size in blocks:
            levels = start + np.arange(size, dtype=np.intp)
            for column in range(slopes):
                fixed = np.full(size, column, dtype=np.intp)
                add(
                    levels,
                    fixed,
                    np.bincount(
                        level_codes,
                        weights=centered_forward[:, column],
                        minlength=size,
                    ),
                )
                add(
                    fixed,
                    levels,
                    np.bincount(
                        level_codes,
                        weights=centered_adjoint[:, column],
                        minlength=size,
                    ),
                )
    if not blocks:
        return rows, cols, values
    counts = structure.counts
    mean_k = segment_sum(structure, k) / counts
    mean_pi = None if pi is None else segment_sum(structure, pi) / counts
    for left, right in pair_position_tiles(structure):
        group = codes[left]
        k_mean = mean_k[group]
        weight = (k_mean - k[left] - k[right]) / counts[group]
        if pi is not None and mean_pi is not None:
            weight -= (pi[left] - mean_pi[group]) * (k[right] - k_mean)
        weight += np.where(left == right, k[left], 0.0)
        for row_codes, row_start, _ in blocks:
            row = row_start + row_codes[left]
            for col_codes, col_start, _ in blocks:
                add(row, col_start + col_codes[right], weight)
    return rows, cols, values
