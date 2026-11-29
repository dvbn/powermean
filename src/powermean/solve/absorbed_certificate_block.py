"""Analytical incidence-block factors with full-system actions and diagnostics.

The author's 4 November 2026 analytical-system exception to M1.14 permits a
different elimination order, not different equations, thresholds or inference.
For A = [[D, B], [C, G]], D is one kept categorical block's exact diagonal.
Store C/D, B and D and factor only G - (C/D) B. No full block L/U or inverse
is materialized. Both adjoint actions include the eliminated right-hand side.
The ordinary and curvature matrices are prepared and factored independently.

Any number/topology of admitted blocks is allowed. A reduction is attempted
only if the selected principal block is diagonal and invertible. Ordinary
systems may use a directly constructed dense remainder; fixed-width column
batches form it without ever storing the full sparse Schur product. Explicit
private allowances constrain that producer. Default aligned compact final
factors use the accounted workspace itself. When the stored-entry rule declines
a curvature system whose eliminated diagonal is positive, the same producer
forms its exactly symmetric remainder for dense Cholesky. Where the predicted
fill of the remainder's factor is low
(:mod:`powermean.solve.schur_fill`, from the partition patterns only), both
kinds take the sparse remainder and SuperLU instead, whatever the allowance.
The existing stored-entry rule remains for the sparse producer
and for merit; these are optimization
eligibility tests, not new fit refusals or public resource limits. Other cases
use the original factor before attempting reduction. An allocation failure in
the default compact dense route returns to the full sparse factor. A numerical
failure of the selected reduced factor retains its original verdict.
Rank/support and full-system gates retain their full coordinate meaning.
Partitioned geometry supplies D/C/B/G directly; rich full matrices remain available
by lossless detached materialization. No full joint CSC is constructed merely to
slice these same partitions back out.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from powermean.data.accounting import frozen_index
from powermean.fe.reductions import immutable_array
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_factor import (
    Calls,
    CscView,
    FactorKind,
    FactorRecord,
    FactorStatus,
    SuperLU,
    factor_record,
    factor_side,
    factorized,
    index_width,
    sparse,
)
from powermean.solve.absorbed_certificate_geometry import (
    FEGeometry,
    scaled_curvature,
    symmetric_mean,
)
from powermean.solve.absorbed_dense_factor import (
    DENSE_WORKSPACE_BYTES,
    REFINE_CHUNK,
    SCHUR_BATCH_COLUMNS,
    SCHUR_WORKSPACE_BYTES,
    DenseCholesky,
    DenseLU,
    batched_schur_workspace_bytes,
    dense_cholesky,
    dense_factorized,
    scoped_buffers,
    scoped_siblings,
    workspace_bytes,
)
from powermean.solve.compact_matrix import CompactMatrix, CscStorage, matrix_nnz
from powermean.solve.schur_fill import (
    MIN_PREDICTED_REMAINDER,
    FillPrediction,
    Pattern,
    predicted_fill,
)
from powermean.solve.sparse_matrix import SparseMatrix

Block = tuple[int, int]
_CSC_ARRAY = sparse.csc_array
# Unpivoted elimination of D is admitted for an ordinary system only when its
# Schur terms grow by at most this factor over the largest stored |A_ij|
# (_stable_elimination). Realistic systems stay near 1; SPD systems never exceed 1.
_MAX_ELIMINATION_GROWTH = 16.0
# Recovering an eliminated coordinate, x_k = (b_k - B_k x_r) / d_k, loses about
# kappa_k u relative accuracy, kappa_k = (|b_k| + |B_k||x_r|) / |b_k - B_k x_r|.
# Above _CANCELLATION the ordinary solve is refined with an accurately computed
# residual (BlockFactor.solve); _CONSISTENT bounds the accepted next correction.
_CANCELLATION = 2.0**26
_UNIT_ROUNDOFF = 2.0**-53
_CONSISTENT = 2.0**5 * _UNIT_ROUNDOFF


class _Csc(CscView, Protocol):
    """Sparse operations used to extract and multiply the small block system."""

    @property
    def shape(self) -> tuple[int, int]:
        """Matrix dimensions."""
        ...

    def transpose(self) -> _Csc:
        """The transpose for an adjoint action."""
        ...

    def __getitem__(self, key: object) -> _Csc:
        """A detached sparse submatrix."""
        ...

    def __matmul__(self, other: object) -> object:
        """A sparse matrix or dense RHS product."""
        ...

    def __sub__(self, other: object) -> _Csc:
        """A sparse matrix difference."""
        ...

    def sum_duplicates(self) -> None:
        """Canonicalize duplicate stored entries."""
        ...

    def sort_indices(self) -> None:
        """Sort rows in each column."""
        ...

    def toarray(self, order: str = "F") -> FloatArray:
        """A private dense representation with the requested storage order."""
        ...

    def eliminate_zeros(self) -> None:
        """Remove exactly zero entries, without a numerical threshold."""
        ...


def elimination_block(geometry: FEGeometry) -> Block | None:
    """Largest contiguous kept categorical block, with deterministic tie order.

    Exact-rank/gauge selection already occurred in the admitted basis. Dropped
    references/dependent levels stay dropped; no topology or rank is inferred.
    """
    selected = None
    count = 0
    for position in geometry.basis.positions:
        kept = position[position >= 0]
        if kept.size <= count:
            continue
        first, stop = int(kept[0]), int(kept[-1]) + 1
        if np.array_equal(kept, np.arange(first, stop, dtype=np.intp)):
            selected = (geometry.n_slopes + first, geometry.n_slopes + stop)
            count = int(kept.size)
    return selected


@dataclass(frozen=True)
class _Parts:
    """Only the live diagonal/couplings and small unfactored remainder."""

    block: Block
    remaining: IndexArray
    diagonal: FloatArray
    left: _Csc
    right: _Csc
    remainder: _Csc
    dense_workspace: int = 0
    dense_allowance: int = 0
    dense_siblings: int = 0
    # The undivided coupling C of an ordinary system, for its accurate residual.
    coupling: _Csc | None = None
    # The fill-aware producer choice, when it was made (schur_fill).
    fill: FillPrediction | None = None


def _panel_entries(pointers: IndexArray, size: int) -> int:
    """The largest stored-entry count of one column batch, from CSC pointers."""
    starts = np.arange(0, size, SCHUR_BATCH_COLUMNS)
    stops = np.minimum(starts + SCHUR_BATCH_COLUMNS, size)
    return int(np.max(pointers[stops] - pointers[starts], initial=0))


def _direct_workspace(
    sizes: tuple[int, int, int, int],
    *,
    compact: bool,
    allowance: int | None,
    batch_entries: int | None = None,
    symmetric: bool = False,
    live: int = 0,
    transpose_only: bool = False,
    largest_partition_entries: int | None = None,
) -> int:
    """The accounted bytes of the batched producer, or 0 above an explicit limit."""
    n, r, entries, couplings = sizes
    workspace = batched_schur_workspace_bytes(
        n,
        r,
        entries,
        couplings,
        compact=compact,
        batch_entries=batch_entries,
        symmetric=symmetric,
        live=live,
        transpose_only=transpose_only,
        largest_partition_entries=largest_partition_entries,
    )
    return workspace if allowance is None or workspace <= allowance else 0


def _pattern(matrix: _Csc | CscStorage) -> Pattern:
    """The CSC pattern of one partition, sharing its index buffers."""
    if isinstance(matrix, CscStorage):
        return Pattern(matrix.shape, matrix.pointers.view(), matrix.rows.view())
    return Pattern(matrix.shape, matrix.indptr, matrix.indices)


def _stable_elimination(
    diagonal: FloatArray, left: _Csc, right: _Csc, largest: float
) -> bool:
    """Whether eliminating D without pivoting is backward stable for both actions.

    For A = [[D, B], [C, G]] the block LU factors are L = [[I, 0], [C/D, I]] and
    U = [[D, B], [0, S]], S = G - (C/D) B. |L||U| equals |A| except in the
    remainder block, where it is at most |G| + 2P with P = |C||D|^-1|B|, so the
    componentwise LU error bound (Higham, Accuracy and Stability, Theorem 9.3)
    holds relative to |A| up to the growth of P. By Cauchy-Schwarz
    P_ij <= sqrt(alpha_i beta_j) with alpha_i = sum_k C_ik^2/|d_k| and
    beta_j = sum_k B_kj^2/|d_k|. Require both maxima at most
    _MAX_ELIMINATION_GROWTH times the largest stored |A_ij|. For SPD A,
    alpha_i = (C D^-1 C')_ii = G_ii - S_ii < G_ii: the test passes up to rounding; a
    signed D can cancel while its couplings stay O(1). The test reads only the
    coupling values (``left`` holds C/D, ``right`` holds B) and chooses a route;
    a declined system keeps the original fully pivoted sparse LU.
    """
    r = left.shape[0]
    root = np.sqrt(np.abs(diagonal))
    with np.errstate(all="ignore"):
        terms = np.repeat(root, np.diff(left.indptr))
        terms *= left.data
        terms *= terms
        alpha = np.bincount(left.indices, weights=terms, minlength=r)
        del terms
        terms = right.data / root[right.indices]
        terms *= terms
        columns = np.repeat(np.arange(r), np.diff(right.indptr))
        beta = np.bincount(columns, weights=terms, minlength=r)
        del terms, columns
        bound = _MAX_ELIMINATION_GROWTH * largest
        # A NaN or overflowed term fails the comparison and so declines.
        return bool(np.all(alpha <= bound) and np.all(beta <= bound))


def _largest_entry(*values: FloatArray) -> float:
    """The largest stored |A_ij| over the given partition values, without a copy."""
    return max(
        max(float(np.max(v, initial=0.0)), -float(np.min(v, initial=0.0)))
        for v in values
    )


def _parts(
    matrix: SparseMatrix | CompactMatrix,
    block: Block | None,
    *,
    ordinary: bool = False,
    curvature: bool = False,
    allowance: int | None = DENSE_WORKSPACE_BYTES,
    live: int = 0,
    transpose_only: bool = False,
    certificate_workspace: bool = False,
) -> _Parts | None:
    """Check structural/resource eligibility before any reduced factor attempt.

    Ordinary systems may use the batched direct producer subject to an explicit
    ``allowance``. A curvature system keeps the stored-entry rule; when that rule
    declines, a positive-diagonal system may use the batched symmetric producer.
    The full CSC route uses its default allowance when none was specified.
    Where either producer is eligible and the pattern-only fill prediction
    (:func:`~powermean.solve.schur_fill.predicted_fill`) finds that the
    remainder stays sparse, the sparse remainder is factored by SuperLU instead,
    independently of ``allowance``; the compact route predicts from the raw
    partitions, so the ordinary and curvature kinds of a point choose alike.
    ``live`` counts the bytes of the caller's sibling owners in that ledger.
    """
    if isinstance(matrix, CompactMatrix):
        return _compact_parts(
            matrix,
            block,
            ordinary=ordinary,
            curvature=curvature,
            allowance=allowance,
            live=live,
            transpose_only=transpose_only,
            certificate_workspace=certificate_workspace,
        )
    if allowance is None:
        allowance = SCHUR_WORKSPACE_BYTES
    if block is None or matrix.shape[0] != matrix.shape[1]:
        return None
    n = matrix.shape[0]
    start, stop = block
    if not 0 <= start < stop <= n:
        return None
    r = n - (stop - start)
    square = r * r > matrix.data.size
    eligible = ordinary or (curvature and square)
    workspace = (
        _direct_workspace(
            (n, r, matrix.data.size, matrix.data.size - (stop - start)),
            compact=False,
            allowance=allowance,
            symmetric=not ordinary,
            live=live,
            transpose_only=transpose_only,
        )
        if eligible
        else 0
    )
    if not workspace and square and not (eligible and r >= MIN_PREDICTED_REMAINDER):
        return None
    lo, hi = matrix.indptr[start], matrix.indptr[stop]
    rows = matrix.indices[lo:hi]
    cols = np.repeat(np.arange(start, stop), np.diff(matrix.indptr[start : stop + 1]))
    inside = (rows >= start) & (rows < stop)
    full = cast(
        "_Csc",
        sparse.csc_array(
            (matrix.data, matrix.indices, matrix.indptr), shape=matrix.shape
        ),
    )
    diagonal = np.array(full.diagonal()[start:stop], dtype=np.float64)
    if (
        np.any(rows[inside] != cols[inside])
        or np.any(diagonal == 0)
        or not np.isfinite(diagonal).all()
    ):
        return None
    remaining = np.concatenate((np.arange(start), np.arange(stop, n))).astype(np.intp)
    columns = full[:, remaining]
    right, remainder = columns[start:stop, :], columns[remaining, :]
    left = full[:, start:stop][remaining, :]
    fill = (
        predicted_fill(_pattern(left), _pattern(right), _pattern(remainder))
        if eligible
        else None
    )
    if fill is not None and fill.sparse:
        workspace = 0
    elif (not workspace and square) or (
        workspace and not ordinary and np.any(diagonal <= 0)
    ):
        return None
    coupling = None
    if ordinary:
        coupling = left
        left = cast(
            "_Csc",
            sparse.csc_array(
                (coupling.data.copy(), coupling.indices, coupling.indptr),
                shape=coupling.shape,
            ),
        )
    with np.errstate(all="ignore"):
        left.data[:] /= np.repeat(diagonal, np.diff(left.indptr))
    if ordinary and not _stable_elimination(
        diagonal, left, right, _largest_entry(matrix.data)
    ):
        return None
    return _Parts(
        block,
        remaining,
        diagonal,
        left,
        right,
        remainder,
        workspace,
        allowance if workspace else 0,
        live if workspace else 0,
        coupling,
        fill,
    )


def _compact_parts(
    matrix: CompactMatrix,
    block: Block | None,
    *,
    ordinary: bool = False,
    curvature: bool = False,
    allowance: int | None = DENSE_WORKSPACE_BYTES,
    live: int = 0,
    transpose_only: bool = False,
    certificate_workspace: bool = False,
) -> _Parts | None:
    """Select the producer from raw metadata before allocating scaled partitions."""
    raw = matrix.raw
    if block != raw.block:
        return _parts(
            matrix.materialize(),
            block,
            ordinary=ordinary,
            curvature=curvature,
            allowance=allowance,
            live=live,
            transpose_only=transpose_only,
        )
    n, r = matrix.shape[0], raw.remainder.shape[0]
    # Only ordinary scaling shares the raw sparse pattern used by this bound.
    ordinary = ordinary and matrix.kind != "curvature"
    curvature = curvature and matrix.kind == "curvature"
    borrow = type(matrix) is CompactMatrix and sparse.csc_array is _CSC_ARRAY
    workspace = 0
    if ordinary:
        largest = (
            max(raw.left.nnz, raw.right.nnz, raw.remainder.nnz)
            if certificate_workspace
            and borrow
            and all(type(p) is CscStorage for p in (raw.left, raw.right, raw.remainder))
            else None
        )
        workspace = _direct_workspace(
            (n, r, raw.nnz, raw.left.nnz + raw.right.nnz),
            compact=True,
            allowance=allowance,
            batch_entries=_panel_entries(raw.right.pointers.view(), r),
            live=live,
            transpose_only=transpose_only,
            largest_partition_entries=largest,
        )
    # One pattern-only choice for every kind of this point: the raw partitions.
    fill = (
        predicted_fill(_pattern(raw.left), _pattern(raw.right), _pattern(raw.remainder))
        if ordinary
        else None
    )
    if fill is not None and fill.sparse:
        workspace = 0
    elif ordinary and not workspace and r * r > raw.nnz:
        return None
    parts = matrix.parts
    remaining, diagonal = parts.remaining.view(), parts.diagonal.view()
    if not ordinary and r * r > matrix.nnz:
        if curvature and np.all(diagonal > 0) and np.isfinite(diagonal).all():
            fill = predicted_fill(
                _pattern(raw.left), _pattern(raw.right), _pattern(raw.remainder)
            )
            partitions = (parts.left, parts.right, parts.remainder)
            compact = (
                certificate_workspace
                and borrow
                and all(type(p) is CscStorage for p in partitions)
            )
            # The scaled curvature pattern can grow when paired.
            pattern = parts if compact else raw
            couplings = pattern.left.nnz + pattern.right.nnz
            workspace = (
                0
                if fill is not None and fill.sparse
                else _direct_workspace(
                    (n, r, max(raw.nnz, matrix.nnz), couplings),
                    compact=compact,
                    allowance=allowance,
                    batch_entries=_panel_entries(pattern.right.pointers.view(), r),
                    symmetric=True,
                    live=live,
                )
            )
        if not workspace and not (fill is not None and fill.sparse):
            return None
    if np.any(diagonal == 0) or not np.isfinite(diagonal).all():
        return None

    def scipy_partition(storage: CscStorage, *, divide: bool = False) -> _Csc:
        """Share immutable buffers when only the divided coupling needs a copy."""
        stored = storage.matrix
        if borrow and type(storage) is CscStorage:
            data = stored.data.copy() if divide else stored.data
            indices, pointers = stored.indices, stored.indptr
        else:
            data = np.array(stored.data, copy=True)
            indices = np.array(stored.indices, copy=True)
            pointers = np.array(stored.indptr, copy=True)
        return cast(
            "_Csc", sparse.csc_array((data, indices, pointers), shape=stored.shape)
        )

    left = scipy_partition(parts.left, divide=True)
    coupling = scipy_partition(parts.left) if ordinary else None
    right, remainder = (scipy_partition(p) for p in (parts.right, parts.remainder))
    with np.errstate(all="ignore"):
        left.data[:] /= np.repeat(diagonal, np.diff(left.indptr))
    if ordinary and not _stable_elimination(
        diagonal,
        left,
        right,
        _largest_entry(
            diagonal,
            parts.left.values.view(),
            right.data,
            remainder.data,
        ),
    ):
        return None
    budget = max(SCHUR_WORKSPACE_BYTES, workspace) if allowance is None else allowance
    return _Parts(
        parts.block,
        remaining,
        diagonal,
        left,
        right,
        remainder,
        workspace,
        budget if workspace else 0,
        live if workspace else 0,
        coupling,
        fill,
    )


def distinct_bytes(
    arrays: list[np.ndarray], exclude: list[np.ndarray] | tuple[()] = ()
) -> int:
    """Bytes of the distinct base buffers of ``arrays`` not shared with ``exclude``.

    For the sibling-owner term of a Schur ledger: what an independently held
    object keeps alive beyond the buffers already counted for the system itself.
    """
    seen: dict[int, int] = {}
    for array in arrays:
        base = array
        while isinstance(base.base, np.ndarray):
            base = base.base
        if any(np.shares_memory(base, other) for other in exclude):
            continue
        seen[base.__array_interface__["data"][0]] = int(base.nbytes)
    return sum(seen.values())


def factor_bytes(
    record: FactorRecord,
    factor: object,
    exclude: list[np.ndarray] | tuple[()] = (),
) -> int:
    """Bytes a returned ordinary/curvature factor keeps alive beyond ``exclude``.

    A SciPy SuperLU exposes no buffers without copying them, so its L and U
    count by their recorded stored entries (a value and a row index each) plus
    its two permutations. A block factor also counts its undivided coupling and
    remainder and, after a fallback, the pivoted LU beside the reduced factor.
    """
    arrays: list[np.ndarray] = []
    reduced: object = factor
    fallback = 0
    if isinstance(factor, BlockFactor):
        arrays += [factor.diagonal, factor.remaining, factor.perm_r, factor.perm_c]
        for part in (factor.left, factor.right, factor.coupling, factor.remainder):
            if part is not None:
                arrays += [part.data, part.indices, part.indptr]
        state = factor._state[0]
        if state is not None:
            fallback += int(cast("int", state.detail["fallback_lu_bytes"]))
        reduced, record = factor.reduced, factor.reduced_record or record
    native = fallback
    if isinstance(reduced, DenseLU):
        arrays += [reduced.lu, reduced.piv, reduced.perm_r, reduced.perm_c]
    elif isinstance(reduced, DenseCholesky):
        arrays.append(reduced.values)
    elif reduced is not None:
        stored = int(record.l_nnz or 0) + int(record.u_nnz or 0)
        size = 0 if record.perm_r is None else int(record.perm_r.size)
        native += 12 * stored + 8 * size
    return distinct_bytes(arrays, exclude) + native


def _product(matrix: _Csc, values: FloatArray) -> FloatArray:
    """A sparse vector or matrix action, with its original RHS shape."""
    return np.asarray(matrix @ values, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class BlockFactor:
    """A full operator backed by one diagonal block and a reduced factor.

    L/U nonzero diagnostics refer to the implicit full block factors. Only the
    reduced factor and the two sparse couplings are materialized; provenance
    separately records their counts and the actual reduced splu call. Current
    dense factor records its own call and leaves L/U counts unavailable.
    Ordinary dense LU supplies final/certificate ordinary actions; eligible
    curvature uses the approved Cholesky verdict and whitening action.
    """

    block: Block
    remaining: IndexArray
    diagonal: FloatArray
    left: _Csc
    right: _Csc
    reduced: SuperLU | DenseLU | DenseCholesky | None
    reduced_record: FactorRecord | None
    perm_r: NDArray[np.intc]
    perm_c: NDArray[np.intc]
    # Ordinary factors only: the undivided coupling C and remainder G for the
    # accurate residual, and the original full matrix for a pivoted fallback.
    coupling: _Csc | None = None
    remainder: _Csc | None = None
    source: Callable[[], SparseMatrix] | None = None
    transpose_only: bool = False
    _checked: list[object] = field(default_factory=list, repr=False)
    # The ordinary backend: None (the reduced factor) or one immutable
    # _Fallback (the pivoted LU, or a refusal when its factor is None). Each
    # solve reads it once; it changes once, by one assignment under _lock.
    _state: list[_Fallback | None] = field(default_factory=lambda: [None], repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def solve(self, rhs: FloatArray, trans: str = "N") -> FloatArray:
        """Full A or A.T solve for a vector or any matrix RHS, including K=0.

        An ordinary factor checks each solve for cancellation in the recovery of
        the eliminated coordinates. Unpivoted elimination of D is only normwise
        stable, and x_k = (b_k - B_k x_r) / d_k (T: b_k / d_k - (C/D)_k' x_r)
        carries relative error up to about kappa_k u, kappa_k the ratio of
        |b_k| + |B_k||x_r| to |b_k - B_k x_r|, whatever x_r's own accuracy. If
        every kappa_k <= _CANCELLATION the solution is returned unchanged. Else
        one refinement step runs in the original system with a residual formed
        by error-free products and compensated sums, so that the correction
        carries x_r beyond working precision; a second accurate residual and
        correction d2 then estimate the refined solution's error, and it is
        accepted only if every component is within _CONSISTENT of x1 (see
        :meth:`_refined`): every returned component then has relative error at
        most about _CONSISTENT. Otherwise the original fully pivoted sparse LU is
        built once and published as the backend (:meth:`_fall_back`); the
        reduced factor is kept beside it, unchanged and counted, so that a solve
        holding the earlier snapshot stays valid. This and every later solve
        use the pivoted LU; if that LU fails (the base would have refused the
        system) the refusal is terminal and every solve returns NaN. A
        non-finite RHS is returned unchecked.
        """
        if self.transpose_only and trans == "N":
            raise ValueError("this block factor allows only transposed solves")
        rhs = np.asarray(rhs, dtype=np.float64)
        n = self.diagonal.size + self.remaining.size
        if rhs.ndim not in (1, 2) or rhs.shape[0] != n:
            raise ValueError("the block factor RHS has another full dimension")
        if trans not in ("N", "T"):
            raise ValueError("the block factor supports N and T actions")
        if rhs.ndim == 2 and rhs.shape[1] == 0:
            return np.empty_like(rhs)
        state = self._state[0]
        if state is not None:
            return _served(state, rhs, trans)
        x, kappa = self._recovered(rhs, trans)
        if (
            self.remainder is None
            or kappa <= _CANCELLATION
            or not np.isfinite(rhs).all()
        ):
            return x
        refined = self._refined(rhs, x, trans)
        if refined is not None:
            return refined
        return _served(self._fall_back(kappa, state), rhs, trans)

    @property
    def fallback(self) -> SuperLU | None:
        """The fully pivoted LU that replaced the reduced factor, if any."""
        state = self._state[0]
        return None if state is None else state.factor

    @property
    def fallback_detail(self) -> MappingProxyType[str, object] | None:
        """Provenance of a fallback: its record, outcome and the bytes alive."""
        state = self._state[0]
        return None if state is None else state.detail

    @property
    def backend(self) -> str:
        """What serves ordinary solves: diagonal_schur, pivoted_lu or refused."""
        state = self._state[0]
        if state is None:
            return "diagonal_schur"
        return "refused" if state.factor is None else "pivoted_lu"

    def current_record(self, record: FactorRecord) -> FactorRecord:
        """``record`` with the backend and its bytes once a fallback occurred."""
        state = self._state[0]
        if state is None:
            return record
        call = dict(record.call or {})
        call["backend"] = self.backend
        call["fallback"] = state.detail
        return replace(record, call=MappingProxyType(call))

    @property
    def refinements(self) -> int:
        """How many solves of this factor were refined and accepted."""
        return sum(1 for item in self._checked if item == "refined")

    def _recovered(self, rhs: FloatArray, trans: str) -> tuple[FloatArray, float]:
        """The block elimination of op(A) x = rhs and its largest kappa_k.

        kappa is 0 when the factor is not checked or nothing was eliminated
        through the reduced factor, and infinite where |b_k - B_k x_r| is 0 but
        not its terms.
        """
        start, stop = self.block
        b = rhs[start:stop]
        d = self.diagonal if rhs.ndim == 1 else self.diagonal[:, None]
        eliminated = b / d
        out = np.empty_like(rhs)
        if self.reduced is None:
            out[start:stop] = eliminated
            return out, 0.0
        reduced_rhs = rhs[self.remaining] - (
            _product(self.left, b)
            if trans == "N"
            else _product(self.right.transpose(), eliminated)
        )
        x = self.reduced.solve(reduced_rhs, trans=trans)
        out[self.remaining] = x
        if trans == "N":
            numerator = b - _product(self.right, x)
            out[start:stop] = numerator / d
        else:
            out[start:stop] = eliminated - _product(self.left.transpose(), x)
        if self.remainder is None:
            return out, 0.0
        with np.errstate(all="ignore"):
            if trans == "N":
                terms = np.abs(b) + _product(_absolute(self.right), np.abs(x))
                size = np.abs(numerator)
            else:
                terms = np.abs(eliminated) + _product(
                    _absolute(self.left).transpose(), np.abs(x)
                )
                size = np.abs(out[start:stop])
            ratio = np.where(terms == 0, 0.0, terms / size)
        worst = float(np.max(ratio, initial=0.0))
        return out, worst if not math.isnan(worst) else math.inf

    def _refined(self, rhs: FloatArray, x: FloatArray, trans: str) -> FloatArray | None:
        """One accurate-residual refinement step, checked by a second one.

        x1 = x + d1 with d1 the reduced solve of the accurate residual of x; d2
        the reduced solve of the accurate residual of x1 estimates x - x1 (to
        second order). A recovered component of d2 is itself uncertain by about
        u times its recovery scale w2, however much it cancels, so it is
        accepted when |d2_k| + 4 u w2_k <= _CONSISTENT |x1_k| + 16 u^2 w1_k, and
        a remaining component when |d2_j| <= _CONSISTENT |x1_j| + 16 u^2 w1_j.
        """
        start, stop = self.block
        with np.errstate(all="ignore"):
            first = self._accurate_residual(rhs, x, trans)
            if first is None:
                return None
            refined = x + self._recovered(first, trans)[0]
            if not np.isfinite(refined).all():
                return None
            second = self._accurate_residual(rhs, refined, trans)
            if second is None:
                return None
            estimate = self._recovered(second, trans)[0]
            if not np.isfinite(estimate).all():
                return None
            uncertainty = np.zeros_like(estimate)
            uncertainty[start:stop] = (
                4
                * _UNIT_ROUNDOFF
                * self._recovery_scale(second, estimate, trans)[start:stop]
            )
            floor = 16 * _UNIT_ROUNDOFF**2 * self._recovery_scale(rhs, refined, trans)
            accepted = np.abs(estimate) + uncertainty <= (
                _CONSISTENT * np.abs(refined) + floor
            )
        if not bool(accepted.all()):
            return None
        self._checked.append("refined")
        return refined

    def _recovery_scale(self, rhs: FloatArray, x: FloatArray, trans: str) -> FloatArray:
        """(|b_k| + |B_k||x_r|) / |d_k| for eliminated, |x|_inf for the rest."""
        start, stop = self.block
        d = np.abs(self.diagonal if rhs.ndim == 1 else self.diagonal[:, None])
        tail = np.abs(x[self.remaining])
        scale = np.empty_like(x)
        if trans == "N":
            head = _product(_absolute(self.right), tail)
            scale[start:stop] = (np.abs(rhs[start:stop]) + head) / d
        else:
            head = _product(_absolute(self.left).transpose(), tail)
            scale[start:stop] = np.abs(rhs[start:stop]) / d + head
        scale[self.remaining] = np.max(np.abs(x), axis=0, initial=0.0)
        return scale

    def _accurate_residual(
        self, rhs: FloatArray, x: FloatArray, trans: str
    ) -> FloatArray | None:
        """The residual b - op(A) x from the stored values, in about twice binary64.

        Each product is split exactly (Dekker) and every row is summed by a
        cascaded TwoSum reduction, so the rounded residual has error at most
        u |r| + O(u^2) (|op(A)||x| + |b|). None where a value is out of range.
        """
        if rhs.ndim == 1:
            return self._residual_column(rhs, x, trans)
        found = [
            self._residual_column(rhs[:, j], x[:, j], trans)
            for j in range(rhs.shape[1])
        ]
        if any(f is None for f in found):
            return None
        return np.stack(cast("list[FloatArray]", found), axis=1)

    def _residual_column(
        self, b: FloatArray, x: FloatArray, trans: str
    ) -> FloatArray | None:
        """One column of :meth:`_accurate_residual`."""
        assert self.coupling is not None
        assert self.remainder is not None
        start, stop = self.block
        head, tail = x[start:stop], x[self.remaining]
        hi = np.array(b, dtype=np.float64, copy=True)
        lo = np.zeros_like(hi)
        eliminated = np.arange(start, stop)
        view = _rows if trans == "N" else _columns
        pieces = (
            (eliminated, self.right if trans == "N" else self.coupling, tail),
            (self.remaining, self.coupling if trans == "N" else self.right, head),
            (self.remaining, self.remainder, tail),
        )
        dh, dl = _two_product(self.diagonal, head)
        _accumulate(hi, lo, eliminated, -dh, -dl)
        for rows, matrix, values in pieces:
            # One row view at a time, its rows in bounded chunks.
            pointers, indices, data = view(matrix)
            for first, stop_row in _chunks(pointers):
                lo_entry, hi_entry = pointers[first], pointers[stop_row]
                ph, pl = _segment_dot(
                    pointers[first : stop_row + 1] - lo_entry,
                    indices[lo_entry:hi_entry],
                    data[lo_entry:hi_entry],
                    values,
                )
                _accumulate(hi, lo, rows[first:stop_row], -ph, -pl)
            del pointers, indices, data
        found = hi + lo
        return found if np.isfinite(found).all() else None

    def _fall_back(self, kappa: float, seen: _Fallback | None) -> _Fallback:
        """Move to the original fully pivoted LU once, under the lock.

        The first solve to arrive builds it; a solve that observed the reduced
        backend and arrives later uses whatever state was published. The
        reduced factor is kept (no field changes), so both are alive and
        counted. A failed LU is a terminal refusal for every later solve.
        """
        with self._lock:
            current = self._state[0]
            if current is not seen:
                assert current is not None
                return current
            kept = factor_bytes(self.reduced_record or _UNRECORDED, self)
            if self.source is None:
                record = factor_record("ordinary", "refused", "no original matrix")
                factor = None
            else:
                full = self.source()
                record, factor = factorized(full, "ordinary")
                del full
            lu_bytes = 0
            if factor is not None:
                size = 0 if record.perm_r is None else int(record.perm_r.size)
                lu_bytes = 12 * (int(record.l_nnz or 0) + int(record.u_nnz or 0))
                lu_bytes += 8 * size
            detail = _fallback_detail(
                record, kappa, kept, lu_bytes=lu_bytes, failed=factor is None
            )
            state = _Fallback(factor, detail)
            self._state[0] = state
            return state

    def curvature_reason(self, *, kind: FactorKind = "curvature") -> str:
        """Full implicit-factor finite/pivot checks, not reduced SPD alone.

        A returned dense Cholesky has no off-diagonal pivot. Its implicit LDL
        diagonal is recorded in natural order; dpotrf failures never get here.
        """
        if not np.array_equal(self.perm_r, self.perm_c):
            of_merit = " of the merit" if kind == "merit" else ""
            return f"a threshold-zero off-diagonal pivot{of_merit} (perm_r != perm_c)"
        arrays = [self.diagonal, self.left.data, self.right.data]
        record = self.reduced_record
        if isinstance(self.reduced, DenseCholesky):
            arrays.append(self.reduced.values)
        elif isinstance(self.reduced, DenseLU):
            raise TypeError("the ordinary dense LU supplies no curvature test")
        elif self.reduced is not None:
            arrays.extend(
                (
                    factor_side(self.reduced, "L").data,
                    factor_side(self.reduced, "U").data,
                )
            )
        if not all(np.isfinite(values).all() for values in arrays):
            return f"the {kind} factor holds a value that is not finite"
        if np.any(self.diagonal <= 0) or (
            record is not None
            and (record.diagonal is None or np.any(record.diagonal <= 0))
        ):
            subject = "merit metric" if kind == "merit" else "curvature"
            return f"the {subject} is not positive definite: a nonpositive pivot"
        return ""

    def whitened(self, rhs: FloatArray, calls: Calls) -> FloatArray:
        """Full information score, including every eliminated off-root score."""
        start, stop = self.block
        first = rhs[start:stop] / np.sqrt(self.diagonal)
        if self.reduced is None:
            return first
        if isinstance(self.reduced, DenseCholesky):
            residual = rhs[self.remaining] - _product(self.left, rhs[start:stop])
            return np.concatenate((first, calls.whitening(self.reduced, residual)))
        if isinstance(self.reduced, DenseLU):
            raise TypeError("the ordinary dense LU supplies no whitened score")
        record = self.reduced_record
        assert record is not None
        assert record.perm_r is not None
        assert record.diagonal is not None
        residual = rhs[self.remaining] - _product(self.left, rhs[start:stop])
        permuted = np.empty_like(residual)
        permuted[record.perm_r] = residual
        second = calls.triangular(factor_side(self.reduced, "L"), permuted)
        second /= np.sqrt(record.diagonal)
        return np.concatenate((first, second))


@dataclass(frozen=True)
class _Fallback:
    """The fully pivoted LU that replaced a reduced ordinary factor."""

    factor: SuperLU | None
    detail: MappingProxyType[str, object]


def _fallback_detail(
    record: FactorRecord,
    kappa: float,
    kept: int,
    *,
    lu_bytes: int = 0,
    failed: bool = False,
) -> MappingProxyType[str, object]:
    """Why and at what byte cost a reduced ordinary factor fell back."""
    return MappingProxyType(
        {
            "reason": "eliminated-coordinate cancellation not resolved by refinement",
            "cancellation": kappa,
            "fallback_status": record.status,
            "fallback_failed": failed,
            "fallback_lu_bytes": lu_bytes,
            "reduced_bytes_kept": kept,
            "live_bytes": kept + lu_bytes,
            "fallback_record": record,
        }
    )


def _absolute(matrix: _Csc) -> _Csc:
    """|matrix| on the same index buffers."""
    return cast(
        "_Csc",
        sparse.csc_array(
            (np.abs(matrix.data), matrix.indices, matrix.indptr), shape=matrix.shape
        ),
    )


_UNRECORDED = factor_record("ordinary", "factored", "")
_SPLIT = float(2**27 + 1)


def _two_sum(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Knuth's TwoSum: s + e == a + b exactly, s = fl(a + b)."""
    total = a + b
    shift = total - a
    return total, (a - (total - shift)) + (b - shift)


def _two_product(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Dekker's TwoProduct: p + e == a b exactly, p = fl(a b), barring range."""
    product = a * b
    ca, cb = _SPLIT * a, _SPLIT * b
    ah = ca - (ca - a)
    bh = cb - (cb - b)
    al, bl = a - ah, b - bh
    error = ((ah * bh - product) + ah * bl + al * bh) + al * bl
    return product, error


def _rows(matrix: _Csc) -> tuple[IndexArray, IndexArray, FloatArray]:
    """CSR pointers, column indices and values of a CSC matrix's rows."""
    shape = (matrix.shape[1], matrix.shape[0])
    rows = cast("_Csc", sparse.csc_array(matrix.transpose(), shape=shape))
    return (
        np.asarray(rows.indptr, dtype=np.intp),
        np.asarray(rows.indices, dtype=np.intp),
        np.asarray(rows.data, dtype=np.float64),
    )


def _columns(matrix: _Csc) -> tuple[IndexArray, IndexArray, FloatArray]:
    """Its own CSC columns, read as the rows of the transpose."""
    return (
        np.asarray(matrix.indptr, dtype=np.intp),
        np.asarray(matrix.indices, dtype=np.intp),
        np.asarray(matrix.data, dtype=np.float64),
    )


def _segment_dot(
    pointers: IndexArray, indices: IndexArray, data: FloatArray, values: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Per segment sum_j data_j values[indices_j] as an unevaluated (hi, lo) pair.

    Products are split exactly (TwoProduct). Each segment's terms are then
    summed by two error-free extraction levels (Rump, Ogita and Oishi,
    "Accurate floating-point summation", 2008): with sigma a power of two above
    twice the segment length times its largest |term|, q = (sigma + t) - sigma
    and t - q are exact, and the q sum exactly in any order. The plain sum of
    what is left after two levels is of order u^3 sigma. The pair is accurate
    to about u^2 L^2 times the largest |term| of the segment, L its length.
    """
    count = pointers.size - 1
    lengths = np.diff(pointers)
    hi, lo = _two_product(data, values[indices])
    segment = np.repeat(np.arange(count), lengths)
    # Segment k holds its high parts, then its low parts, from 2 pointers[k].
    position = np.arange(hi.size) + pointers[:-1][segment]
    terms = np.empty(2 * hi.size)
    terms[position] = hi
    terms[position + lengths[segment]] = lo
    segment = np.repeat(np.arange(count), 2 * lengths)
    starts = 2 * pointers[:-1]
    present = lengths > 0
    headroom = np.ceil(np.log2(np.maximum(2 * lengths, 1))).astype(np.int64) + 1
    sums_hi, sums_lo = np.zeros(count), np.zeros(count)
    for _ in range(2):
        largest = np.zeros(count)
        if present.any():
            largest[present] = np.maximum.reduceat(np.abs(terms), starts[present])
        _, exponent = np.frexp(largest)
        sigma = np.ldexp(1.0, exponent.astype(np.int64) + headroom)[segment]
        extracted = (sigma + terms) - sigma
        terms = terms - extracted
        exact = np.zeros(count)
        if present.any():
            exact[present] = np.add.reduceat(extracted, starts[present])
        sums_hi, error = _two_sum(sums_hi, exact)
        sums_lo += error
    if present.any():
        sums_lo[present] += np.add.reduceat(terms, starts[present])
    return sums_hi, sums_lo


def _chunks(pointers: IndexArray) -> list[tuple[int, int]]:
    """Bound entries per chunk, allowing one longer row to stand alone."""
    chunks = []
    first = 0
    while first < pointers.size - 1:
        limit = int(pointers[first]) + REFINE_CHUNK
        stop = int(np.searchsorted(pointers, limit, side="right")) - 1
        stop = max(first + 1, stop)
        chunks.append((first, stop))
        first = stop
    return chunks


def _accumulate(
    hi: FloatArray,
    lo: FloatArray,
    rows: IndexArray,
    add_hi: FloatArray,
    add_lo: FloatArray,
) -> None:
    """hi[rows] + lo[rows] += add_hi + add_lo, the high parts by TwoSum."""
    total, error = _two_sum(hi[rows], add_hi)
    hi[rows] = total
    lo[rows] += error + add_lo


def _served(state: _Fallback, rhs: FloatArray, trans: str) -> FloatArray:
    """A solve by a published fallback state: the pivoted LU, or NaN if refused."""
    if state.factor is None:
        return np.full_like(rhs, math.nan)
    return _full_solve(state.factor, rhs, trans)


def _full_solve(factor: SuperLU, rhs: FloatArray, trans: str) -> FloatArray:
    """The fallback LU's solve of a private copy, as the base route calls it."""
    with np.errstate(all="ignore"):
        found = factor.solve(np.array(rhs, dtype=np.float64, copy=True), trans=trans)
    return np.asarray(found, dtype=np.float64)


def _remainder(parts: _Parts, kind: FactorKind) -> SparseMatrix:
    """Sparse Schur complement; curvature mirrors its range-safe pair mean."""
    schur = parts.remainder - (parts.left @ parts.right)
    schur.sum_duplicates()
    schur.sort_indices()
    schur.eliminate_zeros()
    if not np.isfinite(schur.data).all():
        raise FloatingPointError("the Schur complement is not representable")
    r = parts.remaining.size
    matrix = SparseMatrix(
        (r, r),
        np.asarray(schur.indptr, dtype=np.intp),
        np.asarray(schur.indices, dtype=np.intp),
        np.asarray(schur.data, dtype=np.float64),
    )
    return scaled_curvature(matrix, np.ones(r)) if kind != "ordinary" else matrix


def _dense_remainder(
    parts: _Parts,
    *,
    symmetric: bool = False,
    width: int = SCHUR_BATCH_COLUMNS,
) -> FloatArray:
    """Direct Schur buffer, using the SAME sparse product accumulation by columns.

    Adapted from the delivered dense-final producer. Each column of the sparse
    product accumulates its terms in the right coupling's stored order whatever
    columns are multiplied together, so fixed-width batches subtract bitwise the
    values of the full product without ever storing it. Neither a sparse Schur
    subtraction nor its sorting/zero removal/scatter is needed. A curvature
    remainder then takes the range-safe pair mean of the sparse route, which is
    commutative, so the buffer is exactly symmetric.
    """
    dense = np.asarray(parts.remainder.toarray(order="F"), dtype=np.float64)
    size = dense.shape[1]
    for first in range(0, size, width):
        stop = min(first + width, size)
        product = cast("_Csc", parts.left @ parts.right[:, first:stop])
        panel = dense[:, first:stop]
        with np.errstate(all="ignore"):
            panel -= np.asarray(product.toarray(order="F"), dtype=np.float64)
        del product
        if not np.isfinite(panel).all():
            raise FloatingPointError("the Schur complement is not representable")
        if not symmetric:
            # Match sparse eliminate_zeros followed by the zero-filled scatter.
            panel[panel == 0] = 0.0
    if symmetric:
        _symmetrize(dense, width)
    return dense


def _symmetrize(dense: FloatArray, width: int) -> None:
    """Replace each unordered pair by its range-safe mean, one panel at a time.

    Panel J reads columns J above and including its diagonal block and rows J
    to its left, which no earlier panel has written, so each pair is averaged
    once from its two original values, as by the sparse curvature mirror.
    """
    size = dense.shape[0]
    for first in range(0, size, width):
        stop = min(first + width, size)
        mean = symmetric_mean(dense[:stop, first:stop], dense[first:stop, :stop].T)
        if not np.isfinite(mean).all():
            raise FloatingPointError("the scaled curvature is not representable")
        mean[mean == 0] = 0.0
        dense[:stop, first:stop] = mean
        dense[first:stop, :stop] = mean.T


def _record(
    parts: _Parts,
    kind: FactorKind,
    reduced: FactorRecord | None,
    nnz: int,
    *,
    dense: bool = False,
    transpose_only: bool = False,
) -> FactorRecord:
    """Full implicit diagnostics plus truthful reduced-call/resource provenance."""
    start, stop = parts.block
    m, r = stop - start, int(parts.remaining.size)
    n = m + r
    row, col = np.empty(n, dtype=np.intp), np.empty(n, dtype=np.intp)
    row[start:stop] = col[start:stop] = np.arange(m)
    if (
        reduced is not None
        and reduced.perm_r is not None
        and reduced.perm_c is not None
    ):
        row[parts.remaining] = m + reduced.perm_r
        col[parts.remaining] = m + reduced.perm_c
    detail = MappingProxyType(
        {
            "factorization": "diagonal_schur",
            **({"transpose_only": True} if transpose_only else {}),
            "eliminated_range": parts.block,
            "full_dimension": n,
            "reduced_dimension": r,
            "left_nnz": int(parts.left.nnz),
            "right_nnz": int(parts.right.nnz),
            "reduced_matrix_nnz": nnz,
            "remainder_entry_bound": r * r,
            "schur_product_terms": int(
                np.dot(
                    np.diff(parts.left.indptr).astype(np.int64),
                    np.bincount(parts.right.indices, minlength=m).astype(np.int64),
                )
            ),
            **(
                {"fill_prediction": parts.fill.detail} if parts.fill is not None else {}
            ),
            "reduced_L_nnz": None if reduced is None else reduced.l_nnz,
            "reduced_U_nnz": None if reduced is None else reduced.u_nnz,
            "splu": None if reduced is None or dense else reduced.call,
            **(
                {("dense_cholesky" if kind != "ordinary" else "dense_lu"): reduced.call}
                if dense and reduced is not None
                else {}
            ),
            **(
                {
                    "dense_workspace_bytes": parts.dense_workspace,
                    "dense_workspace_allowance": parts.dense_allowance,
                    "schur_column_batch_size": SCHUR_BATCH_COLUMNS,
                    **(
                        {"dense_workspace_sibling_bytes": parts.dense_siblings}
                        if parts.dense_siblings
                        else {}
                    ),
                }
                if dense and parts.dense_workspace
                else {}
            ),
        }
    )
    status: FactorStatus = "factored" if reduced is None else reduced.status
    reason = "" if reduced is None else reduced.reason
    record = factor_record(kind, status, reason, detail)
    if dense and reduced is not None:
        record = replace(record, options=reduced.options)
    if status != "factored":
        return record
    l_nnz = m + int(parts.left.nnz)
    u_nnz = m + int(parts.right.nnz)
    if reduced is not None:
        l_nnz += int(reduced.l_nnz or 0)
        u_nnz += int(reduced.u_nnz or 0)
    diagonal = None
    if kind != "ordinary":
        tail = np.zeros(0) if reduced is None else reduced.diagonal
        assert tail is not None
        diagonal = immutable_array(np.concatenate((parts.diagonal, tail)))
    return replace(
        record,
        perm_r=frozen_index(row),
        perm_c=frozen_index(col),
        l_nnz=None if dense else l_nnz,
        u_nnz=None if dense else u_nnz,
        diagonal=diagonal,
    )


def block_factorized(
    matrix: SparseMatrix | CompactMatrix,
    kind: FactorKind,
    block: Block | None,
    *,
    allowance: int | None = DENSE_WORKSPACE_BYTES,
    live: int = 0,
    transpose_only: bool = False,
    certificate_workspace: bool = False,
) -> tuple[FactorRecord, SuperLU | None]:
    """Reduce only structurally eligible systems; preserve every failed attempt.

    ``allowance`` bounds the batched direct producer of ordinary and
    positive-diagonal curvature systems (:func:`_parts`), whose ledger also
    counts ``live`` bytes of the caller's sibling owners and those of the
    enclosing :func:`~powermean.solve.absorbed_dense_factor.live_siblings` scope,
    plus the distinct bytes of the enclosing
    :func:`~powermean.solve.absorbed_dense_factor.live_buffers` scope that
    ``matrix`` does not itself hold.
    With ``None``, an aligned compact factor uses its accounted need and the
    fill prediction to select a route. A full CSC factor keeps the standard
    batched allowance.

    ``transpose_only`` budgets the ordinary block factor for transposed solves.
    ``certificate_workspace`` selects partition-specific accounting for a
    fresh factor in the absorbed point certificate.
    """
    if transpose_only and kind != "ordinary":
        raise ValueError("transpose-only mode requires an ordinary factor")
    refusal = index_width(matrix.shape[0], matrix_nnz(matrix))
    if refusal:
        return factor_record(kind, "refused", refusal), None
    live += scoped_siblings()
    held = scoped_buffers()
    if held:
        own = (
            matrix.buffers()
            if isinstance(matrix, CompactMatrix)
            else [matrix.data, matrix.indices, matrix.indptr]
        )
        live += distinct_bytes(list(held), own)
    # Canonical CSC construction preserves the native double values. An
    # injected constructor or another value dtype keeps the general debit.
    transpose_workspace = (
        transpose_only
        and sparse.csc_array is _CSC_ARRAY
        and (isinstance(matrix, CompactMatrix) or matrix.data.dtype == np.float64)
    )
    automatic_compact = (
        allowance is None
        and isinstance(matrix, CompactMatrix)
        and block == matrix.raw.block
    )
    parts = _parts(
        matrix,
        block,
        ordinary=kind == "ordinary",
        curvature=kind != "ordinary",
        allowance=allowance,
        live=live,
        transpose_only=transpose_workspace,
        certificate_workspace=certificate_workspace,
    )
    source = _source(matrix)
    if parts is not None:
        try:
            return _factor_parts(
                parts,
                kind,
                dense_entry_budget=matrix_nnz(matrix),
                source=source,
                transpose_only=transpose_only,
            )
        except MemoryError:
            if not automatic_compact or not parts.dense_workspace:
                raise
        del parts
    return factorized(source(), kind)


def _source(matrix: SparseMatrix | CompactMatrix) -> Callable[[], SparseMatrix]:
    """The full matrix that the original route would factor, formed on demand."""
    if isinstance(matrix, CompactMatrix):
        return matrix.materialize
    return lambda: matrix


def _factor_parts(
    parts: _Parts,
    kind: FactorKind,
    *,
    dense_entry_budget: int = 0,
    source: Callable[[], SparseMatrix] | None = None,
    transpose_only: bool = False,
) -> tuple[FactorRecord, SuperLU | None]:
    """Factor an eligible partition; choose storage before a factor, never after.

    The batched direct producer is selected before partition allocation, for
    ordinary LU or, when the stored-entry rule declined, positive-diagonal
    curvature or merit Cholesky. Otherwise the existing sparse producer and P75
    dense-buffer bound remain, with Cholesky for symmetric kinds after the
    ordered symmetrization of their sparse remainder.
    A failed selected factor is never retried.
    """
    if not (np.isfinite(parts.left.data).all() and np.isfinite(parts.right.data).all()):
        reason = "the block coupling is not representable"
        return factor_record(kind, "failed", reason), None
    reduced: SuperLU | DenseLU | DenseCholesky | None
    reduced_record, reduced, nnz = None, None, 0
    dense = False
    if parts.remaining.size:
        dense = parts.dense_workspace > 0
        if dense:
            try:
                values = _dense_remainder(parts, symmetric=kind != "ordinary")
            except FloatingPointError as error:
                return factor_record(kind, "failed", str(error)), None
            nnz = int(np.count_nonzero(values))
            reduced_record, reduced = (
                dense_cholesky(values, kind=kind)
                if kind != "ordinary"
                else dense_factorized(values)
            )
        else:
            try:
                remainder = _remainder(parts, kind)
            except FloatingPointError as error:
                return factor_record(kind, "failed", str(error)), None
            nnz = int(remainder.data.size)
            dense = (
                dense_entry_budget > 0
                and not (parts.fill is not None and parts.fill.sparse)
                and workspace_bytes(remainder) <= 8 * dense_entry_budget
            )
            if dense:
                if kind != "ordinary":
                    reduced_record, reduced = dense_cholesky(remainder, kind=kind)
                else:
                    reduced_record, reduced = dense_factorized(remainder)
            else:
                reduced_record, reduced = factorized(remainder, kind)
    record = _record(
        parts, kind, reduced_record, nnz, dense=dense, transpose_only=transpose_only
    )
    if record.status != "factored":
        return record, None
    assert record.perm_r is not None
    assert record.perm_c is not None
    factor = BlockFactor(
        parts.block,
        parts.remaining,
        parts.diagonal,
        parts.left,
        parts.right,
        reduced,
        reduced_record,
        record.perm_r.astype(np.intc),
        record.perm_c.astype(np.intc),
        # Only ordinary solves are checked (BlockFactor.solve); ``source`` is
        # the full matrix of the original fully pivoted route.
        parts.coupling if kind == "ordinary" else None,
        parts.remainder if kind == "ordinary" else None,
        source if kind == "ordinary" else None,
        transpose_only=transpose_only,
    )
    return record, factor
