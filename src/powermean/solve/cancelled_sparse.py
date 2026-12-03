"""The sparse producer of the cancelled and mixed solves (MIXABS part 1).

Issues #52 and #54. A mixed or cancelled fit solves with the actual negative
Jacobian ``H`` of the cancelled equations in the identified coordinates. Below the
threshold, or wherever this module declines, ``H`` is assembled densely and factored
by the dense route of :mod:`powermean.solve.factorization`, unchanged. Above it, where
the identified coordinates select columns (``exact_selection``), ``H`` is assembled
as a sparse matrix from the same rows (:mod:`powermean.systems.cancelled_sparse`) and
factored as the joint certificate factors its sparse systems
(:mod:`powermean.solve.absorbed_certificate_factor`):

Route. At least ``SPARSE_MIN_RETAINED`` identified retained levels, at most
``PAIR_ROWS`` ordered pairs of rows of one group per row (short groups: the few-group
regime keeps the dense route), and a pattern-only fill prediction that finds the
factor sparse: :func:`powermean.solve.schur_fill.predicted_fill` on the pattern of
``H``, with the sparse factor chosen when ``SPARSE_COST_RATIO`` times its predicted
work is at most the dense factor's. Where the structure alone allows more entries
than the prediction's density cut, nothing is assembled. On a graph that fills in
(firms assigned at random) the dense factor is faster, and the dense route is kept.

Ordinary factor. ``H`` is equilibrated as the dense route equilibrates it,
``Hs = H / (s s')`` with ``s_k`` the square root of the largest absolute entry of
row and column ``k``, and ``Hs`` is factored by SuperLU with the joint certificate's
ordinary options (``MMD_AT_PLUS_A``, ``diag_pivot_thresh=1``: partial pivoting, the
actual nonsymmetric matrix, never a block eliminated on its own diagonal). The
reciprocal condition number of ``Hs`` in the 1-norm is ``(1/k)/||Hs||_1`` with ``k``
the joint certificate's ``onenormest`` of ``Hs^-1`` (the dense route uses LAPACK's
``dgecon``, the same Hager-Higham estimate from another implementation). Every solve,
normal and transpose, is checked against the original ``Hs`` by its normwise backward
error; a solve above ``BACKWARD_ERROR`` is made again by the dense factor of the same
matrix. Any refusal (exactly singular, a zero or non-finite pivot, an estimate that
fails, ``rcond <= rcond_min``) declines to the dense factor, which then decides and
raises as before: a refusal of the certificate is always the dense route's.

Curvature. ``(Hs + Hs')/2``, the same congruence of ``(H + H')/2``, is factored by
SuperLU with the joint certificate's curvature options (threshold zero, symmetric
mode); it is positive definite when ``perm_r == perm_c``, the factors are finite and
every pivot is positive, and its scaled score is then ``||D^-1/2 L^-1 Pr (S/s)||``,
whose square is ``S' ((H + H')/2)^-1 S`` as the dense Cholesky's. Any other outcome
declines to the dense Cholesky of the same matrix, so that a verdict "not positive
definite" is always the dense route's.

Pilot. The tau = 2 criterion's Newton system ``B_id'diag(t)B_id/n`` is solved by the
same symmetric factor where it is positive definite with an equilibrated ``rcond``
above both the machine epsilon and ``rcond_min``, and the backward error passes;
otherwise the provider's own dense solve runs, exactly as before.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np

from powermean.fe.retained import CenteredDesign
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_factor import (
    Calls,
    SuperLU,
    factor_side,
    factorized,
    inverse_norm,
)
from powermean.solve.factorization import Factor, PivotArray, factorize
from powermean.solve.quantities import Curvature, euclidean_norm
from powermean.solve.schur_fill import PREDICTED_DENSITY, Pattern, predicted_fill
from powermean.solve.sparse_matrix import SparseMatrix
from powermean.systems.cancelled_sparse import (
    SparseJacobian,
    ordered_pairs,
    sparse_jacobian,
)
from powermean.systems.identified import IdentifiedState

# Fewest identified retained levels for which the sparse producer is considered.
SPARSE_MIN_RETAINED = 512
# Most ordered pairs of rows of one cancelled group, per row, whose terms are formed.
PAIR_ROWS = 64
# Predicted dense/sparse work ratio required for the sparse producer.
SPARSE_COST_RATIO = 8.0
# Largest normwise backward error of a sparse solve against the original matrix.
BACKWARD_ERROR = 2.0**-40
EPSILON = float(np.finfo(np.float64).eps)


class _CscArray(Protocol):
    """A SciPy CSC array, as used here."""

    @property
    def T(self) -> _CscArray:  # noqa: N802 - SciPy's attribute
        """The transpose."""
        ...

    def __matmul__(self, other: FloatArray, /) -> FloatArray:
        """Matrix product."""
        ...

    def __add__(self, other: _CscArray, /) -> _CscArray:
        """Sum."""
        ...

    def __mul__(self, other: float, /) -> _CscArray:
        """Scalar product."""
        ...

    def tocsc(self) -> _CscArray:
        """CSC copy."""
        ...

    def sum_duplicates(self) -> None:
        """Canonical form in place."""
        ...

    def sort_indices(self) -> None:
        """Sorted row indices in place."""
        ...

    @property
    def data(self) -> FloatArray:
        """Stored values."""
        ...

    @property
    def indices(self) -> IndexArray:
        """Row indices."""
        ...

    @property
    def indptr(self) -> IndexArray:
        """Column pointers."""
        ...


class _Sparse(Protocol):
    def csc_array(self, arg: object, /, *, shape: tuple[int, int]) -> _CscArray:
        """A CSC array."""
        ...


class _Triangular(Protocol):
    def __call__(self, a: object, b: FloatArray, /, **options: bool) -> FloatArray:
        """A sparse triangular solve."""
        ...


_sparse = cast("_Sparse", importlib.import_module("scipy.sparse"))
_spsolve_triangular = cast(
    "_Triangular",
    importlib.import_module("scipy.sparse.linalg").spsolve_triangular,
)


# ------------------------------------------------------------------------ route


def retained_count(design: CenteredDesign, columns: IndexArray) -> int:
    """The selected columns that are retained levels (not slopes)."""
    return int(np.count_nonzero(columns >= design.n_slopes))


def prefers_sparse(matrix: SparseJacobian) -> bool:
    """Whether the pattern-only fill prediction finds the sparse factor cheaper."""
    r = matrix.size
    nothing = np.zeros(0, dtype=np.intp)
    left = Pattern((r, 0), np.zeros(1, dtype=np.intp), nothing)
    right = Pattern((0, r), np.zeros(r + 1, dtype=np.intp), nothing)
    found = predicted_fill(left, right, Pattern((r, r), matrix.indptr, matrix.indices))
    if found is None:
        return False
    work = found.detail.get("predicted_sparse_work")
    dense = found.detail.get("dense_work")
    if not isinstance(work, float) or not isinstance(dense, float):
        return False
    return SPARSE_COST_RATIO * work <= dense


def possible_entries(design: CenteredDesign) -> float:
    """An upper bound on the stored retained-by-retained entries of ``H``.

    One per ordered pair of rows of a group for every pair of retained blocks.
    Where it exceeds the fill prediction's density cut, ``H`` may be dense and the
    prediction would decline: the assembly is not formed. The dense slope rows
    and columns are left out: the prediction orders them last.
    """
    blocks = len(design.structure.block_sizes)
    return float(ordered_pairs(design)) * blocks * blocks


def sparse_route(
    design: CenteredDesign,
    k: FloatArray,
    pi: FloatArray | None,
    columns: IndexArray | None,
) -> SparseMatrix | None:
    """The sparse ``T'HT`` where the sparse producer applies, else None."""
    if columns is None or retained_count(design, columns) < SPARSE_MIN_RETAINED:
        return None
    if possible_entries(design) > PREDICTED_DENSITY * float(columns.size) ** 2:
        return None
    found = sparse_jacobian(
        design, k, pi, columns, pair_limit=PAIR_ROWS * design.structure.n_rows
    )
    if found is None or not prefers_sparse(found):
        return None
    return SparseMatrix(
        (found.size, found.size), found.indptr, found.indices, found.data
    )


def state_route(state: IdentifiedState) -> SparseMatrix | None:
    """:func:`sparse_route` for the actual ``H`` of an identified state."""
    full = state.full_state
    return sparse_route(full.design, full.k, full.pi, state.design.selected_columns)


def dense_copy(matrix: SparseMatrix) -> FloatArray:
    """A dense C-ordered float64 copy of ``matrix``."""
    rows, cols = matrix.shape
    dense = np.zeros((rows, cols), dtype=np.float64)
    dense[matrix.indices, matrix.columns] = matrix.data
    return dense


# ---------------------------------------------------------------- equilibration


def _array(matrix: SparseMatrix) -> _CscArray:
    return _sparse.csc_array(
        (matrix.data, matrix.indices, matrix.indptr), shape=matrix.shape
    )


def _stored(array: _CscArray, shape: tuple[int, int]) -> SparseMatrix:
    array.sum_duplicates()
    array.sort_indices()
    return SparseMatrix(
        shape,
        np.asarray(array.indptr, dtype=np.intp),
        np.asarray(array.indices, dtype=np.intp),
        np.asarray(array.data, dtype=np.float64),
    )


def equilibrated(matrix: SparseMatrix) -> tuple[SparseMatrix, FloatArray] | None:
    """``Hs = H / (s s')`` and ``s``, as :func:`factorize` scales; None for a zero line.

    ``s_k = sqrt(max(rowmax_k, colmax_k))`` of ``|H|``, and each entry is divided by
    ``s_i`` and then by ``s_j``, in the dense route's order.
    """
    size = matrix.shape[0]
    absolute = np.abs(matrix.data)
    columns = matrix.columns
    colmax = np.zeros(size, dtype=np.float64)
    rowmax = np.zeros(size, dtype=np.float64)
    np.maximum.at(colmax, columns, absolute)
    np.maximum.at(rowmax, matrix.indices, absolute)
    scale = np.sqrt(np.maximum(colmax, rowmax))
    if np.any(scale == 0) or not np.isfinite(scale).all():
        return None
    data = matrix.data / scale[matrix.indices]
    data /= scale[columns]
    return SparseMatrix(matrix.shape, matrix.indptr, matrix.indices, data), scale


def _one_norm(matrix: SparseMatrix) -> float:
    columns = np.bincount(
        matrix.columns, weights=np.abs(matrix.data), minlength=matrix.shape[1]
    )
    return float(columns.max(initial=0.0))


def _inf_norm(matrix: SparseMatrix) -> float:
    rows = np.bincount(
        matrix.indices, weights=np.abs(matrix.data), minlength=matrix.shape[0]
    )
    return float(rows.max(initial=0.0))


def _backward_ok(
    array: _CscArray, solution: FloatArray, rhs: FloatArray, norm: float
) -> bool:
    """Normwise backward error ``||A y - c|| / (||A|| ||y|| + ||c||)``, per column."""
    if not np.isfinite(solution).all():
        return False
    with np.errstate(all="ignore"):
        residual = array @ solution - rhs
        axis = 0 if residual.ndim == 2 else None
        top = np.max(np.abs(residual), axis=axis)
        bottom = norm * np.max(np.abs(solution), axis=axis) + np.max(
            np.abs(rhs), axis=axis
        )
        ok = np.where(bottom > 0, top <= BACKWARD_ERROR * bottom, top == 0)
    # An overflowing scale would make any residual acceptable (top <= inf).
    if not (np.isfinite(top).all() and np.isfinite(bottom).all()):
        return False
    return bool(np.all(ok))


# ------------------------------------------------------------------ ordinary LU


_NO_LU: tuple[FloatArray, PivotArray] = (
    np.empty((0, 0), dtype=np.float64),
    np.empty(0, dtype=np.int32),
)


@dataclass(frozen=True, eq=False)
class SparseFactor(Factor):
    """SuperLU of the equilibrated ``Hs``, with the dense factor's interface.

    ``ds`` and ``rcond`` are as in :class:`Factor`; ``lu`` holds no factor (it is
    empty, so that a dense consumer that was not routed here fails loudly).
    :meth:`solve` and :meth:`solve_transpose` check each solution against ``Hs``
    and are made again by :meth:`dense` where the check fails.
    """

    matrix: SparseMatrix
    scaled: SparseMatrix
    superlu: SuperLU
    one_norm: float
    inf_norm: float
    _held: dict[str, Factor] = field(default_factory=dict, repr=False)

    def solve(self, rhs: FloatArray) -> FloatArray:
        """``H^-1 rhs``."""
        return self._solve(rhs, "N")

    def solve_transpose(self, rhs: FloatArray) -> FloatArray:
        """``H'^-1 rhs``, the true transpose."""
        return self._solve(rhs, "T")

    def _solve(self, rhs: FloatArray, trans: str) -> FloatArray:
        scale = self.ds[:, None] if rhs.ndim == 2 else self.ds
        with np.errstate(all="ignore"):
            scaled_rhs = rhs / scale
            found = np.asarray(
                self.superlu.solve(np.array(scaled_rhs, dtype=np.float64), trans=trans),
                dtype=np.float64,
            )
        array = _array(self.scaled)
        if trans == "T":
            array, norm = array.T, self.one_norm
        else:
            norm = self.inf_norm
        if _backward_ok(array, found, scaled_rhs, norm):
            solution: FloatArray = found / scale
            return solution
        dense = self.dense()
        if trans == "N":
            return dense.solve(rhs)
        return _dense_transpose(dense, rhs)

    def dense(self) -> Factor:
        """The dense route's factor of the same ``H``, formed once on request.

        Without a threshold on its estimate: the sparse factor has passed
        ``rcond_min``; an exactly singular dense factor still raises.
        """
        held = self._held.get("dense")
        if held is None:
            held = factorize(dense_copy(self.matrix), -math.inf)
            self._held["dense"] = held
        return held


def _dense_transpose(factor: Factor, rhs: FloatArray) -> FloatArray:
    scale = factor.ds[:, None] if rhs.ndim == 2 else factor.ds
    linalg = importlib.import_module("scipy.linalg")
    found: FloatArray = linalg.lu_solve(factor.lu, rhs / scale, trans=1) / scale
    return found


def sparse_factorize(
    matrix: SparseMatrix, rcond_min: float, *, _estimate: bool = True
) -> SparseFactor | None:
    """The sparse ordinary factor of ``matrix``, or None where it declines."""
    if not np.isfinite(matrix.data).all():
        return None
    found = equilibrated(matrix)
    if found is None:
        return None
    scaled, scale = found
    try:
        record, superlu = factorized(scaled, "ordinary")
    except MemoryError:
        # The sparse route is optional: an allocation failure keeps the dense one.
        return None
    if superlu is None or record.status != "factored":
        return None
    lower, upper = factor_side(superlu, "L"), factor_side(superlu, "U")
    pivots = upper.diagonal()
    if (
        np.any(pivots == 0)
        or not np.isfinite(lower.data).all()
        or not np.isfinite(upper.data).all()
    ):
        return None
    del lower, upper
    one_norm = _one_norm(scaled)
    size = matrix.shape[0]
    if not _estimate:
        return SparseFactor(
            _NO_LU, scale, float("nan"), matrix, scaled, superlu,
            one_norm, _inf_norm(scaled),
        )
    estimate = inverse_norm(superlu, Calls(), size)
    if not (math.isfinite(estimate) and estimate > 0 and one_norm > 0):
        return None
    rcond = (1.0 / estimate) / one_norm
    if not (math.isfinite(rcond) and rcond > rcond_min):
        return None
    return SparseFactor(
        _NO_LU,
        scale,
        float(rcond),
        matrix,
        scaled,
        superlu,
        one_norm,
        _inf_norm(scaled),
    )


def qualify_sparse(factor: SparseFactor, rcond_min: float) -> SparseFactor | None:
    """Apply the original inference cutoff to an already formed current factor."""
    from dataclasses import replace

    estimate = inverse_norm(factor.superlu, Calls(), factor.matrix.shape[0])
    if not (math.isfinite(estimate) and estimate > 0 and factor.one_norm > 0):
        return None
    rcond = (1.0 / estimate) / factor.one_norm
    if not (math.isfinite(rcond) and rcond > rcond_min):
        return None
    return replace(factor, rcond=float(rcond))


def transpose_solve(factor: Factor, rhs: FloatArray) -> FloatArray | None:
    """``H'^-1 rhs`` where ``factor`` is sparse; None for a dense factor."""
    if isinstance(factor, SparseFactor):
        return factor.solve_transpose(rhs)
    return None


def dense_factor(factor: Factor) -> Factor:
    """The dense factor of the same matrix (``factor`` itself when it is dense)."""
    return factor.dense() if isinstance(factor, SparseFactor) else factor


# -------------------------------------------------------------- curvature / PD


def _symmetric(scaled: SparseMatrix) -> SparseMatrix:
    array = _array(scaled)
    total = (array + array.T).tocsc()
    total = total * 0.5
    return _stored(total.tocsc(), scaled.shape)


def _positive_factor(
    symmetric: SparseMatrix,
) -> tuple[SuperLU, FloatArray, object] | None:
    """The threshold-zero symmetric factor where it proves positive pivots; or None."""
    try:
        record, superlu = factorized(symmetric, "curvature")
    except MemoryError:
        return None
    if superlu is None or record.status != "factored":
        return None
    perm_r, perm_c, pivots = record.perm_r, record.perm_c, record.diagonal
    if perm_r is None or perm_c is None or pivots is None:
        return None
    lower, upper = factor_side(superlu, "L"), factor_side(superlu, "U")
    if not (
        np.array_equal(perm_r, perm_c)
        and np.isfinite(lower.data).all()
        and np.isfinite(upper.data).all()
        and np.isfinite(pivots).all()
        and bool((pivots > 0).all())
    ):
        return None
    del upper
    return superlu, np.asarray(pivots, dtype=np.float64), lower


def sparse_curvature(factor: SparseFactor, score: FloatArray) -> Curvature | None:
    """The curvature gate of ``(H + H')/2`` and its scaled score, or None to decline.

    Only a proof of positive pivots is returned; every other outcome declines to
    the dense Cholesky of the same matrix, which decides.
    """
    found = _positive_factor(_symmetric(factor.scaled))
    if found is None:
        return None
    superlu, pivots, lower = found
    with np.errstate(all="ignore"):
        scaled = score / factor.ds
        permuted = np.empty_like(scaled)
        permuted[np.asarray(superlu.perm_r, dtype=np.intp)] = scaled
        whitened = _spsolve_triangular(
            lower,
            permuted,
            lower=True,
            unit_diagonal=True,
            overwrite_A=False,
            overwrite_b=False,
        ) / np.sqrt(pivots)
    if not np.isfinite(whitened).all():
        return None
    return Curvature(
        positive_definite=True, scaled_score=euclidean_norm(whitened), error=""
    )


def positive_definite_solve(
    matrix: SparseMatrix, rhs: FloatArray, rcond_min: float
) -> FloatArray | None:
    """``M^-1 rhs`` for the symmetric pilot system ``M``, or None to decline.

    The symmetric factor of the equilibrated ``M`` must prove positive pivots, its
    estimated ``rcond`` must exceed both the machine epsilon and ``rcond_min``, and
    the solution must pass the backward-error check against ``M``.
    """
    if not np.isfinite(matrix.data).all() or not np.isfinite(rhs).all():
        return None
    found = equilibrated(matrix)
    if found is None:
        return None
    scaled, scale = found
    symmetric = _symmetric(scaled)
    proven = _positive_factor(symmetric)
    if proven is None:
        return None
    superlu = proven[0]
    estimate = inverse_norm(superlu, Calls(), matrix.shape[0])
    one_norm = _one_norm(symmetric)
    if not (math.isfinite(estimate) and estimate > 0 and one_norm > 0):
        return None
    rcond = (1.0 / estimate) / one_norm
    if not rcond > max(EPSILON, rcond_min):
        return None
    with np.errstate(all="ignore"):
        scaled_rhs = rhs / scale
        solution = np.asarray(superlu.solve(scaled_rhs), dtype=np.float64)
    if not _backward_ok(_array(symmetric), solution, scaled_rhs, one_norm):
        return None
    with np.errstate(all="ignore"):
        result: FloatArray = solution / scale
    # The unscaled step can leave the binary64 range although the scaled one
    # passed its residual test; the caller's own inner solve then decides.
    return result if np.isfinite(result).all() else None
