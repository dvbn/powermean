"""Factorizations of the certificate: S4's equilibrated LU and a Cholesky factor.

``design/02_computation.md``, Section 7; decisions D47 and D51.  The certificate of
:mod:`powermean.solve.certificate` factorizes the observed bread ``C = -dS/dgamma'`` of
:mod:`powermean.systems.joint` in two ways, one for each of its uses.

Equilibrated LU, ported from S4.  ``factorize``, ``Factor`` and ``SingularJacobian`` of
``estimators/newton.py`` of ``wz_fe_sim`` (source S4 of ``design/06_reuse_map.md``),
whose ``H = -DS`` is the bread.  With the scale ``s``, ``s_k`` the square root of the
largest of the absolute entries of row ``k`` and of column ``k``, the diagonal
congruence

    Cs = C / (s s'),   that is   C = diag(s) Cs diag(s),

keeps the sign structure of ``C`` and leaves the Newton step unchanged.  ``Cs`` is
factorized by LU with partial pivoting (``scipy.linalg.lu_factor``), and LAPACK's
``dgecon`` estimates its reciprocal condition number in the 1-norm from that factor
and ``||Cs||_1``: the conditioning of the factorized system in scaled coordinates.
:meth:`Factor.solve` returns ``C^-1 b = Cs^-1 (b / s) / s``.  A matrix with an entry
that is not finite raises ``FloatingPointError``.  An exact zero row or column, a
factor that SciPy reports exactly singular (its ``LinAlgWarning``), an exact zero
pivot, an estimate that fails, or ``rcond <= rcond_min`` raise
:class:`SingularJacobianError`, which keeps the estimate when one was formed (NaN
otherwise) and, for a factor that exists but fails the threshold, that factor, for
diagnosis only.  Nothing is ridged, floored, symmetrized or replaced by a generalized
inverse.  The arithmetic, the checks and their order are those of S4; the changes are
the typed interface and the names: lowercase local names (``matrix`` for ``H``,
``absolute`` for ``A``, ``scale`` for ``s``, ``scaled`` for ``Hs``, ``rhs`` for ``b``),
``SingularJacobianError`` for the exception by the linter's rule on the names of
exceptions (its base class remains ``Exception``), and a frozen record for ``Factor``.
S4's ``Factor.solve_t`` and ``Factor.inverse`` are not taken: the certificate uses
neither.  ``tools/verify_ports.py``, Section 8, compares ``factorize`` and
``Factor.solve`` with S4 bit for bit on identical matrices, failures included.

Cholesky factor, package code.  The curvature gate and the scaled score of the
certificate use ``C_sym = (C + C')/2``; the observed bread of the system is symmetric up
to the rounding of its products.  Each entry of ``C_sym`` is ``(C_ij + C_ji)/2``
rounded once to the nearest double, so that the symmetrization neither overflows at
the largest doubles nor loses a subnormal entry: the sum of the two entries is halved
where it is finite, and their halves are added where it overflows, which happens only
when both are at least ``2^970`` in absolute value.  :func:`symmetric_cholesky` returns
the lower factor ``L``, ``L L' = C_sym``, of ``scipy.linalg.cholesky``, which raises
``numpy.linalg.LinAlgError`` where LAPACK's ``potrf`` meets a leading minor that is not
positive: ``C_sym`` is then not positive definite in floating point.  Positive
definiteness is decided by that factorization and by no threshold on eigenvalues:
attempting the Cholesky factorization is the usual numerical test, and the one that
the merit metric of S4 and the audit of S3 apply to a symmetrized curvature, whereas
the eigenvalue tests of S3 (below ``k eps`` times the largest) and S7 (not positive)
would add a tolerance that the options do not have.  How well conditioned the matrix
is, is the separate test of ``rcond`` above (``rcond_min``, D47).
:func:`forward_solve` returns ``L^-1 v`` by forward substitution
(``scipy.linalg.solve_triangular``), whose Euclidean norm is ``||C_sym^(-1/2) v||``.

SciPy publishes no type information, so this module reaches the functions above with
:func:`importlib.import_module` and gives the modules the typed interfaces of the calls
made here, as ``powermean._vendor._scipy`` does for the carried files, which this
module may not import (rule 4 of ``design/11_engineering.md``, Section 3.1).  Nothing
is wrapped or copied: every operation is SciPy's.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from powermean.model.variance import FloatArray

PivotArray = NDArray[np.int32]


class LuFactor(Protocol):
    """``scipy.linalg.lu_factor`` as S4 calls it."""

    def __call__(
        self, a: FloatArray, /, *, check_finite: bool, overwrite_a: bool = False
    ) -> tuple[FloatArray, PivotArray]:
        """The factors ``L`` and ``U`` in one matrix, and the pivots."""
        ...


class LuSolve(Protocol):
    """``scipy.linalg.lu_solve`` as S4 calls it."""

    def __call__(
        self, lu_and_piv: tuple[FloatArray, PivotArray], b: FloatArray, /
    ) -> FloatArray:
        """The solution ``x`` of ``a x = b`` from the factor of ``a``."""
        ...


class Cholesky(Protocol):
    """``scipy.linalg.cholesky`` with the lower factor."""

    def __call__(
        self,
        a: FloatArray,
        /,
        *,
        lower: bool,
        check_finite: bool,
        overwrite_a: bool = False,
    ) -> FloatArray:
        """The Cholesky factor of ``a``."""
        ...


class SolveTriangular(Protocol):
    """``scipy.linalg.solve_triangular`` on a lower triangular matrix."""

    def __call__(
        self, a: FloatArray, b: FloatArray, /, *, lower: bool, check_finite: bool
    ) -> FloatArray:
        """The solution ``x`` of ``a x = b`` by substitution."""
        ...


class Linalg(Protocol):
    """The objects of ``scipy.linalg`` that this module uses."""

    LinAlgWarning: type[RuntimeWarning]
    lu_factor: LuFactor
    lu_solve: LuSolve
    cholesky: Cholesky
    solve_triangular: SolveTriangular


class Dgecon(Protocol):
    """``scipy.linalg.lapack.dgecon`` as S4 calls it."""

    def __call__(
        self, a: FloatArray, anorm: float, /, *, norm: str
    ) -> tuple[float, int]:
        """The reciprocal condition number estimated from an LU factor, and ``info``."""
        ...


class Lapack(Protocol):
    """The object of ``scipy.linalg.lapack`` that this module uses."""

    dgecon: Dgecon


linalg = cast("Linalg", importlib.import_module("scipy.linalg"))
lapack = cast("Lapack", importlib.import_module("scipy.linalg.lapack"))


# ------------------------------------------------------------- equilibrated LU (S4)


class SingularJacobianError(Exception):
    """Exact zero pivot or ``rcond <= rcond_min`` (S4 ``SingularJacobian``).

    ``rcond`` is the estimate when one was computed (NaN otherwise), so that a failed
    factorization keeps it; ``factor`` is the LU of a matrix that is ill-conditioned
    but not exactly singular, for diagnosis only.
    """

    def __init__(
        self, message: str, rcond: float = np.nan, factor: Factor | None = None
    ) -> None:
        super().__init__(message)
        self.rcond = float(rcond)
        self.factor = factor


@dataclass(frozen=True, eq=False)
class Factor:
    """LU of the equilibrated matrix: ``C = Ds Cs Ds`` and ``Cs = P L U`` (S4).

    ``lu`` is the pair that ``scipy.linalg.lu_factor`` returns for ``Cs``, ``ds`` the
    scale ``s`` and ``rcond`` LAPACK's estimate of the reciprocal condition number of
    ``Cs`` in the 1-norm.
    """

    lu: tuple[FloatArray, PivotArray]
    ds: FloatArray
    rcond: float

    def solve(self, rhs: FloatArray) -> FloatArray:
        """``C^-1 rhs``: ``C = diag(s) Cs diag(s)``, so ``x = Cs^-1 (rhs / s) / s``."""
        scale = self.ds[:, None] if rhs.ndim == 2 else self.ds
        solution: FloatArray = linalg.lu_solve(self.lu, rhs / scale) / scale
        return solution


@dataclass(frozen=True, eq=False)
class UnqualifiedFactor(Factor):
    """A forward-action LU whose requested-inference condition test is pending."""

    one_norm: float


def qualify(factor: UnqualifiedFactor, rcond_min: float) -> Factor:
    """Run the unchanged requested-inference condition test on an existing LU."""
    rcond, info = lapack.dgecon(factor.lu[0], factor.one_norm, norm="1")
    if info != 0 or not np.isfinite(rcond):
        raise SingularJacobianError("condition estimate failed")
    found = Factor(factor.lu, factor.ds, float(rcond))
    if rcond <= rcond_min:
        raise SingularJacobianError(
            f"rcond {rcond:.3e} <= rcond_min", rcond, found
        )
    return found


def factorize(matrix: FloatArray, rcond_min: float, *, _estimate: bool = True) -> Factor:
    """Equilibrated dense LU with a LAPACK 1-norm reciprocal condition estimate (S4).

    Equilibration ``Cs = C / (s s')``, ``s_k = sqrt(max(rowmax_k, colmax_k))`` of
    ``|C|``, is a diagonal congruence, so it keeps the sign structure and does not
    alter the Newton step.

    Parameters
    ----------
    matrix : array
        The square matrix ``C``.
    rcond_min : float
        The threshold that the estimate must exceed, strictly.

    Returns
    -------
    Factor
        The factor of ``Cs``, its scale and the estimate.

    Raises
    ------
    FloatingPointError
        An entry of ``matrix`` is not finite.
    SingularJacobianError
        An exact zero row or column, an exactly singular factor or zero pivot, an
        estimate that failed, or an estimate at most ``rcond_min``.
    """
    if not np.isfinite(matrix).all():
        raise FloatingPointError("non-finite Jacobian")
    owned = (
        type(matrix) is np.ndarray
        and matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1] >= 512
        and matrix.dtype == np.float64
        and matrix.flags.c_contiguous
    )
    # Reuse the absolute matrix as an owned Fortran LU input on this path.
    absolute = np.abs(matrix, order="F" if owned else "K")
    scale = np.sqrt(np.maximum(absolute.max(axis=0), absolute.max(axis=1)))
    if np.any(scale == 0):
        del absolute
        raise SingularJacobianError("zero row/column in Jacobian")
    if owned:
        scaled = absolute
        np.divide(matrix, scale[:, None], out=scaled)
        scaled /= scale[None, :]
        anorm = 0.0
        for begin in range(0, scaled.shape[1], 128):
            # At least two columns keeps the original strided row-sum order.
            start = min(begin, scaled.shape[1] - 2)
            panel = np.abs(scaled[:, start : begin + 128], order="C")
            anorm = max(anorm, float(panel.sum(axis=0).max()))
        del panel
    else:
        del absolute
        scaled = matrix / scale[:, None]
        scaled /= scale[None, :]
        anorm = np.abs(scaled).sum(axis=0).max()
    with warnings.catch_warnings():
        warnings.simplefilter("error", linalg.LinAlgWarning)
        try:
            lu = (
                linalg.lu_factor(scaled, check_finite=False, overwrite_a=True)
                if owned
                else linalg.lu_factor(scaled, check_finite=False)
            )
        except linalg.LinAlgWarning as exc:  # exactly singular factor
            raise SingularJacobianError(str(exc)) from exc
    if np.any(np.diag(lu[0]) == 0):
        raise SingularJacobianError("zero pivot", 0.0)
    if not _estimate:
        return UnqualifiedFactor(lu, scale, float("nan"), float(anorm))
    rcond, info = lapack.dgecon(lu[0], anorm, norm="1")
    if info != 0 or not np.isfinite(rcond):
        raise SingularJacobianError("condition estimate failed")
    if rcond <= rcond_min:
        raise SingularJacobianError(
            f"rcond {rcond:.3e} <= rcond_min", rcond, Factor(lu, scale, float(rcond))
        )
    return Factor(lu, scale, float(rcond))


# ----------------------------------------------------------------- Cholesky factor


def symmetric_cholesky(matrix: FloatArray) -> FloatArray:
    """The lower Cholesky factor ``L`` of ``C_sym = (C + C')/2``: ``L L' = C_sym``.

    Each entry of ``C_sym`` is ``(C_ij + C_ji)/2`` rounded once to the nearest double.
    Where the sum ``C_ij + C_ji`` is finite it is halved: below ``2^-1021`` in absolute
    value the sum is exact and only the halving rounds, and above it only the sum
    rounds.  Where the sum overflows, both entries are at least ``2^970`` in absolute
    value, so that their halves are exact and only the sum of the halves rounds.
    Halving each entry first would round the subnormal ``nextafter(0, 1)`` to zero, and
    the sum alone overflows a diagonal of ``1.7e308``.  No entry is floored, cut off or
    added to.

    Parameters
    ----------
    matrix : array
        The square matrix ``C``, finite.

    Returns
    -------
    array
        ``L``, lower triangular, zero above its diagonal.

    Raises
    ------
    numpy.linalg.LinAlgError
        ``C_sym`` is not positive definite in floating point: LAPACK's ``potrf`` met a
        leading minor that is not positive.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Cholesky matrix must be square")
    size = matrix.shape[0]
    symmetric = np.empty((size, size), dtype=np.float64, order="F")
    with np.errstate(over="ignore"):
        for first in range(0, size, 64):
            columns = slice(first, first + 64)
            left, right = matrix[:, columns], matrix[columns, :].T
            panel = symmetric[:, columns]
            np.add(left, right, out=panel)
            overflow = np.isinf(panel)
            if np.any(overflow):
                panel[overflow] = 0.5 * left[overflow] + 0.5 * right[overflow]
                np.multiply(panel, 0.5, out=panel, where=~overflow)
            else:
                panel *= 0.5
    lower: FloatArray = linalg.cholesky(
        symmetric, lower=True, check_finite=False, overwrite_a=True
    )
    for column in range(1, size):
        lower[:column, column] = 0.0
    return lower


def forward_solve(lower: FloatArray, rhs: FloatArray) -> FloatArray:
    """``L^-1 rhs`` by forward substitution, ``L`` lower triangular.

    ``L`` is the factor of :func:`symmetric_cholesky`, so that the Euclidean norm of
    the result is ``||C_sym^(-1/2) rhs||``: ``||L^-1 v||^2 = v' C_sym^-1 v``.
    """
    solution: FloatArray = linalg.solve_triangular(
        lower, rhs, lower=True, check_finite=False
    )
    return solution
