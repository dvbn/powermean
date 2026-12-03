"""The light pre-solve separation screens of Stata's default stage (owner's ruling R60).

Owner's rulings R54, R55, R60 and R61: before the solve, every estimator with zero
outcomes runs the screens of ``ppmlhdfe``'s default ``separation(fe simplex relu)`` in
that order, at its controls, and the screens remove the rows they flag, as Stata does:
no dual proof, no refinement, no exact arithmetic.  The exact analyses
(:mod:`powermean.solve.support`, :mod:`powermean.solve.support_gamma`) are opt-in.
Written from the pinned sources as the R60 evidence describes them
(``review-evidence/r60-stata-prefit``, commit ``e655cd2e``); no Stata code is copied.

The level screen (levels without a positive outcome) is the sample closure of steps 5
and 6 (:func:`powermean.data.sample_fe.close`) and is not repeated here.

Simplex.  With zeros and at least one slope, the slopes are partialled out of the
fixed effects on the positive rows only (the positive-outcome mask as weights; see
:class:`LightControls` for the accuracy).  Full rank on the positive rows ends the
stage.  Otherwise each column spanned on the positive rows by the earlier unflagged
columns (Stata's ordered check) is residualized against the unflagged columns on every
row, and its zero-row residuals are tested one-sided at ``simplex_tol = 1e-12``: a
one-sided column removes the zero rows where it is strictly nonzero.  A column with
residuals of both signs is left to ReLU: Stata's tableau is not reached there either in
the evidence (its zero-weight rank call, R8), and ReLU finds the combination.

ReLU.  The working response is 1 on zero rows and 0 on positive rows; each iteration
projects it on ``[X, F]`` by weighted least squares with weight 1 on zero rows and
``ceil(eps**-0.5)`` on positive rows (independent of user weights), ``tol = 1e-4``.
The projection absorbs the effects as Stata's ReLU does through ``reghdfe`` (owner's
rulings R73, R76 and R84): the slopes and the response are partialled out of the
effects by the package's weighted demeaning (:func:`powermean.fe.absorb.absorb`) and
the system that follows is in the slopes only (:class:`_Projector`); no matrix of
the effect levels is formed.  When the absorber does not converge the projection is
LSQR on the explicit row-scaled ``[X, F]`` (the fallback).
Fitted values on positive rows are set to zero,
``delta = eps + tol``, and boundary fitted values within ``[-0.1 delta, delta]`` are set
to zero.  When every boundary fitted value is nonnegative the screen stops and removes
the rows whose fitted value is positive: the fitted vector is then a separating
direction to within the screen's tolerance.  Otherwise the next response is the positive
part of the boundary fitted values.  At the cap (100 iterations) nothing is removed, as
Stata's non-strict default does.

One rule of Stata is not copied (R8): its second stop ("no negative residuals" after
rounding the residuals at ``1e-8``) removes rows whose fitted values are still negative
or not converged; on the R60 two-way fixture it removes rows 33 to 52 that no
separating direction can reach (only 54 and 55 are separated).  Here the screen stops
where Stata stops, but of the rows that stop would remove it keeps only those whose
indicator is a
fixed point of ReLU's own projection (fitted value one on the set, nonnegative on the
other zero rows): on that fixture, 54 and 55.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse.linalg import lsqr

from powermean.fe.absorb import absorb
from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.groups import Grouping, _block

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

__all__ = [
    "FLAGGED_ATTEMPTS",
    "STATA",
    "UNCONFIRMED",
    "LightControls",
    "LightScreen",
    "flagged_controls",
    "light_separation",
]


@dataclass(frozen=True)
class LightControls:
    """The screens' controls; :data:`STATA` holds ``ppmlhdfe``'s defaults.

    ``simplex_inner`` is the accuracy of the partialling on the positive rows: Stata
    states ``1e-9`` for its absorber, but LSQR stopped at ``1e-9`` leaves residuals of
    that size on the rows, which the one-sided test at ``simplex_tol = 1e-12`` reads
    as both signs; the partialling is therefore solved to ``1e-14``.

    ``graph`` (owner's ruling R69, on by default) runs the two-block fixed-effect
    graph check before simplex; it has no Stata counterpart.
    """

    simplex_inner: float = 1e-14
    simplex_tol: float = 1e-12
    relu_tol: float = 1e-4
    relu_zero_tol: float = 1e-8
    relu_maxiter: int = 100
    max_sweeps: int = 100_000
    graph: bool = True


STATA = LightControls()
# Owner's ruling R85: the exact separation analysis that runs after a light screen
# flags a row gets this many rectifier attempts (its own work unit; the baseline
# allows 100).  Over the flagged fits measured (the 1,121-fit campaign's separated
# probes and fixtures, the verifier's designs at PPML and 1.5) every analysis that
# decided used one; an undecided one on the chain designs used 100 (about 40 s).
FLAGGED_ATTEMPTS = 10
# The note of a screen record whose rows were removed unconfirmed (R85).
UNCONFIRMED = "unconfirmed"
# A simplex residual on a zero row must exceed this multiple of the same residual's
# largest magnitude on the positive rows (zero in exact arithmetic) to count.
NOISE = 1e3


@dataclass(frozen=True)
class LightScreen:
    """What the screens removed: a mask over the rows, and each stage's record."""

    removed: npt.NDArray[np.bool_]
    graph: tuple[int, ...] = ()
    simplex: tuple[int, ...] = ()
    relu: tuple[int, ...] = ()
    relu_iterations: int = 0
    relu_stop: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Immutable original positions already used to update the FE walk ledger.
    unconfirmed_positions: IntArray | None = field(
        default=None, repr=False, compare=False
    )


def _codes(groups: tuple[IntArray, ...]) -> tuple[tuple[IntArray, int], ...]:
    found = []
    for codes in groups:
        _, inverse = np.unique(np.asarray(codes), return_inverse=True)
        found.append(
            (inverse.astype(np.intp), int(inverse.max()) + 1 if inverse.size else 0)
        )
    return tuple(found)


def _partialled(
    x: FloatArray,
    zero: npt.NDArray[np.bool_],
    blocks: tuple[tuple[IntArray, int], ...],
    tol: float,
    max_iter: int,
) -> FloatArray:
    """The slopes minus their projection on the effects fitted on the positive rows.

    The effects of each column are estimated on the positive rows only (Stata's
    positive-outcome mask) and applied to every row: by default by the package's
    weighted demeaning with the mask as weights (owner's rulings R73, R76, R84;
    :func:`_absorbed_partial`), by LSQR on the explicit indicator matrix of the
    positive rows where the absorber does not converge (the fallback).
    """
    if not blocks or not x.shape[1]:
        return np.array(x, dtype=np.float64, copy=True)
    absorbed = _absorbed_partial(x, zero, blocks, tol)
    if absorbed is not None:
        return absorbed
    effects = _design(np.zeros((x.shape[0], 0)), blocks)
    on_positive = effects[np.flatnonzero(~zero)]
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        found = lsqr(on_positive, x[~zero, j], atol=tol, btol=tol, iter_lim=max_iter)
        out[:, j] = x[:, j] - effects @ found[0]
    return out


class _Lazy:
    """The joint design ``[X, F]`` of the fallback, formed only when it is used."""

    def __init__(self, x: FloatArray, blocks: tuple[tuple[IntArray, int], ...]) -> None:
        self.parts, self.found = (x, blocks), None

    def __call__(self) -> Any:
        if self.found is None:
            self.found = _design(*self.parts)
        return self.found


def _absorbed_partial(
    x: FloatArray,
    zero: npt.NDArray[np.bool_],
    blocks: tuple[tuple[IntArray, int], ...],
    tol: float,
) -> FloatArray | None:
    """The slopes partialled by absorption, the effects fitted on the positive rows.

    The weights are the positive-outcome mask, so each level's effect is the
    weighted mean of its positive rows and the residual is formed on every row; each
    column at unit scale, so that ``tol`` on the weighted group means is relative to
    it.  ``None`` when a level has no positive row or the absorber does not converge.
    """
    size = np.max(np.abs(x), axis=0)
    size[size == 0] = 1.0
    try:
        prepared = prepare_weights(_grouping(blocks), (~zero).astype(np.float64))
        found = absorb(
            x / size,
            prepared,
            tuple(f"x{j}" for j in range(x.shape[1])),
            tolerance=tol,
            max_sweeps=ABSORB_SWEEPS,
            acceleration=True,
            _presolve_rows=True,
        )
    except (ValueError, FloatingPointError):
        return None
    if not found.converged:
        return None
    partialled: FloatArray = np.asarray(found.residual, dtype=np.float64) * size
    return partialled


def _design(x: FloatArray, blocks: tuple[tuple[IntArray, int], ...]) -> Any:
    """The sparse design ``[X, F]`` (every level indicator of every block)."""
    n = x.shape[0]
    parts = [sparse.csr_array(x)] if x.shape[1] else []
    rows = np.arange(n)
    for codes, levels in blocks:
        parts.append(sparse.csr_array((np.ones(n), (rows, codes)), shape=(n, levels)))
    return sparse.hstack(parts, format="csr")


def _wls_fit(
    u: FloatArray,
    design: Any,
    weights: FloatArray,
    tol: float,
    max_iter: int,
) -> FloatArray:
    """The weighted least-squares fitted values of ``u`` on ``design`` (LSQR).

    The projection is solved on the row-scaled system by LSQR (minimum norm, so
    redundant levels need no reference), at relative tolerance ``tol``.
    """
    return _lsqr_fit(u, design, weights, tol, max_iter)[0]


# LSQR's stops that solve the least-squares problem to its tolerances (``istop``
# 0, 1, 2, 4, 5); 3 and 6 are condition-number limits, 7 the iteration limit.
_LSQR_SOLVED = (0, 1, 2, 4, 5)


def _lsqr_fit(
    u: FloatArray,
    design: Any,
    weights: FloatArray,
    tol: float,
    max_iter: int,
) -> tuple[FloatArray, bool]:
    """:func:`_wls_fit` and whether LSQR stopped on its tolerances."""
    root = np.sqrt(weights)
    scaled = sparse.diags_array(root) @ design
    found = lsqr(scaled, u * root, atol=tol, btol=tol, iter_lim=max_iter)
    return np.asarray(design @ found[0], dtype=np.float64), found[1] in _LSQR_SOLVED


# The partialling of ReLU's projection: the absorber's own final controls
# (AbsorbedOptions: absorb_tol_final, absorb_max_sweeps, absorb_acceleration).  At
# Stata's inner tolerance (1e-8 on the weighted group means) the projection, whose
# weights are 1 and 6.7e7, misses the zero bridges of VERIFY-C89's bridge3 designs
# (rows 480 and 481) that the joint LSQR form and this tolerance find.
ABSORB_TOL = 2e-11
ABSORB_SWEEPS = 20_000
# A slope direction counts in the projection when its partialled column keeps more
# than this share of its weighted norm (the simplex screen's collinearity share).
SPAN_SHARE = 1e-9


def _grouping(blocks: tuple[tuple[IntArray, int], ...]) -> Grouping:
    """The grouping of the dense codes of :func:`_codes`, levels by first occurrence.

    The codes are integers already, so the labels need no encoding row by row.
    """
    found = []
    for j, (codes, levels) in enumerate(blocks):
        _, first = np.unique(codes, return_index=True)
        rank = np.empty(levels, dtype=np.intp)
        rank[np.argsort(first, kind="stable")] = np.arange(levels, dtype=np.intp)
        found.append(_block(f"fe{j}", rank[codes], list(range(levels))))
    return Grouping(tuple(found), np.arange(blocks[0][0].size, dtype=np.intp))


class _Projector:
    """ReLU's weighted least squares on ``[X, F]`` by absorption (R73, R76).

    The effects are partialled out of the slopes, together with the first response,
    by the package's weighted demeaning (the weights do not change within a screen,
    so the partialled slopes serve every iteration), and out of each later response
    alone, warm from the previous one.  The fitted values are the response minus the
    residual of the weighted least squares of its partialled values on the
    partialled slopes: a system of ``k`` columns, solved through the thin SVD of the
    row-scaled partialled slopes, each at the scale of its weighted norm before the
    partialling (a direction below :data:`SPAN_SHARE` of it is in the span of the
    effects).  Without effects only that system.  Prepared on its first use;
    ``fallback`` is set when the absorber does not converge, and the caller then uses
    the LSQR form (:func:`_projected`).
    """

    def __init__(
        self,
        x: FloatArray,
        blocks: tuple[tuple[IntArray, int], ...],
        weights: FloatArray,
    ) -> None:
        self.x = x
        self.root = np.sqrt(weights)
        self.fallback = False
        self.prepared: PreparedWeights | None = None
        self.state: Any = None
        self.basis: FloatArray | None = None
        self.blocks, self.weights, self.ready = blocks, weights, False

    def _prepare(self) -> None:
        """The weights of the absorber, formed on the first use only."""
        self.ready = True
        if self.blocks:
            try:
                self.prepared = prepare_weights(_grouping(self.blocks), self.weights)
            except (ValueError, FloatingPointError):
                self.fallback = True
        else:
            self._span(np.array(self.x, dtype=np.float64, copy=True))

    def _span(self, partialled: FloatArray) -> None:
        """The orthonormal basis of the row-scaled partialled slopes."""
        norms = np.sqrt(np.sum((self.root[:, None] * self.x) ** 2, axis=0))
        keep = norms > 0
        basis = np.zeros((self.x.shape[0], 0))
        if keep.any():
            unit = self.root[:, None] * partialled[:, keep] / norms[keep]
            left, values, _ = np.linalg.svd(unit, full_matrices=False)
            basis = left[:, values > SPAN_SHARE]
        self.basis = basis

    def _absorbed(self, u: FloatArray) -> FloatArray | None:
        """``u`` partialled (with the slopes on the first call), or ``None``."""
        prepared = self.prepared
        assert prepared is not None
        first = self.basis is None
        k = self.x.shape[1] if first else 0
        # Each slope at unit scale, so that the absorber's tolerance on the weighted
        # group means is relative to the column (the response is of order one).
        size = np.max(np.abs(self.x), axis=0) if k else np.ones(0)
        size[size == 0] = 1.0
        values = np.column_stack([self.x / size, u]) if k else u[:, None]
        names = (*(f"x{j}" for j in range(k)), "u")
        try:
            found = absorb(
                values,
                prepared,
                names,
                tolerance=ABSORB_TOL,
                max_sweeps=ABSORB_SWEEPS,
                acceleration=True,
                _presolve_rows=True,
                state=None if first else self.state,
            )
        except (ValueError, FloatingPointError):
            return None
        if not found.converged:
            return None
        residual = np.asarray(found.residual, dtype=np.float64)
        if first:
            self._span(residual[:, :k] * size)
        else:
            self.state = found.state
        return np.asarray(residual[:, k], dtype=np.float64)

    def fitted(self, u: FloatArray) -> FloatArray | None:
        """The weighted least-squares fitted values of ``u``; ``None`` to fall back."""
        if not self.ready:
            self._prepare()
        if self.fallback:
            return None
        residual = u if self.prepared is None else self._absorbed(u)
        if residual is None or self.basis is None:
            return None
        scaled = self.root * residual
        scaled = scaled - self.basis @ (self.basis.T @ scaled)
        return np.asarray(u - scaled / self.root, dtype=np.float64)


def _projected(
    u: FloatArray,
    projector: _Projector,
    design: Any,
    weights: FloatArray,
    controls: LightControls,
) -> FloatArray:
    """ReLU's projection of ``u``: absorbed, LSQR on ``[X, F]`` as the fallback.

    Owner's rulings R73, R76 and R84 ("default is absorption! Not explicit
    solve"): the absorbed projection (:class:`_Projector`) is the default; the
    LSQR solve on the explicit matrix of slopes and effect levels serves only where
    the absorber does not converge.
    """
    found = None if projector.fallback else projector.fitted(u)
    if found is not None:
        return found
    projector.fallback = True
    inner = max(controls.relu_tol**2, 1e-13)
    return _wls_fit(u, design(), weights, inner, controls.max_sweeps)


@dataclass(frozen=True)
class _Block:
    codes: IntArray
    n_levels: int


def _graph(
    zero: npt.NDArray[np.bool_], blocks: tuple[tuple[IntArray, int], ...]
) -> npt.NDArray[np.bool_]:
    """Zero rows removed by the two-block fixed-effect graph check (R55, R69).

    One pass of bounded cost: the strong components of the directed level graph
    (each row an arc from its first-block level to its second-block level, positive
    rows in both directions) and the longest-path potential of the component DAG
    (the existing :func:`powermean.solve.support._graph_direction`).  The direction
    ``-p`` on first-block levels and ``p`` on second-block levels is zero on every
    positive row and nonnegative on every zero row; the zero rows where it is
    positive are separated (a zero bridge between components).
    """
    from powermean.solve.support import _graph_direction  # noqa: PLC0415

    (first, n1), (second, n2) = blocks
    positive = np.flatnonzero(~zero).astype(np.intp)
    found = _graph_direction(
        _Block(first, n1),  # type: ignore[arg-type]
        _Block(second, n2),  # type: ignore[arg-type]
        positive=positive,
    )
    if found is None:
        return np.zeros(zero.size, dtype=bool)
    left, right = found
    direction = left[first] + right[second]
    return zero & (direction > 0)


def _simplex(
    zero: npt.NDArray[np.bool_],
    x: FloatArray,
    blocks: tuple[tuple[IntArray, int], ...],
    controls: LightControls,
) -> npt.NDArray[np.bool_]:
    """Zero rows removed by the simplex screen (one-sided collinear columns)."""
    removed = np.zeros(zero.size, dtype=bool)
    if not x.shape[1]:
        return removed
    # A coarse partialling first: on full-rank designs (the common case) it ends the
    # stage; a column within 1e-2 of collinearity is a candidate for the accurate one.
    coarse = _partialled(x, zero, blocks, controls.relu_tol, controls.max_sweeps)
    norms = np.sqrt(np.sum(coarse[~zero] ** 2, axis=0))
    scales = np.maximum(np.sqrt(np.sum(x[~zero] ** 2, axis=0)), 1.0)
    if x.shape[1] <= 1 and np.all(norms > 1e-2 * scales):
        return removed
    if (
        x.shape[1] > 1
        and np.linalg.matrix_rank(coarse[~zero] / scales, tol=1e-2) == x.shape[1]
        and np.all(norms > 1e-2 * scales)
    ):
        return removed
    within = _partialled(x, zero, blocks, controls.simplex_inner, controls.max_sweeps)
    positive = within[~zero]
    # Stata's ordered collinearity check on the positive rows: a column is flagged
    # when it is spanned by the earlier unflagged columns there.
    flagged = np.zeros(x.shape[1], dtype=bool)
    for j in range(x.shape[1]):
        kept_now = np.flatnonzero(~flagged[:j])
        column = positive[:, j]
        scale = max(float(np.sqrt(np.sum(x[~zero, j] ** 2))), 1.0)
        if kept_now.size:
            coef, *_ = np.linalg.lstsq(positive[:, kept_now], column, rcond=None)
            column = column - positive[:, kept_now] @ coef
        flagged[j] = float(np.sqrt(np.sum(column**2))) <= 1e-9 * scale
    if not flagged.any():
        return removed
    kept = np.flatnonzero(~flagged)
    for j in np.flatnonzero(flagged).tolist():
        column = within[:, j]
        if kept.size:
            coef, *_ = np.linalg.lstsq(
                within[~zero][:, kept], column[~zero], rcond=None
            )
            column = column - within[:, kept] @ coef
        boundary = column[zero]
        size = max(float(np.max(np.abs(boundary))), 0.0)
        if size == 0.0:
            continue
        # The residual's own roundoff, read on the positive rows where it is zero in
        # exact arithmetic, bounds what the zero rows can resolve: a value within
        # NOISE times it is a zero (phase 2b: family 284, residuals of 1e-12).
        noise = float(np.max(np.abs(column[~zero]))) if (~zero).any() else 0.0
        tol = max(
            controls.simplex_tol * max(size, float(np.max(np.abs(x[:, j]))), 1.0),
            NOISE * noise,
        )
        if np.all(boundary >= -tol):
            hit = boundary > tol
        elif np.all(boundary <= tol):
            hit = boundary < -tol
        else:
            continue
        rows = np.flatnonzero(zero)[hit]
        removed[rows] = True
    return removed


def _relu(
    zero: npt.NDArray[np.bool_],
    x: FloatArray,
    blocks: tuple[tuple[IntArray, int], ...],
    controls: LightControls,
) -> tuple[npt.NDArray[np.bool_], int, str]:
    """Zero rows removed by ReLU, its iterations and its stop."""
    n = zero.size
    removed = np.zeros(n, dtype=bool)
    if not zero.any():
        return removed, 0, "no zeros"
    eps = np.finfo(np.float64).eps
    weights = np.where(zero, 1.0, float(math.ceil(eps**-0.5)))
    delta = eps + controls.relu_tol
    design = _Lazy(x, blocks)
    projector = _Projector(x, blocks, weights)
    u = zero.astype(np.float64)
    for iteration in range(1, controls.relu_maxiter + 1):
        fitted = _projected(u, projector, design, weights, controls)
        fitted[~zero] = 0.0
        boundary = fitted[zero]
        boundary[(boundary >= -0.1 * delta) & (boundary <= delta)] = 0.0
        fitted[zero] = boundary
        if np.all(boundary >= 0):
            removed[zero] = boundary > 0
            return removed, iteration, "no negative predicted values"
        residual = u[zero] - boundary
        residual[np.abs(residual) <= controls.relu_zero_tol] = 0.0
        if np.all(residual >= 0):
            # Stata stops here and removes these rows; only those whose indicator is
            # itself a separating direction are removed (the rest is not copied, R8).
            proposed = boundary.copy()
            proposed[residual > delta] = 0.0
            verified = _verified(
                zero, proposed > 0, (projector, design), weights, controls
            )
            if verified is not None:
                removed[np.flatnonzero(zero)[verified]] = True
            return removed, iteration, "verified residual stop"
        u = np.where(zero, np.maximum(fitted, 0.0), 0.0)
    return removed, controls.relu_maxiter, "cap"


def _verified(
    zero: npt.NDArray[np.bool_],
    proposed: npt.NDArray[np.bool_],
    projection: tuple[_Projector, _Lazy],
    weights: FloatArray,
    controls: LightControls,
    *,
    rounds: int = 8,
) -> npt.NDArray[np.bool_] | None:
    """The part of a proposed set of zero rows whose indicator separates, if any.

    The indicator of the set is projected with ReLU's own weights and tolerances; the
    rows whose fitted value stays at one (within ``delta``) are kept and projected
    again, until the set is a fixed point: its fitted values are one on the set,
    nonnegative (within ``0.1 delta``) on the other zero rows.  That is ReLU's own
    first stop read on the proposed set; it costs one projection per round.  ``None``
    when nothing remains.  On the R60 two-way fixture Stata's second stop proposes rows
    33 to 52, 54 and 55; this keeps 54 and 55.
    """
    eps = np.finfo(np.float64).eps
    delta = eps + controls.relu_tol
    projector, design = projection
    current = proposed.copy()
    for _ in range(rounds):
        if not current.any():
            return None
        u = np.zeros(zero.size)
        u[np.flatnonzero(zero)[current]] = 1.0
        fitted = _projected(u, projector, design, weights, controls)[zero]
        keep = current & (fitted >= 1.0 - delta)
        if np.array_equal(keep, current) and np.all(fitted[~current] >= -0.1 * delta):
            return current
        current = keep
    return None


def light_separation(
    z: FloatArray,
    x: FloatArray,
    groups: tuple[IntArray, ...] = (),
    *,
    controls: LightControls = STATA,
    simplex_intercept: int | None = None,
) -> LightScreen:
    """The simplex and ReLU screens on the rows of ``z`` (after the closure).

    Parameters
    ----------
    z : array of float
        The outcomes (or the transformed outcomes) of the current rows.
    x : array of float, shape (n, k)
        The design columns of the current rows.
    groups : tuple of integer arrays
        The codes of each fixed-effect block on the current rows.
    simplex_intercept : int, optional
        Position of a formula intercept already spanned by the fixed effects.
        Simplex uses only the other columns. ReLU uses the supplied design.

    Returns
    -------
    LightScreen
        The rows removed (simplex first, then ReLU on the rows that remain), with
        each stage's record.
    """
    z = np.asarray(z, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64).reshape(z.size, -1)
    zero = z == 0
    removed = np.zeros(z.size, dtype=bool)
    if not zero.any():
        return LightScreen(removed, relu_stop="no zeros")
    blocks = _codes(tuple(groups))
    graph = np.zeros(z.size, dtype=bool)
    if controls.graph and len(blocks) == 2:
        graph = _graph(zero, blocks)
    removed |= graph
    if not (zero & ~removed).any():
        return LightScreen(
            removed, tuple(np.flatnonzero(graph).tolist()), relu_stop="no zeros"
        )
    keep = ~removed
    if graph.any():
        blocks = _codes(tuple(np.asarray(g)[keep] for g in groups))
    simplex = np.zeros(z.size, dtype=bool)
    simplex_design = x
    if simplex_intercept == 0:
        simplex_design = x[:, 1:]
    elif simplex_intercept is not None:
        simplex_design = np.delete(x, simplex_intercept, axis=1)
    simplex[np.flatnonzero(keep)] = _simplex(
        zero[keep], simplex_design[keep], blocks, controls
    )
    removed |= simplex
    keep = ~removed
    if simplex.any():
        blocks = _codes(tuple(np.asarray(g)[keep] for g in groups))
    relu, iterations, stop = _relu(zero[keep], x[keep], blocks, controls)
    rows = np.flatnonzero(keep)[relu]
    removed[rows] = True
    return LightScreen(
        removed,
        tuple(np.flatnonzero(graph).tolist()),
        tuple(np.flatnonzero(simplex).tolist()),
        tuple(rows.tolist()),
        iterations,
        stop,
    )


def flagged_controls(controls: Any) -> Any:
    """``controls`` (``SupportControls``) with the rectifier's attempts bounded (R85).

    The exact separation analysis that decides a fit after a light screen flagged a
    row runs at most :data:`FLAGGED_ATTEMPTS` rectifier attempts.
    """
    ir = controls.ir
    attempts = min(ir.max_attempts, FLAGGED_ATTEMPTS)
    return replace(controls, ir=replace(ir, max_attempts=attempts))
