"""The private reporting constant of an absorbed fit: its functional and influence row.

``design/04_inference_and_effects.md``, Section 2.1.3 (the author's third-round D4
answer of 17 October 2026); ``design/02_computation.md``, Section 7; the M1.14 and
M1.15 nuisance geometry (:mod:`powermean.solve.absorbed_certificate_geometry`,
:mod:`powermean.fe.certificate_basis`); ``brief/G_NATIVE_SEQUENCE_FACTS.txt`` (read,
never copied); decisions D4, D51, D54 and D65.  Task M1.17, private: the consumer of
the retained geometry that the legacy sequence of :mod:`powermean.inference.psd`
needs for a fit whose reported coefficients hold no intercept.  Nothing here fits,
reselects a sample or reevaluates a formula; no coefficient, standard error, name or
option is added for the constant (D65).

Both reference programs recover a reporting constant for an absorbed fit from weighted
means: the constant is the weighted mean, over the estimation sample, of the total
absorbed effect at the fitted point, the effects being normalized so that this mean is
carried by the constant.  With the kept incidence ``E_J`` of the certificate basis
(``D = E M``; the total absorbed effect of row ``i`` is ``(E_J theta_J)_i``, the
``lift`` of the ``embed`` of the nuisance coordinates) and the staged weights ``w_i``
of the program at the fitted point, the constant is the linear functional

    c = L' theta_J,    L_p = sum_i w_i (E_J)_ip / sum_i w_i

of the nuisance coordinates (:func:`constant_functional`).  The staged weights are the
true weights for the linear route and the true weights times the IRLS working weight
``m^2 / V(m)`` of the row at the fitted point for a working variance (the fitted mean
``mu`` at ``tau = 1``, which is ``ppmlhdfe``'s ``true_w`` times ``mu``; their
normalization by a constant changes no weighted mean), the same quantity as the
expected curvature that the retained ``ExpectedInformationInputs`` of
:mod:`powermean.results.absorbed_geometry` forms; the caller supplies them.  Location
shifts of the programs (an offset subtracted, ``log(sd_y)`` added) do not enter the
covariance and are not formed.

Influence (:func:`constant_influence`).  The joint influence of row ``i`` on
``(theta_X, theta_J)`` is ``H^-1 B_i' b_i`` with ``B = [X, E_J]``, so the constant's
influence row is the same functional of the nuisance block,

    c_i = b_i (B_i v),    v = H^-T [0_K; L],

one transposed solve against the retained full joint Hessian ``H`` (the observed one of
the certificate, or the expected information assembled on the same basis for
``bread="expected"``) by the accepted sparse actions of the certificate (the
equilibration ``s``, the scaled ordinary ``A = S^-1 H S^-1``, its transient LU factor
and one ``T`` solve, ``v = S^-1 A^-T (S^-1 r)``, as ``slope_map`` forms ``W``).  The
slopes' own influence rows are the retained ones; this row sits beside them so that the
raw signed multiway port forms the constant's variance and its cross-covariances with
the slopes at the SAME fitted point, with the same cluster totals and the same factor
applied once by its owner.  No live factor, dense inverse, refit, substitute matrix or
unweighted mean: a failed factor or an undefined weight total refuses with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from powermean.fe.absorb import absorb
from powermean.fe.absorb_numeric import fresh_check, group_sums, prepare_weights
from powermean.fe.certificate_basis import CertificateBasis, embed, lift
from powermean.fe.groups import Grouping
from powermean.inference.bread import (
    SlopeMap,
    _expected_slope_rows,
    _slope_map_and_factor,
)
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray, _finite_result
from powermean.solve.absorbed_certificate_block import BlockFactor, block_factorized
from powermean.solve.absorbed_certificate_factor import Calls, FactorRecord, SuperLU
from powermean.solve.absorbed_certificate_geometry import equilibration, scaled_ordinary
from powermean.solve.compact_assembly import kept_block
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.sparse_matrix import SparseMatrix

if TYPE_CHECKING:
    from powermean.solve.absorbed_certificate_point import InnerControls


@dataclass(frozen=True, eq=False)
class ConstantRow:
    """The private reporting constant's functional and influence row, owned.

    Attributes
    ----------
    functional : array
        ``L`` over the kept nuisance coordinates ``J``.
    total : float
        ``sum_i w_i``, the weight total of the mean.
    map : array
        ``v = H^-T [0; L]``, one column over the slopes and ``J``.
    influence : array
        ``c_i = b_i (B_i v)`` for every row of the grouping, in its order.
    factor : FactorRecord or None
        The record of the transient ordinary factor of ``H`` (no live factor is kept).
        ``None`` for fixed-effect log-OLS by absorption, whose row is formed from
        the within regression without a factor of ``H``
        (:func:`within_constant`); ``functional``
        and ``map`` are then empty.
    """

    functional: FloatArray
    total: float
    map: FloatArray
    influence: FloatArray
    factor: FactorRecord | None


def constant_functional(basis: CertificateBasis, weights: FloatArray) -> FloatArray:
    """``L_p = sum_i w_i (E_J)_ip / sum_i w_i`` over the kept coordinates ``J``.

    Parameters
    ----------
    basis : CertificateBasis
        The kept incidence coordinates of the grouping.
    weights : array
        The staged weights of the program at the fitted point, one per row of the
        grouping, finite and nonnegative, with a positive total.

    Returns
    -------
    array
        ``L``, owned, one entry per kept coordinate; a reference level of a later
        block contributes to no coordinate, as the ``embed`` and ``lift`` of the basis
        give it no coefficient.

    Raises
    ------
    ValueError
        Weights that are not one finite nonnegative value per row, or a total that is
        not positive.
    """
    values = np.asarray(weights, dtype=np.float64)
    rows = basis.grouping.n_rows
    if values.shape != (rows,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("the staged weights are one finite nonnegative value per row")
    total = float(np.sum(values))
    if not total > 0:
        raise ValueError("the staged weights of the reporting constant sum to zero")
    functional = np.zeros(basis.n_kept)
    for block, position in zip(basis.grouping.blocks, basis.positions, strict=True):
        sums = group_sums(values, block.codes, block.n_levels)
        kept = position >= 0
        functional[position[kept]] += sums[kept]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        found: FloatArray = functional / total
    return _immutable(_finite_result(found, "the constant functional"))


def constant_influence(
    design: FloatArray,
    basis: CertificateBasis,
    b: FloatArray,
    hessian: SparseMatrix | CompactMatrix,
    weights: FloatArray,
    *,
    slope_factor: tuple[SlopeMap, SuperLU] | None = None,
) -> ConstantRow:
    """The private constant's influence row on every row (module docstring).

    Parameters
    ----------
    design : array
        ``X``, the scaled slopes of the certificate, one row per row of the grouping.
    basis : CertificateBasis
        The kept nuisance coordinates ``J`` of the same rows.
    b : array
        The raw weighted score multipliers, one per row.
    hessian : SparseMatrix or CompactMatrix
        The full joint bread ``H`` on the same basis.
    weights : array
        The staged weights of the program at the fitted point, one per row.
    slope_factor : tuple, optional
        The slope map and transient factor of this Hessian, if the slope solve
        left the factor on its original backend.

    Raises
    ------
    TypeError
        ``hessian`` is not a ``SparseMatrix`` or ``CompactMatrix``.
    ValueError
        Shapes that do not match the rows, the slopes and ``J``; a zero row or column
        of ``H`` (no scale); a factor that was refused or failed, with its reason; an
        undefined weight total.
    FloatingPointError
        A map or influence entry that is not representable.
    """
    if type(hessian) not in (SparseMatrix, CompactMatrix):
        raise TypeError("hessian must be a SparseMatrix or CompactMatrix")
    rows, k = design.shape
    size = k + basis.n_kept
    if b.shape != (rows,) or hessian.shape != (size, size) or not k:
        raise ValueError("the design, the scores and the Hessian are not aligned")
    if basis.grouping.n_rows != rows:
        raise ValueError("the basis belongs to other rows")
    functional = constant_functional(basis, weights)
    total = float(np.sum(np.asarray(weights, dtype=np.float64)))
    if slope_factor is None:
        scale = equilibration(hessian)
        ordinary = scaled_ordinary(hessian, scale)
        record, factor = block_factorized(
            ordinary,
            "ordinary",
            kept_block(basis, k),
            allowance=None,
            transpose_only=True,
        )
        if factor is None:
            raise ValueError(f"the bread has no factor: {record.reason}")
    else:
        slopes, factor = slope_factor
        scale, record = slopes.scale, slopes.factor
    rhs = np.concatenate([np.zeros(k), functional])
    with np.errstate(all="ignore"):
        mapped: FloatArray = Calls().solve(factor, rhs / scale, "T") / scale
    mapped = _finite_result(mapped, "the constant map")
    nuisance = lift(basis, embed(basis, mapped[k:]))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        full: FloatArray = design @ mapped[:k] + nuisance
        influence: FloatArray = b * full
    return ConstantRow(
        functional=functional,
        total=total,
        map=_immutable(mapped),
        influence=_immutable(_finite_result(influence, "the constant influence")),
        factor=record,
    )


def within_constant(
    design: FloatArray,
    weights: FloatArray,
    scores: FloatArray,
    influence: FloatArray,
) -> ConstantRow:
    """The private reporting constant's influence row, from the within regression.

    The constant is the weighted
    mean of the total absorbed effect, ``c = sum_i a_i (E alpha)_i / sum_i a_i``,
    and its influence row is ``c_i = b_i d_i' H^-1 l`` with ``H = D'AD`` and
    ``l = D'a / A - (xbar, 0)``, ``A = sum a``, ``xbar = X'a / A``.  The constant
    vector lies in the span of the indicators, so ``d_i' H^-1 D'a = 1``; and the
    slope rows of ``H^-1 D'`` are those of the within regression.  Hence

        c_i = b_i / A - xbar' u_i,

    ``u_i`` the slope influence rows of the within regression: no basis and no
    factor of ``H``.  ``design`` is ``X`` in the coordinates of ``influence``.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = float(np.sum(weights))
        mean = (weights @ design) / total
        row = scores / total - influence @ mean
    if not (np.isfinite(total) and total > 0 and np.isfinite(row).all()):
        raise FloatingPointError("the constant influence is not representable")
    return ConstantRow(
        functional=_immutable(np.zeros(0)),
        total=total,
        map=_immutable(np.zeros(0)),
        influence=_immutable(row),
        factor=None,
    )


def within_weighted_constant(
    design: FloatArray,
    grouping: Grouping,
    scores: FloatArray,
    *,
    curvature: FloatArray,
    weights: FloatArray,
    influence: FloatArray,
    inner: InnerControls,
) -> ConstantRow | None:
    """Apply an expected-weight nuisance mean to checked positive observed bread.

    With C the bread weights and t the expected weights divided by C and their
    total, g = P_FE,C t solves the nuisance part. Subtracting the already formed
    slope influence times X' C g imposes the zero slope right-hand side. This
    uses the original row coordinates even where a score is exactly zero.
    """
    if not (curvature > 0).all():
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            total = float(weights.sum())
            target = (weights / total) / curvature
            if not (np.isfinite(total) and total > 0 and np.isfinite(target).all()):
                return None
            prepared = prepare_weights(grouping, curvature)
            fit = absorb(
                target[:, None],
                prepared,
                ("constant",),
                tolerance=inner.tolerance,
                max_sweeps=inner.max_sweeps,
                acceleration=inner.acceleration,
                _allow_direct=False,
            )
            if not fit.converged:
                return None
            effect = target - fit.residual[:, 0]
            if (
                fresh_check((target - effect)[:, None], prepared).maximum
                > inner.tolerance
            ):
                return None
            influence_row = scores * effect - influence @ (
                design.T @ (curvature * effect)
            )
            row = _immutable(_finite_result(influence_row, "the constant influence"))
        return ConstantRow(
            _immutable(np.empty(0)), total, _immutable(np.empty(0)), row, None
        )
    except (FloatingPointError, ValueError, MemoryError, np.linalg.LinAlgError):
        return None


def _expected_within_rows(
    design: FloatArray,
    grouping: Grouping,
    scores: FloatArray,
    weights: FloatArray,
    inner: InnerControls | None,
    *,
    legacy_constant: bool,
) -> tuple[FloatArray, ConstantRow | None] | None:
    """Share one expected within action between slopes and the reporting constant."""
    rows = _expected_slope_rows(design, grouping, scores, weights, inner)
    if rows is None:
        return None
    if not legacy_constant:
        return rows, None
    try:
        return rows, within_constant(design, weights, scores, rows)
    except (FloatingPointError, MemoryError):
        return None


def _expected_slope_map_and_constant(
    design: FloatArray,
    basis: CertificateBasis,
    scores: FloatArray,
    hessian: SparseMatrix | CompactMatrix,
    curvature: FloatArray,
) -> tuple[FloatArray, ConstantRow | None]:
    """Solve the two expected-bread right-hand sides before releasing their factor."""
    k = design.shape[1]
    slopes, factor = _slope_map_and_factor(
        hessian, k, bread="expected", block=kept_block(basis, k)
    )
    # The independent constant would start on the original backend.
    if isinstance(factor, BlockFactor) and factor.fallback_detail is not None:
        return slopes.columns, None
    try:
        with np.errstate(all="raise"):
            constant = constant_influence(
                design, basis, scores, hessian, curvature, slope_factor=(slopes, factor)
            )
    except (FloatingPointError, ValueError):
        # The reporting call site owns the order of range diagnostics.
        constant = None
    return slopes.columns, constant


__all__ = [
    "ConstantRow",
    "constant_functional",
    "constant_influence",
    "within_constant",
]
