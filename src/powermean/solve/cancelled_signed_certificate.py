"""Certificate actions for signed curvature on a single retained FE block."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.linalg import LinearOperator, cg

from powermean.fe.cancel import CancelStructure, segment_sum
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.cancelled_gamma import INVERSE_ERRORS, GammaInverse, matching_inverse
from powermean.solve.cancelled_gamma_certificate import (
    CheckedActions,
    OperatorCertificateFactor,
    _absolute_columns,
    _IndicatorColumns,
    checked_certificate_actions,
    positive_actions,
)
from powermean.solve.cancelled_gamma_certificate import offer as positive_offer
from powermean.solve.cancelled_ppml_tree import retained_lower
from powermean.solve.quantities import euclidean_norm
from powermean.systems.identified import IdentifiedState

_PANEL = 8
_EPS = np.finfo(float).eps * 0.5


@dataclass(frozen=True, eq=False)
class _Groups:
    level_total: FloatArray
    group_total: FloatArray
    kept: IndexArray
    anchor: int
    means: csr_matrix
    shares: csr_matrix
    remainder: csr_matrix
    envelope: csr_matrix
    relative_error: float
    share_error: float


def _groups(state: IdentifiedState, pad: float) -> _Groups | None:
    layout = state.design.structure
    selected = state.design.selected_columns
    if selected is None or len(layout.block_sizes) != 1:
        return None
    (levels,) = layout.block_sizes
    if levels < 2 or state.design.n_retained_identified != levels - 1:
        return None
    kept = selected[state.design.n_slopes_identified :] - state.design.n_slopes_full
    (anchor,) = np.setdiff1d(np.arange(levels), kept)
    (code,) = layout.retained_sorted_codes
    group = layout.sorted_codes
    k, pi = state.full_state.k, state.full_state.pi
    diagonal = np.bincount(code, weights=k, minlength=levels)
    mass = segment_sum(layout, k)
    if (diagonal <= 0.0).any() or (mass <= 0.0).any():
        return None
    absolute = np.abs(k)
    ratio = max(
        np.max(np.bincount(code, weights=absolute, minlength=levels) / diagonal),
        np.max(segment_sum(layout, absolute) / mass),
    )
    if not pad * ratio < 0.01:
        return None
    # Include the relative error of the signed sums, normalizations, square
    # roots and sparse group-by-level accumulation in the row majorants.
    relative = float(8.0 * pad * (1.0 + ratio))
    share_total = segment_sum(layout, pi)
    shares = pi / share_total[group]
    share_error = np.max(np.abs(shares - pi)) * int(layout.counts.max())
    scale_level = 1.0 / np.sqrt(diagonal[code])
    scale_group = np.sqrt(mass[group])
    shape = (layout.n_groups, levels)

    def grouped(values: FloatArray) -> csr_matrix:
        return coo_matrix((values, (group, code)), shape=shape).tocsr()

    mean = grouped(scale_group * scale_level / layout.counts[group])
    chosen = grouped(scale_group * scale_level * shares)
    remainder = grouped((k - shares * mass[group]) * scale_level / scale_group)
    envelope = grouped(absolute * scale_level / scale_group) + abs(chosen)
    return _Groups(
        diagonal,
        mass,
        kept,
        int(anchor),
        mean,
        chosen,
        remainder,
        envelope,
        relative,
        float(share_error),
    )


def _streamed_norm(matrix: csr_matrix, normal: FloatArray, pad: float) -> float:
    """Bound the projected Gram norm by streaming columns of its fourth power."""
    rows, columns = matrix.shape
    transpose = matrix.T.tocsr()
    absolute = abs(matrix)
    # A nonnegative Gram majorant bounds both the action norm and the
    # absolute dot-product arithmetic before projection.
    upper = float(np.max(absolute @ (absolute.T @ np.ones(rows)))) * (1.0 + pad)
    action_error = 6.0 * pad * upper
    dimension = min(rows, columns)
    outward = 4.0 * action_error * (upper + action_error) ** 3 * np.sqrt(dimension)
    normal_sq = float(normal @ normal)

    def project(panel: FloatArray) -> FloatArray:
        return panel - normal[:, None] * ((normal @ panel) / normal_sq)

    def action(panel: FloatArray) -> FloatArray:
        if rows <= columns:
            return matrix @ project(transpose @ panel)
        return project(transpose @ (matrix @ project(panel)))

    limit = 0.0
    for start in range(0, dimension, _PANEL):
        width = min(_PANEL, dimension - start)
        offsets = np.arange(width)
        panel = np.zeros((dimension, width))
        panel[start + offsets, offsets] = 1.0
        second = action(action(panel))
        fourth = action(action(second))
        limit = max(limit, float(np.max(np.sum(np.abs(fourth), axis=0))))
        # A later column cannot reduce this upper bound.
        if limit >= 1.0:
            return 1.0
    return float((limit * (1.0 + pad) + outward) ** 0.25)


def _retained_loss(groups: _Groups, pad: float) -> float:
    """Bound the normalized retained Hessian's subtracted symmetric part."""
    # On the complement of sqrt(D) times the constant, H_s is identity
    # minus p'p + sym(e'(p+a)). Completing the square bounds it above by
    # p'p + b'b/4 where b = sqrt(t)e + (p+a)/sqrt(t).
    p, a, e = groups.shares, groups.means, groups.remainder
    combined = p + a
    norm_e = euclidean_norm(e.data)
    norm_b = euclidean_norm(combined.data)
    ratio = norm_b / max(norm_e, norm_b / 8.0, np.finfo(float).tiny)
    t = float(np.sqrt(max(0.125, ratio)))
    comparison = vstack((p, 0.5 * (t * e + combined / t)), format="csr")
    majorant = vstack(
        (abs(p), 0.5 * (t * groups.envelope + combined / t)), format="csr"
    )
    norm = euclidean_norm(majorant.data)
    # Cover the perturbation of the comparison and of the constant-direction
    # projector from the computed diagonal. Both are relative to the majorant.
    formation = 8.0 * groups.relative_error * norm * norm
    return _streamed_norm(comparison, np.sqrt(groups.level_total), pad) + formation


def _retained_scale(groups: _Groups) -> FloatArray:
    """Bound each retained row and column maximum using group maxima."""
    root = np.sqrt(groups.level_total)
    p, a, e = groups.shares, groups.means, groups.remainder

    def peak(matrix: csr_matrix) -> FloatArray:
        return abs(matrix.multiply(root)).max(axis=1).toarray().ravel()

    total = p + e
    row = p.T @ peak(total) + abs(e).T @ peak(a)
    column = abs(total).T @ peak(p) + a.T @ peak(e)
    bound: FloatArray = groups.level_total + root * np.maximum(row, column)
    return bound


def _retained_absolute(
    layout: CancelStructure, weight: FloatArray, shares: FloatArray
) -> float:
    """Bound both row and column sums of the unsigned retained action."""
    (code,) = layout.retained_sorted_codes
    group = layout.sorted_codes
    # A row of the centred retained indicators has absolute mass at most 2.
    direct = 2.0 * (weight + shares * segment_sum(layout, weight)[group])
    adjoint = 2.0 * weight * (1.0 + segment_sum(layout, shares)[group])
    return max(
        float(
            np.bincount(
                code, image + (segment_sum(layout, image) / layout.counts)[group]
            ).max()
        )
        for image in (direct, adjoint)
    )


def _slope_defect(
    layout: CancelStructure, slopes: FloatArray, weight: FloatArray
) -> tuple[float, float]:
    """Bound the uniform-share term from rounding in the stored slopes."""
    (code,) = layout.retained_sorted_codes
    means = segment_sum(layout, slopes) / np.sqrt(layout.counts)[:, None]
    defect = euclidean_norm(means.ravel()) * np.sqrt(
        np.max(segment_sum(layout, weight * weight) / layout.counts)
    )
    return (
        float(defect * np.sqrt(np.bincount(code).max())),
        defect * euclidean_norm(slopes.ravel()),
    )


def _slope_envelopes(
    layout: CancelStructure, slopes: FloatArray, weight: FloatArray, shares: FloatArray
) -> tuple[float, float]:
    """Absolute Frobenius envelopes of the coupling and symmetric slope block."""
    (code,) = layout.retained_sorted_codes
    group = layout.sorted_codes
    retained, slopes_only = [], []
    for column in slopes.T:
        weighted = weight * column
        direct = weighted + shares * segment_sum(layout, weighted)[group]
        adjoint = weighted + weight * segment_sum(layout, shares * column)[group]
        image = 0.5 * (direct + adjoint)
        centered = image + (segment_sum(layout, image) / layout.counts)[group]
        retained.append(np.bincount(code, centered, minlength=layout.block_sizes[0]))
        slopes_only.append(slopes.T @ image)
    return euclidean_norm(np.ravel(retained)), euclidean_norm(np.ravel(slopes_only))


@dataclass(frozen=True, eq=False)
class _SlopeBlocks:
    coupling: FloatArray
    slope: FloatArray
    row_max: FloatArray


def _slope_columns(state: IdentifiedState) -> _SlopeBlocks:
    slopes = state.design.n_slopes_identified
    d = state.design.n_identified
    mat = np.empty((d, slopes))
    peak = np.zeros(d)
    unit = np.zeros(d)
    for j in range(slopes):
        unit[j] = 1.0
        forward, adjoint = state.jac_vec(unit), state.jac_t_vec(unit)
        unit[j] = 0.0
        mat[:, j] = 0.5 * (forward + adjoint)
        crossing = np.maximum(np.abs(forward), np.abs(adjoint))
        np.maximum(peak, crossing, out=peak)
        peak[j] = max(peak[j], np.max(crossing))
    return _SlopeBlocks(mat[slopes:], mat[:slopes], peak)


def _minimum(
    state: IdentifiedState,
    inverse: GammaInverse,
    blocks: _SlopeBlocks,
    retained_lower: float,
    roundoff: tuple[float, float, float],
) -> float:
    """Transfer positivity through the slope Schur complement and its residual."""
    retained_error, cross_error, slope_error = roundoff
    k = blocks.slope.shape[0]
    r = blocks.coupling.shape[0]
    if k == 0:
        return retained_lower
    empty = np.zeros(k)

    def principal(values: FloatArray) -> FloatArray:
        full = np.concatenate((empty, values))
        return 0.5 * (state.jac_vec(full)[k:] + state.jac_t_vec(full)[k:])

    def swept(values: FloatArray) -> FloatArray:
        return inverse.sweep(np.concatenate((empty, values)))[k:]

    def fused(values: FloatArray) -> FloatArray:
        return state.jac_symmetric_vec(np.concatenate((empty, values)))[k:]

    matrix = LinearOperator((r, r), matvec=fused, dtype=np.float64)
    preconditioner = LinearOperator((r, r), matvec=swept, dtype=np.float64)
    found = np.empty_like(blocks.coupling)
    residual = np.empty_like(found)
    for j in range(k):
        rhs = blocks.coupling[:, j]
        found[:, j], status = cg(
            matrix, rhs, M=preconditioner, rtol=1e-13, maxiter=inverse.limit
        )
        if status:
            return 0.0
        residual[:, j] = principal(found[:, j]) - rhs
    size = euclidean_norm(found.ravel())
    cross = euclidean_norm(blocks.coupling.ravel())
    error = (
        euclidean_norm(residual.ravel()) + retained_error * size + cross_error
    ) / retained_lower
    schur = blocks.slope - blocks.coupling.T @ found
    loss = (
        (cross + cross_error) * error
        + cross_error * size
        + slope_error
        + 4.0 * _EPS * r * cross * size
    )
    schur_lower = float(np.linalg.eigvalsh(0.5 * (schur + schur.T))[0]) - loss
    if schur_lower <= 0.0:
        return 0.0
    norm_inverse = 1.0 / retained_lower + (1.0 + (size + error) ** 2) / schur_lower
    return 1.0 / norm_inverse


def _signed_lower(
    state: IdentifiedState,
    groups: _Groups,
    pad: float,
    inverse: GammaInverse,
    *,
    tree_bound: float | None = None,
) -> float:
    layout = state.design.structure
    weight = np.abs(state.full_state.k)
    group = layout.sorted_codes
    count = layout.counts[group]
    shares = state.full_state.pi - 1.0 / count
    retained_abs = _retained_absolute(layout, weight, np.abs(shares))
    # Restrict arithmetic error to the scale of the affected block before
    # applying the Schur complement; the slope trace overwhelms a pinned FE bound.
    multiplier = pad + groups.share_error
    retained_error = multiplier * retained_abs
    if tree_bound is None:
        loss = _retained_loss(groups, pad)
        d = groups.level_total
        accuracy = (1.0 - groups.relative_error) ** 2 / (1.0 + groups.relative_error)
        retained = (
            accuracy * (1.0 - loss) * float(d.min()) * d[groups.anchor] / d.sum()
            - retained_error
        )
    else:
        retained = math.nextafter(tree_bound - retained_error, -math.inf)
    if retained <= 0.0:
        return 0.0
    x = state.design.design.centered_slopes[:, state.design.kept_slope_indices]
    absolute = np.abs(x)
    cross, slope = _slope_envelopes(layout, absolute, weight, np.abs(shares))
    cross_defect, slope_defect = _slope_defect(layout, x, weight)
    columns = _slope_columns(state)
    minimum = _minimum(
        state,
        inverse,
        columns,
        retained,
        (
            retained_error,
            multiplier * cross + cross_defect,
            multiplier * slope + slope_defect,
        ),
    )
    if minimum <= 0.0:
        return 0.0
    return _equilibrated_lower(
        state,
        groups,
        columns,
        absolute,
        minimum,
        pad=pad,
        defect=max(cross_defect, slope_defect),
    )


def positive_ppml_bound(
    state: IdentifiedState, max_sweeps: int
) -> tuple[float, GammaInverse | None]:
    """Offer the grounded proof and its weighted inverse at the current point."""
    growth = 32.0 * state.design.structure.n_rows * _EPS
    if growth >= 0.01:
        return 0.0, None
    pad = growth / (1.0 - growth)
    groups = _groups(state, pad)
    if groups is None:
        return 0.0, None
    curvature = state.full_state.k
    retained = retained_lower(
        state.design.structure,
        curvature,
        state.full_state.pi,
        groups.kept,
        groups.anchor,
    )
    if retained <= 0.0 or not math.isfinite(retained):
        return 0.0, None
    inverse = GammaInverse(state.design, curvature, max_sweeps, weight=curvature)
    return _signed_lower(state, groups, pad, inverse, tree_bound=retained), inverse


def _equilibrated_lower(
    state: IdentifiedState,
    groups: _Groups,
    columns: _SlopeBlocks,
    absolute: FloatArray,
    minimum: float,
    *,
    pad: float,
    defect: float,
) -> float:
    layout = state.design.structure
    weight = np.abs(state.full_state.k)
    group = layout.sorted_codes
    count = layout.counts[group]
    shares = state.full_state.pi - 1.0 / count
    (code,) = layout.retained_sorted_codes
    blocks = [_IndicatorColumns(code, groups.kept, groups.level_total.size)]
    # Lower-bound row-max scales by the symmetric diagonal. The grouped
    # retained diagonal is D times the diagonal of I - p'p - p'e - e'a.
    p, a, e = groups.shares, groups.means, groups.remainder
    loss = np.asarray((p.multiply(p) + (p + a).multiply(e)).sum(axis=0)).ravel()
    diagonal = groups.level_total * (1.0 - loss)
    low = np.concatenate((np.diag(columns.slope), diagonal[groups.kept]))
    high = np.concatenate(
        (np.zeros(columns.slope.shape[0]), _retained_scale(groups)[groups.kept])
    )
    max_scale = np.maximum(high, columns.row_max)
    # The slope and retained absolute column envelopes include the
    # magnitudes before cancellation, including the share correction.
    unsigned = _absolute_columns(
        layout,
        absolute,
        blocks,
        weight,
        np.ones(low.size),
        count=count,
        share_delta=shares,
    )
    # Column and row magnitudes enter the equilibration. Bound any additive
    # arithmetic error in an entry by the largest absolute column envelope.
    error = (pad + groups.relative_error + groups.share_error) * float(
        unsigned.max()
    ) + defect
    low -= error
    if (low <= 0.0).any():
        return 0.0
    scale = 1.0 / np.sqrt(low)
    col = _absolute_columns(
        layout, absolute, blocks, weight, scale, count=count, share_delta=shares
    )
    anorm = np.max((col * (1.0 + pad) + error * scale.sum()) * scale)
    high = max_scale * (1.0 + pad) + error
    inverse_norm = np.sqrt(high.sum() * high.max()) * (1.0 + pad)
    return float(np.nextafter(minimum / (anorm * inverse_norm), 0.0))


def offer(
    state: IdentifiedState, cutoff: float, max_sweeps: int
) -> OperatorCertificateFactor | None:
    """Offer checked actions on positive or signed current curvature."""
    if (state.full_state.k > 0.0).all():
        return positive_offer(state, cutoff, max_sweeps, True)
    return signed_actions(state, cutoff, max_sweeps, checked_certificate_actions)


def signed_actions[T](
    state: IdentifiedState,
    cutoff: float,
    max_sweeps: int,
    actions: CheckedActions[T],
    *,
    _inverse: GammaInverse | None = None,
) -> T | None:
    """Apply the existing signed conditioning proof before the requested solves."""
    if (state.full_state.k > 0.0).all():
        return positive_actions(
            state, cutoff, max_sweeps, True, "group_mean", actions=actions, _inverse=_inverse
        )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            growth = 32.0 * state.design.structure.n_rows * _EPS
            if growth >= 0.01:
                return None
            pad = growth / (1.0 - growth)
            groups = _groups(state, pad)
            if groups is None:
                return None
            omega = (
                state.full_state.pi
                * groups.group_total[state.design.structure.sorted_codes]
            )
            inverse = matching_inverse(
                _inverse, state.design, omega, max_sweeps, weight=omega
            ) or GammaInverse(state.design, omega, max_sweeps, weight=omega)
            lower = _signed_lower(state, groups, pad, inverse)
            if np.isfinite(lower) and lower > cutoff:
                return actions(state, inverse, lower, nonuniform=True)
    except INVERSE_ERRORS:
        pass
    return None
