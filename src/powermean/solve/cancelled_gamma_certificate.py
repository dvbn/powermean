"""Operator certificates for mixed Gamma and NB2 fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol

import numpy as np

from powermean.fe.cancel import CancelStructure, segment_sum
from powermean.fe.geometry_design import OperatorProof
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.cancelled_gamma import (
    _ORIGINAL_TOLERANCE,
    INVERSE_ERRORS,
    GammaInverse,
    matching_inverse,
)
from powermean.solve.factorization import Factor
from powermean.solve.quantities import euclidean_norm
from powermean.systems.identified import IdentifiedState

_EMPTY = np.empty(0)
type CertificateTrial = Literal["group_mean", "observed", "ppml_symmetric"]


class _IndicatorColumns(NamedTuple):
    code: IndexArray
    kept: IndexArray
    size: int


class _Indicators(NamedTuple):
    columns: _IndicatorColumns
    lower: FloatArray
    upper: FloatArray


def _indicator_diagonals(
    state: IdentifiedState, curvature: FloatArray
) -> list[_Indicators]:
    geometry = state.design
    columns = geometry.selected_columns
    assert columns is not None
    retained = columns[geometry.n_slopes_identified :]
    design = geometry.design
    layout = design.structure
    groups = layout.sorted_codes
    count = layout.counts[groups]
    mean_weight = segment_sum(layout, curvature)[groups] / count
    blocks = []
    for code, start, size in zip(
        layout.retained_sorted_codes,
        design.block_starts,
        layout.block_sizes,
        strict=True,
    ):
        kept = retained[(retained >= start) & (retained < start + size)] - start
        if not kept.size:
            continue
        pairs = np.column_stack((groups, code))
        _, inverse, counts = np.unique(
            pairs, axis=0, return_inverse=True, return_counts=True
        )
        share = counts[inverse] / count
        low = np.bincount(code, curvature * (1.0 - share) ** 2, minlength=size)[kept]
        high = low + np.bincount(code, mean_weight * share, minlength=size)[kept]
        blocks.append(_Indicators(_IndicatorColumns(code, kept, size), low, high))
    return blocks


def _share_effect(
    layout: CancelStructure, k: FloatArray, delta: FloatArray, pad: float
) -> tuple[float, float]:
    """Bound the group share corrections and their positive symmetric parts."""
    # In weighted row coordinates each correction is a b', with
    # a = delta / sqrt(k) and b = sqrt(k). Its norm is ||a|| ||b||,
    # and its symmetric part has maximum eigenvalue (||a|| ||b|| + a'b) / 2.
    products = np.sqrt(
        segment_sum(layout, (delta * delta) / k) * segment_sum(layout, k)
    )
    penalty = 0.5 * (products + segment_sum(layout, delta))
    return float(products.max()) * (1.0 + pad), max(0.0, float(penalty.max())) * (
        1.0 + pad
    )


def _condition_lower(state: IdentifiedState, nonuniform: bool) -> float:
    """Bound the original row-max equilibrated reciprocal 1-norm condition.

    The admission proof bounds the selected unweighted Gram. The minimum row
    curvature transfers this lower bound to the weighted Gram. The difference
    for a uniform group share is bounded by the slope centring defect. For
    nonuniform shares, see the additional rank-one correction below.

    Diagonal envelopes bound the row-max scaling. If D_i is its diagonal,
    ||D H^-1 D||_1 <= ||D||_F max(D_i) / sigma_min(H). The absolute row design,
    computed through group means, supplies an upper 1-norm for D^-1 H D^-1.
    """
    geometry = state.design
    proof = geometry.selected_proof
    columns = geometry.selected_columns
    if proof is None or columns is None:
        return 0.0
    design, curvature = geometry.design, state.full_state.k
    layout = design.structure
    groups = layout.sorted_codes
    count = layout.counts[groups]
    x = design.centered_slopes[:, geometry.kept_slope_indices]
    diag_x = np.sum(curvature[:, None] * x * x, axis=0)
    eps = np.finfo(float).eps * 0.5
    growth = 16.0 * layout.n_rows * eps
    if not growth < 0.01:
        return 0.0
    pad = growth / (1.0 - growth)
    unweighted = (
        proof.selected_min_low
        if isinstance(proof, OperatorProof)
        else proof.selected_min_low - proof.delta_full
    )
    share_delta = None
    coupling = curvature_loss = 0.0
    if nonuniform:
        share_delta = state.full_state.pi - 1.0 / count
        coupling, curvature_loss = _share_effect(layout, curvature, share_delta, pad)
    retained_curvature = (1.0 - curvature_loss) * (1.0 - pad)
    before_roundoff = unweighted * curvature.min() * retained_curvature

    # The retained diagonal envelopes can only increase the trace allowance.
    # Round the slope-only trace down by more than the error of either sum.
    slope_roundoff = (1.0 - pad) * pad * float(diag_x.sum()) * (1.0 + coupling)
    if before_roundoff <= slope_roundoff:
        return 0.0

    blocks = _indicator_diagonals(state, curvature)
    low = np.concatenate([diag_x, *(block.lower for block in blocks)])
    high = np.concatenate([diag_x, *(block.upper for block in blocks)])
    trace = float(high.sum())
    means = segment_sum(layout, x) / layout.counts[:, None]
    origin_defect = euclidean_norm(np.ravel(means * np.sqrt(layout.counts)[:, None]))
    error = (pad * trace + origin_defect * np.sqrt(curvature.max() * trace)) * (
        1.0 + coupling
    )
    minimum = before_roundoff - error
    lower_scale = low * retained_curvature - error
    if minimum <= 0.0 or (lower_scale <= 0.0).any():
        return 0.0
    inv_scale = 1.0 / np.sqrt(lower_scale)
    column_abs = _absolute_columns(
        layout,
        np.abs(x),
        [block.columns for block in blocks],
        curvature,
        inv_scale,
        count=count,
        share_delta=share_delta,
    )
    anorm = np.max((column_abs * (1.0 + pad) + error * inv_scale.sum()) * inv_scale)
    high *= 1.0 + pad
    scale_sq = (1.0 + coupling) * np.sqrt(high.max() * high) + error
    inverse_norm_factor = np.sqrt(scale_sq.sum() * scale_sq.max()) * (1.0 + pad)
    return float(np.nextafter(minimum / (anorm * inverse_norm_factor), 0.0))


def _absolute_columns(
    layout: CancelStructure,
    absolute: FloatArray,
    blocks: list[_IndicatorColumns],
    curvature: FloatArray,
    inv_scale: FloatArray,
    *,
    count: IndexArray,
    share_delta: FloatArray | None,
) -> FloatArray:
    """Bound absolute column sums with the supplied inverse row scaling."""
    groups = layout.sorted_codes
    k = absolute.shape[1]
    row_abs = absolute @ inv_scale[:k]
    offset = k
    for block in blocks:
        width = block.kept.size
        weights = np.zeros(block.size)
        weights[block.kept] = inv_scale[offset : offset + width]
        scaled = weights[block.code]
        row_abs += scaled + segment_sum(layout, scaled)[groups] / count
        offset += width
    if share_delta is not None:
        row_abs = row_abs + segment_sum(layout, np.abs(share_delta) * row_abs)[groups]
    row_score = curvature * row_abs
    summed = row_score + segment_sum(layout, row_score)[groups] / count
    return np.concatenate(
        [
            absolute.T @ row_score,
            *(
                np.bincount(block.code, summed, minlength=block.size)[block.kept]
                for block in blocks
            ),
        ]
    )


@dataclass(frozen=True, eq=False)
class OperatorCertificateFactor(Factor):
    """Prepared operator actions for the score and the kept slope covectors."""

    score: FloatArray
    correction: FloatArray
    adjoint: FloatArray
    scaled_score: float

    def solve(self, rhs: FloatArray) -> FloatArray:
        """The prechecked correction for the current score."""
        if not np.array_equal(rhs, self.score):
            raise ValueError("operator certificate received another correction RHS")
        return self.correction

    def transpose_slopes(self, projection: FloatArray) -> FloatArray:
        """Only the prechecked slope projection is admitted by this adapter."""
        k, d = self.adjoint.shape[1], self.adjoint.shape[0]
        if (
            projection.shape != (k, d)
            or not np.array_equal(projection[:, :k], np.eye(k))
            or np.any(projection[:, k:])
        ):
            raise ValueError("operator certificate received another slope projection")
        return self.adjoint


class CheckedActions[T](Protocol):
    """Produce only the requested actions of a current, conditioned operator."""

    def __call__(
        self,
        state: IdentifiedState,
        inverse: GammaInverse,
        lower: float,
        *,
        nonuniform: bool,
        symmetric_trial: bool = False,
    ) -> T | None:
        """Return the checked actions, or decline this inverse."""
        ...


def offer(
    state: IdentifiedState,
    rcond_min: float,
    max_sweeps: int,
    nonuniform: bool,
    trial: CertificateTrial = "group_mean",
) -> OperatorCertificateFactor | None:
    """Offer a certificate for positive curvature at the current point."""
    return positive_actions(
        state,
        rcond_min,
        max_sweeps,
        nonuniform,
        trial,
        actions=checked_certificate_actions,
    )


def positive_actions[T](
    state: IdentifiedState,
    rcond_min: float,
    max_sweeps: int,
    nonuniform: bool,
    trial: CertificateTrial,
    *,
    actions: CheckedActions[T],
    _inverse: GammaInverse | None = None,
) -> T | None:
    """Offer checked current-point actions under the established positive proof."""
    curvature = state.full_state.k
    if (curvature <= 0.0).any():
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return _checked_actions(
                state,
                curvature,
                rcond_min,
                max_sweeps,
                nonuniform,
                trial=trial,
                actions=actions,
                inverse=_inverse,
            )
    except INVERSE_ERRORS:
        return None


def _checked_actions[T](
    state: IdentifiedState,
    curvature: FloatArray,
    rcond_min: float,
    max_sweeps: int,
    nonuniform: bool,
    *,
    trial: CertificateTrial,
    actions: CheckedActions[T],
    inverse: GammaInverse | None = None,
) -> T | None:
    lower = _condition_lower(state, nonuniform)
    weighted = None
    if (
        np.isfinite(lower)
        and lower <= rcond_min
        and nonuniform
        and trial == "ppml_symmetric"
    ):
        # Reuse the signed route's Schur and equilibration bounds. The
        # grounded PPML proof can also reuse its weighted inverse below.
        from powermean.solve.cancelled_signed_certificate import (  # noqa: PLC0415
            positive_ppml_bound,
        )

        lower, weighted = positive_ppml_bound(state, max_sweeps)
    if not np.isfinite(lower) or lower <= rcond_min:
        return None
    if trial != "group_mean":
        # Observed row curvature weights the preconditioner. For PPML,
        # k is also proportional to pi within each cancelled group, so
        # its Schur complement supplies the symmetric trial action.
        try:
            if weighted is None:
                weighted = matching_inverse(
                    inverse, state.design, curvature, max_sweeps, weight=curvature
                ) or GammaInverse(
                    state.design, curvature, max_sweeps, weight=curvature
                )
            found = actions(
                state,
                weighted,
                lower,
                nonuniform=nonuniform,
                symmetric_trial=trial == "ppml_symmetric",
            )
            if found is not None:
                return found
        except INVERSE_ERRORS:
            pass
    inverse = matching_inverse(inverse, state.design, curvature, max_sweeps) or GammaInverse(
        state.design, curvature, max_sweeps
    )
    return actions(state, inverse, lower, nonuniform=nonuniform)


def checked_certificate_actions(
    state: IdentifiedState,
    inverse: GammaInverse,
    lower: float,
    *,
    nonuniform: bool,
    symmetric_trial: bool = False,
) -> OperatorCertificateFactor | None:
    """Check the original correction, slope transposes and score metric."""
    curvature = state.full_state.k
    score = state.score
    action: Literal["general", "gram", "symmetric"] = (
        "general" if nonuniform else "gram"
    )
    trial_action = None
    if symmetric_trial:
        action = "symmetric"
        trial_action = state.jac_symmetric_vec
    correction = inverse.solve(
        score, state.jac_vec, action=action, trial_action=trial_action
    )
    if correction is None:
        return None
    if nonuniform:
        norm = _symmetric_score_norm(
            state, inverse, score, correction=correction if symmetric_trial else None
        )
        if norm is None:
            return None
    else:
        scale = float(np.max(np.abs(score), initial=0.0))
        if scale:
            normalized = correction / scale
            forward = state.jac_vec(normalized)
            adjoint = state.jac_t_vec(normalized)
            if (
                np.max(np.abs(0.5 * (forward + adjoint) - score / scale))
                > _ORIGINAL_TOLERANCE
            ):
                return None
        norm = euclidean_norm(np.sqrt(curvature) * inverse.index(correction))
    slopes = checked_transpose_slopes(
        state, inverse, lower, nonuniform=nonuniform, symmetric_trial=symmetric_trial
    )
    if slopes is None:
        return None
    return OperatorCertificateFactor(
        (_EMPTY.reshape(0, 0), np.empty(0, dtype=np.int32)),
        _EMPTY,
        lower,
        score,
        correction,
        slopes,
        norm,
    )


def checked_transpose_slopes(
    state: IdentifiedState,
    inverse: GammaInverse,
    lower: float,
    *,
    nonuniform: bool,
    symmetric_trial: bool = False,
) -> FloatArray | None:
    """Solve the original transpose equation for each reported slope covector."""
    if not np.isfinite(lower) or lower <= 0:
        return None
    action: Literal["general", "gram", "symmetric"] = (
        "symmetric" if symmetric_trial else "general" if nonuniform else "gram"
    )
    trial_action = state.jac_symmetric_vec if symmetric_trial else None
    d, k = state.design.n_identified, state.design.n_slopes_identified
    slopes = np.empty((d, k))
    rhs = np.zeros(d)
    for j in range(k):
        rhs[j] = 1.0
        found = inverse.solve(
            rhs, state.jac_t_vec, action=action, trial_action=trial_action
        )
        rhs[j] = 0.0
        if found is None:
            return None
        slopes[:, j] = found
    return slopes


def _symmetric_score_norm(
    state: IdentifiedState,
    inverse: GammaInverse,
    score: FloatArray,
    *,
    correction: FloatArray | None = None,
) -> float | None:
    def symmetrized(values: FloatArray) -> FloatArray:
        return 0.5 * (state.jac_vec(values) + state.jac_t_vec(values))

    scale = float(np.max(np.abs(score), initial=0.0))
    if scale == 0.0:
        return 0.0
    unit_score = score / scale
    if correction is None:
        metric = inverse.solve(
            unit_score,
            symmetrized,
            action="symmetric",
            trial_action=state.jac_symmetric_vec,
        )
    else:
        metric = correction / scale
        # Reuse the correction only if the two original actions also
        # validate it as a solution for the symmetric score norm.
        if np.max(np.abs(symmetrized(metric) - unit_score)) > _ORIGINAL_TOLERANCE:
            return None
    if metric is None:
        return None
    squared = float(unit_score @ metric)
    if not np.isfinite(squared) or squared <= 0.0:
        return None
    return float(scale * np.sqrt(squared))
