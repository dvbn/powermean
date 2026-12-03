"""Clear-margin admission of the existing one-block chart by operator bounds.

The real matrix is [X,R]'[X,R], R=M_C F in the held original coordinates.
The actual small slope block is retained in a same-rank structural matrix H0.
Only retained/cross assembly errors perturb its null space. All inconclusive
tests decline to the existing Gram construction, with no numerical policy change.
"""

from __future__ import annotations

import math
from typing import NamedTuple, cast

import numpy as np

from powermean.fe._cancel_storage import IndexArray
from powermean.fe.admission_incidence import QuotientRank
from powermean.fe.geometry_design import NullProjection, OperatorProof
from powermean.fe.geometry_operator import (
    ProjectionBounds,
    RetainedNormBounds,
    _difference_low,
    _quotient_high,
    _sqrt_high,
    original_operator_bounds,
    projected_slope_bounds,
    retained_norm_bounds,
)
from powermean.fe.geometry_rank import (
    CLEAR_MARGIN,
    SelectionTracker,
    _block_majorant,
    _build_null_projection,
    _dependent_witnesses,
    _lower_bound_proven,
    _slopes_clear,
)
from powermean.fe.geometry_sparse import (
    OneBlockGramRounding,
    _gamma_high,
    _product_high,
    _sum_high,
    one_block_cross_rounding,
    one_block_gram_rounding,
    one_block_tree_bound,
)
from powermean.fe.geometry_storage import _build_record
from powermean.fe.retained import CenteredDesign


def operator_candidate(design: CenteredDesign, *, min_levels: int = 1024) -> bool:
    """Cost screen only; small or multiblock designs keep the existing method."""
    return (
        len(design.structure.block_sizes) == 1
        and design.structure.block_sizes[0] >= min_levels
        and design.n_slopes <= 64
    )


def operator_projection_cost(
    design: CenteredDesign, quotient: QuotientRank
) -> int | None:
    """Bound the existing null-projection work before allocating its witnesses."""
    held = set(quotient.kept)
    dependent = sum(bool(w) for c, w in enumerate(quotient.witnesses) if c not in held)
    r = quotient.rank
    linear = (design.structure.n_rows + design.n_columns) * max(design.n_slopes, 1)
    if r * dependent > 8 * linear or min(r, dependent) ** 2 > linear:
        return None
    return dependent


def _old_schur_error(
    projection: ProjectionBounds,
    *,
    mu: float,
    retained_top: float,
    retained_error: float,
    cross_error: float,
    levels: int,
    rank: int,
) -> float:
    """Enclose the old formula-order retained-eigenprojection and arithmetic.

    The old rank proof allows 16*levels*u*||G_RR|| for its eigendecomposition.
    Let A=R'R and B be that realized positive-rank truncation, D=A-B, Q=B B^+.
    Then A B^+ A-A = QD+DQ-D+D B^+D. Thus its projection defect, contracted
    against the minimum-norm full-retained coefficients W0, is at most
    (3 eta+eta^2/mu_B)||W0||^2; the held selected solution bounds ||W0||.
    This avoids applying a badly scaled ||R'X||^2/mu^2 bound to a perturbation
    of the same original R. Cross-block error and the actual projection dot,
    division, Gram, subtraction and symmetric-average operations are separate.
    """
    eig_error = _product_high(16.0 * levels * 2.0**-53, retained_top)
    delta = _sum_high(retained_error, eig_error)
    mu_b = _difference_low(mu, delta)
    if not (delta < 0.25 * mu and mu_b > 0.0):
        return math.inf
    eta = _product_high(2.0, delta)
    w = projection.coefficient_norm_high
    x = projection.slope_norm_high
    perturbation = _product_high(
        _sum_high(
            _product_high(3.0, eta), _quotient_high(_product_high(eta, eta), mu_b)
        ),
        _product_high(w, w),
    )
    amplification = _sum_high(1.0, _quotient_high(eta, mu_b))
    cross = _sum_high(
        _product_high(_product_high(2.0 * cross_error, amplification), w),
        _quotient_high(_product_high(cross_error, cross_error), mu_b),
    )
    z = _sum_high(_product_high(_sqrt_high(retained_top), x), cross_error)
    root_mu = math.nextafter(math.sqrt(mu_b), 0.0)
    projected = _quotient_high(2.0 * z, root_mu)
    project_error = _sum_high(
        _quotient_high(
            _product_high(
                2.0 * _gamma_high(levels + 1), _product_high(_sqrt_high(rank), z)
            ),
            root_mu,
        ),
        _product_high(_gamma_high(4), projected),
    )
    inflated = _sum_high(projected, project_error)
    arithmetic = _sum_high(
        _sum_high(
            _product_high(2.0 * projected, project_error),
            _product_high(project_error, project_error),
        ),
        _product_high(_gamma_high(rank + 1), _product_high(inflated, inflated)),
    )
    arithmetic = _sum_high(
        arithmetic,
        _product_high(
            _gamma_high(2),
            _sum_high(
                _sum_high(_product_high(x, x), projection.slope_gram_error_high),
                _product_high(inflated, inflated),
            ),
        ),
    )
    return _sum_high(
        projection.slope_gram_error_high,
        _sum_high(perturbation, _sum_high(cross, arithmetic)),
    )


class _ProofInput(NamedTuple):
    projection: ProjectionBounds
    norms: RetainedNormBounds
    mu: float
    real_top: float
    operator_defects: tuple[float, float]
    retained_error: float
    rounding: OneBlockGramRounding


class _Spectrum(NamedTuple):
    top: float
    top_low: float
    retained_top_low: float
    retained_top: float
    delta: float
    full_min: float
    ret_min: float
    selected_real_min: float


def _operator_inputs(
    design: CenteredDesign,
    quotient: QuotientRank,
    active: IndexArray,
    controls: tuple[float, float],
    tracker: SelectionTracker,
    *,
    canonical_only: bool,
) -> _ProofInput | None:
    work = tracker.operator_work
    if len(design.structure.block_sizes) != 1 or quotient.rank == 0:
        return None
    if operator_projection_cost(design, quotient) is None:
        return None
    tree = work.run(
        "operator_graph_bound", lambda: one_block_tree_bound(design.structure, quotient)
    )
    rounding = work.run(
        "operator_gram_rounding", lambda: one_block_gram_rounding(design.structure)
    )
    if tree is None or rounding is None:
        return None
    norms = retained_norm_bounds(design.structure, rounding, work)
    if norms is None:
        return None
    rtol = controls[0]
    op = original_operator_bounds(design, quotient, norms, rtol, work)
    if op is None:
        return None
    mu = tree.retained_min_low
    diagonal_high = float(norms.diagonal_high.view().max(initial=0.0))
    real_top = _product_high(2.0, diagonal_high)
    projection = projected_slope_bounds(
        design,
        quotient,
        active,
        mu=mu,
        retained_top=real_top,
        rounding=rounding,
        work=work,
    )
    if projection is None:
        return None
    rr = rounding.canonical_norm_high
    if not canonical_only:
        rr = max(rr, rounding.assembled_norm_high)
    return _ProofInput(projection, norms, mu, real_top, op, rr, rounding)


def _cross_error(
    design: CenteredDesign,
    projection: ProjectionBounds,
    rounding: OneBlockGramRounding,
    *,
    canonical_only: bool,
) -> float | None:
    if projection.slope_gram.shape[0]:
        crossed = one_block_cross_rounding(
            rounding,
            projection.slope_norm_high,
            projection.cancelled_mean_norm_high,
            n_slopes=projection.slope_gram.shape[0],
            n_levels=design.structure.block_sizes[0],
        )
        if crossed is None:
            return None
        xr = crossed.canonical_norm_high
        if not canonical_only:
            xr = max(xr, crossed.assembled_norm_high)
    else:
        xr = 0.0
    return xr


def _operator_spectrum(
    design: CenteredDesign,
    quotient: QuotientRank,
    inputs: _ProofInput,
    xr: float,
    controls: tuple[float, float],
) -> _Spectrum | None:
    projection, norms, mu, real_top, _, rr, _ = inputs
    rtol, gmin = controls
    delta = max(rr, _block_majorant(xr, rr))
    xx_error = projection.slope_gram_error_high
    x_square = _product_high(projection.slope_norm_high, projection.slope_norm_high)
    top = _sum_high(
        _sum_high(x_square, float(design.structure.n_rows)),
        _sum_high(xx_error, delta),
    )
    ret_low = _difference_low(float(norms.diagonal_low.view().max(initial=0.0)), rr)
    slope_diag = float(np.diag(projection.slope_gram.view()).max(initial=0.0))
    top_low = max(ret_low, _difference_low(slope_diag, 2.0 * xx_error))
    if not (
        ret_low > 0.0 and rr <= 0.5 * rtol * ret_low and delta <= 0.5 * rtol * top_low
    ):
        return None
    retained_top = _sum_high(real_top, rr)
    ann = np.asarray(quotient.annihilated_levels[0], dtype=bool)
    lows = norms.diagonal_low.view()[~ann]
    if np.any(lows - rr < _product_high(CLEAR_MARGIN * gmin * rtol, retained_top)):
        return None
    # G_selected >= a I iff its slope Schur exceeds
    # a*(I + W' A(A-aI)^-1 W), bounded using lambda_min(A)>=mu.
    floor = _product_high(max(gmin, CLEAR_MARGIN) * rtol, top)
    # Half mu is inexpensive to prove on ordinary clear cases. If that arbitrary
    # fraction falls short, ask the SAME Schur test for the existing rank/gap
    # floor plus the already enclosed assembly errors. No cutoff is relaxed.
    ret_min = _difference_low(mu, rr)
    if projection.slope_gram.shape[0]:
        required = _product_high(
            _sum_high(floor, _sum_high(xx_error, delta)), 1.0 + 64.0 * 2.0**-53
        )
        a = max(math.nextafter(0.5 * mu, 0.0), required)
        if a >= mu:
            return None
        full_min = _difference_low(_difference_low(a, xx_error), delta)
    else:
        # There is no slope Schur test. The selected matrix is the retained
        # principal matrix itself: its real margin is mu, never a requested
        # floor that can round above mu.
        a, full_min = mu, ret_min
    if not (math.isfinite(top) and min(full_min, ret_min) >= floor):
        return None
    return _Spectrum(top, top_low, ret_low, retained_top, delta, full_min, ret_min, a)


def _operator_slopes_clear(
    design: CenteredDesign,
    quotient: QuotientRank,
    inputs: _ProofInput,
    spectrum: _Spectrum,
    *,
    xr: float,
    controls: tuple[float, float],
    tracker: SelectionTracker,
) -> bool:
    projection, _, mu, _, _, rr, _ = inputs
    rtol, gmin = controls
    a, top = spectrum.selected_real_min, spectrum.top
    retained_top = spectrum.retained_top
    xx_error = projection.slope_gram_error_high
    if not projection.slope_gram.shape[0]:
        return True
    w_sq = _product_high(
        projection.coefficient_norm_high, projection.coefficient_norm_high
    )
    required = _product_high(
        a,
        _sum_high(1.0, _product_high(_quotient_high(mu, _difference_low(mu, a)), w_sq)),
    )
    floor = _sum_high(required, projection.schur_error_high)
    if _lower_bound_proven(projection.residual_gram.view(), floor, tracker) is None:
        return False
    schur_error = _old_schur_error(
        projection,
        mu=mu,
        retained_top=retained_top,
        retained_error=rr,
        cross_error=xr,
        levels=design.structure.block_sizes[0],
        rank=quotient.rank,
    )
    g_xx = projection.slope_gram.view().copy()
    if np.any(np.diag(g_xx) - 2.0 * xx_error < CLEAR_MARGIN * gmin * rtol * top):
        return False
    g_xx[np.diag_indices_from(g_xx)] += 2.0 * xx_error
    return _slopes_clear(
        g_xx,
        projection.residual_gram.view(),
        top,
        controls,
        diag_err=np.full(
            projection.slope_gram.shape[0],
            _sum_high(schur_error, projection.schur_error_high),
        ),
        tracker=tracker,
    )


def prove_operator_geometry(
    design: CenteredDesign,
    quotient: QuotientRank,
    active: IndexArray,
    controls: tuple[float, float],
    tracker: SelectionTracker,
    *,
    canonical_only: bool = False,
) -> tuple[OperatorProof, NullProjection | None] | None:
    """Prove all old rank/block/slope/operator decisions, or decline unchanged."""
    tracker.n_proof_attempts += 1
    inputs = _operator_inputs(
        design, quotient, active, controls, tracker, canonical_only=canonical_only
    )
    if inputs is None:
        return None
    xr = _cross_error(
        design, inputs.projection, inputs.rounding, canonical_only=canonical_only
    )
    if xr is None:
        return None
    spectrum = _operator_spectrum(design, quotient, inputs, xr, controls)
    if spectrum is None or not _operator_slopes_clear(
        design, quotient, inputs, spectrum, xr=xr, controls=controls, tracker=tracker
    ):
        return None
    dep = _dependent_witnesses(quotient)
    if dep is None:
        return None
    kept = design.n_slopes + np.asarray(quotient.kept, dtype=np.intp)
    null = _build_null_projection(kept, design.n_slopes + dep[0], dep[1], tracker)
    if dep[1].size and null is None:
        return None
    columns = tuple(int(c) for c in active) + tuple(int(c) for c in kept)
    proof = cast(
        OperatorProof,
        _build_record(
            OperatorProof,
            top_high=spectrum.top,
            top_low=spectrum.top_low,
            retained_top_low=spectrum.retained_top_low,
            delta_full=spectrum.delta,
            delta_ret=inputs.retained_error,
            full_min_low=spectrum.full_min,
            ret_min_low=spectrum.ret_min,
            selected_min_low=spectrum.full_min,
            max_null_defect=inputs.operator_defects[0],
            max_reconstruction_defect=inputs.operator_defects[1],
            design_identity=id(design),
            columns=columns,
            controls=controls,
        ),
    )
    return proof, null
