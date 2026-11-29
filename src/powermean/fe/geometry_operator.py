"""Original-operator evidence for one retained block, without a square Gram.

The joint absorber supplies only a finite projection candidate. Its stop status
is not rank evidence: all residuals below are evaluated again through the owned
centered design, with rounding enclosures. No fit, sample or root is selected.
"""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import numpy as np

from powermean.fe._cancel_storage import FloatStorage, IndexArray, IndexStorage
from powermean.fe.absorb_acceleration import conjugate_gradient
from powermean.fe.absorb_numeric import prepare_weights, zero_coefficients
from powermean.fe.admission_incidence import QuotientRank
from powermean.fe.admission_records import WorkLog, freeze_evidence
from powermean.fe.cancel import CancelStructure, segment_sum, to_original
from powermean.fe.geometry_gram import symmetric_gram
from powermean.fe.geometry_rank import _frobenius_upper
from powermean.fe.geometry_sparse import (
    OneBlockGramRounding,
    _cell_counts,
    _gamma_high,
    _product_high,
    _sum_high,
)
from powermean.fe.groups import Grouping, encode_block
from powermean.fe.retained import CenteredDesign
from powermean.model.variance import FloatArray

# A bounded candidate calculation, not a solver or absorption stopping rule.
# An unfinished finite candidate may still give a rigorous residual interval.
PROJECTION_SWEEPS = 64
PROJECTION_TOLERANCE = 2e-11


class RetainedNormBounds(NamedTuple):
    """Exact-real column norm squares and support sizes, in original code order."""

    diagonal_low: FloatStorage
    diagonal_high: FloatStorage
    level_rows: IndexStorage
    partial_support_rows: IndexStorage


class ProjectionBounds(NamedTuple):
    """Owned small Gram and original Schur interval for a finite candidate."""

    slope_gram: FloatStorage
    residual_gram: FloatStorage
    residual_gram_error_high: float
    schur_error_high: float
    coefficient_norm_high: float
    slope_norm_high: float
    cancelled_mean_norm_high: float
    slope_gram_error_high: float
    absorber_status: str
    absorber_sweeps: int
    absorber_visits: int
    absorber_operators: int
    absorber_diagnostic_passes: int


def _sqrt_high(value: float) -> float:
    return math.nextafter(math.sqrt(value), math.inf) if value > 0.0 else 0.0


def _sqrt_low(value: float) -> float:
    return math.nextafter(math.sqrt(value), 0.0) if value > 0.0 else 0.0


def _difference_low(left: float, right: float) -> float:
    return math.nextafter(left - right, -math.inf)


def _quotient_high(left: float, right: float) -> float:
    return math.nextafter(left / right, math.inf) if left else 0.0


def _gram_error(norm: float, rows: int) -> float:
    """Dot products and the paired-entry average of a small column Gram."""
    gamma = _gamma_high(rows + 1)
    relative = _sum_high(gamma, _product_high(_gamma_high(2), _sum_high(1.0, gamma)))
    return _product_high(relative, _product_high(norm, norm))


def retained_norm_bounds(
    structure: CancelStructure, rounding: OneBlockGramRounding, work: WorkLog
) -> RetainedNormBounds | None:
    """Enclose sum_g c_ga*(n_g-c_ga)/n_g without subtracting large Gram entries."""
    if len(structure.block_sizes) != 1:
        return None
    counts = work.run("operator_cell_counts", lambda: _cell_counts(structure))
    group = np.repeat(np.arange(structure.n_groups), np.diff(counts.group_ptr))
    cell = counts.group_count.astype(np.float64)
    total = structure.counts[group].astype(np.float64)
    levels = structure.block_sizes[0]
    with np.errstate(all="ignore"):
        terms = cell * ((total - cell) / total)
        raw = work.run(
            "operator_diagonal_bincount",
            lambda: np.bincount(counts.group_level, weights=terms, minlength=levels),
        )
        gamma_two = _gamma_high(2)
        gamma_sum = _gamma_high(rounding.max_level_rows)
        upper_factor = _product_high(
            _sum_high(1.0, gamma_two), _sum_high(1.0, gamma_sum)
        )
        lower_factor = _difference_low(1.0, gamma_two) * _difference_low(1.0, gamma_sum)
        lower_factor = math.nextafter(lower_factor, 0.0)
        low = np.maximum(np.nextafter(raw / upper_factor, -np.inf), 0.0)
        high = np.where(raw == 0.0, 0.0, np.nextafter(raw / lower_factor, np.inf))
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        return None
    partial = (cell > 0.0) & (cell < total)
    support = work.run(
        "operator_support_bincount",
        lambda: np.bincount(
            counts.group_level[partial], weights=total[partial], minlength=levels
        ),
    )
    # The rounding guard bounds each positive integer support sum by 2**50.
    level_rows = work.run(
        "operator_level_bincount",
        lambda: np.bincount(structure.retained_sorted_codes[0], minlength=levels),
    )
    return RetainedNormBounds(
        FloatStorage.store(low),
        FloatStorage.store(high),
        IndexStorage.store(level_rows.astype(np.intp)),
        IndexStorage.store(support.astype(np.intp)),
    )


def original_operator_bounds(
    design: CenteredDesign,
    quotient: QuotientRank,
    norms: RetainedNormBounds,
    rtol: float,
    work: WorkLog,
) -> tuple[float, float] | None:
    """Prove the original one-block null and reconstruction checks at rtol.

    Requires the exact quotient already verified against every difference row.
    An omitted nonzero level has witness -1 on its component's kept levels.
    Its null vector gathers a group-constant 0 or 1, so its forward product is
    exactly zero. Reconstruction gathers -1 except at the reference, and zero
    elsewhere. Only groups partly containing that reference incur error; the
    two centerings differ by at most 2*gamma_2 in each such row. The bound does
    not grow with the number of terms in the exact integer witness.
    """
    structure = design.structure
    if len(structure.block_sizes) != 1:
        return None
    gamma_two = _gamma_high(2)
    gamma_norm = _gamma_high(2 * structure.n_rows + 4)
    if not math.isfinite(gamma_norm):
        return None
    low, rows, support = (
        norms.diagonal_low.view(),
        norms.level_rows.view(),
        norms.partial_support_rows.view(),
    )
    held = set(quotient.kept)
    tiny = structure.n_rows * 2.0**-1060
    maximum = 0.0
    for column, witness in enumerate(quotient.witnesses):
        if column in held or not witness:
            continue
        work.begin("operator_witness_column")
        if any(
            numerator != -1 or denominator != 1 for _, numerator, denominator in witness
        ):
            return None
        centering = _product_high(2.0 * gamma_two, _sqrt_high(float(rows[column])))
        own_low = _difference_low(_sqrt_low(float(low[column])), centering)
        own_low = _difference_low(
            math.nextafter(_difference_low(1.0, gamma_norm) * own_low, -math.inf), tiny
        )
        error = _product_high(2.0 * gamma_two, _sqrt_high(float(support[column])))
        error = _sum_high(
            _product_high(
                _product_high(_sum_high(1.0, gamma_norm), 1.0 + 2.0**-53), error
            ),
            tiny,
        )
        if not own_low > 0.0:
            return None
        defect = _quotient_high(error, own_low)
        work.complete("operator_witness_column")
        maximum = max(maximum, defect)
    if not (math.isfinite(maximum) and maximum <= rtol):
        return None
    return 0.0, maximum


def _original_grouping(structure: CancelStructure) -> Grouping | None:
    """Use original row order so the absorber preserves the held code numbering."""
    cancel_codes = structure.cancel_codes
    retained_codes = structure.retained_sorted_codes[0][structure.inverse]
    cancelled = encode_block(cancel_codes, name="geometry_cancelled")
    retained = encode_block(retained_codes, name="geometry_retained")
    if not (
        np.array_equal(cancelled.codes, cancel_codes)
        and np.array_equal(retained.codes, retained_codes)
    ):
        return None
    return Grouping((cancelled, retained), structure.positions)


def _candidate_coefficients(
    design: CenteredDesign, quotient: QuotientRank, active: IndexArray, work: WorkLog
) -> tuple[FloatArray, tuple[str, int, int, int, int]] | None:
    """A finite candidate in the existing kept-level chart; no stop flag is trusted."""
    grouping = work.run(
        "operator_projection_grouping", lambda: _original_grouping(design.structure)
    )
    if grouping is None:
        return None
    prepared = work.run(
        "operator_projection_weights",
        lambda: prepare_weights(grouping, np.ones(grouping.n_rows)),
    )
    # Use the existing joint CG realization directly. A rank candidate needs no
    # optional sparse direct correction or its factorization workspace.
    coefficients = zero_coefficients(grouping, int(active.size))
    result = work.run(
        "operator_projection_absorb",
        lambda: conjugate_gradient(
            to_original(design.structure, design.centered_slopes[:, active]),
            prepared,
            coefficients,
            tolerance=PROJECTION_TOLERANCE,
            max_sweeps=PROJECTION_SWEEPS,
        ),
    )
    work.evidence = freeze_evidence((result.status, result.reason, result.work))
    full = result.point.coefficients[1]
    found = full[np.asarray(quotient.kept, dtype=np.intp)].copy()
    held = set(quotient.kept)
    with np.errstate(all="ignore"):
        for column, witness in enumerate(quotient.witnesses):
            if column in held:
                continue
            for position, numerator, denominator in witness:
                found[position] += (numerator / denominator) * full[column]
    if not np.isfinite(found).all():
        return None
    return found, (
        result.status,
        result.work.sweeps,
        result.work.visits,
        result.work.operators,
        result.work.diagnostic_passes,
    )


def _slope_gram(
    design: CenteredDesign, active: IndexArray, work: WorkLog
) -> FloatArray:
    """The original column-wise construction restricted to the small slope block."""
    gram = np.zeros((active.size, active.size))
    unit = np.zeros(design.n_columns)
    for out, column in enumerate(active):
        unit[column] = 1.0
        rows = work.run("operator_gram_forward", lambda: design.matvec_sorted(unit))
        original = work.run(
            "operator_gram_adjoint", partial(design.rmatvec_sorted, rows)
        )
        gram[:, out] = original[active]
        unit[column] = 0.0
    return symmetric_gram(gram)


def _cancelled_mean_high(
    design: CenteredDesign, x: FloatArray, x_high: float, work: WorkLog
) -> float:
    structure = design.structure
    sums = work.run("operator_slope_group_sum", lambda: segment_sum(structure, x))
    observed = _frobenius_upper(sums / np.sqrt(structure.counts)[:, None])
    observed = _quotient_high(observed, _difference_low(1.0, _gamma_high(4)))
    return _sum_high(
        observed, _product_high(_gamma_high(int(structure.counts.max())), x_high)
    )


def _projection_residuals(
    design: CenteredDesign,
    quotient: QuotientRank,
    active: IndexArray,
    candidate: FloatArray,
    work: WorkLog,
) -> tuple[FloatArray, FloatArray, float, float]:
    """Evaluate X-RW and R'(X-RW) again through the original owned operators."""
    k = int(active.size)
    full = np.zeros((sum(design.structure.block_sizes), k))
    full[np.asarray(quotient.kept, dtype=np.intp)] = candidate
    gathered = full[design.structure.retained_sorted_codes[0]]
    lift = np.zeros((design.structure.n_rows, k))
    vector = np.zeros(design.n_columns)
    for column in range(k):
        vector[design.n_slopes :] = full[:, column]
        lift[:, column] = work.run(
            "operator_projection_forward", lambda: design.matvec_sorted(vector)
        )
    x = design.centered_slopes[:, active]
    residual = x - lift
    adjoint = np.zeros((quotient.rank, k))
    kept = design.n_slopes + np.asarray(quotient.kept, dtype=np.intp)
    for column in range(k):
        values = residual[:, column]
        adjoint[:, column] = work.run(
            "operator_projection_adjoint",
            partial(design.rmatvec_sorted, values),
        )[kept]
    return residual, adjoint, _frobenius_upper(gathered), _frobenius_upper(lift)


def projected_slope_bounds(
    design: CenteredDesign,
    quotient: QuotientRank,
    active: IndexArray,
    *,
    mu: float,
    retained_top: float,
    rounding: OneBlockGramRounding,
    work: WorkLog,
) -> ProjectionBounds | None:
    """Enclose the exact original Schur complement using a checked residual.

    S lies between T'T-E'E/mu and T'T in exact arithmetic, with T=X-RW,
    E=R'T. Roundoff in both original-operator evaluations and the small Gram
    is enclosed. W is merely the absorber's finite candidate, in the original
    quotient chart. Its status, tolerance or recurrence residual admits nothing.
    """
    if len(design.structure.block_sizes) != 1:
        return None
    if not active.size:
        empty = FloatStorage.store(np.zeros((0, 0)))
        return ProjectionBounds(
            empty, empty, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "not_needed", 0, 0, 0, 0
        )
    try:
        return _projected_slope_bounds(
            design,
            quotient,
            active,
            mu=mu,
            retained_top=retained_top,
            rounding=rounding,
            work=work,
        )
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
        return None


def _projected_slope_bounds(
    design: CenteredDesign,
    quotient: QuotientRank,
    active: IndexArray,
    *,
    mu: float,
    retained_top: float,
    rounding: OneBlockGramRounding,
    work: WorkLog,
) -> ProjectionBounds | None:
    x = design.centered_slopes[:, active]
    x_high = _frobenius_upper(x)
    if not (2.0**-400 <= x_high <= 2.0**400 and mu > 0.0 and retained_top > 0.0):
        return None
    gram = _slope_gram(design, active, work)
    mean_high = _cancelled_mean_high(design, x, x_high, work)
    offered = _candidate_coefficients(design, quotient, active, work)
    if offered is None:
        return None
    candidate, absorption = offered
    residual, adjoint, gathered_high, lift_high = _projection_residuals(
        design, quotient, active, candidate, work
    )
    group_gamma = _gamma_high(rounding.max_group_rows + 1)
    tiny = design.structure.n_rows * 2.0**-1060
    lift_error = _sum_high(_product_high(2.0 * group_gamma, gathered_high), tiny)
    residual_error = _sum_high(
        lift_error, _product_high(_gamma_high(1), _sum_high(x_high, lift_high))
    )
    t_high = _frobenius_upper(residual)
    error_gram = _sum_high(
        _gram_error(t_high, design.structure.n_rows),
        _sum_high(
            _product_high(2.0 * t_high, residual_error),
            _product_high(residual_error, residual_error),
        ),
    )
    level_gamma = _gamma_high(rounding.max_level_rows)
    adjoint_relative = _sum_high(
        level_gamma, _product_high(_sum_high(1.0, level_gamma), group_gamma)
    )
    adjoint_error = _product_high(
        _product_high(
            2.0 * _sqrt_high(float(rounding.max_level_rows)), adjoint_relative
        ),
        t_high,
    )
    e_high = _sum_high(
        _sum_high(_frobenius_upper(adjoint), adjoint_error),
        _product_high(_sqrt_high(retained_top), residual_error),
    )
    schur_error = _sum_high(
        error_gram, _quotient_high(_product_high(e_high, e_high), mu)
    )
    coefficient_high = _sum_high(
        _frobenius_upper(candidate), _quotient_high(e_high, mu)
    )
    if not all(
        math.isfinite(v) for v in (mean_high, error_gram, schur_error, coefficient_high)
    ):
        return None
    small = symmetric_gram(residual.T @ residual)
    return ProjectionBounds(
        FloatStorage.store(gram),
        FloatStorage.store(small),
        error_gram,
        schur_error,
        coefficient_high,
        x_high,
        mean_high,
        _gram_error(x_high, design.structure.n_rows),
        *absorption,
    )
