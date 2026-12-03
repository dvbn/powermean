"""Current robust/cluster/multiway absorbed inference and D4 composition."""

from __future__ import annotations

import warnings

import numpy as np

from powermean.data.inference_requests import Multiway
from powermean.data.request_values import OMITTED
from powermean.fe.absorb_numeric import checked_product
from powermean.inference.absorbed_constant import (
    ConstantRow,
    _expected_slope_map_and_constant,
    _expected_within_rows,
)
from powermean.inference.absorbed_convergence_input import RequestedInput
from powermean.inference.absorbed_d4_scale import D4Input, adjusted_scale
from powermean.inference.absorbed_hc_scale import hc_scale
from powermean.inference.absorbed_preflight import (
    AbsorbedFrameRecord,
    AbsorbedPreflight,
    _preflight_matches,
    preflight_absorbed_scale,
)
from powermean.inference.absorbed_rows import influence_rows
from powermean.inference.absorbed_warnings import _raw_multiway, _reissue_port_warnings
from powermean.inference.bread import bread_influence, same_point_influence
from powermean.inference.convention import Covariance
from powermean.inference.multiway import MultiwayCovariance, multiway_covariance
from powermean.inference.psd import PsdAdjustment, reported_errors
from powermean.inference.ssc import direct_errors, primitive_estimate, scaled_covariance
from powermean.model.rows import evaluate_rows
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_geometry import compact_hessian
from powermean.solve.absorbed_certificate_scale import (
    FEScaleDetails,
    FEScaleEvidence,
    FEScaleInput,
    FEScaleResult,
)
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.reported import ReportedScale
from powermean.solve.sparse_matrix import SparseMatrix


def _same_bits(left: FloatArray, right: FloatArray) -> bool:
    """Bit equality of float64 vectors, including signed zeros."""
    return left.shape == right.shape and np.array_equal(
        np.ascontiguousarray(left).view(np.uint64),
        np.ascontiguousarray(right).view(np.uint64),
    )


def _bread_rows(
    scale_input: FEScaleInput, influence: FloatArray, *, legacy_constant: bool
) -> tuple[
    FloatArray,
    FloatArray | None,
    SparseMatrix | CompactMatrix | None,
    ConstantRow | None,
]:
    """Slope influence, with the expected bread inputs or a prepared constant."""
    geometry = scale_input.geometry
    point, sample, rows = (geometry.point, geometry.point.sample, geometry.rows)
    basis, design, request = (geometry.basis, geometry.design, scale_input.request)
    if request.bread == "observed":
        return influence, None, None, None
    if point.variance is None:
        exp_curv = np.array(rows.weights, dtype=np.float64)
    else:
        eval_res = evaluate_rows(
            sample.problem.response, point.q, variance=point.variance
        )
        exp_curv = checked_product(
            rows.weights, eval_res.fisher_curvature, "expected curvature"
        )
        if not np.isfinite(exp_curv).all() or (exp_curv < 0).any():
            raise FloatingPointError(
                "the expected curvature is negative or not representable"
            )
    if _same_bits(exp_curv, rows.curvature):
        if legacy_constant:
            return influence, exp_curv, geometry.hessian, None
        return influence, None, None, None
    within = _expected_within_rows(
        design,
        basis.grouping,
        rows.b,
        exp_curv,
        point.inner,
        legacy_constant=legacy_constant,
    )
    if within is not None:
        return within[0], None, None, within[1]
    exp_hess = compact_hessian(design, exp_curv, basis)
    if not legacy_constant:
        requested = same_point_influence(
            design, basis, rows.b, exp_hess, bread="expected"
        )
        return requested.influence, None, None, None
    columns, constant = _expected_slope_map_and_constant(
        design, basis, rows.b, exp_hess, exp_curv
    )
    if constant is not None:
        del exp_hess, exp_curv
        return bread_influence(design, basis, rows.b, columns), None, None, constant
    return bread_influence(design, basis, rows.b, columns), exp_curv, exp_hess, None


def generalized_scale(
    scale_input: FEScaleInput, preflight: AbsorbedPreflight | None
) -> FEScaleResult:
    """Evaluate the full current-point inference composition at ``scale_input``."""
    request = scale_input.request
    geometry = scale_input.geometry
    point = geometry.point
    influence = influence_rows(scale_input)
    pre = (
        preflight
        if preflight is not None and _preflight_matches(preflight, scale_input)
        else preflight_absorbed_scale(point.sample, request)
    )
    assert pre is not None
    if request.kind == "hc":
        return hc_scale(scale_input, pre, influence)
    bread_rows, exp_curv, exp_hess, constant = _bread_rows(
        scale_input,
        influence,
        legacy_constant=pre.psd == "cgm" and pre.applied.sequence == "legacy",
    )
    covariance, reported, details = compose_rows(
        scale_input,
        pre,
        bread_rows,
        exp_curv=exp_curv,
        exp_hess=exp_hess,
        constant=constant,
    )
    evidence = FEScaleEvidence(
        scale_input.binding, request, influence, covariance, reported, details=details
    )
    return FEScaleResult(scale_input, evidence)


def compose_rows(
    scale_input: FEScaleInput | RequestedInput,
    pre: AbsorbedPreflight,
    bread_rows: FloatArray,
    *,
    exp_curv: FloatArray | None,
    exp_hess: CompactMatrix | SparseMatrix | None,
    constant: ConstantRow | None,
) -> tuple[Covariance, ReportedScale, FEScaleDetails]:
    """Apply the original covariance conventions to rows of the requested bread."""
    request, order = scale_input.request, scale_input.order
    point, rows = scale_input.geometry.point, scale_input.geometry.rows
    active, applied = pre.units.identifiers, pre.applied
    preset_label = applied.convention.preset or "custom"
    active_rows = bread_rows[active]
    active_weights = rows.weights[active]
    multiway: MultiwayCovariance | None = None
    adjustment: PsdAdjustment | None = None
    frame_rec: AbsorbedFrameRecord | None = None
    held_warnings: list[warnings.WarningMessage] = []
    if request.uses_multiway:
        form: Multiway = "cgm" if request.multiway is OMITTED else request.multiway
        estimate, held_warnings = _raw_multiway(active_rows, pre.active_clusters, form)
        multiway = multiway_covariance(
            estimate, applied, form=form, dimensions=[n for n, _ in pre.active_clusters]
        )
        theta_cov = multiway.covariance
        factor_float = (
            float(applied.factor.value) if applied.factor is not None else 1.0
        )
        clusters_count: int | None = multiway.g_min
    else:
        estimate = primitive_estimate(
            active_rows,
            active_weights,
            frequency=rows.frequency,
            cluster=pre.active_clusters[0] if pre.active_clusters else None,
        )
        scaled = scaled_covariance(estimate, applied)
        theta_cov = scaled.covariance
        factor_float = float(scaled.factor)
        clusters_count = applied.counts.clusters[0] if applied.counts.clusters else None
    errors = direct_errors(theta_cov, order)
    rep_cov = None
    cov_err = None
    try:
        rep_cov = order.covariance(theta_cov)
    except FloatingPointError as exc:
        cov_err = str(exc)
    if pre.psd in ("cgm", "fixest"):
        info = D4Input(
            scale_input, pre, active_rows, exp_curv, exp_hess, form, cov_err, constant
        )
        adjustment, frame_rec = adjusted_scale(info, rep_cov, held_warnings)
        rep_cov = adjustment.adjusted
        errors = reported_errors(rep_cov)
    _reissue_port_warnings(held_warnings, adjustment)
    cov_rec = Covariance(
        covariance=theta_cov,
        kind=request.kind,
        factor=factor_float,
        count=pre.count,
        clusters=clusters_count,
        estimate=estimate,
        reference=applied.reference.kind,
    )
    details = FEScaleDetails(
        bread=request.bread,
        requested_ssc=request.ssc,
        resolved_preset=preset_label,
        ssc_source=pre.resolved.source,
        factor_owner="convention",
        units=pre.units,
        count=pre.count,
        rank=pre.rank,
        applied=applied,
        absorbed=pre.absorbed,
        multiway=multiway,
        psd=pre.psd,
        adjustment=adjustment,
        frame=frame_rec,
        hc=None,
        reported_covariance=rep_cov,
        covariance_error=cov_err,
    )
    reported = ReportedScale(gamma=point.theta, standard_errors=errors, order=order)
    return cov_rec, reported, details
