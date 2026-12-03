"""Bind an owned, checked joint IOLS endpoint to the ordinary FE result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from powermean.fe.reductions import immutable_array
from powermean.inference.absorbed_convergence import apply_inference
from powermean.interface.retained_result import RetainedAbsorbedResult
from powermean.results.absorbed_convergence import snapshot_convergence
from powermean.results.absorbed_history import RetainedHistorySnapshot, RetainedIolsWork
from powermean.results.absorbed_point_records import RetainedPointSnapshot
from powermean.results.absorbed_points import _compute_beta
from powermean.results.absorbed_retained import RetainedAbsorbedEnvelope, RetainedAdmissionReceipt
from powermean.results.absorbed_scale_cache import snapshot_initial_scale
from powermean.solve.absorbed_certificate_point import AdmittedPoint, FreshRows, InnerControls
from powermean.solve.absorbed_convergence_records import FEConvergencePoint
from powermean.solve.convergence import ConvergenceCheck, EquationCheck
from powermean.solve.iols.absorbed_fit import solve_prepared
from powermean.solve.iols.absorbed_terminal import endpoint_rows

if TYPE_CHECKING:
    from powermean.fe.certificate_basis import CertificateBasis
    from powermean.inference.absorbed import AbsorbedScale
    from powermean.interface.options import Specification
    from powermean.interface.retained_metadata import BoundDependence
    from powermean.interface.sample import SampleOutcome
    from powermean.interface.sample_records import SampleRequest
    from powermean.model.variance import FloatArray
    from powermean.results.absorbed_outcome_records import RetainedOutcomeSnapshot
    from powermean.solve.iols.absorbed_fit import PreparedGeometry


def fit_owned_iols(
    spec: Specification,
    outcome: SampleOutcome,
    snapshot: RetainedOutcomeSnapshot,
    dependence: BoundDependence,
    request: SampleRequest,
    geometry: PreparedGeometry,
    scale: AbsorbedScale,
    basis: CertificateBasis,
    *,
    start: FloatArray | None,
    before: float,
) -> RetainedAbsorbedResult:
    """Solve and contract the chosen request on the same retained sample and point."""
    sample, saved = outcome.sample, snapshot.sample
    assert sample is not None and saved is not None and sample.data.weights is None
    assert basis.grouping is sample.grouping
    options = spec.fe_solver_options
    assert options is not None and options.absorbed_options is not None
    controls = spec.options
    inner = options.absorbed_options
    space = geometry.model_space(outcome)
    variance = spec.estimator.variance
    solved = solve_prepared(
        (sample, request, space), variance, start=start,
        options=spec.iols_options, controls=controls,
        sample_analysis=options.sample_analysis, before=before, basis=basis,
        finish=lambda point: endpoint_rows(
            sample, space, point, scale.request.bread, controls.tol, basis=basis,
        ),
    )
    point = solved.point
    theta = immutable_array(point.state[:space.k] / space.sd)
    base = immutable_array(sample.problem.offset + space.x @ theta)
    q = immutable_array(point.index)
    anchor = AdmittedPoint(
        "iols", sample, variance, theta, base, q,
        InnerControls(inner.absorb_tol_final, inner.absorb_max_sweeps,
                      inner.absorb_acceleration, None),
        point,
    )
    check = ConvergenceCheck(
        "iols_stop", True,
        (
            EquationCheck("joint score", point.slope_score, "IOLS score scale", controls.gradient_tol),
            EquationCheck("FE level score", point.level_score, "maximum within-level mean score", controls.tol),
            EquationCheck("additive FE index", point.feasibility, "maximum fitted-index residual", 10 * solved.eps),
            solved.endpoint.check,
        ),
    )
    rows = FreshRows(point.rows.score, point.rows.observed_curvature, space.effects.weight, False)
    record = FEConvergencePoint(check, anchor, basis, rows, None, (), evaluation=point.rows)
    if solved.endpoint.influence is not None:
        record = apply_inference(record, scale, endpoint_rows=solved.endpoint.influence)
    initial = (
        None if record.inference is None else
        snapshot_initial_scale(record.inference, keep_influence=spec.keep_influence)
    )

    # Only a full block-coordinate iterate contains every level contribution.
    # Cell potentials and profiled shifts are recovered lazily from the fitted index.
    raw = None
    if space.effects.cells is None and not solved.profiled:
        bounds = space.effects.bounds + space.k
        raw = tuple(point.state[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True))
        raw = (raw[0] - space.x[0] @ theta, *raw[1:])
    retained_point = RetainedPointSnapshot(
        1, saved.key, saved.partition_key, "iols", saved, variance, anchor.inner,
        space.k, check.accepted, theta, _compute_beta(saved, theta), base, q,
        _raw_effects=raw,
    )
    history = RetainedHistorySnapshot(
        route="iols", sample_key=saved.key, sample=saved, variance=variance,
        retained=None, attempts=(), reason=record.status,
        message=record.inference_error or check.message, native=check.native_reason,
        final=None, partials=(), unreached=(), alarm=None, trigger=None,
        work=RetainedIolsWork(solved.evaluations, tuple(space.effects.fallbacks)),
        timing=None, point=retained_point, linear_state=None, _start=None, provider=None,
        provider_version=None, initial_assessment=None, no_measurable_progress=None,
        assessments=None, assessment_timing=None, options=controls,
        absorbed_options=inner, factorized=None, linear_controls=None,
    )
    receipt = RetainedAdmissionReceipt(
        route="iols", omega=saved.omega, variance_name=type(variance).__name__,
        nobs=saved.nobs, count=saved.count, n_slopes=space.k, n_effects=basis.n_kept,
        sample_digest=saved.fingerprint, has_selected_point=True, has_certificate=False,
        has_initial_scale=initial is not None, keep_influence=spec.keep_influence,
        same_preparation=True, same_outcome_sample=True, same_candidate_sample=True,
        same_selected_point=True, same_scale_input=initial is not None,
        theta_bytes=None, base_bytes=None, q_bytes=None, slope_map_bytes=None,
        request_identity=None if initial is None else scale.request.identity(),
    )
    envelope = RetainedAbsorbedEnvelope(
        "iols", spec.keep_influence, receipt, saved, snapshot, history, retained_point,
        None, sample.order_scale, initial,
        convergence=snapshot_convergence(record, saved, keep_influence=spec.keep_influence),
    )
    return RetainedAbsorbedResult(envelope, dependence=dependence)
