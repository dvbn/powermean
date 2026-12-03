"""Lower original-audit admission and value-binding checks before retained detachment.

``design/02_computation.md``, Section 7; ``plan/evidence/M1.15_contract.txt``, item 9;
``plan/evidence/M1.15_interfaces.txt``, Section 2.A;
``plan/evidence/M1.15_revision_B.txt`` (L2, F2); ``brief/layout_C_ownership.txt`` (P15).
A selected-root candidate (:mod:`powermean.solve.absorbed_root`) is re-admitted by
its accepted reader, its selected root point by the accepted admission, and its
convex initializer's native convergence history and original point. R41 reserves
certification and requested covariance checks for the selected result.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from powermean._prepare.compose import PreparedFrame
from powermean.data.fingerprint import sample_fingerprint
from powermean.data.sample_fe_state import FESample, same_bits
from powermean.fe.absorb_numeric import (
    checked_difference,
    checked_product,
    checked_quotient,
    group_sums,
)
from powermean.fe.admission_records import AdmissionWork
from powermean.fe.certificate_basis import (
    CertificateBasis,
    _same_structure,
    retention_basis,
)
from powermean.fe.connectivity import IndicatorRank
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.results.absorbed_history import AbsorbedRoute
from powermean.results.absorbed_retained import RetainedAdmissionReceipt
from powermean.results.absorbed_root_binding import bind_root
from powermean.results.absorbed_sample_binding import (
    UNBOUND,
    _check_prepared_matches_sample,
    _check_sample_integrity,
    _check_sample_slopes,
    _same_array_values,
    check_prepared_matches_sample,
)
from powermean.solve.absorbed_certificate import (
    CandidateAudit,
    FEPointCertificate,
    failed_gates,
)
from powermean.solve.absorbed_certificate_geometry import centered_gamma_design
from powermean.solve.absorbed_certificate_history import (
    CandidateHistory,
    index_history,
    linear_history,
    profiled_history,
    root_history,
)
from powermean.solve.absorbed_certificate_inner import _recovery_checks
from powermean.solve.absorbed_certificate_point import (
    AdmittedPoint,
    EffectEquations,
    WorkStep,
    admit_point,
    effect_equations,
    fresh_rows,
    problem_of,
)
from powermean.solve.absorbed_certificate_scale import (
    CovarianceRequest,
    FEScaleInput,
    FEScaleResult,
    admitted_scale,
    bound_request,
)
from powermean.solve.absorbed_convergence import (
    native_history_converged,
    replay_joint_point,
)
from powermean.solve.absorbed_convergence_records import FEConvergencePoint, FERequestedInference
from powermean.solve.absorbed_direction import IndexPoint
from powermean.solve.absorbed_root_records import AbsorbedRootCandidate
from powermean.solve.assessment import CertificateControls, certificate_controls
from powermean.solve.linear_absorbed_numeric import raw_slope_sums
from powermean.solve.linear_absorbed_state import AbsorbedLinearCandidate
from powermean.solve.newton_absorbed import IndexCandidate
from powermean.solve.newton_profiled import ProfiledCandidate
from powermean.solve.profiled_loss import FinalWorkPurpose
from powermean.solve.profiled_trigger import WholePoint
from powermean.solve.reported import coefficient_check

if TYPE_CHECKING:
    from powermean.results.absorbed_sample import (
        RetainedSampleSnapshot,
        SampleIdentityMap,
    )


@dataclass(frozen=True)
class AdmittedAbsorbedGraph:
    """Verified live audit and sample references and their finite admission receipt."""

    audit: CandidateAudit
    sample: FESample
    receipt: RetainedAdmissionReceipt


def _check_history(audit: CandidateAudit) -> CandidateHistory:
    """Re-admit candidate history with its accepted route reader and compare."""
    return _read_history(audit.history, audit.controls)


def _read_history(
    history: CandidateHistory,
    controls: CertificateControls | None = None,
    *,
    purpose: FinalWorkPurpose = "result",
) -> CandidateHistory:
    """Bind native history independently, with certificate controls when requested."""
    if type(history) is not CandidateHistory:
        raise TypeError("audit.history must be a CandidateHistory")
    candidate = history.candidate
    if type(candidate) is ProfiledCandidate:
        expected = profiled_history(candidate, purpose=purpose)
    elif type(candidate) is IndexCandidate:
        expected = index_history(candidate)
    elif type(candidate) is AbsorbedRootCandidate:
        expected = root_history(candidate)
    elif type(candidate) is AbsorbedLinearCandidate:
        expected = linear_history(candidate)
    else:
        raise TypeError("unsupported candidate type in CandidateHistory")
    if (
        controls is not None
        and isinstance(
            candidate, ProfiledCandidate | IndexCandidate | AbsorbedRootCandidate
        )
        and controls != certificate_controls(candidate.options)
    ):
        raise ValueError("audit.controls does not match candidate.options")
    id_attrs = ("sample", "final", "alarm", "trigger", "timing", "point")
    val_attrs = ("route", "variance", "retained", "reason", "message", "native", "work")
    is_lin = type(candidate) is AbsorbedLinearCandidate
    same_cand = is_lin or history.candidate is expected.candidate
    att_ok = len(history.attempts) == len(expected.attempts) and all(
        a is b for a, b in zip(history.attempts, expected.attempts, strict=True)
    )
    seq_ok = (tuple(history.partials), tuple(history.unreached)) == (
        tuple(expected.partials),
        tuple(expected.unreached),
    )
    if (
        not (same_cand and att_ok and seq_ok and candidate.sample is history.sample)
        or any(getattr(history, a) is not getattr(expected, a) for a in id_attrs)
        or any(getattr(history, a) != getattr(expected, a) for a in val_attrs)
    ):
        raise ValueError("audit.history does not match the admitted candidate reading")
    return history


def _admit_selected_point(history: CandidateHistory) -> AdmittedPoint:
    """Admit ``history.point`` with ``admit_point`` without solving or profiling."""
    pt_rec, cand = history.point, history.candidate
    if (
        type(cand) is ProfiledCandidate
        or type(cand) is IndexCandidate
        or type(cand) is AbsorbedRootCandidate
    ):
        assert history.variance is not None
        whole: Any = WholePoint(history.sample, history.variance, cast("Any", pt_rec))
        return admit_point(whole, cand.absorbed)
    if type(cand) is AbsorbedLinearCandidate:
        return admit_point(pt_rec, cand.controls)
    raise TypeError("unsupported candidate type")


def _linear_effect_equations(admitted: AdmittedPoint) -> EffectEquations:
    """Compute fresh WLS fixed-effect equations without FreshEquations replay."""
    sample = admitted.sample
    assert sample.grouping is not None
    blocks, a = sample.grouping.blocks, sample.data.weight_values
    e = checked_difference(sample.problem.response, admitted.q, "fresh residual")
    weighted = checked_product(a, e, "weighted residual")
    raw_slope_sums(sample, weighted)
    sums = tuple(group_sums(weighted, b.codes, b.n_levels) for b in blocks)
    totals = tuple(group_sums(a, b.codes, b.n_levels) for b in blocks)
    means = tuple(
        checked_quotient(s, d, "level mean") for s, d in zip(sums, totals, strict=True)
    )
    return EffectEquations(means, max(float(np.max(np.abs(m))) for m in means))


def _check_fresh_evidence(cert: FEPointCertificate, admitted: AdmittedPoint) -> None:
    """Compare ``cert.rows`` and ``cert.effects`` against ``admitted`` equations."""
    try:
        er = fresh_rows(admitted)
    except FloatingPointError:
        cr_any = (cert.rows, cert.effects, cert.geometry) != (None, None, None)
        if cr_any or "evaluation" not in cert.errors:
            raise ValueError(UNBOUND) from None
        return
    cr = cert.rows
    if cr is None or not (
        same_bits(cr.b, er.b)
        and same_bits(cr.curvature, er.curvature)
        and same_bits(cr.weights, er.weights)
        and cr.frequency == er.frequency
    ):
        raise ValueError(UNBOUND)
    try:
        fn = _linear_effect_equations if admitted.kind == "linear" else effect_equations
        exp_eff = fn(admitted)
    except FloatingPointError:
        if cert.effects is not None or "effects" not in cert.errors:
            raise ValueError(UNBOUND) from None
        return
    if cert.effects is None:
        raise ValueError(UNBOUND)
    c_max = np.asarray([cert.effects.maximum], dtype=np.float64)
    e_max = np.asarray([exp_eff.maximum], dtype=np.float64)
    means_ok = len(cert.effects.means) == len(exp_eff.means) and all(
        same_bits(a, b) for a, b in zip(cert.effects.means, exp_eff.means, strict=True)
    )
    if not same_bits(c_max, e_max) or not means_ok:
        raise ValueError(UNBOUND)


def _validate_scale_inputs(
    raw_scale: FEScaleResult,
    cert: FEPointCertificate,
    sample: FESample,
    expected_request: CovarianceRequest | None,
) -> tuple[bytes, tuple[object, ...]]:
    """Validate ``raw_scale.input`` and ``raw_scale.evidence`` bindings."""
    geom, meas, order = cert.geometry, cert.measures, sample.order_scale
    assert geom is not None
    assert meas is not None
    assert meas.slope_map is not None
    assert order is not None
    scale_input = raw_scale.input
    if type(scale_input) is not FEScaleInput:
        raise TypeError("scale.input must be an FEScaleInput")
    admitted_scale(raw_scale, scale_input)
    if scale_input.geometry is not geom:
        raise ValueError("scale_input.geometry is not certificate.geometry")
    if scale_input.order.omega != order.omega or not same_bits(
        scale_input.order.scale, order.scale
    ):
        raise ValueError("scale_input.order does not match sample.order_scale")
    if not same_bits(scale_input.slope_map, meas.slope_map):
        raise ValueError("scale_input.slope_map does not match measures.slope_map")
    bound_req = bound_request(scale_input.request, geom)
    req_id = bound_req.identity()
    if expected_request is not None and req_id != expected_request.identity():
        raise ValueError("scale_input.request does not match expected request")
    w_b = meas.slope_map.tobytes()
    exp_items = (
        *geom.binding(),
        ("W", (meas.slope_map.shape, w_b)),
        ("order", (order.omega, order.scale.tobytes())),
        ("request", req_id),
    )
    if (
        scale_input.binding.items != exp_items
        or raw_scale.evidence.binding.items != exp_items
    ):
        raise ValueError("scale binding does not match current geometry and sample")
    return w_b, req_id


def _check_scale(
    cert: FEPointCertificate,
    sample: FESample,
    expected_request: CovarianceRequest | None,
) -> tuple[bool, bytes | None, tuple[object, ...] | None]:
    """Validate ``cert._scale`` and ``cert.coefficients`` against original inputs."""
    raw_scale: FEScaleResult | None = getattr(cert, "_scale", None)
    k = cert.point.n_slopes
    geom, meas, order = cert.geometry, cert.measures, sample.order_scale
    if cert.coefficient_unreached:
        raise ValueError(
            "an unreached coefficient check belongs to its originating fit"
        )
    if (
        k == 0
        or geom is None
        or meas is None
        or meas.correction is None
        or meas.slope_map is None
        or order is None
        or cert.saturated  # no coefficient gate, no provider call (reported.saturated)
    ):
        if raw_scale is not None or cert.coefficients is not None:
            raise ValueError("unexpected scale or coefficient check on point")
        w_m = None if meas is None else meas.slope_map
        return False, (None if w_m is None else w_m.tobytes()), None
    if raw_scale is None or cert.coefficients is None:
        raise ValueError("missing scale or coefficient check on conditioned point")
    if type(raw_scale) is not FEScaleResult:
        raise TypeError("certificate._scale must be an FEScaleResult")
    w_bytes, req_id = _validate_scale_inputs(raw_scale, cert, sample, expected_request)
    rep = raw_scale.evidence.reported
    cc = cert.coefficients
    corr = rep.corrections(meas.correction[:k])
    ec = coefficient_check(corr, rep.standard_errors, cert.controls.coef_tol)
    arrs_ok = (
        _same_array_values(cc.corrections, ec.corrections)
        and _same_array_values(cc.standard_errors, ec.standard_errors)
        and np.array_equal(cc.passed, ec.passed)
        and _same_array_values(cc.ratios, ec.ratios)
    )
    if cc.coef_tol != ec.coef_tol or not arrs_ok:
        raise ValueError("certificate.coefficients does not match admitted scale")
    return True, w_bytes, req_id


def _same_basis_indices(given: object, expected: tuple[IndexArray, ...]) -> bool:
    """Compare canonical index vectors without invoking an untrusted array callback."""
    return (
        type(given) is tuple
        and len(given) == len(expected)
        and all(
            type(x) is np.ndarray
            and x.dtype == y.dtype
            and x.shape == y.shape
            and np.array_equal(x, y)
            for x, y in zip(given, expected, strict=True)
        )
    )


def _same_basis_rank(given: object, expected: IndicatorRank) -> bool:
    """Compare the primitive rank fields, not caller-defined rank equality."""
    if type(given) is not IndicatorRank:
        return False
    rank = given
    return _same_structure(
        (
            rank.levels,
            rank.n_components,
            rank.pairwise_components,
            rank.lower,
            rank.upper,
        ),
        (
            expected.levels,
            expected.n_components,
            expected.pairwise_components,
            expected.lower,
            expected.upper,
        ),
    )


def _check_certificate_point_and_basis(
    cert: FEPointCertificate | FEConvergencePoint,
    history: CandidateHistory,
    admitted: AdmittedPoint,
) -> None:
    """Validate ``cert.point`` and ``cert.basis`` against ``history`` and admitted.

    ``cert.basis`` is compared with a fresh-owned canonical expectation.  An
    authenticated fit construction is usable only after a complete current grouping
    comparison here; otherwise ``owned_basis`` performs its original validation.
    Every supplied field is still compared, never trusted as its own expectation.
    """
    pt = cert.point
    meta_ok = (pt.kind, pt.variance, pt.inner) == (
        admitted.kind,
        admitted.variance,
        admitted.inner,
    )
    vecs_ok = (
        same_bits(pt.theta, admitted.theta)
        and same_bits(pt.base, admitted.base)
        and same_bits(pt.q, admitted.q)
    )
    if (
        type(pt) is not AdmittedPoint
        or not (meta_ok and vecs_ok)
        or pt.sample is not history.sample
        or pt.record is not history.point
    ):
        raise ValueError(UNBOUND)
    assert history.sample.grouping is not None
    eb = retention_basis(history.sample, cert.basis)
    b = cert.basis
    if (
        type(b) is not CertificateBasis
        or b.grouping is not history.sample.grouping
        or not _same_structure(
            (b.route, b.rows, b.echelon, b.witnesses),
            (eb.route, eb.rows, eb.echelon, eb.witnesses),
        )
        or not _same_basis_rank(b.rank, eb.rank)
        or not (
            _same_basis_indices((b.selected,), (eb.selected,))
            and _same_basis_indices(b.references, eb.references)
            and _same_basis_indices(b.columns, eb.columns)
            and _same_basis_indices(b.positions, eb.positions)
        )
    ):
        raise ValueError(UNBOUND)


def _replay_convergence(
    history: CandidateHistory, record: FEConvergencePoint
) -> FEConvergencePoint:
    candidate = history.candidate
    native: str
    newton_stall = False
    if not isinstance(
        candidate, (ProfiledCandidate, IndexCandidate, AbsorbedRootCandidate)
    ):
        raise ValueError(UNBOUND)
    if isinstance(candidate, AbsorbedRootCandidate):
        if candidate.target_stage is None or candidate.convergence is None:
            raise ValueError(UNBOUND)
        stage = candidate.stages[candidate.target_stage]
        attempt = stage.attempts[stage.retained]
        native = attempt.native
        newton_stall = attempt.newton_stall
        converged = native == "native_stop"
    else:
        native = history.reason
        converged = native_history_converged(history)
    replayed = replay_joint_point(
        WholePoint(
            history.sample, candidate.variance, cast("Any", record.point.record)
        ),
        candidate.options,
        candidate.absorbed,
        native_reason=native,
        native_converged=converged,
        basis=record.basis,
    )
    if newton_stall:
        from powermean.solve.absorbed_convergence import at_newton_stall

        replayed = at_newton_stall(replayed)
    if record.newton is not None and replayed.check.accepted and replayed.rows is not None:
        from powermean.solve.joint_newton_check import replay_action

        design = history.sample.design
        matrix = np.empty((history.sample.count, 0)) if design is None else design.matrix
        equation = replay_action(
            record.newton, matrix, record.basis, replayed.rows, candidate.options.tol
        )
        replayed = replace(replayed, check=replace(
            replayed.check, equations=(*replayed.check.equations, equation)
        ), newton=record.newton)
    return replayed


def _matching_replay(actual: FEConvergencePoint, expected: FEConvergencePoint) -> bool:
    checks, replay = actual.check, expected.check
    if (
        checks.native_reason != replay.native_reason
        or checks.native_converged != replay.native_converged
        or len(checks.equations) != len(replay.equations)
    ):
        return False
    for a, b in zip(checks.equations, replay.equations, strict=True):
        if (a.name, a.units, a.bound, a.reason) != (b.name, b.units, b.bound, b.reason):
            return False
        if np.float64(a.residual).tobytes() != np.float64(b.residual).tobytes():
            return False
    if any(
        (a is None) != (b is None)
        for a, b in (
            (actual.rows, expected.rows),
            (actual.effects, expected.effects),
            (actual.evaluation, expected.evaluation),
        )
    ):
        return False
    if actual.rows is not None and expected.rows is not None:
        arow, brow = actual.rows, expected.rows
        if arow.frequency != brow.frequency or not all(
            same_bits(a, b)
            for a, b in (
                (arow.b, brow.b),
                (arow.curvature, brow.curvature),
                (arow.weights, brow.weights),
            )
        ):
            return False
    if actual.effects is not None and expected.effects is not None:
        aeff, beff = actual.effects, expected.effects
        if (
            aeff.maximum != beff.maximum
            or len(aeff.means) != len(beff.means)
            or not all(
                same_bits(a, b) for a, b in zip(aeff.means, beff.means, strict=True)
            )
        ):
            return False
    return (
        actual.evaluation is None
        or expected.evaluation is None
        or same_bits(
            actual.evaluation.fisher_curvature, expected.evaluation.fisher_curvature
        )
    )


def _check_convergence(
    record: FEConvergencePoint,
    history: CandidateHistory,
    expected_request: CovarianceRequest | None,
) -> tuple[bool, None, tuple[object, ...] | None]:
    """Bind a supplied convergence handoff to its original point, rows, and request."""
    admitted = _admit_selected_point(history)
    _check_certificate_point_and_basis(record, history, admitted)
    expected = _replay_convergence(history, record)
    if expected.check.accepted and record.newton is None:
        # Every final default endpoint needs the action independently of the
        # supplied audit's optional fields. Removing both the action and its
        # equation must not turn the old base replay into sufficient proof.
        raise ValueError(UNBOUND)
    if not _matching_replay(record, expected):
        raise ValueError(UNBOUND)
    inference = record.inference
    if inference is None:
        return False, None, None
    if (
        type(inference) is not FERequestedInference
        or not FERequestedInference._matches_products(inference)
        or not record.accepted
        or inference.point is not record.point
        or inference.rows is not record.rows
        or inference.basis is not record.basis
        or not same_bits(inference.reported.gamma, admitted.theta)
        or history.sample.order_scale is None
        or inference.order.omega != history.sample.order_scale.omega
        or not same_bits(inference.order.scale, history.sample.order_scale.scale)
    ):
        raise ValueError(UNBOUND)
    req_id = inference.request.identity()
    if expected_request is not None and req_id != expected_request.identity():
        raise ValueError(UNBOUND)
    return True, None, req_id


def _check_certificate(
    audit: CandidateAudit,
    history: CandidateHistory,
    expected_request: CovarianceRequest | None,
) -> tuple[bool, bytes | None, tuple[object, ...] | None]:
    """Validate ``audit.certificate`` against ``history.point`` and sample."""
    cert = audit.certificate
    if audit.convergence is not None:
        return _check_convergence(audit.convergence, history, expected_request)
    if history.point is None:
        if cert is not None:
            raise ValueError("audit.certificate must be None when history has no point")
        return False, None, None
    if history.route == "linear" and cert is None:
        # Fixed-effect log-OLS is solved by absorption and holds no certificate
        # (owner's ruling 52): its history ends "complete" or with a named failure.
        return False, None, None
    if type(cert) is not FEPointCertificate:
        raise ValueError("a selected point requires its FEPointCertificate")
    if cert.controls != audit.controls:
        raise ValueError("certificate.controls does not match audit.controls")
    admitted = _admit_selected_point(history)
    _check_certificate_point_and_basis(cert, history, admitted)
    _check_fresh_evidence(cert, admitted)
    if cert.geometry is not None:
        geom = cert.geometry
        d_mat = history.sample.design
        z_mat = np.zeros((history.sample.count, 0), dtype=np.float64)
        exp_design: FloatArray = z_mat if d_mat is None else d_mat.matrix
        if geom.slope_center:
            centered = centered_gamma_design(
                exp_design,
                geom.rows.curvature,
                cert.point.variance,
                history.sample.omega,
            )
            if centered is None or centered[1] != geom.slope_center:
                raise ValueError(UNBOUND)
            exp_design = centered[0]
        links_ok = (geom.point, geom.rows, geom.basis) == (
            cert.point,
            cert.rows,
            cert.basis,
        )
        if not links_ok or not same_bits(geom.design, exp_design):
            raise ValueError(UNBOUND)
    tol, tol_s = cert.controls.tol, cert.controls.tol_secondary
    if cert.strict != failed_gates(cert, tol) or cert.secondary != failed_gates(
        cert, tol_s
    ):
        raise ValueError("certificate gate verdicts do not match certificate evidence")
    return _check_scale(cert, history.sample, expected_request)


def _check_initializer(history: CandidateHistory) -> None:
    """Re-admit the same-sample initializer's native history and original point."""
    candidate = history.candidate
    if type(candidate) is not AbsorbedRootCandidate:
        return
    convex = candidate.initializer.history
    if convex is None:
        return
    if type(convex) is not CandidateHistory:
        raise TypeError("the initializer's history must be a CandidateHistory")
    if convex.sample is not history.sample:
        raise ValueError("the initializer did not solve the candidate's sample")
    purpose: FinalWorkPurpose = (
        "variance_pilot"
        if candidate.initializer.kind == "variance_pilot"
        else "root_initializer"
    )
    checked = _read_history(convex, purpose=purpose)
    if checked.point is not None:
        admitted = _admit_selected_point(checked)
        if type(checked.point) is IndexPoint:
            recovered = checked.point.recovered
            if recovered is not None and recovered.complete:
                assert admitted.variance is not None
                checks = _recovery_checks(
                    problem_of(admitted.sample, admitted.variance),
                    admitted,
                    recovered,
                    admitted.inner.tolerance,
                    bind_normalization=True,
                )
                if not all(check.passed for check in checks):
                    raise ValueError(UNBOUND)


def admit_absorbed_graph(
    audit: object,
    *,
    prepared: PreparedFrame | None = None,
    request: CovarianceRequest | None = None,
    keep_influence: bool = True,
    same_preparation: bool | None = None,
    same_outcome_sample: bool = False,
) -> AdmittedAbsorbedGraph:
    """Validate the lower audit/sample/certificate/scale graph before detachment."""
    if type(audit) is not CandidateAudit:
        raise TypeError("audit must be a CandidateAudit")
    if type(audit.controls) is not CertificateControls:
        raise TypeError("audit.controls must be CertificateControls")
    if not isinstance(keep_influence, bool):
        raise TypeError("keep_influence must be a bool")
    if request is not None and type(request) is not CovarianceRequest:
        raise TypeError("request must be a CovarianceRequest or None")
    history = _check_history(audit)
    sample = _check_sample_integrity(history.sample)
    if prepared is not None:
        check_prepared_matches_sample(prepared, sample)
    if audit.convergence is not None and (
        audit.certificate is not None or history.point is None
    ):
        raise ValueError(UNBOUND)
    has_scale, w_bytes, req_id = _check_certificate(audit, history, request)
    _check_initializer(history)
    root_work: AdmissionWork | None = None
    root_steps: tuple[WorkStep, ...] = ()
    if type(history.candidate) is AbsorbedRootCandidate:
        root_work, root_steps = bind_root(history.candidate, audit.certificate)
    return _capture_admission(
        audit,
        history,
        (sample, None),
        has_scale,
        w_bytes,
        req_id,
        keep_influence,
        prepared,
        same_preparation,
        same_outcome_sample,
        root_work,
        root_steps,
    )


def _consume_fit_audit(
    audit: CandidateAudit,
    *,
    keep_influence: bool,
    sample_map: SampleIdentityMap | None = None,
) -> AdmittedAbsorbedGraph:
    """Consume a just-produced internal audit, not a public imported graph.

    The sample coordinator and certificate/scale providers have made the genuine
    validity and warning/error decisions. Do not replay their history readers,
    sample/basis comparisons or fresh equations to verify our own implementation.
    That includes the root binding replay (:func:`bind_root`, owner's ruling of 27
    November): the receipt records that no binding work ran (``None`` and no
    steps); the solve's own work stays on the candidate (``candidate.work``, the
    provenance trace) and its certificate steps on the certificate. Public
    admit_absorbed_graph keeps its original checks, the replay included.
    """
    history, cert = audit.history, audit.certificate
    sample = history.sample
    scale = None if cert is None else cert._scale
    w_bytes: bytes | None
    requested = None if audit.convergence is None else audit.convergence.inference
    if requested is not None:
        w_bytes = None
        request_id = requested.request.identity()
    elif scale is not None:
        binding = dict(scale.input.binding.items)
        # These tokens were written by the fit's own scale admission.
        _, w_bytes = cast("tuple[object, bytes]", binding["W"])
        request_id = cast("tuple[object, ...]", binding["request"])
    else:
        slope_map = (
            None if cert is None or cert.measures is None else cert.measures.slope_map
        )
        w_bytes = None if slope_map is None else slope_map.tobytes()
        request_id = None
    snapshot = None if sample_map is None else sample_map._owned_snapshot(sample)
    return _capture_admission(
        audit,
        history,
        (sample, snapshot),
        scale is not None or requested is not None,
        w_bytes,
        request_id,
        keep_influence,
        None,
        None,
        False,
        None,
        (),
    )


def _capture_admission(
    audit: CandidateAudit,
    history: CandidateHistory,
    sample_parts: tuple[FESample, RetainedSampleSnapshot | None],
    has_scale: bool,
    w_bytes: bytes | None,
    req_id: tuple[object, ...] | None,
    keep_influence: bool,
    prepared: PreparedFrame | None,
    same_preparation: bool | None,
    same_outcome_sample: bool,
    root_work: AdmissionWork | None,
    root_steps: tuple[WorkStep, ...],
) -> AdmittedAbsorbedGraph:
    """Build the same detached finite receipt from already admitted values."""
    sample, snapshot = sample_parts
    cert = audit.certificate
    record = cert if cert is not None else audit.convergence
    pt = history.point if record is None else record.point
    var_name = None if history.variance is None else type(history.variance).__name__
    route: AbsorbedRoute = history.route
    n_kept = None if record is None else record.basis.n_kept
    fp = sample_fingerprint(sample.data) if snapshot is None else snapshot.fingerprint
    sp = prepared is not None if same_preparation is None else bool(same_preparation)
    # A linear point without certificate names its fitted index ``index``.
    q = None if pt is None else getattr(pt, "q", getattr(pt, "index", None))
    vb = (
        (None, None, None)
        if pt is None or q is None
        else (pt.theta.tobytes(), pt.base.tobytes(), q.tobytes())
    )
    return AdmittedAbsorbedGraph(
        audit,
        sample,
        RetainedAdmissionReceipt(
            route=route,
            omega=sample.omega,
            variance_name=var_name,
            nobs=sample.ledger.nobs,
            count=sample.count,
            n_slopes=int(sample.active.size),
            n_effects=n_kept,
            sample_digest=fp,
            has_selected_point=history.point is not None,
            has_certificate=cert is not None,
            has_initial_scale=has_scale,
            keep_influence=keep_influence,
            same_preparation=sp,
            same_outcome_sample=bool(same_outcome_sample),
            same_candidate_sample=True,
            same_selected_point=True,
            same_scale_input=has_scale,
            theta_bytes=vb[0],
            base_bytes=vb[1],
            q_bytes=vb[2],
            slope_map_bytes=w_bytes,
            request_identity=req_id,
            root_binding_work=root_work,
            root_binding_steps=root_steps,
        ),
    )


__all__ = [
    "UNBOUND",
    "AdmittedAbsorbedGraph",
    "_admit_selected_point",
    "_check_certificate",
    "_check_fresh_evidence",
    "_check_history",
    "_check_prepared_matches_sample",
    "_check_sample_integrity",
    "_check_sample_slopes",
    "_check_scale",
    "_same_array_values",
    "admit_absorbed_graph",
    "check_prepared_matches_sample",
]
