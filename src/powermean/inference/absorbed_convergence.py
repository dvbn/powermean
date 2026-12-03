"""Requested covariance of a joint point accepted by the native and fresh checks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from powermean.fe.absorb import AbsorptionState, _bound
from powermean.fe.absorb_numeric import (
    candidate,
    checked_product,
    fresh_check,
    prepare_weights,
)
from powermean.fe.certificate_basis import CertificateBasis
from powermean.fe.groups import Grouping
from powermean.inference.absorbed import AbsorbedScale, fe_covariance
from powermean.inference.absorbed_composition import _same_bits, compose_rows
from powermean.inference.absorbed_constant import (
    ConstantRow,
    constant_influence,
    within_constant,
    within_weighted_constant,
)
from powermean.inference.absorbed_convergence_input import (
    RequestedGeometry,
    RequestedInput,
)
from powermean.inference.absorbed_hc_scale import compose_hc
from powermean.inference.absorbed_preflight import (
    _preflight_matches,
    default_details,
    preflight_absorbed_scale,
    sampling_units,
)
from powermean.inference.bread import (
    Bread,
    _expected_slope_rows,
    checked_factor_rows,
    checked_within_rows,
)
from powermean.inference.fit_scale import unusable_errors
from powermean.inference.hc import HCCovariance
from powermean.inference.provider import direct_standard_errors
from powermean.inference.wz_absorbed import requested_wz
from powermean.inference.wz_binding import unavailable as wz_unavailable
from powermean.model.rows import evaluate_rows
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_geometry import compact_hessian
from powermean.solve.absorbed_certificate_point import (
    FreshRows,
    InnerControls,
    WorkStep,
)
from powermean.solve.absorbed_certificate_scale import FEScaleDetails, FEScaleProvider
from powermean.solve.absorbed_convergence_records import (
    FEConvergencePoint,
    FERequestedInference,
    _issued_inference,
)
from powermean.solve.newton_absorbed import IndexFinal
from powermean.solve.joint_newton_check import JointNewtonCheck, joint_check
from powermean.solve.profiled_loss import FinalWork
from powermean.solve.reported import ReportedScale


@dataclass(frozen=True)
class BreadInputs:
    """Original slope and FE coordinates, fresh scores, and the absorption controls."""

    design: FloatArray
    basis: CertificateBasis
    rows: FreshRows
    inner: InnerControls
    grouping: Grouping


def _final_rows(
    record: FEConvergencePoint, final: object, curvature: FloatArray
) -> FloatArray | None:
    """Offer the admitted final design projection to the requested positive bread.

    The candidate history already bound the absorption call and sweep budget to
    this selected point. Reconstruct the within columns on the current ordered
    sample and check their level residuals and the actual influence equations
    under fresh C before accepting its stored slope Gram.
    """
    point, rows = record.point, record.rows
    if (
        not isinstance(final, (FinalWork, IndexFinal))
        or final.point is not point.record
    ):
        return None
    absorbed, sample = final.absorbed, point.sample
    design = sample.design
    if (
        not final.complete
        or absorbed is None
        or absorbed.matrix is None
        or absorbed.failure
        or (isinstance(final, FinalWork) and final.purpose != "result")
        or rows is None
        or design is None
        or sample.grouping is None
    ):
        return None
    result, inner = absorbed.result, point.inner
    try:
        if (
            not result.converged
            or result.sweeps > inner.max_sweeps
            or result.tolerance != inner.tolerance
            or result.acceleration is not inner.acceleration
            or not (curvature > 0).all()
            or not _same_bits(absorbed.weights, curvature)
        ):
            return None
        prepared = prepare_weights(sample.grouping, curvature)
        coefficients = _bound(result.state, prepared, sample.active_names)
        within = candidate(design.matrix, coefficients, sample.grouping)
        if (
            not _same_bits(within, result.residual)
            or fresh_check(within, prepared).maximum > inner.tolerance
        ):
            return None
        return checked_within_rows(
            design.matrix, prepared, within, rows.b, inner, gram=absorbed.matrix
        )
    except (ValueError, FloatingPointError, MemoryError, np.linalg.LinAlgError):
        return None


def _last_expected_rows(
    inputs: BreadInputs,
    curvature: FloatArray,
    seed: tuple[AbsorptionState, FloatArray],
) -> FloatArray | None:
    """Offer the last root projection under the actual requested weights."""
    design, grouping, inner = inputs.design, inputs.grouping, inputs.inner
    try:
        state, scale = seed
        columns = tuple(f"c{j}" for j in range(design.shape[1]))
        if (
            state.grouping is not grouping
            or state.columns != columns
            or not (curvature > 0).all()
        ):
            return None
        prepared = prepare_weights(grouping, curvature)
        coefficients = _bound(state, prepared, columns)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            within = candidate(design / scale, coefficients, grouping)
            within *= scale
        if fresh_check(within, prepared).maximum > inner.tolerance:
            return None
        return checked_within_rows(design, prepared, within, inputs.rows.b, inner)
    except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError):
        return None


def requested_rows(
    inputs: BreadInputs,
    curvature: FloatArray,
    bread: Bread,
    steps: list[WorkStep],
    *,
    constant_weights: FloatArray | None = None,
    cached_rows: FloatArray | None = None,
    newton: JointNewtonCheck | None = None,
    expected_slope_seed: tuple[AbsorptionState, FloatArray] | None = None,
) -> tuple[FloatArray, ConstantRow | None]:
    """Obtain same-point slope responses and any requested reporting constant."""
    design, basis, rows, inner = inputs.design, inputs.basis, inputs.rows, inputs.inner
    influence = cached_rows
    hessian = None
    slope_factor = None
    if (
        influence is None and newton is not None and newton.projection is not None
        and newton.projection_curvature is not None
        and _same_bits(curvature, newton.projection_curvature)
    ):
        detail = bread
        try:
            prepared = prepare_weights(inputs.grouping, curvature)
            influence = checked_within_rows(
                design, prepared, newton.projection.residual, rows.b, inner,
                gram=newton.gram,
            )
        except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
            # The optional warm offer does not own inference availability.
            # A singular or malformed Gram leaves the current cold path below.
            influence = None
            detail = f"{bread}: {type(error).__name__}: {error}"
        steps.append(WorkStep(
            "requested bread Newton projection", "completed" if influence is not None else "refused",
            detail, None,
        ))
    if (
        influence is None and newton is not None and newton.factor is not None
        and _same_bits(curvature, rows.curvature)
    ):
        shared = newton.factor
        hessian = shared.matrix
        influence, slope_factor = checked_factor_rows(
            design, basis, rows.b, curvature, hessian, bread=bread, inner=inner,
            _shared=(shared.scale, shared.record, shared.factor),
        )
        steps.append(WorkStep("requested bread Newton factor", "completed", bread, None))
    if influence is None and expected_slope_seed is not None and bread == "expected":
        influence = _last_expected_rows(inputs, curvature, expected_slope_seed)
        steps.append(WorkStep(
            "requested bread last root projection",
            "completed" if influence is not None else "refused", bread, None,
        ))
    if influence is None:
        influence = _expected_slope_rows(
            design,
            inputs.grouping,
            rows.b,
            curvature,
            inner,
        )
        if influence is None:
            steps.append(WorkStep("requested bread absorption", "refused", bread, None))
            hessian = compact_hessian(design, curvature, basis)
            try:
                influence, slope_factor = checked_factor_rows(
                    design, basis, rows.b, curvature, hessian, bread=bread, inner=inner
                )
            except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
                steps.append(
                    WorkStep("requested bread factor", "failed", str(error), None)
                )
                raise
            steps.append(
                WorkStep(
                    "requested bread factor",
                    "completed",
                    bread,
                    (("slope columns", design.shape[1]),),
                )
            )
        else:
            steps.append(
                WorkStep("requested bread absorption", "completed", bread, None)
            )
    if constant_weights is None:
        return influence, None
    if _same_bits(curvature, constant_weights) and (curvature > 0).all():
        return influence, within_constant(design, constant_weights, rows.b, influence)
    constant = within_weighted_constant(
        design,
        inputs.grouping,
        rows.b,
        curvature=curvature,
        weights=constant_weights,
        influence=influence,
        inner=inner,
    )
    if constant is not None:
        steps.append(
            WorkStep(
                "requested reporting constant absorption", "completed", bread, None
            )
        )
        return influence, constant
    steps.append(
        WorkStep("requested reporting constant absorption", "refused", bread, None)
    )
    if hessian is None:
        hessian = compact_hessian(design, curvature, basis)
    try:
        constant = constant_influence(
            design, basis, rows.b, hessian, constant_weights, slope_factor=slope_factor
        )
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
        steps.append(
            WorkStep("requested reporting constant factor", "failed", str(error), None)
        )
        raise
    steps.append(
        WorkStep(
            "requested reporting constant factor",
            "completed",
            bread if slope_factor is None else f"{bread}; reused checked slope factor",
            (("reused slope factor", int(slope_factor is not None)),),
        )
    )
    return influence, constant


def expected_bread_requested(scale: FEScaleProvider | None) -> bool:
    """Whether this built-in request consumes the variance's expected curvature."""
    return (
        type(scale) is AbsorbedScale
        and scale.request.bread == "expected"
        and scale.request.adjustment != "wz"
    )


def _expected_metric(rows: FreshRows, fisher: FloatArray) -> FloatArray:
    return checked_product(rows.weights, fisher, "expected curvature")


def _offered_expected_metric(
    record: FEConvergencePoint,
) -> tuple[FloatArray, bool] | None:
    """Return the expected weights and whether the observed factor can serve them."""
    rows, evaluation = record.rows, record.evaluation
    assert rows is not None and evaluation is not None
    try:
        expected = _expected_metric(rows, evaluation.fisher_curvature)
        if (expected < 0).any():
            return None
        return expected, _same_bits(expected, rows.curvature)
    except (ArithmeticError, ValueError, MemoryError):
        return None


def _metric_rows(
    record: FEConvergencePoint, inp: RequestedInput, *, legacy: bool,
) -> tuple[FloatArray | None, FloatArray | None]:
    point, rows = inp.geometry.point, inp.geometry.rows
    sample, request = point.sample, inp.request
    fisher = None
    expected = None
    if request.bread == "expected" or request.kind == "hc" or legacy:
        if point.variance is None:
            fisher = np.ones(sample.count, dtype=np.float64)
        elif record.evaluation is not None:
            fisher = record.evaluation.fisher_curvature
        else:
            fisher = evaluate_rows(
                sample.problem.response, point.q, variance=point.variance
            ).fisher_curvature
        if request.bread == "expected" or legacy:
            expected = (
                record.newton.expected_curvature
                if record.newton is not None and record.newton.expected_curvature is not None
                else _expected_metric(rows, fisher)
            )
            if not np.isfinite(expected).all() or (expected < 0).any():
                raise FloatingPointError(
                    "the expected curvature is negative or not representable"
                )
    return fisher, expected


def _requested(
    record: FEConvergencePoint,
    scale: AbsorbedScale,
    steps: list[WorkStep],
    final: object = None,
    expected_slope_seed: tuple[AbsorptionState, FloatArray] | None = None,
    *,
    endpoint_rows: FloatArray | None = None,
) -> FERequestedInference:
    point, rows, basis = record.point, record.rows, record.basis
    sample, request = point.sample, scale.request
    design, order = sample.design, sample.order_scale
    assert rows is not None
    assert design is not None
    assert order is not None
    details: FEScaleDetails | None
    geometry = RequestedGeometry(point, rows, basis, design.matrix)
    inp = RequestedInput(geometry, order, request)
    if request.adjustment == "wz":
        if scale.wz is None:
            raise wz_unavailable(
                "current WZ controls and original declared FE source required"
            )
        handoff = scale._wz_information
        if handoff is not None:
            handoff.take()
        cov, report, details, information = requested_wz(inp, scale.wz)
        if handoff is not None:
            handoff.latest = information
        return _issued_inference(FERequestedInference(
            point, basis, rows, request, order, cov, report, details, None
        ))
    pre = scale.preflight
    if pre is not None and not _preflight_matches(pre, inp):
        pre = None
    if pre is None and not request.is_default_stata:
        pre = preflight_absorbed_scale(sample, request)
    legacy = (
        request.uses_multiway
        and pre is not None
        and pre.psd == "cgm"
        and pre.applied.sequence == "legacy"
    )
    fisher, expected = _metric_rows(record, inp, legacy=legacy)
    curvature = expected if request.bread == "expected" else rows.curvature
    assert curvature is not None
    newton = record.newton
    has_projection = (
        newton is not None and newton.projection is not None
        and newton.projection_curvature is not None
        and _same_bits(curvature, newton.projection_curvature)
    )
    # The endpoint action already owns this exact-metric projection. Its
    # requested influence is checked below; do not reconstruct/factor the same
    # final projection first merely to offer a second equivalent cache.
    projected = endpoint_rows
    if projected is None and not has_projection:
        projected = _final_rows(record, final, curvature)
    if projected is not None:
        steps.append(
            WorkStep(
                "requested bread final projection", "completed", request.bread, None
            )
        )
    influence, constant = requested_rows(
        BreadInputs(design.matrix, basis, rows, point.inner, basis.grouping),
        curvature,
        request.bread,
        steps,
        constant_weights=expected if legacy else None,
        cached_rows=projected,
        newton=newton,
        expected_slope_seed=expected_slope_seed,
    )
    if request.is_default_stata:
        units = pre.units if pre is not None else sampling_units(sample)
        active = units.identifiers
        cov = fe_covariance(
            influence[active],
            rows.weights[active],
            frequency=rows.frequency,
            request=request,
            units=units,
        )
        report = ReportedScale(
            gamma=point.theta,
            order=order,
            standard_errors=direct_standard_errors(cov, order),
        )
        details = None if pre is None else default_details(pre, inp, cov)
    elif request.kind == "hc":
        assert pre is not None
        assert fisher is not None
        cov, report, details = compose_hc(
            inp, pre, fisher, influence, requested_rows=True
        )
    else:
        assert pre is not None
        cov, report, details = compose_rows(
            inp, pre, influence, exp_curv=None, exp_hess=None, constant=constant
        )
    return _issued_inference(FERequestedInference(
        point, basis, rows, request, order, cov, report, details, influence
    ))


def apply_newton_check(
    record: FEConvergencePoint, tolerance: float, *, final: object = None,
    scale: FEScaleProvider | None = None,
) -> FEConvergencePoint:
    """Add the final-only required action before every inference early return."""
    if not record.check.accepted or record.rows is None or record.newton is not None:
        return record
    offer = None
    if (
        expected_bread_requested(scale)
        and record.effects is not None
        and record.evaluation is not None
        and record.point.n_slopes
        and not record.saturated
    ):
        try:
            offer = partial(_offered_expected_metric, record)
        except MemoryError:
            pass  # The optional covariance cache leaves the ordinary Newton check intact.
    newton = joint_check(
        record.point, record.basis, record.rows, tolerance,
        final=final, native=record._native, score=record._score, layout=record._layout,
        offer_expected=offer,
    )
    return replace(
        record, check=replace(record.check, equations=(*record.check.equations, newton.equation)),
        work=(*record.work, *newton.work), newton=newton,
    )


def apply_inference(
    record: FEConvergencePoint, scale: FEScaleProvider, *, final: object = None,
    expected_slope_seed: tuple[AbsorptionState, FloatArray] | None = None,
    endpoint_rows: FloatArray | None = None,
) -> FEConvergencePoint:
    """Compute the winning point's requested inference after its fresh checks."""
    if (
        not record.check.accepted
        or record.rows is None
        or (record.effects is None and record.point.kind != "iols")
        or not record.point.n_slopes
        or record.saturated
    ):
        return record
    if not isinstance(scale, AbsorbedScale):
        raise TypeError("joint convergence inference needs its requested AbsorbedScale")
    steps = list(record.work)
    try:
        result = _requested(
            record, scale, steps, final, expected_slope_seed, endpoint_rows=endpoint_rows
        )
    except (
        FloatingPointError,
        OverflowError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        steps.append(WorkStep("requested inference", "failed", str(error), None))
        return replace(record, work=tuple(steps), inference_error=str(error))
    hc = None if result.details is None else result.details.hc
    bad = unusable_errors(
        result.reported.standard_errors,
        undefined=isinstance(hc, HCCovariance) and hc.undefined,
    )
    if bad:
        names = tuple(record.point.sample.active_names[i] for i in bad)
        reason = "unusable requested standard error for " + ", ".join(names)
        steps.append(WorkStep("requested inference", "failed", reason, None))
        return replace(
            record,
            work=tuple(steps),
            inference_error=reason,
            unusable_coefficients=names,
        )
    steps.append(
        WorkStep("requested inference", "completed", scale.request.bread, None)
    )
    return replace(record, work=tuple(steps), inference=result)
