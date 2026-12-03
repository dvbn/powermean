"""Private full-family cancellation lifecycle for any selected fixed-effect block."""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, cast

import numpy as np

from powermean import messages
from powermean.data.request_values import OMITTED
from powermean.data.sample_fe_state import same_bits
from powermean.errors import (
    ConvergenceError,
    CovarianceWarning,
    CoverageWarning,
    ExistenceError,
    NumericalWarning,
    SpecificationError,
)
from powermean.fe import cancel as _cancel
from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission import AdmissionInputs
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import CancelStructure, cancel_structure
from powermean.fe.geometry import numerical_geometry
from powermean.fe.geometry_checks import GeometryInputs
from powermean.fe.geometry_design import NumericalGeometry
from powermean.fe.geometry_storage import BoolStorage, _build_record
from powermean.fe.groups import (
    _CancelledLabelPartition,
    _owned_encoding_original,
    _positions,
    encode_block,
)
from powermean.fe.retained import centered_design
from powermean.inference.cancelled import reserve_inference, slope_rhs
from powermean.inference.convention import ClusterCodes
from powermean.inference.correction.cell import CellFitPoint
from powermean.inference.correction.short_group import ShortGroupFitPoint
from powermean.inference.fit_scale import unusable_errors
from powermean.inference.ssc import AppliedConvention
from powermean.inference.vcov import CovarianceWarning as PortWarning
from powermean.inference.wz_covariance import (
    WZControls,
    reported,
    retained_covariance_record,
)
from powermean.inference.wz_operator import Information, PairCovariance
from powermean.interface.cancelled_selection import (
    CancelledBlockInputs,
    CancelledFitControls,
    CancelledFitPolicy,
    CancelledSelection,
    NamedFEBlock,
    align_cancelled_reporting,
    resolve_policy_variance,
    resolve_selection,
    select_cancelled_block,
)
from powermean.interface.cancelled_tau1_origin import (
    reduced_tau1_origin,
    tau1_coordinator,
)
from powermean.interface.fe_bias import apply_cancelled_wz_bias
from powermean.model.order_scale import OrderScale
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    PowerVariance,
    Variance,
)
from powermean.results.cancelled_inference import (
    request_convention,
    same_point_inference,
)
from powermean.results.cancelled_retained import (
    CancelledReporting,
    RetainedCancelledEnvelope,
    compute_cancelled_accounting,
    prepare_cancelled_reporting,
)
from powermean.results.retained_hc import RetainedHC, cancelled_point_hc
from powermean.results.retained_inference import InferenceRequest, RetainedInference
from powermean.results.wz_bias import WZBias
from powermean.solve.assessment import Assessment, certificate_controls
from powermean.solve.cancelled_attempt import run_cancelled_attempts
from powermean.solve.cancelled_certificate import (
    CancelledEndpoint,
    CertifiedCancelledPoint,
    _operator_family,
    certified_again,
    certify_cancelled,
    materialize_hessian,
    newton_factor,
    saturated_geometry,
)
from powermean.solve.cancelled_convergence import ReplayedCancelledPoint, replay
from powermean.solve.cancelled_existence import Existence, recession
from powermean.solve.cancelled_gamma_certificate import (
    CertificateTrial,
    checked_transpose_slopes,
    positive_actions,
)
from powermean.solve.cancelled_gamma_support import GammaSupport
from powermean.solve.cancelled_loss import GammaAttemptControls
from powermean.solve.cancelled_newton_check import CancelledNewtonCheck
from powermean.solve.cancelled_newton_check import check as check_newton
from powermean.solve.cancelled_operator import cancelled_problem, coordinate_geometry
from powermean.solve.cancelled_records import (
    CancelledCertificate,
    CoverageKind,
    MeritMetric,
    RootExecutionBounds,
    RootInitializerRecord,
    RootOptions,
    RootStageRecord,
    RouteKind,
    Tau1SolveResult,
    reserve_certificate,
    resolve_absorbed_options,
    resolve_root_options,
    route_for_variance,
)
from powermean.solve.cancelled_reliability import (
    point_uncertainty,
    relative_se_uncertainty,
)
from powermean.solve.cancelled_root import solve_cancelled_root
from powermean.solve.cancelled_signed_certificate import signed_actions
from powermean.solve.cancelled_sparse import SparseFactor, dense_copy, qualify_sparse
from powermean.solve.cancelled_tau1 import Tau1ExecutionBounds, solve_cancelled_tau1
from powermean.solve.convergence import Certification
from powermean.solve.factorization import (
    Factor,
    SingularJacobianError,
    UnqualifiedFactor,
    factorize,
    qualify,
)
from powermean.solve.group_mean_start import cancelled_group_mean_start
from powermean.solve.mixed_absorbed import absorbed_start
from powermean.solve.newton_retry import Attempts
from powermean.solve.newton_trace import Timing
from powermean.solve.options import SolverOptions
from powermean.solve.reported import ReportedScale
from powermean.solve.status import Status
from powermean.systems.admitted import CapturedFit, FitRows, capture_fit
from powermean.systems.identified import IdentifiedState

FitInputs = AdmissionInputs | CancelledSelection | CancelledBlockInputs | GeometryInputs
_CANCEL_STRUCTURE = cancel_structure
_TAU1_COORDINATOR = tau1_coordinator

__all__ = [
    "CancelledBlockInputs",
    "CancelledFitControls",
    "CancelledFitPolicy",
    "CancelledReporting",
    "CancelledSelection",
    "NamedFEBlock",
    "align_cancelled_reporting",
    "fit_cancelled",
    "fit_cancelled_private",
    "select_cancelled_block",
]


def _convention_unless_saturated(
    geometry: NumericalGeometry, request: InferenceRequest
) -> AppliedConvention | None:
    """The request's convention before the solve, or ``None`` for a saturated fit.

    A convention whose factor or reference needs residual degrees of freedom is
    refused (``specification.no_residual_dof``) on any fit, except a saturated one
    (:func:`~powermean.solve.cancelled_certificate.saturated_geometry`): its
    certificate calls no provider, so this convention is never applied, and every
    covariance of the fit is missing (:mod:`powermean.results.saturated`).
    """
    try:
        return request_convention(geometry, request)
    except SpecificationError as error:
        if error.identifier == "specification.no_residual_dof" and saturated_geometry(
            geometry
        ):
            return None
        raise


# The classes of the notes that describe the covariance of one candidate
# (``powermean.results.cancelled_rows.NOTES``, which is loaded on request only).
NOTES = (CovarianceWarning, PortWarning, CoverageWarning)


@dataclass(slots=True)
class ShortGroupHandoff:
    """Temporary output for the normal call's post-selection BBP correction."""

    point: ShortGroupFitPoint | None = None

    def take(self) -> ShortGroupFitPoint | None:
        """Release the handoff's reference as soon as correction consumes it."""
        point, self.point = self.point, None
        return point

    def select(
        self, provider: _ScaleCapture, state: IdentifiedState | None, *, accepted: bool
    ) -> None:
        """Share only the accepted outer state's own factor and adjoint."""
        self.point = None
        scale = provider.bias_scale
        if (
            accepted
            and state is not None
            and scale is not None
            and scale[0] is state._theta
            and scale[1] is not None
            and provider.capture is not None
        ):
            self.point = ShortGroupFitPoint(provider.capture, state, scale[1], scale[2])


@dataclass(slots=True)
class CellHandoff:
    """Pass accepted artifacts to C.5 without changing the solver policy."""

    matched: bool
    point: CellFitPoint | None = None

    def take(self) -> CellFitPoint | None:
        """Detach the accepted artifacts from their temporary handoff."""
        point, self.point = self.point, None
        return point

    def select(
        self, provider: _ScaleCapture, state: IdentifiedState | None, *, accepted: bool,
    ) -> None:
        self.point = None
        if not accepted or state is None or provider.capture is None:
            return
        scale = provider.bias_scale
        factor, adjoint = None, None
        if scale is not None and scale[0] is state._theta:
            _, factor, adjoint = scale
        self.point = CellFitPoint(provider.capture, state, factor, adjoint)


@dataclass
class _ScaleCapture:
    """One certification's inference output; reset before every fresh certificate."""

    order: OrderScale
    request: InferenceRequest
    work: WorkLog
    applied: AppliedConvention | None  # None for a saturated fit, never called then
    latest: RetainedInference | None = None
    rhs: FloatStorage | None = None
    wz: WZControls | None = None
    capture: CapturedFit | None = None
    # This fit's last WZ covariance and same-point information (owner D1/D2):
    # reused only for identical freshly captured rows; dies with the fit.
    wz_shared: tuple[PairCovariance, Information] | None = None
    # The scale's notes at the latest candidate, issued once at the fit.
    held: list[warnings.WarningMessage] = field(default_factory=list)
    share_bias: bool = False
    bias_scale: tuple[FloatStorage, Factor | None, FloatArray] | None = None
    certificate_absorb_sweeps: int = 0
    newton: tuple[IdentifiedState, CancelledNewtonCheck] | None = None

    def reset(self) -> None:
        """Clear previous inference state before a new certification attempt."""
        self.latest = None
        self.rhs = None
        self.bias_scale = None

    def __call__(self, state: IdentifiedState, factor: Factor, /) -> ReportedScale:
        if self.request.adjustment == "wz":
            return self._wz_scale(state, factor)
        rhs = slope_rhs(state, factor, self.work)
        return self.from_rhs(state, rhs, factor)

    def from_rhs(
        self,
        state: IdentifiedState,
        rhs: FloatArray,
        factor: Factor | None = None,
    ) -> ReportedScale:
        """Contract the requested covariance from the current actual adjoints."""
        # Saturated certification returns before it invokes a scale provider.
        applied = cast("AppliedConvention", self.applied)
        if self.request.multiway_path:
            result = same_point_inference(
                state,
                rhs,
                self.order,
                self.request,
                applied,
                work=self.work,
                record=RetainedInference,
                rows=(self.capture, self.held),
            )
        else:
            # A one-way candidate's notes (the coverage warning of a dimension that
            # crosses the groups) are held as a multiway candidate's are: the fit
            # issues those of its reported point once, as a post-fit request does.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = same_point_inference(
                    state,
                    rhs,
                    self.order,
                    self.request,
                    applied,
                    work=self.work,
                    record=RetainedInference,
                    rows=(self.capture, self.held),
                )
            self.held[:] = [item for item in caught if isinstance(item.message, NOTES)]
            for item in caught:
                if not isinstance(item.message, NOTES):
                    warnings.warn(item.message, stacklevel=2)
        self.latest, self.rhs = result, FloatStorage.store(rhs)
        if self.share_bias:
            # A retry can discard this evaluation and all its row arrays.
            self.bias_scale = (state._theta, factor, rhs)
        k = state.design.n_slopes_identified
        return ReportedScale(
            gamma=state.theta[:k],
            order=self.order,
            standard_errors=result.standard_errors,
        )

    def requested(
        self,
        state: IdentifiedState,
        variance: CancelledFamily,
        rcond_min: float,
        *,
        only_rhs: bool = False,
    ) -> Factor | None:
        """Form requested inference from the true slope-adjoint actions.

        The operator needs an admitted inverse of the current observed bread.
        Its conditioning bound only selects the checked action or the original
        sparse/dense factor. Both routes keep the solve's existing rcond_min.
        Neither admission of the returned point nor a score correction uses it
        here. A declined factor means this requested covariance cannot be formed.
        """
        self.reset()
        cached = self.newton[1] if self.newton is not None and self.newton[0] is state else None
        sweeps, capture = self.certificate_absorb_sweeps, self.capture
        if (
            sweeps >= 2
            and capture is not None
            and (capture.obs_weights is None or np.all(capture.obs_weights == 1))
        ):
            family = _operator_family(variance)
            trial: CertificateTrial = (
                "ppml_symmetric"
                if family == "ppml"
                else "observed"
                if family in ("nb2", "interior")
                else "group_mean"
            )
            adjoint = self.work.run(
                f"{family}_inference_adjoint_offer",
                lambda: (
                    signed_actions(
                        state, rcond_min, sweeps, checked_transpose_slopes,
                        _inverse=None if cached is None else cached.inverse,
                    )
                    if family == "signed"
                    else positive_actions(
                        state,
                        rcond_min,
                        sweeps,
                        family != "gamma",
                        trial,
                        actions=checked_transpose_slopes,
                        _inverse=None if cached is None else cached.inverse,
                    )
                ),
            )
            if adjoint is not None:
                if only_rhs:
                    self.rhs = FloatStorage.store(adjoint)
                    if self.share_bias:
                        self.bias_scale = (state._theta, None, adjoint)
                else:
                    self.from_rhs(state, adjoint)
                return None
        shared = self.newton[1] if self.newton is not None and self.newton[0] is state else None
        factor = None
        if shared is not None and isinstance(shared.factor, UnqualifiedFactor):
            factor = self.work.run("inference_condition", lambda: qualify(shared.factor, rcond_min))
        elif shared is not None and isinstance(shared.factor, SparseFactor):
            factor = self.work.run("inference_condition", lambda: qualify_sparse(shared.factor, rcond_min))
            if factor is None:
                matrix = dense_copy(shared.factor.matrix)
                factor = self.work.run("inference_lu", lambda: factorize(matrix, rcond_min))
        if factor is None:
            factor = newton_factor(
                state,
                self.work,
                rcond_min,
                materialization="inference_hessian",
                label="inference_lu",
            )
        if only_rhs:
            rhs = slope_rhs(state, factor, self.work)
            self.rhs = FloatStorage.store(rhs)
            if self.share_bias:
                self.bias_scale = (state._theta, factor, rhs)
        else:
            self(state, factor)
        return factor

    def _wz_scale(self, state: IdentifiedState, factor: Factor) -> ReportedScale:
        """Evaluate WZ before this candidate's SE-dependent coefficient gate."""
        wz, capture = self.wz, self.capture
        if wz is None or capture is None:
            raise ValueError("WZ requires the current original source and capture")
        previous = self.wz_shared
        self.wz_shared = None
        applied = cast("AppliedConvention", self.applied)
        shared = self.work.run(
            "wz_covariance",
            lambda: wz.cancelled_information(
                state,
                capture,
                self.request.clusters[0],
                ssc=applied.convention.preset or "custom",
                previous=previous,
            ),
        )
        self.wz_shared = shared
        result = shared[0]
        # Keep the uncorrected first-order W for ordinary inference and BBP.
        rhs = slope_rhs(state, factor, self.work)
        errors, matrix, failure = reported(result, self.order)
        self.latest = RetainedInference(
            self.request,
            applied,
            None,
            "observed",
            retained_covariance_record(result, applied),
            result.adjusted,
            errors,
            matrix,
            failure,
            state.theta,
            False,
            state.design.structure.n_groups,
            state.design.structure.n_rows,
            state.design.structure.n_rows,
            wz=result,
        )
        self.rhs = FloatStorage.store(rhs)
        return ReportedScale(
            gamma=state.theta[: self.order.dimension],
            order=self.order,
            standard_errors=errors,
        )


def _precision_uncertainty(
    final: ReplayedCancelledPoint,
    provider: _ScaleCapture,
    points: tuple[FloatStorage, ...],
    default_cluster: ClusterCodes,
    rcond_min: float,
    *,
    actual_factor: Factor | None,
) -> float | None:
    """Measure local SE sensitivity only for an actually recovered target.

    Historical scales are private diagnostic work. They neither replace the fit's
    requested covariance nor issue a warning belonging to a discarded point.
    """
    state, capture = final.state, provider.capture
    if state is None or capture is None:
        return None
    request = provider.request
    if request.multiway_path:
        request = InferenceRequest(
            "cluster",
            (default_cluster,),
            ssc=request.ssc,
            bread=request.bread,
            inherited=request.inherited,
        )
    probe = replace(
        provider,
        request=request,
        applied=request_convention(state.design, request),
        held=[],
        latest=None,
        rhs=None,
        share_bias=False,
        bias_scale=None,
        wz_shared=None,
    )
    work = provider.work
    diagnostic_errors = (
        FloatingPointError,
        ValueError,
        OverflowError,
        ZeroDivisionError,
        np.linalg.LinAlgError,
        SingularJacobianError,
        MemoryError,
    )

    def neighbors(scale: FloatArray) -> Iterator[tuple[FloatArray, FloatArray]]:
        seen = {final.point.tobytes()}
        nearest = sorted(
            points,
            key=lambda value: float(
                np.linalg.norm(scale * (value.view() - final.point), 1)
            ),
        )
        for value in nearest:
            theta = value.view()
            key = theta.tobytes()
            if key in seen:
                continue
            seen.add(key)
            try:
                prior = work.run(
                    "precision_equations",
                    partial(capture.equations, theta, variance=final.variance),
                )
                probe.requested(prior, final.variance, rcond_min)
            except diagnostic_errors:
                continue
            if probe.latest is not None:
                yield theta, probe.latest.standard_errors

    try:
        with (
            np.errstate(over="raise", invalid="raise", divide="raise"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            shared = final.newton if isinstance(final, ReplayedCancelledPoint) else None
            hessian = (
                shared.matrix
                if shared is not None and shared.dense_producer and isinstance(shared.matrix, np.ndarray)
                else materialize_hessian(state, work, "precision_hessian")
            )
            factor = actual_factor or work.run(
                "precision_lu", lambda: factorize(hessian, rcond_min)
            )
            if (
                shared is not None and shared.correction is not None
                and shared.factor is not None and factor.lu is shared.factor.lu
                and not isinstance(factor, SparseFactor)
            ):
                correction = shared.correction.view()
            else:
                correction = work.run(
                    "precision_correction", lambda: factor.solve(state.score)
                )
            errors = (
                probe(state, factor).standard_errors
                if request is not provider.request or provider.latest is None
                else provider.latest.standard_errors
            )
            return point_uncertainty(
                state, hessian, correction, factor.rcond, errors, neighbors=neighbors
            )
    except diagnostic_errors:
        return None


@dataclass(frozen=True)
class _RouteExecution:
    """Internal result bundle from executing one family route."""

    route: RouteKind
    final: CancelledEndpoint
    status: Status
    history: tuple[CancelledCertificate, ...]
    attempts: Attempts | None = None
    root_selection: CoverageKind = "unique_root"
    merit_metric: MeritMetric | None = None
    initializer: RootInitializerRecord | None = None
    continuation_used: bool = False
    root_stages: tuple[RootStageRecord, ...] = ()
    tau1_result: Tau1SolveResult | None = None
    root_options: RootOptions | None = None
    # tau = 2 only, after a solve that does not certify (ruling 71); None otherwise.
    existence: Existence | None = None
    precision_points: tuple[FloatStorage, ...] = ()


@dataclass(frozen=True)
class _CancelledVariancePilot:
    """The fit-owned, uncorrected pilot endpoint before final inference."""

    capture: CapturedFit
    route: _RouteExecution

    @property
    def iterations(self) -> int:
        if self.route.tau1_result is not None:
            return self.route.tau1_result.iterations
        if self.route.attempts is not None:
            return sum(attempt.iterations for attempt in self.route.attempts.attempts)
        initializer = self.route.initializer
        return (0 if initializer is None else initializer.iterations) + sum(
            stage.iterations for stage in self.route.root_stages
        )

    def bind(
        self,
        admission: AdmissionInputs,
        structure: CancelStructure,
        rows: FitRows,
        controls: CancelledFitControls,
    ) -> CapturedFit:
        """Reuse the point's chart only after the destination admits identical inputs."""
        source = self.capture
        held = source.admission.geometry.structure
        if (
            admission.slopes.source_columns != source.admission.check.source_columns
            or controls.diagnostic != source.admission.controls
            or controls.collinear != source.admission.mode
            or not same_bits(
                np.asarray(admission.slopes.raw_slopes), source.admission.raw_slopes
            )
            or not same_bits(structure.positions, held.positions)
            or not same_bits(structure.cancel_codes, held.cancel_codes)
            or structure.cancel_levels != held.cancel_levels
            or structure.retained_levels != held.retained_levels
            or not all(
                same_bits(left, right)
                for left, right in zip(
                    structure.retained_sorted_codes, held.retained_sorted_codes, strict=True
                )
            )
            or not same_bits(np.asarray(rows.z), source.z)
            or not same_bits(np.asarray(rows.centered_offset), source.centered_offset)
            or rows.obs_weights is not None
            or source.obs_weights is not None
        ):
            raise ConvergenceError(
                "convergence.not_converged",
                {"reason": "G-PPML could not bind the pilot point to the cancelled sample"},
                status="pilot_handover_failed",
                last_state=structure.positions,
            )
        return source


def _native_inference(
    ex: _RouteExecution,
    provider: _ScaleCapture,
    default_cluster: ClusterCodes,
    rcond_min: float,
    *,
    only_rhs: bool,
) -> tuple[_RouteExecution, str, float | None]:
    """Produce requested inference once after successful convergence and replay."""
    final = ex.final
    failure = final.error if isinstance(final, ReplayedCancelledPoint) else ""
    uncertainty = None
    actual_factor = None
    if (
        isinstance(final, ReplayedCancelledPoint)
        and ex.status == "converged"
        and final.state is not None
        and not saturated_geometry(final.state.design)
    ):
        try:
            actual_factor = provider.requested(
                final.state, final.variance, rcond_min, only_rhs=only_rhs
            )
        except (
            FloatingPointError,
            ValueError,
            np.linalg.LinAlgError,
            SingularJacobianError,
        ) as error:
            provider.reset()
            failure = f"{type(error).__name__}: {error}"
            ex = replace(ex, status="solver_error")
        if ex.status == "converged" and ex.continuation_used and ex.precision_points:
            uncertainty = _precision_uncertainty(
                final,
                provider,
                ex.precision_points,
                default_cluster,
                rcond_min,
                actual_factor=actual_factor,
            )
    return ex, failure, uncertainty


def _initial_hc(
    ex: _RouteExecution,
    provider: _ScaleCapture,
    capture: CapturedFit,
    *,
    policy: CancelledFitPolicy,
    cancel_idx: int,
    failure: str,
) -> tuple[_RouteExecution, RetainedHC | None, str]:
    """Evaluate any requested named HC on the selected uncorrected state."""
    named: RetainedHC | None = None
    final = ex.final
    geometry = capture.admission.geometry
    if (
        policy.hc is not None
        and ex.status in ("verified", "verified_secondary", "converged")
        and provider.rhs is not None
    ):
        full_names = capture.admission.check.source_columns
        try:
            named = cancelled_point_hc(
                cast("IdentifiedState", final.state),
                provider.rhs.view(),
                provider.order,
                policy.hc,
                tuple(full_names[j] for j in geometry.kept_slope_indices),
                keep_influence=policy.keep_influence,
                cancelled_index=cancel_idx,
            )
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
            if isinstance(final, CertifiedCancelledPoint):
                raise
            failure = f"{type(error).__name__}: {error}"
            ex = replace(ex, status="solver_error")
    return ex, named, failure


def _unusable_slopes(
    ex: _RouteExecution,
    scale: RetainedHC | RetainedInference | None,
    capture: CapturedFit,
) -> tuple[str, ...]:
    """Check only scales for which this route historically required usable SEs.

    A cancelled fit calibrates full certification on a one-way scale when given
    multiway clusters or named HC. Its final signed covariance may legitimately
    expose negative variances and missing SEs. Named HC has its own undefined
    convention. Neither auxiliary request supplied the historical SE gate.
    """
    if (
        ex.status != "converged"
        or not isinstance(scale, RetainedInference)
        or scale.request.multiway_path
    ):
        return ()
    indices = unusable_errors(scale.standard_errors)
    geometry = capture.admission.geometry
    names = capture.admission.check.source_columns
    return tuple(names[geometry.kept_slope_indices[j]] for j in indices)


def _issue_held(result: RetainedCancelledEnvelope, provider: _ScaleCapture) -> None:
    """Issue the covariance notes of the reported point once, at the fit's caller."""
    if (not result.accepted and not result.unusable_slopes) or provider.latest is None:
        return
    for note in provider.held:
        warnings.warn(note.message, stacklevel=3)


def _issue_merit(result: RetainedCancelledEnvelope, policy: CancelledFitPolicy) -> None:
    """Note once a merit metric that the caller stated and the zero start replaced.

    :func:`~powermean.solve.cancelled_root.solve_cancelled_root` replaces the Gamma
    metric by Gram at its zero start whatever was requested, so that the solve does
    not depend on whether a factor forms by rounding (ruling 68); a caller who
    stated the metric is told so.  A metric left at its default is replaced
    without a note, as the record of the effective root options shows it.
    """
    given = policy.merit_metric_given or (
        isinstance(policy.root_options, Mapping)
        and "merit_metric" in policy.root_options
    )
    initializer, effective = result.initializer, result.merit_metric
    if not given or initializer is None or initializer.kind != "zero_start":
        return
    requested = resolve_root_options(policy.root_options).merit_metric
    if effective is None or effective == requested:
        return
    warn = NumericalWarning(
        "numerical.merit_metric_replaced",
        {"requested": requested},
        status=result.status,
        certificate=result.certificate,
    )
    warnings.warn(warn, stacklevel=3)


def _report(
    result: RetainedCancelledEnvelope,
    policy: CancelledFitPolicy,
    provider: _ScaleCapture,
    final: CancelledEndpoint,
    uncertainty: float | None,
) -> RetainedCancelledEnvelope:
    if result.accepted and result.continuation_used:
        if isinstance(final, CertifiedCancelledPoint):
            uncertainty = relative_se_uncertainty(final, result.history)
        if uncertainty is not None and uncertainty > 1e-4:
            warnings.warn(
                NumericalWarning(
                    "numerical.recovered_se_precision",
                    {"relative_uncertainty": uncertainty},
                    status=result.status,
                    certificate=result.certificate,
                ),
                stacklevel=3,
            )
    if result.status == "verified_secondary" and policy.report_secondary:
        tols = {
            "tol_secondary": result.options.tol_secondary,
            "tol": result.options.tol,
        }
        warn = NumericalWarning(
            "numerical.secondary_convergence",
            tols,
            status=result.status,
            certificate=result.certificate,
        )
        warnings.warn(warn, stacklevel=3)
    if not result.accepted and policy.on_failure == "raise":
        if result.status == "no_finite_root":
            raise ExistenceError(
                "existence.no_finite_root_recession"
                if isinstance(final, ReplayedCancelledPoint)
                else "existence.no_finite_root",
                status=result.status,
                last_state=result,
                certificate=result.existence
                if isinstance(final, ReplayedCancelledPoint)
                else result.certificate,
            )
        if isinstance(final, ReplayedCancelledPoint):
            raise result.convergence_error()
        raise ConvergenceError(
            "convergence.not_certified",
            status=result.status,
            last_state=result,
            certificate=result.certificate,
        )
    if policy.short_group is not None:
        policy.short_group.select(provider, final.state, accepted=result.accepted)
    if policy.cell is not None:
        policy.cell.select(provider, final.state, accepted=result.accepted)
    return result


def _execute_tau2_route(
    capture: CapturedFit,
    controls: CancelledFitControls,
    options: SolverOptions,
    *,
    provider: _ScaleCapture,
    work: WorkLog,
    start: FloatArray | None,
    gamma: GammaAttemptControls | None,
    certification: Certification = "full",
) -> _RouteExecution:
    geom = capture.admission.geometry
    operator = coordinate_geometry(
        geom,
        identity_atol=controls.identity_atol,
        bounds=controls.attempt,
    )
    problem = cancelled_problem(
        operator,
        capture.z,
        capture.centered_offset,
        variance=PowerVariance(2),
        obs_weights=capture.obs_weights,
    )
    initial = start
    if initial is None:
        # Multiple retained blocks use the established fallback and retry path.
        initial = (
            cancelled_group_mean_start(capture)
            if len(geom.design.structure.block_sizes) == 1
            and geom.selected_columns is not None
            else np.zeros(geom.n_identified)
        )
    history: list[CancelledCertificate] = []
    made: list[CertifiedCancelledPoint] = []
    cert_options, cb = certificate_controls(options), controls.certificate

    def fresh(point: FloatArray) -> CertifiedCancelledPoint:
        current = certified_again(made, point)
        if current is None:
            current = certify_cancelled(
                capture, point, cert_options, bounds=cb, reported=provider, work=work
            )
            made.append(current)
        history.append(current.certificate)
        return current

    def assess(point: FloatArray) -> Assessment:
        return fresh(point).certificate.assessment()

    attempts = run_cancelled_attempts(
        problem,
        initial,
        options,
        assess=assess if certification == "full" else None,
        gamma=gamma,
        certification=certification,
    )
    selected = attempts.attempts[attempts.retained]
    final: CancelledEndpoint
    if certification == "full":
        final = fresh(selected.state.coefficients)
        status = final.certificate.status(selected.reason)
    else:
        final = replay(
            capture,
            selected.state.coefficients,
            PowerVariance(2),
            selected.reason,
            equation="gamma",
            gradient_tol=options.gradient_tol,
            work=work,
        )
        status = final.status
    # Ruling 71: a solve that does not certify ends no_finite_root where the
    # cancelled equation has a recession direction (solve.cancelled_existence).
    existence: Existence | None = None
    if not final.accepted and (
        certification == "full" or final.status != "equation_check_failed"
    ):
        existence = work.run(
            "existence_program",
            lambda: recession(
                geom.design, capture.z, raw_slopes=capture.admission.raw_slopes
            ),
        )
        if existence == "no_finite_root":
            status = "no_finite_root"
    return _RouteExecution(
        "convex_tau2",
        final,
        status,
        tuple(history),
        attempts,
        root_options=None,
        existence=existence,
    )


def _execute_route(
    capture: CapturedFit,
    target_variance: CancelledFamily,
    controls: CancelledFitControls,
    options: SolverOptions,
    *,
    policy: CancelledFitPolicy,
    provider: _ScaleCapture,
    work: WorkLog,
    reduced_tau1: bool,
    variance_opening: ReplayedCancelledPoint | None = None,
) -> _RouteExecution:
    route, root_sel = route_for_variance(target_variance)
    if route == "convex_tau2":
        geometry = capture.admission.geometry
        return _execute_tau2_route(
            capture,
            controls,
            options,
            provider=provider,
            work=work,
            start=policy.start,
            certification=policy.certification,
            gamma=(
                GammaAttemptControls(
                    resolve_absorbed_options(policy.absorbed_options),
                    work,
                    GammaSupport(geometry, capture.z, controls.attempt, work),
                )
                if geometry.design.structure.block_sizes
                else None
            ),
        )
    if route == "absorbed_tau1":
        reduced_origin = (
            partial(
                reduced_tau1_origin,
                capture,
                target_variance,
                diagnostic=controls.diagnostic,
                mode=controls.collinear,
                work=work,
                light_screens=controls.sample_analysis != "exact",
            )
            if reduced_tau1 and tau1_coordinator is _TAU1_COORDINATOR
            else None
        )

        t1 = solve_cancelled_tau1(
            capture,
            target_variance,
            options,
            absorbed=policy.absorbed_options,
            bounds=Tau1ExecutionBounds(
                controls.certificate,
                lambda sample, family: tau1_coordinator(
                    sample,
                    family,
                    diagnostic=controls.diagnostic,
                    mode=controls.collinear,
                    work=work,
                    light_screens=controls.sample_analysis != "exact",
                ),
                reduced_origin,
            ),
            reported=provider,
            work=work,
            start=policy.start,
            certification=policy.certification,
        )
        return _RouteExecution(
            "absorbed_tau1",
            t1.final,
            t1.status,
            t1.history,
            tau1_result=t1,
            root_options=None,
        )
    ro = resolve_root_options(policy.root_options)
    rb = RootExecutionBounds(
        controls.certificate,
        controls.attempt,
        controls.identity_atol,
        absorbed=policy.absorbed_options,
    )
    rr = solve_cancelled_root(
        capture,
        target_variance,
        options,
        ro,
        bounds=rb,
        reported=provider,
        work=work,
        start=policy.start,
        certification=policy.certification,
        _variance_pilot=variance_opening,
    )
    return _RouteExecution(
        "root_newton",
        rr.final,
        rr.status,
        rr.history,
        None,
        root_sel,
        rr.merit_metric,
        rr.initializer,
        rr.continuation_used,
        rr.stages,
        root_options=rr.root_options,
        precision_points=rr.precision_points,
    )


def _execute_absorbed_first(
    capture: CapturedFit,
    target_variance: CancelledFamily,
    controls: CancelledFitControls,
    options: SolverOptions,
    *,
    policy: CancelledFitPolicy,
    **route: Any,
) -> _RouteExecution:
    """Mixed fits: the route from the point solved with every block absorbed.

    The route's own iteration and certificate decide. The absorbed solve's outer
    steps and evaluations are charged to the route's budget (R42). Where no start
    is found, the budget left is empty, the speculative route fails by allocation
    or arithmetic, or it does not certify, the attempt and its attempt-only outputs
    are released and the route of the base runs unchanged, outside that handler.
    """
    kind, _ = route_for_variance(target_variance)
    found = (
        absorbed_start(
            capture,
            target_variance,
            gamma_only=kind == "convex_tau2",
            max_iter=options.max_iter,
            max_evaluations=options.max_evaluations,
        )
        if (
            policy.start is None
            and kind != "absorbed_tau1"
            and route.get("variance_opening") is None
        )
        else None
    )
    if found is not None:
        left = (
            options.max_iter - found.work.outer,
            options.max_evaluations - found.work.evaluations,
        )
        ex: _RouteExecution | None = None
        if min(left) >= 1:
            started = replace(policy, start=found.theta)
            charged = replace(options, max_iter=left[0], max_evaluations=left[1])
            try:
                ex = _execute_route(
                    capture, target_variance, controls, charged, policy=started, **route
                )
            except _OPTIONAL_FAILURES:
                ex = None
        if ex is not None and ex.status in (
            "verified",
            "verified_secondary",
            "converged",
            "equation_check_failed",
        ):
            return ex
        if (
            ex is not None
            and isinstance(ex.final, ReplayedCancelledPoint)
            and ex.existence == "no_finite_root"
        ):
            return ex
        del ex, found
        provider = route["provider"]
        provider.reset()
        provider.wz_shared = None
        provider.held.clear()
    return _execute_route(
        capture, target_variance, controls, options, policy=policy, **route
    )


# Failures of the speculative route from an absorbed start that the base route,
# rerun from its own start, decides afresh.
_OPTIONAL_FAILURES = (MemoryError, ArithmeticError, ValueError, np.linalg.LinAlgError)


@dataclass(frozen=True, eq=False)
class _PreparedCancelledLayout:
    """One public dispatch's layout and the exact immutable labels it encoded."""

    inputs: AdmissionInputs
    structure: CancelStructure

    def bind(self, current: AdmissionInputs) -> CancelStructure | None:
        """Reuse only on the same ordered owned partitions and positional rows."""
        before = (self.inputs.cancelled, *self.inputs.retained)
        after = (current.cancelled, *current.retained)
        positions = current.slopes.positions
        if (
            type(self.structure) is CancelStructure
            and cancel_structure is _CANCEL_STRUCTURE
            and _cancel.cancel_structure is _CANCEL_STRUCTURE
            and vars(_cancel).get("encode_block") is encode_block
            and vars(_cancel).get("_positions") is _positions
            and _owned_encoding_original()
            and len(before) == len(after)
            and all(
                type(old) is _CancelledLabelPartition and old is new
                for old, new in zip(before, after, strict=True)
            )
            and type(positions) is np.ndarray
            and positions.dtype == np.dtype(np.intp)
            and np.array_equal(positions, self.structure.positions)
        ):
            return self.structure
        return None


def _fit_structure(
    inputs: AdmissionInputs, prepared: _PreparedCancelledLayout | None, work: WorkLog
) -> CancelStructure:
    """Bind a matching layout or build it from the selected partitions."""
    if prepared is not None:
        bound = work.run("layout_binding", lambda: prepared.bind(inputs))
        if bound is not None:
            return bound
    return work.run(
        "layout",
        lambda: cancel_structure(
            inputs.cancelled, inputs.retained, positions=inputs.slopes.positions
        ),
    )


def fit_cancelled_private(
    inputs: FitInputs,
    rows: FitRows,
    reporting: CancelledReporting,
    controls: CancelledFitControls,
    options: SolverOptions,
    *,
    policy: CancelledFitPolicy,
    variance: Variance | float | None = None,
    cancel: str | Literal[True] | None = None,
    _prepared_layout: _PreparedCancelledLayout | None = None,
    _variance_pilot: bool = False,
    _variance_opening: _CancelledVariancePilot | None = None,
) -> RetainedCancelledEnvelope | _CancelledVariancePilot:
    """Run the cancelled fit. Public dispatch reports its own secondary warning."""
    began, work = (time.perf_counter(), time.process_time()), WorkLog()
    if type(policy) is not CancelledFitPolicy:
        raise TypeError("use an explicit CancelledFitPolicy")
    keep_influence, on_failure = policy.keep_influence, policy.on_failure
    if type(keep_influence) is not bool or on_failure not in ("raise", "return"):
        raise ValueError(
            "use explicit keep_influence and on_failure='raise' or 'return'"
        )
    if type(controls) is not CancelledFitControls or type(options) is not SolverOptions:
        raise TypeError("use explicit CancelledFitControls and existing SolverOptions")
    target_variance = work.run(
        "resolve_variance", lambda: resolve_policy_variance(policy, variance)
    )
    adm, aligned_rep, sel_mode, block_order, cancel_idx = work.run(
        "resolve_selection",
        lambda: resolve_selection(inputs, reporting, work=work, cancel=cancel),
    )
    structure = _fit_structure(adm, _prepared_layout, work)
    variance_opening = None
    if _variance_opening is None:
        design = work.run(
            "centered_design", lambda: centered_design(structure, adm.slopes.raw_slopes)
        )
        geometry = work.run(
            "candidate",
            lambda: numerical_geometry(
                design,
                gram_rtol=controls.gram_rtol,
                gap_min=controls.gap_min,
                max_bytes=controls.geometry_bytes,
                nuisance_basis="exact_selection",
                original_slopes=adm.slopes.original_slopes,
            ),
        )
        capture = work.run(
            "capture_fit",
            lambda: capture_fit(
                geometry,
                adm,
                rows,
                controls=controls.diagnostic,
                mode=controls.collinear,
                max_bytes=controls.admission_bytes,
            ),
        )
    else:
        capture = _variance_opening.bind(adm, structure, rows, controls)
        geometry = capture.admission.geometry
        structure = geometry.structure
        endpoint = _variance_opening.route.final
        assert isinstance(endpoint, ReplayedCancelledPoint) and endpoint.accepted
        if route_for_variance(target_variance)[0] == "root_newton":
            policy = replace(policy, start=None)
            variance_opening = endpoint
        else:
            policy = replace(policy, start=endpoint.point)
    order, labels, full_scales = prepare_cancelled_reporting(geometry, aligned_rep)
    default_cluster = ClusterCodes(aligned_rep.cancelled_name, structure.cancel_codes)
    bound = policy.request
    if bound is None:
        bound = InferenceRequest("cluster", (default_cluster,))
    elif policy.cell is None:
        bound = copy.deepcopy(bound)
    if type(bound) is not InferenceRequest:
        raise TypeError("request must be the actual InferenceRequest")
    applied = _convention_unless_saturated(geometry, bound)
    # The covariance request does not enter the solve (the requested covariance is
    # computed once per call, at the accepted point).  A multiway request is signed
    # and can leave a coefficient without a usable standard error at a candidate,
    # the Gamma initializer of the root route included; its certificates read the
    # route's own one-way scale on the cancelled block, as the fit without ``vcov``
    # does, and the request is evaluated once at the final point below.
    gate, gate_applied = bound, applied
    if bound.multiway_path and policy.certification == "full":
        gate = InferenceRequest(
            "cluster",
            (default_cluster,),
            ssc=bound.ssc,
            bread=bound.bread,
            inherited=bound.inherited,
        )
        gate_applied = _convention_unless_saturated(geometry, gate)
    if policy.certification == "full":
        reserve_certificate(geometry, controls.certificate)
    if not _variance_pilot:
        reserve_inference(geometry, controls.inference)
    absorbed = (
        resolve_absorbed_options(policy.absorbed_options)
        if geometry.structure.block_sizes
        and gate.adjustment != "wz"
        and policy.short_group is None
        else None
    )
    provider = _ScaleCapture(
        order,
        gate,
        work,
        gate_applied,
        wz=policy.wz,
        capture=capture,
        share_bias=policy.short_group is not None or policy.cell is not None,
        certificate_absorb_sweeps=(
            absorbed.absorb_max_sweeps
            if absorbed is not None and absorbed.absorb_acceleration
            else 0
        ),
    )
    ex = _execute_absorbed_first(
        capture,
        target_variance,
        controls,
        options,
        policy=policy,
        provider=provider,
        work=work,
        variance_opening=variance_opening,
        reduced_tau1=(
            _prepared_layout is not None
            and structure is _prepared_layout.structure
            and order.omega == 1.0
            and policy.root_options is None
        ),
    )
    if _variance_pilot:
        return _CancelledVariancePilot(capture, ex)
    if (
        policy.certification == "convergence" and ex.status == "converged"
        and isinstance(ex.final, ReplayedCancelledPoint) and ex.final.state is not None
    ):
        endpoint = ex.final
        diagnostic = check_newton(endpoint.state, options.tol, work, absorbed, endpoint.variance)
        endpoint = replace(
            endpoint,
            convergence=replace(endpoint.convergence, equations=(
                *endpoint.convergence.equations, diagnostic.equation,
            )),
            error=diagnostic.equation.failure or "", newton=diagnostic,
        )
        provider.newton = (endpoint.state, diagnostic)
        ex = replace(ex, final=endpoint, status=endpoint.status)
    final = ex.final
    cert = final.certificate if isinstance(final, CertifiedCancelledPoint) else None
    convergence = (
        final.convergence if isinstance(final, ReplayedCancelledPoint) else None
    )
    ex, failure, uncertainty = _native_inference(
        ex, provider, default_cluster, options.rcond_min, only_rhs=policy.hc is not None
    )
    matched_terminal = (
        policy.cell is not None
        and policy.cell.matched
        and applied is not None
        and (bound.ssc in (OMITTED, "none") or applied.factor is not None)
    )
    if gate is not bound and provider.latest is not None and matched_terminal:
        # Full certification already read its one-way diagnostic scale. The
        # successful fit will report C.5 and still issue the sampling coverage note.
        from powermean.results.cancelled_rows import note_multiway_coverage

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            note_multiway_coverage(structure.cancel_codes, bound)
        provider.held.extend(caught)
    if (
        gate is not bound and provider.latest is not None and provider.rhs is not None
        and not matched_terminal
    ):
        # A reported scale and RHS carry the accepted identified-state branch.
        try:
            provider.latest = same_point_inference(
                cast("IdentifiedState", final.state),
                provider.rhs.view(),
                order,
                bound,
                cast("AppliedConvention", applied),
                work=work,
                record=RetainedInference,
                rows=(capture, provider.held),
            )
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            provider.latest = None
            ex = replace(ex, status="solver_error")
    ex, named, failure = _initial_hc(
        ex, provider, capture, policy=policy, cancel_idx=cancel_idx, failure=failure
    )
    unusable = _unusable_slopes(
        ex, named if named is not None else provider.latest, capture
    )
    if unusable:
        ex = replace(ex, status="solver_error")
        failure = messages.render(
            "convergence.unusable_covariance",
            {"coefficients": messages.format_keys(unusable), "status": ex.status},
        )
    correction: WZBias | None = None
    if policy.wz_coefficient is not None:
        correction = (
            apply_cancelled_wz_bias(
                final,
                capture,
                order,
                policy.wz_coefficient,
                default_cluster,
                shared=None if provider.wz_shared is None else provider.wz_shared[1],
            )
            if ex.status in ("verified", "verified_secondary", "converged")
            else WZBias(default_cluster.name, None)
        )
    provider.wz_shared = None
    accounting = work.run(
        "retained_accounting",
        lambda: compute_cancelled_accounting(capture, final.state),
    )
    result = cast(
        RetainedCancelledEnvelope,
        _build_record(
            RetainedCancelledEnvelope,
            geometry=geometry,
            slope_names_full=capture.admission.check.source_columns,
            quotient=capture.admission.quotient,
            slope_evidence=capture.admission.slope_evidence,
            admission_work=capture.admission.work,
            options=options,
            keep_influence=keep_influence,
            status=ex.status,
            timing=Timing(0.0, 0.0),
            work=work.snapshot(),
            _point=FloatStorage.store(final.point),
            _order=order,
            _user_labels=labels,
            _certificate=cert,
            convergence=convergence,
            precision_uncertainty=uncertainty,
            _failure=failure,
            unusable_slopes=unusable,
            _evaluated=final.state is not None,
            _history=ex.history,
            _attempts=ex.attempts,
            _request=bound,
            _initial=provider.latest,
            _hc=named,
            _capture=capture if keep_influence else None,
            _state=final.state if keep_influence else None,
            _rhs=provider.rhs if keep_influence else None,
            _inference_bounds=controls.inference,
            _accounting=accounting,
            _full_scales=full_scales,
            _zero_outcomes=BoolStorage.store(capture.z == 0),
            cancelled_name=aligned_rep.cancelled_name,
            retained_names=aligned_rep.retained_names,
            block_order=block_order,
            cancelled_index=cancel_idx,
            selection_mode=sel_mode,
            variance=target_variance,
            executed_variance=final.variance,
            route=ex.route,
            root_selection=ex.root_selection,
            merit_metric=ex.merit_metric,
            _root_options=ex.root_options,
            _initializer=ex.initializer,
            continuation_used=ex.continuation_used,
            _root_stages=ex.root_stages,
            _tau1_result=ex.tau1_result,
            _wz_bias=correction,
            existence=ex.existence,
        ),
    )
    elapsed = Timing(time.perf_counter() - began[0], time.process_time() - began[1])
    object.__setattr__(result, "timing", elapsed)
    _issue_held(result, provider)
    _issue_merit(result, policy)
    return _report(result, policy, provider, final, uncertainty)


fit_cancelled = fit_cancelled_private
