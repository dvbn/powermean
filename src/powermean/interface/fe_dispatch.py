"""Normal private FE composition using unchanged admitted solvers and retention.

Explicit organization and sample/resource records are required. The initial
requested covariance is used by every current-point assessment, never patched
after a raw acceptance gate. The broader covariance gate remains an obligation.
A joint power variance outside ``[1, 2]`` at ``omega != 0`` takes the selected-root
route of :mod:`powermean.interface.fe_root` on the same composed sample (its
``CoverageWarning`` once, before the solve); every other joint fit at
``omega != 0`` keeps its unchanged convex route.  Log-OLS (``omega = 0``) is solved
by plain absorption without certificate (:mod:`powermean.interface.fe_linear`,
owner's ruling 52).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from types import MethodType, ModuleType
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from powermean.solve.iols.absorbed_fit import PreparedGeometry

from powermean._prepare.compose import PreparedFrame, _isolated_sample_base
from powermean.data import sample_fe as _sample_fe
from powermean.data.accounting import SUBSET, frozen_codes
from powermean.data.collinearity import (
    ABSORBED,
    COLLINEAR,
    COMPLETE,
    REFUSED,
    CollinearityAnalysis,
    CollinearityProblem,
    DiagnosticControls,
    _within_levels,
    analyze_collinearity,
    near_omitted,
)
from powermean.data.inference_conventions import ConventionValues
from powermean.data.inference_requests import ClusterRequest, HCRequest
from powermean.data.numeric_fit import NumericFit
from powermean.data.raw import _object_array
from powermean.data.request_values import OMITTED, Omitted
from powermean.data.retained import OrderSample
from powermean.data.sample_fe import _owned_fixed, close
from powermean.data.sample_fe_source import Derived, Source, _owned_source_original
from powermean.data.sample_fe_state import FESample, same_bits
from powermean.data.specs import FixedEffectFormulation
from powermean.errors import (
    ConvergenceError,
    CoverageWarning,
    NumericalWarning,
    SpecificationError,
)
from powermean.fe import certificate_basis as _count_basis
from powermean.fe import retained_live as _count_live
from powermean.fe.cancel import (
    CancelStructure,
    cancel_structure,
    center_sorted,
    to_original,
    to_sorted,
)
from powermean.fe.certificate_basis import (
    CertificateBasis,
    Witness,
    _operational_data,
    _rebind_operational_basis,
    _witness_proof,
    hold_prepared,
    owned_basis,
    producer_replay,
    support_memo,
    validation_memo,
)
from powermean.fe.connectivity import IndicatorRank
from powermean.fe.geometry_checks import GeometryInputs
from powermean.fe.geometry_errors import GeometryAdmissionError, GeometryRankError
from powermean.fe.groups import (
    Grouping,
    _cancelled_label_partition,
    _CancelledLabelPartition,
)
from powermean.fe.profile import ProfileState, cold_state
from powermean.formula.frame import Design, ModelFrame
from powermean.inference import absorbed_rank as _count_rank
from powermean.inference.absorbed import AbsorbedScale, preflight_absorbed_scale
from powermean.inference.absorbed_preflight import _preflight_numeric
from powermean.inference.absorbed_rank import AbsorbedCount, IntegerArray
from powermean.inference.cancelled_hc import note_short_groups
from powermean.inference.convention import ClusterCodes
from powermean.inference.correction.budget import BiasBounds
from powermean.inference.ssc import STATA, resolve_convention
from powermean.inference.wz_absorbed import _WZInformation
from powermean.inference.wz_binding import WZSource, identify, layout
from powermean.inference.wz_binding import unavailable as wz_unavailable
from powermean.inference.wz_coefficient import workspace as coefficient_workspace
from powermean.inference.wz_covariance import WZControls, ppml
from powermean.inference.wz_resources import joint_bounds
from powermean.interface import numeric_execution as _count_execution
from powermean.interface._ordinary_pair_default import _ordinary_pair
from powermean.interface.cancelled_fit import (
    CellHandoff,
    ShortGroupHandoff,
    _CancelledVariancePilot,
    _PreparedCancelledLayout,
    fit_cancelled_private,
)
from powermean.interface.cancelled_selection import (
    CancelledBlockInputs,
    CancelledFitPolicy,
    CancelledSelection,
    NamedFEBlock,
    _resolve_cancel_index,
    default_diagnostic,
    select_cancelled_block,
)
from powermean.interface.fe_bias import (
    BiasFitInputs,
    BiasSampling,
    CellSampling,
    apply_cancelled_bias,
    apply_joint_bias,
    apply_joint_wz_bias,
    bias_sampling,
    coefficient_ppml,
    joint_bias_sampling,
    retain_cell_inference,
    unsupported_bias,
    use_cell_inference,
    wz_formula_intercept,
    wz_pair_name,
)
from powermean.interface.fe_bias import (
    unavailable as coefficient_unavailable,
)
from powermean.interface.fe_bias_options import cell_sampling_names
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.interface.fe_joint_result import (
    AbsorbedResultBackend,
    exact_count_domain,
)
from powermean.interface.fe_light import light_fit
from powermean.interface.fe_linear import linear_absorbed_fit, linear_request
from powermean.interface.fe_options import (
    FEVcovRequest,
    ResolvedFESolverOptions,
    wz_coefficient_vcov,
)
from powermean.interface.fe_result_backends import (
    AbsorbedState,
    CancelledState,
    FEView,
)
from powermean.interface.fe_root import (
    _OWNED_TERMINAL_COVARIANCE,
    SameSampleTrigger,
    coverage_warning,
    root_audit,
)
from powermean.interface.numeric_execution import (
    NumericExecution,
    _bind_retained_basis,
    bind_numeric_execution,
    bind_numeric_sample,
)
from powermean.interface.options import Specification
from powermean.interface.ppml_audit import _Coordinator
from powermean.interface.preparation import PreparedProblem
from powermean.interface.retained_binding import _bind_owned_metadata_parts
from powermean.interface.retained_metadata import BoundDependence
from powermean.interface.retained_outcomes import _admit_owned_sample_outcome
from powermean.interface.retained_postfit import retain_absorbed_fit
from powermean.interface.retained_preparation import RetainedPreparation
from powermean.interface.retention import bind_sample_metadata
from powermean.interface.sample import (
    DeferredAnalysis,
    DeferredVerdict,
    SampleOutcome,
    _owned_sample_walk_original,
    _prepare_owned_sample,
    _rebind_owned_power_target,
    _reuse_owned_power_sample,
    _same_sample,
    admitted_outcome,
    analysis_record,
    deferred_analysis,
    light_screen,
    prepare_sample,
    unconfirmed_rows,
)
from powermean.interface.sample_records import (
    CollinearityInvocation,
    SampleRequest,
    same_grouping,
    same_problem,
    start,
)
from powermean.model.order import IndexArray, _flags
from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.results.absorbed_assessment_handoff import AssessmentHandoff
from powermean.results.absorbed_outcome_records import RetainedOutcomeSnapshot
from powermean.results.cancelled_bias import CancelledBias
from powermean.results.cancelled_inference import request_convention
from powermean.results.cancelled_recovery import recover_scales
from powermean.results.cancelled_retained import (
    NO_RETAINED_SLOPE,
    CancelledReporting,
)
from powermean.results.fe_sample import ClosedRows
from powermean.results.joint_bias import JointBias
from powermean.results.numeric_assessment import NumericAssessmentHandoff
from powermean.results.result import Result, not_certified
from powermean.results.retained_hc import RetainedHC, initial_hc_from_envelope
from powermean.results.retained_hc_records import HCInferenceRequest
from powermean.results.retained_inference import (
    InferenceRequest,
    RetainedInference,
    initial_inference_from_envelope,
    retained_convention,
)
from powermean.results.wz_bias import WZBias
from powermean.solve import (
    absorbed_certificate_point,
    absorbed_convergence,
    newton_absorbed,
    newton_profiled,
)
from powermean.solve.absorbed_certificate import CandidateAudit
from powermean.solve.absorbed_certificate_history import (
    CandidateHistory,
    index_history,
    profiled_history,
)
from powermean.solve.absorbed_certificate_scale import CovarianceRequest
from powermean.solve.absorbed_convergence_records import FEConvergencePoint
from powermean.solve.absorbed_direction import IndexPoint, IndexStart
from powermean.solve.absorbed_root_records import OPERATION
from powermean.solve.cancelled_convergence import ReplayedCancelledPoint
from powermean.solve.cancelled_records import RootOptions
from powermean.solve.certificate import outside_convex
from powermean.solve.gppml_variance import (
    VARIANCE_FAILURES,
    VARIANCE_QUADRATIC_BOUNDARY,
    VARIANCE_UNIDENTIFIED,
    GPPMLPlan,
    cvmrtest,
)
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.options import root_initializer_options
from powermean.solve.reduced_execution import ReducedExecution
from powermean.solve.reduced_nonlinear import ConditionalSpace
from powermean.solve.starts import Start
from powermean.solve.support_gamma import GammaResult
from powermean.systems import profiled as _profiled
from powermean.systems.admitted import FitRows
from powermean.systems.profiled import ProfiledProblem

if TYPE_CHECKING:
    from powermean.inference.gppml_covariance import (
        GPPMLCovariance,
        JointGPPMLCovarianceRequest,
        JointVariancePilot,
    )
    from powermean.solve.gppml_variance import MomentFit

_RETAINED_BASIS_BINDER = _bind_retained_basis
_OPERATIONAL_BASIS_ADAPTERS = (_operational_data, _rebind_operational_basis)
_OWNED_ROOT_AUDIT = root_audit
# R106: start the owned automatic initializer with one marginal FE update.
_MARGINAL_ROOT_OPENING = True


def unavailable(feature: str) -> SpecificationError:
    """Refuse an unavailable gate before any solve, leaving its obligation open."""
    return SpecificationError(
        "specification.unsupported_inference",
        {"method": feature, "case": "this fit with fixed effects"},
    )


def _wz_domain(spec: Specification) -> bool:
    """Admit the published WZ domain independently of coefficient correction."""
    wz = isinstance(spec.fe_vcov, ClusterRequest) and spec.fe_vcov.adjustment == "wz"
    if wz:
        ppml(spec.estimator.mean.omega, spec.estimator.variance)
        if spec.bread != "observed":
            raise wz_unavailable("observed PPML bread required")
        if resolve_convention(spec.ssc).origin != "preset":
            raise wz_unavailable("named SSC presets are required")
    return wz


def _coefficient_domain(spec: Specification) -> None:
    """Keep the published PPML request distinct from general BBP admission."""
    if spec.bias_correction == "wz":
        if spec.bias_group is not None:
            raise unsupported_bias("bias_group applies to joint BBP corrections")
        coefficient_ppml(spec.estimator.mean.omega, spec.estimator.variance)
        if spec.bread != "observed":
            raise coefficient_unavailable("observed PPML bread required")
    elif spec.bias_correction is not None:
        if spec.estimator.mean.omega == 0:
            raise unsupported_bias("bias correction is not needed at omega=0")
        if spec.bias_correction == "cell":
            cell_sampling_names(spec.bias_group, spec.fe_vcov, explicit_cluster=spec.explicit_cluster)
        elif spec.cancel is not None and spec.bias_group is not None:
            raise unsupported_bias("bias_group applies to joint BBP corrections")
        if (
            spec.cancel is None
            and spec.bias_correction != "cell"
            and spec.bias_group is None
        ):
            raise unsupported_bias("joint short-group correction requires bias_group")


def _initial_domain(spec: Specification) -> None:
    """Admit the actual current-point covariance provider's domain."""
    _coefficient_domain(spec)
    wz = _wz_domain(spec)
    if isinstance(spec.fe_vcov, HCRequest) and spec.fe_vcov.method != "HC1":
        resolved = resolve_convention(spec.ssc)
        if resolved.source == "explicit" and resolved.values.robust != "none":
            raise SpecificationError(
                "specification.conflicting",
                {
                    "first": resolved.label,
                    "second": f"vcov={spec.fe_vcov.method!r}",
                },
            )
    if spec.cancel is None:
        if spec.fe_vcov == "cluster_cancelled":
            raise unavailable("cluster_cancelled")
        return
    if spec.bread != "observed":
        raise unavailable(str(spec.fe_vcov))
    if (
        spec.bias_correction == "wz"
        and not wz
        and resolve_convention(spec.ssc).values != STATA
    ):
        raise SpecificationError(
            "specification.unsupported_inference",
            {
                "method": "WZ coefficient",
                "case": (
                    f"ordinary covariance on a pair-cancelled fit with ssc={spec.ssc!r} "
                    "(requires the Stata SSC convention)"
                ),
            },
        )


def _bind_cell(
    spec: Specification, dependence: BoundDependence,
) -> tuple[CellSampling, dict[str, ClusterCodes]]:
    """Encode each column once across scientific and reporting requests."""
    names = cell_sampling_names(
        spec.bias_group, spec.fe_vcov, explicit_cluster=spec.explicit_cluster,
    )
    request = spec.fe_vcov
    reporting = request.dimensions if isinstance(request, ClusterRequest) else ()
    codes = {
        name: dependence.cluster_codes(name)
        for name in dict.fromkeys((*names, *reporting))
    }
    return CellSampling(tuple(codes[name] for name in names), dependence.count), codes


def _joint_covariance_request(
    spec: Specification,
    sample: FESample,
    dependence: BoundDependence,
    known_clusters: Mapping[str, ClusterCodes] | None = None,
) -> CovarianceRequest:
    """Build the exact current-point :class:`CovarianceRequest` for a joint FE fit."""
    fe_vcov = spec.fe_vcov
    ssc = spec.ssc
    bread = spec.bread
    conv: str | ConventionValues = "stata" if isinstance(ssc, Omitted) else ssc
    if isinstance(fe_vcov, HCRequest):
        return CovarianceRequest(
            kind="hc",
            convention=conv,
            method=fe_vcov.method,
            bread=bread,
            ssc=ssc,
        )
    if isinstance(fe_vcov, ClusterRequest):
        clusters = tuple(
            (name, (dependence.cluster_codes(name) if known_clusters is None
                    else known_clusters[name]).codes)
            for name in fe_vcov.dimensions
        )
        if (
            len(clusters) == 1
            and bread == "observed"
            and isinstance(fe_vcov.multiway, Omitted)
            and isinstance(fe_vcov.psd, Omitted)
            and isinstance(ssc, Omitted)
            and isinstance(fe_vcov.adjustment, Omitted)
        ):
            cname0, ccodes0 = clusters[0]
            return CovarianceRequest("cluster", cname0, ccodes0, sample.positions)
        return CovarianceRequest(
            kind="cluster",
            name=clusters[0][0] if len(clusters) == 1 else None,
            codes=clusters[0][1] if len(clusters) == 1 else None,
            positions=sample.positions,
            convention=conv,
            clusters=clusters,
            bread=bread,
            multiway=fe_vcov.multiway,
            psd=fe_vcov.psd,
            adjustment=fe_vcov.adjustment,
            ssc=ssc,
        )
    if bread == "observed" and isinstance(ssc, Omitted):
        return CovarianceRequest("robust")
    return CovarianceRequest(
        kind="robust",
        convention=conv,
        bread=bread,
        ssc=ssc,
    )


def _mapped_start(
    spec: Specification, names: tuple[str, ...], scales: FloatArray
) -> FloatArray | None:
    """Map a reported active-slope start with the actual order scale."""
    if spec.start is None:
        return None
    if spec.start.shape != (len(names),):
        raise SpecificationError(
            "specification.invalid_value",
            {
                "argument": "start",
                "value": spec.start.tolist(),
                "valid": f"one value per active coefficient ({len(names)})",
            },
        )
    return OrderScale(spec.estimator.mean.omega, scales).solver_coefficients(spec.start)


def _selected_root(spec: Specification) -> PowerVariance | None:
    """The target variance of the joint selected-root route, else ``None``."""
    variance = spec.estimator.variance
    if spec.estimator.mean.omega == 0 or not outside_convex(variance):
        return None
    assert isinstance(variance, PowerVariance)
    return variance


def _joint_controls_after_cancel(spec: Specification) -> Specification:
    """Supply unresolved joint root defaults when a cancellation is refused."""
    controls = spec.fe_solver_options
    assert controls is not None
    if controls.root_options is None and _selected_root(spec) is not None:
        return replace(
            spec, fe_solver_options=replace(controls, root_options=RootOptions())
        )
    return spec


@contextmanager
def _joint_workspace(
    owned_problem: ProfiledProblem | None,
    prepared_basis: CertificateBasis | None,
    execution: NumericExecution | None,
    *,
    profiled: bool,
) -> Iterator[None]:
    """Keep reduced workspaces through the last assessment of this fit."""
    try:
        if (
            owned_problem is not None
            and prepared_basis is not None
            and owned_problem.n_slopes
        ):
            object.__setattr__(
                owned_problem,
                "_reduced_execution",
                ReducedExecution._from_owned(owned_problem, prepared_basis),
            )
            if profiled:
                if (
                    all(
                        a is b
                        for a, b in zip(
                            (_operational_data, _rebind_operational_basis),
                            _OPERATIONAL_BASIS_ADAPTERS,
                            strict=True,
                        )
                    )
                    and _operational_data(prepared_basis) is not None
                ):
                    conditional_basis = _rebind_operational_basis(
                        prepared_basis, owned_problem.grouping
                    )
                else:
                    conditional_basis = (
                        replace(
                            prepared_basis,
                            grouping=owned_problem.grouping,
                            # CertificateBasis exposes materialized witnesses over
                            # its packed storage through the original accessor.
                            witnesses=cast("tuple[tuple[Witness, ...], ...]", proof),
                            echelon=object.__getattribute__(prepared_basis, "echelon"),
                        )
                        if (proof := _witness_proof(prepared_basis)) is not None
                        else replace(prepared_basis, grouping=owned_problem.grouping)
                    )
                if _bind_retained_basis is _RETAINED_BASIS_BINDER:
                    _bind_retained_basis(
                        execution, prepared_basis, conditional_basis, owned_problem
                    )
                reduced = ConditionalSpace.for_problem(owned_problem, conditional_basis)
                if reduced is not None:
                    object.__setattr__(owned_problem, "_reduced_nonlinear", reduced)
        yield
    finally:
        if owned_problem is not None:
            # These workspaces refer back to their owner. Their last
            # consumers are the solver and the final assessment above.
            vars(owned_problem).pop("_reduced_nonlinear", None)
            vars(owned_problem).pop("_reduced_execution", None)


def _same_polish_sample(original: FESample, diagnosed: FESample) -> bool:
    """Compare the admitted samples, including the exact scaled slope coordinates."""
    a, b = original.design, diagnosed.design
    return (
        a is not None
        and b is not None
        and a.column_names == b.column_names
        and same_bits(a.scale, b.scale)
        and same_bits(a.matrix, b.matrix)
        and _same_sample(original, diagnosed)
    )


@contextmanager
def _joint_native_candidate(  # noqa: PLR0913
    spec: Specification,
    sample: FESample,
    outcome: SampleOutcome,
    mapped: FloatArray | None,
    *,
    numeric: NumericFit | None,
    prepared_basis: CertificateBasis | None,
    execution: NumericExecution | None,
    existence: newton_profiled.Existence | None,
    group_mean_opening: bool,
    opening_effects: ProfileState | None = None,
    variance_pilot: bool = False,
    power_opening: _JointPowerPilot | None = None,
) -> Iterator[
    tuple[
        newton_profiled.ProfiledCandidate | newton_absorbed.IndexCandidate,
        ProfiledProblem,
        FEConvergencePoint | None,
    ]
]:
    """Keep the native candidate's workspace live through its consumer."""
    controls = spec.fe_solver_options
    assert controls is not None
    assert controls.absorbed_options is not None
    inner = controls.absorbed_options
    problem = (
        absorbed_certificate_point.problem_of(sample, spec.estimator.variance)
        if numeric is None
        else ProfiledProblem._from_numeric(numeric, spec.estimator.variance)
    )
    if power_opening is not None:
        mapped, opening_effects = power_opening.opening(sample, problem)
        if not problem.n_slopes and inner.absorbed == "profiled":
            mapped = None
    replayed: list[FEConvergencePoint] = []

    def strict_replay(whole, _controls):
        # This callback only clears an original alarm that already recorded the
        # native convergence criterion. The final history independently checks it.
        record = absorbed_convergence.replay_joint_point(
            whole,
            spec.options,
            inner,
            native_reason="native_stop",
            native_converged=True,
            basis=prepared_basis,
            numeric=problem,
        )
        replayed[:] = [record]
        return record.check.accepted

    with _joint_workspace(
        problem, prepared_basis, execution, profiled=inner.absorbed == "profiled"
    ):
        trigger = _Coordinator(outcome)
        if inner.absorbed == "index":
            assert sample.grouping is not None
            start = (
                None
                if mapped is None
                else IndexStart(mapped, opening_effects or cold_state(sample.grouping))
            )
            call = newton_absorbed._IndexCall(
                sample,
                spec.estimator.variance,
                spec.options,
                inner,
                trigger,
                admitted_outcome,
                None,
                start,
                group_mean_opening=group_mean_opening,
                native_result_admission=True,
            )
            candidate = newton_absorbed._solve_numeric(call, problem)
        else:
            call = newton_profiled._ProfiledCall(
                sample,
                spec.estimator.variance,
                spec.options,
                inner,
                trigger,
                admitted_outcome,
                None,
                None if mapped is None else Start(mapped, "user"),
                None
                if variance_pilot
                else newton_profiled._ZeroRowPolish(_same_polish_sample, strict_replay),
                existence=existence,
                final_work_purpose="variance_pilot" if variance_pilot else "result",
                marginal_opening=numeric is not None,
                group_mean_opening=group_mean_opening,
                native_result_admission=True,
                opening_effects=opening_effects,
            )
            candidate = newton_profiled._solve_numeric(call, problem)
        yield candidate, problem, None if not replayed else replayed[0]


def _joint_native_audit(  # noqa: PLR0913
    spec: Specification,
    sample: FESample,
    outcome: SampleOutcome,
    scale: AbsorbedScale,
    mapped: FloatArray | None,
    *,
    numeric: NumericFit | None,
    prepared_basis: CertificateBasis | None,
    execution: NumericExecution | None,
    existence: newton_profiled.Existence | None,
    group_mean_opening: bool,
    opening_effects: ProfileState | None = None,
    power_opening: _JointPowerPilot | None = None,
) -> CandidateAudit:
    """Native final work and fresh equations, without constructing an assessor."""
    with _joint_native_candidate(
        spec,
        sample,
        outcome,
        mapped,
        numeric=numeric,
        prepared_basis=prepared_basis,
        execution=execution,
        existence=existence,
        group_mean_opening=group_mean_opening,
        opening_effects=opening_effects,
        power_opening=power_opening,
    ) as (candidate, problem, replay):
        return absorbed_convergence.audit_joint_candidate(
            candidate,
            scale=scale,
            numeric=problem,
            basis=prepared_basis,
            replay=replay,
        )


@dataclass(frozen=True)
class _JointPowerPilot:
    """One native mean solve and the moments computed from its retained point."""

    candidate: newton_profiled.ProfiledCandidate | newton_absorbed.IndexCandidate
    problem: ProfiledProblem
    slopes: FloatArray
    effects: ProfileState
    variance: PowerVariance | NB2Variance
    moments: Mapping[str, object]
    pilot_seconds: float
    variance_seconds: float
    _covariance: tuple[JointGPPMLCovarianceRequest, JointVariancePilot] | None = None

    def opening(
        self, sample: FESample, problem: ProfiledProblem
    ) -> tuple[FloatArray, ProfileState]:
        """Transfer the retained coefficients in the destination's own identities."""
        origin = self.candidate.sample
        if origin is not sample and not _same_polish_sample(origin, sample):
            raise ValueError(
                "the power pilot and final solve need the same coordinates"
            )
        effects = self.effects
        if effects.grouping is problem.grouping:
            return self.slopes, effects
        if not same_grouping(effects.grouping, problem.grouping):
            raise ValueError("the power pilot effects need the same grouping")
        return self.slopes, ProfileState(problem.grouping, effects.coefficients)

    def history(self) -> CandidateHistory:
        """The native point's owned history for use as a selected-root origin."""
        candidate = self.candidate
        if isinstance(candidate, newton_profiled.ProfiledCandidate):
            return profiled_history(
                candidate, _problem=self.problem, purpose="variance_pilot"
            )
        return index_history(candidate, _problem=self.problem)


def _joint_power_pilot(
    spec: Specification,
    outcome: SampleOutcome,
    basis: CertificateBasis | None,
    execution: NumericExecution | None,
    plan: GPPMLPlan,
) -> _JointPowerPilot:
    """Run the configured native mean route and estimate variance on its fixed rows."""
    sample = outcome.sample
    controls = spec.fe_solver_options
    assert sample is not None
    assert controls is not None
    deferred = deferred_analysis(outcome)
    existence = (
        _decision(deferred, controls.sample_analysis == "exact")
        if deferred is not None
        else _light_decision
        if controls.sample_analysis == "light"
        else None
    )
    mapped = _mapped_start(
        spec,
        sample.active_names,
        np.empty(0) if sample.design is None else sample.design.scale,
    )
    started = perf_counter()
    with _joint_native_candidate(
        spec,
        sample,
        outcome,
        mapped,
        numeric=None if execution is None else execution.numeric,
        prepared_basis=basis,
        execution=execution,
        existence=existence,
        group_mean_opening=_joint_group_mean_opening(spec, sample, outcome),
        variance_pilot=True,
    ) as (candidate, problem, _):
        attempt = candidate.attempts[candidate.retained]
        if attempt.reason not in ("native_stop", "profile_only") or (
            attempt.final is None or not attempt.final.complete
        ):
            raise ConvergenceError(
                "convergence.not_converged",
                {"reason": f"G-PPML pilot: {attempt.reason}"},
                status=attempt.reason,
                last_state=attempt,
            )
        point = candidate.point().point
        if isinstance(point, IndexPoint):
            recovery = point.recovered
            assert recovery is not None
            assert recovery.normalization is not None
            held = ProfileState(problem.grouping, recovery.normalization.effects)
        else:
            held = point.state
        variance_start = perf_counter()
        record = {
            "family": plan.family,
            "pilot_tau": spec.estimator.variance.tau,
            "pilot_status": attempt.reason,
            "pilot_rows": sample.count,
            "pilot_effective_n": sample.count,
            "pilot_iterations": candidate.iterations,
        }
        request = plan._covariance
        covariance_reason = None
        if request is not None:
            covariance_options = spec.fe_vcov
            declared_cluster = spec.explicit_vcov and isinstance(
                covariance_options, ClusterRequest
            )
            if (
                spec.bread != "observed" or spec.bias_correction == "wz"
                or (
                    isinstance(covariance_options, ClusterRequest)
                    and (
                        len(covariance_options.dimensions) != 1
                        or covariance_options.multiway is not OMITTED
                        or covariance_options.adjustment == "wz"
                    )
                )
            ):
                covariance_reason = (
                    "the requested covariance is outside the explicit observed "
                    "one-way cluster scope"
                )
            elif not declared_cluster:
                covariance_reason = (
                    "variance-estimation uncertainty was omitted because no one-way "
                    "cluster was declared"
                )
        moments_fit: list[MomentFit] | None = (
            [] if request is not None and covariance_reason is None else None
        )
        try:
            with np.errstate(
                over="raise", divide="raise", invalid="raise", under="ignore"
            ):
                mean = np.exp(point.index)
                variance, moments = plan.estimate(
                    problem.z, mean, sample.data.design[:, sample.active],
                    cvmrtest, record,
                    _capture=None if moments_fit is None else moments_fit.append,
                )
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise plan.failure(record, reason=f"G-PPML working means: {error}") from error
        covariance = None
        if request is not None:
            from powermean.inference.gppml_covariance import (  # noqa: PLC0415
                GPPMLCovarianceUnavailable,
                joint_variance_pilot,
            )

            if covariance_reason is not None:
                if plan.family == "nb2" and (
                    not isinstance(variance, NB2Variance) or variance.kappa == 0.0
                ):
                    covariance_reason = "adjustment requires a regular joint interior NB2 fit"
                request.result = GPPMLCovarianceUnavailable(covariance_reason)
            elif moments_fit:
                try:
                    assert controls.absorbed_options is not None
                    held_variance = joint_variance_pilot(
                        moments_fit[0], request, sample=candidate.sample, basis=basis,
                        problem=problem, index=point.index,
                        controls=controls.absorbed_options,
                        projection=attempt.final.absorbed if attempt.final.point is point
                        else None,
                    )
                    covariance = (request, held_variance)
                except (
                    ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError,
                ) as error:
                    request.result = GPPMLCovarianceUnavailable(str(error))
        return _JointPowerPilot(
            candidate,
            problem,
            point.theta,
            held,
            variance,
            moments,
            variance_start - started,
            perf_counter() - variance_start,
            covariance,
        )


def _joint_group_mean_opening(
    spec: Specification, sample: FESample, outcome: SampleOutcome
) -> bool:
    """The fixed-variance arithmetic-mean opening and its divergence exception."""
    family = spec.estimator.variance
    grouping = sample.grouping
    return (
        _selected_root(spec) is None
        and spec.estimator.mean.omega == 1.0
        and (
            (type(family) is PowerVariance and family.tau > 1.0)
            or (type(family) is NB2Variance and family.kappa > 0.0)
        )
        and (
            not outcome.existence_deferred
            or (grouping is not None and len(grouping.blocks) > 2)
        )
    )


def _joint_audit(  # noqa: PLR0913
    spec: Specification,
    sample: FESample,
    outcome: SampleOutcome,
    scale: AbsorbedScale,
    mapped: FloatArray | None,
    *,
    numeric: NumericFit | None = None,
    prepared_basis: CertificateBasis | None = None,
    execution: NumericExecution | None = None,
    existence: newton_profiled.Existence | None = None,
    power_opening: _JointPowerPilot | None = None,
) -> CandidateAudit:
    """Keep the existing solver/assessment sequence under the resolved request.

    Outside ``[1, 2]`` at ``omega != 0``: the selected-root route of
    :func:`~powermean.interface.fe_root.root_audit`, its root options the resolved
    record of the fit's ``solver_options``.  ``existence`` is the deferred analysis
    of the sample (owner's ruling R39), which the profiled solver calls before a
    further attempt; it changes nothing that the solver computes.
    """
    controls = spec.fe_solver_options
    assert controls is not None
    inner = controls.absorbed_options
    assert inner is not None
    omega = spec.estimator.mean.omega
    target = _selected_root(spec)
    group_mean_opening = _joint_group_mean_opening(spec, sample, outcome)
    audit: CandidateAudit
    if target is None and spec.certification == "convergence":
        return _joint_native_audit(
            spec,
            sample,
            outcome,
            scale,
            mapped,
            numeric=numeric,
            prepared_basis=prepared_basis,
            execution=execution,
            existence=existence,
            group_mean_opening=group_mean_opening,
            power_opening=power_opening,
        )
    if target is not None:
        root = controls.root_options
        assert root is not None
        run_root = root_audit
        if power_opening is not None:
            history = power_opening.history()
            run_root = partial(root_audit, variance_pilot=(history.candidate, history))
            mapped = None
        elif (
            mapped is None
            and numeric is not None
            and prepared_basis is not None
            and inner.absorbed == "profiled"
            and root_audit is _OWNED_ROOT_AUDIT
            and vars(_profiled).get("absorb") is _profiled._ACCEPTED_ABSORB
        ):

            def owned_convex(
                variance: PowerVariance,
            ) -> tuple[newton_profiled.ProfiledCandidate, CandidateHistory]:
                assert numeric is not None
                problem = ProfiledProblem._from_numeric(numeric, variance)
                basis = owned_basis(sample)
                with _joint_workspace(problem, basis, execution, profiled=True):
                    call = newton_profiled._ProfiledCall(
                        sample,
                        variance,
                        root_initializer_options(spec.options),
                        inner,
                        SameSampleTrigger(outcome),
                        admitted_outcome,
                        None,
                        None,
                        final_work_purpose="root_initializer",
                        root_initializer_restart=spec.options.retry == 1,
                        marginal_opening=_MARGINAL_ROOT_OPENING,
                    )
                    candidate = newton_profiled._solve_numeric(call, problem)
                    history = profiled_history(
                        candidate, _problem=problem, purpose="root_initializer"
                    )
                    return candidate, history

            run_root = partial(
                root_audit,
                owned_convex=owned_convex,
                _terminal_covariance=_OWNED_TERMINAL_COVARIANCE,
            )
        if spec.certification == "convergence":
            run_root = partial(run_root, certification=spec.certification)
        audit = run_root(
            sample,
            target,
            spec.options,
            inner,
            root,
            scale=scale,
            outcome=outcome,
            start=mapped,
        )
    else:
        # omega != 0: log-OLS is solved by absorption in
        # :mod:`powermean.interface.fe_linear` and never reaches this audit.
        assert omega != 0
        owned_problem = (
            None
            if numeric is None
            else ProfiledProblem._from_numeric(numeric, spec.estimator.variance)
        )
        opening_effects = None
        if power_opening is not None:
            if owned_problem is None:
                owned_problem = absorbed_certificate_point.problem_of(
                    sample, spec.estimator.variance
                )
            mapped, opening_effects = power_opening.opening(sample, owned_problem)
            if not owned_problem.n_slopes and inner.absorbed == "profiled":
                mapped = None
        with _joint_workspace(
            owned_problem,
            prepared_basis,
            execution,
            profiled=inner.absorbed == "profiled",
        ):
            assessor = (
                AssessmentHandoff(inner, scale)
                if owned_problem is None
                else NumericAssessmentHandoff(
                    sample, owned_problem, inner, scale, basis=prepared_basis
                )
            )
            trigger = _Coordinator(outcome)
            candidate: (
                newton_absorbed.IndexCandidate | newton_profiled.ProfiledCandidate
            )
            if inner.absorbed == "index":
                assert sample.grouping is not None
                start = (
                    None
                    if mapped is None
                    else IndexStart(
                        mapped, opening_effects or cold_state(sample.grouping)
                    )
                )
                if owned_problem is None:
                    candidate = newton_absorbed.solve(
                        sample,
                        spec.estimator.variance,
                        spec.options,
                        inner,
                        trigger=trigger,
                        admit=admitted_outcome,
                        assess=assessor,
                        start=start,
                        _group_mean_opening=group_mean_opening,
                    )
                else:
                    call = newton_absorbed._IndexCall(
                        sample,
                        spec.estimator.variance,
                        spec.options,
                        inner,
                        trigger,
                        admitted_outcome,
                        assessor,
                        start,
                        group_mean_opening=group_mean_opening,
                    )
                    candidate = newton_absorbed._solve_numeric(call, owned_problem)
            else:
                # The ordinary assessor sees only complete profiles. Conditional
                # profiles use the numeric handoff on the private owned entry.
                profiled_assessor = cast("newton_profiled.FullAssessor", assessor)
                profiled = None if mapped is None else Start(mapped, "user")
                if owned_problem is None:
                    candidate = newton_profiled.solve(
                        sample,
                        spec.estimator.variance,
                        spec.options,
                        inner,
                        trigger=trigger,
                        admit=admitted_outcome,
                        assess=profiled_assessor,
                        start=profiled,
                        zero_row_polish=newton_profiled._ZeroRowPolish(
                            _same_polish_sample, assessor.strictly_assess
                        ),
                        existence=existence,
                        _group_mean_opening=group_mean_opening,
                    )
                else:
                    numeric_assessor = cast("NumericAssessmentHandoff", assessor)
                    profiled_call = newton_profiled._ProfiledCall(
                        sample,
                        spec.estimator.variance,
                        spec.options,
                        inner,
                        trigger,
                        admitted_outcome,
                        profiled_assessor,
                        profiled,
                        newton_profiled._ZeroRowPolish(
                            _same_polish_sample, numeric_assessor.strictly_assess
                        ),
                        existence=existence,
                        marginal_opening=True,
                        group_mean_opening=group_mean_opening,
                        opening_effects=opening_effects,
                    )
                    candidate = newton_profiled._solve_numeric(
                        profiled_call, owned_problem
                    )
            audit, _ = assessor.audit(candidate, scale=scale)
    return audit


def _joint_sample(  # noqa: PLR0913
    problem: PreparedProblem,
    prep: RetainedPreparation,
    frame: PreparedFrame,
    request: SampleRequest,
    omega: float,
    *,
    basis_native: ModuleType | None = None,
    defer_existence: bool = False,
    known: GammaResult | None = None,
    light_screens: bool = False,
    iols_geometry: PreparedGeometry | None = None,
) -> tuple[ModelFrame | None, OrderSample, SampleOutcome]:
    """Produce the original ordered sample and fresh outcome in their exact order.

    ``defer_existence`` and ``known`` are the owned walk's (owner's rulings R39 and
    R54, :func:`~powermean.interface.sample._walk`); the other routes ignore them.
    """
    model = frame._frame if prep.context._operation is not None else None
    if prep.context._operation is not None and prep.context._normal_origin is not None:
        order_sample, order_rows = frame._order_parts(
            omega, positive_only=problem.positive_only
        )
        iols_controls = {} if iols_geometry is None else {
            "retain_start_data": True,
            "rank_projection": iols_geometry.rank,
            "reuse_flagged_support_design": omega == 1 and request.variance == PowerVariance(1),
        }
        outcome = (
            _prepare_owned_sample(
                frame,
                request,
                order_parts=(order_sample, order_rows),
                basis_native=basis_native,
                defer_existence=defer_existence,
                known=known,
                light_screens=light_screens,
                **iols_controls,
            )
            if _prepare_owned_sample is _OWNED_COORDINATOR
            else _prepare_owned_sample(
                frame, request, order_parts=(order_sample, order_rows)
            )
        )
    else:
        order_sample = frame.for_order(omega, positive_only=problem.positive_only)
        outcome = prepare_sample(
            frame,
            request,
            light_screens=light_screens,
            defer_existence=defer_existence,
        )
    return model, order_sample, outcome


_OWNED_COORDINATOR = _prepare_owned_sample
_OWNED_JOINT_SAMPLE = _joint_sample
_OWNED_SAMPLE_WALK = _owned_sample_walk_original
_EARLY_NUMERIC_BINDER = bind_numeric_sample
_RICH_NUMERIC_BINDER = bind_numeric_execution
_OWNED_OUTCOME_ADMITTER = _admit_owned_sample_outcome


def _numeric_source_original() -> bool:
    """Changed coordinator callbacks retain their existing ordered rich boundary."""
    return (
        _prepare_owned_sample is _OWNED_COORDINATOR
        and _joint_sample is _OWNED_JOINT_SAMPLE
    )


_NUMERIC_SOURCE_GUARD = _numeric_source_original


def _numeric_joint_sample(  # noqa: PLR0913
    problem: PreparedProblem,
    prep: RetainedPreparation,
    frame: PreparedFrame,
    request: SampleRequest,
    omega: float,
    *,
    basis_native: ModuleType | None = None,
    defer_existence: bool = False,
    known: GammaResult | None = None,
    light_screens: bool = False,
    power_origin: _JointPowerPreparation | None = None,
    iols_geometry: PreparedGeometry | None = None,
) -> tuple[
    ModelFrame | None,
    OrderSample,
    SampleOutcome,
    RetainedOutcomeSnapshot,
    NumericExecution | None,
]:
    """Produce authoritative numeric rows before their compatible retained views."""
    model, order_sample, outcome = (
        _joint_sample(
            problem,
            prep,
            frame,
            request,
            omega,
            basis_native=basis_native,
            defer_existence=defer_existence,
            known=known,
            light_screens=light_screens,
            **({} if iols_geometry is None else {"iols_geometry": iols_geometry}),
        )
        if _joint_sample is _OWNED_JOINT_SAMPLE
        else _joint_sample(problem, prep, frame, request, omega)
    )
    original_source = _numeric_source_original()
    if (
        power_origin is not None
        and original_source
        and _joint_sample is _OWNED_JOINT_SAMPLE
        and _admit_owned_sample_outcome is _OWNED_OUTCOME_ADMITTER
    ):
        carried = _rebind_joint_power_sample(power_origin, outcome)
        if carried is not None:
            return model, power_origin.order, *carried
    execution = (
        bind_numeric_sample(prep, outcome, order_sample, source=problem._numeric_source)
        if original_source
        else None
    )
    try:
        admit = _admit_owned_sample_outcome
        snapshot = admit(
            outcome,
            context=prep.context,
            order_sample=order_sample,
            execution=execution,
        )
        if execution is None:
            if (
                bind_numeric_execution is _RICH_NUMERIC_BINDER
                and _numeric_joint_sample is _NUMERIC_JOINT_SAMPLE
                and type(problem) is PreparedProblem
                and problem.retained_preparation is prep
                and _numeric_source_original is _NUMERIC_SOURCE_GUARD
                and original_source
                and bind_numeric_sample is _EARLY_NUMERIC_BINDER
                and admit is _OWNED_OUTCOME_ADMITTER
                and _owned_sample_walk_original is _OWNED_SAMPLE_WALK
                and _owned_sample_walk_original()
            ):
                execution = bind_numeric_execution(
                    prep,
                    outcome,
                    snapshot,
                    source=problem._numeric_source,
                    _admitted_frame=frame,
                )
            else:
                execution = bind_numeric_execution(
                    prep, outcome, snapshot, source=problem._numeric_source
                )
        return model, order_sample, outcome, snapshot, execution
    except BaseException:
        # A failed boundary view must not publish a surviving numeric lifetime.
        # Propagate the original refusal/allocation error; never retry a solver.
        if execution is not None:
            execution.release()
        raise


_NUMERIC_JOINT_SAMPLE = _numeric_joint_sample


def _reuse_joint_power_sample(
    pilot: SampleOutcome,
    request: SampleRequest,
    order_sample: OrderSample,
    execution: NumericExecution,
) -> tuple[SampleOutcome, RetainedOutcomeSnapshot] | None:
    """Admit the next power on this operation's existing numeric sample."""
    if not _owns_power_sample(pilot, execution):
        return None
    target = _reuse_owned_power_sample(pilot, request)
    if target is None:
        return None
    snapshot = _admit_owned_sample_outcome(
        target,
        context=execution.preparation.context,
        order_sample=order_sample,
        execution=execution,
    )
    return target, snapshot


@dataclass(frozen=True)
class _JointPowerPreparation:
    """The pilot's admitted sample and its still-live basis and execution."""

    order: OrderSample
    outcome: SampleOutcome
    execution: NumericExecution | None
    basis: CertificateBasis | None


def _owns_power_sample(pilot: SampleOutcome, execution: NumericExecution) -> bool:
    """Require the live numeric producer and the original admitted outcome."""
    operation = execution.preparation.context._operation
    return (
        operation is not None
        and operation.numeric is execution.numeric
        and operation.frame is pilot.prepared
        and execution._sample is not None
        and execution._sample is pilot.sample
        and id(pilot) in operation.maps.outcome_memo
        and any(owned is pilot for owned in operation.maps._outcome_refs)
    )


def _rebind_joint_power_sample(
    prepared: _JointPowerPreparation, target: SampleOutcome
) -> tuple[SampleOutcome, RetainedOutcomeSnapshot, NumericExecution] | None:
    """Admit a freshly composed destination walk before sharing the pilot owner."""
    execution = prepared.execution
    if execution is None or not _owns_power_sample(prepared.outcome, execution):
        return None
    admitted = _rebind_owned_power_target(prepared.outcome, target)
    if admitted is None:
        return None
    snapshot = _admit_owned_sample_outcome(
        admitted,
        context=execution.preparation.context,
        order_sample=prepared.order,
        execution=execution,
    )
    return admitted, snapshot, execution


def _joint_power_final(
    problem: PreparedProblem,
    pilot: _JointPowerPilot,
    stacklevel: int,
    prepared: _JointPowerPreparation,
    plan: GPPMLPlan,
    native_basis: ModuleType | None,
    refused_cancel: str | None,
) -> Result:
    """Deliver the normal joint fit at the variance stage's parameter."""
    target = plan.resolve(pilot.variance)
    _initial_domain(target)
    started = perf_counter()
    result = _joint(
        problem,
        target,
        stacklevel + 2,
        _native_basis=native_basis,
        _refused_cancel=refused_cancel,
        _power_preparation=prepared,
        _power_opening=pilot,
    )
    result._record_gppml(
        {
            "family": plan.family,
            "pilot_tau": pilot.candidate.variance.tau,
            "pilot_rows": pilot.candidate.sample.count,
            "pilot_iterations": pilot.candidate.iterations,
            "pilot_status": pilot.candidate.reason,
            **plan.parameter(pilot.moments),
            "scale": pilot.moments["h"],
            "variance_steps": pilot.moments["steps"],
            "variance_converged": pilot.moments["converged"],
            "pilot_seconds": pilot.pilot_seconds,
            "variance_seconds": pilot.variance_seconds,
            "final_seconds": perf_counter() - started,
        }
    )
    return result


def _announce_defaults(
    problem: PreparedProblem, spec: Specification
) -> tuple[str, ...]:
    """Identify omitted FE options for the summary of the fitted specification.

    None for fixed-effect log-OLS (``omega = 0``): it cancels no block and has no
    bias correction (both refused), so the fit chooses neither.
    """
    if spec.estimator.mean.omega == 0:
        return ()
    explicit_cancel = (
        problem.explicit_cancel or spec.explicit_cancel or spec.cancel is not None
    )
    explicit_bias = (
        problem.explicit_bias_correction
        or spec.explicit_bias_correction
        or spec.bias_correction is not None
    )
    return (() if explicit_cancel else ("cancel",)) + (
        () if explicit_bias else ("bias_correction",)
    )


def _with_zero_row_warning(
    audit: CandidateAudit | None, result: Result, *, stacklevel: int
) -> Result:
    """Report the fitted-mean warning under the actual successful policy."""
    candidate = None if audit is None else audit.history.candidate
    if type(candidate) is not newton_profiled.ProfiledCandidate:
        return result
    alarm = candidate.polished_alarm
    if alarm is None:
        return result
    assert alarm.zero_rows is not None
    provenance = result.provenance
    if not (
        (provenance.certified and provenance.status == "verified")
        or (result.success and provenance.status == "converged")
    ):
        return result
    warnings.warn(
        NumericalWarning(
            (
                "numerical.zero_row_native_stop"
                if provenance.status == "converged"
                else "numerical.zero_row_false_alarm"
            ),
            {"positions": alarm.zero_rows.positions.tolist()},
            status=provenance.status,
            certificate=result.certificate,
        ),
        stacklevel=stacklevel,
    )
    return result


def _joint(
    problem: PreparedProblem,
    spec: Specification,
    stacklevel: int,
    *,
    _native_basis: ModuleType | None = None,
    _refused_cancel: str | None = None,
    _slope_free_cancel: str | Literal[True] | None = None,
    _defer: bool = True,
    _known: GammaResult | None = None,
    _existence: Mapping[str, object] | None = None,
    _gppml_plan: GPPMLPlan | None = None,
    _power_preparation: _JointPowerPreparation | None = None,
    _power_opening: _JointPowerPilot | None = None,
) -> Result:
    """Fresh sample, actual current-point provider, authentic solver and handoff.

    ``stacklevel`` is the frame of the selected-root route's coverage warning.
    ``_refused_cancel`` is the cancelled block of a cancelled fit whose sample step
    (:func:`_cancelled_sample`) did not complete: the same walk is reported here, with
    its status, as the refusal of that fit.

    Owner's rulings R39, R54 and R55 (the pre-solve pipeline): the walk defers the
    family's existence analysis (:func:`~powermean.interface.sample._walk`); before
    the solve only the closure and the light screen (:func:`_light_screen`) run, and a
    flag of the screen runs the deferred analysis at once.  The fit is solved first; a
    certified solution is the proof that the estimate exists.  A solve that does not
    certify runs the deferred analysis (the solver calls it before a further attempt,
    so that a fit without an estimate stops early); when the analysis establishes the
    estimate the solver's own failure stands, and otherwise the walk without deferral
    runs again (``_defer=False``), reusing the analysis's record (``_known``), so that
    the refusal is today's.  ``_existence`` is the record of how existence was decided,
    reported in the provenance.
    """
    prep, controls = problem.retained_preparation, spec.fe_solver_options
    assert prep is not None
    assert controls is not None
    inner, request = controls.absorbed_options, controls.sample_request
    assert inner is not None
    omega = spec.estimator.mean.omega
    variance = None if omega == 0 else spec.estimator.variance
    if request is None:  # omitted by the call: the package's default request
        request = SampleRequest.default(
            omega, variance, problem.positive_only, default_diagnostic()
        )
    if controls.keep_singletons and not request.keep_singletons:  # R70
        request = replace(request, keep_singletons=True)
    if (
        request.omega != omega
        or request.variance != variance
        or request.positive_only != problem.positive_only
    ):
        raise SpecificationError(
            "specification.conflicting",
            {"first": "sample_request", "second": "current estimator/domain"},
        )
    light = controls.sample_analysis == "light"
    iols_geometry = None
    iols_started = 0.0
    if spec.solver == "iols" and omega != 0:
        from powermean.solve.iols.absorbed_fit import PreparedGeometry

        assert variance is not None
        iols_started = perf_counter()
        iols_geometry = PreparedGeometry.for_fit(
            omega, variance, sample_analysis=controls.sample_analysis, start=spec.start,
            options=spec.iols_options, factor_fe=True, weighted=False,
        )
    frame = prep.context.new_fit_frame()
    boundary_opening = (
        _power_opening is not None
        and _power_opening.moments.get("status") == VARIANCE_QUADRATIC_BOUNDARY
    )
    carried = None
    if (
        _power_preparation is not None
        and _power_preparation.execution is not None
        and _power_preparation.outcome.light_screened == light
    ):
        carried = _reuse_joint_power_sample(
            _power_preparation.outcome,
            request,
            _power_preparation.order,
            _power_preparation.execution,
        )
    shared_basis = None
    if carried is not None:
        assert _power_preparation is not None
        model, order_sample, execution = (
            frame._frame,
            _power_preparation.order,
            _power_preparation.execution,
        )
        outcome, snapshot = carried
        shared_basis = _power_preparation.basis
    elif _numeric_joint_sample is _NUMERIC_JOINT_SAMPLE:
        model, order_sample, outcome, snapshot, execution = _numeric_joint_sample(
            problem,
            prep,
            frame,
            request,
            omega,
            basis_native=_native_basis,
            defer_existence=_defer and (light or iols_geometry is None),
            known=_known,
            light_screens=light,
            power_origin=(
                _power_preparation
                if _power_opening is not None
                and (boundary_opening or _selected_root(spec) is not None)
                else None
            ),
            **({} if iols_geometry is None else {"iols_geometry": iols_geometry}),
        )
        if (
            _power_preparation is not None
            and execution is not None
            and execution is _power_preparation.execution
        ):
            shared_basis = _power_preparation.basis
    else:
        model, order_sample, outcome, snapshot, execution = _numeric_joint_sample(
            problem, prep, frame, request, omega
        )
    deferred = deferred_analysis(outcome)
    if boundary_opening and deferred is not None and shared_basis is not None:
        # Keep the live basis with the solve, rather than the retained sample evidence.
        deferred = replace(deferred, _basis=shared_basis)
    # R60 and R61: one switch for every estimator.  "light" (default): Stata's light
    # screens before the solve, no exact analysis; "exact": the exact analyses.
    asked = controls.sample_analysis == "exact"
    existence = _existence
    if type(execution) is NumericExecution and type(_native_basis) is ModuleType:
        object.__setattr__(execution, "_basis_native", _native_basis)
    if execution is not None:
        prep = execution.preparation
        model = frame._frame
    screen: Mapping[str, object] | None = None
    stage_failure: ConvergenceError | None = None
    iols_failure = None
    effects_only = (
        _gppml_plan is not None
        and outcome.sample is not None
        and outcome.status == "complete"
        and not outcome.sample.active_names
    )
    pilot_started = perf_counter() if effects_only else None
    try:
        if deferred is not None and asked:
            screen = _light_screen(deferred)
            if screen is not None:
                verdict = deferred.analyze()
                if verdict.kind == "refuses":
                    raise _Rerun(verdict, _existence_record(verdict, screen=screen))
        if (
            _gppml_plan is not None
            and outcome.sample is not None
            and outcome.status == "complete"
            and not effects_only
        ):
            basis = (
                None if execution is None else execution.prepare_basis(outcome.sample)
            )
            prepared = _JointPowerPreparation(order_sample, outcome, execution, basis)
            try:
                pilot = _joint_power_pilot(spec, outcome, basis, execution, _gppml_plan)
            except ConvergenceError as error:
                if spec.on_failure == "raise":
                    raise
                stage_failure = error
            else:
                return _joint_power_final(
                    problem, pilot, stacklevel, prepared, _gppml_plan, _native_basis,
                    _refused_cancel,
                )
        if (
            _power_opening is not None
            and outcome.sample is not None
            and outcome.sample is not _power_opening.candidate.sample
            and (
                _selected_root(spec) is not None
                or (
                    (boundary_opening or isinstance(spec.estimator.variance, NB2Variance))
                    and not _same_polish_sample(_power_opening.candidate.sample, outcome.sample)
                )
            )
        ):
            destination = "destination" if boundary_opening else "exterior"
            stage_failure = ConvergenceError(
                "convergence.not_converged",
                {"reason": f"G-PPML could not bind the pilot point to the {destination} sample"},
                status="pilot_handover_failed",
                last_state=outcome.ledger,
            )
            if spec.on_failure == "raise":
                raise stage_failure
        retained = audit = None
        initial: RetainedInference | RetainedHC | None = None
        cell_raw = cell_active = None
        linear_saturated = False
        linear_check = None
        status = outcome.status if stage_failure is None else stage_failure.status
        bbp = spec.bias_correction if spec.cancel is None else None
        correction: JointBias | WZBias | None = None
        if spec.bias_correction == "wz":
            correction = WZBias(None, None)
        elif bbp is not None:
            method: Literal["cell", "short_group"] = (
                "cell" if bbp == "cell" else "short_group"
            )
            correction = JointBias(bbp, method, spec.bias_group, None)
        if outcome.sample is not None and status == "complete":
            sample = outcome.sample
            if _slope_free_cancel is not None:
                assert sample.grouping is not None
                blocks = sample.grouping.blocks
                names = tuple(block.name for block in blocks)
                index, _ = _resolve_cancel_index(
                    names, tuple(block.n_levels for block in blocks), _slope_free_cancel,
                )
                warnings.warn(
                    CoverageWarning("coverage.cancel_effects_only", {"block": names[index]}),
                    stacklevel=stacklevel,
                )
            if bbp in ("auto", "cell", "short_group") and not sample.active_names:
                raise unsupported_bias("joint BBP requires an identified slope")
            _note_unconfirmed(unconfirmed_rows(outcome), stacklevel=stacklevel)
            _note_omitted(
                sample.data.column_names,
                sample.reasons,
                (model if model is not None else frame.frame).design,
                stacklevel=stacklevel,
            )
            dependence = bind_sample_metadata(prep, sample, weights=sample.data.weights)
            cell_codes = None
            matched = False
            bbp_sampling: CellSampling | BiasSampling | None
            if bbp == "cell":
                bbp_sampling, cell_codes = _bind_cell(spec, dependence)
                matched = use_cell_inference(spec, bbp_sampling)
            elif bbp in ("auto", "short_group"):
                bbp_sampling = joint_bias_sampling(bbp, spec.bias_group, dependence)
            else:
                bbp_sampling = None
            formula_intercept = (
                wz_formula_intercept(
                    (model if model is not None else frame.frame).design
                )
                if spec.bias_correction == "wz"
                or (
                    isinstance(spec.fe_vcov, ClusterRequest)
                    and spec.fe_vcov.adjustment == "wz"
                )
                else None
            )
            spec, coefficient_controls, coefficient_cluster = _joint_bias_setup(
                spec,
                sample,
                (model if model is not None else frame.frame).parts.fixed_effects,
                formula_intercept=formula_intercept,
            )
            cov = None
            # WZ setup has already resolved its own request. Explicit requests
            # retain their provenance and never enter ordinary default selection.
            if not spec.explicit_vcov and spec.fe_vcov == "robust":
                pair = _ordinary_pair(
                    sample,
                    (model if model is not None else frame.frame).parts.fixed_effects,
                )
                if pair is not None:
                    spec = replace(spec, fe_vcov=ClusterRequest((pair.name,)))
                    cov = CovarianceRequest(
                        kind="cluster",
                        name=pair.name,
                        codes=pair.codes,
                        positions=sample.positions,
                        convention=(
                            "stata" if isinstance(spec.ssc, Omitted) else spec.ssc
                        ),
                        bread=spec.bread,
                        ssc=spec.ssc,
                    )
            if cov is None:
                cov = _joint_covariance_request(spec, sample, dependence, cell_codes)
            if omega == 0:
                # Log-OLS: plain absorption, no exact basis and no certificate
                # (owner's ruling 52); its covariance is formed with the fit.
                prepared_hc = linear_request(sample, cov)
                _mapped_start(
                    spec,
                    sample.active_names,
                    np.empty(0) if sample.design is None else sample.design.scale,
                )
                retained, initial, status, linear_saturated, linear_check = linear_absorbed_fit(
                    sample,
                    outcome,
                    inner,
                    spec.options,
                    prepared_hc,
                    preparation=prep,
                    dependence=dependence,
                    estimator=spec.estimator,
                    request=cov,
                    keep_influence=spec.keep_influence,
                    certification=spec.certification,
                )
            elif iols_geometry is not None:
                from powermean.interface.fe_iols import fit_owned_iols

                scale, prepared_basis = _joint_scale(
                    spec, sample, cov,
                    (model if model is not None else frame.frame).parts.fixed_effects,
                    execution=execution,
                )
                assert prepared_basis is not None
                mapped = _mapped_start(
                    spec, sample.active_names,
                    np.empty(0) if sample.design is None else sample.design.scale,
                )
                target = _selected_root(spec)
                if target is not None:
                    coverage_warning(
                        sample, target, certification=spec.certification, stacklevel=stacklevel,
                    )
                try:
                    retained = fit_owned_iols(
                        spec, outcome, snapshot, dependence, request, iols_geometry,
                        scale, prepared_basis, start=mapped, before=iols_started,
                    )
                except (ArithmeticError, np.linalg.LinAlgError) as error:
                    status, iols_failure = "solver_error", str(error)
                else:
                    assert retained.convergence is not None
                    status = retained.convergence.status
                    if retained.accepted and not retained.empty:
                        initial = (
                            initial_hc_from_envelope(retained.envelope)
                            if cov.kind == "hc" else
                            initial_inference_from_envelope(retained.envelope)
                        )
                if deferred is not None:
                    existence = _after_solve(
                        deferred, retained is not None and retained.accepted, status,
                        screen, asked=asked, certified=False,
                    )
            else:
                scale, prepared_basis = _joint_scale(
                    spec,
                    sample,
                    cov,
                    (model if model is not None else frame.frame).parts.fixed_effects,
                    formula_intercept=formula_intercept,
                    execution=execution,
                    shared_basis=shared_basis,
                    identified=(
                        None
                        if coefficient_controls is None
                        else coefficient_controls.identified
                    ),
                )
                mapped = _mapped_start(
                    spec,
                    sample.active_names,
                    np.empty(0) if sample.design is None else sample.design.scale,
                )
                target = _selected_root(spec)
                if target is not None:
                    coverage_warning(
                        sample, target,
                        certification=spec.certification, stacklevel=stacklevel,
                    )
                audit = _joint_audit(
                    spec,
                    sample,
                    outcome,
                    scale,
                    mapped,
                    numeric=None if execution is None else execution.numeric,
                    prepared_basis=prepared_basis,
                    execution=execution,
                    power_opening=_power_opening,
                    existence=(
                        _decision(deferred, asked)
                        if deferred is not None
                        else _light_decision
                        if light
                        else None
                    ),
                )
                if coefficient_controls is not None and coefficient_cluster is not None:
                    correction = apply_joint_wz_bias(
                        audit.certificate
                        if audit.convergence is None
                        else audit.convergence,
                        coefficient_controls,
                        coefficient_cluster,
                        shared=(
                            None
                            if scale._wz_information is None
                            else scale._wz_information.take()
                        ),
                    )
                retained = retain_absorbed_fit(
                    audit,
                    preparation=prep,
                    outcome=outcome,
                    dependence=dependence,
                    estimator=spec.estimator,
                    request=cov,
                    keep_influence=spec.keep_influence,
                )
                status = (
                    ("verified" if retained.level == "strict" else "verified_secondary")
                    if retained.accepted
                    else audit.history.reason
                )
                if retained.convergence is not None:
                    status = retained.convergence.status
                if deferred is not None:
                    existence = _after_solve(
                        deferred,
                        retained.accepted,
                        status,
                        screen,
                        asked=asked,
                        certified=spec.certification == "full",
                    )
                if retained.accepted and not retained.empty:
                    if cov.kind == "hc":
                        initial = initial_hc_from_envelope(retained.envelope)
                    else:
                        initial = initial_inference_from_envelope(retained.envelope)
                if bbp_sampling is not None:
                    correction = apply_joint_bias(
                        audit.certificate
                        if audit.convergence is None
                        else audit.convergence,
                        bbp_sampling,
                        rcond_min=spec.options.rcond_min,
                        max_dense_bytes=controls.max_dense_bytes,
                    )
                    if correction.error is not None:
                        status = "solver_error"
                    elif (
                        isinstance(bbp_sampling, CellSampling)
                        and correction.cell_covariance is not None
                    ):
                        assert initial is not None
                        assert sample.order_scale is not None
                        envelope = retained.envelope
                        cell_raw, cell_active = retain_cell_inference(
                            correction.cell_covariance,
                            bbp_sampling,
                            sample.order_scale,
                            initial,
                            spec,
                            matched=matched,
                            counts=lambda request: retained_convention(envelope, request),
                        )
        estimator = replace(
            spec.estimator,
            fixed_effects=FixedEffectFormulation(
                tuple(
                    "^".join(term)
                    for term in (
                        model if model is not None else frame.frame
                    ).parts.fixed_effects
                ),
                *(() if _refused_cancel is None else (_refused_cancel,)),
            ),
        )
        view = FEView(
            estimator,
            order_sample,
            frame.labels,
            frame.columns,
            frame.subset_missing,
            (model if model is not None else frame.frame).parts,
            (model if model is not None else frame.frame).design,
            problem.offset_design,
            spec.options,
            (spec.fe_vcov, spec.ssc, spec.bread),
            spec.start,
            announce_defaults=_announce_defaults(problem, spec),
        )
        gppml_covariance: GPPMLCovariance | None = None
        if (
            status in ("converged", "verified", "verified_secondary")
            and initial is not None and audit is not None
            and _power_opening is not None and _power_opening._covariance is not None
        ):
            from powermean.inference.gppml_covariance import (  # noqa: PLC0415
                GPPMLCovarianceUnavailable,
                joint_gppml_covariance,
            )

            covariance_request, variance_pilot = _power_opening._covariance
            try:
                if cell_active is not None:
                    raise ValueError("the matched cell covariance is outside the scope")
                adjustment = joint_gppml_covariance(variance_pilot, audit)
                covariance_request.result = adjustment
                if not isinstance(adjustment, GPPMLCovarianceUnavailable):
                    gppml_covariance = adjustment
            except (
                ArithmeticError, ValueError, MemoryError, RuntimeError,
                np.linalg.LinAlgError,
            ) as error:
                covariance_request.result = GPPMLCovarianceUnavailable(str(error))
        state = AbsorbedState(
            retained,
            initial,
            snapshot,
            None,
            status,
            inner,
            "linear" if omega == 0 else "iols" if iols_geometry is not None else inner.absorbed,
            controls.max_dense_bytes,
            correction,
            None if iols_geometry is not None or _selected_root(spec) is None else OPERATION,
            None if iols_geometry is not None or _selected_root(spec) is None else controls.root_options,
            saturated=linear_saturated,
            existence=existence,
            sample_analysis=None
            if omega == 0
            else analysis_record(controls.sample_analysis, outcome),
            certification=spec.certification,
            linear_check=linear_check,
            cell_raw=cell_raw,
            cell_active=cell_active,
            iols_options=spec.iols_options,
            solver_failure=iols_failure,
            gppml_covariance=gppml_covariance,
        )
        result = Result(AbsorbedResultBackend(view, state))
        if stage_failure is not None and stage_failure.status in VARIANCE_FAILURES:
            assert isinstance(stage_failure.last_state, Mapping)
            result._record_gppml(stage_failure.last_state)
        elif _gppml_plan is not None and effects_only and result.success:
            assert audit is not None and pilot_started is not None
            result._record_gppml(
                {
                    "family": _gppml_plan.family,
                    "pilot_tau": spec.estimator.variance.tau,
                    "pilot_rows": result.sample.count,
                    "pilot_effective_n": result.sample.count,
                    "pilot_iterations": audit.history.candidate.iterations,
                    "pilot_status": audit.history.reason,
                    "pilot_seconds": perf_counter() - pilot_started,
                    **_gppml_plan.parameter(None),
                    "scale": None,
                    "variance_status": VARIANCE_UNIDENTIFIED,
                    "variance_steps": 0,
                    "variance_converged": False,
                }
            )
        elif _gppml_plan is not None:
            result._record_gppml(
                {
                    "family": _gppml_plan.family,
                    "pilot_tau": spec.estimator.variance.tau,
                    "pilot_status": status,
                    **_gppml_plan.parameter(None),
                    "variance_converged": False,
                }
            )
        return _with_zero_row_warning(audit, result, stacklevel=stacklevel)
    except _Rerun as again:
        rerun = again
    finally:
        if execution is not None:
            execution.release()
    return _joint(
        problem,
        spec,
        stacklevel,
        _native_basis=_native_basis,
        _refused_cancel=_refused_cancel,
        _slope_free_cancel=_slope_free_cancel,
        _defer=False,
        _known=rerun.verdict.result,
        _existence=rerun.record,
        _gppml_plan=_gppml_plan,
        _power_opening=_power_opening,
    )


class _Rerun(Exception):  # noqa: N818 - a control signal, not an error
    """The deferred analysis ends this sample: the walk without deferral runs again."""

    def __init__(self, verdict: DeferredVerdict, record: Mapping[str, object]) -> None:
        super().__init__(verdict.reason)
        self.verdict = verdict
        self.record = record


def _light_screen(deferred: DeferredAnalysis) -> Mapping[str, object] | None:
    """The light pre-solve screen of a deferred sample: what it flags, or ``None``.

    Owner's rulings R39, R44 and R55: O(n) work of the weight of Stata's default stage,
    no program, no exact arithmetic.  A detector, never the authority for a row: a flag
    runs the family's exact analysis before the solve, which alone decides.
    """
    return light_screen(deferred)


def _existence_record(
    verdict: DeferredVerdict,
    *,
    screen: Mapping[str, object] | None = None,
    solve: str | None = None,
) -> Mapping[str, object]:
    """How the existence of the estimate was decided, for the provenance (R39)."""
    found: dict[str, object] = {
        "order": "solve_first" if screen is None else "screen_flagged",
        "analysis": verdict.reason,
        "analysis_verdict": verdict.kind,
        "analysis_seconds": verdict.seconds,
    }
    if screen is not None:
        found["screen"] = dict(screen)
    if solve is not None:
        found["solve"] = solve
    if verdict.kind == "exists":
        found["established_by"] = verdict.reason
    return found


# The message of a fit whose solve did not certify and whose existence analysis was
# not requested (owner's ruling R61): the analysis is opt-in.
NOT_REQUESTED = (
    "the solve did not certify; the exact sample analysis was not run (opt-in: "
    'sample_analysis="exact")'
)


def _decision(deferred: DeferredAnalysis, asked: bool) -> newton_profiled.Existence:
    """The existence decision the solver asks on a deferred sample (R39, R61).

    Requested: the deferred analysis, run once; the solve goes on only where it
    establishes the estimate.  By default (not requested) no analysis runs and no
    heuristic stops the solve: :func:`_light_decision`.
    """
    if asked:
        return lambda _where: deferred.analyze().kind == "exists"
    return _light_decision


def _light_decision(where: str) -> bool:
    """The default decision of every light fit (owner's rulings R60, R61).

    The solve goes on everywhere, except that an alarm does not call its trigger,
    whose walk runs an exact analysis: a zero-row alarm is polished or resumed
    within the budgets as a false alarm, and only the certificate decides.
    """
    return where != "alarm"


def _after_solve(
    deferred: DeferredAnalysis,
    accepted: bool,
    status: str,
    screen: Mapping[str, object] | None,
    *,
    asked: bool,
    certified: bool = True,
) -> Mapping[str, object]:
    """The existence record after the solve of a deferred sample (R39, R61).

    A certified solution is the proof that the estimate exists.  Otherwise, when
    the analysis was requested, it runs (once: the solver may have run it already);
    when it establishes the estimate, the solver's failure stands; otherwise
    ``_Rerun``.  Not requested, the solver's failure stands with a record that says
    so and names the opt-in.
    """
    found = vars(deferred).get("_verdict")
    if accepted:
        record: dict[str, object] = {
            "order": "solve_first" if screen is None else "screen_flagged",
        }
        if certified:
            record["established_by"] = "certified_solution"
        else:
            record.update(solve=status, full_certification="not_requested")
        if screen is not None:
            record["screen"] = dict(screen)
        if found is not None:
            verdict = cast("DeferredVerdict", found)
            record.update(
                analysis=verdict.reason,
                analysis_verdict=verdict.kind,
                analysis_seconds=verdict.seconds,
            )
            if not certified and verdict.kind == "exists":
                record["established_by"] = verdict.reason
        return record
    if not certified and status == "equation_check_failed":
        return {
            "order": "solve_first",
            "analysis": "not_run_after_failed_equation_replay",
            "solve": status,
        }
    if not asked:
        return {
            "order": "solve_first",
            "analysis": "not_requested",
            "solve": status,
            "message": NOT_REQUESTED,
        }
    verdict = deferred.analyze()
    record = dict(_existence_record(verdict, screen=screen, solve=status))
    if verdict.kind != "exists":
        raise _Rerun(verdict, record)
    return record


def _joint_bias_setup(
    spec: Specification,
    sample: FESample,
    terms: tuple[tuple[str, ...], ...],
    *,
    formula_intercept: int | None = None,
) -> tuple[Specification, WZControls | None, ClusterCodes | None]:
    """Resolve D25 before covariance assessment and reserve the added whole call.

    The saved optional byte choice and existing finite D13 tier mapping supply
    LIMITS only. A fresh shared-plus-coefficient plan is compared against them;
    covariance's prior reservations/successes supply no coefficient allowance.
    This retains the private numeric-buffer/array-work scope, not an OS/RSS,
    cumulative-fit-work guarantee or a public numeric-default adoption.
    """
    if spec.bias_correction != "wz":
        return spec, None, None
    if sample.grouping is None or sample.design is None:
        raise coefficient_unavailable(
            "current original WZ grouping and slopes required"
        )
    controls = spec.fe_solver_options
    assert controls is not None
    assert controls.absorbed_options is not None
    source = WZSource(
        terms,
        sample.grouping,
        sample.data.row_labels,
        formula_intercept=formula_intercept,
    )
    bounds = joint_bounds(controls.max_dense_bytes)
    selected = (
        spec.fe_vcov.dimensions[0]
        if spec.explicit_vcov
        and isinstance(spec.fe_vcov, ClusterRequest)
        and len(spec.fe_vcov.dimensions) == 1
        else None
    )
    pair_name = wz_pair_name(
        source, sample.design.matrix.shape, bounds, selected=selected
    )
    if not isinstance(spec.fe_vcov, HCRequest):
        # A named HC request stays the fit's covariance request: the joint fit's
        # named HC covariance at the uncorrected root (rulings 55 and 63); the
        # correction keeps the pair as its unit.
        spec = replace(
            spec,
            fe_vcov=wz_coefficient_vcov(
                spec.fe_vcov, explicit=spec.explicit_vcov, pair_name=pair_name
            ),
            explicit_vcov=True,
        )
    _initial_domain(spec)
    cluster = ClusterCodes(
        pair_name, next(b.codes for b in sample.grouping.blocks if b.name == pair_name)
    )
    panel = layout(
        source,
        pair_name,
        sample.design.matrix.shape,
        bounds,
        workspace=coefficient_workspace,
    )
    # The exact coordinates depend on the fixed codes only: form them once
    # here, carried by value and digest-checked at every later evaluation.
    coefficient = WZControls(
        source,
        controls.absorbed_options,
        spec.options,
        bounds,
        identify(panel, bounds).held,
    )
    return spec, coefficient, cluster


def _cancelled_bias_setup(
    spec: Specification,
    source: WZSource | None,
    selected_name: str,
    shape: tuple[int, int],
    *,
    conditioned: bool,
) -> tuple[Specification, WZControls | None]:
    """Use cancellation's saved finite inference limits for a fresh coefficient plan."""
    if spec.bias_correction != "wz":
        return spec, None
    if conditioned:
        raise coefficient_unavailable("unconditioned PPML required")
    assert source is not None
    controls = spec.fe_solver_options
    assert controls is not None
    assert controls.cancelled_controls is not None
    assert controls.absorbed_options is not None
    bounds = controls.cancelled_controls.inference
    pair_name = wz_pair_name(source, shape, bounds, selected=selected_name)
    if selected_name != pair_name:
        raise coefficient_unavailable(
            "WZ coefficients require genuine cancellation of the pair role"
        )
    spec = replace(
        spec,
        fe_vcov=wz_coefficient_vcov(
            spec.fe_vcov, explicit=spec.explicit_vcov, pair_name=pair_name
        ),
        explicit_vcov=True,
    )
    _initial_domain(spec)
    coefficient = WZControls(source, controls.absorbed_options, spec.options, bounds)
    layout(
        source,
        pair_name,
        shape,
        bounds,
        workspace=coefficient_workspace,
    )
    return spec, coefficient


def _joint_scale(
    spec: Specification,
    sample: FESample,
    request: CovarianceRequest,
    terms: tuple[tuple[str, ...], ...],
    *,
    execution: NumericExecution | None = None,
    identified: tuple[str, bytes] | None = None,
    formula_intercept: int | None = None,
    shared_basis: CertificateBasis | None = None,
) -> tuple[AbsorbedScale, CertificateBasis | None]:
    """Bind the same covariance and one actual operation's structural preparation.

    ``identified`` is the same fit's exact WZ coordinates from the coefficient
    setup, reused only for the identical structure digest.
    """
    if not isinstance(spec.fe_vcov, ClusterRequest) or spec.fe_vcov.adjustment != "wz":
        if execution is not None and spec.estimator.mean.omega != 0:
            producer = execution.prepare_basis
            prepare_count: (
                Callable[[CertificateBasis, list[IntegerArray]], AbsorbedCount | None]
                | None
            ) = None
            try:

                def count_from_basis(
                    basis: CertificateBasis,
                    clusters: list[IntegerArray],
                ) -> AbsorbedCount | None:
                    return _owned_convention_count(basis, clusters, producer)

                prepare_count = count_from_basis
            except MemoryError:
                pass  # Optional composition, before preflight work.

            root = spec.solver == "newton" and _selected_root(spec) is not None
            # A root fit audits the basis it holds: the audit takes the producer's
            # own pass of the same rows (PERFB item 2).
            with producer_replay() if root else nullcontext():
                preflight, basis = _preflight_numeric(
                    sample,
                    request,
                    producer if shared_basis is None else lambda _: shared_basis,
                    prepare_count,
                )
                if root:
                    # The root solve reads the sample's owned construction: hold
                    # this producer's basis there once it validates (PERFA item 1).
                    hold_prepared(sample, basis)
        elif spec.solver == "iols":
            preflight, basis = _preflight_numeric(sample, request, owned_basis)
        else:
            preflight, basis = preflight_absorbed_scale(sample, request), None
        return AbsorbedScale(request, preflight), basis
    ppml(sample.omega, spec.estimator.variance, weights=sample.data.weights is not None)
    grouping = sample.grouping
    if grouping is None:
        raise wz_unavailable("the current original FE grouping is unavailable")
    controls = spec.fe_solver_options
    assert controls is not None
    assert controls.absorbed_options is not None
    wz = WZControls(
        WZSource(
            terms,
            grouping,
            sample.data.row_labels,
            formula_intercept=formula_intercept,
        ),
        controls.absorbed_options,
        spec.options,
        joint_bounds(controls.max_dense_bytes),
    )
    if sample.design is None or request.name is None:
        raise wz_unavailable("current original slopes and exact pair source required")
    panel = layout(wz.source, request.name, sample.design.matrix.shape, wz.bounds)
    wz = replace(wz, identified=identify(panel, wz.bounds, identified).held)
    basis = None if execution is None else execution.prepare_basis(sample)
    return AbsorbedScale(
        request,
        wz=wz,
        _wz_information=(_WZInformation() if spec.bias_correction == "wz" else None),
    ), basis


def _cancelled_blocks(
    grouping: Grouping, positions: IndexArray
) -> tuple[NamedFEBlock, ...]:
    """Preserve each original FE level, including an interaction tuple, as a scalar."""
    # The owned builder uses the source's blocks and a view of its row vector.
    if (
        type(grouping) is Derived
        and _owned_fixed is _sample_fe._owned_fixed
        and _sample_fe._fixed_original()
        and _owned_source_original()
        and type(grouping.source) is Source
        and grouping.blocks is grouping.source.blocks
        and type(positions) is np.ndarray
        and positions.dtype == np.intp
        and type(grouping.positions) is np.ndarray
        and grouping.positions.dtype == np.intp
        and grouping.positions.base is grouping.source.rows
        and np.array_equal(grouping.positions, positions)
    ):
        native = []
        for block in grouping.blocks:
            labels = _cancelled_label_partition(block, positions.size)
            if labels is None:
                break
            native.append(NamedFEBlock(block.name, labels))
        else:
            return tuple(native)
    return tuple(
        NamedFEBlock(b.name, _object_array(b.levels)[b.codes]) for b in grouping.blocks
    )


def _cancelled_wz_controls(
    request: InferenceRequest | None,
    selected_name: str,
    source: WZSource | None,
    spec: Specification,
) -> WZControls | None:
    """Bind an explicit WZ source without doing WZ numerical work before fit timing."""
    if request is None or request.adjustment != "wz":
        return None
    assert source is not None
    if request.clusters[0].name != selected_name:
        raise wz_unavailable("cancel must name the exact requested pair source")
    controls = spec.fe_solver_options
    assert controls is not None
    assert controls.cancelled_controls is not None
    assert controls.absorbed_options is not None
    return WZControls(
        source,
        controls.absorbed_options,
        spec.options,
        controls.cancelled_controls.inference,
    )


def _cancelled_dimension(spec: Specification) -> FEVcovRequest:
    """Return the requested covariance; an explicit ``ssc`` alone keeps the groups."""
    if spec.explicit_vcov:
        return spec.fe_vcov
    return "cluster_cancelled"


def _cancelled_sample(
    problem: PreparedProblem,
    spec: Specification,
    frame: PreparedFrame,
    full: OrderSample,
    *,
    warn: bool = True,
) -> (
    tuple[
        OrderSample,
        RetainedOutcomeSnapshot | ClosedRows | None,
        CollinearityInvocation | None,
        str,
    ]
    | str
):
    """The joint route's sample step for a cancelled fit (R70: with or without zeros).

    Owner's ruling 70: with zeros in the outcome every route drops the separated
    observations and the singletons that joint absorbed estimation drops
    (``ppmlhdfe``), then fits what remains.  The walk is the joint route's own
    (:func:`_numeric_joint_sample`, every block estimated, the request of the joint
    default), so that the rows and the refusals are the same.  Returns the status of
    a walk that did not complete; else the order sample to fit, ``full`` itself when
    the walk removed nothing, with the walk's retained outcome when it removed rows.
    By default (``sample_analysis="light"``, R60, R61, R68) the walk is the joint
    route's light sequence at every power: the closure, the graph check and Stata's
    screens, which remove rows; no exact analysis runs.  At ``tau = 2`` the joint
    walk would then test the joint estimating equation for a recession direction;
    that verdict is a property of the joint equation, not of the cancelled one (the
    two estimators differ away from ``tau = 1``), so it is deferred and never run
    here: the cancelled fit's own certificate decides.  With
    ``sample_analysis="exact"`` the walk away from ``tau = 2`` is the exact M1.7
    analysis, and at ``tau = 2`` steps 5 and 6 run alone and keep their rows (their
    ledger is the accounting), as before.  The last element is the walk's
    collinearity analysis of the rows to fit, which the cancelled fit uses when it
    is that of its own problem; none when only the closure ran.
    """
    prep, controls = problem.retained_preparation, spec.fe_solver_options
    assert prep is not None
    assert controls is not None
    omega = spec.estimator.mean.omega
    request = controls.sample_request
    if request is None:
        request = SampleRequest.default(
            omega,
            spec.estimator.variance,
            problem.positive_only,
            default_diagnostic(),
        )
    if controls.keep_singletons and not request.keep_singletons:  # R70
        request = replace(request, keep_singletons=True)
    snapshot: RetainedOutcomeSnapshot | None = None
    invocation: CollinearityInvocation | None = None
    # R70: without a zero outcome the cancelled route still runs the closure
    # (singletons of every block, the cancelled one included), as joint fits do.
    zeros = bool((full.data.y == 0).any())
    # R60, R61, R68 (PRESOLVE-2C, D3): by default the joint walk's light sequence
    # (closure, graph check, Stata's screens) at every power, tau = 2 included, with
    # the joint equation's recession analysis deferred and never run here; the
    # exact M1.7 analysis (tau != 2) only with sample_analysis="exact".
    light = controls.sample_analysis == "light"
    closure_only = not zeros or (request.recession is not None and not light)
    presolve = controls.sample_analysis
    if closure_only:
        # tau = 2 with sample_analysis="exact": only steps 5 and 6 remove rows, and
        # the joint equation's recession analysis is not run for a cancelled fit.
        first = start(frame, request)
        ledger = close(
            first.fixed,
            first.ledger,
            first.outcome,
            keep_singletons=request.keep_singletons,
        ).ledger
        if not ledger.count:
            return "not_identified"
        kept = ledger.positions
    else:
        _, _, outcome, snapshot, execution = (
            _numeric_joint_sample(
                problem,
                prep,
                frame,
                request,
                omega,
                defer_existence=request.recession is not None,
                light_screens=light,
            )
            if _numeric_joint_sample is _NUMERIC_JOINT_SAMPLE
            else _numeric_joint_sample(problem, prep, frame, request, omega)
        )
        if execution is not None:
            execution.release()
        if outcome.sample is None or outcome.status != "complete":
            return outcome.status
        kept = outcome.sample.positions
        invocation = outcome.collinearity
        presolve = analysis_record(controls.sample_analysis, outcome)
        if warn:
            _note_unconfirmed(unconfirmed_rows(outcome), stacklevel=5)
    if np.array_equal(kept, full.positions):
        return full, None, invocation, presolve
    base = _isolated_sample_base(frame.base)
    mask = np.zeros(base.nobs, dtype=np.bool_)
    mask[kept] = True
    codes = np.array(base.codes, dtype=np.int8, copy=True)
    codes[base.complete & ~mask] = SUBSET
    base = replace(
        base, complete=_flags(base.complete & mask), codes=frozen_codes(codes)
    )
    fitted = base.for_order(omega, positive_only=problem.positive_only)
    if closure_only:
        return fitted, ClosedRows(ledger, fitted), None, presolve
    return fitted, snapshot, invocation, presolve


def _note_unconfirmed(rows: int, *, stacklevel: int) -> None:
    """One ``coverage.separation_unconfirmed`` note (R85), when rows were removed.

    The light screens flagged ``rows`` zero-outcome rows that the bounded exact
    separation analysis did not confirm; they were removed, as Stata removes them.
    """
    if rows:
        warnings.warn(
            CoverageWarning("coverage.separation_unconfirmed", {"rows": rows}),
            stacklevel=stacklevel,
        )


def _note_omitted(
    names: tuple[str, ...],
    reasons: Iterable[str | None],
    design: Design,
    *,
    stacklevel: int,
) -> None:
    """One ``coverage.collinear_omitted`` note per omitted regressor, ``stacklevel`` up.

    Owner's ruling 65: ``fixest`` and ``ppmlhdfe`` name every regressor they omit
    because of collinearity; the note is issued once per fit, before the solve, on
    both routes, exactly and nearly collinear columns alike.  The formula's intercept,
    which the fixed effects absorb, is not named: ``fixest`` and ``pyfixest`` remove
    it without a message.
    """
    intercept = wz_formula_intercept(design)
    for j, (name, reason) in enumerate(zip(names, reasons, strict=True)):
        if reason is not None and j != intercept:
            warnings.warn(
                CoverageWarning("coverage.collinear_omitted", {"name": name}),
                stacklevel=stacklevel,
            )


# A cancelled block of few, large groups (issue #52): fewer groups than this and
# more rows per group on average than ``FEW_GROUPS_SIZE`` is noted, not refused.
FEW_GROUPS = 30
FEW_GROUPS_SIZE = 100


def _note_few_groups(
    selected: CancelledSelection, structure: CancelStructure, *, stacklevel: int
) -> None:
    """One ``coverage.few_cancelled_groups`` note for a block of few, large groups.

    Owner's ruling of 27 November 2026 (issue #52): "warn and don't make it fast,
    it's not designed for that".  BBP's Proposition 7 lets the number of cancelled
    groups grow with bounded group sizes.  The note is issued for a certified
    cancelled fit whose cancelled block has fewer than ``FEW_GROUPS`` groups and
    more than ``FEW_GROUPS_SIZE`` rows per group on average on the fitted sample,
    so that no short-group cancellation (many groups, or groups of a few periods)
    meets it.  A request that is refused raises its refusal without it, and a
    request answered by the joint fit (no retained slope) is not a cancelled fit.
    It names the retained block with the most levels as the alternative; the
    computation is unchanged.
    """
    groups, rows = structure.n_groups, structure.n_rows
    if groups >= FEW_GROUPS or rows <= FEW_GROUPS_SIZE * groups:
        return
    retained = sorted(
        zip(structure.block_sizes, selected.retained_names, strict=True),
        key=lambda item: -item[0],
    )
    alternative = (
        f"cancelling {retained[0][1]!r} instead"
        if retained
        else "estimating this block jointly (omit cancel)"
    )
    warnings.warn(
        CoverageWarning(
            "coverage.few_cancelled_groups",
            {
                "block": selected.cancelled_name,
                "groups": groups,
                "size": f"{rows / groups:.0f}",
                "alternative": alternative,
            },
        ),
        stacklevel=stacklevel,
    )


# The causes of a refused cancelled geometry that are properties of the data: kept
# regressors too ill conditioned for the route's Gram-based coordinates at their
# resolution (original-space reconstruction, null space and aliases; the fresh
# spectral rank, the rank and reasons of the slopes; near constancy within the
# cancelled block; the left inverse of the maps; unresolved spectral gaps inside the
# admission).  They end the fit ``singular_system``.  Every other cause is raised:
# the bindings of the fit's own rows, labels and columns, the exact incidence
# (``FE_quotient_rank``), missing evidence, a budget, and a built-in error inside the
# admission (``ValueError``, ``TypeError``, ``FloatingPointError``, ``LinAlgError``).
_CONDITIONING_CAUSES = (
    "original_reconstruction",
    "original_null",
    "slope_alias",
    "fresh_rank",
    "slope_rank",
    "slope_reasons",
    "raw_constancy",
    "left_inverse",
    "GeometryRankError",
)


def _cancelled_refused(
    problem: PreparedProblem,
    stated: Specification,
    frame: PreparedFrame,
    model: ModelFrame | None,
    *,
    sample: OrderSample,
    selected: CancelledSelection,
    walked: tuple[OrderSample, object] | None,
    status: str,
) -> Result:
    """A cancelled fit that ends with ``status`` before its solve, without estimates.

    ``collinearity_unresolved`` or ``collinearity_refused``: the shared analysis did
    not complete, the statuses of the joint route's sample step.  ``singular_system``:
    the analysis kept regressors that the route's coordinates, built on Gram matrices,
    cannot represent at their resolution (an ill-conditioned identified Gram, whose
    maps fail the original-space checks).  The result carries no coefficient;
    ``on_failure="raise"`` raises it as any status that is not certified.  ``stated``
    is the specification as called (a named HC request is set aside only for a
    solve).
    """
    spec = stated
    controls = spec.fe_solver_options
    assert controls is not None
    inner = controls.absorbed_options
    assert inner is not None
    parts = model if model is not None else frame.frame
    unsolved = (
        walked[1]
        if walked is not None and isinstance(walked[1], RetainedOutcomeSnapshot)
        else None
    )
    estimator = replace(
        spec.estimator,
        fixed_effects=FixedEffectFormulation(
            selected.block_order, selected.cancelled_name
        ),
    )
    view = FEView(
        estimator,
        sample,
        frame.labels,
        frame.columns,
        frame.subset_missing,
        parts.parts,
        parts.design,
        problem.offset_design,
        spec.options,
        (stated.fe_vcov, stated.ssc, stated.bread),
        spec.start,
        announce_defaults=_announce_defaults(problem, stated),
    )
    state = AbsorbedState(
        None,
        None,
        unsolved,
        None,
        status,
        inner,
        inner.absorbed,
        controls.max_dense_bytes,
        sample_analysis=controls.sample_analysis,
        certification=spec.certification,
    )
    return Result(AbsorbedResultBackend(view, state))


def _without_near_collinear(
    matrix: FloatArray,
    scale: FloatArray,
    names: tuple[str, ...],
    positions: IntegerArray,
    grouping: Grouping,
    controls: DiagnosticControls,
    *,
    mode: str,
    invocation: CollinearityInvocation | None = None,
) -> tuple[FloatArray, CollinearityAnalysis]:
    """The slopes of a cancelled fit, with relative-policy omissions represented.

    ``matrix`` holds the sample's scaled columns and ``scale`` their powers of two:
    the shared analysis binds the original columns, as on the joint route, then
    evaluates ruling 92 in normalized coordinates.

    Owner's ruling 92: a relative-policy omission is dropped by name on the
    cancelled route as on the joint route.  The within-design
    analysis of the joint route decides, once per fit: the admission of the slopes
    checks the geometry against this analysis (returned with the columns) and does
    not run it again.  A column that it omits by the pivot rule alone (near, not
    exact, dependence) is replaced here by a copy of the first kept column when that
    column comes before it, else by zeros, so that the cancelled geometry, which keeps
    the earlier of two equal columns, omits it by its own exact rules and reports it
    by name.  A relative FE omission is represented by zeros, with no slope alias
    or exact FE-span assertion.  The values of an omitted column enter no estimate.
    An analysis that
    does not complete changes nothing.  ``invocation``, the analysis of the sample
    step's walk with zero outcomes, is used when it analyzed this problem with these
    controls and mode; else the analysis runs here.
    """
    problem = CollinearityProblem(
        matrix * scale, names, cast("IndexArray", positions), grouping
    )
    if (
        invocation is not None
        and invocation.controls == controls
        and invocation.mode == mode
        and same_problem(invocation.problem, problem)
    ):
        analysis = invocation.analysis
    else:
        analysis = analyze_collinearity(problem, controls, mode=mode, near=True)
    if analysis.reasons is None or analysis.kept is None:
        return matrix, analysis
    near = near_omitted(analysis)
    if not near:
        return matrix, analysis
    replaced = np.array(matrix, dtype=np.float64, copy=True)
    first = int(analysis.kept[0]) if analysis.kept.size else len(names)
    for j in near:
        replaced[:, j] = (
            matrix[:, first] if analysis.reasons[j] == COLLINEAR and first < j else 0.0
        )
    return replaced, analysis


def _without_cancelled_constant(
    selected: CancelledSelection, analysis: CollinearityAnalysis, codes: IndexArray
) -> CancelledSelection:
    """The selection, an absorbed column constant within the cancelled block zeros.

    A column that the shared analysis absorbs and that is exactly constant within the
    levels of the cancelled block has a centered column of zero in exact arithmetic;
    its rounding residue would fail the geometry's original-space reconstruction.  As
    zeros, the geometry omits it as constant, as the analysis decided.
    """
    slopes = selected.inputs.slopes
    matrix = np.asarray(slopes.raw_slopes)
    found = [
        j
        for j, reason in enumerate(analysis.reasons or ())
        if reason == ABSORBED
        and np.any(matrix[:, j] != 0)
        and _within_levels(matrix[:, j], codes)
    ]
    if not found:
        return selected
    replaced = np.array(matrix, dtype=np.float64, copy=True)
    replaced[:, found] = 0.0
    inputs = selected.inputs._replace(slopes=slopes._replace(raw_slopes=replaced))
    return replace(selected, inputs=inputs)


def _without_named_hc(
    spec: Specification,
) -> tuple[Specification, HCInferenceRequest | None]:
    """The specification the solve reads, and the named HC request set aside.

    A named HC request does not enter the solve or a coefficient correction of a
    cancelled fit: the fit is the one without ``vcov`` (its certificates read the
    one-way scale on the cancelled block, the BBP or WZ correction its default
    sampling unit), and the request is evaluated once at the accepted point
    (rulings 55 and 63).
    """
    if not isinstance(spec.fe_vcov, HCRequest):
        return spec, None
    request = HCInferenceRequest.from_hc_request(
        spec.fe_vcov, ssc=spec.ssc, bread=spec.bread
    )
    return replace(spec, fe_vcov="robust", explicit_vcov=False, ssc=OMITTED), request


_CANCEL_STRUCTURE = cancel_structure
_FIT_CANCELLED_PRIVATE = fit_cancelled_private


def _cancelled_layout_inputs(
    selected: CancelledSelection, positions: IndexArray, offset: FloatArray
) -> tuple[GeometryInputs, CancelStructure, FloatArray]:
    """Build the selected layout and center the offset in its group order."""
    inputs = selected.inputs
    structure = cancel_structure(inputs.cancelled, inputs.retained, positions=positions)
    centered = center_sorted(structure, to_sorted(structure, offset))
    return inputs.slopes, structure, to_original(structure, centered)


def _cancelled_pilot_record(
    pilot: _CancelledVariancePilot, sample: OrderSample, plan: GPPMLPlan
) -> dict[str, object]:
    endpoint = pilot.route.final
    return {
        "family": plan.family,
        "pilot_tau": endpoint.variance.tau,
        "pilot_rows": len(sample.positions),
        "pilot_effective_n": sample.effective_n,
        "pilot_iterations": pilot.iterations,
        "pilot_status": endpoint.native if endpoint.accepted else pilot.route.status,
        **plan.parameter(None),
        "variance_converged": False,
    }


def _cancelled_variance(
    pilot: _CancelledVariancePilot, sample: OrderSample, plan: GPPMLPlan
) -> tuple[PowerVariance | NB2Variance, dict[str, object]]:
    """Estimate variance from the held, uncorrected cancelled pilot's working rows."""
    endpoint = pilot.route.final
    assert isinstance(endpoint, ReplayedCancelledPoint)
    record = _cancelled_pilot_record(pilot, sample, plan)
    if not endpoint.accepted or endpoint.state is None:
        raise ConvergenceError(
            "convergence.not_converged",
            {"reason": f"G-PPML pilot: {pilot.route.status}"},
            status=pilot.route.status,
            last_state=record,
        )
    geometry = pilot.capture.admission.geometry
    structure = geometry.structure
    q = endpoint.state.full_state.q
    z = pilot.capture.z
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            scale = recover_scales(to_sorted(structure, z), q, structure, sample.omega)
            codes = structure.sorted_codes
            means = to_original(
                structure, np.exp(q - scale.center[codes] + scale.log_scale[codes])
            )
            instruments = sample.data.design[:, geometry.kept_slope_indices]
            return plan.estimate(z, means, instruments, cvmrtest, record)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise plan.failure(record, reason=f"G-PPML working means: {error}") from error


def _cancelled_joint_fallback(
    problem: PreparedProblem,
    spec: Specification,
    stacklevel: int,
    plan: GPPMLPlan | None,
    *,
    no_slope_block: str | None = None,
) -> Result:
    """Use the ordinary joint fallback for a cancelled request with no chart."""
    def joint_specification(request: Specification) -> Specification:
        joint = _joint_controls_after_cancel(request)
        return replace(joint, cancel=None) if no_slope_block is not None else joint

    def resolve_joint(variance: PowerVariance | NB2Variance) -> Specification:
        assert plan is not None
        return joint_specification(plan.resolve(variance))

    joint = joint_specification(spec)
    if no_slope_block is not None:
        _initial_domain(joint)
        if joint.bias_correction in ("auto", "cell", "short_group"):
            raise unsupported_bias("joint BBP requires an identified slope") from None
        warnings.warn(
            CoverageWarning("coverage.cancel_no_slope", {"block": no_slope_block}),
            stacklevel=stacklevel + 1,
        )

    return _joint(
        problem,
        joint,
        stacklevel + 2,
        _refused_cancel=str(spec.cancel) if no_slope_block is None else None,
        _gppml_plan=None if plan is None else replace(plan, resolve=resolve_joint),
    )


def _cancelled(
    problem: PreparedProblem,
    spec: Specification,
    stacklevel: int,
    *,
    _gppml_plan: GPPMLPlan | None = None,
    _variance_opening: _CancelledVariancePilot | None = None,
) -> Result:
    """Normal selected-block route through the accepted complete-fit lifecycle.

    ``stacklevel`` is :func:`_joint`'s, for a refusal of the sample step.
    """
    prep, controls = problem.retained_preparation, spec.fe_solver_options
    assert prep is not None
    assert controls is not None
    assert controls.cancelled_controls is not None
    assert spec.cancel is not None
    stated = spec
    started = perf_counter() if _gppml_plan is not None else None
    if _gppml_plan is not None:
        spec = replace(
            spec,
            certification="convergence",
            bias_correction=None,
            fe_vcov="robust",
            explicit_vcov=False,
            ssc=OMITTED,
        )
    spec, hc_request = _without_named_hc(spec)
    frame = prep.context.new_fit_frame()
    model = frame._frame if prep.context._operation is not None else None
    sample = frame.for_order(
        spec.estimator.mean.omega, positive_only=problem.positive_only
    )
    walked = None
    invocation: CollinearityInvocation | None = None
    presolve = controls.sample_analysis
    if spec.estimator.mean.omega != 0:
        stepped = (
            _cancelled_sample(problem, spec, frame, sample, warn=False)
            if _gppml_plan is not None
            else _cancelled_sample(problem, spec, frame, sample)
        )
        if isinstance(stepped, str):
            if _variance_opening is not None:
                raise ConvergenceError(
                    "convergence.not_converged",
                    {"reason": f"G-PPML could not admit the cancelled destination: {stepped}"},
                    status="pilot_handover_failed",
                    last_state=stepped,
                )
            return _cancelled_joint_fallback(problem, stated, stacklevel, _gppml_plan)
        invocation, presolve = stepped[2], stepped[3]
        if stepped[1] is not None:
            walked = (sample, stepped[1])
            sample = stepped[0]
    assert frame.effects is not None
    grouping = _owned_fixed(frame.effects, sample.positions).grouping
    blocks = _cancelled_blocks(grouping, sample.positions)

    decided, analysis = _without_near_collinear(
        sample.design.matrix,
        sample.design.scale,
        sample.data.column_names,
        sample.positions,
        grouping,
        controls.cancelled_controls.diagnostic,
        mode=controls.cancelled_controls.collinear,
        invocation=invocation,
    )
    slopes = GeometryInputs(
        decided, sample.positions, sample.data.column_names, analysis
    )
    selected = select_cancelled_block(
        slopes, blocks, cancel=cast("str | Literal[True]", spec.cancel)
    )
    if analysis.status != COMPLETE:
        return _cancelled_refused(
            problem,
            stated,
            frame,
            model,
            sample=sample,
            selected=selected,
            walked=walked,
            status="collinearity_refused"
            if analysis.status == REFUSED
            else "collinearity_unresolved",
        )
    omitted = (
        sample.data.column_names,
        analysis.reasons or (),
        (model if model is not None else frame.frame).design,
    )
    selected = _without_cancelled_constant(
        selected, analysis, grouping.blocks[selected.cancelled_index].codes
    )
    slopes, structure, offset = _cancelled_layout_inputs(
        selected, sample.positions, sample.problem.offset
    )
    dependence = (
        _bind_owned_metadata_parts(
            frame,
            sample,
            weights=sample.data.weights,
            input_key=prep.context.input_key,
        )
        if (
            model is not None
            and frame.dependence is not None
            and any(
                "_retained_sources" in vars(column)
                for column in frame.dependence._columns.values()
            )
        )
        else bind_sample_metadata(prep, sample, weights=sample.data.weights)
    )
    source = (
        WZSource(
            (model if model is not None else frame.frame).parts.fixed_effects,
            grouping,
            tuple(frame.labels.take(sample.positions).tolist()),
        )
        if spec.bias_correction == "wz" or _wz_domain(spec)
        else None
    )
    spec, coefficient_controls = _cancelled_bias_setup(
        spec,
        source,
        selected.cancelled_name,
        sample.design.matrix.shape,
        conditioned=sample.positive_only or sample.conditioned,
    )
    cell, cell_codes = (
        _bind_cell(spec, dependence) if spec.bias_correction == "cell" else (None, None)
    )
    requested = None
    if spec.explicit_vcov or not isinstance(spec.ssc, Omitted):
        dimension = _cancelled_dimension(spec)
        clusters: tuple[ClusterCodes, ...] = ()
        if isinstance(dimension, ClusterRequest):
            clusters = tuple(
                dependence.cluster_codes(name) if cell_codes is None else cell_codes[name]
                for name in dimension.dimensions
            )
        elif dimension == "cluster_cancelled":
            clusters = (ClusterCodes(selected.cancelled_name, structure.cancel_codes),)
        requested = (
            InferenceRequest.from_cluster_request(
                dimension,
                clusters,
                ssc=spec.ssc,
                bread=spec.bread,
            )
            if isinstance(dimension, ClusterRequest)
            else InferenceRequest(
                "cluster" if clusters else "robust", clusters, spec.ssc, spec.bread
            )
        )
    sampling = None
    if spec.bias_correction is not None and spec.bias_correction != "wz":
        inference_bounds = controls.cancelled_controls.inference
        bias_bounds = BiasBounds(inference_bounds.max_bytes, inference_bounds.max_work)
        sampling = cell if cell is not None else bias_sampling(
            spec.bias_correction,
            structure.cancel_codes,
            selected.cancelled_name,
            requested,
            bounds=bias_bounds,
        )
    mapped = None
    if spec.start is not None and _variance_opening is None:
        # A start is one value per reported coefficient (docs/reference/options.md):
        # the slopes the geometry keeps; an omitted slope takes zero, the geometry's
        # normalization of omitted coefficients.
        bounds = controls.cancelled_controls
        geometry = selected.build_geometry(
            gram_rtol=bounds.gram_rtol,
            gap_min=bounds.gap_min,
            max_bytes=bounds.geometry_bytes,
        )
        kept = geometry.kept_slope_indices
        names = tuple(sample.data.column_names[j] for j in kept)
        reported = _mapped_start(spec, names, sample.design.scale[kept])
        assert reported is not None
        full = np.zeros(geometry.n_columns_full)
        full[kept] = reported
        mapped = geometry.reduce(full)
    wz_controls = (
        _cancelled_wz_controls(
            requested,
            selected.cancelled_name,
            source,
            spec,
        )
        if requested is not None and requested.adjustment == "wz"
        else None
    )
    assert spec.cancel is not None
    short_group = (
        ShortGroupHandoff()
        if sampling is not None and sampling.method == "short_group"
        else None
    )
    cell_handoff = (
        CellHandoff(use_cell_inference(stated, cell)) if cell is not None else None
    )
    policy = CancelledFitPolicy(
        requested,
        mapped,
        spec.keep_influence,
        "return",
        variance=spec.estimator.variance,
        root_options=controls.root_options,
        absorbed_options=controls.absorbed_options,
        wz=wz_controls,
        wz_coefficient=coefficient_controls,
        hc=hc_request,
        merit_metric_given=controls.merit_metric_given,
        report_secondary=False,
        short_group=short_group,
        certification=spec.certification,
        cell=cell_handoff,
    )
    fit = (
        partial(
            fit_cancelled_private,
            _prepared_layout=_PreparedCancelledLayout(selected.inputs, structure),
        )
        if fit_cancelled_private is _FIT_CANCELLED_PRIVATE
        and cancel_structure is _CANCEL_STRUCTURE
        and all(type(block.labels) is _CancelledLabelPartition for block in blocks)
        else fit_cancelled_private
    )
    try:
        envelope = fit(
            CancelledBlockInputs(slopes, blocks, spec.cancel),
            FitRows(sample.problem.response, offset, None),
            CancelledReporting(
                sample.omega,
                sample.design.scale,
                frame.labels.take(sample.positions).to_numpy(copy=True),
            ),
            replace(
                controls.cancelled_controls,
                sample_analysis=presolve,
            ),
            spec.options,
            policy=policy,
            **(
                {"_variance_pilot": True}
                if _gppml_plan is not None
                else {"_variance_opening": _variance_opening}
                if _variance_opening is not None
                else {}
            ),
        )
    except ConvergenceError as error:
        if _variance_opening is None or error.status != "pilot_handover_failed":
            raise
        if stated.on_failure == "raise":
            raise
        return _cancelled_refused(
            problem, stated, frame, model,
            sample=sample, selected=selected, walked=walked, status=error.status,
        )
    except SpecificationError as error:
        if error.fields.get("method") != NO_RETAINED_SLOPE:
            raise
        # An owned cancelled pilot cannot initialize a destination without its
        # chart. A request with no retained slope at entry uses the joint route.
        if _variance_opening is not None:
            failed = _cancelled_refused(
                problem, stated, frame, model, sample=sample, selected=selected,
                walked=walked, status="pilot_handover_failed",
            )
            if stated.on_failure == "raise":
                raise not_certified(failed) from error
            return failed
        return _cancelled_joint_fallback(
            problem, stated, stacklevel, _gppml_plan,
            no_slope_block=selected.cancelled_name,
        )
    except (GeometryAdmissionError, GeometryRankError) as error:
        if (
            isinstance(error, GeometryAdmissionError)
            and error.cause not in _CONDITIONING_CAUSES
        ):
            raise
        _note_omitted(*omitted, stacklevel=stacklevel)
        return _cancelled_refused(
            problem,
            stated,
            frame,
            model,
            sample=sample,
            selected=selected,
            walked=walked,
            status="singular_system",
        )
    if isinstance(envelope, _CancelledVariancePilot):
        assert _gppml_plan is not None and started is not None
        stage_started = perf_counter()
        try:
            estimated, moments = _cancelled_variance(envelope, sample, _gppml_plan)
        except ConvergenceError as error:
            if stated.on_failure == "raise":
                raise
            failed = _cancelled_refused(
                problem, stated, frame, model,
                sample=sample, selected=selected, walked=walked, status=error.status,
            )
            assert isinstance(error.last_state, Mapping)
            failed._record_gppml(error.last_state)
            return failed
        finished = perf_counter()
        target = _gppml_plan.resolve(estimated)
        _initial_domain(target)
        try:
            result = _cancelled(
                problem, target, stacklevel + 1, _variance_opening=envelope
            )
        except ConvergenceError as error:
            if error.status != "pilot_handover_failed" or stated.on_failure == "raise":
                raise
            result = _cancelled_refused(
                problem, target, frame, model, sample=sample, selected=selected,
                walked=walked, status=error.status,
            )
        result._record_gppml(
            {
                **_cancelled_pilot_record(envelope, sample, _gppml_plan),
                **_gppml_plan.parameter(moments),
                "scale": moments["h"],
                "variance_converged": True,
                "variance_steps": moments["steps"],
                "pilot_seconds": stage_started - started,
                "variance_seconds": finished - stage_started,
                "final_seconds": perf_counter() - finished,
            }
        )
        return result
    _note_omitted(*omitted, stacklevel=stacklevel)
    # The coverage notes concern a cancelled fit that is reported: a refused fit
    # raises its refusal, and the joint fit that answers a request without a
    # retained slope (above) is not a cancelled fit.
    answered = envelope.accepted
    if answered:
        _note_few_groups(selected, structure, stacklevel=stacklevel)
    # A saturated fit reports no covariance, at fit time as on a later request.
    covered = answered and not envelope.saturated
    # ``note_short_groups`` warns one frame below this function.
    if (
        covered
        and requested is not None
        and requested.kind == "robust"
        and not requested.clusters
    ):
        note_short_groups(
            structure, selected.cancelled_name, "robust", stacklevel=stacklevel - 1
        )
    if covered and hc_request is not None:
        note_short_groups(
            structure,
            selected.cancelled_name,
            hc_request.method,
            stacklevel=stacklevel - 1,
        )
    correction: CancelledBias | WZBias | None = envelope._wz_bias
    cell_raw = cell_active = None
    if sampling is not None:
        correction = apply_cancelled_bias(
            envelope,
            sampling,
            BiasFitInputs(
                slopes,
                sample.problem.response,
                offset,
                spec.estimator.variance,
                bias_bounds,
                spec.options.rcond_min,
            ),
            fit_point=None if short_group is None else short_group.take(),
            cell_point=None if cell_handoff is None else cell_handoff.take(),
        )
        if (
            cell is not None and correction is not None
            and correction.cell_covariance is not None
        ):
            initial = envelope._hc or envelope._initial
            assert initial is not None
            cell_raw, cell_active = retain_cell_inference(
                correction.cell_covariance, cell, envelope.order, initial, stated,
                matched=cell_handoff is not None and cell_handoff.matched,
                counts=lambda request: (
                    request_convention(envelope.geometry, request), None,
                ),
            )
    estimator = replace(
        spec.estimator,
        fixed_effects=FixedEffectFormulation(
            envelope.block_order, envelope.cancelled_name
        ),
    )
    view = FEView(
        estimator,
        sample,
        frame.labels,
        frame.columns,
        frame.subset_missing,
        (model if model is not None else frame.frame).parts,
        (model if model is not None else frame.frame).design,
        problem.offset_design,
        spec.options,
        (stated.fe_vcov, stated.ssc, stated.bread),
        spec.start,
        announce_defaults=_announce_defaults(problem, stated),
    )
    assert controls.absorbed_options is not None
    state = CancelledState(
        envelope,
        dependence,
        grouping,
        replace(controls.cancelled_controls, sample_analysis=presolve),
        controls.absorbed_options,
        correction,
        walked,
        cell_raw=cell_raw,
        cell_active=cell_active,
    )
    return Result(CancelledResultBackend(view, state))


def fit_fe_prepared(
    problem: PreparedProblem,
    spec: Specification,
    *,
    stacklevel: int = 1,
    _light: bool = True,
    _gppml_plan: GPPMLPlan | None = None,
) -> Result:
    """Dispatch a genuine normal private FE fit, never the no-FE solver.

    ``stacklevel`` is that of :func:`~powermean.interface.dispatch.fit_prepared`: the
    frames above it at which a warning names the caller's line.  Fixed-effect log-OLS
    is tried first on the light pipeline (:mod:`powermean.interface.fe_light`, owner's
    ruling 87), which declines to the exact route below; ``_light=False`` is that
    exact route, which the light result calls for what it does not hold.
    """
    if _gppml_plan is None or spec.cancel is None:
        _initial_domain(spec)
    exact_count_domain(spec.ssc, spec.estimator.mean.omega)
    if problem.frame.columns.weights is not None:
        raise SpecificationError(
            "specification.invalid_value",
            {
                "argument": "weights",
                "value": problem.frame.columns.weights,
                "valid": "no weights column with fixed effects in this version",
            },
        )
    if _light and spec.estimator.mean.omega == 0 and spec.cancel is None:
        light = light_fit(
            problem,
            spec,
            lambda: fit_fe_prepared(problem, spec, stacklevel=stacklevel, _light=False),
            stacklevel=stacklevel + 4,
        )
        if light is not None:
            return light
    prep = problem.retained_preparation
    assert prep is not None
    call_prep = prep._for_fit()
    if call_prep is not prep:
        source = problem._numeric_source
        problem = replace(problem, retained_preparation=call_prep)
        object.__setattr__(problem, "_numeric_source", source)
    try:
        native_basis = None
        controls = spec.fe_solver_options
        inner = (
            vars(controls).get("absorbed_options")
            if type(controls) is ResolvedFESolverOptions
            else None
        )
        backend = (
            vars(inner).get("basis_backend") if type(inner) is AbsorbedOptions else None
        )
        if type(backend) is str and backend == "cpp":
            native_basis = _count_basis._resolve_native_echelon()
        elif type(backend) is str and backend == "auto":
            native_basis = _count_basis._installed_native_echelon()
        # One fit's exact positive-support checks and basis validations are kept
        # for its duration.
        with support_memo(), validation_memo():
            if spec.cancel is not None:
                if not problem.frame.base.inputs.nparams:
                    joint = replace(_joint_controls_after_cancel(spec), cancel=None)
                    _initial_domain(joint)
                    return _joint(
                        problem, joint, stacklevel + 4, _native_basis=native_basis,
                        _slope_free_cancel=spec.cancel, _gppml_plan=_gppml_plan,
                    )
                if _gppml_plan is None:
                    return _cancelled(problem, spec, stacklevel + 4)
                return _cancelled(
                    problem, spec, stacklevel + 4, _gppml_plan=_gppml_plan
                )
            if _gppml_plan is not None:
                return _joint(
                    problem,
                    spec,
                    stacklevel + 4,
                    _native_basis=native_basis,
                    _gppml_plan=_gppml_plan,
                )
            # The warning frames are unchanged: no new forwarding fit function.
            return (
                _joint(problem, spec, stacklevel + 4)
                if native_basis is None
                else _joint(problem, spec, stacklevel + 4, _native_basis=native_basis)
            )
    finally:
        call_prep.context.release_fit_state()


_COUNT_EXECUTION = NumericExecution
_COUNT_BASIS = CertificateBasis
_COUNT_RANK = IndicatorRank
_COUNT_BLOCK = _count_rank.BlockCount
_COUNT_RECORD = _count_rank.AbsorbedCount
_COUNT_GROUPING = Grouping
_COUNT_DERIVED = _count_execution.Derived
_COUNT_GROUP_BLOCK = _count_execution.Block
_COUNT_ABSENT = object()
_COUNT_MEMBERS = tuple(
    (kind, name, vars(kind).get(name, _COUNT_ABSENT))
    for kind, names in (
        (NumericExecution, ("prepare_basis", "__getattribute__", "__getattr__")),
        (CertificateBasis, ("__getattribute__", "__getattr__", "rank", "grouping")),
        (
            IndicatorRank,
            (
                "__getattribute__",
                "__getattr__",
                "__init__",
                "levels",
                "n_components",
                "pairwise_components",
            ),
        ),
        (Grouping, ("__getattribute__", "__getattr__", "blocks", "positions")),
        (_COUNT_DERIVED, ("__getattribute__", "__getattr__", "blocks", "positions")),
        (_COUNT_GROUP_BLOCK, ("name", "codes", "counts")),
    )
    for name in names
)
_COUNT_PRODUCERS = tuple(
    (module, name, vars(module)[name])
    for module, names in (
        (
            _count_execution,
            (
                "NumericExecution",
                "_prepare_fit_basis",
                "_same_group_storage",
                "_retained_header",
                "Grouping",
                "Derived",
                "Block",
                "NumericFit",
            ),
        ),
        (
            _count_basis,
            (
                "_prepare_fit_basis",
                "_fit_basis_prepared",
                "_operational_basis_prepared",
                "_indicator_rank_prepared",
                "_indicator_rank_counted",
                "components",
                "_fit_pair_counts_generated",
                "_retained_header",
                "CertificateBasis",
                "IndicatorRank",
            ),
        ),
        (_count_rank, ("_prepared_count", "_prepared_count_original")),
        # The storage comparator above is canonical lower code; pin the names
        # it actually resolves, so a changed helper keeps the original route.
        (
            _count_live,
            ("_same_group_storage", "_retained_header", "Grouping", "Derived", "Block"),
        ),
    )
    for name in names
)


def _owned_convention_count(
    basis: CertificateBasis,
    clusters: list[IntegerArray],
    producer: object,
) -> AbsorbedCount | None:
    """Use fresh structural scalars only at the live original owned callback site."""
    if (
        type(producer) is not MethodType
        or type(producer.__self__) is not _COUNT_EXECUTION
        or producer.__func__ is not _COUNT_MEMBERS[0][2]
        or NumericExecution is not _COUNT_EXECUTION
        or CertificateBasis is not _COUNT_BASIS
        or type(basis) is not _COUNT_BASIS
        or IndicatorRank is not _COUNT_RANK
        or _count_rank.BlockCount is not _COUNT_BLOCK
        or _count_rank.AbsorbedCount is not _COUNT_RECORD
        or Grouping is not _COUNT_GROUPING
        or _count_execution.Derived is not _COUNT_DERIVED
        or _count_execution.Block is not _COUNT_GROUP_BLOCK
    ):
        return None
    try:
        if (
            any(
                vars(kind).get(name, _COUNT_ABSENT) is not original
                for kind, name, original in _COUNT_MEMBERS
            )
            or any(
                vars(module).get(name) is not original
                for module, name, original in _COUNT_PRODUCERS
            )
            or not _count_basis._fit_pair_counts_generated()
            or not _count_rank._prepared_count_original()
        ):
            return None
        rank = vars(basis).get("rank")
        if type(rank) is not _COUNT_RANK:
            return None
        grouping = vars(basis).get("grouping")
        owner = vars(producer.__self__)
        numeric = owner.get("numeric")
        if (
            type(numeric) is not NumericFit
            or any(type(c) is not np.ndarray for c in clusters)
            or not _count_execution._same_group_storage(
                grouping, vars(numeric).get("_grouping")
            )
        ):
            return None
        count_positions = owner.get("_count_grouping_positions")
        if count_positions is not None:
            # Keep the position storage this rich path originally offered to the count.
            # The grouping's producer-owned header is shared for the opening.
            original = _count_basis._retained_header(count_positions)
            current = _count_basis._retained_header(vars(grouping).get("positions"))
            if (
                original is None
                or current is None
                or original[1] is not current[1]
                or original[2:] != current[2:]
            ):
                return None
    except MemoryError:
        return None  # Optional selection only, before any count/nesting action.
    blocks = cast("Grouping | _count_execution.Derived", grouping).blocks
    return _count_rank._prepared_count(
        tuple((block.name, block.codes) for block in blocks),
        rank.levels,
        rank.n_components,
        rank.pairwise_components,
        clusters,
    )
