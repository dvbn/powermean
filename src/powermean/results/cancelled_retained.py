"""Private cancellation envelope on the common retained/inference data contract."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean import messages
from powermean.data.raw import Column
from powermean.errors import ConvergenceError, SpecificationError
from powermean.fe._cancel_storage import BuilderRecord, FloatStorage
from powermean.fe.admission_incidence import QuotientRank
from powermean.fe.admission_records import AdmissionWork, EvidenceValue, WorkLog
from powermean.fe.geometry_design import NumericalGeometry
from powermean.fe.geometry_storage import BoolStorage
from powermean.inference.cancelled import contracted_influence, reserve_inference
from powermean.model.order_scale import OrderScale
from powermean.model.variance import CancelledFamily, FloatArray, PowerVariance
from powermean.results.cancelled_inference import unavailable
from powermean.results.cancelled_provenance import (
    detached_certificate,
    detached_initializer,
    detached_stages,
    detached_tau1,
)
from powermean.results.owned import _owned_attempt, owned_array
from powermean.results.wz_bias import WZBias
from powermean.solve.cancelled_certificate import saturated_geometry
from powermean.solve.cancelled_existence import Existence
from powermean.solve.cancelled_operator import AttemptBounds
from powermean.solve.cancelled_records import (
    CancelledCertificate,
    CoverageKind,
    MeritMetric,
    RootInitializerRecord,
    RootOptions,
    RootStageRecord,
    RouteKind,
    Tau1SolveResult,
)
from powermean.solve.convergence import ConvergenceCheck
from powermean.solve.newton_retry import Attempts
from powermean.solve.newton_trace import Timing
from powermean.solve.options import SolverOptions
from powermean.solve.status import Status
from powermean.systems.admitted import CapturedFit
from powermean.systems.cancelled import CancelledAccounting
from powermean.systems.identified import IdentifiedState

if TYPE_CHECKING:
    from powermean.inference.ssc import ResolvedConvention
    from powermean.results.retained_hc_records import RetainedHC
    from powermean.results.retained_inference import InferenceRequest, RetainedInference


@dataclass(frozen=True)
class CancelledReporting:
    """Reporting coordinates and original labels, already aligned by the caller."""

    omega: float
    column_scales: ArrayLike
    user_labels: ArrayLike
    cancelled_name: str = "cancelled"
    retained_names: tuple[str, ...] = ()


# The refusal of a cancelled geometry that identifies no slope (every regressor is
# collinear with the fixed effects).  The public dispatch answers it with the joint
# route's fit of the same call, which estimates the effects alone.
NO_RETAINED_SLOPE = "inference without a retained slope"


def prepare_cancelled_reporting(
    geometry: NumericalGeometry, reporting: CancelledReporting
) -> tuple[OrderScale, Column, FloatStorage]:
    """Validate and bind ``CancelledReporting`` against ``geometry``."""
    if type(reporting) is not CancelledReporting:
        raise TypeError("use a CancelledReporting record")
    full_order = cast("Callable[[float, ArrayLike], OrderScale]", OrderScale)(
        reporting.omega, reporting.column_scales
    )
    if full_order.omega == 0 or full_order.dimension != geometry.n_slopes_full:
        raise ValueError(
            "nonzero omega and one original-column scale per slope required"
        )
    if geometry.n_slopes_identified == 0:
        raise unavailable(NO_RETAINED_SLOPE)
    block_names = (reporting.cancelled_name, *reporting.retained_names)
    if (
        type(reporting.retained_names) is not tuple
        or any(type(name) is not str or not name for name in block_names)
        or len(set(block_names)) != len(block_names)
    ):
        raise ValueError(
            "distinct nonempty cancelled and retained block names required"
        )
    if len(reporting.retained_names) != len(geometry.structure.block_sizes):
        raise ValueError("one reporting name per retained block required")
    labels = Column(reporting.user_labels, name="user labels")
    if labels.values.shape != (geometry.structure.n_rows,):
        raise ValueError("user labels must align with every original positional row")
    order = OrderScale(full_order.omega, full_order.scale[geometry.kept_slope_indices])
    return order, labels, FloatStorage.store(full_order.scale)


def compute_cancelled_accounting(
    capture: CapturedFit, state: IdentifiedState | None
) -> CancelledAccounting:
    """Return full original row and group accounting for ``capture``."""
    if state is not None:
        return state.accounting()
    structure = capture.admission.geometry.structure
    singleton = structure.counts == 1
    positive = np.bincount(
        structure.cancel_codes[capture.z > 0], minlength=structure.n_groups
    )
    all_zero = positive == 0
    return CancelledAccounting(
        structure.n_rows,
        structure.n_groups,
        singleton,
        all_zero,
        int(singleton.sum()),
        int(all_zero.sum()),
        int(structure.counts[singleton].sum()),
        int(structure.counts[all_zero].sum()),
    )


@dataclass(frozen=True, eq=False, init=False)
class RetainedCancelledEnvelope(BuilderRecord):
    """One immutable private cancelled fit, with deliberate influence discard.

    The accepted geometry supplies names, positions, FE labels and the actual
    retained normalization. Cancelled effects are never reported as estimates.
    Kept slopes use omitted-original-slopes = zero normalization; the numerical
    individual identification mask remains diagnostic, not a new claim.
    """

    __slots__ = (
        "_accounting",
        "_attempts",
        "_capture",
        "_certificate",
        "_evaluated",
        "_failure",
        "_full_scales",
        "_hc",
        "_history",
        "_inference_bounds",
        "_initial",
        "_initializer",
        "_order",
        "_point",
        "_request",
        "_rhs",
        "_root_options",
        "_root_stages",
        "_state",
        "_tau1_result",
        "_user_labels",
        "_wz_bias",
        "_zero_outcomes",
        "admission_work",
        "block_order",
        "cancelled_index",
        "cancelled_name",
        "continuation_used",
        "convergence",
        "executed_variance",
        "existence",
        "geometry",
        "keep_influence",
        "merit_metric",
        "options",
        "precision_uncertainty",
        "quotient",
        "retained_names",
        "root_selection",
        "route",
        "selection_mode",
        "slope_evidence",
        "slope_names_full",
        "status",
        "timing",
        "unusable_slopes",
        "variance",
        "work",
    )

    _accounting: CancelledAccounting
    _full_scales: FloatStorage
    _zero_outcomes: BoolStorage
    cancelled_name: str
    retained_names: tuple[str, ...]
    block_order: tuple[str, ...]
    cancelled_index: int
    selection_mode: Literal["direct_inputs", "named", "most_levels"]
    variance: CancelledFamily
    executed_variance: CancelledFamily
    route: RouteKind
    root_selection: CoverageKind
    merit_metric: MeritMetric | None
    _root_options: RootOptions | None
    _initializer: RootInitializerRecord | None
    continuation_used: bool
    _root_stages: tuple[RootStageRecord, ...]
    _tau1_result: Tau1SolveResult | None
    _inference_bounds: AttemptBounds
    geometry: NumericalGeometry
    slope_names_full: tuple[str, ...]
    quotient: QuotientRank
    slope_evidence: EvidenceValue
    admission_work: AdmissionWork
    options: SolverOptions
    keep_influence: bool
    status: Status
    timing: Timing
    work: AdmissionWork
    _point: FloatStorage
    _order: OrderScale
    _user_labels: Column
    _certificate: CancelledCertificate | None
    convergence: ConvergenceCheck | None
    _failure: str
    unusable_slopes: tuple[str, ...]
    _evaluated: bool
    precision_uncertainty: float | None
    _history: tuple[CancelledCertificate, ...]
    _attempts: Attempts | None
    _request: InferenceRequest
    _initial: RetainedInference | None
    _hc: RetainedHC | None
    _capture: CapturedFit | None
    _state: IdentifiedState | None
    _rhs: FloatStorage | None
    _wz_bias: WZBias | None
    # tau = 2 after a solve that does not certify (owner's ruling 71,
    # solve.cancelled_existence): "finite_root", "no_finite_root" or "undecided";
    # None where the test did not run.
    existence: Existence | None

    @property
    def iterations(self) -> int | None:
        """Accepted outer steps across attempts, including root initialization."""
        if self._tau1_result is not None:
            return self._tau1_result.iterations
        if self._attempts is not None:
            return sum(attempt.iterations for attempt in self._attempts.attempts)
        if self._initializer is None and not self._root_stages:
            return None
        opening = 0 if self._initializer is None else self._initializer.iterations
        return opening + sum(stage.iterations for stage in self._root_stages)

    @property
    def root_options(self) -> RootOptions | None:
        """Actual root controls, detached; None when no root route executed."""
        value = self._root_options
        return None if value is None else replace(value)

    @property
    def initializer(self) -> RootInitializerRecord | None:
        """Detached initial solve provenance; immutable owned storage stays shared."""
        value = self._initializer
        return None if value is None else detached_initializer(value)

    @property
    def root_stages(self) -> tuple[RootStageRecord, ...]:
        """Detached current-family stage diagnostics, without equation-state replay."""
        return detached_stages(self._root_stages)

    @property
    def tau1_result(self) -> Tau1SolveResult | None:
        """Detached optional inner-solver diagnostics, with no refit or outer copy."""
        value = self._tau1_result
        return None if value is None else detached_tau1(value)

    @property
    def has_evaluated_point(self) -> bool:
        """Whether the retained solve has an evaluated point for reporting."""
        if self.convergence is not None and not self._evaluated:
            return False
        trace = self._tau1_result
        if trace is None:
            return True
        candidate = trace.candidate
        return (
            candidate is not None
            and candidate.attempts[candidate.retained].point is not None
        )

    @property
    def equation(self) -> str:
        """Exact equation, normalization and statistical-multiplier provenance."""
        var_label = (
            "PowerVariance(2)"
            if isinstance(self.executed_variance, PowerVariance)
            and self.executed_variance.tau == 2.0
            else repr(self.executed_variance)
        )
        return f"cancelled sum moments; H=-dS/dtheta'; {var_label}; unit multipliers"

    @property
    def column_scales(self) -> FloatArray:
        """All original slope scales, including omitted slopes, in source order."""
        return self._full_scales.view()

    @property
    def zero_outcome_rows(self) -> NDArray[np.bool_]:
        """Zero outcomes in original positional row order, retained after discard."""
        return self._zero_outcomes.view()

    @property
    def accounting(self) -> CancelledAccounting:
        """Detached original zero/singleton/all-zero group accounting."""
        return self._accounting._replace(
            singleton_groups=owned_array(self._accounting.singleton_groups),
            all_zero_groups=owned_array(self._accounting.all_zero_groups),
        )

    @property
    def accepted(self) -> bool:
        """Whether the selected policy admitted the point and its requested output."""
        if self.convergence is not None:
            return self.status == "converged" and self.convergence.accepted
        return self.certified

    @property
    def certified(self) -> bool:
        """Whether an actual full certificate passed at this endpoint."""
        return (
            self._certificate is not None
            and self._certificate.accepted
            and self.status in ("verified", "verified_secondary")
        )

    @property
    def uncorrected_label(self) -> str:
        """Describe the retained uncorrected root for an admitted fit."""
        if self.certified:
            return "certified uncorrected root"
        return "converged uncorrected root"

    @property
    def saturated(self) -> bool:
        """Whether all available degrees of freedom were used."""
        return saturated_geometry(self.geometry)

    @property
    def identified_point(self) -> FloatArray:
        """An immutable-storage view of the actual identified coefficients."""
        return self._point.view()

    def convergence_error(self) -> ConvergenceError:
        """The native, replay or requested-inference failure of this result."""
        if self.unusable_slopes:
            return ConvergenceError(
                "convergence.unusable_covariance",
                {"coefficients": messages.format_keys(self.unusable_slopes)},
                status=self.status,
                last_state=self,
                certificate=self.certificate,
            )
        check = self.convergence
        assert check is not None
        if check.accepted:
            identifier = "convergence.inference_failed"
            reason = self._failure
        elif check.native_converged:
            identifier = "convergence.equation_check_failed"
            reason = check.message
        else:
            identifier = "convergence.not_converged"
            reason = check.native_reason
        if self._failure and self._failure not in reason:
            reason = f"{reason} ({self._failure})"
        return ConvergenceError(
            identifier,
            {"reason": reason},
            status=self.status,
            last_state=self,
            certificate=None,
        )

    @property
    def level(self) -> str | None:
        """The retained original-equation certificate's strict/secondary level."""
        return (
            self._certificate.level
            if self._certificate is not None and self.accepted
            else None
        )

    @property
    def coverage(self) -> None:
        """No characterized existence analysis is claimed by this bounded entry."""
        return None

    @property
    def certificate(self) -> CancelledCertificate | None:
        """Fresh diagnostic metadata detached from the retained certificate."""
        return (
            None
            if self._certificate is None
            else detached_certificate(self._certificate)
        )

    @property
    def score_metric(self) -> str:
        """The metric of the retained certificate's scaled score, without a copy."""
        return (
            "none"
            if self._certificate is None
            else self._certificate.measures.score_metric
        )

    @property
    def history(self) -> tuple[CancelledCertificate, ...]:
        """Every fresh retry assessment, followed by the fresh selected certificate."""
        return tuple(detached_certificate(item) for item in self._history)

    @property
    def attempts(self) -> Attempts | None:
        """Actual shared retry/last-state records with detached numeric metadata."""
        if self._attempts is None:
            return None
        return self._attempts._replace(
            attempts=tuple(_owned_attempt(item) for item in self._attempts.attempts)
        )

    @property
    def request(self) -> InferenceRequest:
        """The fit-time request, detached including cluster array metadata."""
        return copy.deepcopy(self._request)

    @property
    def initial_convention(self) -> ResolvedConvention | None:
        """The actual fitted convention, including a fit requesting only named HC."""
        if self._initial is not None:
            return self._initial.applied.convention
        return None if self._hc is None else self._hc.applied.convention

    @property
    def initial_scale(self) -> RetainedInference | None:
        """Common inference record, withheld on failed fits, detached outward."""
        return copy.deepcopy(self._initial) if self.accepted else None

    @property
    def initial_hc(self) -> RetainedHC | None:
        """The named HC covariance requested with the fit, at its accepted point.

        ``None`` for a fit without such a request or without a certified point.  The
        solve read the fit's own one-way scale (``initial_scale``), as the fit
        without ``vcov`` does; this record is evaluated once, at the final point.
        """
        return copy.deepcopy(self._hc) if self.accepted else None

    @property
    def inference_diagnostics(self) -> RetainedInference | None:
        """Computed quantities of a failed scale remain inspectable as diagnostics."""
        return copy.deepcopy(self._initial)

    @property
    def n_rows(self) -> int:
        """Original rows, including zeros, singletons and all-zero groups."""
        return self.geometry.structure.n_rows

    @property
    def count(self) -> int:
        """Primitive sampling units N: cancelled groups, distinct from rows."""
        return self.geometry.structure.n_groups

    @property
    def slope_names(self) -> tuple[str, ...]:
        """Kept original slope names in the geometry's reporting order."""
        return tuple(self.slope_names_full[j] for j in self.geometry.kept_slope_indices)

    @property
    def omitted_slopes(self) -> tuple[tuple[str, str], ...]:
        """Named omitted and annihilated slopes with their accepted reasons."""
        return tuple(
            (self.slope_names_full[j], why) for j, why in self.geometry.omitted_slopes
        )

    @property
    def user_labels(self) -> NDArray[Any]:
        """Original user labels, separate from immutable positional row keys."""
        return self._user_labels.values.copy()

    @property
    def order(self) -> OrderScale:
        """Detached nonzero order and kept original-column scales."""
        return OrderScale(self._order.omega, self._order.scale)

    def coef(self) -> FloatArray:
        """Reported normalized kept slopes, even for a visibly failed point."""
        k = self.geometry.n_slopes_identified
        return self._order.coefficients(self._point.view()[:k])

    def retained_effects(self) -> FloatArray:
        """Estimated retained effects, orthogonal to the null space, in block order.

        That is the normalization of a spectral T, and the one taken on a selection
        (:meth:`NumericalGeometry.normalized_full`).
        """
        full = self.geometry.normalized_full(self._point.view())[
            self.geometry.n_slopes_full :
        ]
        if full.size == 0:
            return owned_array(full)
        return OrderScale(self._order.omega, np.ones(full.size)).coefficients(full)

    def se(self) -> FloatArray:
        """Direct initial standard errors, only for a certified point."""
        scale = self._initial if self._initial is not None else self._hc
        if not self.accepted or scale is None:
            raise ValueError("inference is withheld for an unsuccessful cancelled fit")
        return owned_array(scale.standard_errors)

    def vcov(self) -> FloatArray:
        """Initial reported covariance, or its recorded range refusal."""
        scale = self._initial if self._initial is not None else self._hc
        if not self.accepted or scale is None:
            raise ValueError("inference is withheld for an unsuccessful cancelled fit")
        return scale.require_reported_covariance()

    def require_influence(self, request: str) -> None:
        """Refuse alternate requests after deliberate influence discard."""
        if not self.keep_influence:
            raise SpecificationError(
                "specification.influence_discarded", {"request": request}
            )

    def influence(self, *, rows: bool = False) -> FloatArray:
        """Same-point group (default) or original-row reported slope influences."""
        return self.influence_with_work(rows=rows)[0]

    def influence_with_work(
        self, *, rows: bool = False
    ) -> tuple[FloatArray, AdmissionWork]:
        """Reconstruct the requested influences and return actual operation counts."""
        self.require_influence("influence")
        if not self.accepted or self._state is None or self._rhs is None:
            raise ValueError("no certified cancelled influence is available")
        reserve_inference(self.geometry, self._inference_bounds)
        work = WorkLog()
        values = contracted_influence(
            self._state, self._rhs.view(), rows=rows, work=work
        )
        mapped = work.run("report_influence", lambda: self._order.influences(values))
        return mapped, work.snapshot()
