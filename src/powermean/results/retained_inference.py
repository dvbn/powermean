"""Thin retained-state adapter of the M1.16 conventions, counts and breads.

``design/04_inference_and_effects.md``, Sections 1 to 3 and 5; ``design/02``,
Section 7; ``plan/evidence/M1_contract.txt``, rules B1 to B12 and Sections 3.1 and
3.3; ``plan/evidence/M1.16_start_scope.txt`` and ``M1.16_binding_preparation.txt``;
``plan/evidence/M1.17_scope.txt``; decisions D4, D49, D54, D57, D60, D65 and D76.
Task M1.16, private, extended by task M1.17: this module extracts the
accepted retained arrays and records of a
:class:`~powermean.results.absorbed_retained.RetainedAbsorbedEnvelope`, checks the
request against the cache and the discard state, and hands arrays to the kernels of
:mod:`powermean.inference.ssc`, :mod:`powermean.inference.absorbed_rank`,
:mod:`powermean.inference.bread`, :mod:`powermean.inference.multiway` and
:mod:`powermean.inference.psd`.  It imports nothing of the interface: a cluster
dimension arrives already bound as :class:`~powermean.inference.convention.ClusterCodes`
(one code per final row of the sample), which the interface forms from its dependence
sidecar.  No public name, parser or export is touched.

Multiway (task M1.17; file 04, Sections 2.1, 2.1.1 to 2.1.4 and 3; contract 3.3).  A
request with two or more dimensions, or with an explicit ``multiway`` form, takes the
multiway path: the accepted raw port forms the signed (``"cgm"``) or DDG sum of the
active rows' influence with every factor off, and the convention's factor is applied
once by its owner (``G_min`` over the requested dimensions, repetitions kept, under
``cluster_count="min"``; each component's own count under ``"each"``).  Decision D4's
adjustment is then a SEPARATE step on the REPORTED factor-scaled covariance of a signed
request with two or more dimensions, resolved from the request's explicit ``psd``, else
the convention's: ``"cgm"`` applies the native single-fit rule of
:func:`powermean.inference.psd.adjust_psd` in the native standardized frame and in the
sequence of the convention in force (the author's third-round D4 answer of 17 October
2026), keeps the raw matrix, components, frame and replaced eigenvalues, reads the
standard errors from the FINAL reported matrix's diagonal, and issues the approved
notes ``covariance.psd_adjusted`` (active) and ``covariance.indefinite`` (a final
matrix that is not positive semidefinite; no second repair); ``"none"`` leaves the raw
estimate, whose negative variance gives a missing standard error.  DDG and one-way
requests are never adjusted.  The covariance of ``theta`` is never adjusted, and the
reported matrix must be representable for an adjusted request (``FloatingPointError``
otherwise, with nothing replaced).

Frame and sequence (file 04, Sections 2.1.1 and 2.1.2).  The frame scales are the
native unweighted row-sample standard deviations, floored at ``1e-3``, of the user's
regressor columns as supplied (the retained unscaled reported columns: the scaled
design times its power-of-two column scale, exactly) on the scale sample, which on the
supported domain is the estimation sample, taken here as the active rows of the final
sample (rows of positive weight, one row per compressed row whatever its frequency
count); the reported intercept has scale exactly one.  The record keeps the scales, the
deviations, the floor flags, the row count and the sample fingerprint
(:class:`FrameRecord`).  The sequence is the convention's, read from the resolved
record by its origin (:func:`powermean.inference.ssc.sequence_of`): ``"legacy"`` under
the ``"stata"`` preset put in force by its name (an explicit ``"stata"``, the default,
or inherited from the retained initial request, whose record holds that name),
``"modern"`` otherwise, every custom record included whatever its values; the frame
record names the convention as it was put in force.  For the legacy sequence of an
absorbed fit, whose reported coefficients hold no intercept, the private reporting
constant of Section 2.1.3 enters the frame matrix: its influence row is the
weighted-mean functional of the retained nuisance geometry at the same fitted point
(:mod:`powermean.inference.absorbed_constant`, the staged weights being the expected
curvature of the retained rows: true weights times the IRLS working weight, ``mu`` at
``tau = 1``), the raw port forms its variance
and cross-covariances beside the slopes' retained influence rows with the same cluster
totals, the convention's factor is applied once by the same owner, the reporting map
once with the constant at scale one, and the row is retained in the adjustment record,
never reported.  The reported intercept is the column of ones of the retained unscaled
no-FE design (the package's own intercept rule, ``powermean.solve.starts``); absorbed
fits report none, since a constant column is absorbed by the effects
(``powermean.data.collinearity``).  A no-FE fit without an intercept under the legacy
sequence has no nuisance geometry and forms no constant row (a held domain of Section
2.1.4, recorded as such).  Nothing of the fit-time gate, the initial cache or the
one-dimension path changes, and a refusal leaves the retained state as it is.

Warnings at the composition boundary.  The frozen raw port warns about its RAW
estimate as it forms it ("No pseudoinverse, zero fallback, or PSD correction was
applied"), which is accurate for a raw output and false for an adjusted one.  The
multiway path therefore records the port's diagnostic warnings of that one call
(:func:`_raw_multiway_estimate`) and reissues them unchanged whenever the reported
matrix is the raw estimate (``"psd": "none"``, the ``"none"`` preset, DDG, a
``FloatingPointError`` refusal, or a ``"cgm"`` treatment whose adjustment was
inactive); when the adjustment was active they are withheld and the approved notes
alone describe the reported matrix, the port's diagnostics of the raw estimate
staying in the record (``multiway.estimate.diagnostics``).  The port is unchanged,
no warning filter outside that call is touched and no class is suppressed.

What is distinguished: the sample's original ``positions`` (identity of the final
rows), the sampling units (the final rows of positive weight, ``units.identifiers``),
the raw ``weight_values`` and their frequency kind, and the statistical count ``N``
(the exact frequency total of the active rows, else their number, equal to the
sample's ``effective_n``).  The exact full ``K`` is the certificate's
``geometry.dimension``; the convention counts are recomputed for every request from
the grouping's blocks and the requested dimensions on the active rows.

Cache and discard (rules B10 and B11).  A robust or one-cluster request under a
convention with the ``"stata"`` values and the observed bread whose exact identity
equals the fit-time request is served from the retained initial cache, before and
after ``keep_influence=False``, whatever the origin of that convention: such a request
takes no D4 step, so no sequence enters its answer, and its factor and reference are
the values'.  Every other request first requires the retained influence
(``specification.influence_discarded`` after discard) and reads the retained observed
influence rows, or forms the expected bread from the guarded expected inputs on the
same full basis.  Nothing is solved, reselected or replayed; a refusal leaves the
envelope as it is.  The reporting map is applied once: the direct standard errors by
the order scale, the reported covariance by its range-safe entrywise map or its
recorded range error.  The ``ValueError`` guards on a missing grouping, geometry or
order scale, an inconsistent statistical count or cache count, and absent influence
or expected inputs restate invariants of the accepted retained records, which the
accepted builders cannot violate; they are not reachable by a test that forges no
retained state.

The candidate of a fit (``plan/evidence/M1_contract.txt``, rules B1, B3 and B12(a);
decision D65, Section 6(e)).  A cluster request of the expanded menu at a fit without
fixed effects is answered by the same composition at the influence record of a
certificate's fresh evaluation, before any result exists
(:func:`candidate_nofe_inference`): the counts at the evaluation's units, the
convention of the request at the fit (its explicit ``ssc``, else the default
``"stata"``; nothing is inherited at the fit), the observed influence rows of that
record, the port, the factor once, the reporting map once and D4's frame and sequence,
exactly as :func:`retained_nofe_inference` composes them after the fit.  The reported
scale of a solve reads its standard errors at every candidate it assesses, with D4's
notes withheld (``Reporting.notes``); the record of the fit forms them once, with its
notes.  The port's raw diagnostics keep their routing at every call.  A request
answered from the retained state after the fit never reads an expanded fit-time record
through the initial-cache rule of the first milestone: that record answers its own
request by its typed request and convention
(:mod:`powermean.results.active_covariance`).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from powermean.data.fingerprint import sample_fingerprint
from powermean.data.inference_conventions import (
    PSD_TREATMENTS,
    ConventionValues,
    PsdTreatment,
)
from powermean.data.inference_requests import (
    MULTIWAY_FORMS,
    ClusterRequest,
    Multiway,
    PairAdjustment,
)
from powermean.data.raw import Column
from powermean.data.request_values import OMITTED, Omitted, choice, given
from powermean.data.retained import OrderSample
from powermean.errors import CovarianceWarning, SpecificationError
from powermean.fe.admission_records import AdmissionWork
from powermean.fe.groups import Block, Grouping
from powermean.inference.absorbed_constant import (
    ConstantRow,
    _expected_slope_map_and_constant,
    _expected_within_rows,
    constant_influence,
)
from powermean.inference.absorbed_details import InferenceDetails, typed_details
from powermean.inference.absorbed_linear import (
    exact_coordinates,
    exact_count,
    exact_requested,
    fixest_count,
    fixest_rank,
    within_constant,
)
from powermean.inference.absorbed_rank import (
    AbsorbedCount,
    absorbed_count,
    exact_absorbed,
)
from powermean.inference.bread import (
    BREADS,
    Bread,
    bread_influence,
    same_point_influence,
)
from powermean.inference.contributions import (
    Influence,
    mapped_rows,
    statistical_count,
)
from powermean.inference.convention import ClusterCodes, Covariance, _active_codes
from powermean.inference.covariance_range import ScoreMap
from powermean.inference.dense_action import needs_orthogonal_action, orthogonal_rows
from powermean.inference.influence import moment_influence_map
from powermean.inference.multiway import (
    MultiwayCovariance,
    multiway_covariance,
    multiway_estimate,
)
from powermean.inference.psd import (
    FIXEST_TOL,
    FrameScales,
    PsdAdjustment,
    Sequence,
    adjust_psd,
    column_scales,
    reported_errors,
)
from powermean.inference.ssc import (
    STATA,
    AppliedConvention,
    ConventionCovariance,
    ResolvedConvention,
    apply_convention,
    convention_counts,
    direct_errors,
    primitive_estimate,
    resolve_convention,
    scaled_covariance,
)
from powermean.inference.vcov import CovarianceEstimate
from powermean.inference.vcov import CovarianceWarning as PortWarning
from powermean.inference.wz_covariance import retained_covariance_record
from powermean.inference.wz_operator import PairCovariance
from powermean.model.order_scale import OrderScale
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray
from powermean.results.absorbed_geometry_records import _OperationalBasisSnapshot
from powermean.results.absorbed_owned import _GeometryData
from powermean.results.absorbed_retained import RetainedAbsorbedEnvelope
from powermean.results.absorbed_scale_cache import RetainedInitialScaleCache
from powermean.results.cancelled_inference import retained_cancelled_inference
from powermean.results.cancelled_retained import RetainedCancelledEnvelope
from powermean.results.covariance import cluster_codes, frequency_of
from powermean.results.owned import _optional, owned_array
from powermean.results.retained import CovarianceRecord, RetainedFit
from powermean.results.saturated import saturated_certificate
from powermean.solve.absorbed_certificate_scale import CovarianceRequest
from powermean.systems.joint import JointEvaluation, JointReplay, SamplingUnits

IntegerArray = NDArray[np.integer[Any]]
MeatKind = Literal["robust", "cluster"]
ConstantBuilder = Callable[[Bread], ConstantRow]


@dataclass(frozen=True, eq=False)
class FrameRecord:
    """The frame of one D4 operation (file 04, Section 2.1.2), retained privately.

    Attributes
    ----------
    sequence : {"modern", "legacy", "fixest"}
        The signed-covariance adjustment sequence applied: ``"modern"`` (``reghdfe``
        full-matrix plus slope-block clipping), ``"legacy"`` (``ppmlhdfe`` full-frame
        clipping, with private reporting constant on absorbed fits), or ``"fixest"``
        (``1e-12`` eigenvalue floor on the reported matrix).
    convention : str
        The label of the convention in force that selected it.
    scales : array
        ``T``, one scale per reported coefficient (the intercept's exactly one).
    deviations : array
        The computed standard deviations before the floor (the intercept's zero).
    floored : array of bool
        Whether the floor was active for each reported coefficient.
    count : int
        ``N``, the rows of the scale sample.
    fingerprint : str
        The fingerprint of the sample whose rows entered the scales.
    constant : bool
        Whether the private reporting constant entered the frame matrix.
    constant_total : float or None
        The weight total of the constant's weighted mean, or ``None``.
    constant_diagnostics : tuple of str
        The port's diagnostics of the auxiliary augmented raw estimate that formed the
        constant's row (never the reported matrix's); empty without a constant.
    """

    sequence: Sequence
    convention: str
    scales: FloatArray
    deviations: FloatArray
    floored: NDArray[np.bool_]
    count: int
    fingerprint: str
    constant: bool
    constant_total: float | None
    constant_diagnostics: tuple[str, ...]

    def __post_init__(self) -> None:
        """Own the arrays."""
        object.__setattr__(self, "scales", owned_array(self.scales))
        object.__setattr__(self, "deviations", owned_array(self.deviations))
        object.__setattr__(
            self,
            "floored",
            np.frombuffer(np.asarray(self.floored, dtype=np.bool_).tobytes(), np.bool_),
        )


@dataclass(frozen=True)
class Reporting:
    """What the reporting step of a computed request needs, in lower-layer terms.

    ``order`` the order scale; ``intercept`` the index of the reported intercept or
    ``None``; ``columns`` the unscaled reported regressor columns of the active rows
    (the scale sample); ``fingerprint`` the sample's; ``active`` the positions of the
    active rows among the final rows; ``constant`` the builder of the private constant
    row of an absorbed fit under a bread, or ``None`` for a fit without nuisance
    geometry; ``notes`` whether decision D4's notes are issued when its adjustment is
    active or its final matrix indefinite (``False`` for the reported scale of a solve,
    whose fit-time record issues them once); ``reference`` the command the note of the
    adjustment names (:func:`_psd_reference`).
    """

    order: OrderScale
    intercept: int | None
    columns: FloatArray
    fingerprint: str
    active: IntegerArray
    constant: ConstantBuilder | None = None
    notes: bool = True
    reference: str = "ppmlhdfe"
    ordinary: bool = False
    score_map: ScoreMap | None = None


@dataclass(frozen=True)
class InferenceRequest:
    """One post-fit request on retained absorbed state, in lower-layer terms.

    Parameters
    ----------
    kind : {"robust", "cluster"}
        The robust estimator or clustering on the bound dimensions.
    clusters : tuple of ClusterCodes
        The bound dimensions, in the order of the request, repetitions kept, one
        integer code per final row of the sample; empty for ``"robust"``.
    ssc : str, ConventionValues or OMITTED
        The explicit convention, or :data:`OMITTED`.
    bread : {"observed", "expected"}
        The bread of the slope influence.
    inherited : ConventionValues, optional
        A private declaration of the fit's custom record: inherited and custom
        whatever its values, so it never selects the legacy sequence (file 04, Section
        2.1.4).  ``None`` reads the retained initial request, whose record holds its
        convention by name, the ``"stata"`` preset.
    multiway : {"cgm", "ddg"} or OMITTED
        The multiway form of a cluster request (the approved key ``multiway``);
        omitted, the signed form with two or more dimensions.  Given, the request
        takes the multiway path whatever its number of dimensions.
    psd : {"cgm", "none", "fixest"} or OMITTED
        Decision D4's treatment for this request (the approved key ``psd``), valid on
        a signed multiway request only: two or more dimensions, not ``"ddg"``
        (``specification.conflicting`` otherwise, as the approved parser refuses it).
        Omitted, the convention in force decides.
    """

    kind: MeatKind
    clusters: tuple[ClusterCodes, ...] = ()
    ssc: str | ConventionValues | Omitted = OMITTED
    bread: Bread = "observed"
    inherited: ConventionValues | None = None
    multiway: Multiway | Omitted = OMITTED
    psd: PsdTreatment | Omitted = OMITTED
    adjustment: PairAdjustment | Omitted = OMITTED

    def __post_init__(self) -> None:
        """Check the kind, the bound dimensions, the bread, the form and ``psd``."""
        if self.kind not in ("robust", "cluster"):
            raise ValueError("kind must be 'robust' or 'cluster'")
        clusters = tuple(self.clusters)
        if any(type(c) is not ClusterCodes for c in clusters):
            raise TypeError("clusters must be ClusterCodes records")
        if (self.kind == "cluster") != bool(clusters):
            raise ValueError(
                "a cluster request names its dimensions; a robust one none"
            )
        object.__setattr__(self, "clusters", clusters)
        if self.bread not in BREADS:
            raise ValueError("bread must be 'observed' or 'expected'")
        if self.inherited is not None and type(self.inherited) is not ConventionValues:
            raise TypeError("inherited must be a ConventionValues or None")
        if given(self.multiway):
            if not clusters:
                raise ValueError("multiway belongs to a cluster request")
            form = choice("multiway", self.multiway, MULTIWAY_FORMS)
            object.__setattr__(self, "multiway", form)
        if given(self.psd):
            if not clusters:
                raise ValueError("psd belongs to a cluster request")
            psd = choice("psd", self.psd, PSD_TREATMENTS)
            object.__setattr__(self, "psd", psd)
            if not self.signed:
                second = (
                    "one cluster dimension" if len(clusters) < 2 else "multiway='ddg'"
                )
                raise SpecificationError(
                    "specification.conflicting",
                    {"first": f"psd={psd!r}", "second": second},
                )

        if given(self.adjustment):
            parsed = ClusterRequest(
                tuple(c.name for c in clusters),
                self.multiway,
                self.psd,
                self.adjustment,
            )
            object.__setattr__(self, "adjustment", parsed.adjustment)

    @classmethod
    def from_cluster_request(
        cls,
        request: ClusterRequest,
        clusters: tuple[ClusterCodes, ...],
        *,
        ssc: str | ConventionValues | Omitted = OMITTED,
        bread: Bread = "observed",
        inherited: ConventionValues | None = None,
    ) -> InferenceRequest:
        """Bind the approved parser's record to dimensions already bound to the rows.

        ``clusters`` names the request's dimensions in its order, repetitions kept;
        another sequence of names is refused.  The parser owns the spellings; this
        binding adds none.
        """
        if type(request) is not ClusterRequest:
            raise TypeError("request must be a ClusterRequest")
        bound = tuple(clusters)
        if any(type(c) is not ClusterCodes for c in bound):
            raise TypeError("clusters must be ClusterCodes records")
        if tuple(c.name for c in bound) != request.dimensions:
            raise ValueError("the bound dimensions must be the request's, in order")
        return cls(
            "cluster",
            bound,
            ssc,
            bread,
            inherited,
            request.multiway,
            request.psd,
            request.adjustment,
        )

    @property
    def form(self) -> Multiway:
        """The multiway form in force: the explicit one, else ``"cgm"``."""
        return "cgm" if isinstance(self.multiway, Omitted) else self.multiway

    @property
    def signed(self) -> bool:
        """Whether the request is signed multiway: two or more dimensions, not DDG."""
        return len(self.clusters) >= 2 and self.form == "cgm"

    @property
    def multiway_path(self) -> bool:
        """Whether the multiway kernel answers: several dimensions, or a given form."""
        return len(self.clusters) >= 2 or given(self.multiway)

    @property
    def label(self) -> str:
        """The request as a caller would write it, for a refusal."""
        if self.kind == "robust":
            head = "vcov('robust'"
        else:
            dims = ", ".join(repr(c.name) for c in self.clusters)
            head = f"vcov(cluster={dims}"
        ssc = "" if isinstance(self.ssc, Omitted) else f", ssc={self.ssc!r}"
        form = "" if isinstance(self.multiway, Omitted) else f", multiway={self.form!r}"
        psd = "" if isinstance(self.psd, Omitted) else f", psd={self.psd!r}"
        adjustment = (
            ""
            if isinstance(self.adjustment, Omitted)
            else f", adjustment={self.adjustment!r}"
        )
        return f"{head}{form}{psd}{adjustment}{ssc}, bread={self.bread!r})"


@dataclass(frozen=True, eq=False)
class RetainedInference:
    """The answer to one request: convention, counts, covariance and reported scale.

    Attributes
    ----------
    request : InferenceRequest
        The request.
    applied : AppliedConvention
        The convention in force, its source, the counts (``N``, ``K``, ``K_reference``,
        ``K_factor``, the nested adjustment, ``G`` per dimension), the factor with its
        owner and the reference.
    absorbed : AbsorbedCount or None
        The per-block convention count of this request, or ``None`` without fixed
        effects.
    bread : {"observed", "expected"}
        The bread used.
    covariance : ConventionCovariance or None
        The covariance of ``theta`` formed here; ``None`` when served from the cache.
    theta_covariance : array
        The covariance of ``theta``, the factor applied once, owned.
    standard_errors : array
        The direct reported standard errors, owned.
    reported_covariance : array or None
        The reported covariance, or ``None`` with ``covariance_error`` set.
    covariance_error : str or None
        The range error of the reported covariance, if any.
    gamma : array
        The selected point ``theta``, owned.
    from_initial_cache : bool
        Whether the retained initial cache answered the request.
    count, active_rows, stored_rows : int
        ``N``; the rows of positive weight; the final stored rows of the sample.
    multiway : MultiwayCovariance or None
        The multiway record (form, dimensions, components, factors, the raw port
        estimate) when the multiway kernel answered; ``None`` otherwise.  Exactly one
        of ``covariance`` and ``multiway`` is set for a computed request.
    psd : {"cgm", "none", "fixest"} or None
        The D4 treatment resolved for a signed multiway request (the request's
        explicit ``psd``, else the convention's); ``None`` where D4 does not apply.
    adjustment : PsdAdjustment or None
        The record of the D4 operation when it was applied (``psd`` ``"cgm"`` or
        ``"fixest"``, the latter ``fixest``'s rule on the reported matrix): the raw
        reported matrix, the frame matrix, the eigenvalues replaced, the final matrices
        and their diagnostics.  ``reported_covariance`` is then its ``adjusted`` matrix
        and ``standard_errors`` are read from that matrix's diagonal;
        ``theta_covariance`` stays the raw factor-scaled covariance of ``theta``.
    intercept : int or None
        The index of the reported intercept used by the intercept-block rule, or
        ``None`` where none is reported.
    work : AdmissionWork or None
        Actual cancelled inference calls through assembly; absent on existing routes.
        The fit envelope carries the complete lifecycle ledger.
    frame : FrameRecord or None
        The frame and sequence of the D4 operation when it was applied: the scales,
        their provenance and the private constant's record; ``None`` otherwise.
    """

    request: InferenceRequest
    applied: AppliedConvention
    absorbed: AbsorbedCount | None
    bread: Bread
    covariance: ConventionCovariance | None
    theta_covariance: FloatArray
    standard_errors: FloatArray
    reported_covariance: FloatArray | None
    covariance_error: str | None
    gamma: FloatArray
    from_initial_cache: bool
    count: int
    active_rows: int
    stored_rows: int
    multiway: MultiwayCovariance | None = None
    psd: PsdTreatment | None = None
    adjustment: PsdAdjustment | None = None
    intercept: int | None = None
    frame: FrameRecord | None = None
    work: AdmissionWork | None = None
    wz: PairCovariance | None = None
    cell: Literal["raw", "scaled"] | None = None

    def __post_init__(self) -> None:
        """Own the arrays."""
        object.__setattr__(self, "theta_covariance", owned_array(self.theta_covariance))
        object.__setattr__(self, "standard_errors", owned_array(self.standard_errors))
        object.__setattr__(
            self, "reported_covariance", _optional(self.reported_covariance)
        )
        object.__setattr__(self, "gamma", owned_array(self.gamma))

    @property
    def degenerate(self) -> bool:
        """Whether a reported standard error is exactly zero (decision D49)."""
        return bool((self.standard_errors == 0.0).any())

    @property
    def adjusted(self) -> bool:
        """Whether the D4 adjustment was active on this request's reported matrix."""
        return self.adjustment is not None and self.adjustment.active

    def require_reported_covariance(self) -> FloatArray:
        """The reported covariance, or ``FloatingPointError`` with the range error."""
        if self.reported_covariance is None:
            raise FloatingPointError(
                self.covariance_error or "the reported covariance is not representable"
            )
        return owned_array(self.reported_covariance)


# ------------------------------------------------------------------ extraction


def _sampling_units(envelope: RetainedAbsorbedEnvelope) -> SamplingUnits:
    """The sample's sampling units: the final rows of positive weight."""
    return envelope.sample.units


def _active_cluster_codes(
    request: InferenceRequest, units: SamplingUnits
) -> tuple[tuple[str, IntegerArray], ...]:
    """The codes of each bound dimension on the active rows, checked as accepted.

    A dimension with fewer than two clusters on the active rows is refused by name,
    with the refusal of the fit (``specification.invalid_value``).
    """
    found = []
    for cluster in request.clusters:
        if cluster.codes.shape == (units.nobs,):
            active = cluster.codes[units.identifiers]
            if not active.size or not bool((active != active[0]).any()):
                raise SpecificationError(
                    "specification.invalid_value",
                    {
                        "argument": "cluster",
                        "value": cluster.name,
                        "valid": "at least two clusters on the estimation sample",
                    },
                )
        found.append((cluster.name, _active_codes(cluster, units)))
    return tuple(found)


def _blocks(
    envelope: RetainedAbsorbedEnvelope, active: IntegerArray
) -> tuple[tuple[str, IntegerArray], ...]:
    """The retained blocks' codes on the active rows, in their order.

    Read from the sample's internal final view: only the codes are read, and the
    row selection copies them.  The public ``grouping`` would materialize every
    level label afresh (about 1.5 s on 500,000 rows with 250,000 pair levels).
    """
    grouping = envelope.sample._final_grouping
    if grouping is None:
        raise ValueError("the retained sample holds no fixed-effect grouping")
    return tuple((block.name, block.codes[active]) for block in grouping.blocks)


def _statistical_count(envelope: RetainedAbsorbedEnvelope, active: IntegerArray) -> int:
    """``N`` of the active rows, equal to the sample's ``effective_n``."""
    weights = envelope.sample.weight_values
    count = statistical_count(weights[active], frequency=envelope.sample.frequency)
    if count != envelope.sample.effective_n:
        raise ValueError("the active rows do not give the sample's statistical count")
    return count


def _cache_request(
    request: InferenceRequest, envelope: RetainedAbsorbedEnvelope
) -> CovarianceRequest:
    """The request in the accepted fit-time form, bound to the sample's positions."""
    if request.kind == "robust":
        return CovarianceRequest("robust")
    cluster = request.clusters[0]
    return CovarianceRequest(
        "cluster", cluster.name, cluster.codes, envelope.sample.positions
    )


def _cluster_cache_matches(
    request: InferenceRequest,
    initial: RetainedInitialScaleCache,
    envelope: RetainedAbsorbedEnvelope,
) -> bool:
    """Match exact dimensions, aligned codes and requested multiway form."""
    if request.adjustment != initial.request.adjustment:
        return False
    init_clusters = initial.request.clusters
    if len(request.clusters) != len(init_clusters):
        return False
    if initial.request.positions is None or not np.array_equal(
        initial.request.positions, envelope.sample.positions
    ):
        return False
    for rc, (ic_name, ic_codes) in zip(request.clusters, init_clusters, strict=True):
        if rc.name != ic_name or not np.array_equal(rc.codes, ic_codes):
            return False
    init_uses_mw = len(init_clusters) >= 2 or initial.request.multiway is not OMITTED
    if request.multiway_path != init_uses_mw:
        return False
    if request.multiway_path:
        init_form = (
            "cgm" if initial.request.multiway is OMITTED else initial.request.multiway
        )
        if request.form != init_form:
            return False
    return True


def _applied_cache_matches(
    request: InferenceRequest, applied: AppliedConvention, det: InferenceDetails
) -> bool:
    """The same values, D4 sequence and exact request-specific counts."""
    if applied.convention.values != det.applied.convention.values:
        return False
    psd = _resolved_psd(request, applied)
    if psd != det.psd:
        return False
    if psd == "cgm" and applied.sequence != det.applied.sequence:
        return False
    if det.count != applied.counts.count or det.applied.counts != applied.counts:
        raise ValueError(
            "the retained initial cache does not hold the request's counts"
        )
    return True


def _cache_matches(
    request: InferenceRequest,
    applied: AppliedConvention,
    envelope: RetainedAbsorbedEnvelope,
) -> RetainedInitialScaleCache | None:
    """The initial cache when the request is exactly the fit-time one, else ``None``."""
    initial = envelope.initial_scale
    if initial is None or initial.request.kind != request.kind:
        return None
    if initial.request.bread != request.bread:
        return None
    if initial.details is None:
        if (
            request.bread != "observed"
            or applied.convention.values != STATA
            or request.multiway_path
        ):
            return None
        if _cache_request(request, envelope).identity() != initial.request.identity():
            return None
        cached = initial.covariance
        expected = applied.factor
        assert expected is not None
        if type(cached) is not Covariance or (cached.factor, cached.count) != (
            expected.value,
            applied.counts.count,
        ):
            raise ValueError(
                "the retained initial cache does not hold the request's counts"
            )
        return initial
    det = typed_details(initial.details)
    if request.kind == "cluster" and (
        not _cluster_cache_matches(request, initial, envelope)
    ):
        return None
    return initial if _applied_cache_matches(request, applied, det) else None


def _influence_rows(
    envelope: RetainedAbsorbedEnvelope, bread: Bread, *, legacy_constant: bool
) -> tuple[FloatArray, ConstantBuilder | None]:
    """The slope rows and, for legacy CGM, a same-point constant builder."""
    if envelope.convergence is not None:
        rows, constant = envelope.convergence.influence_rows(
            envelope, bread, legacy_constant=legacy_constant
        )
        if constant is None:
            return rows, None
        prepared = constant
        return rows, lambda _: prepared
    if bread == "observed" or _linear_absorbed(envelope):
        # The linear equation has one curvature: both breads are the same matrix.
        found = envelope.observed_influence
        if found is None:
            raise ValueError(
                "observed influence rows were not formed for this candidate"
            )
        return found, _constant_builder(envelope) if legacy_constant else None
    compact = RetainedAbsorbedEnvelope._certificate_data(envelope)
    point = envelope.selected_point
    inputs = None
    if (
        compact is not None
        and type(compact.basis) is _OperationalBasisSnapshot
        and type(compact.geometry) is _GeometryData
        and compact.rows is not None
        and point is not None
    ):
        envelope.require_influence("expected_information")
        design, row_snapshot = compact.geometry.design, compact.rows
        snapshot, inner = compact.basis.grouping, point.inner
        curvature = row_snapshot._expected_curvature()
        scores = row_snapshot._b
    else:
        inputs = envelope.expected_inputs()
        if inputs is None:
            raise ValueError(
                "expected-information inputs were not formed for this candidate"
            )
        design, scores = inputs._design, inputs.rows._b
        snapshot, inner = inputs.basis._grouping, inputs.point.inner
        curvature = inputs.expected_curvature()
    try:
        # Absorption needs positions and integer codes. Reconstruct those
        # without replaying the retained exact basis or expanding row labels.
        grouping = Grouping(
            tuple(
                Block(
                    block.name,
                    block._codes,
                    block._counts,
                    Column(np.arange(block.n_levels)),
                )
                for block in snapshot.blocks
            ),
            snapshot._positions,
        )
        within = _expected_within_rows(
            design,
            grouping,
            scores,
            curvature,
            inner,
            legacy_constant=legacy_constant,
        )
    except (ValueError, MemoryError):
        within = None
    if within is not None:
        rows, constant = within
        if constant is None:
            return rows, None
        ready = constant
        return rows, lambda _: ready

    if inputs is None:
        inputs = envelope.expected_inputs()
        assert inputs is not None
    basis, _, hessian = inputs._assembly(curvature=curvature)
    if not legacy_constant:
        computed = same_point_influence(
            design, basis, scores, hessian, bread="expected"
        )
        return computed.influence, None

    columns, constant = _expected_slope_map_and_constant(
        design, basis, scores, hessian, curvature
    )
    del inputs

    if constant is not None:
        # Keep only the influence rows and the constant's record during clustering.
        del hessian, curvature
        rows = bread_influence(design, basis, scores, columns)
        ready = constant
        return rows, lambda _: ready

    def build(_bread: Bread) -> ConstantRow:
        return constant_influence(design, basis, scores, hessian, curvature)

    return bread_influence(design, basis, scores, columns), build


# ------------------------------------------------------------ no-FE extraction


def _checked_nofe(
    retained: object, request: object
) -> tuple[RetainedFit, InferenceRequest]:
    """The types, and a certified no-FE point with an evaluation (``K > 0``)."""
    if type(retained) is not RetainedFit:
        raise TypeError("retained must be a RetainedFit")
    if type(request) is not InferenceRequest:
        raise TypeError("request must be an InferenceRequest")
    if not retained.admitted or retained.theta is None:
        raise ValueError("no selected point was certified for this candidate")
    evaluation = retained.evaluation
    if evaluation is None:
        if not retained.keep_influence:
            raise SpecificationError("specification.influence_discarded", {"request": request.label})
        raise ValueError("the fitted point retains no evaluation for this candidate")
    n_slopes = retained.sample.data.nparams
    size_matches = (
        evaluation.gamma.shape == (n_slopes,)
        if isinstance(evaluation, JointReplay)
        else evaluation.bread.shape == (n_slopes, n_slopes)
    )
    if n_slopes < 1 or not size_matches:
        raise ValueError("the model has no parameters (K = 0)")
    return retained, request


def _nofe_intercept(sample: OrderSample) -> int | None:
    """The reported intercept of a no-FE fit: the column of ones of its design.

    The package's own intercept rule (``powermean.solve.starts``): a column that holds
    one in every retained row of the unscaled design; the first such column where
    several would (collinearity leaves one), ``None`` where there is none.
    """
    design = sample.data.design
    for column in range(design.shape[1]):
        if np.all(design[:, column] == 1.0):
            return column
    return None


def _nofe_counts(
    sample: OrderSample,
    units: SamplingUnits,
    weights: FloatArray,
    request: InferenceRequest,
    inherited: ConventionValues | ResolvedConvention | None,
) -> tuple[AppliedConvention, tuple[tuple[str, IntegerArray], ...], int, bool]:
    """Convention, counts and factors of a no-FE request at the units of its point.

    ``units`` and ``weights`` are those of the evaluation of the point: the
    certificate's after the fit, the candidate's at the fit; ``inherited`` the fit's
    convention in force after the fit, ``None`` at the fit.
    """
    active = units.identifiers
    data = sample.data
    frequency = frequency_of(sample)
    count = statistical_count(data.weight_values[active], frequency=frequency)
    if count != sample.effective_n or not np.array_equal(
        data.weight_values[active], weights
    ):
        raise ValueError("the active rows do not give the sample's statistical count")
    codes = _active_cluster_codes(request, units)
    groups = [int(np.unique(c).size) for _, c in codes]
    counts = convention_counts(count, data.nparams, data.nparams, None, groups)
    resolved = resolve_convention(request.ssc, inherited)
    applied = apply_convention(resolved, counts, kind=request.kind)
    return applied, codes, count, frequency


def _nofe_reporting(
    sample: OrderSample, active: IntegerArray, *, notes: bool = True
) -> Reporting:
    """The reporting map of a no-FE sample: its scale, intercept and scale sample."""
    data = sample.data
    return Reporting(
        sample.order_scale,
        _nofe_intercept(sample),
        owned_array(data.design[active]),
        sample_fingerprint(data),
        active,
        notes=notes,
    )


def _nofe_cache_matches(
    request: InferenceRequest,
    applied: AppliedConvention,
    retained: RetainedFit,
) -> CovarianceRecord | None:
    """The default record when a no-FE request is the fit-time one, else ``None``.

    The initial-cache rule of the first milestone: a robust or one-way request under
    the ``"stata"`` values.  An expanded fit-time record (one that holds its typed
    answer) is never read through it: it answers its own request by its typed request
    and convention, before this adapter is reached.
    """
    # The public covariance dispatcher answers saturation before this adapter.
    default = cast("CovarianceRecord | None", retained.default)
    if (
        default is None
        or default.answer is not None
        or request.bread != "observed"
        or applied.convention.values != STATA
        or request.multiway_path
    ):
        return None
    if request.kind == "robust":
        if default.kind != "robust" or default.cluster is not None:
            return None
    else:
        cluster = request.clusters[0]
        if (
            default.kind != "cluster"
            or default.cluster != cluster.name
            or cluster.name not in retained.sample.metadata
        ):
            return None
        bound = cluster_codes(retained.sample, cluster.name)
        if not np.array_equal(cluster.codes, bound.codes):
            return None
    expected = applied.factor
    assert expected is not None
    expected_clusters = applied.counts.clusters[0] if applied.counts.clusters else None
    if type(default) is not CovarianceRecord or (
        default.factor,
        default.count,
        default.clusters,
    ) != (expected.value, applied.counts.count, expected_clusters):
        raise ValueError(
            "the retained initial cache does not hold the request's counts"
        )
    return default


def _nofe_influence_rows(
    retained: RetainedFit,
    bread: Bread,
) -> tuple[FloatArray, ScoreMap | None]:
    """The active influence rows of a certified no-FE fit under ``bread``."""
    evaluation = retained.evaluation
    stored_expected = (
        isinstance(evaluation, JointReplay)
        and retained.inference.bread == "expected"
    )
    influence = retained.observed_influence if stored_expected and bread == "observed" else retained.influence
    if influence is None or evaluation is None:
        raise ValueError("influence rows were not formed for this candidate")
    expected = stored_expected and bread == "expected"
    jacobian = -evaluation.information if expected else -evaluation.bread
    if not np.array_equal(influence.jacobian, jacobian):
        raise ValueError("the retained influence jacobian differs from its evaluated bread")
    if expected or bread == "observed" or not isinstance(evaluation, (JointEvaluation, JointReplay)):
        source = (
            (influence.contributions, influence.influence_map)
            if influence._direct_rows is None
            else None
        )
        return influence.covariance_rows(), source
    jacobian = evaluation.expected_jacobian
    expected_map = moment_influence_map(jacobian)
    if needs_orthogonal_action(jacobian, expected_map):
        active_design = retained.sample.design.matrix[evaluation.units.identifiers]
        direct = orthogonal_rows(active_design, evaluation, expected=True)
        if direct is not None:
            return _immutable(direct), None
    source = (evaluation.contributions, expected_map)
    return mapped_rows(*source), source


# --------------------------------------------------------------------- service


def _checked(
    envelope: object, request: object
) -> tuple[RetainedAbsorbedEnvelope, InferenceRequest]:
    """The types, and a selected point with slopes (``K > 0``)."""
    if type(envelope) is not RetainedAbsorbedEnvelope:
        raise TypeError("envelope must be a RetainedAbsorbedEnvelope or RetainedFit")
    if type(request) is not InferenceRequest:
        raise TypeError("request must be an InferenceRequest")
    if envelope.selected_point is None:
        raise ValueError("no selected point was certified for this candidate")
    if (
        RetainedAbsorbedEnvelope._certificate_data(envelope) is None
        and envelope.certificate is None
        and not _linear_absorbed(envelope)
        and not (envelope.convergence is not None and envelope.convergence.accepted)
    ):
        raise ValueError("no selected point was certified for this candidate")
    if envelope.empty:
        raise ValueError("the model has no slope parameters (K = 0)")
    return envelope, request


def _linear_absorbed(envelope: RetainedAbsorbedEnvelope) -> bool:
    """Whether the envelope is an accepted fixed-effect log-OLS fit by absorption.

    Owner's ruling 52: that fit holds no certificate; its counts are those of
    :mod:`powermean.inference.absorbed_linear`.
    """
    return bool(
        envelope.route == "linear"
        and envelope.certificate is None
        and envelope.accepted
    )


def _psd_reference(envelope: RetainedAbsorbedEnvelope) -> str:
    """The command the note ``covariance.psd_adjusted`` names for this fit.

    ``reghdfe`` for fixed-effect log-OLS, whose Stata counterpart it is; ``ppmlhdfe``
    for the other absorbed fits.
    """
    return "reghdfe" if envelope.route == "linear" else "ppmlhdfe"


def _counts(
    envelope: RetainedAbsorbedEnvelope, request: InferenceRequest
) -> tuple[
    AppliedConvention,
    AbsorbedCount,
    SamplingUnits,
    tuple[tuple[str, IntegerArray], ...],
]:
    """Convention, counts and factors of the request, from retained records alone."""
    units = _sampling_units(envelope)
    active = units.identifiers
    codes = _active_cluster_codes(request, units)
    blocks = _blocks(envelope, active)
    groups = [int(np.unique(c).size) for _, c in codes]
    inherited: ConventionValues | ResolvedConvention | None = request.inherited
    if inherited is None and envelope.initial_scale is not None:
        if envelope.initial_scale.details is not None:
            inherited = typed_details(envelope.initial_scale.details).applied.convention
        else:
            inherited = resolve_convention(envelope.initial_scale.request.convention)
    resolved = resolve_convention(request.ssc, inherited)
    if _linear_absorbed(envelope):
        # Fixed-effect log-OLS by absorption: fixest's default count (ruling 80), or
        # the exact ranks of the indicators where the convention asks (ruling 5).
        n_slopes = int(envelope.sample.n_slopes)
        every = np.arange(active.size, dtype=np.intp)
        clusters = [c for _, c in codes]
        if exact_requested(resolved):
            coordinates = exact_coordinates(
                [values for _, values in blocks],
                every,
                int(active.size),
                envelope._coordinates_memo(),
            )
            dimension = n_slopes + coordinates.rank
            absorbed = exact_count(blocks, clusters, every, coordinates)
        else:
            dimension = n_slopes + fixest_rank(blocks, every)
            absorbed = fixest_count(blocks, clusters, every)
    else:
        compact = RetainedAbsorbedEnvelope._certificate_data(envelope)
        if envelope.convergence is not None:
            n_slopes = envelope.sample.n_slopes
            n_effects = envelope.receipt.n_effects
            if n_effects is None:
                raise ValueError("the retained point has no fixed-effect dimension")
            dimension = n_slopes + n_effects
        elif (
            compact is not None
            and type(compact.basis) is _OperationalBasisSnapshot
            and type(compact.geometry) is _GeometryData
        ):
            n_slopes = int(compact.geometry.design.shape[1])
            dimension = n_slopes + int(compact.basis.selected.size)
        else:
            certificate = envelope.certificate
            assert certificate is not None
            geometry = certificate.geometry
            if geometry is None:
                raise ValueError(
                    "the certificate retains no geometry for this candidate"
                )
            n_slopes, dimension = geometry.n_slopes, geometry.dimension
        absorbed = exact_absorbed(
            absorbed_count(blocks, [c for _, c in codes]),
            lambda: blocks,
            dimension - n_slopes if active.size == units.nobs else None,
        )
    counts = convention_counts(
        _statistical_count(envelope, active),
        n_slopes,
        dimension,
        absorbed,
        groups,
    )
    applied = apply_convention(resolved, counts, kind=request.kind)
    return applied, absorbed, units, codes


def retained_convention(
    envelope: RetainedAbsorbedEnvelope, request: InferenceRequest,
) -> tuple[AppliedConvention, AbsorbedCount | None]:
    """Read request-specific counts and convention without computing inference."""
    applied, absorbed, _, _ = _counts(envelope, request)
    return applied, absorbed


# The treatments that adjust an indefinite signed multiway estimate: D4's native rule
# and ``fixest``'s (owner's ruling 84).
ADJUSTING: tuple[PsdTreatment, ...] = ("cgm", "fixest")


def psd_note(
    adjustment: PsdAdjustment, reference: str = "ppmlhdfe"
) -> dict[str, object]:
    """The fields of the note ``covariance.psd_adjusted``: the rule that was applied.

    The modern sequence follows reghdfe's slope-block replacement. The legacy
    clip uses the route's reference command. The fixest sequence names fixest.
    """
    if adjustment.sequence == "fixest":
        return {
            "count": adjustment.count,
            "repair": f"eigenvalue(s) below {FIXEST_TOL:g} were set to {FIXEST_TOL:g}",
            "reference": "fixest",
        }
    return {
        "count": adjustment.count,
        "repair": "negative eigenvalue(s) were set to zero",
        "reference": "reghdfe" if adjustment.sequence == "modern" else reference,
    }


def _resolved_psd(
    request: InferenceRequest, applied: AppliedConvention
) -> PsdTreatment | None:
    """D4's treatment for a signed multiway request: explicit, else the convention's."""
    if not request.signed:
        return None
    if given(request.psd):
        return cast("PsdTreatment", request.psd)
    return applied.psd


def _warn(identifier: str, fields: dict[str, object]) -> None:
    """Issue one approved covariance note (decision D65) to the caller."""
    warnings.warn(CovarianceWarning(identifier, fields), stacklevel=4)


def _raw_multiway_estimate(
    rows: FloatArray,
    codes: tuple[tuple[str, IntegerArray], ...],
    form: Multiway,
    *,
    ordinary: bool,
    applied: AppliedConvention,
    order: OrderScale | None = None,
    score_map: ScoreMap | None = None,
) -> tuple[CovarianceEstimate, list[warnings.WarningMessage]]:
    """The port's raw estimate, with its diagnostic warnings held for routing.

    The frozen port warns about its RAW estimate ("No pseudoinverse, zero fallback,
    or PSD correction was applied") as it forms it, before the separate D4 step of
    this module decides what the result reports.  The warnings of that one call are
    recorded here instead of being issued at once, and any warning of another class
    raised inside the call is reissued immediately; :func:`_route_port_warnings`
    reissues the port's own diagnostics unchanged once the reported matrix is known
    to be the raw estimate, and withholds them when the D4 adjustment was active, in
    which case they do not describe the reported matrix and the approved notes
    (``covariance.psd_adjusted``, ``covariance.indefinite``) do.  The port's
    diagnostics themselves stay in the record (``estimate.diagnostics``).  No
    filter outside this call is changed and nothing is suppressed globally.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PortWarning)
        estimate = multiway_estimate(
            rows,
            codes,
            form=form,
            ordinary=ordinary,
            applied=applied,
            order=order,
            score_map=score_map,
        )
    held: list[warnings.WarningMessage] = []
    for item in caught:
        if isinstance(item.message, PortWarning):
            held.append(item)
        else:
            warnings.warn(item.message, stacklevel=3)
    return estimate, held


def _route_port_warnings(
    held: list[warnings.WarningMessage], adjustment: PsdAdjustment | None
) -> None:
    """Reissue the port's raw diagnostics unless the D4 adjustment was active."""
    if adjustment is not None and adjustment.active:
        return  # the reported matrix is adjusted: the approved notes describe it
    for item in held:
        warnings.warn(item.message, stacklevel=3)


def _identity_scales(size: int, reporting: Reporting) -> FrameScales:
    """The frame of fixest's rule: every scale one, none computed (deviation zero)."""
    return FrameScales(
        scales=owned_array(np.ones(size)),
        deviations=owned_array(np.zeros(size)),
        floored=np.zeros(size, dtype=np.bool_),
        count=int(reporting.active.size),
    )


def _frame_scales(reporting: Reporting) -> FrameScales:
    """The frame scales of the reported coefficients: the columns', the intercept's one.

    The native standard deviations of the unscaled reported columns on the scale
    sample (``column_scales``); the reported intercept, when one is reported, takes
    the scale exactly one and is not computed (file 04, Section 2.1.2).
    """
    columns, index = reporting.columns, reporting.intercept
    size = columns.shape[1]
    keep = np.array([j != index for j in range(size)])
    found = column_scales(columns[:, keep])
    scales, deviations = np.ones(size), np.zeros(size)
    floored = np.zeros(size, dtype=bool)
    scales[keep], deviations[keep] = found.scales, found.deviations
    floored[keep] = found.floored
    return FrameScales(
        scales=owned_array(scales),
        deviations=owned_array(deviations),
        floored=np.frombuffer(floored.tobytes(), dtype=np.bool_),
        count=found.count,
    )


def _constant_row(
    reporting: Reporting,
    common: tuple[InferenceRequest, AppliedConvention, AbsorbedCount | None, Bread],
    rows: FloatArray,
    codes: tuple[tuple[str, IntegerArray], ...],
) -> tuple[FloatArray, ConstantRow, tuple[str, ...]]:
    """The private constant's raw reported row beside the slopes (Section 2.1.3).

    The constant's influence row on the active rows is appended to the slopes'
    retained rows; the raw port forms the augmented signed estimate with the same
    cluster totals, the convention's factor is applied once by its owner, and the
    reporting map once with the constant at scale one.  Returns the constant's raw
    reported cross-covariances followed by its variance, the constant's record and the
    port's diagnostics of the auxiliary estimate (which never describe the reported
    matrix and are not issued).
    """
    request, applied, bread = common[0], common[1], common[3]
    assert reporting.constant is not None
    constant = reporting.constant(bread)
    augmented = np.column_stack([rows, constant.influence[reporting.active]])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", PortWarning)
        estimate = multiway_estimate(augmented, codes, form=request.form)
    scaled = multiway_covariance(
        estimate, applied, form=request.form, dimensions=[n for n, _ in codes]
    )
    order = reporting.order
    full = OrderScale(order.omega, np.append(order.scale, 1.0))
    reported = full.covariance(scaled.covariance)
    size = rows.shape[1]
    row = np.append(reported[size, :size], reported[size, size])
    return owned_array(row), constant, tuple(estimate.diagnostics)


def _adjusted(
    reported: FloatArray | None,
    error: str | None,
    reporting: Reporting,
    *,
    scales: FrameScales,
    sequence: Sequence,
    constant: FloatArray | None,
) -> PsdAdjustment:
    """The D4 operation on the reported matrix, which must be representable.

    Its notes are issued where ``reporting`` asks for them (``Reporting.notes``).
    """
    if reported is None:
        raise FloatingPointError(
            (error or "the reported covariance is not representable")
            + "; the eigenvalue adjustment acts on the reported "
            "covariance and nothing replaces it"
        )
    adjustment = adjust_psd(
        reported,
        intercept=reporting.intercept,
        scales=scales.scales,
        sequence=sequence,
        constant=constant,
    )
    if not reporting.notes:
        return adjustment
    if adjustment.active:
        _warn("covariance.psd_adjusted", psd_note(adjustment, reporting.reference))
    if adjustment.final_indefinite:
        _warn(
            "covariance.indefinite",
            {
                "method": "adjusted signed multiway",
                "minimum": adjustment.final_minimum,
            },
        )
    return adjustment


def _frame_step(
    common: tuple[InferenceRequest, AppliedConvention, AbsorbedCount | None, Bread],
    reporting: Reporting,
    reported: FloatArray | None,
    error: str | None,
    *,
    rows: FloatArray,
    codes: tuple[tuple[str, IntegerArray], ...],
    psd: PsdTreatment = "cgm",
) -> tuple[PsdAdjustment, FrameRecord]:
    """The frame, the sequence, the private constant where it belongs, the operation.

    ``psd="fixest"`` is ``fixest``'s rule on the reported matrix: the identity frame
    (every scale one, no scale computed), no private constant.
    """
    applied = common[1]
    sequence: Sequence = "fixest" if psd == "fixest" else applied.sequence
    scales = (
        _identity_scales(0 if reported is None else reported.shape[0], reporting)
        if sequence == "fixest"
        else _frame_scales(reporting)
    )
    constant: FloatArray | None = None
    record: ConstantRow | None = None
    diagnostics: tuple[str, ...] = ()
    if (
        sequence == "legacy"
        and reporting.intercept is None
        and reporting.constant is not None
    ):
        constant, record, diagnostics = _constant_row(reporting, common, rows, codes)
    adjustment = _adjusted(
        reported, error, reporting, scales=scales, sequence=sequence, constant=constant
    )
    frame = FrameRecord(
        sequence=sequence,
        convention=applied.convention.label,
        scales=scales.scales,
        deviations=scales.deviations,
        floored=scales.floored,
        count=scales.count,
        fingerprint=reporting.fingerprint,
        constant=record is not None,
        constant_total=None if record is None else record.total,
        constant_diagnostics=diagnostics,
    )
    return adjustment, frame


def _computed_inference(
    common: tuple[InferenceRequest, AppliedConvention, AbsorbedCount | None, Bread],
    tail: tuple[int, int, int],
    gamma: FloatArray,
    rows: FloatArray,
    weights: FloatArray,
    *,
    frequency: bool,
    codes: tuple[tuple[str, IntegerArray], ...],
    reporting: Reporting,
) -> RetainedInference:
    """Compute the uncached covariance and map it once to the reported scale.

    One dimension without an explicit form takes the accepted M1.16 composition; the
    multiway path (module docstring) takes the port's raw multiway estimate and the
    convention's factors once, then the separate D4 step, in the frame and the sequence
    of the convention in force, on the reported matrix of a signed request whose
    resolved treatment is ``"cgm"``.
    """
    request, applied = common[0], common[1]
    order, intercept = reporting.order, reporting.intercept
    ordinary, score_map = reporting.ordinary, reporting.score_map
    covariance: ConventionCovariance | None = None
    multiway: MultiwayCovariance | None = None
    exact = None
    held: list[warnings.WarningMessage] = []
    if request.multiway_path:
        estimate, held = _raw_multiway_estimate(
            rows,
            codes,
            request.form,
            ordinary=ordinary,
            applied=applied,
            order=order,
            score_map=score_map,
        )
        multiway = multiway_covariance(
            estimate, applied, form=request.form, dimensions=[n for n, _ in codes]
        )
        theta_covariance = multiway.covariance
        exact = multiway.exact
    else:
        estimate = primitive_estimate(
            rows,
            weights,
            frequency=frequency,
            cluster=codes[0] if codes else None,
            ordinary=ordinary,
            order=order,
            score_map=score_map,
        )
        covariance = scaled_covariance(estimate, applied, ordinary=ordinary)
        theta_covariance = covariance.covariance
        exact = covariance.exact
    errors = (
        direct_errors(theta_covariance, order)
        if exact is None
        else exact.standard_errors(order)
    )
    reported: FloatArray | None = None
    error: str | None = None
    try:
        reported = (
            order.covariance(theta_covariance)
            if exact is None
            else exact.reported(order)
        )
    except FloatingPointError as exc:
        error = str(exc)
    psd = _resolved_psd(request, applied)
    adjustment: PsdAdjustment | None = None
    frame: FrameRecord | None = None
    if psd in ADJUSTING:
        try:
            adjustment, frame = _frame_step(
                common, reporting, reported, error, rows=rows, codes=codes, psd=psd
            )
        except FloatingPointError:
            _route_port_warnings(held, None)  # nothing was adjusted: raw diagnostics
            raise
        reported = adjustment.adjusted
        errors = reported_errors(reported)
    _route_port_warnings(held, adjustment)
    return RetainedInference(
        *common,
        covariance,
        theta_covariance,
        errors,
        reported,
        error,
        gamma,
        False,
        *tail,
        multiway=multiway,
        psd=psd,
        adjustment=adjustment,
        intercept=intercept if psd is not None else None,
        frame=frame,
    )


def retained_nofe_inference(
    retained: RetainedFit, request: InferenceRequest
) -> RetainedInference:
    """Answer ``request`` from the retained state of a certified no-FE fit."""
    retained, request = _checked_nofe(retained, request)
    assert retained.theta is not None
    evaluation = retained.evaluation
    assert evaluation is not None
    inherited: ConventionValues | ResolvedConvention | None = request.inherited
    default = cast("CovarianceRecord | None", retained.default)
    if inherited is None and default is not None:
        # the retained initial request's convention, by its recorded name: a preset
        inherited = resolve_convention(default.convention)
    applied, codes, count, frequency = _nofe_counts(
        retained.sample, evaluation.units, evaluation.weights, request, inherited
    )
    active = evaluation.units.identifiers
    common = (request, applied, None, request.bread)
    tail = (count, int(active.size), retained.sample.count)
    cached = _nofe_cache_matches(request, applied, retained)
    if cached is not None:
        return RetainedInference(
            *common,
            None,
            cached.theta,
            cached.standard_errors,
            cached.reported,
            None,
            retained.theta,
            True,
            *tail,
        )
    if not retained.keep_influence or retained.influence is None:
        raise SpecificationError(
            "specification.influence_discarded", {"request": request.label}
        )
    rows, score_map = _nofe_influence_rows(retained, request.bread)
    rep = _nofe_reporting(retained.sample, active)
    return _computed_inference(
        common,
        tail,
        retained.theta,
        rows,
        evaluation.weights,
        frequency=frequency,
        codes=codes,
        reporting=Reporting(
            rep.order,
            rep.intercept,
            rep.columns,
            rep.fingerprint,
            rep.active,
            rep.constant,
            rep.notes,
            rep.reference,
            ordinary=True,
            score_map=score_map,
        ),
    )


def candidate_nofe_inference(
    sample: OrderSample,
    influence: Influence,
    request: InferenceRequest,
    *,
    notes: bool = True,
) -> RetainedInference:
    """Answer a fit-time request at the influence record of one candidate.

    Parameters
    ----------
    sample : OrderSample
        The sample of the fit, whose rows the request's dimensions are bound to.
    influence : Influence
        The influence record of a certificate's fresh evaluation at the candidate
        under ``request.bread``, joint or linear.
    request : InferenceRequest
        A robust or cluster request with observed or expected bread, its dimensions
        bound to the sample's final rows; its convention is its explicit ``ssc``, else
        the default ``"stata"``: nothing is inherited at the fit.
    notes : bool, default True
        Whether decision D4's notes are issued; ``False`` for the reported scale of a
        solve, which assesses many candidates (module docstring).

    Returns
    -------
    RetainedInference
        The convention, the counts, the covariance, its reported matrix and standard
        errors, and the multiway and D4 records, by the composition of
        :func:`retained_nofe_inference`; no cache answers it.

    Raises
    ------
    TypeError, ValueError
        Another type; an influence record of other rows or weights than the sample's;
        the refusals of the composition.
    SpecificationError
        The refusals of the convention (``specification.no_residual_dof``,
        ``specification.invalid_value``).
    FloatingPointError
        A value that is not representable, the reported matrix of an adjusted request
        included.
    """
    if type(influence) is not Influence:
        raise TypeError("influence must be an Influence record")
    if type(request) is not InferenceRequest:
        raise TypeError("request must be an InferenceRequest")
    if influence.frequency != frequency_of(sample):
        raise ValueError("the influence record is not that of the sample")
    applied, codes, count, frequency = _nofe_counts(
        sample, influence.units, influence.weights, request, request.inherited
    )
    active = influence.units.identifiers
    score_map = (
        (influence.contributions, influence.influence_map)
        if influence._direct_rows is None
        else None
    )
    rep = _nofe_reporting(sample, active, notes=notes)
    return _computed_inference(
        (request, applied, None, request.bread),
        (count, int(active.size), sample.count),
        influence.gamma,
        influence.covariance_rows(),
        influence.weights,
        frequency=frequency,
        codes=codes,
        reporting=Reporting(
            rep.order,
            rep.intercept,
            rep.columns,
            rep.fingerprint,
            rep.active,
            rep.constant,
            rep.notes,
            rep.reference,
            ordinary=True,
            score_map=score_map,
        ),
    )


def nofe_convention(
    sample: OrderSample,
    units: SamplingUnits,
    weights: FloatArray,
    request: InferenceRequest,
) -> AppliedConvention:
    """The convention of a fit-time request applied to the counts of its rows.

    The active codes, counts and factors that :func:`candidate_nofe_inference` forms,
    at the sample's units and the raw weights of its active rows before any candidate
    exists, so that their refusals cost no solve (rule B12(a)); nothing is inherited
    at the fit.
    """
    if type(request) is not InferenceRequest:
        raise TypeError("request must be an InferenceRequest")
    return _nofe_counts(sample, units, weights, request, request.inherited)[0]


def _constant_builder(envelope: RetainedAbsorbedEnvelope) -> ConstantBuilder | None:
    """Build the absorbed constant for observed or linear-equation bread.

    The observed case uses the retained observed ``H`` and the staged expected
    curvature (true weights times the IRLS working weight) for the constant's
    functional. A nonlinear expected request shares its assembly in
    :func:`_influence_rows`.
    """
    if _linear_absorbed(envelope):
        # Fixed-effect log-OLS by absorption: the same row from the within
        # regression (both breads are the same matrix).
        design, scores = envelope.sample.design, envelope.scores()
        rows = envelope.observed_influence
        if design is None or scores is None or rows is None:
            return None
        matrix, weights = design.matrix, envelope.sample.weight_values
        return lambda _bread: within_constant(matrix, weights, scores, rows)
    compact = RetainedAbsorbedEnvelope._certificate_data(envelope)
    if (
        compact is not None
        and type(compact.basis) is _OperationalBasisSnapshot
        and type(compact.geometry) is _GeometryData
        and compact.rows is not None
        and not compact.rows._influence_discarded
        and envelope.selected_point is not None
    ):
        envelope.require_influence("expected_information")
        numbered, numerical, observed = compact.basis, compact.geometry, compact.rows

        def build_from_retained(_bread: Bread) -> ConstantRow:
            return constant_influence(
                numerical.design,
                numbered.numerical_basis(),
                observed.b,
                numerical.hessian.matrix,
                observed._expected_curvature(),
            )

        return build_from_retained
    certificate = envelope.certificate
    inputs = envelope.expected_inputs()
    if certificate is None or certificate.geometry is None or inputs is None:
        return None
    geometry = certificate.geometry

    def build(_bread: Bread) -> ConstantRow:
        return constant_influence(
            inputs.design,
            inputs.basis.basis,
            inputs.rows.b,
            geometry.hessian,
            inputs.expected_curvature(),
        )

    return build


def retained_inference(
    envelope: RetainedAbsorbedEnvelope | RetainedFit | RetainedCancelledEnvelope,
    request: InferenceRequest,
) -> RetainedInference:
    """Answer ``request`` from the retained state of ``envelope`` (module docstring).

    Parameters
    ----------
    envelope : RetainedAbsorbedEnvelope or RetainedFit
        The accepted retained state of an absorbed or no-FE fit.
    request : InferenceRequest
        The request, its cluster dimensions already bound to the sample's final rows.

    Returns
    -------
    RetainedInference
        The convention, counts, covariance and reported scale.

    Raises
    ------
    TypeError, ValueError
        Another type; no selected point, no slopes, a dimension that is not one code
        per final row, a missing label or fewer than two clusters among the active
        rows; an inconsistent count.
    SpecificationError
        ``specification.invalid_value``, ``specification.no_residual_dof`` and
        ``specification.conflicting`` from the convention;
        ``specification.influence_discarded`` for a request that needs the discarded
        influence.
    FloatingPointError
        A value that is not representable, the reported matrix of an adjusted request
        included.

    Warns
    -----
    CovarianceWarning
        The port's diagnostics of a raw estimate; ``covariance.psd_adjusted`` when
        decision D4's adjustment is active; ``covariance.indefinite`` when the final
        adjusted matrix is not positive semidefinite.
    """
    if type(request) is InferenceRequest and request.adjustment == "wz":
        raise SpecificationError(
            "specification.unsupported_inference",
            {
                "method": "WZ",
                "case": "normal FE result with declared term provenance required",
            },
        )
    if type(envelope) is RetainedCancelledEnvelope:
        if type(request) is not InferenceRequest:
            raise TypeError("request must be an InferenceRequest")
        return retained_cancelled_inference(envelope, request, RetainedInference)
    if type(envelope) is RetainedFit:
        return retained_nofe_inference(envelope, request)
    envelope, request = _checked(envelope, request)
    applied, absorbed, units, codes = _counts(envelope, request)
    point = envelope.selected_point
    assert point is not None
    active = units.identifiers
    common = (request, applied, absorbed, request.bread)
    tail = (
        _statistical_count(envelope, active),
        int(active.size),
        envelope.sample.count,
    )
    cached = _cache_matches(request, applied, envelope)
    if cached is not None:
        det = None if cached.details is None else typed_details(cached.details)
        if det is None:
            return RetainedInference(
                *common,
                None,
                cached.covariance.covariance,
                cached.standard_errors,
                cached.reported_covariance,
                cached.covariance_error,
                point.theta,
                True,
                *tail,
            )
        if det.adjustment is not None:
            if det.adjustment.active:
                _warn(
                    "covariance.psd_adjusted",
                    psd_note(det.adjustment, _psd_reference(envelope)),
                )
            if det.adjustment.final_indefinite:
                _warn(
                    "covariance.indefinite",
                    {
                        "method": "adjusted signed multiway",
                        "minimum": det.adjustment.final_minimum,
                    },
                )
        mw = (
            None
            if det.multiway is None
            else (
                det.multiway
                if det.multiway.applied == applied
                else MultiwayCovariance(
                    covariance=det.multiway.covariance,
                    estimate=det.multiway.estimate,
                    applied=applied,
                    form=det.multiway.form,
                    dimensions=det.multiway.dimensions,
                    components=det.multiway.components,
                )
            )
        )
        frame_rec = (
            None
            if det.frame is None
            else FrameRecord(
                sequence=det.frame.sequence,
                convention=applied.convention.label,
                scales=det.frame.scales,
                deviations=det.frame.deviations,
                floored=det.frame.floored,
                count=det.frame.count,
                fingerprint=det.frame.fingerprint,
                constant=det.frame.constant,
                constant_total=det.frame.constant_total,
                constant_diagnostics=det.frame.constant_diagnostics,
            )
        )
        return RetainedInference(
            *common,
            None,
            cached.covariance.covariance,
            cached.standard_errors,
            cached.reported_covariance,
            cached.covariance_error,
            point.theta,
            True,
            *tail,
            multiway=mw,
            psd=det.psd,
            adjustment=det.adjustment,
            intercept=None,
            frame=frame_rec,
        )
    envelope.require_influence(request.label)
    order = envelope.order
    if order is None:
        raise ValueError("no order scale was retained for this candidate")
    rows, constant = _influence_rows(
        envelope,
        request.bread,
        legacy_constant=(
            applied.sequence == "legacy" and _resolved_psd(request, applied) == "cgm"
        ),
    )
    weights = envelope.sample.weight_values
    design = envelope.sample.design
    if design is None:
        raise ValueError("the retained sample holds no scaled design")
    # An absorbed fit reports no intercept: a constant column is absorbed by the
    # effects (powermean.data.collinearity, contract C), so the block rule has none;
    # the legacy sequence takes the private reporting constant instead.
    reporting = Reporting(
        order,
        None,
        owned_array(design.unscaled()[active]),
        envelope.sample.fingerprint,
        active,
        constant,
        reference=_psd_reference(envelope),
    )
    return _computed_inference(
        common,
        tail,
        point.theta,
        rows[active],
        weights[active],
        frequency=envelope.sample.frequency,
        codes=codes,
        reporting=reporting,
    )


def absorbed_saturated(envelope: RetainedAbsorbedEnvelope) -> bool:
    """Whether a retained joint envelope's certificate is that of a saturated fit.

    The compact certificate payload where the envelope holds one, so that no rich
    certificate graph is formed for the question (:mod:`powermean.results.saturated`).
    """
    if envelope.convergence is not None:
        return envelope.convergence.accepted and envelope.convergence.saturated
    compact = RetainedAbsorbedEnvelope._certificate_data(envelope)
    return saturated_certificate(
        compact if compact is not None else envelope.certificate
    )


def initial_inference_from_envelope(
    envelope: RetainedAbsorbedEnvelope,
) -> RetainedInference | None:
    """Build ``RetainedInference`` directly from ``envelope.initial_scale``.

    ``None`` for a saturated fit, whose certificate formed no scale: its covariance
    is missing (:mod:`powermean.results.saturated`), formed by its result.
    """
    if absorbed_saturated(envelope):
        return None
    init = envelope.initial_scale
    point = envelope.selected_point
    if init is None or point is None:
        raise ValueError("no initial scale was retained for this candidate")
    req = init.request.request
    clusters = tuple(ClusterCodes(name, codes) for name, codes in req.clusters)
    inherited = (
        req.convention
        if type(req.convention) is ConventionValues and req.ssc_inherited
        else None
    )
    inf_req = InferenceRequest(
        "robust" if req.kind == "robust" else "cluster",
        clusters,
        req.ssc,
        req.bread,
        inherited,
        req.multiway,
        req.psd,
        req.adjustment,
    )
    det = None if init.details is None else typed_details(init.details)
    if det is None:
        return retained_inference(envelope, inf_req)
    if det.adjustment is not None:
        if det.adjustment.active:
            _warn(
                "covariance.psd_adjusted",
                psd_note(det.adjustment, _psd_reference(envelope)),
            )
        if det.adjustment.final_indefinite:
            _warn(
                "covariance.indefinite",
                {
                    "method": "adjusted signed multiway",
                    "minimum": det.adjustment.final_minimum,
                },
            )
    frame_rec = (
        None
        if det.frame is None
        else FrameRecord(
            sequence=det.frame.sequence,
            convention=det.frame.convention,
            scales=det.frame.scales,
            deviations=det.frame.deviations,
            floored=det.frame.floored,
            count=det.frame.count,
            fingerprint=det.frame.fingerprint,
            constant=det.frame.constant,
            constant_total=det.frame.constant_total,
            constant_diagnostics=det.frame.constant_diagnostics,
        )
    )
    return RetainedInference(
        inf_req,
        det.applied,
        det.absorbed,
        det.bread,
        None if det.wz is None else retained_covariance_record(det.wz, det.applied),
        init.covariance.covariance,
        init.standard_errors,
        init.reported_covariance,
        init.covariance_error,
        point.theta,
        True,
        det.count,
        int(det.units.identifiers.size),
        envelope.sample.count,
        multiway=det.multiway,
        psd=det.psd,
        adjustment=det.adjustment,
        intercept=None,
        frame=frame_rec,
        wz=det.wz,
    )


__all__ = [
    "FrameRecord",
    "InferenceRequest",
    "Reporting",
    "RetainedInference",
    "absorbed_saturated",
    "candidate_nofe_inference",
    "initial_inference_from_envelope",
    "nofe_convention",
    "retained_inference",
    "retained_nofe_inference",
]
